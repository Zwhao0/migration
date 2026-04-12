#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import re
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import paramiko


STEP_PATTERNS = [
    re.compile(r"step\s*[:=]\s*(\d+)"),
    re.compile(r"\-\s*step\s+(\d+)"),
]
REPLICA_ID_PAT = re.compile(r'replica_id:\s*"(\d+):')


def now() -> str:
    return time.strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def parse_step(line: str) -> Optional[int]:
    for p in STEP_PATTERNS:
        m = p.search(line)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass
    return None


@dataclass
class Node:
    name: str
    host: str
    port: int
    user: str
    password_env: str
    internal_ip: str
    master_port: int
    manager_port: int
    replica_id: int


class StateStore:
    def upsert(self, node_name: str, payload: Dict[str, object]) -> None:
        raise NotImplementedError

    def get(self, node_name: str) -> Optional[Dict[str, object]]:
        raise NotImplementedError


class MemoryStateStore(StateStore):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, object]] = {}

    def upsert(self, node_name: str, payload: Dict[str, object]) -> None:
        with self._lock:
            self._data[node_name] = payload

    def get(self, node_name: str) -> Optional[Dict[str, object]]:
        with self._lock:
            val = self._data.get(node_name)
            return dict(val) if val is not None else None


class EtcdStateStore(StateStore):
    def __init__(self, endpoint: str, prefix: str = "/torchft_pool") -> None:
        import etcd3  # type: ignore

        host, _, port_s = endpoint.partition(":")
        port = int(port_s or "2379")
        self._etcd = etcd3.client(host=host, port=port)
        self._prefix = prefix.rstrip("/")

    def upsert(self, node_name: str, payload: Dict[str, object]) -> None:
        self._etcd.put(f"{self._prefix}/nodes/{node_name}", json.dumps(payload, ensure_ascii=True))

    def get(self, node_name: str) -> Optional[Dict[str, object]]:
        value, _ = self._etcd.get(f"{self._prefix}/nodes/{node_name}")
        if value is None:
            return None
        try:
            return json.loads(value.decode("utf-8", "ignore"))
        except Exception:
            return None


def start_heartbeat_server(
    host: str,
    port: int,
    store: StateStore,
    hb_q: "queue.Queue[Tuple[str, Dict[str, object]]]",
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/heartbeat":
                self.send_response(404)
                self.end_headers()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                payload = json.loads(body.decode("utf-8", "ignore"))
                node_name = str(payload.get("node_name", "")).strip()
                if not node_name:
                    self.send_response(400)
                    self.end_headers()
                    return
                payload["controller_received_ts"] = time.time()
                store.upsert(node_name, payload)
                hb_q.put((node_name, payload))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            except Exception:
                self.send_response(500)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


class SSH:
    def __init__(self, node: Node):
        password = os.environ.get(node.password_env, "")
        if not password:
            raise RuntimeError(f"Missing env var {node.password_env} for node {node.name}")
        self.node = node
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.client.connect(
            hostname=node.host,
            port=node.port,
            username=node.user,
            password=password,
            timeout=20,
        )

    def run(self, cmd: str, timeout: int = 60) -> str:
        _, out, err = self.client.exec_command(cmd, timeout=timeout)
        o = out.read().decode("utf-8", "ignore")
        e = err.read().decode("utf-8", "ignore")
        return f"{o}\n{e}" if e.strip() else o

    def open_live(self, cmd: str) -> paramiko.Channel:
        tr = self.client.get_transport()
        if tr is None:
            raise RuntimeError(f"{self.node.name}: ssh transport unavailable")
        ch = tr.open_session()
        ch.get_pty()
        ch.exec_command(cmd)
        return ch

    def close(self) -> None:
        self.client.close()


def read_channel_lines(
    node_name: str,
    chan: paramiko.Channel,
    out_q: queue.Queue,
    stop_evt: threading.Event,
) -> None:
    buf = b""
    try:
        while not stop_evt.is_set():
            if chan.recv_ready():
                data = chan.recv(4096)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    out_q.put((node_name, line.decode("utf-8", "ignore")))
            elif chan.exit_status_ready():
                break
            else:
                time.sleep(0.05)
        if buf:
            out_q.put((node_name, buf.decode("utf-8", "ignore")))
    finally:
        out_q.put((node_name, "__CHANNEL_EXIT__"))


def cleanup_training(ssh: SSH) -> None:
    ssh.run("bash -lc 'pkill -9 -f pretrain_gpt.py || true'")
    ssh.run("bash -lc 'pkill -9 -f torch.distributed.run || true'")
    ssh.run("bash -lc 'pkill -9 -f pt_elastic || true'")
    ssh.run("bash -lc 'pkill -9 -f node_agent.py || true'")
    ssh.run("bash -lc 'rm -rf /tmp/torchft-step-data || true'")


def is_training_alive(ssh: SSH, manager_port: int) -> bool:
    out = ssh.run(
        f"bash -lc \"ps -ef | egrep 'pretrain_gpt.py.*--torchft-manager-port {manager_port}|torch.distributed.run' | egrep -v 'egrep|grep' || true\"",
        timeout=20,
    )
    return bool(out.strip())


def lighthouse_participant_groups(lh_ssh: SSH, lh_port: int) -> List[int]:
    out = lh_ssh.run(f"bash -lc 'curl -s http://127.0.0.1:{lh_port}/status || true'", timeout=20)
    return sorted({int(x) for x in REPLICA_ID_PAT.findall(out)})


def parse_bind_port(bind: str, default_port: int = 29510) -> int:
    m = re.search(r":(\d+)$", bind.strip())
    if not m:
        return default_port
    try:
        return int(m.group(1))
    except Exception:
        return default_port


def build_agent_cmd(
    project_dir: str,
    node: Node,
    run_tag: str,
    controller_url: str,
    interval_ms: int,
) -> str:
    log_path = f"{project_dir}/logs/{run_tag}_agent_{node.name}.log"
    return (
        "bash -lc '"
        f"mkdir -p {project_dir}/logs; "
        f"cd {project_dir}; "
        "pkill -9 -f node_agent.py || true; "
        "nohup python controller/node_agent.py "
        f"--node-name {node.name} "
        f"--manager-port {node.manager_port} "
        f"--controller-url {controller_url} "
        f"--interval-ms {interval_ms} "
        f"> {log_path} 2>&1 < /dev/null & "
        "sleep 1; pgrep -af node_agent.py || true'"
    )


def build_train_cmd(
    node: Node,
    project_dir: str,
    workdir: str,
    conda_activate: str,
    entry_script: str,
    common_args: List[str],
    run_tag: str,
    replica_id: int,
    peer_ip: str,
    initial_min_replicas: int,
    distributed_backend: str,
    torchft_process_group: str,
    torchft_transport_device: str,
    torchft_checkpoint_transport: str,
    torchft_lighthouse_url: str,
) -> str:
    log_path = f"{project_dir}/logs/{run_tag}_replica{replica_id}_{node.name}.log"
    save_path = f"/tmp/meg-ckpt-{run_tag}-{node.name}-r{replica_id}"
    args_common = " ".join(common_args)
    return (
        "bash -lc '"
        f"mkdir -p {project_dir}/logs; "
        f"cd {workdir}; "
        f"{conda_activate}; "
        f"export RUN_TAG={run_tag}; "
        f"export TORCHFT_LIGHTHOUSE={torchft_lighthouse_url}; "
        f"export REPLICA_GROUP_ID={replica_id}; "
        "export NUM_REPLICA_GROUPS=2; "
        "export PYTHONUNBUFFERED=1; "
        f"export PEER_IP={peer_ip}; "
        "export GLOO_SOCKET_IFNAME=$(ip route get \"$PEER_IP\" | sed -nE \"s/.* dev ([^ ]+).*/\\1/p\" | head -n1); "
        "if [ -z \"$GLOO_SOCKET_IFNAME\" ]; then echo GLOO_IFACE_DETECT_FAIL; exit 31; fi; "
        "export NCCL_SOCKET_IFNAME=$GLOO_SOCKET_IFNAME; "
        "stdbuf -oL -eL python -m torch.distributed.run "
        "--nnodes 1 --nproc_per_node 1 --max_restarts 0 "
        f"--master_addr {node.internal_ip} --master_port {node.master_port} {entry_script} "
        f"{args_common} "
        f"--save {save_path} "
        f"--distributed-backend {distributed_backend} "
        f"--enable-torchft --torchft-min-replicas 1 --torchft-process-group {torchft_process_group} "
        f"--torchft-transport-device {torchft_transport_device} --torchft-checkpoint-transport {torchft_checkpoint_transport} "
        "--torchft-heartbeat-interval-ms 250 --torchft-quorum-retries 1 "
        f"--torchft-initial-min-replicas {initial_min_replicas} --torchft-initial-wait-seconds 300 "
        "--torchft-semi-sync-method none --torchft-sync-every 8 "
        f"--torchft-store-addr {node.internal_ip} --torchft-store-port {node.master_port} "
        f"--torchft-manager-port {node.manager_port} --torchft-timeout-seconds 180 --torchft-quorum-timeout-seconds 120 --torchft-connect-timeout-seconds 60 "
        f"2>&1 | tee {log_path}'"
    )


def build_lighthouse_cmd(project_dir: str, conda_activate: str, bind: str, min_replicas: int, quorum_tick_ms: int, join_timeout_ms: int, heartbeat_timeout_ms: int, run_tag: str) -> str:
    log_path = f"{project_dir}/logs/lighthouse_{run_tag}.log"
    return (
        "bash -lc '"
        f"mkdir -p {project_dir}/logs; "
        f"{conda_activate}; "
        "pkill -9 -f torchft_lighthouse || true; "
        "nohup torchft_lighthouse "
        f"--bind \"{bind}\" "
        f"--min_replicas {min_replicas} "
        f"--quorum_tick_ms {quorum_tick_ms} "
        f"--join_timeout_ms {join_timeout_ms} "
        f"--heartbeat_timeout_ms {heartbeat_timeout_ms} "
        f"> {log_path} 2>&1 < /dev/null & "
        "sleep 1; pgrep -af torchft_lighthouse || true'"
    )


def load_nodes(cfg: dict) -> Dict[str, Node]:
    out: Dict[str, Node] = {}
    for name, c in cfg["nodes"].items():
        out[name] = Node(
            name=name,
            host=str(c["host"]),
            port=int(c.get("port", 22)),
            user=str(c.get("user", "ubuntu")),
            password_env=str(c["password_env"]),
            internal_ip=str(c["internal_ip"]),
            master_port=int(c["master_port"]),
            manager_port=int(c["manager_port"]),
            replica_id=int(c["replica_id"]),
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-tag", default=f"ft_pool_{time.strftime('%Y%m%d_%H%M%S')}")
    ap.add_argument("--inject-random-failure-step", type=int, default=20)
    ap.add_argument("--strict-failure-detection", action="store_true")
    ap.add_argument("--enable-agent-heartbeat", action="store_true")
    ap.add_argument("--agent-controller-ip", required=False, default=None)
    ap.add_argument("--agent-controller-port", type=int, default=39000)
    ap.add_argument("--agent-interval-ms", type=int, default=500)
    ap.add_argument("--agent-heartbeat-timeout-seconds", type=float, default=3.0)
    ap.add_argument("--state-store", choices=["memory", "etcd"], default="memory")
    ap.add_argument("--etcd-endpoint", default="127.0.0.1:2379")
    ap.add_argument("--observe-seconds-after-recovery", type=int, default=120)
    ap.add_argument("--distributed-backend", choices=["gloo", "nccl"], default="gloo")
    ap.add_argument("--torchft-process-group", choices=["gloo", "nccl"], default="gloo")
    ap.add_argument("--torchft-transport-device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--torchft-checkpoint-transport", choices=["http", "pg"], default="pg")
    ap.add_argument("--quiet-train-logs", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    nodes = load_nodes(cfg)
    active_a_name, active_b_name = cfg["active_pair"][0], cfg["active_pair"][1]
    active_a, active_b = nodes[active_a_name], nodes[active_b_name]
    standby_pool = [nodes[n] for n in cfg["standby_pool"]]
    if not standby_pool:
        raise RuntimeError("standby_pool is empty")

    controller_cfg = cfg.get("controller", {})
    project_dir = str(controller_cfg.get("project_dir", "/home/ubuntu/ft_pool_release"))
    training_cfg = cfg["training"]
    workdir = str(training_cfg["workdir"])
    conda_activate = str(training_cfg["conda_activate"])
    entry_script = str(training_cfg.get("entry_script", "pretrain_gpt.py"))
    common_args = list(training_cfg["common_args"])

    lh_cfg = cfg["lighthouse"]
    lh_node = nodes[lh_cfg["node"]]
    lh_bind = str(lh_cfg.get("bind", "[::]:29510"))
    lh_port = parse_bind_port(lh_bind, 29510)
    lh_url = f"http://{lh_node.internal_ip}:{lh_port}"

    log(f"run_tag={args.run_tag}")
    log(
        f"active_pair=({active_a.name},{active_b.name}), standby_pool={[n.name for n in standby_pool]}, "
        f"transport=({args.distributed_backend},{args.torchft_process_group},{args.torchft_transport_device},{args.torchft_checkpoint_transport})"
    )

    ssh_map = {n: SSH(node) for n, node in nodes.items()}
    channels: Dict[str, paramiko.Channel] = {}
    readers: Dict[str, threading.Thread] = {}
    out_q: queue.Queue = queue.Queue()
    stop_evt = threading.Event()
    hb_q: "queue.Queue[Tuple[str, Dict[str, object]]]" = queue.Queue()
    hb_server: Optional[ThreadingHTTPServer] = None
    store: StateStore = MemoryStateStore() if args.state_store == "memory" else EtcdStateStore(args.etcd_endpoint)

    active_roles = {active_a.replica_id: active_a.name, active_b.replica_id: active_b.name}
    used_standby: set[str] = set()
    steps: Dict[str, int] = {k: 0 for k in nodes.keys()}
    channel_exits: Dict[str, int] = {}
    initial_pair_ready = False
    failure_injected = False
    injected_victim: Optional[str] = None
    failed_rounds: Dict[int, int] = {}
    recovery_done = False
    recovery_synced = False
    replacement_node: Optional[str] = None
    recovery_survivor_node: Optional[str] = None
    recovery_target_step: Optional[int] = None
    recovery_end_ts: Optional[float] = None
    inject_ts: Optional[float] = None
    fail_confirm_ts: Optional[float] = None
    replace_start_ts: Optional[float] = None
    catchup_ts: Optional[float] = None
    last_check = 0.0
    last_proc_check = 0.0

    try:
        for ssh in ssh_map.values():
            cleanup_training(ssh)

        if args.enable_agent_heartbeat:
            ctl_ip = args.agent_controller_ip or active_b.internal_ip
            hb_server = start_heartbeat_server("0.0.0.0", args.agent_controller_port, store, hb_q)
            controller_url = f"http://{ctl_ip}:{args.agent_controller_port}/heartbeat"
            for node in nodes.values():
                out = ssh_map[node.name].run(
                    build_agent_cmd(project_dir, node, args.run_tag, controller_url, args.agent_interval_ms),
                    timeout=60,
                )
                log(f"agent started on {node.name}: {out.strip()}")

        lh_out = ssh_map[lh_node.name].run(
            build_lighthouse_cmd(
                project_dir=project_dir,
                conda_activate=conda_activate,
                bind=lh_bind,
                min_replicas=int(lh_cfg.get("min_replicas", 1)),
                quorum_tick_ms=int(lh_cfg.get("quorum_tick_ms", 300)),
                join_timeout_ms=int(lh_cfg.get("join_timeout_ms", 10000)),
                heartbeat_timeout_ms=int(lh_cfg.get("heartbeat_timeout_ms", 1000)),
                run_tag=args.run_tag,
            ),
            timeout=80,
        )
        log(f"lighthouse started: {lh_out.strip()}")

        for node, peer in ((active_a, active_b), (active_b, active_a)):
            cmd = build_train_cmd(
                node=node,
                project_dir=project_dir,
                workdir=workdir,
                conda_activate=conda_activate,
                entry_script=entry_script,
                common_args=common_args,
                run_tag=args.run_tag,
                replica_id=node.replica_id,
                peer_ip=peer.internal_ip,
                initial_min_replicas=2,
                distributed_backend=args.distributed_backend,
                torchft_process_group=args.torchft_process_group,
                torchft_transport_device=args.torchft_transport_device,
                torchft_checkpoint_transport=args.torchft_checkpoint_transport,
                torchft_lighthouse_url=lh_url,
            )
            channels[node.name] = ssh_map[node.name].open_live(cmd)
            t = threading.Thread(target=read_channel_lines, args=(node.name, channels[node.name], out_q, stop_evt), daemon=True)
            readers[node.name] = t
            t.start()

        while True:
            now_ts = time.time()

            heartbeat_event = False
            if args.enable_agent_heartbeat:
                for _ in range(128):
                    try:
                        hb_q.get_nowait()
                        heartbeat_event = True
                    except queue.Empty:
                        break

            if heartbeat_event or now_ts - last_check >= 1.0:
                last_check = now_ts
                groups = lighthouse_participant_groups(ssh_map[lh_node.name], lh_port)
                expected_groups = sorted(active_roles.keys())
                missing_groups = [g for g in expected_groups if g not in groups] if groups else []

                if not initial_pair_ready and steps.get(active_a.name, 0) >= 1 and steps.get(active_b.name, 0) >= 1:
                    initial_pair_ready = True
                    log(f"initial pair ready: {active_a.name}={steps.get(active_a.name,0)}, {active_b.name}={steps.get(active_b.name,0)}")

                should_recover = False
                failed_group: Optional[int] = None
                reason = ""

                # strict mode: do not use injected victim as hint
                if (not args.strict_failure_detection) and initial_pair_ready and failure_injected and injected_victim and not recovery_done:
                    g = nodes[injected_victim].replica_id
                    alive = is_training_alive(ssh_map[injected_victim], nodes[injected_victim].manager_port)
                    if (not alive) or (len(groups) > 0 and g not in groups) or channel_exits.get(injected_victim, 0) > 0:
                        should_recover = True
                        failed_group = g
                        reason = f"hint victim={injected_victim}"
                elif initial_pair_ready and not recovery_done:
                    if missing_groups:
                        should_recover = True
                        failed_group = missing_groups[0]
                        reason = f"lighthouse_missing_group={failed_group}"
                    elif now_ts - last_proc_check >= 3.0:
                        last_proc_check = now_ts
                        for g, node_name in active_roles.items():
                            alive: Optional[bool] = None
                            if args.enable_agent_heartbeat:
                                st = store.get(node_name)
                                if st is not None:
                                    seen = float(st.get("controller_received_ts", 0.0))
                                    if now_ts - seen > args.agent_heartbeat_timeout_seconds:
                                        alive = False
                                    else:
                                        alive = bool(st.get("process_alive", True))
                            if alive is None:
                                alive = is_training_alive(ssh_map[node_name], nodes[node_name].manager_port)
                            if not alive:
                                should_recover = True
                                failed_group = g
                                reason = f"proc_dead node={node_name}"
                                break

                if should_recover and failed_group is not None and not recovery_done:
                    failed_rounds[failed_group] = failed_rounds.get(failed_group, 0) + 1
                    if failed_rounds[failed_group] < 2:
                        continue
                    fail_confirm_ts = fail_confirm_ts or time.time()
                    log(f"failure confirmed: failed_group={failed_group}, reason={reason}")

                    standby = next((n for n in standby_pool if n.name not in used_standby), None)
                    if standby is None:
                        log("no standby available")
                    else:
                        used_standby.add(standby.name)
                        replacement_node = standby.name
                        survivor_node = [n for g, n in active_roles.items() if g != failed_group][0]
                        recovery_survivor_node = survivor_node
                        recovery_target_step = max(steps.get(survivor_node, 0), 1)
                        replace_start_ts = time.time()
                        log(
                            f"starting standby replacement: {standby.name} -> replica_group={failed_group}, "
                            f"peer={survivor_node}, target_step={recovery_target_step}"
                        )

                        cmd = build_train_cmd(
                            node=standby,
                            project_dir=project_dir,
                            workdir=workdir,
                            conda_activate=conda_activate,
                            entry_script=entry_script,
                            common_args=common_args,
                            run_tag=args.run_tag,
                            replica_id=failed_group,
                            peer_ip=nodes[survivor_node].internal_ip,
                            initial_min_replicas=1,
                            distributed_backend=args.distributed_backend,
                            torchft_process_group=args.torchft_process_group,
                            torchft_transport_device=args.torchft_transport_device,
                            torchft_checkpoint_transport=args.torchft_checkpoint_transport,
                            torchft_lighthouse_url=lh_url,
                        )
                        channels[standby.name] = ssh_map[standby.name].open_live(cmd)
                        t = threading.Thread(target=read_channel_lines, args=(standby.name, channels[standby.name], out_q, stop_evt), daemon=True)
                        readers[standby.name] = t
                        t.start()
                        active_roles[failed_group] = standby.name
                        recovery_done = True
                        recovery_end_ts = time.time() + args.observe_seconds_after_recovery

            try:
                node_name, line = out_q.get(timeout=0.5)
            except queue.Empty:
                if recovery_done and recovery_end_ts is not None and time.time() >= recovery_end_ts:
                    log(f"recovery observe window reached: replacement={replacement_node}, steps={steps}")
                    break
                continue

            if line == "__CHANNEL_EXIT__":
                channel_exits[node_name] = channel_exits.get(node_name, 0) + 1
                log(f"{node_name} channel exited")
                continue

            if not args.quiet_train_logs:
                print(f"[{node_name}] {line}", flush=True)

            step = parse_step(line)
            if step is not None:
                steps[node_name] = max(steps[node_name], step)

            if initial_pair_ready and not failure_injected and args.inject_random_failure_step > 0:
                if steps.get(active_a.name, 0) >= args.inject_random_failure_step and steps.get(active_b.name, 0) >= args.inject_random_failure_step:
                    victim = random.choice([active_a.name, active_b.name])
                    vp = nodes[victim].manager_port
                    log(f"injecting random failure: victim={victim}, step_a={steps.get(active_a.name,0)}, step_b={steps.get(active_b.name,0)}")
                    ssh_map[victim].run(
                        f"bash -lc 'pkill -9 -f \"pretrain_gpt.py.*--torchft-manager-port {vp}\" || true'",
                        timeout=20,
                    )
                    failure_injected = True
                    injected_victim = victim
                    inject_ts = time.time()

            if (
                recovery_done
                and not recovery_synced
                and replacement_node is not None
                and recovery_survivor_node is not None
                and recovery_target_step is not None
                and steps.get(replacement_node, 0) >= recovery_target_step
                and steps.get(recovery_survivor_node, 0) >= recovery_target_step
            ):
                recovery_synced = True
                catchup_ts = time.time()
                log(
                    f"replacement caught up: replacement={replacement_node}, survivor={recovery_survivor_node}, "
                    f"target_step={recovery_target_step}, step_repl={steps.get(replacement_node,0)}, step_survivor={steps.get(recovery_survivor_node,0)}"
                )

    finally:
        stop_evt.set()
        if hb_server is not None:
            try:
                hb_server.shutdown()
                hb_server.server_close()
            except Exception:
                pass
        for ch in channels.values():
            try:
                ch.close()
            except Exception:
                pass
        for ssh in ssh_map.values():
            try:
                cleanup_training(ssh)
                ssh.close()
            except Exception:
                pass

        if inject_ts is not None and fail_confirm_ts is not None:
            log(f"timing: detect_latency_seconds={fail_confirm_ts - inject_ts:.3f}")
        if fail_confirm_ts is not None and replace_start_ts is not None:
            log(f"timing: replacement_start_latency_seconds={replace_start_ts - fail_confirm_ts:.3f}")
        if replace_start_ts is not None and catchup_ts is not None:
            log(f"timing: replacement_catchup_seconds={catchup_ts - replace_start_ts:.3f}")
        log(f"done run_tag={args.run_tag}, steps={steps}, recovery_done={recovery_done}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
