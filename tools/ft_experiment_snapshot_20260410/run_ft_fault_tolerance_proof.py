#!/usr/bin/env python3
"""
One-click Megatron + TorchFT fault-tolerance proof experiment.

Flow:
1) Ensure lighthouse on server1.
2) Clean stale training processes on both nodes.
3) Generate and launch fresh training scripts/logs.
4) Kill server1 and verify server2 keeps progressing.
5) Restart server1 and verify healing/recovery from server2.
6) Save proof report locally.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import paramiko


@dataclasses.dataclass
class NodeConfig:
    name: str
    ssh_port: int
    password_env: str
    default_password: str
    replica: int
    master_ip: str
    master_port: int
    manager_port: int


@dataclasses.dataclass
class TrainProfile:
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    seq_length: int
    micro_batch_size: int
    global_batch_size: int
    log_interval: int
    lr: float
    bf16: bool
    use_mock_data: bool


DEFAULT_NODES: Dict[str, NodeConfig] = {
    "server1": NodeConfig(
        name="server1",
        ssh_port=6421,
        password_env="FT_PWD_SERVER1",
        default_password="ustcint@01!",
        replica=0,
        master_ip="172.16.50.1",
        master_port=31031,
        manager_port=31000,
    ),
    "server2": NodeConfig(
        name="server2",
        ssh_port=6422,
        password_env="FT_PWD_SERVER2",
        default_password="ustcint@02!",
        replica=1,
        master_ip="172.16.50.2",
        master_port=31032,
        manager_port=31001,
    ),
}


class SSHNode:
    def __init__(self, host: str, user: str, cfg: NodeConfig):
        self.host = host
        self.user = user
        self.cfg = cfg
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.password = os.environ.get(cfg.password_env, cfg.default_password)
        self.client.connect(
            host,
            port=cfg.ssh_port,
            username=user,
            password=self.password,
            timeout=20,
        )

    def close(self) -> None:
        self.client.close()

    def run(self, cmd: str, timeout: int = 120) -> Tuple[str, str]:
        _, out, err = self.client.exec_command(cmd, get_pty=False, timeout=timeout)
        return out.read().decode("utf-8", "ignore"), err.read().decode("utf-8", "ignore")

    def write_text(self, remote_path: str, content: str, mode: int = 0o755) -> None:
        sftp = self.client.open_sftp()
        try:
            sftp.mkdir("/home/sdn/migration/logs")
        except Exception:
            pass
        with sftp.open(remote_path, "w") as f:
            f.write(content)
        sftp.chmod(remote_path, mode)
        sftp.close()


def parse_kv(text: str) -> Dict[str, int]:
    result: Dict[str, int] = {"step": 0, "iter": 0}
    for line in text.splitlines():
        if "=" not in line:
            continue
        k, v = line.strip().split("=", 1)
        if k in result and v.isdigit():
            result[k] = int(v)
    return result


def now_ts() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def log_event(report: Dict, event: str, **kwargs) -> None:
    item = {"time": now_ts(), "event": event}
    item.update(kwargs)
    report["events"].append(item)
    print(f"[{item['time']}] {event}: {json.dumps(kwargs, ensure_ascii=False)}")


def ensure_lighthouse(
    server1: SSHNode,
    start_if_missing: bool,
    quorum_tick_ms: int,
    join_timeout_ms: int,
    heartbeat_timeout_ms: int,
) -> str:
    cmd = (
        "bash -lc '"
        "pgrep -af torchft_lighthouse || true; "
        "ss -lntp | grep 29510 || true'"
    )
    out, _ = server1.run(cmd, timeout=40)
    if "torchft_lighthouse" in out and ":29510" in out:
        return out
    if not start_if_missing:
        return out
    start_cmd = (
        "bash -lc '"
        "source ~/anaconda3/etc/profile.d/conda.sh; "
        "conda activate torchft_py310; "
        "nohup torchft_lighthouse "
        "--bind \"[::]:29510\" "
        "--min_replicas 1 "
        f"--quorum_tick_ms {quorum_tick_ms} "
        f"--join_timeout_ms {join_timeout_ms} "
        f"--heartbeat_timeout_ms {heartbeat_timeout_ms} "
        "> /home/sdn/migration/logs/lighthouse.log 2>&1 < /dev/null & "
        "sleep 1; "
        "pgrep -af torchft_lighthouse || true; "
        "ss -lntp | grep 29510 || true'"
    )
    start_out, _ = server1.run(start_cmd, timeout=60)
    return f"{out}\n--- started ---\n{start_out}"


def clean_training(node: SSHNode) -> str:
    node.run("bash -lc 'pkill -9 -f pretrain_gpt.py || true'", timeout=30)
    node.run("bash -lc 'pkill -9 -f torch.distributed.run || true'", timeout=30)
    node.run("bash -lc 'pkill -9 -f run_ft_ || true'", timeout=30)
    out, _ = node.run(
        "bash -lc \"ps -eo pid,args | grep -E 'pretrain_gpt.py|torch.distributed.run|run_ft_' | grep -v grep || true\"",
        timeout=30,
    )
    return out.strip()


def resolve_train_profile(args: argparse.Namespace) -> TrainProfile:
    if args.profile == "realistic":
        profile = TrainProfile(
            num_layers=8,
            hidden_size=768,
            num_attention_heads=12,
            seq_length=512,
            micro_batch_size=1,
            global_batch_size=4,
            log_interval=10,
            lr=1e-4,
            bf16=True,
            use_mock_data=True,
        )
    elif args.profile == "perf":
        profile = TrainProfile(
            num_layers=8,
            hidden_size=768,
            num_attention_heads=12,
            seq_length=512,
            micro_batch_size=1,
            global_batch_size=8,
            log_interval=50,
            lr=1e-4,
            bf16=True,
            use_mock_data=True,
        )
    else:
        profile = TrainProfile(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            seq_length=128,
            micro_batch_size=1,
            global_batch_size=1,
            log_interval=1,
            lr=1e-4,
            bf16=False,
            use_mock_data=True,
        )

    if args.num_layers is not None:
        profile.num_layers = args.num_layers
    if args.hidden_size is not None:
        profile.hidden_size = args.hidden_size
    if args.num_attention_heads is not None:
        profile.num_attention_heads = args.num_attention_heads
    if args.seq_length is not None:
        profile.seq_length = args.seq_length
    if args.micro_batch_size is not None:
        profile.micro_batch_size = args.micro_batch_size
    if args.global_batch_size is not None:
        profile.global_batch_size = args.global_batch_size
    if args.log_interval is not None:
        profile.log_interval = args.log_interval
    if args.lr is not None:
        profile.lr = args.lr
    if args.bf16:
        profile.bf16 = True
    if args.fp16:
        profile.bf16 = False
    if args.real_data:
        profile.use_mock_data = False

    return profile


def build_remote_run_script(
    cfg: NodeConfig,
    run_tag: str,
    train_iters: int,
    profile: TrainProfile,
    distributed_backend: str,
    torchft_process_group: str,
    torchft_transport_device: str,
    torchft_heartbeat_interval_ms: int,
    torchft_quorum_retries: int,
    torchft_disable_init_sync: bool,
    torchft_semi_sync_method: str,
    torchft_sync_every: int,
    torchft_initial_min_replicas: int,
    torchft_initial_wait_seconds: int,
    torchft_checkpoint_transport: str,
    torchft_timeout_seconds: int,
    torchft_quorum_timeout_seconds: int,
    torchft_connect_timeout_seconds: int,
    socket_ifname: str,
    nccl_ib_disable: int,
    nccl_p2p_disable: int,
    nccl_debug: str,
    overlap_grad_reduce: bool,
    ddp_num_buckets: int | None,
    ddp_bucket_size: int | None,
    megatron_extra_args: str,
    num_replica_groups: int,
) -> str:
    data_args = (
        "--mock-data --tokenizer-type NullTokenizer --vocab-size 50304"
        if profile.use_mock_data
        else "--tokenizer-type NullTokenizer --vocab-size 50304"
    )
    precision_args = "--bf16" if profile.bf16 else ""
    disable_init_sync_arg = "--torchft-disable-init-sync" if torchft_disable_init_sync else ""
    overlap_grad_reduce_arg = "--overlap-grad-reduce" if overlap_grad_reduce else ""
    ddp_num_buckets_arg = f"--ddp-num-buckets {ddp_num_buckets}" if ddp_num_buckets is not None else ""
    ddp_bucket_size_arg = f"--ddp-bucket-size {ddp_bucket_size}" if ddp_bucket_size is not None else ""
    nccl_env = ""
    if distributed_backend == "nccl" or torchft_process_group == "nccl":
        nccl_env = f"""
export NCCL_SOCKET_IFNAME={socket_ifname}
export GLOO_SOCKET_IFNAME={socket_ifname}
export NCCL_IB_DISABLE={nccl_ib_disable}
export NCCL_P2P_DISABLE={nccl_p2p_disable}
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG={nccl_debug}
"""
    return f"""#!/usr/bin/env bash
set -euo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate torchft_py310
cd ~/migration
export TORCHFT_LIGHTHOUSE=http://172.16.50.1:29510
export REPLICA_GROUP_ID={cfg.replica}
export NUM_REPLICA_GROUPS={num_replica_groups}
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
{nccl_env}
exec python -m torch.distributed.run --nnodes 1 --nproc_per_node 1 --max_restarts 0 --master_addr {cfg.master_ip} --master_port {cfg.master_port} pretrain_gpt.py \\
  {data_args} \\
  --num-layers {profile.num_layers} --hidden-size {profile.hidden_size} --num-attention-heads {profile.num_attention_heads} --seq-length {profile.seq_length} --max-position-embeddings {profile.seq_length} \\
  --micro-batch-size {profile.micro_batch_size} --global-batch-size {profile.global_batch_size} --train-iters {train_iters} \\
  --lr {profile.lr} --min-lr {profile.lr} --lr-decay-style constant --log-interval {profile.log_interval} \\
  {precision_args} \\
  --save /tmp/meg-ckpt-{run_tag}-r{cfg.replica} --save-interval 80000 --eval-iters 0 --eval-interval 100 \\
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --distributed-backend {distributed_backend} \\
  --transformer-impl local --no-persist-layer-norm --no-masked-softmax-fusion --no-bias-gelu-fusion --no-bias-dropout-fusion --no-gradient-accumulation-fusion \\
  --enable-torchft --torchft-min-replicas 1 --torchft-process-group {torchft_process_group} --torchft-transport-device {torchft_transport_device} \\
  --torchft-checkpoint-transport {torchft_checkpoint_transport} \\
  --torchft-heartbeat-interval-ms {torchft_heartbeat_interval_ms} --torchft-quorum-retries {torchft_quorum_retries} {disable_init_sync_arg} \\
  --torchft-initial-min-replicas {torchft_initial_min_replicas} --torchft-initial-wait-seconds {torchft_initial_wait_seconds} \\
  --torchft-semi-sync-method {torchft_semi_sync_method} --torchft-sync-every {torchft_sync_every} \\
  {overlap_grad_reduce_arg} {ddp_num_buckets_arg} {ddp_bucket_size_arg} {megatron_extra_args} \\
  --torchft-store-addr {cfg.master_ip} --torchft-store-port {cfg.master_port} \\
  --torchft-manager-port {cfg.manager_port} --torchft-timeout-seconds {torchft_timeout_seconds} --torchft-quorum-timeout-seconds {torchft_quorum_timeout_seconds} --torchft-connect-timeout-seconds {torchft_connect_timeout_seconds}
"""


def launch(node: SSHNode, script_path: str, log_path: str, append: bool = False) -> int:
    redir = ">>" if append else ">"
    out, _ = node.run(
        f"bash -lc 'nohup {script_path} {redir} {log_path} 2>&1 < /dev/null & echo $!'",
        timeout=20,
    )
    try:
        return int(out.strip().splitlines()[-1])
    except Exception:
        return -1


def process_exists(node: SSHNode, pid: int) -> bool:
    if pid <= 0:
        return False
    out, _ = node.run(f"bash -lc 'ps -p {pid} -o pid= || true'", timeout=20)
    return str(pid) in out


def tail_log(node: SSHNode, log_path: str, n: int = 80) -> str:
    out, _ = node.run(f"bash -lc 'tail -n {n} {log_path} 2>/dev/null || true'", timeout=60)
    return out.strip()


def read_metrics(node: SSHNode, log_path: str) -> Dict[str, int]:
    cmd = (
        "bash -lc '"
        f"step=$(grep -oP \"step\\\\s*[:=]\\\\s*\\\\K[0-9]+\" {log_path} | tail -1 || true); "
        f"if [ -z \"$step\" ]; then step=$(grep -oP \"step \\\\K[0-9]+\" {log_path} | tail -1 || true); fi; "
        f"iter=$(grep -oP \"iteration\\\\s*[:=]?\\\\s*\\\\K[0-9]+\" {log_path} | tail -1 || true); "
        "echo step=${step:-0}; "
        "echo iter=${iter:-0}'"
    )
    out, _ = node.run(cmd, timeout=40)
    return parse_kv(out)


def grep_tail(node: SSHNode, log_path: str, pattern: str, n: int = 10) -> str:
    out, _ = node.run(
        f"bash -lc 'grep -n -E \"{pattern}\" {log_path} | tail -n {n} || true'",
        timeout=60,
    )
    return out.strip()


def grep_count(node: SSHNode, log_path: str, pattern: str) -> int:
    out, _ = node.run(
        f"bash -lc 'grep -c -E \"{pattern}\" {log_path} 2>/dev/null || true'",
        timeout=40,
    )
    try:
        return int(out.strip().splitlines()[-1])
    except Exception:
        return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="47.116.120.112")
    parser.add_argument("--ssh-user", default="sdn")
    parser.add_argument("--run-tag", default=f"ft_proof_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--profile", choices=("fast", "realistic", "perf"), default="fast")
    parser.add_argument("--train-iters", type=int, default=40000)
    parser.add_argument("--distributed-backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--torchft-process-group", choices=("auto", "gloo", "nccl"), default="auto")
    parser.add_argument("--torchft-transport-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--torchft-heartbeat-interval-ms", type=int, default=None)
    parser.add_argument("--torchft-quorum-retries", type=int, default=1)
    parser.add_argument("--torchft-disable-init-sync", action="store_true")
    parser.add_argument("--torchft-semi-sync-method", choices=("none", "local_sgd"), default="none")
    parser.add_argument("--torchft-sync-every", type=int, default=8)
    parser.add_argument("--torchft-initial-min-replicas", type=int, default=1)
    parser.add_argument("--torchft-initial-wait-seconds", type=int, default=300)
    parser.add_argument("--torchft-checkpoint-transport", choices=("pg", "http"), default="http")
    parser.add_argument("--torchft-timeout-seconds", type=int, default=300)
    parser.add_argument("--torchft-quorum-timeout-seconds", type=int, default=300)
    parser.add_argument("--torchft-connect-timeout-seconds", type=int, default=120)
    parser.add_argument("--socket-ifname", default="eno1")
    parser.add_argument("--nccl-ib-disable", type=int, choices=(0, 1), default=1)
    parser.add_argument("--nccl-p2p-disable", type=int, choices=(0, 1), default=1)
    parser.add_argument("--nccl-debug", choices=("INFO", "WARN", "ERROR"), default="WARN")
    parser.add_argument("--overlap-grad-reduce", action="store_true")
    parser.add_argument("--ddp-num-buckets", type=int, default=None)
    parser.add_argument("--ddp-bucket-size", type=int, default=None)
    parser.add_argument("--megatron-extra-args", default="")
    parser.add_argument("--lighthouse-quorum-tick-ms", type=int, default=300)
    parser.add_argument("--lighthouse-join-timeout-ms", type=int, default=10000)
    parser.add_argument("--lighthouse-heartbeat-timeout-ms", type=int, default=1000)
    parser.add_argument("--num-replica-groups", type=int, default=2)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--num-attention-heads", type=int, default=None)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--global-batch-size", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--real-data", action="store_true")
    parser.add_argument("--warmup-step", type=int, default=80)
    parser.add_argument("--poll-seconds", type=int, default=5)
    parser.add_argument("--warmup-timeout", type=int, default=240)
    parser.add_argument("--allow-warmup-timeout", action="store_true")
    parser.add_argument("--survivor-timeout", type=int, default=180)
    parser.add_argument("--restart-timeout", type=int, default=240)
    parser.add_argument("--post-recovery-monitor-seconds", type=int, default=90)
    parser.add_argument("--survivor-step-delta", type=int, default=40)
    parser.add_argument("--cleanup-after", action="store_true")
    parser.add_argument("--start-lighthouse-if-missing", action="store_true")
    parser.add_argument("--report", default="")
    args = parser.parse_args()
    profile = resolve_train_profile(args)
    torchft_process_group = (
        "nccl"
        if args.distributed_backend == "nccl"
        else "gloo"
    ) if args.torchft_process_group == "auto" else args.torchft_process_group
    torchft_transport_device = (
        "cuda"
        if torchft_process_group == "nccl"
        else "cpu"
    ) if args.torchft_transport_device == "auto" else args.torchft_transport_device
    if torchft_process_group == "nccl" and torchft_transport_device != "cuda":
        print("ERROR: torchft_process_group=nccl requires torchft_transport_device=cuda")
        return 2
    torchft_heartbeat_interval_ms = args.torchft_heartbeat_interval_ms
    if torchft_heartbeat_interval_ms is None:
        # Slightly lower heartbeat frequency in realistic/perf modes to reduce RPC overhead.
        if args.profile in ("realistic", "perf"):
            torchft_heartbeat_interval_ms = 250
        else:
            torchft_heartbeat_interval_ms = 100
    overlap_grad_reduce = args.overlap_grad_reduce
    if args.torchft_semi_sync_method == "local_sgd" and overlap_grad_reduce:
        print("WARN: disabling --overlap-grad-reduce in local_sgd mode for recovery stability.")
        overlap_grad_reduce = False
    ddp_num_buckets = args.ddp_num_buckets
    if ddp_num_buckets is None and args.profile == "perf":
        ddp_num_buckets = 1

    report = {
        "started_at": now_ts(),
        "args": vars(args),
        "resolved_profile": dataclasses.asdict(profile),
        "resolved_torchft_process_group": torchft_process_group,
        "resolved_torchft_transport_device": torchft_transport_device,
        "resolved_torchft_heartbeat_interval_ms": torchft_heartbeat_interval_ms,
        "resolved_overlap_grad_reduce": overlap_grad_reduce,
        "resolved_ddp_num_buckets": ddp_num_buckets,
        "events": [],
    }

    nodes: Dict[str, SSHNode] = {}
    try:
        for key in ("server1", "server2"):
            nodes[key] = SSHNode(args.host, args.ssh_user, DEFAULT_NODES[key])

        lighthouse_state = ensure_lighthouse(
            nodes["server1"],
            args.start_lighthouse_if_missing,
            args.lighthouse_quorum_tick_ms,
            args.lighthouse_join_timeout_ms,
            args.lighthouse_heartbeat_timeout_ms,
        )
        log_event(report, "lighthouse_state", output=lighthouse_state[:1500])

        remote_paths = {}
        for key in ("server1", "server2"):
            cfg = nodes[key].cfg
            script_path = f"/home/sdn/migration/logs/run_{args.run_tag}_{cfg.replica}.sh"
            log_path = f"/home/sdn/migration/logs/{args.run_tag}_replica{cfg.replica}.log"
            remote_paths[key] = {"script": script_path, "log": log_path}

            stale = clean_training(nodes[key])
            log_event(report, "clean_training", node=key, stale=stale)

            script = build_remote_run_script(
                cfg=cfg,
                run_tag=args.run_tag,
                train_iters=args.train_iters,
                profile=profile,
                distributed_backend=args.distributed_backend,
                torchft_process_group=torchft_process_group,
                torchft_transport_device=torchft_transport_device,
                torchft_heartbeat_interval_ms=torchft_heartbeat_interval_ms,
                torchft_quorum_retries=args.torchft_quorum_retries,
                torchft_disable_init_sync=args.torchft_disable_init_sync,
                torchft_semi_sync_method=args.torchft_semi_sync_method,
                torchft_sync_every=args.torchft_sync_every,
                torchft_initial_min_replicas=args.torchft_initial_min_replicas,
                torchft_initial_wait_seconds=args.torchft_initial_wait_seconds,
                torchft_checkpoint_transport=args.torchft_checkpoint_transport,
                torchft_timeout_seconds=args.torchft_timeout_seconds,
                torchft_quorum_timeout_seconds=args.torchft_quorum_timeout_seconds,
                torchft_connect_timeout_seconds=args.torchft_connect_timeout_seconds,
                socket_ifname=args.socket_ifname,
                nccl_ib_disable=args.nccl_ib_disable,
                nccl_p2p_disable=args.nccl_p2p_disable,
                nccl_debug=args.nccl_debug,
                overlap_grad_reduce=overlap_grad_reduce,
                ddp_num_buckets=ddp_num_buckets,
                ddp_bucket_size=args.ddp_bucket_size,
                megatron_extra_args=args.megatron_extra_args.strip(),
                num_replica_groups=args.num_replica_groups,
            )
            nodes[key].write_text(script_path, script, mode=0o755)
            nodes[key].run(f"bash -lc 'rm -f {log_path} || true'")
            log_event(report, "prepare_node", node=key, script=script_path, log=log_path)

        # Launch server2 first to reduce startup skew where server1 runs far ahead
        # before server2 joins the first quorum.
        pid2 = launch(nodes["server2"], remote_paths["server2"]["script"], remote_paths["server2"]["log"], append=False)
        time.sleep(1)
        pid1 = launch(nodes["server1"], remote_paths["server1"]["script"], remote_paths["server1"]["log"], append=False)
        log_event(report, "launch_pair", server1_pid=pid1, server2_pid=pid2)
        time.sleep(3)
        alive1 = process_exists(nodes["server1"], pid1)
        alive2 = process_exists(nodes["server2"], pid2)
        log_event(report, "launch_alive_check", server1_alive=alive1, server2_alive=alive2)
        if not alive1 or not alive2:
            report["evidence"] = {
                "server1_launch_log_tail": tail_log(nodes["server1"], remote_paths["server1"]["log"]),
                "server2_launch_log_tail": tail_log(nodes["server2"], remote_paths["server2"]["log"]),
            }
            log_event(report, "fatal", message="one or more launch processes exited early")
            report["ended_at"] = now_ts()
            report_dir = Path(__file__).resolve().parent / "reports"
            report_dir.mkdir(parents=True, exist_ok=True)
            report_file = Path(args.report) if args.report else (report_dir / f"{args.run_tag}.json")
            report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print("\n===== SUMMARY =====")
            print(f"run_tag: {args.run_tag}")
            print("survivor_ok: False")
            print("recovery_ok: False")
            print(f"server1_log: {remote_paths['server1']['log']}")
            print(f"server2_log: {remote_paths['server2']['log']}")
            print(f"local_report: {report_file}")
            return 2

        warmup_ok = False
        local_sgd_step_target = max(
            1,
            (args.warmup_step + max(1, args.torchft_sync_every) - 1) // max(1, args.torchft_sync_every),
        )
        warmup_deadline = time.time() + args.warmup_timeout
        while time.time() < warmup_deadline:
            m1 = read_metrics(nodes["server1"], remote_paths["server1"]["log"])
            m2 = read_metrics(nodes["server2"], remote_paths["server2"]["log"])
            if args.torchft_semi_sync_method == "local_sgd":
                b1 = grep_count(
                    nodes["server1"],
                    remote_paths["server1"]["log"],
                    "startup barrier satisfied with participants=",
                )
                b2 = grep_count(
                    nodes["server2"],
                    remote_paths["server2"]["log"],
                    "startup barrier satisfied with participants=",
                )
                log_event(
                    report,
                    "warmup_poll",
                    server1=m1,
                    server2=m2,
                    server1_startup_barrier=b1,
                    server2_startup_barrier=b2,
                    local_sgd_step_target=local_sgd_step_target,
                )
                # Require startup barrier and sustained progress before fault injection.
                # For LocalSGD, manager step advances every sync boundary (not every iteration),
                # so we accept either iteration-based or sync-step-based warmup completion.
                progress_ready = (
                    (m1["iter"] >= args.warmup_step and m2["iter"] >= args.warmup_step)
                    or (
                        m1["step"] >= local_sgd_step_target
                        and m2["step"] >= local_sgd_step_target
                    )
                )
                if (
                    b1 >= 1
                    and b2 >= 1
                    and progress_ready
                ):
                    warmup_ok = True
                    break
            else:
                log_event(report, "warmup_poll", server1=m1, server2=m2)
                if m1["step"] >= args.warmup_step and m2["step"] >= args.warmup_step:
                    warmup_ok = True
                    break
            time.sleep(args.poll_seconds)

        if not warmup_ok:
            log_event(report, "warn", message="warmup timeout reached")
            if not args.allow_warmup_timeout:
                report["ended_at"] = now_ts()
                report_dir = Path(__file__).resolve().parent / "reports"
                report_dir.mkdir(parents=True, exist_ok=True)
                report_file = Path(args.report) if args.report else (report_dir / f"{args.run_tag}.json")
                report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print("\n===== SUMMARY =====")
                print(f"run_tag: {args.run_tag}")
                print("survivor_ok: False")
                print("recovery_ok: False")
                print("reason: warmup_not_ready")
                print(f"server1_log: {remote_paths['server1']['log']}")
                print(f"server2_log: {remote_paths['server2']['log']}")
                print(f"local_report: {report_file}")
                return 3

        pre_kill_server2 = read_metrics(nodes["server2"], remote_paths["server2"]["log"])
        log_event(report, "pre_kill_server2", metrics=pre_kill_server2)

        clean_training(nodes["server1"])
        log_event(report, "inject_failure", target="server1", method="pkill pretrain_gpt.py")

        survivor_ok = False
        survivor_deadline = time.time() + args.survivor_timeout
        while time.time() < survivor_deadline:
            m2 = read_metrics(nodes["server2"], remote_paths["server2"]["log"])
            log_event(report, "survivor_poll", server2=m2)
            if (
                m2["step"] >= pre_kill_server2["step"] + args.survivor_step_delta
                or m2["iter"] > pre_kill_server2["iter"]
            ):
                survivor_ok = True
                break
            time.sleep(args.poll_seconds)

        log_event(report, "survivor_result", success=survivor_ok)

        restart_pid = launch(
            nodes["server1"],
            remote_paths["server1"]["script"],
            remote_paths["server1"]["log"],
            append=True,
        )
        log_event(report, "restart_server1", pid=restart_pid)

        recovery_ok = False
        recovery_deadline = time.time() + args.restart_timeout
        while time.time() < recovery_deadline:
            m1 = read_metrics(nodes["server1"], remote_paths["server1"]["log"])
            m2 = read_metrics(nodes["server2"], remote_paths["server2"]["log"])
            heal_lines = grep_tail(
                nodes["server1"],
                remote_paths["server1"]["log"],
                "healing is required|recover_src_replica_rank",
                n=3,
            )
            log_event(report, "recovery_poll", server1=m1, server2=m2, healing_seen=bool(heal_lines))
            if heal_lines and (m1["step"] > 0 or m1["iter"] > 0):
                recovery_ok = True
                break
            time.sleep(args.poll_seconds)

        stability_ok = False
        fatal_pattern = (
            "got exception in recovery|Connection closed by peer|"
            "Timed out waiting for wlock|got exception waiting for work"
        )
        pre_monitor_err1 = grep_count(nodes["server1"], remote_paths["server1"]["log"], fatal_pattern)
        pre_monitor_err2 = grep_count(nodes["server2"], remote_paths["server2"]["log"], fatal_pattern)
        if recovery_ok:
            mon_start = {
                "server1": read_metrics(nodes["server1"], remote_paths["server1"]["log"]),
                "server2": read_metrics(nodes["server2"], remote_paths["server2"]["log"]),
            }
            mon_deadline = time.time() + args.post_recovery_monitor_seconds
            progress_ok = False
            stability_ok = True
            while time.time() < mon_deadline:
                m1 = read_metrics(nodes["server1"], remote_paths["server1"]["log"])
                m2 = read_metrics(nodes["server2"], remote_paths["server2"]["log"])
                alive1 = process_exists(nodes["server1"], restart_pid)
                alive2 = process_exists(nodes["server2"], pid2)
                err1 = grep_count(nodes["server1"], remote_paths["server1"]["log"], fatal_pattern)
                err2 = grep_count(nodes["server2"], remote_paths["server2"]["log"], fatal_pattern)
                has_new_error = (err1 > pre_monitor_err1) or (err2 > pre_monitor_err2)
                progress_ok = progress_ok or (
                    (m1["iter"] > mon_start["server1"]["iter"] or m1["step"] > mon_start["server1"]["step"])
                    and (m2["iter"] > mon_start["server2"]["iter"] or m2["step"] > mon_start["server2"]["step"])
                )
                log_event(
                    report,
                    "post_recovery_monitor",
                    server1=m1,
                    server2=m2,
                    server1_alive=alive1,
                    server2_alive=alive2,
                    progress_ok=progress_ok,
                    has_new_error=has_new_error,
                )
                if (not alive1) or (not alive2) or has_new_error:
                    stability_ok = False
                    break
                time.sleep(args.poll_seconds)
            if stability_ok:
                stability_ok = progress_ok

        evidence = {
            "server1_healing": grep_tail(
                nodes["server1"],
                remote_paths["server1"]["log"],
                "healing is required|recover_src_replica_rank",
                n=8,
            ),
            "server1_participants": grep_tail(
                nodes["server1"],
                remote_paths["server1"]["log"],
                "participants:",
                n=6,
            ),
            "server1_should_commit": grep_tail(
                nodes["server1"],
                remote_paths["server1"]["log"],
                "should_commit",
                n=8,
            ),
            "server2_participants": grep_tail(
                nodes["server2"],
                remote_paths["server2"]["log"],
                "participants:",
                n=6,
            ),
            "server2_should_commit": grep_tail(
                nodes["server2"],
                remote_paths["server2"]["log"],
                "should_commit",
                n=8,
            ),
            "server1_metrics": read_metrics(nodes["server1"], remote_paths["server1"]["log"]),
            "server2_metrics": read_metrics(nodes["server2"], remote_paths["server2"]["log"]),
        }
        final_success = survivor_ok and recovery_ok and stability_ok
        log_event(
            report,
            "final_result",
            survivor_ok=survivor_ok,
            recovery_ok=recovery_ok,
            stability_ok=stability_ok,
            final_success=final_success,
            server1_metrics=evidence["server1_metrics"],
            server2_metrics=evidence["server2_metrics"],
        )
        report["evidence"] = evidence
        report["remote_paths"] = remote_paths

        if args.cleanup_after:
            clean_training(nodes["server1"])
            clean_training(nodes["server2"])
            log_event(report, "cleanup_after", done=True)

        report["ended_at"] = now_ts()

        report_dir = Path(__file__).resolve().parent / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_file = Path(args.report) if args.report else (report_dir / f"{args.run_tag}.json")
        report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n===== SUMMARY =====")
        print(f"run_tag: {args.run_tag}")
        print(f"survivor_ok: {survivor_ok}")
        print(f"recovery_ok: {recovery_ok}")
        print(f"stability_ok: {stability_ok}")
        print(f"final_success: {final_success}")
        print(f"server1_log: {remote_paths['server1']['log']}")
        print(f"server2_log: {remote_paths['server2']['log']}")
        print(f"local_report: {report_file}")

        return 0 if final_success else 2
    finally:
        for node in nodes.values():
            node.close()


if __name__ == "__main__":
    sys.exit(main())
