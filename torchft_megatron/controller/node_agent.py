#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import time
from urllib import request


def process_alive(manager_port: int) -> bool:
    cmd = (
        "bash -lc "
        f"\"ps -ef | egrep 'pretrain_gpt.py.*--torchft-manager-port {manager_port}|torch.distributed.run' "
        "| egrep -v 'egrep|grep' >/dev/null\""
    )
    rc = subprocess.call(cmd, shell=True)
    return rc == 0


def post_json(url: str, payload: dict) -> None:
    body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    req = request.Request(
        url=url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=3) as resp:
        resp.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-name", required=True)
    ap.add_argument("--manager-port", type=int, required=True)
    ap.add_argument("--controller-url", required=True)
    ap.add_argument("--interval-ms", type=int, default=500)
    args = ap.parse_args()

    host = socket.gethostname()
    interval = max(100, args.interval_ms) / 1000.0

    while True:
        payload = {
            "node_name": args.node_name,
            "hostname": host,
            "manager_port": args.manager_port,
            "process_alive": process_alive(args.manager_port),
            "agent_ts": time.time(),
        }
        try:
            post_json(args.controller_url, payload)
        except Exception:
            pass
        time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())

