#!/usr/bin/env python
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Poll a torchft lighthouse and print healthy replica groups."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any


def _member_to_dict(member: Any) -> dict[str, Any]:
    data = getattr(member, "data", None)
    return {
        "replica_id": getattr(member, "replica_id", "<unknown>"),
        "address": getattr(member, "address", None),
        "data": data,
    }


def _snapshot(client: Any, probe_id: str, timeout_s: float) -> dict[str, Any]:
    quorum = client.quorum(
        replica_id=probe_id,
        timeout=timedelta(seconds=timeout_s),
    )
    members = [_member_to_dict(member) for member in quorum.participants]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "participant_count": len(members),
        "participants": members,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor torchft lighthouse membership.")
    parser.add_argument(
        "--lighthouse",
        required=True,
        help="Lighthouse address, e.g. http://127.0.0.1:29510",
    )
    parser.add_argument(
        "--connect-timeout-seconds",
        type=float,
        default=5.0,
        help="RPC connect timeout.",
    )
    parser.add_argument(
        "--quorum-timeout-seconds",
        type=float,
        default=3.0,
        help="Per poll timeout for quorum requests.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=2.0,
        help="Polling interval. Use 0 for one-shot mode.",
    )
    parser.add_argument(
        "--probe-id",
        default="lighthouse-monitor",
        help="Replica id used by the monitor for quorum probing.",
    )
    args = parser.parse_args()

    try:
        from torchft.coordination import LighthouseClient
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "torchft is required for lighthouse monitoring. "
            "Install torchft-nightly (or torchft from source)."
        ) from exc

    client = LighthouseClient(
        addr=args.lighthouse,
        connect_timeout=timedelta(seconds=args.connect_timeout_seconds),
    )

    if args.interval_seconds <= 0:
        print(json.dumps(_snapshot(client, args.probe_id, args.quorum_timeout_seconds), indent=2))
        return

    while True:
        print(json.dumps(_snapshot(client, args.probe_id, args.quorum_timeout_seconds), indent=2))
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
