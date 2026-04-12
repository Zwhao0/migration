#!/usr/bin/env bash
set -euo pipefail

# 04) Optional manual fault injection (if auto injection disabled)
# Usage:
#   bash scripts/04_inject_fault.sh server1 31000

NODE_NAME="${1:?node name required}"
MANAGER_PORT="${2:?manager port required}"

pkill -9 -f "pretrain_gpt.py.*--torchft-manager-port ${MANAGER_PORT}" || true
echo "[OK] injected fault on ${NODE_NAME}"
