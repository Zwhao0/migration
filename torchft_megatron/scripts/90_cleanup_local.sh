#!/usr/bin/env bash
set -euo pipefail

# 90) cleanup local leftovers
pkill -9 -f pretrain_gpt.py || true
pkill -9 -f torch.distributed.run || true
pkill -9 -f torchft_lighthouse || true
pkill -9 -f node_agent.py || true
echo "[OK] local cleanup done"
