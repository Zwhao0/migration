#!/usr/bin/env bash
set -euo pipefail

# 02) Fetch source code for reproducible training stack
# Usage:
#   bash scripts/02_fetch_sources.sh /data/work

WORK_ROOT="${1:-$HOME/work}"
mkdir -p "$WORK_ROOT"
cd "$WORK_ROOT"

# A. Clone your integrated Megatron + TorchFT branch
if [ ! -d migration ]; then
  git clone --branch codex/torchft-megatron-exp https://github.com/Zwhao0/migration.git migration
fi

# B. Clone TorchFT upstream (for reference / optional comparison)
if [ ! -d torchft_upstream ]; then
  git clone https://github.com/meta-pytorch/torchft.git torchft_upstream
fi

# C. Clone TorchTitan upstream (for reference / optional comparison)
if [ ! -d torchtitan_upstream ]; then
  git clone https://github.com/pytorch/torchtitan.git torchtitan_upstream
fi

echo "[OK] sources ready under: $WORK_ROOT"
