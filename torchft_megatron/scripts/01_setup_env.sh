#!/usr/bin/env bash
set -euo pipefail

# 01) Install base dependencies and create conda env
# Usage:
#   bash scripts/01_setup_env.sh

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda not found. Install Miniconda/Anaconda first."
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$ROOT_DIR/env/conda_torchft_py310.yml"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda env create -f "$ENV_FILE" || conda env update -f "$ENV_FILE"
conda activate torchft_py310

pip install -r "$ROOT_DIR/env/requirements_controller.txt"

echo "[OK] env ready: torchft_py310"
