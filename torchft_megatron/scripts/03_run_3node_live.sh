#!/usr/bin/env bash
set -euo pipefail

# 03) Run 3-node experiment with live logs
# Usage:
#   export S1_PASS='...'; export S2_PASS='...'; export S11_PASS='...'
#   bash scripts/03_run_3node_live.sh configs/cluster.json ft_demo_001

CONFIG_PATH="${1:-configs/cluster.json}"
RUN_TAG="${2:-ft_demo_001}"

python controller/pool_controller.py \
  --config "$CONFIG_PATH" \
  --run-tag "$RUN_TAG" \
  --enable-agent-heartbeat \
  --strict-failure-detection \
  --inject-random-failure-step 20 \
  --distributed-backend gloo \
  --torchft-process-group gloo \
  --torchft-transport-device cpu \
  --torchft-checkpoint-transport pg
