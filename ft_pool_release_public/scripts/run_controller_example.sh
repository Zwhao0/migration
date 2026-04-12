#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_controller_example.sh configs/cluster.json ft_pool_demo_001

CONFIG_PATH="${1:-configs/cluster.json}"
RUN_TAG="${2:-ft_pool_demo_001}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config file not found: $CONFIG_PATH"
  exit 2
fi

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

