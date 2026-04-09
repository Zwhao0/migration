#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <pretrain-script> [megatron-args...]"
  echo "Example: $0 pretrain_gpt.py --num-layers 4 --hidden-size 1024 ..."
  exit 1
fi

PRETRAIN_SCRIPT="$1"
shift

if [[ -z "${TORCHFT_LIGHTHOUSE:-}" ]]; then
  echo "TORCHFT_LIGHTHOUSE must be set, e.g. http://host:29510"
  exit 1
fi

if [[ -z "${REPLICA_GROUP_ID:-}" ]]; then
  echo "REPLICA_GROUP_ID must be set (unique per replica group)."
  exit 1
fi

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29501}"
TORCHFT_MIN_REPLICAS="${TORCHFT_MIN_REPLICAS:-1}"
TORCHFT_TIMEOUT_SECONDS="${TORCHFT_TIMEOUT_SECONDS:-120}"
TORCHFT_QUORUM_TIMEOUT_SECONDS="${TORCHFT_QUORUM_TIMEOUT_SECONDS:-180}"
TORCHFT_CONNECT_TIMEOUT_SECONDS="${TORCHFT_CONNECT_TIMEOUT_SECONDS:-60}"

exec torchrun \
  --nnodes 1 \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  "${PRETRAIN_SCRIPT}" \
  --enable-torchft \
  --torchft-min-replicas "${TORCHFT_MIN_REPLICAS}" \
  --torchft-timeout-seconds "${TORCHFT_TIMEOUT_SECONDS}" \
  --torchft-quorum-timeout-seconds "${TORCHFT_QUORUM_TIMEOUT_SECONDS}" \
  --torchft-connect-timeout-seconds "${TORCHFT_CONNECT_TIMEOUT_SECONDS}" \
  "$@"
