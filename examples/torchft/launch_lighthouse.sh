#!/usr/bin/env bash
set -euo pipefail

MIN_REPLICAS="${MIN_REPLICAS:-1}"
QUORUM_TICK_MS="${QUORUM_TICK_MS:-100}"
JOIN_TIMEOUT_MS="${JOIN_TIMEOUT_MS:-10000}"
HEARTBEAT_TIMEOUT_MS="${HEARTBEAT_TIMEOUT_MS:-1000}"
LIGHTHOUSE_PORT="${LIGHTHOUSE_PORT:-29510}"

exec torchft_lighthouse \
  --bind "[::]:${LIGHTHOUSE_PORT}" \
  --min_replicas "${MIN_REPLICAS}" \
  --quorum_tick_ms "${QUORUM_TICK_MS}" \
  --join_timeout_ms "${JOIN_TIMEOUT_MS}" \
  --heartbeat_timeout_ms "${HEARTBEAT_TIMEOUT_MS}"
