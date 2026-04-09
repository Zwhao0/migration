# Megatron-LM + TorchFT (Experimental)

This folder documents an experimental integration of torchft into Megatron-LM.

## What Is Implemented

- torchft manager lifecycle in Megatron (`--enable-torchft`)
- per-step quorum on train-step start
- commit gate before `optimizer.step()` (`should_commit`)
- live recovery hooks for:
  - model state
  - optimizer state
  - optimizer scheduler state
  - selected runtime counters (`iteration`, consumed/skipped samples)
  - dataloader state (best effort, only when iterator supports `state_dict/load_state_dict`)
- lighthouse monitoring helper:
  - [`tools/torchft/lighthouse_monitor.py`](../../tools/torchft/lighthouse_monitor.py)

## Failure-Tolerance Behavior

With `--torchft-min-replicas 1`, if one replica group fails:

1. surviving replica groups continue committing steps
2. a newly started replacement group can heal from the latest live state of a healthy group

This follows torchft lighthouse + manager recovery semantics.

## Prerequisites

1. Install torchft in your Megatron environment.
2. Launch one lighthouse process that is reachable by all replica groups.
3. Run one Megatron process group per replica group (for example, one per machine).

## 2-Machine Example

Machine A and Machine B each run a Megatron replica group (same model + config).

Helper scripts:

- `examples/torchft/launch_lighthouse.sh`
- `examples/torchft/launch_replica.sh`

### 1) Start lighthouse (on any reachable host)

```bash
torchft_lighthouse --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000
```

### 2) Start replica group 0 (Machine A)

```bash
export TORCHFT_LIGHTHOUSE=http://<LIGHTHOUSE_HOST>:29510
export REPLICA_GROUP_ID=0

torchrun --nnodes 1 --nproc_per_node <LOCAL_GPUS> --master_addr <A_HOST> --master_port 29501 \
  pretrain_gpt.py \
  --enable-torchft \
  --torchft-min-replicas 1 \
  --torchft-timeout-seconds 120 \
  --torchft-quorum-timeout-seconds 180 \
  ... <your normal Megatron args> ...
```

### 3) Start replica group 1 (Machine B)

```bash
export TORCHFT_LIGHTHOUSE=http://<LIGHTHOUSE_HOST>:29510
export REPLICA_GROUP_ID=1

torchrun --nnodes 1 --nproc_per_node <LOCAL_GPUS> --master_addr <B_HOST> --master_port 29501 \
  pretrain_gpt.py \
  --enable-torchft \
  --torchft-min-replicas 1 \
  --torchft-timeout-seconds 120 \
  --torchft-quorum-timeout-seconds 180 \
  ... <your normal Megatron args> ...
```

### 4) Observe lighthouse health

```bash
python tools/torchft/lighthouse_monitor.py --lighthouse http://<LIGHTHOUSE_HOST>:29510
```

### 5) Fault injection

Kill one replica group process (for example on Machine A).  
Machine B should keep stepping (because `min_replicas=1`).

### 6) Recovery

Restart Machine A with the same `REPLICA_GROUP_ID=0`.  
The restarted group should heal by fetching live state from the healthy group, then rejoin commits.

## Notes and Limits

- This is experimental integration intended for research validation.
- Dataloader recovery is only available when the iterator supports explicit state APIs.
- Keep `--torchft-quorum-timeout-seconds` larger than worst-case train-step duration.
- For production-grade operation, run lighthouse on dedicated stable infrastructure.
