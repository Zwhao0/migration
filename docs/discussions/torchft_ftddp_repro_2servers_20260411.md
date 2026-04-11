# Megatron + TorchFT FT-DDP Two-Server Repro Guide (2026-04-11)

This document is the reproducible experiment guide for this fork.

## 1. Goal

Run Megatron training with TorchFT FT-DDP semantics on two servers:

1. Both replicas train in sync under normal condition.
2. Kill one replica process.
3. Surviving replica continues training.
4. Restart failed replica.
5. Failed replica heals by loading state from the surviving replica, then both continue in sync.

## 2. Tested Code Version

1. Repository: `https://github.com/Zwhao0/migration.git`
2. Branch: `codex/ft-next-20260410`
3. Commit: `0c938b8a4baefc3468ddafa3d41ffd716d9db0bc`

## 3. Machine Topology

1. `server1`
: internal IP `172.16.50.1`, SSH `47.116.120.112:6421`
2. `server2`
: internal IP `172.16.50.2`, SSH `47.116.120.112:6422`
3. Lighthouse runs on `server1:29510`

## 4. One-Time Environment Setup (Both Servers)

Run on both `server1` and `server2`:

```bash
cd /home/sdn
git clone https://github.com/Zwhao0/migration.git
cd migration
git checkout codex/ft-next-20260410
git reset --hard 0c938b8a4baefc3468ddafa3d41ffd716d9db0bc
```

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda create -n torchft_py310 python=3.10 -y
conda activate torchft_py310
pip install --upgrade pip
pip install -e .
```

Check TorchFT binaries:

```bash
python -c "import torchft; print('torchft ok')"
which torchft_lighthouse
```

If `torchft_lighthouse` is missing:

```bash
git clone https://github.com/meta-pytorch/torchft.git /home/sdn/torchft_src_py310
pip install -e /home/sdn/torchft_src_py310
which torchft_lighthouse
```

## 5. Start Lighthouse (server1 only)

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate torchft_py310
pkill -9 -f torchft_lighthouse || true
nohup torchft_lighthouse \
  --bind "[::]:29510" \
  --min_replicas 1 \
  --quorum_tick_ms 300 \
  --join_timeout_ms 10000 \
  --heartbeat_timeout_ms 1000 \
  > /home/sdn/migration/logs/lighthouse_live.log 2>&1 < /dev/null &
```

Verify:

```bash
pgrep -af torchft_lighthouse
ss -lntp | grep 29510
tail -n 30 /home/sdn/migration/logs/lighthouse_live.log
```

## 6. Start Training (Both Servers)

Use the same run tag on both:

```bash
export RUN_TAG=ft_repro_20260411
source ~/anaconda3/etc/profile.d/conda.sh
conda activate torchft_py310
cd /home/sdn/migration
```

### 6.1 server1 (replica0)

```bash
export TORCHFT_LIGHTHOUSE=http://172.16.50.1:29510
export REPLICA_GROUP_ID=0
export NUM_REPLICA_GROUPS=2
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

nohup python -m torch.distributed.run --nnodes 1 --nproc_per_node 1 \
  --max_restarts 0 \
  --master_addr 172.16.50.1 --master_port 31031 pretrain_gpt.py \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 50304 \
  --num-layers 8 --hidden-size 768 --num-attention-heads 12 --seq-length 512 --max-position-embeddings 512 \
  --micro-batch-size 1 --global-batch-size 4 --train-iters 2200 \
  --lr 0.0001 --min-lr 0.0001 --lr-decay-style constant --log-interval 10 --bf16 \
  --save /tmp/meg-ckpt-${RUN_TAG}-r0 --save-interval 40 --eval-iters 0 --eval-interval 100 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --distributed-backend gloo \
  --transformer-impl local --no-persist-layer-norm --no-masked-softmax-fusion --no-bias-gelu-fusion --no-bias-dropout-fusion --no-gradient-accumulation-fusion \
  --enable-torchft --torchft-min-replicas 1 --torchft-process-group gloo --torchft-transport-device cpu \
  --torchft-checkpoint-transport http --torchft-wrap-optimizer \
  --torchft-step-data-checkpoint-dir /tmp/torchft-step-data \
  --torchft-heartbeat-interval-ms 250 --torchft-quorum-retries 1 \
  --torchft-initial-min-replicas 2 --torchft-initial-wait-seconds 300 \
  --torchft-semi-sync-method none --torchft-sync-every 8 \
  --torchft-store-addr 172.16.50.1 --torchft-store-port 31031 \
  --torchft-manager-port 31000 --torchft-timeout-seconds 180 --torchft-quorum-timeout-seconds 120 --torchft-connect-timeout-seconds 60 \
  > /home/sdn/migration/logs/${RUN_TAG}_replica0.log 2>&1 < /dev/null &
```

### 6.2 server2 (replica1)

```bash
export TORCHFT_LIGHTHOUSE=http://172.16.50.1:29510
export REPLICA_GROUP_ID=1
export NUM_REPLICA_GROUPS=2
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

nohup python -m torch.distributed.run --nnodes 1 --nproc_per_node 1 \
  --max_restarts 0 \
  --master_addr 172.16.50.2 --master_port 31032 pretrain_gpt.py \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 50304 \
  --num-layers 8 --hidden-size 768 --num-attention-heads 12 --seq-length 512 --max-position-embeddings 512 \
  --micro-batch-size 1 --global-batch-size 4 --train-iters 2200 \
  --lr 0.0001 --min-lr 0.0001 --lr-decay-style constant --log-interval 10 --bf16 \
  --save /tmp/meg-ckpt-${RUN_TAG}-r1 --save-interval 40 --eval-iters 0 --eval-interval 100 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --distributed-backend gloo \
  --transformer-impl local --no-persist-layer-norm --no-masked-softmax-fusion --no-bias-gelu-fusion --no-bias-dropout-fusion --no-gradient-accumulation-fusion \
  --enable-torchft --torchft-min-replicas 1 --torchft-process-group gloo --torchft-transport-device cpu \
  --torchft-checkpoint-transport http --torchft-wrap-optimizer \
  --torchft-step-data-checkpoint-dir /tmp/torchft-step-data \
  --torchft-heartbeat-interval-ms 250 --torchft-quorum-retries 1 \
  --torchft-initial-min-replicas 2 --torchft-initial-wait-seconds 300 \
  --torchft-semi-sync-method none --torchft-sync-every 8 \
  --torchft-store-addr 172.16.50.2 --torchft-store-port 31032 \
  --torchft-manager-port 31001 --torchft-timeout-seconds 180 --torchft-quorum-timeout-seconds 120 --torchft-connect-timeout-seconds 60 \
  > /home/sdn/migration/logs/${RUN_TAG}_replica1.log 2>&1 < /dev/null &
```

## 7. Observe Live Behavior

Use fixed file names or set `RUN_TAG` first.

```bash
# server1
tail -f /home/sdn/migration/logs/${RUN_TAG}_replica0.log

# server2
tail -f /home/sdn/migration/logs/${RUN_TAG}_replica1.log
```

Step monitor:

```bash
# server1
watch -n 2 "grep -oP 'step \\K[0-9]+' /home/sdn/migration/logs/${RUN_TAG}_replica0.log | tail -1"

# server2
watch -n 2 "grep -oP 'step \\K[0-9]+' /home/sdn/migration/logs/${RUN_TAG}_replica1.log | tail -1"
```

## 8. Fault Injection and Recovery

### 8.1 Inject failure (kill server1 training)

On `server1`:

```bash
pkill -9 -f pretrain_gpt.py
```

Expected immediately:

1. `server1` log stops.
2. `server2` step keeps increasing.

### 8.2 Recover server1

Restart `server1` with the same command as section 6.1, but set:

1. `--torchft-initial-min-replicas 1`

This shortens restart blocking and allows rejoin from the survivor.

Expected logs on `server1`:

1. `healing is required step=0, max_step=...`
2. `fetching checkpoint from .../checkpoint/<step>/full`
3. then `participants` shows both replicas and steps converge.

## 9. Expected Experiment Phenomena

1. During healthy period: both logs show `participants` with 2 members and near-equal steps.
2. After kill: survivor continues, failed node pauses.
3. During recovery: restarted node may briefly show `step=0` while healing.
4. After recovery: restarted node jumps near survivor step and re-enters 2-participant quorum.
5. `should_commit=True` appears again on both replicas when sync is restored.
6. `lm loss` should generally trend down over time.

## 10. Quick Validation Commands

```bash
# server1
grep -n "healing is required\\|fetching checkpoint\\|participants:\\|should_commit" /home/sdn/migration/logs/${RUN_TAG}_replica0.log | tail -n 40

# server2
grep -n "participants:\\|should_commit" /home/sdn/migration/logs/${RUN_TAG}_replica1.log | tail -n 40
```

## 11. Stop Experiment

Run on both servers:

```bash
pkill -9 -f pretrain_gpt.py || true
pkill -9 -f torch.distributed.run || true
```

Optional stop lighthouse on `server1`:

```bash
pkill -9 -f torchft_lighthouse || true
```

## 12. Notes

1. This release is reproducible and validated as an experimental FT-DDP integration.
2. Recommended release label: `alpha`.
3. Main value is fault tolerance and recovery correctness, not guaranteed peak throughput.
