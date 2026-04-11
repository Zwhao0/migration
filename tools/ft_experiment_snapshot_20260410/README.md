# Megatron + TorchFT Fault-Tolerance Experiment (2 machines)

## 1) Prerequisites

- Local machine can SSH to:
  - `47.116.120.112:6421` (`server1`)
  - `47.116.120.112:6422` (`server2`)
- Remote user: `sdn`
- Python env on local machine has `paramiko`:

```powershell
python -m pip install --upgrade paramiko
```

Optional (recommended): set passwords as env vars instead of hardcoding in script defaults.

```powershell
$env:FT_PWD_SERVER1="your_server1_password"
$env:FT_PWD_SERVER2="your_server2_password"
```

## 2) One-Click Proof Run

From local path `E:\zhuomian\mega_torch`:

```powershell
python .\ft_experiment\run_ft_fault_tolerance_proof.py `
  --run-tag ft_proof_demo `
  --start-lighthouse-if-missing
```

What it does automatically:

1. Checks/starts lighthouse on `server1:29510`.
2. Cleans stale training on both machines.
3. Starts replica0 on `server1`, replica1 on `server2`.
4. Kills `server1` process (fault injection).
5. Verifies `server2` still advances.
6. Restarts `server1`.
7. Verifies recovery lines (`healing is required`, `recover_src_replica_rank`) and resumed quorum with both participants.
8. Writes local report JSON to:
   - `E:\zhuomian\mega_torch\ft_experiment\reports\<run-tag>.json`

Exit code:

- `0`: proof passed (`survivor_ok=true` and `recovery_ok=true`)
- `2`: experiment completed but proof conditions not fully met

Stability note:
- Script now defaults to `--distributed-backend gloo` for higher reproducibility on these two 1-GPU machines.
- If you want to try NCCL path, add `--distributed-backend nccl` explicitly.
- TorchFT transport can now be selected independently via:
  - `--torchft-process-group {auto,gloo,nccl}`
  - `--torchft-transport-device {auto,cpu,cuda}`

## 2.1) More Realistic (Slower, Clearer Logs)

Use a heavier 1-GPU profile and less frequent logging:

```powershell
python .\ft_experiment\run_ft_fault_tolerance_proof.py `
  --run-tag ft_realistic_demo `
  --start-lighthouse-if-missing `
  --profile realistic `
  --train-iters 8000 `
  --warmup-step 80 `
  --survivor-step-delta 12
```

Notes:
- `--profile realistic` uses a larger model/sequence than `fast` profile.
- Log frequency is reduced (`log-interval=10` by default in this profile).
- You can still override specific knobs, e.g. `--seq-length 384 --log-interval 20`.

## 2.2) Performance-Oriented Profile (Stable)

Use this first if you want better throughput but still keep high reproducibility:

```powershell
python .\ft_experiment\run_ft_fault_tolerance_proof.py `
  --run-tag ft_perf_demo `
  --start-lighthouse-if-missing `
  --profile perf `
  --distributed-backend gloo `
  --torchft-process-group gloo `
  --torchft-transport-device cpu `
  --train-iters 8000 `
  --warmup-step 80 `
  --survivor-step-delta 12 `
  --lighthouse-quorum-tick-ms 300
```

Notes:
- `perf` profile increases effective workload while reducing log noise (`log-interval=50` by default).
- This mode keeps TorchFT FT behavior and usually reproduces more reliably on 1-GPU-per-node setups.

## 2.3) Aggressive Performance Attempt (NCCL + CUDA)

If your cross-node NCCL path is stable, you can try:

```powershell
python .\ft_experiment\run_ft_fault_tolerance_proof.py `
  --run-tag ft_perf_nccl_demo `
  --start-lighthouse-if-missing `
  --profile perf `
  --distributed-backend nccl `
  --torchft-process-group nccl `
  --torchft-transport-device cuda `
  --train-iters 8000 `
  --warmup-step 80 `
  --survivor-step-delta 12
```

## 3) Live Status Check

```powershell
python .\ft_experiment\check_ft_live.py --run-tag ft_proof_demo
```

This prints for each server:

- latest `step`
- latest `iter`
- latest `participants` line
- latest `should_commit` line
- running `pretrain_gpt.py` processes

## 4) Manual Verification Commands (directly on servers)

### server1

```bash
grep -n "healing is required\|recover_src_replica_rank" /home/sdn/migration/logs/ft_proof_demo_replica0.log | tail -n 5
grep -n "participants:" /home/sdn/migration/logs/ft_proof_demo_replica0.log | tail -n 5
grep -n "should_commit" /home/sdn/migration/logs/ft_proof_demo_replica0.log | tail -n 5
grep -oP 'step \K[0-9]+' /home/sdn/migration/logs/ft_proof_demo_replica0.log | tail -1
```

### server2

```bash
grep -n "participants:" /home/sdn/migration/logs/ft_proof_demo_replica1.log | tail -n 5
grep -n "should_commit" /home/sdn/migration/logs/ft_proof_demo_replica1.log | tail -n 5
grep -oP 'step \K[0-9]+' /home/sdn/migration/logs/ft_proof_demo_replica1.log | tail -1
```

## 5) Cleanup (optional)

Re-run proof script with cleanup:

```powershell
python .\ft_experiment\run_ft_fault_tolerance_proof.py `
  --run-tag ft_proof_cleanup `
  --start-lighthouse-if-missing `
  --cleanup-after
```
