# Megatron + TorchFT 容错数据并行实验手册（快照）

- 日期: 2026-04-10
- 工作目录: `E:\zhuomian\mega_torch`

## 结论速记

1. 底层训练框架是 Megatron-LM（入口 `pretrain_gpt.py`）。
2. 当前实现是 TorchFT 的 FT-DDP 语义（容错数据并行）。
3. 不加 `--enable-torchft` 时，仍可走原生 Megatron 静态 DP。
4. FT-DDP 重点是容错与恢复，不保证吞吐一定高于原生 DP。

## 最稳复现命令（推荐）

在本机 PowerShell 执行：

```powershell
python .\ft_experiment\run_ft_fault_tolerance_proof.py `
  --run-tag ft_stable_repro_20260410 `
  --start-lighthouse-if-missing `
  --profile realistic `
  --distributed-backend gloo `
  --torchft-process-group gloo `
  --torchft-transport-device cpu `
  --train-iters 8000 `
  --warmup-step 80 `
  --survivor-step-delta 12 `
  --lighthouse-quorum-tick-ms 300
```

## 性能模式（稳定版）

```powershell
python .\ft_experiment\run_ft_fault_tolerance_proof.py `
  --run-tag ft_perf_stable_20260410 `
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

## 性能模式（激进版，可选）

```powershell
python .\ft_experiment\run_ft_fault_tolerance_proof.py `
  --run-tag ft_perf_nccl_20260410 `
  --start-lighthouse-if-missing `
  --profile perf `
  --distributed-backend nccl `
  --torchft-process-group nccl `
  --torchft-transport-device cuda `
  --train-iters 8000 `
  --warmup-step 80 `
  --survivor-step-delta 12
```

## 结果判定

1. 结束后看到 `survivor_ok: True` 与 `recovery_ok: True`。
2. 报告文件：`ft_experiment/reports/<run-tag>.json`。

## 服务器人工检查

`server1`：

```bash
grep -n "healing is required\|recover_src_replica_rank" /home/sdn/migration/logs/<run-tag>_replica0.log | tail -5
grep -n "participants:" /home/sdn/migration/logs/<run-tag>_replica0.log | tail -5
grep -n "should_commit" /home/sdn/migration/logs/<run-tag>_replica0.log | tail -5
```

`server2`：

```bash
grep -n "participants:" /home/sdn/migration/logs/<run-tag>_replica1.log | tail -5
grep -n "should_commit" /home/sdn/migration/logs/<run-tag>_replica1.log | tail -5
```

## 原生 DP 对照

去掉 `--enable-torchft` 相关参数即可测试原生 Megatron DP。该模式下单点故障通常会中断训练，需要依赖 checkpoint 重启。
