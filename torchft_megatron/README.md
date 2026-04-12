# torchft_megatron

这是一个可从 0 开始复现的 **Megatron + TorchFT 容错训练实验包**，目标流程是：

1. `server1 + server2` 同步训练。
2. 到达指定 step 后自动随机故障注入（杀掉 server1 或 server2 其中之一）。
3. `server11` 作为备用节点自动接管故障副本组。
4. 新组合继续训练，并在控制台输出恢复与追平日志。

---

## 1. 目录说明

- `controller/pool_controller.py`：主控制器（启动、监控、故障判断、备用接管）
- `controller/node_agent.py`：节点 Agent（心跳 + 训练进程状态）
- `configs/cluster.example.json`：三机配置模板
- `env/conda_torchft_py310.yml`：conda 环境定义
- `scripts/01_setup_env.sh`：环境创建脚本
- `scripts/02_fetch_sources.sh`：源码下载脚本（Megatron 集成分支 + upstream 对照）
- `scripts/03_run_3node_live.sh`：三机实时日志实验脚本

---

## 2. 从 0 开始的完整环境配置

> 每台服务器都做一次。

### 2.1 安装 Conda（如果还没有）

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
bash miniconda.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/etc/profile.d/conda.sh
conda init bash
```

重新登录 shell 后继续。

### 2.2 拉取本项目

```bash
git clone --branch codex/torchft-megatron-exp https://github.com/Zwhao0/migration.git
cd migration/torchft_megatron
```

### 2.3 创建实验环境

```bash
bash scripts/01_setup_env.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate torchft_py310
```

### 2.4 安装 PyTorch（按你的 CUDA 版本选一个）

CUDA 12.1 示例：

```bash
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
```

CUDA 12.4 示例：

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio
```

### 2.5 下载训练源码（一次即可）

```bash
bash scripts/02_fetch_sources.sh /data/work
```

下载完成后，实验工作目录通常为：

```bash
/data/work/migration
```

把 `configs/cluster.json` 里的 `training.workdir` 改成这个目录。

---

## 3. 集群配置

```bash
cp configs/cluster.example.json configs/cluster.json
```

你需要填写：

- 三台机器的 SSH 信息（`host/port/user`）
- 三台机器内网 IP（`internal_ip`）
- 训练端口（`master_port/manager_port`）
- active pair（默认 server1/server2）
- standby pool（默认 server11）
- `training.workdir`（第 2.5 步的路径）

设置密码环境变量（控制器所在机器执行）：

```bash
export S1_PASS='***'
export S2_PASS='***'
export S11_PASS='***'
```

---

## 4. 运行三机实验（实时日志输出）

在控制器机器（建议 server2）执行：

```bash
cd /path/to/migration/torchft_megatron
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate torchft_py310
bash scripts/03_run_3node_live.sh configs/cluster.json ft_live_demo_001
```

该命令是前台运行，控制台会持续输出：

- 两台 active 训练日志
- 故障注入日志
- 故障确认日志
- 备用机启动与追平日志
- 恢复耗时统计

---

## 5. 如何故障注入

### 自动注入（默认）

`03_run_3node_live.sh` 默认 `--inject-random-failure-step 20`，到 step>=20 自动随机 kill active_pair 的一台。

### 手工注入

如果你要手工测试，把运行命令改为 `--inject-random-failure-step -1`，然后在故障机器执行：

```bash
pkill -9 -f pretrain_gpt.py
```

---

## 6. 如何判断实验成功

控制器输出出现以下关键行即可判定：

- `initial pair ready`
- `injecting random failure`（自动注入时）
- `failure confirmed`
- `starting standby replacement`
- `replacement caught up`
- `timing: detect_latency_seconds=...`
- `timing: replacement_catchup_seconds=...`

---

## 7. 常见问题

### Q1: 报错 `Unable to find address for: eno5`

网卡名写死导致。当前控制器会自动根据 peer IP 计算 `GLOO_SOCKET_IFNAME`，不要手工写固定网卡名。

### Q2: 第一步很慢

第一次包含进程初始化、Torch distributed 建组、quorum 建立和首轮同步，通常明显慢于后续 step。

### Q3: 备用机恢复期间，存活机是否继续训练

TorchFT 在恢复/重组窗口会发生 quorum 重配置，出现短暂停顿属于预期，随后恢复提交。

---

## 8. 一条命令复现（汇总）

```bash
git clone --branch codex/torchft-megatron-exp https://github.com/Zwhao0/migration.git
cd migration/torchft_megatron
bash scripts/01_setup_env.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate torchft_py310
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
bash scripts/02_fetch_sources.sh /data/work
cp configs/cluster.example.json configs/cluster.json
# 编辑 cluster.json + export S1_PASS/S2_PASS/S11_PASS
bash scripts/03_run_3node_live.sh configs/cluster.json ft_live_demo_001
```
