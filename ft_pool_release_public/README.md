# FT GPU Pool（Megatron + TorchFT）公开复现实验版

本项目是一个最小化的容错训练控制层，目标是复现以下流程：

1. 两台训练机组成 FT-DDP 活跃对（A/B）。
2. 第三台作为备用机（Standby）。
3. 活跃节点故障后，控制器自动检测并拉起备用机接管同一 `replica_id`。
4. 备用机从存活节点恢复状态后继续训练。

本仓库不包含任何个人电脑、服务器、账号、密码信息。

## 1. 项目结构

- `controller/pool_controller.py`：主控制器（启动训练、检测故障、拉起备用、计时输出）
- `controller/node_agent.py`：节点 Agent（心跳 + 训练进程状态上报）
- `configs/cluster.example.json`：集群配置模板（需复制为 `cluster.json`）
- `scripts/run_controller_example.sh`：一键示例启动脚本

## 2. 环境准备

每台服务器都需具备：

- 可运行 Megatron + TorchFT 的 Python 环境（示例：`conda activate torchft_py310`）
- 控制机环境额外需要：
  - `paramiko`
  - 可选 `etcd3`（若使用 etcd 状态存储）

示例：

```bash
cd /path/to/your/project
source ~/anaconda3/etc/profile.d/conda.sh
conda activate torchft_py310
pip install -U paramiko
```

可选 etcd：

```bash
pip install -U etcd3
```

## 3. 配置两台训练机 + 一台备用机

```bash
cp configs/cluster.example.json configs/cluster.json
```

编辑 `configs/cluster.json`：

- `nodes`：填写三台机器 SSH 信息与内网训练地址
- `active_pair`：两个活跃训练节点
- `standby_pool`：备用节点列表
- `lighthouse`：Lighthouse 所在节点与端口
- `training`：Megatron 启动目录、conda 激活命令、训练参数

密码不要写入配置文件，使用环境变量：

```bash
export S1_PASS='***'
export S2_PASS='***'
export S11_PASS='***'
```

## 4. 两机训练 + 备用机接管实验

在控制机执行（建议放在 `active_pair` 其中一台）：

```bash
bash scripts/run_controller_example.sh configs/cluster.json ft_pool_demo_001
```

等价手动命令：

```bash
python controller/pool_controller.py \
  --config configs/cluster.json \
  --run-tag ft_pool_demo_001 \
  --enable-agent-heartbeat \
  --strict-failure-detection \
  --inject-random-failure-step 20 \
  --distributed-backend gloo \
  --torchft-process-group gloo \
  --torchft-transport-device cpu \
  --torchft-checkpoint-transport pg
```

说明：

- `--inject-random-failure-step 20`：当双活节点都达到 step>=20 时随机杀掉一台
- `--inject-random-failure-step -1`：关闭自动注入（可手工故障）

## 5. 如何注入故障

### 自动注入（推荐复现）

使用 `--inject-random-failure-step 20`，控制器会随机杀掉 active_pair 的一台训练进程。

### 手工注入

先将自动注入关闭（`-1`），再在目标节点执行：

```bash
pkill -9 -f pretrain_gpt.py
```

## 6. 如何观察实验现象

观察控制器标准输出中的关键行：

- `initial pair ready`：两台活跃训练机已真正一起进入训练
- `injecting random failure`：触发故障注入
- `failure confirmed`：故障确认完成
- `starting standby replacement`：开始拉起备用机接管
- `replacement caught up`：备用机追平存活节点
- `timing: ...`：检测与恢复耗时统计

训练日志在各服务器：

- `${workdir}/logs/<run-tag>_replica<id>_<node>.log`
- `${workdir}/logs/lighthouse_<run-tag>.log`
- `${workdir}/logs/<run-tag>_agent_<node>.log`

## 7. 期望结果（判定标准）

一次成功实验应满足：

1. 初始双活节点同步推进（都出现 `should_commit=true`）。
2. 故障后存活节点可继续。
3. 备用机以故障节点的 `replica_id` 启动，并出现恢复相关日志。
4. 新二元组恢复同步推进，出现 `replacement caught up`。

## 8. 安全与隐私

- 仓库中禁止提交真实密码、真实公网地址、个人目录信息。
- 分享日志前请二次脱敏（主机名/IP/路径）。
- 建议通过环境变量或密钥管理系统注入凭据。

## 9. 当前边界

- 当前版本优先稳定复现（默认 gloo + cpu）。
- 大规模集群建议后续引入：
  - etcd 统一状态存储
  - 分层控制器
  - 热备用（warm standby）
  - 更高性能 checkpoint 传输链路
