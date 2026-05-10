# Project 2: Lunar Lander — DQN Agent

## 环境要求

- Python 3.10
- conda（已安装）

## 快速开始

### 1. 激活 conda 环境

```bash
conda activate lunar_lander
```

### 2. 安装依赖

```bash
pip install gymnasium[box2d] torch matplotlib numpy
```

### 3. 运行完整流程（训练 + 测试 + 超参数实验）

```bash
python dqn_lunar_lander.py --mode full --episodes 1000
```

### 4. 只训练

```bash
python dqn_lunar_lander.py --mode train --episodes 1000
```

### 5. 只测试（需要已有模型文件）

```bash
python dqn_lunar_lander.py --mode test --model dqn_lunar_lander.pth
```

### 6. 快速验证（跳过超参数实验）

```bash
python dqn_lunar_lander.py --mode full --episodes 800 --no_hyperexp
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | `full` | train / test / full |
| `--model` | `dqn_lunar_lander.pth` | 模型保存/加载路径 |
| `--episodes` | `1000` | 训练 episode 数 |
| `--lr` | `5e-4` | 学习率 |
| `--gamma` | `0.99` | 折扣因子 |
| `--batch_size` | `64` | batch 大小 |
| `--no_hyperexp` | False | 跳过超参数实验 |

## 输出文件

训练完成后，`results/` 目录下会生成：

- `training_rewards.png` — 训练过程奖励曲线
- `test_rewards.png` — 100 连续测试 episode 奖励
- `hyperparameter_results.png` — 超参数敏感性分析

## 算法说明

本项目使用 **Double DQN**：
- **Q 网络**：3层全连接网络（256-256），输入 8 维状态，输出 4 个动作的 Q 值
- **经验回放**（Replay Buffer）：容量 100,000，打破样本相关性
- **Target Network**：软更新（τ=0.001），稳定训练
- **ε-贪心探索**：从 1.0 衰减至 0.01
- 使用 **PyTorch** 作为自动微分工具

## 解决标准

连续 100 episode 平均分 ≥ 200 视为解决。
