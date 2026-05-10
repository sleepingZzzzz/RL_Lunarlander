"""
DQN Agent for LunarLander-v3 (gymnasium)
使用 Deep Q-Network (DQN) 解决 Lunar Lander 问题
- Experience Replay
- Target Network
- Epsilon-Greedy Exploration
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import deque
import os
import argparse

# ─────────────────────────────────────────
# 超参数默认值
# ─────────────────────────────────────────
DEFAULT_HYPERPARAMS = {
    "lr": 5e-4,           # 学习率
    "gamma": 0.99,        # 折扣因子
    "batch_size": 64,     # 批大小
    "buffer_size": 100000,# 经验回放缓冲区大小
    "tau": 1e-3,          # Target Network 软更新系数
    "eps_start": 1.0,     # ε 初始值
    "eps_end": 0.01,      # ε 最小值
    "eps_decay": 0.995,   # ε 衰减系数
    "update_every": 4,    # 每隔多少步更新一次网络
    "n_episodes": 1000,   # 最大训练 episode 数
    "max_t": 1000,        # 每个 episode 最大步数
    "seed": 42,
}

# ─────────────────────────────────────────
# Q 网络
# ─────────────────────────────────────────
class QNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, seed: int = 42):
        super(QNetwork, self).__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_size),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────
# 经验回放缓冲区
# ─────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, buffer_size: int, batch_size: int, device):
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.device = device

    def add(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self):
        experiences = random.sample(self.memory, k=self.batch_size)
        states, actions, rewards, next_states, dones = zip(*experiences)
        states      = torch.FloatTensor(np.array(states)).to(self.device)
        actions     = torch.LongTensor(np.array(actions)).unsqueeze(1).to(self.device)
        rewards     = torch.FloatTensor(np.array(rewards)).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones       = torch.FloatTensor(np.array(dones, dtype=np.float32)).unsqueeze(1).to(self.device)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)


# ─────────────────────────────────────────
# DQN Agent
# ─────────────────────────────────────────
class DQNAgent:
    def __init__(self, state_size: int, action_size: int, hp: dict):
        self.state_size  = state_size
        self.action_size = action_size
        self.hp          = hp
        self.device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        random.seed(hp["seed"])
        np.random.seed(hp["seed"])
        torch.manual_seed(hp["seed"])

        # Q 网络 & 目标网络
        self.qnetwork_local  = QNetwork(state_size, action_size, hp["seed"]).to(self.device)
        self.qnetwork_target = QNetwork(state_size, action_size, hp["seed"]).to(self.device)
        self.optimizer       = optim.Adam(self.qnetwork_local.parameters(), lr=hp["lr"])

        # 经验回放
        self.memory  = ReplayBuffer(hp["buffer_size"], hp["batch_size"], self.device)
        self.t_step  = 0
        self.epsilon = hp["eps_start"]

    def step(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)
        self.t_step = (self.t_step + 1) % self.hp["update_every"]
        if self.t_step == 0 and len(self.memory) >= self.hp["batch_size"]:
            experiences = self.memory.sample()
            self._learn(experiences)

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state_t)
        self.qnetwork_local.train()
        return int(action_values.argmax(dim=1).item())

    def decay_epsilon(self):
        self.epsilon = max(self.hp["eps_end"], self.epsilon * self.hp["eps_decay"])

    def _learn(self, experiences):
        states, actions, rewards, next_states, dones = experiences
        # Double DQN: 用 local 网络选动作，用 target 网络估计 Q 值
        next_actions = self.qnetwork_local(next_states).argmax(dim=1, keepdim=True)
        Q_targets_next = self.qnetwork_target(next_states).gather(1, next_actions).detach()
        Q_targets = rewards + self.hp["gamma"] * Q_targets_next * (1 - dones)
        Q_expected = self.qnetwork_local(states).gather(1, actions)

        loss = nn.MSELoss()(Q_expected, Q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 软更新 target 网络
        tau = self.hp["tau"]
        for target_param, local_param in zip(
            self.qnetwork_target.parameters(), self.qnetwork_local.parameters()
        ):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def save(self, path="dqn_lunar_lander.pth"):
        torch.save(self.qnetwork_local.state_dict(), path)
        print(f"模型已保存至 {path}")

    def load(self, path="dqn_lunar_lander.pth"):
        self.qnetwork_local.load_state_dict(torch.load(path, map_location=self.device))
        self.qnetwork_target.load_state_dict(torch.load(path, map_location=self.device))
        print(f"模型已从 {path} 加载")


# ─────────────────────────────────────────
# 训练函数
# ─────────────────────────────────────────
def train(hp: dict = None, save_path: str = "dqn_lunar_lander.pth"):
    if hp is None:
        hp = DEFAULT_HYPERPARAMS.copy()

    env = gym.make("LunarLander-v3")
    state_size  = env.observation_space.shape[0]  # 8
    action_size = env.action_space.n              # 4

    agent = DQNAgent(state_size, action_size, hp)
    scores = []
    scores_window = deque(maxlen=100)

    print(f"训练开始 | 设备: {agent.device} | 超参数: {hp}")
    print("-" * 60)

    for episode in range(1, hp["n_episodes"] + 1):
        state, _ = env.reset(seed=hp["seed"] + episode)
        total_reward = 0.0

        for _ in range(hp["max_t"]):
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.step(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        scores.append(total_reward)
        scores_window.append(total_reward)
        avg = np.mean(scores_window)

        print(
            f"\rEpisode {episode:4d} | Score: {total_reward:8.2f} | "
            f"Avg(100): {avg:8.2f} | ε: {agent.epsilon:.3f}",
            end="",
        )
        if episode % 100 == 0:
            print()

        if avg >= 200.0 and episode >= 100:
            print(f"\n✓ 问题已解决！Episode {episode}，平均分 {avg:.2f}")
            break

    env.close()
    agent.save(save_path)
    return agent, scores


# ─────────────────────────────────────────
# 测试函数（100 连续 episode）
# ─────────────────────────────────────────
def test(agent: DQNAgent, n_episodes: int = 100, seed: int = 42):
    env = gym.make("LunarLander-v3")
    scores = []
    agent.epsilon = 0.0  # 纯贪心

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        done = False
        while not done:
            action = agent.act(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        scores.append(total_reward)
        print(f"\r测试 Episode {ep:3d}/{n_episodes} | Score: {total_reward:8.2f}", end="")

    env.close()
    print(f"\n测试完成 | 平均分: {np.mean(scores):.2f} ± {np.std(scores):.2f}")
    return scores


# ─────────────────────────────────────────
# 超参数实验
# ─────────────────────────────────────────
def hyperparameter_experiment():
    """对3个超参数分别做对比实验，每组训练500个episode"""
    experiments = {
        "Learning Rate (lr)": {
            "param": "lr",
            "values": [1e-3, 5e-4, 1e-4],
            "labels": ["1e-3", "5e-4 (default)", "1e-4"],
        },
        "Discount Factor (γ)": {
            "param": "gamma",
            "values": [0.95, 0.99, 1.0],
            "labels": ["0.95", "0.99 (default)", "1.0"],
        },
        "Batch Size": {
            "param": "batch_size",
            "values": [32, 64, 128],
            "labels": ["32", "64 (default)", "128"],
        },
    }

    results = {}
    for exp_name, cfg in experiments.items():
        results[exp_name] = []
        for val, label in zip(cfg["values"], cfg["labels"]):
            print(f"\n[实验] {exp_name} = {label}")
            hp = DEFAULT_HYPERPARAMS.copy()
            hp[cfg["param"]] = val
            hp["n_episodes"] = 500
            _, scores = train(hp, save_path=f"tmp_{cfg['param']}_{label}.pth")
            results[exp_name].append((label, scores))
            # 清理临时文件
            try:
                os.remove(f"tmp_{cfg['param']}_{label}.pth")
            except FileNotFoundError:
                pass
    return results


# ─────────────────────────────────────────
# 绘图
# ─────────────────────────────────────────
def plot_training(scores, title="Training Rewards", filename="training_rewards.png"):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(scores, alpha=0.5, color="steelblue", label="Episode Score")
    # 滑动平均
    window = 100
    if len(scores) >= window:
        moving_avg = np.convolve(scores, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(scores)), moving_avg, color="orange",
                linewidth=2, label=f"Moving Avg ({window})")
    ax.axhline(200, color="red", linestyle="--", label="Solved (200)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"图表已保存: {filename}")


def plot_test(scores, filename="test_rewards.png"):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(1, len(scores) + 1), scores, color="steelblue", alpha=0.7)
    ax.axhline(np.mean(scores), color="orange", linewidth=2,
               label=f"Mean: {np.mean(scores):.2f}")
    ax.axhline(200, color="red", linestyle="--", label="Solved (200)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Test Rewards (100 Episodes)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"图表已保存: {filename}")


def plot_hyperparameter_results(results, filename="hyperparameter_results.png"):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (exp_name, data) in zip(axes, results.items()):
        for label, scores in data:
            window = 50
            if len(scores) >= window:
                smoothed = np.convolve(scores, np.ones(window) / window, mode="valid")
                ax.plot(range(window - 1, len(scores)), smoothed, label=label)
            else:
                ax.plot(scores, label=label)
        ax.axhline(200, color="red", linestyle="--", alpha=0.5, label="Solved")
        ax.set_title(exp_name)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Avg Reward (smoothed)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle("Hyperparameter Sensitivity Analysis", fontsize=14)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"图表已保存: {filename}")


# ─────────────────────────────────────────
# 主程序
# ─────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="DQN Lunar Lander")
    parser.add_argument("--mode", choices=["train", "test", "full"], default="full",
                        help="train: 只训练; test: 只测试(需要已保存的模型); full: 训练+测试+超参数实验")
    parser.add_argument("--model", default="dqn_lunar_lander.pth", help="模型文件路径")
    parser.add_argument("--episodes", type=int, default=DEFAULT_HYPERPARAMS["n_episodes"],
                        help="训练 episode 数")
    parser.add_argument("--lr", type=float, default=DEFAULT_HYPERPARAMS["lr"])
    parser.add_argument("--gamma", type=float, default=DEFAULT_HYPERPARAMS["gamma"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_HYPERPARAMS["batch_size"])
    parser.add_argument("--no_hyperexp", action="store_true", help="跳过超参数实验（加快速度）")
    args = parser.parse_args()

    hp = DEFAULT_HYPERPARAMS.copy()
    hp["n_episodes"] = args.episodes
    hp["lr"]         = args.lr
    hp["gamma"]      = args.gamma
    hp["batch_size"] = args.batch_size

    os.makedirs("results", exist_ok=True)

    if args.mode in ("train", "full"):
        print("=" * 60)
        print("阶段 1/3: 训练 DQN Agent")
        print("=" * 60)
        agent, train_scores = train(hp, save_path=args.model)
        plot_training(train_scores, filename="results/training_rewards.png")

    if args.mode in ("test", "full"):
        print("\n" + "=" * 60)
        print("阶段 2/3: 测试 Agent（100 连续 episode）")
        print("=" * 60)
        if args.mode == "test":
            # 仅测试时重新创建 agent 并加载模型
            env_tmp = gym.make("LunarLander-v3")
            agent = DQNAgent(env_tmp.observation_space.shape[0],
                             env_tmp.action_space.n, hp)
            env_tmp.close()
            agent.load(args.model)
        test_scores = test(agent)
        plot_test(test_scores, filename="results/test_rewards.png")

    if args.mode == "full" and not args.no_hyperexp:
        print("\n" + "=" * 60)
        print("阶段 3/3: 超参数实验（每组 500 episodes）")
        print("=" * 60)
        exp_results = hyperparameter_experiment()
        plot_hyperparameter_results(exp_results, filename="results/hyperparameter_results.png")

    print("\n全部完成！结果已保存至 results/ 目录。")


if __name__ == "__main__":
    main()
