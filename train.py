"""
Training Script for Multi-Agent Flood Rescue using PPO and Stable-Baselines3
Wraps PettingZoo ParallelEnv with SuperSuit for vectorization and parameter sharing.
"""

from __future__ import annotations
import os
import csv
import tempfile

mpl_dir = os.path.join(tempfile.gettempdir(), "flood_rescue_mpl")
os.makedirs(mpl_dir, exist_ok=True)
os.environ["MPLCONFIGDIR"] = mpl_dir

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import VecNormalize
import supersuit as ss

from env import FloodRescueEnv


class FloodFeaturesExtractor(BaseFeaturesExtractor):
    """
    Dual-branch feature extractor:
    - Convolutional branch over the 5x9x9 local sensor window
    - MLP branch over the 34-dim high-signal global/memory scalars
    """

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 192):
        super().__init__(observation_space, features_dim)
        self.grid_flat_dim = 5 * 9 * 9  # 405
        scalar_dim = observation_space.shape[0] - self.grid_flat_dim

        self.cnn = nn.Sequential(
            nn.Conv2d(5, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 5x5
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 96),
            nn.ReLU(),
        )
        self.scalar_net = nn.Sequential(
            nn.Linear(scalar_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 96),
            nn.ReLU(),
        )
        self.combine = nn.Sequential(
            nn.Linear(192, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        grid = observations[:, : self.grid_flat_dim].view(-1, 5, 9, 9)
        scalars = observations[:, self.grid_flat_dim :]
        g_feat = self.cnn(grid)
        s_feat = self.scalar_net(scalars)
        return self.combine(torch.cat([g_feat, s_feat], dim=1))


class EpisodeRewardLoggerCallback(BaseCallback):
    """
    Custom callback to track and log multi-agent rewards and rescue statistics during training.
    """

    def __init__(self, check_freq: int = 2000, log_path: str = "results/training_log.csv", verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.log_path = log_path
        self.episode_rewards = []
        self.episode_rescued = []
        self.timesteps_history = []
        self.mean_rewards_history = []
        self.mean_rescued_history = []
        self._current_ep_rewards = None

    def _on_training_start(self) -> None:
        num_envs = self.training_env.num_envs
        self._current_ep_rewards = np.zeros(num_envs, dtype=np.float32)

    def _on_step(self) -> bool:
        if hasattr(self.training_env, "get_original_reward"):
            rewards = self.training_env.get_original_reward()
        else:
            rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos", [])

        if rewards is not None and self._current_ep_rewards is not None:
            self._current_ep_rewards += rewards

            if dones is not None:
                for i, done in enumerate(dones):
                    if done:
                        self.episode_rewards.append(float(self._current_ep_rewards[i]))
                        self._current_ep_rewards[i] = 0.0
                        if i < len(infos) and "total_rescued" in infos[i]:
                            self.episode_rescued.append(float(infos[i]["total_rescued"]))

        if self.n_calls % self.check_freq == 0:
            if len(self.episode_rewards) > 0:
                mean_r = float(np.mean(self.episode_rewards[-20:]))
            else:
                mean_r = float(np.mean(self._current_ep_rewards)) if self._current_ep_rewards is not None else 0.0

            mean_rescued = float(np.mean(self.episode_rescued[-20:])) if len(self.episode_rescued) > 0 else 0.0

            self.timesteps_history.append(self.num_timesteps)
            self.mean_rewards_history.append(mean_r)
            self.mean_rescued_history.append(mean_rescued)

            if self.verbose > 0:
                print(
                    f"Step: {self.num_timesteps:7d} | "
                    f"Episodes: {len(self.episode_rewards):4d} | "
                    f"Mean Return: {mean_r:7.2f} | "
                    f"Mean Rescued: {mean_rescued:5.2f}"
                )

        return True

    def _on_training_end(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        if len(self.timesteps_history) == 0:
            self.timesteps_history.append(self.num_timesteps)
            mean_r = float(np.mean(self.episode_rewards)) if len(self.episode_rewards) > 0 else 0.0
            mean_rescued = float(np.mean(self.episode_rescued)) if len(self.episode_rescued) > 0 else 0.0
            self.mean_rewards_history.append(mean_r)
            self.mean_rescued_history.append(mean_rescued)

        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timesteps", "mean_reward", "mean_rescued"])
            for ts, mr, mres in zip(
                self.timesteps_history, self.mean_rewards_history, self.mean_rescued_history
            ):
                writer.writerow([ts, mr, mres])
        print(f"Saved training log to {self.log_path}")


def create_vec_env(
    num_agents: int = 3,
    full_obs: bool = False,
    rise_rate: float = 0.0035,
    max_steps: int = 200,
    num_vec_envs: int = 4,
    seed: int = 42,
):
    """
    Wrap PettingZoo ParallelEnv with SuperSuit:
    1. pettingzoo_env_to_vec_env_v1: vectorizes across agents within an environment.
    2. concat_vec_envs_v1: combines multiple parallel environments into a single SB3-compatible VecEnv.
    """
    base_env = FloodRescueEnv(
        num_agents=num_agents,
        full_observability=full_obs,
        rise_rate=rise_rate,
        max_steps=max_steps,
        seed=seed,
    )
    vec_env = ss.pettingzoo_env_to_vec_env_v1(base_env)
    vec_env = ss.concat_vec_envs_v1(
        vec_env,
        num_vec_envs=num_vec_envs,
        num_cpus=1,
        base_class="stable_baselines3",
    )
    # Compatibility shim for SB3 which attempts to call env.seed()
    if hasattr(vec_env, "venv"):
        vec_env.venv.seed = lambda s=None: None
    vec_env.seed = lambda s=None: None
    return vec_env


def plot_reward_curve(log_path: str, save_plot_path: str):
    """Generate and save publication-grade training reward & rescue curve plot."""
    if not os.path.exists(log_path):
        print(f"Log path {log_path} not found. Skipping plot.")
        return

    timesteps, mean_rewards, mean_rescued = [], [], []
    with open(log_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timesteps.append(int(float(row["timesteps"])))
            mean_rewards.append(float(row["mean_reward"]))
            mean_rescued.append(float(row.get("mean_rescued", 0.0)))

    if len(timesteps) == 0:
        return

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax1 = plt.subplots(figsize=(9.5, 5.2), dpi=200)

    ax1.plot(
        timesteps,
        mean_rewards,
        color="#6B7280",
        alpha=0.40,
        label="Mean Agent Return (Window 20)",
    )

    if len(mean_rewards) >= 3:
        kernel = np.ones(3) / 3.0
        smooth_r = np.convolve(np.pad(mean_rewards, (1, 1), mode="edge"), kernel, mode="valid")
        ax1.plot(
            timesteps,
            smooth_r,
            color="#1F2937",
            linewidth=2.3,
            label="Smoothed Return",
        )

    ax1.set_xlabel("Environment Timesteps", fontsize=11)
    ax1.set_ylabel("Mean Episode Return", fontsize=11, color="#1F2937", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#1F2937")
    ax1.grid(True, linestyle="--", alpha=0.55)

    ax2 = ax1.twinx()
    ax2.plot(
        timesteps,
        mean_rescued,
        color="#2D6A4F",
        linewidth=2.2,
        linestyle="-",
        label="Mean Team Rescued",
    )
    ax2.set_ylabel("Victims Rescued per Episode", fontsize=11, color="#1B4332", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#1B4332")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    plt.title("PPO Multi-Agent Training Curve (Flood Rescue Swarm)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(save_plot_path)), exist_ok=True)
    plt.savefig(save_plot_path)
    plt.close()
    print(f"Reward curve plot saved to {save_plot_path}")


def train(
    total_timesteps: int = 400000,
    num_agents: int = 3,
    full_obs: bool = False,
    rise_rate: float = 0.0035,
    max_steps: int = 200,
    num_vec_envs: int = 6,
    save_path: str = "models/ppo_flood_rescue.zip",
    log_path: str = "results/training_log.csv",
    plot_path: str = "results/training_reward_curve.png",
    seed: int = 42,
):
    print("=" * 65)
    print("STARTING MULTI-AGENT PPO TRAINING (STABLE-BASELINES3 + SUPERSUIT)")
    print(f"Agents: {num_agents} | Full Obs: {full_obs} | Rise Rate: {rise_rate}")
    print(f"Total Timesteps: {total_timesteps} | Save Path: {save_path}")
    print("=" * 65)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    vec_env = create_vec_env(
        num_agents=num_agents,
        full_obs=full_obs,
        rise_rate=rise_rate,
        max_steps=max_steps,
        num_vec_envs=num_vec_envs,
        seed=seed,
    )
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    callback = EpisodeRewardLoggerCallback(check_freq=500, log_path=log_path)

    policy_kwargs = dict(
        features_extractor_class=FloodFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=192),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
    )
    lr_schedule = lambda progress_remaining: 3e-4 * (0.25 + 0.75 * progress_remaining)
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=lr_schedule,
        n_steps=256,
        batch_size=256,
        n_epochs=8,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.012,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=seed,
    )

    model.learn(total_timesteps=total_timesteps, callback=callback)

    model.save(save_path)
    print(f"Model saved successfully to {save_path}")

    plot_reward_curve(log_path, plot_path)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO on Flood Rescue Swarm")
    parser.add_argument("--timesteps", type=int, default=400000, help="Total environment timesteps")
    parser.add_argument("--agents", type=int, default=3, help="Number of rescue agents")
    parser.add_argument("--full-obs", action="store_true", help="Use full observability")
    parser.add_argument("--rise-rate", type=float, default=0.0035, help="Water rise rate")
    parser.add_argument("--num-vec-envs", type=int, default=6, help="Number of parallel environments")
    parser.add_argument("--save-path", type=str, default="models/ppo_flood_rescue.zip")
    parser.add_argument("--log-path", type=str, default="results/training_log.csv")
    parser.add_argument("--plot-path", type=str, default="results/training_reward_curve.png")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        total_timesteps=args.timesteps,
        num_agents=args.agents,
        full_obs=args.full_obs,
        rise_rate=args.rise_rate,
        num_vec_envs=args.num_vec_envs,
        save_path=args.save_path,
        log_path=args.log_path,
        plot_path=args.plot_path,
        seed=args.seed,
    )
