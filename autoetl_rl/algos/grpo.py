from __future__ import annotations

import numpy as np

from autoetl_rl.types import RolloutGroup


def _assign_outcome_advantages(group: RolloutGroup, eps: float, *, standardize: bool) -> dict[str, float]:
    trajectories = group.trajectories
    if not trajectories:
        return {"reward_mean": 0.0, "reward_std": 0.0, "pass_rate": 0.0}

    rewards = np.array([t.shaped_reward for t in trajectories], dtype=np.float64)
    mean = float(rewards.mean())
    std = float(rewards.std())
    scale = std + eps if standardize else 1.0

    for trajectory, reward in zip(trajectories, rewards):
        advantage = float((reward - mean) / scale) if std > eps else 0.0
        for turn in trajectory.turns:
            turn.advantage = advantage

    return {
        "reward_mean": mean,
        "reward_std": std,
        "pass_rate": float(np.mean([t.terminal_reward >= 1.0 for t in trajectories])),
    }


def assign_grpo_advantages(group: RolloutGroup, eps: float = 1e-6) -> dict[str, float]:
    """Broadcast a standardized trajectory reward to each turn."""
    return _assign_outcome_advantages(group, eps, standardize=True)


def assign_drgrpo_advantages(group: RolloutGroup, eps: float = 1e-6) -> dict[str, float]:
    """Center the reward without dividing by the within-group standard deviation."""
    return _assign_outcome_advantages(group, eps, standardize=False)
