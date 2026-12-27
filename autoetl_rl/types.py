from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnRecord:
    """Single interaction turn inside a multi-turn ETL rollout."""

    turn_idx: int
    state_key: str
    prompt_text: str
    action_text: str
    obs_text: str
    action_token_ids: list[int]
    action_logprobs: list[float]
    obs_token_ids: list[int]
    had_error: bool = False
    is_shared_prefix: bool = False
    node_id: str = ""
    parent_node_id: str = "ROOT"
    advantage: float = 0.0


@dataclass
class Trajectory:
    """Complete multi-turn rollout episode."""

    traj_id: str
    task_id: str
    group_id: str
    policy_version: int
    prompt_token_ids: list[int]
    turns: list[TurnRecord]
    terminal_reward: float
    shaped_reward: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def build_token_tensors(self, max_seq_len: int) -> dict[str, list[int] | list[float]]:
        """Flatten prompt + multi-turn (action, observation) into aligned token arrays."""
        input_ids: list[int] = list(self.prompt_token_ids)
        action_mask: list[int] = [0] * len(self.prompt_token_ids)
        behavior_logprobs: list[float] = [0.0] * len(self.prompt_token_ids)
        token_advantages: list[float] = [0.0] * len(self.prompt_token_ids)

        for turn in self.turns:
            n_act = len(turn.action_token_ids)
            input_ids.extend(turn.action_token_ids)
            act_flag = 0 if turn.is_shared_prefix else 1
            action_mask.extend([act_flag] * n_act)
            if len(turn.action_logprobs) == n_act:
                behavior_logprobs.extend(turn.action_logprobs)
            else:
                behavior_logprobs.extend([0.0] * n_act)
            token_advantages.extend([float(turn.advantage)] * n_act)

            n_obs = len(turn.obs_token_ids)
            if n_obs > 0:
                input_ids.extend(turn.obs_token_ids)
                action_mask.extend([0] * n_obs)
                behavior_logprobs.extend([0.0] * n_obs)
                token_advantages.extend([0.0] * n_obs)

        if len(input_ids) > max_seq_len:
            input_ids = input_ids[:max_seq_len]
            action_mask = action_mask[:max_seq_len]
            behavior_logprobs = behavior_logprobs[:max_seq_len]
            token_advantages = token_advantages[:max_seq_len]

        return {
            "input_ids": input_ids,
            "action_mask": action_mask,
            "behavior_logprobs": behavior_logprobs,
            "token_advantages": token_advantages,
        }


@dataclass
class RolloutGroup:
    """Group (or counterfactual repair tree) of trajectories for one ETL task."""

    task_id: str
    group_id: str
    policy_version: int
    trajectories: list[Trajectory]
    created_ts: float = 0.0
    rollout_wall_sec: float = 0.0
