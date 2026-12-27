from __future__ import annotations

from collections import defaultdict

import numpy as np

from autoetl_rl.types import RolloutGroup, TurnRecord


def assign_tree_repair_advantages(
    group: RolloutGroup,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Credit assignment for counterfactual Tree-Repair rollouts.

    Given a repair tree where failed Turn-0 drafts fork into sibling Turn-1 repairs
    conditioned on the exact same sandbox traceback:
      - At `ROOT`: Turn-0 trunk nodes receive subtree value standardized against leaf rewards
        `A(u) = (V_hat(u) - group_mean) / group_std`.
      - At each forked parent `p`: sibling repairs receive
        `A(child) = A(p) + (V_hat(child) - mean_sib) / std_sib`.
      - Shared Turn-0 prefixes across sibling trajectories are deduplicated so each
        unique Turn-0 prefix contributes gradient exactly once (`is_shared_prefix=True`
        on duplicates).
    """
    trajectories = group.trajectories
    if not trajectories:
        return {"reward_mean": 0.0, "reward_std": 0.0, "pass_rate": 0.0}

    leaf_rewards = np.array([t.shaped_reward for t in trajectories], dtype=np.float64)
    group_mean = float(leaf_rewards.mean())
    group_std = float(leaf_rewards.std())

    owner_turn: dict[str, TurnRecord] = {}
    duplicate_turns: list[TurnRecord] = []
    parent_of: dict[str, str] = {}
    depth_of: dict[str, int] = {}
    leaves_of: dict[str, set[int]] = defaultdict(set)

    for leaf_index, traj in enumerate(trajectories):
        for turn_index, turn in enumerate(traj.turns):
            node_id = turn.node_id or f"{traj.traj_id}_d{turn_index}"
            turn.node_id = node_id
            leaves_of[node_id].add(leaf_index)
            if node_id not in owner_turn:
                owner_turn[node_id] = turn
                parent_of[node_id] = turn.parent_node_id or "ROOT"
                depth_of[node_id] = int(turn.turn_idx)
            else:
                duplicate_turns.append(turn)

    subtree_values: dict[str, float] = {
        node_id: float(np.mean([leaf_rewards[i] for i in leaf_set]))
        for node_id, leaf_set in leaves_of.items()
    }

    def _global_norm(val: float) -> float:
        return float((val - group_mean) / (group_std + eps)) if group_std > eps else 0.0

    children_by_parent: dict[str, list[str]] = defaultdict(list)
    for node_id, parent_id in parent_of.items():
        children_by_parent[parent_id].append(node_id)

    parents_sorted = sorted(
        children_by_parent.keys(),
        key=lambda p: -1 if p == "ROOT" else depth_of.get(p, 0),
    )

    node_advantages: dict[str, float] = {}
    num_forks = 0
    active_forks = 0

    for parent in parents_sorted:
        children = children_by_parent[parent]
        if parent == "ROOT":
            for child in children:
                node_advantages[child] = _global_norm(subtree_values[child])
            continue

        num_forks += int(len(children) >= 2)
        values = np.array([subtree_values[child] for child in children], dtype=np.float64)
        mean = float(values.mean())
        std = float(values.std())
        inherited = node_advantages.get(parent, 0.0)
        if std > eps:
            # The local adjustments sum to zero, not the entire child advantages.
            active_forks += 1
            for child in children:
                node_advantages[child] = inherited + (subtree_values[child] - mean) / (std + eps)
        else:
            for child in children:
                node_advantages[child] = (
                    inherited if abs(inherited) > eps else _global_norm(subtree_values[child])
                )

    for node_id, turn in owner_turn.items():
        turn.is_shared_prefix = False
        turn.advantage = float(node_advantages.get(node_id, 0.0))

    for duplicate in duplicate_turns:
        duplicate.is_shared_prefix = True
        duplicate.advantage = 0.0

    return {
        "reward_mean": group_mean,
        "reward_std": group_std,
        "pass_rate": float(np.mean([t.terminal_reward >= 1.0 for t in trajectories])),
        "num_unique_tree_nodes": float(len(owner_turn)),
        "num_repair_forks": float(num_forks),
        "active_fork_rate": float(active_forks) / float(num_forks) if num_forks > 0 else 0.0,
    }
