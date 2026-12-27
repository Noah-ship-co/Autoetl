from __future__ import annotations

import json
import os
import tempfile
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn as nn

from autoetl_rl.algos import (
    assign_drgrpo_advantages,
    assign_grpo_advantages,
    assign_tree_repair_advantages,
)
from autoetl_rl.core.learner import PolicyLearner
from autoetl_rl.core.packed_loss import (
    action_packed_logprobs,
    standard_full_vocab_logprobs,
)
from autoetl_rl.envs.table_etl_env import (
    TableETLEnv,
    TableETLSandbox,
    TableETLTask,
    serialize_gold_df,
)
from autoetl_rl.types import RolloutGroup, Trajectory, TurnRecord


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        _ = attention_mask, use_cache
        h = torch.tanh(self.proj(self.embed(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab_size=vocab_size, hidden_size=hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache
        ).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def test_action_packed_logprobs_matches_full_vocab_and_temperature() -> None:
    torch.manual_seed(0)
    model = _TinyCausalLM(vocab_size=48, hidden_size=16)
    input_ids = torch.randint(0, 48, (3, 18))
    attn_mask = torch.ones_like(input_ids)
    action_mask = torch.zeros_like(input_ids)
    action_mask[:, 5:10] = 1
    action_mask[:, 13:17] = 1

    for temp in (1.0, 0.8):
        lp_full = standard_full_vocab_logprobs(model, input_ids, attn_mask, action_mask, temperature=temp)
        lp_pack = action_packed_logprobs(
            model, input_ids, attn_mask, action_mask, chunk_size=5, temperature=temp
        )
        assert torch.allclose(lp_full, lp_pack, atol=1e-5, rtol=1e-5)

        # Verify gradient parity
        model.zero_grad()
        lp_full.sum().backward()
        g_full = [p.grad.detach().clone() for p in model.parameters()]

        model.zero_grad()
        lp_pack_g = action_packed_logprobs(
            model, input_ids, attn_mask, action_mask, chunk_size=5, temperature=temp
        )
        lp_pack_g.sum().backward()
        g_pack = [p.grad.detach().clone() for p in model.parameters()]
        for gf, gp in zip(g_full, g_pack):
            assert torch.allclose(gf, gp, atol=1e-5, rtol=1e-5)


def test_grpo_and_drgrpo_advantages() -> None:
    def _mk_group():
        trajs = [
            Trajectory(
                traj_id=f"t{i}",
                task_id="task0",
                group_id="g0",
                policy_version=0,
                prompt_token_ids=[1, 2],
                turns=[TurnRecord(0, "s0", "", "a", "o", [3, 4], [-0.5, -0.5], [])],
                terminal_reward=1.0 if r >= 1.0 else 0.0,
                shaped_reward=r,
            )
            for i, r in enumerate([1.0, 0.15, 0.05, 0.0])
        ]
        return RolloutGroup("task0", "g0", 0, trajs)

    g1 = _mk_group()
    m1 = assign_grpo_advantages(g1)
    advs1 = [t.turns[0].advantage for t in g1.trajectories]
    assert abs(sum(advs1)) < 1e-5
    assert advs1[0] > 0.0 and advs1[-1] < 0.0
    assert abs(m1["pass_rate"] - 0.25) < 1e-6

    g2 = _mk_group()
    assign_drgrpo_advantages(g2)
    advs2 = [t.turns[0].advantage for t in g2.trajectories]
    assert abs(sum(advs2)) < 1e-5
    assert abs(advs2[0] - (1.0 - 0.3)) < 1e-5


def test_tree_repair_advantages_deduplicates_prefix_and_credits_winner() -> None:
    # 2 Turn-0 trunks; trunk A fails -> 2 sibling repairs (r0 wins=1.0, r1 loses=0.0); trunk B fails -> 2 losing repairs
    def _t(tid, pre_nid, r_nid, rew):
        return Trajectory(
            traj_id=tid,
            task_id="task0",
            group_id="g0",
            policy_version=0,
            prompt_token_ids=[1, 2],
            turns=[
                TurnRecord(
                    0,
                    "s0",
                    "",
                    "a0",
                    "err",
                    [3, 4],
                    [-0.5, -0.5],
                    [5],
                    had_error=True,
                    node_id=pre_nid,
                    parent_node_id="ROOT",
                ),
                TurnRecord(
                    1,
                    "s1",
                    "",
                    "a1",
                    "ok",
                    [6, 7],
                    [-0.4, -0.4],
                    [],
                    had_error=(rew < 1.0),
                    node_id=r_nid,
                    parent_node_id=pre_nid,
                ),
            ],
            terminal_reward=rew,
            shaped_reward=rew,
        )

    grp = RolloutGroup(
        "task0",
        "g0",
        0,
        [
            _t("a0", "pre_A", "rep_A0", 1.0),
            _t("a1", "pre_A", "rep_A1", 0.0),
            _t("b0", "pre_B", "rep_B0", 0.0),
            _t("b1", "pre_B", "rep_B1", 0.0),
        ],
    )
    stats = assign_tree_repair_advantages(grp)
    assert stats["num_unique_tree_nodes"] == 6.0
    assert stats["num_repair_forks"] == 2.0
    assert stats["active_fork_rate"] == 0.5

    # Exactly one copy of pre_A and pre_B should own gradient; duplicates masked as shared prefix
    assert grp.trajectories[0].turns[0].is_shared_prefix is False
    assert grp.trajectories[1].turns[0].is_shared_prefix is True
    assert grp.trajectories[1].turns[0].advantage == 0.0
    # Winning sibling repair strictly beats losing sibling repair
    assert grp.trajectories[0].turns[1].advantage > grp.trajectories[1].turns[1].advantage
    assert grp.trajectories[0].turns[1].advantage > 0.0


def test_learner_microbatch_gradient_invariance_and_drgrpo_const_len() -> None:
    torch.manual_seed(7)
    base_model = _TinyCausalLM(vocab_size=32, hidden_size=12)
    sd = {k: v.clone() for k, v in base_model.state_dict().items()}

    def _make_groups(model_ref):
        trajs = []
        for i, rew in enumerate([1.0, 0.0, 0.15, 0.05]):
            ids = [1, 2, 3, 4 + i, 5 + i, 6 + i]
            inp = torch.tensor([ids], dtype=torch.long)
            am = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
            with torch.no_grad():
                lps = action_packed_logprobs(
                    model_ref, inp, torch.ones_like(inp), am, temperature=0.8
                ).tolist()
            trajs.append(
                Trajectory(
                    traj_id=f"t{i}",
                    task_id="task0",
                    group_id="g0",
                    policy_version=0,
                    prompt_token_ids=[1, 2],
                    turns=[TurnRecord(0, "s", "", "a", "o", ids[2:], lps, [])],
                    terminal_reward=1.0 if rew >= 1.0 else 0.0,
                    shaped_reward=rew,
                )
            )
        return [RolloutGroup("task0", "g0", 0, trajs)]

    m1 = _TinyCausalLM(vocab_size=32, hidden_size=12)
    m1.load_state_dict(sd)
    m2 = _TinyCausalLM(vocab_size=32, hidden_size=12)
    m2.load_state_dict(sd)

    l1 = PolicyLearner(
        m1, pad_token_id=0, lr=1e-2, micro_batch_size=1, kl_coef=0.0, temperature=0.8, drgrpo_const_len=16
    )
    l2 = PolicyLearner(
        m2, pad_token_id=0, lr=1e-2, micro_batch_size=4, kl_coef=0.0, temperature=0.8, drgrpo_const_len=16
    )

    u1 = l1.update_from_groups(_make_groups(m1), assign_drgrpo_advantages)
    u2 = l2.update_from_groups(_make_groups(m2), assign_drgrpo_advantages)
    assert u1["clip_frac"] == 0.0 and u2["clip_frac"] == 0.0
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-5)


def test_sandbox_stdout_immunity_and_tiered_shaping() -> None:
    with tempfile.TemporaryDirectory() as td:
        csv_p = os.path.join(td, "dirty.csv")
        gold_p = os.path.join(td, "gold.json")
        pd.DataFrame({"val": ["10", "20"]}).to_csv(csv_p, index=False)
        with open(gold_p, "w", encoding="utf-8") as f:
            json.dump(serialize_gold_df(pd.DataFrame({"val": [10, 20]})), f)

        task = TableETLTask(
            task_id="t_stdout",
            source_domain="unit_test",
            split="test",
            dirty_csv_path=csv_p,
            gold_json_path=gold_p,
            instruction="Cast val to int.",
            profile_summary="cols: val",
            contract={"required_columns": ["val"], "col_types": {"val": "int"}, "no_null_cols": ["val"]},
        )

        sb = TableETLSandbox(max_workers=1)
        try:
            env = TableETLEnv(sb, max_turns=2, timeout_sec=5.0)
            noisy_good = "```python\ndef clean_df(df):\n    print('DEBUG NOISE {not json}')\n    df['val'] = df['val'].astype(int)\n    return df\n```"
            wrong_val = (
                "```python\ndef clean_df(df):\n    df['val'] = df['val'].astype(int) + 1\n    return df\n```"
            )
            crash_code = "```python\ndef clean_df(df):\n    return 1 / 0\n```"

            r_good = env.step_batch([task], [noisy_good], turn_idx=0)[0]
            assert r_good[1] is True and r_good[3] == 1.0

            r_val = env.step_batch([task], [wrong_val], turn_idx=1)[0]
            assert r_val[3] == 0.0 and r_val[4] == 0.15  # Anti-hack contract-pass tier

            r_crash = env.step_batch([task], [crash_code], turn_idx=1)[0]
            assert r_crash[3] == 0.0 and r_crash[4] == 0.0
        finally:
            sb.close()
