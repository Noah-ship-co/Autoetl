from __future__ import annotations

import os
import tempfile

import pandas as pd

from autoetl_rl.envs.table_etl_env import TableETLEnv, TableETLSandbox, TableETLTask
from scripts.eval_table_etl_tts import select_blind_winner


def test_select_blind_winner_prefers_contract_and_majority_hash() -> None:
    candidates = [
        {"cand_idx": 0, "crashed": False, "contract_ok": True, "out_hash": "aaa", "turns_used": 1},
        {"cand_idx": 1, "crashed": False, "contract_ok": True, "out_hash": "bbb", "turns_used": 2},
        {"cand_idx": 2, "crashed": False, "contract_ok": True, "out_hash": "bbb", "turns_used": 2},
        {"cand_idx": 3, "crashed": True, "contract_ok": False, "out_hash": "", "turns_used": 3},
    ]
    w = select_blind_winner(candidates)
    assert w["out_hash"] == "bbb"
    assert w["cand_idx"] == 1

    # Tie-break favors anchor cand_idx=0
    tied = [
        {"cand_idx": 0, "crashed": False, "contract_ok": True, "out_hash": "aaa", "turns_used": 2},
        {"cand_idx": 1, "crashed": False, "contract_ok": True, "out_hash": "bbb", "turns_used": 1},
    ]
    assert select_blind_winner(tied)["cand_idx"] == 0

    # Contract-passing always beats crashing/non-contract majority
    mixed = [
        {"cand_idx": 0, "crashed": False, "contract_ok": False, "out_hash": "bad", "turns_used": 1},
        {"cand_idx": 1, "crashed": False, "contract_ok": False, "out_hash": "bad", "turns_used": 1},
        {"cand_idx": 2, "crashed": False, "contract_ok": True, "out_hash": "good", "turns_used": 3},
    ]
    assert select_blind_winner(mixed)["cand_idx"] == 2

    # Non-empty contract-passing always beats degenerate 0-row contract-passing
    non_empty = [
        {
            "cand_idx": 0,
            "crashed": False,
            "contract_ok": True,
            "out_rows": 0,
            "out_hash": "empty",
            "turns_used": 1,
        },
        {
            "cand_idx": 1,
            "crashed": False,
            "contract_ok": True,
            "out_rows": 0,
            "out_hash": "empty",
            "turns_used": 1,
        },
        {
            "cand_idx": 2,
            "crashed": False,
            "contract_ok": True,
            "out_rows": 42,
            "out_hash": "real",
            "turns_used": 2,
        },
    ]
    assert select_blind_winner(non_empty)["cand_idx"] == 2


def test_blind_contract_only_never_opens_gold_and_emits_hash() -> None:
    with tempfile.TemporaryDirectory() as td:
        csv_path = os.path.join(td, "dirty.csv")
        pd.DataFrame({"a": ["1", "2", "3"]}).to_csv(csv_path, index=False)

        task = TableETLTask(
            task_id="t0",
            source_domain="unit_test",
            split="test",
            dirty_csv_path=csv_path,
            gold_json_path=os.path.join(td, "DOES_NOT_EXIST_MUST_NOT_OPEN.json"),
            instruction="Convert column a to int.",
            profile_summary="cols: a",
            contract={"required_columns": ["a"], "col_types": {"a": "int"}, "no_null_cols": ["a"]},
        )

        sandbox = TableETLSandbox(max_workers=1)
        try:
            env = TableETLEnv(sandbox, max_turns=3, timeout_sec=5.0, blind_contract_only=True)
            code1 = "```python\ndef clean_df(df):\n    df['a'] = df['a'].astype(int)\n    return df\n```"
            code2 = "```python\ndef clean_df(df):\n    out = df.copy()\n    out['a'] = pd.to_numeric(out['a']).astype(int)\n    return out\n```"
            code3 = "```python\ndef clean_df(df):\n    df['a'] = df['a'].astype(int) + 1\n    return df\n```"

            out = env.step_batch([task] * 3, [code1, code2, code3], turn_idx=0)
            assert all(done and not failed and reward == 1.0 for _, done, failed, reward, _, _ in out)
            results = env.last_results
            assert all(row["exact_ok"] is None for row in results)
            assert results[0]["contract_ok"] is True
            assert results[1]["contract_ok"] is True
            assert results[0]["out_hash"] == results[1]["out_hash"]
            assert results[0]["out_hash"] != results[2]["out_hash"]
            assert len(results[0]["out_hash"]) == 16
        finally:
            sandbox.close()
