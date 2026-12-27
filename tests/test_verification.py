"""Regression checks for the boundary between generation, selection and scoring."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from autoetl_rl.core import rollout_engine
from autoetl_rl.data.table_etl_builder import build_example_dataset
from autoetl_rl.envs._sandbox_worker import _check_gold_exact
from autoetl_rl.envs.table_etl_env import TableETLEnv, TableETLSandbox, TableETLTask, serialize_gold_df
from scripts import eval_table_etl_tts as evaluation
from scripts.check_benchmarks import check_archive


def test_reference_compares_boolean_values_without_truthiness():
    reference = serialize_gold_df(pd.DataFrame({"active": [True]}))
    assert not _check_gold_exact(pd.DataFrame({"active": ["False"]}), reference)[0]
    assert _check_gold_exact(pd.DataFrame({"active": [True]}), reference)[0]


def test_feedback_tokenization_accepts_nested_input_ids():
    def template(messages, **kwargs):
        return {"input_ids": [[index for index, _ in enumerate(messages)]]}

    tokenizer = SimpleNamespace(chat_template="template", apply_chat_template=template)
    engine = rollout_engine.MultiTurnRolloutEngine(None, tokenizer, None)
    assert engine._encode_obs_suffix("retry") == [2]


def test_partial_credit_and_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = pd.DataFrame({"name": ["中文"]})
    source.to_csv("dirty.csv", index=False)
    reference = serialize_gold_df(source)
    with open("gold.json", "w", encoding="utf-8") as fp:
        json.dump(reference, fp)
    task = TableETLTask(
        "t", "local", "train", "dirty.csv", "gold.json", "keep", "cols", {"required_columns": ["name"]}
    )
    env = TableETLEnv(TableETLSandbox(max_workers=1), max_turns=1, timeout_sec=10)
    with pytest.raises(ValueError, match="one generated action"):
        env.step_batch([task], [], 0)
    result = env.step_batch(
        [task],
        ["def clean_df(df):\n    print('调试输出')\n    return df.rename(columns={'name':'other'})"],
        0,
    )
    assert result[0][3:5] == (0.0, 0.05)
    assert not env.last_results[0]["crashed"]
    result = env.step_batch([task], ["def clean_df(df):\n    return df"], 0)
    assert result[0][3:5] == (1.0, 1.0)


def test_blind_self_audit_counts_tokens_and_keeps_original_oracle(tmp_path, monkeypatch):
    source = pd.DataFrame({"n": [1]})
    dirty, gold = tmp_path / "dirty.csv", tmp_path / "gold.json"
    source.to_csv(dirty, index=False)
    task = TableETLTask(
        "task", "example", "heldout_real", str(dirty), str(gold), "add 1", "n", {"required_columns": ["n"]}
    )
    real = TableETLSandbox(max_workers=1)
    batches = []

    def run_batch(jobs):
        batches.append([job[2] for job in jobs])
        if any(job[2] for job in jobs):
            assert batches[:-1] == [[""], [""]]
            gold.write_text(json.dumps(serialize_gold_df(source + 1)), encoding="utf-8")
        return real.run_batch([(*job[:4], 10.0) for job in jobs])

    def draft(*args, **kwargs):
        return [([4], [-0.4], 0.0, "def clean_df(df):\n    return df")]

    def review(*args, **kwargs):
        return [([5, 6], [-0.1, -0.9], 0.0, "def clean_df(df):\n    return df+1")]

    monkeypatch.setattr(rollout_engine, "kv_cached_sample_batch", draft)
    monkeypatch.setattr(evaluation, "kv_cached_sample_batch", review)
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 2])
    payload = evaluation.evaluate_blind_best_of_k(
        torch.nn.Identity(),
        tokenizer,
        SimpleNamespace(run_batch=run_batch),
        [task],
        ["base"],
        torch.device("cpu"),
        best_of_k=1,
        blind_self_audit=True,
    )
    row = payload["records"][0]
    assert batches == [[""], [""], [str(gold), str(gold)]]
    assert row["anchor_pass"] == row["pre_audit_pass"] == row["oracle_pass_at_k"] == 0
    assert row["final_pass"] == 1 and row["audited_revised"]
    assert row["total_gen_tokens"] == 3 and row["audit_gen_tokens"] == 2


def test_example_dataset_verifies_and_separates_splits(tmp_path):
    summary = build_example_dataset(str(tmp_path), verify_workers=3)
    assert summary["all_ref_verified"]
    assert summary["n_train_tasks"] == summary["n_heldout_real_tasks"] == 8
    train = evaluation.load_etl_tasks(summary["train_json"])
    held = evaluation.load_etl_tasks(summary["heldout_json"])
    assert {t.source_domain for t in train}.isdisjoint(t.source_domain for t in held)
    assert len({t.task_id for t in train + held}) == 16


def test_archive_reproduces_paired_counts_and_omits_raw_observations():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    summary = check_archive(root)
    assert summary["evaluations"] == 34
    assert summary["tasks_per_evaluation"] == 85
    assert (summary["wins"], summary["losses"]) == (20, 1)
    for path in root.glob("*/eval_*.json"):
        assert '"last_obs"' not in path.read_text(encoding="utf-8")


def test_integer_ids_require_exact_values_while_floats_allow_rounding():
    source = pd.DataFrame({"id": [100000, 2**53 + 1], "amount": [1.0, 2.0]})
    reference = serialize_gold_df(source)
    rounded = source.assign(amount=source.amount + 0.00001)
    assert _check_gold_exact(rounded, reference)[0]
    for index in source.index:
        wrong_id = source.copy()
        wrong_id.loc[index, "id"] += 1
        assert not _check_gold_exact(wrong_id, reference)[0]
    assert not _check_gold_exact(source.assign(id=["False", "invalid"]), reference)[0]


def test_missing_reference_is_not_a_failed_model_attempt(tmp_path):
    task = TableETLTask("example", "test", "heldout_real", "dirty.csv", "gold.json", "clean", "profile")
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps([task.to_dict()]), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="dirty.csv"):
        evaluation.load_etl_tasks(str(path))
    (tmp_path / "dirty.csv").write_text("x\n1", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="gold.json"):
        evaluation.load_etl_tasks(str(path))
