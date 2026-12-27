"""CPU-only regressions for training, rollout and reference-guided evaluation."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from autoetl_rl.algos import assign_tree_repair_advantages
from autoetl_rl.core import rollout_engine
from autoetl_rl.core.rollout_engine import (
    MultiTurnRolloutEngine,
    kv_cached_sample_batch,
)
from autoetl_rl.envs.table_etl_env import TableETLEnv, TableETLTask
from autoetl_rl.model_utils import load_lora_checkpoint
from scripts import run_table_etl_rlvr as training


def _task(name="task", split="train", source="example"):
    return TableETLTask(name, source, split, "input.csv", "reference.json", "Clean", "Profile")


def test_small_rollout_batch_splits_replicas_in_prompt_order(monkeypatch):
    sizes = []

    def sample(model, tokenizer, prompts, max_new_tokens, temperature, top_p, replicas):
        sizes.append(len(prompts) * replicas)
        return [(prompt, [], 0, "") for prompt in prompts for _ in range(replicas)]

    monkeypatch.setattr(rollout_engine, "_kv_cached_sample_single_chunk", sample)
    result = kv_cached_sample_batch(None, None, [[1], [2]], max_gpu_batch=2, n_samples_per_prompt=5)
    assert [row[0] for row in result] == [[1]] * 5 + [[2]] * 5
    assert sizes == [2, 2, 1, 2, 2, 1]


def test_load_checkpoint_rejects_partial_adapter_before_copy(tmp_path):
    layer = nn.Linear(2, 2)
    before = layer.weight.detach().clone()
    path = tmp_path / "lora.pt"
    state = {"weight": torch.ones_like(layer.weight)}
    torch.save({"lora_state": state}, path)
    with pytest.raises(ValueError, match="missing"):
        load_lora_checkpoint(layer, path, torch.device("cpu"))
    assert torch.equal(layer.weight, before)
    state["bias"] = torch.zeros_like(layer.bias)
    torch.save({"lora_state": state}, path)
    load_lora_checkpoint(layer, path, torch.device("cpu"))
    assert torch.equal(layer.weight, state["weight"])
    assert torch.equal(layer.bias, state["bias"])


def _samples(prompt_id_lists, n_samples_per_prompt, **kwargs):
    return [([3], [-0.1], 0.0, "pass") for _ in prompt_id_lists for _ in range(n_samples_per_prompt)]


def test_balanced_tree_preserves_success_and_masks_shared_drafts(monkeypatch):
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 2])

    def run_batch(jobs):
        return [{"exact_ok": i == 0, "contract_ok": True, "crashed": False} for i, _ in enumerate(jobs)]

    monkeypatch.setattr(training, "kv_cached_sample_batch", _samples)
    env = TableETLEnv(SimpleNamespace(run_batch=run_batch))
    engine = MultiTurnRolloutEngine(None, tokenizer, env)
    with pytest.raises(ValueError, match="multiple"):
        training.rollout_etl_tree_repair_batch(engine, [_task()], group_size=5)
    (group,) = training.rollout_etl_tree_repair_batch(engine, [_task()], group_size=4)
    assert [t.terminal_reward for t in group.trajectories] == [1, 1, 1, 0]
    assert [len(t.turns) for t in group.trajectories] == [1, 1, 2, 2]
    stats = assign_tree_repair_advantages(group)
    assert stats["num_unique_tree_nodes"] == 4
    assert [t.turns[0].is_shared_prefix for t in group.trajectories] == [False, True, False, True]
    assert [sum(t.build_token_tensors(32)["action_mask"]) for t in group.trajectories] == [1, 0, 2, 1]


def test_evaluation_uses_structured_verdicts_and_validates_cache(monkeypatch, tmp_path):
    results = [
        {"exact_ok": True, "contract_ok": False, "crashed": False},
        {
            "exact_ok": False,
            "contract_ok": True,
            "crashed": False,
            "feedback": "Contains Exception in a text column",
        },
        {"exact_ok": False, "contract_ok": False, "crashed": True, "feedback": "Unexpected EOF"},
    ]
    sandbox = SimpleNamespace(run_batch=lambda jobs: results)
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 2])
    tasks = [_task(str(i), split="heldout_real") for i in range(len(results))]

    def sample(model, tokenizer, ids, **kwargs):
        torch.rand(1)
        return _samples(ids, **kwargs)

    monkeypatch.setattr(rollout_engine, "kv_cached_sample_batch", sample)
    path = str(tmp_path / "eval.json")
    args = (nn.Linear(2, 2), tokenizer, sandbox, tasks)
    rng_state = torch.get_rng_state()
    payload = training.evaluate_etl_benchmark(*args, max_turns=1, out_json=path)
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert [r["final_crashed"] for r in payload["records"]] == [0, 0, 1]
    assert [r["contract_pass"] for r in payload["records"]] == [0, 1, 0]
    assert [r["final_pass"] for r in payload["records"]] == [1, 0, 0]
    assert training.evaluate_etl_benchmark(*args, max_turns=1, out_json=path) == payload
    with pytest.raises(ValueError, match="Cached evaluation"):
        training.evaluate_etl_benchmark(*args, max_turns=2, out_json=path)


def test_training_rejects_mislabeled_or_overlapping_splits(tmp_path):
    args = {
        "model": None,
        "tokenizer": None,
        "dev": torch.device("cpu"),
        "sandbox": None,
        "algo": "grpo",
        "seed": 42,
        "steps": 1,
        "groups_per_step": 1,
        "group_size": 2,
        "max_new_tokens": 5,
        "temperature": 0.8,
        "lr": 1e-4,
        "micro_batch_size": 1,
        "chunk_size": 2,
        "rollout_batch": 2,
        "lora_out": str(tmp_path / "lora.pt"),
        "train_json_out": str(tmp_path / "train.json"),
        "heldout_tasks": [_task(split="heldout_real")],
    }
    with pytest.raises(ValueError, match="training split"):
        training.train_etl_rlvr(train_tasks=args["heldout_tasks"], **args)
    with pytest.raises(ValueError, match="source table"):
        training.train_etl_rlvr(train_tasks=[_task(source="example_r1")], **args)
    archive = tmp_path / "train.json"
    archive.write_text("archived log", encoding="utf-8")
    with pytest.raises(FileExistsError, match="unpaired"):
        training.train_etl_rlvr(train_tasks=[_task(source="other")], **args)
    assert archive.read_text(encoding="utf-8") == "archived log"
