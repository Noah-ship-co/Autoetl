from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import uuid
from collections.abc import Sequence
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from torch import nn

from autoetl_rl.algos import (
    assign_drgrpo_advantages,
    assign_grpo_advantages,
    assign_tree_repair_advantages,
)
from autoetl_rl.core.learner import PolicyLearner
from autoetl_rl.core.rollout_engine import (
    MultiTurnRolloutEngine,
    kv_cached_sample_batch,
)
from autoetl_rl.envs.table_etl_env import SCORING_VERSION, TableETLEnv, TableETLSandbox, TableETLTask
from autoetl_rl.model_utils import (
    load_lora_causal_lm,
    load_lora_checkpoint,
    seed_everything,
)
from autoetl_rl.types import RolloutGroup, Trajectory, TurnRecord

ALGORITHMS = ("grpo", "drgrpo_full", "dapo_full", "tree_repair", "tree_repair_wide", "drgrpo_tree_wide")


def _atomic_write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _set_grad_ckpt(model: nn.Module, enabled: bool) -> None:
    inner = getattr(getattr(model, "base_model", model), "model", None)
    target = inner if inner is not None else model
    if enabled:
        if hasattr(target, "gradient_checkpointing_enable"):
            target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        if hasattr(target, "gradient_checkpointing_disable"):
            target.gradient_checkpointing_disable()


def _reset_lora_weights(model: nn.Module, seed: int) -> None:
    seed_everything(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_A" in name:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            elif "lora_B" in name:
                nn.init.zeros_(p)


def load_etl_tasks(json_path: str) -> list[TableETLTask]:
    base_dir = os.path.dirname(os.path.abspath(json_path))
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)
    tasks = [TableETLTask.from_dict(d, base_dir=base_dir) for d in raw]
    for task in tasks:
        for path in (task.dirty_csv_path, task.gold_json_path):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Task {task.task_id} is missing an input or reference file: {path}")
    return tasks


def rollout_etl_tree_repair_batch(
    engine: MultiTurnRolloutEngine,
    tasks: Sequence[TableETLTask],
    group_size: int = 8,
    num_trunks: int = 2,
    policy_version: int = 0,
    max_gpu_batch: int = 32,
) -> list[RolloutGroup]:
    """Sample a balanced two-turn tree. Successful trunks receive duplicate leaves.

    Each failed draft has group_size / num_trunks sibling repairs. A shared draft
    contributes to the policy gradient once even when it appears in several leaves.
    """
    if not tasks:
        return []
    if num_trunks < 1 or group_size < num_trunks or group_size % num_trunks:
        raise ValueError("Tree group_size must be a positive multiple of num_trunks")
    if engine.env.max_turns != 2:
        raise ValueError("Tree-Repair requires a two-turn environment")

    started = time.perf_counter()
    leaves_per_trunk = group_size // num_trunks
    prompts = [engine._encode_chat_prompt(engine.env.format_initial_messages(task)) for task in tasks]

    def sample(prompt_ids, replicas):
        return kv_cached_sample_batch(
            model=engine.model,
            tokenizer=engine.tokenizer,
            prompt_id_lists=prompt_ids,
            max_new_tokens=engine.max_new_tokens,
            temperature=engine.temperature,
            max_gpu_batch=max_gpu_batch,
            n_samples_per_prompt=replicas,
        )

    drafts = sample(prompts, num_trunks)
    draft_tasks = [task for task in tasks for _ in range(num_trunks)]
    draft_outputs = engine.env.step_batch(draft_tasks, [draft[3] for draft in drafts], turn_idx=0)

    # Store one context per failed draft, irrespective of the number of siblings.
    repair_contexts = []
    repair_tasks = []
    repair_offsets = {}
    feedback_ids = {}
    for index, (feedback, done, *_) in enumerate(draft_outputs):
        if done:
            continue
        feedback_ids[index] = engine._encode_obs_suffix(feedback)
        repair_contexts.append(prompts[index // num_trunks] + drafts[index][0] + feedback_ids[index])
        repair_offsets[index] = len(repair_tasks)
        repair_tasks.extend([draft_tasks[index]] * leaves_per_trunk)

    if repair_tasks:
        repairs = sample(repair_contexts, leaves_per_trunk)
        repair_outputs = engine.env.step_batch(repair_tasks, [repair[3] for repair in repairs], turn_idx=1)

    elapsed_each = (time.perf_counter() - started) / len(tasks)
    groups = []
    for task_idx, task in enumerate(tasks):
        group_id = uuid.uuid4().hex[:10]
        trajectories = []
        for trunk in range(num_trunks):
            index = task_idx * num_trunks + trunk
            draft_ids, draft_logprobs, _, draft_text = drafts[index]
            feedback, passed, had_error, draft_reward, draft_shaped, draft_state = draft_outputs[index]
            trunk_id = f"{group_id}_tr{trunk}_t0"

            for sibling in range(leaves_per_trunk):
                leaf_id = f"{group_id}_tr{trunk}_{'p' if passed else 'r'}{sibling}"
                turns = [
                    TurnRecord(
                        turn_idx=0,
                        state_key=draft_state,
                        prompt_text="",
                        action_text=draft_text,
                        obs_text=feedback,
                        action_token_ids=list(draft_ids),
                        action_logprobs=list(draft_logprobs),
                        obs_token_ids=list(feedback_ids.get(index, [])),
                        had_error=had_error,
                        is_shared_prefix=sibling > 0,
                        node_id=trunk_id,
                    )
                ]
                reward, shaped = draft_reward, draft_shaped
                if not passed:
                    offset = repair_offsets[index] + sibling
                    token_ids, logprobs, _, text = repairs[offset]
                    observation, _, error, reward, shaped, state = repair_outputs[offset]
                    turns.append(
                        TurnRecord(
                            turn_idx=1,
                            state_key=state,
                            prompt_text="",
                            action_text=text,
                            obs_text=observation,
                            action_token_ids=token_ids,
                            action_logprobs=logprobs,
                            obs_token_ids=[],
                            had_error=error,
                            node_id=leaf_id,
                            parent_node_id=trunk_id,
                        )
                    )
                trajectories.append(
                    Trajectory(
                        traj_id=leaf_id,
                        task_id=task.task_id,
                        group_id=group_id,
                        policy_version=policy_version,
                        prompt_token_ids=list(prompts[task_idx]),
                        turns=turns,
                        terminal_reward=reward,
                        shaped_reward=shaped,
                        metadata={"turn0_passed": passed, "repaired": not passed and reward >= 1.0},
                    )
                )
        groups.append(
            RolloutGroup(
                task_id=task.task_id,
                group_id=group_id,
                policy_version=policy_version,
                trajectories=trajectories,
                rollout_wall_sec=elapsed_each,
            )
        )
    return groups


@torch.no_grad()
def evaluate_etl_benchmark(
    model: nn.Module,
    tokenizer: Any,
    sandbox: TableETLSandbox,
    tasks: Sequence[TableETLTask],
    max_turns: int = 2,
    max_new_tokens: int = 640,
    temperature: float = 0.2,
    max_gpu_batch: int = 32,
    tag: str = "eval",
    lora_path: str | None = None,
    dev: torch.device | None = None,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Reference-guided evaluation. Correctness controls early stopping on every turn."""
    if not tasks or min(max_turns, max_new_tokens, max_gpu_batch) < 1:
        raise ValueError("Evaluation requires tasks and positive turn, token and batch limits")
    eval_config = {
        "scoring_version": SCORING_VERSION,
        "tag": tag,
        "seed": torch.initial_seed(),
        "model": getattr(model, "name_or_path", None),
        "lora_path": str(lora_path) if lora_path else None,
        "max_turns": max_turns,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "max_gpu_batch": max_gpu_batch,
    }
    if out_json and os.path.exists(out_json):
        with open(out_json, encoding="utf-8") as f:
            cached = json.load(f)
        cached_summary = cached["summary"]
        if (
            any(cached_summary.get(key) != value for key, value in eval_config.items())
            or [row["task_id"] for row in cached["records"]] != [task.task_id for task in tasks]
            or (
                lora_path
                and os.path.isfile(lora_path)
                and os.path.getmtime(lora_path) > os.path.getmtime(out_json)
            )
        ):
            raise ValueError(f"Cached evaluation differs from this run. Choose a new output path: {out_json}")
        print(f"[ETL Eval SKIP-CACHED] {tag} -> {out_json}", flush=True)
        return cached

    t0 = time.perf_counter()
    _set_grad_ckpt(model, False)
    model.eval()
    env = TableETLEnv(sandbox=sandbox, max_turns=max_turns, timeout_sec=5.0)
    engine = MultiTurnRolloutEngine(
        model=model,
        tokenizer=tokenizer,
        env=env,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    def _run_inner() -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        batch_size = max_gpu_batch
        for start in range(0, len(tasks), batch_size):
            sub_tasks = list(tasks[start : start + batch_size])
            groups = engine.rollout_flat_groups_batch(
                sub_tasks, group_size=1, policy_version=0, max_gpu_batch=max_gpu_batch
            )
            for task, group in zip(sub_tasks, groups):
                trajectory = group.trajectories[0]
                first_pass = len(trajectory.turns) == 1 and trajectory.terminal_reward >= 1.0
                final_ok = trajectory.terminal_reward >= 1.0
                repaired = (not first_pass) and final_ok
                last_obs = trajectory.turns[-1].obs_text if trajectory.turns else ""
                crashed = trajectory.metadata["crashed"]
                contract_ok = trajectory.metadata["contract_ok"]
                records.append(
                    {
                        "task_id": task.task_id,
                        "source_domain": task.source_domain,
                        "is_raha": task.source_domain.startswith("raha_"),
                        "has_hidden_edge_rows": task.has_hidden_edge_rows,
                        "difficulty": task.difficulty,
                        "turns_used": len(trajectory.turns),
                        "gen_tokens": sum(len(turn.action_token_ids) for turn in trajectory.turns),
                        "turn1_pass": 1.0 if first_pass else 0.0,
                        "final_pass": 1.0 if final_ok else 0.0,
                        "contract_pass": 1.0 if contract_ok else 0.0,
                        "repaired": 1.0 if repaired else 0.0,
                        "final_crashed": 1.0 if crashed else 0.0,
                        "last_obs": last_obs[:240],
                    }
                )
            print(
                f"[ETL Eval {tag}] {min(start + len(sub_tasks), len(tasks))}/{len(tasks)} "
                f"t1={sum(r['turn1_pass'] for r in records) / len(records) * 100:.1f}% "
                f"final={sum(r['final_pass'] for r in records) / len(records) * 100:.1f}% "
                f"elap={time.perf_counter() - t0:.0f}s",
                flush=True,
            )
        return records

    # Cached and uncached probes must leave later training rollouts on the same RNG stream.
    with torch.random.fork_rng(devices=None if torch.cuda.is_initialized() else []):
        torch.manual_seed(eval_config["seed"])
        if lora_path is not None:
            load_lora_checkpoint(model, lora_path, dev or next(model.parameters()).device)
            records = _run_inner()
        elif hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                records = _run_inner()
        else:
            records = _run_inner()

    n = len(records)
    raha_records = [r for r in records if r["is_raha"]]
    industry_records = [r for r in records if not r["is_raha"]]
    easy = [r for r in records if int(r.get("difficulty", 0)) == 1]
    medium = [r for r in records if int(r.get("difficulty", 0)) == 2]
    hard = [r for r in records if int(r.get("difficulty", 0)) >= 3]
    first_failures = [r for r in records if r["turn1_pass"] < 0.5]
    summary = {
        **eval_config,
        "n_tasks": len(records),
        "turn1_exact_pass": sum(r["turn1_pass"] for r in records) / n,
        "final_exact_pass": sum(r["final_pass"] for r in records) / n,
        "d1_final_pass": sum(r["final_pass"] for r in easy) / max(1, len(easy)),
        "d2_final_pass": sum(r["final_pass"] for r in medium) / max(1, len(medium)),
        "d3_final_pass": sum(r["final_pass"] for r in hard) / max(1, len(hard)),
        "raha_turn1_pass": sum(r["turn1_pass"] for r in raha_records) / max(1, len(raha_records)),
        "raha_final_pass": sum(r["final_pass"] for r in raha_records) / max(1, len(raha_records)),
        "industry_turn1_pass": sum(r["turn1_pass"] for r in industry_records) / max(1, len(industry_records)),
        "industry_final_pass": sum(r["final_pass"] for r in industry_records) / max(1, len(industry_records)),
        "repair_rescue_rate": (
            sum(r["repaired"] for r in first_failures) / len(first_failures) if first_failures else 0.0
        ),
        "contract_pass_rate": sum(r["contract_pass"] for r in records) / n,
        "zero_crash_rate": 1.0 - (sum(r["final_crashed"] for r in records) / n),
        "avg_turns": sum(r["turns_used"] for r in records) / n,
        "avg_gen_tokens": sum(r["gen_tokens"] for r in records) / n,
        "eval_sec": time.perf_counter() - t0,
    }
    payload = {"summary": summary, "records": records}
    if out_json:
        _atomic_write_json(out_json, payload)
    print(f"[ETL Eval DONE] {tag} -> {json.dumps(summary)}", flush=True)
    return payload


def train_etl_rlvr(
    model: nn.Module,
    tokenizer: Any,
    dev: torch.device,
    sandbox: TableETLSandbox,
    train_tasks: list[TableETLTask],
    algo: str,
    seed: int,
    steps: int,
    groups_per_step: int,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    lr: float,
    micro_batch_size: int,
    chunk_size: int,
    rollout_batch: int,
    lora_out: str,
    train_json_out: str,
    heldout_tasks: list[TableETLTask] | None = None,
    eval_every: int = 0,
    eval_batch: int = 16,
    out_dir: str | None = None,
    kl_coef: float = 0.01,
    cosine_lr: bool = False,
    init_lora: str | None = None,
    start_step: int = 0,
    run_tag: str = "",
) -> dict[str, Any]:
    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algo}")
    if not train_tasks or any(task.split != "train" for task in train_tasks):
        raise ValueError("Expected a non-empty training split without held-out tasks")
    if heldout_tasks:
        train_sources = {re.sub(r"_r\d+$", "", task.source_domain) for task in train_tasks}
        heldout_sources = {re.sub(r"_r\d+$", "", task.source_domain) for task in heldout_tasks}
        if train_sources & heldout_sources:
            raise ValueError("Training and held-out tasks share a source table")
    if (
        min(steps, groups_per_step, group_size, max_new_tokens, micro_batch_size, chunk_size, rollout_batch)
        < 1
    ):
        raise ValueError("Steps, group sizes, token limits and batch sizes must be positive")

    config = {
        "scoring_version": SCORING_VERSION,
        "algo": algo,
        "seed": seed,
        "steps": steps,
        "lr": lr,
        "model": getattr(model, "name_or_path", None),
        "groups_per_step": groups_per_step,
        "group_size": group_size,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "micro_batch_size": micro_batch_size,
        "chunk_size": chunk_size,
        "rollout_batch": rollout_batch,
        "kl_coef": 0.0 if algo == "dapo_full" else kl_coef,
        "cosine_lr": cosine_lr,
        "init_lora": str(init_lora) if init_lora else None,
        "start_step": start_step,
        "eval_every": eval_every,
        "eval_batch": eval_batch,
        "train_task_ids": [task.task_id for task in train_tasks],
    }
    if os.path.exists(lora_out) != os.path.exists(train_json_out):
        raise FileExistsError(
            "Found an unpaired training log or LoRA checkpoint. Use a fresh --out-dir or --run-tag"
        )
    if os.path.exists(train_json_out):
        with open(train_json_out, encoding="utf-8") as f:
            cached = json.load(f)
        if any(cached.get(key) != value for key, value in config.items()):
            raise ValueError("Cached training configuration differs. Choose another --run-tag or --out-dir")
        return cached

    if init_lora:
        load_lora_checkpoint(model, init_lora, dev)
        print(f"[ETL Train] Warm-started LoRA from {init_lora} (start_step={start_step})", flush=True)
    else:
        _reset_lora_weights(model, seed)

    is_dapo = algo == "dapo_full"
    is_drgrpo = algo in ("drgrpo_full", "drgrpo_tree_wide")
    is_tree = algo in ("tree_repair", "tree_repair_wide", "drgrpo_tree_wide")
    tree_trunks = 4 if algo in ("tree_repair_wide", "drgrpo_tree_wide") else 2
    upper_clip = 0.28 if is_dapo else None
    if is_tree and (group_size < tree_trunks or group_size % tree_trunks):
        raise ValueError(f"{algo} requires group_size to be a positive multiple of {tree_trunks}")
    if is_tree:
        advantage_fn = assign_tree_repair_advantages
    elif is_drgrpo:
        advantage_fn = assign_drgrpo_advantages
    else:
        advantage_fn = assign_grpo_advantages

    env = TableETLEnv(sandbox=sandbox, max_turns=2, timeout_sec=4.5)
    engine = MultiTurnRolloutEngine(
        model=model,
        tokenizer=tokenizer,
        env=env,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    learner = PolicyLearner(
        model=model,
        pad_token_id=tokenizer.pad_token_id,
        lr=lr,
        weight_decay=0.0,
        max_seq_len=max_new_tokens * 2 + 1200,
        micro_batch_size=micro_batch_size,
        clip_eps=0.2,
        clip_eps_high=upper_clip,
        kl_coef=config["kl_coef"],
        chunk_size=chunk_size,
        temperature=temperature,
        drgrpo_const_len=(max_new_tokens if is_drgrpo else None),
    )

    seed_everything(seed)
    rng = random.Random(seed + 101)
    deck: list[TableETLTask] = []

    def _draw(k: int) -> list[TableETLTask]:
        out: list[TableETLTask] = []
        while len(out) < k:
            if not deck:
                deck.extend(train_tasks)
                rng.shuffle(deck)
            out.append(deck.pop())
        return out

    if start_step > 0:
        for _ in range(start_step):
            _draw(groups_per_step)
        print(
            f"[ETL Train] Fast-forwarded task deck by {start_step} steps ({start_step * groups_per_step} tasks)",
            flush=True,
        )

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    tag_prefix = f"{algo}_s{seed}{('_' + run_tag) if run_tag else ''}"
    print(
        f"[ETL Train START] tag={tag_prefix} algo={algo} seed={seed} steps={steps} G={group_size} gps={groups_per_step} lr={lr}",
        flush=True,
    )

    for step_idx in range(1, steps + 1):
        if cosine_lr and steps > 1:
            prog = float(step_idx - 1) / float(steps - 1)
            current_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in learner.optimizer.param_groups:
                pg["lr"] = current_lr
        model.eval()
        _set_grad_ckpt(model, False)
        rollout_start = time.perf_counter()

        active_groups: list[RolloutGroup] = []
        all_groups: list[RolloutGroup] = []
        # DAPO resamples groups with identical rewards for up to three rounds.
        max_rounds = 3 if is_dapo else 1
        for _ in range(max_rounds):
            need = groups_per_step - len(active_groups)
            if need <= 0:
                break
            batch_tasks = _draw(need)
            if is_tree:
                groups = rollout_etl_tree_repair_batch(
                    engine,
                    batch_tasks,
                    group_size=group_size,
                    num_trunks=tree_trunks,
                    policy_version=learner.policy_version,
                    max_gpu_batch=rollout_batch,
                )
            else:
                groups = engine.rollout_flat_groups_batch(
                    batch_tasks,
                    group_size=group_size,
                    policy_version=learner.policy_version,
                    max_gpu_batch=rollout_batch,
                )
            all_groups.extend(groups)
            if is_dapo:
                for g in groups:
                    rs = [trajectory.shaped_reward for trajectory in g.trajectories]
                    if (max(rs) - min(rs)) > 1e-6:
                        active_groups.append(g)

        groups_to_train = active_groups or all_groups[:groups_per_step]
        rollout_sec = time.perf_counter() - rollout_start

        generated_tokens = sum(
            len(turn.action_token_ids)
            for g in all_groups
            for trajectory in g.trajectories
            for turn in trajectory.turns
            if not turn.is_shared_prefix
        )
        active_group_count = sum(
            1
            for g in groups_to_train
            if (
                max(trajectory.shaped_reward for trajectory in g.trajectories)
                - min(trajectory.shaped_reward for trajectory in g.trajectories)
            )
            > 1e-6
        )
        exact_pass_rate = sum(
            1.0 for g in groups_to_train for trajectory in g.trajectories if trajectory.terminal_reward >= 1.0
        ) / max(1, sum(len(g.trajectories) for g in groups_to_train))
        shaped_mean = sum(
            trajectory.shaped_reward for g in groups_to_train for trajectory in g.trajectories
        ) / max(1, sum(len(g.trajectories) for g in groups_to_train))

        if dev.type == "cuda":
            torch.cuda.empty_cache()
        _set_grad_ckpt(model, True)
        metrics = learner.update_from_groups(groups_to_train, advantage_fn)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        metrics["step"] = float(step_idx)
        metrics["rollout_sec"] = float(rollout_sec)
        metrics["elapsed_sec"] = float(time.perf_counter() - t0)
        metrics["active_group_rate"] = float(active_group_count) / max(1, len(groups_to_train))
        metrics["exact_pass_rate"] = float(exact_pass_rate)
        metrics["shaped_mean"] = float(shaped_mean)
        metrics["total_gen_tokens"] = float(generated_tokens)
        history.append(metrics)

        print(
            f"[Step {step_idx:02d}/{steps}] {algo}_s{seed} "
            f"exact={exact_pass_rate:.3f} shaped={shaped_mean:.3f} act_grp={metrics['active_group_rate']:.2f} "
            f"clip={metrics.get('clip_frac', 0.0):.4f} kl={metrics.get('kl', 0.0):.4f} "
            f"gtok={int(generated_tokens)} r_sec={rollout_sec:.1f}s elap={metrics['elapsed_sec']:.0f}s",
            flush=True,
        )

        if eval_every > 0 and step_idx % eval_every == 0 and step_idx < steps and heldout_tasks and out_dir:
            checkpoint_path = os.path.join(out_dir, f"lora_{tag_prefix}_step{step_idx}.pt")
            checkpoint_eval = os.path.join(out_dir, f"eval_{tag_prefix}_step{step_idx}_heldout.json")
            checkpoint_state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
            torch.save(
                {"algo": algo, "seed": seed, "step": step_idx, "lora_state": checkpoint_state},
                checkpoint_path,
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            evaluate_etl_benchmark(
                model,
                tokenizer,
                sandbox,
                heldout_tasks,
                max_turns=2,
                max_new_tokens=max_new_tokens,
                temperature=0.2,
                max_gpu_batch=eval_batch,
                tag=f"{tag_prefix}_step{step_idx}_2turn",
                lora_path=checkpoint_path,
                dev=dev,
                out_json=checkpoint_eval,
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    final_lora = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    os.makedirs(os.path.dirname(os.path.abspath(lora_out)), exist_ok=True)
    torch.save({"algo": algo, "seed": seed, "lora_state": final_lora}, lora_out)
    payload = {**config, "step_history": history}
    _atomic_write_json(train_json_out, payload)
    print(f"[ETL Train DONE] {algo}_s{seed} -> {lora_out}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Messy-Table Pandas Auto-ETL Multi-Turn RLVR")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--data-dir", type=str, default="data/table_etl/tasks_v1")
    parser.add_argument("--train-json", type=str, default="train_tasks.json")
    parser.add_argument("--out-dir", type=str, default="results/table_etl_v1")
    parser.add_argument("--cache-dir", type=str, default=None)
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--probe-only", action="store_true")
    parser.add_argument(
        "--algos", type=str, nargs="+", choices=ALGORITHMS, default=["grpo", "dapo_full", "tree_repair"]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--groups-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--train-temp", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--rollout-batch", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--sandbox-workers", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--init-lora", type=str, default=None)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--run-tag", type=str, default="")
    probe.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()

    heldout_tasks = load_etl_tasks(os.path.join(args.data_dir, "heldout_real_tasks.json"))
    train_tasks = [] if args.probe_only else load_etl_tasks(os.path.join(args.data_dir, args.train_json))
    print(f"[Init] Loaded train={len(train_tasks)} heldout_real={len(heldout_tasks)}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    model, tokenizer = load_lora_causal_lm(
        args.model,
        device=dev,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        gradient_checkpointing=True,
        cache_dir=args.cache_dir,
    )

    sandbox = TableETLSandbox(max_workers=args.sandbox_workers)
    try:
        # Reference-guided baseline probes.
        if not args.skip_probe:
            evaluate_etl_benchmark(
                model,
                tokenizer,
                sandbox,
                heldout_tasks,
                max_turns=1,
                max_new_tokens=args.max_new_tokens,
                temperature=0.2,
                max_gpu_batch=args.eval_batch,
                tag="base_1turn",
                out_json=os.path.join(args.out_dir, "eval_base_1turn_heldout.json"),
            )
            evaluate_etl_benchmark(
                model,
                tokenizer,
                sandbox,
                heldout_tasks,
                max_turns=2,
                max_new_tokens=args.max_new_tokens,
                temperature=0.2,
                max_gpu_batch=args.eval_batch,
                tag="base_2turn",
                out_json=os.path.join(args.out_dir, "eval_base_2turn_heldout.json"),
            )
        if args.probe_only:
            return

        # Train each algorithm and evaluate with the same reference-guided protocol.
        for algo in args.algos:
            tag_prefix = f"{algo}_s{args.seed}{('_' + args.run_tag) if args.run_tag else ''}"
            lora_path = os.path.join(args.out_dir, f"lora_{tag_prefix}.pt")
            train_json = os.path.join(args.out_dir, f"train_{tag_prefix}.json")
            train_etl_rlvr(
                model,
                tokenizer,
                dev,
                sandbox,
                train_tasks,
                algo=algo,
                seed=args.seed,
                steps=args.steps,
                groups_per_step=args.groups_per_step,
                group_size=args.group_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.train_temp,
                lr=args.lr,
                micro_batch_size=args.micro_batch_size,
                chunk_size=args.chunk_size,
                rollout_batch=args.rollout_batch,
                lora_out=lora_path,
                train_json_out=train_json,
                heldout_tasks=heldout_tasks,
                eval_every=args.eval_every,
                eval_batch=args.eval_batch,
                out_dir=args.out_dir,
                kl_coef=args.kl_coef,
                cosine_lr=args.cosine_lr,
                init_lora=args.init_lora,
                start_step=args.start_step,
                run_tag=args.run_tag,
            )
            evaluate_etl_benchmark(
                model,
                tokenizer,
                sandbox,
                heldout_tasks,
                max_turns=2,
                max_new_tokens=args.max_new_tokens,
                temperature=0.2,
                max_gpu_batch=args.eval_batch,
                tag=f"{tag_prefix}_2turn",
                lora_path=lora_path,
                dev=dev,
                out_json=os.path.join(args.out_dir, f"eval_{tag_prefix}_heldout.json"),
            )
    finally:
        sandbox.close()


if __name__ == "__main__":
    main()
