from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from autoetl_rl.core.rollout_engine import MultiTurnRolloutEngine, kv_cached_sample_batch
from autoetl_rl.envs.table_etl_env import (
    SCORING_VERSION,
    TableETLEnv,
    TableETLSandbox,
    TableETLTask,
    extract_python_code,
)
from autoetl_rl.model_utils import load_lora_causal_lm, load_lora_checkpoint, seed_everything
from scripts.run_table_etl_rlvr import (
    _atomic_write_json,
    _set_grad_ckpt,
    evaluate_etl_benchmark,
    load_etl_tasks,
)


def select_blind_winner(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select ONE candidate strictly using non-leaking sandbox signals.

    NEVER inspects gold labels (`exact_ok`). Ranking order:
      1. Nonempty contract pass, empty contract pass, other execution, crash.
      2. Within the best tier, Self-Consistency majority vote on canonical
         output DataFrame hash (`out_hash`).
      3. Tie-breakers: anchor candidate (`cand_idx == 0`), fewer `turns_used`,
         lower `cand_idx`.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    def _tier(c: dict[str, Any]) -> int:
        rows = int(c.get("out_rows", 1))
        if c.get("contract_ok") and rows > 0:
            return 3
        if c.get("contract_ok"):
            return 2
        if not c.get("crashed", True):
            return 1
        return 0

    best_tier = max(_tier(c) for c in candidates)
    pool = [c for c in candidates if _tier(c) == best_tier]

    hash_counts = Counter(c.get("out_hash", "") for c in pool if c.get("out_hash"))

    def _score(c: dict[str, Any]) -> tuple:
        h = c.get("out_hash", "")
        votes = hash_counts[h] if h else 0
        is_anchor = 1 if int(c.get("cand_idx", 99)) == 0 else 0
        turns = int(c.get("turns_used", 99))
        idx = int(c.get("cand_idx", 99))
        return (votes, is_anchor, -turns, -idx)

    return max(pool, key=_score)


def _summarize_records(
    records: list[dict[str, Any]],
    tag: str,
    max_turns: int,
    best_of_k: int,
    max_new_tokens: int,
    eval_sec: float | None,
) -> dict[str, Any]:
    n = max(1, len(records))
    raha_records = [r for r in records if r["is_raha"]]
    industry_records = [r for r in records if not r["is_raha"]]
    easy = [r for r in records if int(r.get("difficulty", 0)) == 1]
    medium = [r for r in records if int(r.get("difficulty", 0)) == 2]
    hard = [r for r in records if int(r.get("difficulty", 0)) >= 3]
    summary = {
        "tag": tag,
        "mode": "blind_best_of_k",
        "max_turns": max_turns,
        "best_of_k": best_of_k,
        "max_new_tokens": max_new_tokens,
        "n_tasks": len(records),
        "final_exact_pass": sum(r["final_pass"] for r in records) / n,
        "oracle_pass_at_k": sum(r["oracle_pass_at_k"] for r in records) / n,
        "anchor_exact_pass": sum(r["anchor_pass"] for r in records) / n,
        "d1_final_pass": sum(r["final_pass"] for r in easy) / max(1, len(easy)),
        "d2_final_pass": sum(r["final_pass"] for r in medium) / max(1, len(medium)),
        "d3_final_pass": sum(r["final_pass"] for r in hard) / max(1, len(hard)),
        "raha_final_pass": sum(r["final_pass"] for r in raha_records) / max(1, len(raha_records)),
        "industry_final_pass": sum(r["final_pass"] for r in industry_records) / max(1, len(industry_records)),
        "contract_pass_rate": sum(r["contract_pass"] for r in records) / n,
        "zero_crash_rate": 1.0 - (sum(r["final_crashed"] for r in records) / n),
        "avg_turns_winner": sum(r["turns_used"] for r in records) / n,
        "avg_total_gen_tokens": sum(r["total_gen_tokens"] for r in records) / n,
        "eval_sec": eval_sec,
    }
    return summary


def _adapter_context(model, checkpoint: str, device):
    if checkpoint.lower() == "base":
        return model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext()
    load_lora_checkpoint(model, checkpoint, device)
    return nullcontext()


def _audit_winners(engine, tasks, winners, max_gpu_batch):
    """Allow an extra check using only the selected code and its own output."""
    blind_env = engine.env
    audit_tokens = [0] * len(tasks)
    audit_indices: list[int] = []
    audit_prompt_ids: list[list[int]] = []
    for task_index, (task, winner) in enumerate(zip(tasks, winners)):
        if not (winner.get("contract_ok") and winner.get("out_rows", 0) > 0 and winner.get("out_summary")):
            continue
        messages = blind_env.format_initial_messages(task)
        messages.append({"role": "assistant", "content": f"```python\n{winner['code']}\n```"})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your code ran without errors and passed basic schema checks, producing:\n"
                    f"{winner['out_summary']}\n\n"
                    "Carefully audit your OWN code and output above against EVERY rule in the specification "
                    "(hidden edge rows, regex/unit extraction, missing value handling, deduplication, rounding, "
                    "column order, and sort order). If your code already satisfies 100% of the specification with zero bugs, "
                    "reply with ONLY `VERIFIED_OK`. Otherwise, output ONLY the complete corrected ```python ... ``` block."
                ),
            }
        )
        audit_indices.append(task_index)
        audit_prompt_ids.append(engine._encode_chat_prompt(messages))
    if not audit_prompt_ids:
        return audit_tokens
    samples = kv_cached_sample_batch(
        engine.model,
        engine.tokenizer,
        audit_prompt_ids,
        max_new_tokens=engine.max_new_tokens,
        temperature=0.15,
        top_p=0.95,
        max_gpu_batch=max_gpu_batch,
    )
    jobs, revisions = [], []
    for index, (token_ids, _, _, text) in zip(audit_indices, samples, strict=True):
        audit_tokens[index] = len(token_ids)
        code = extract_python_code(text)
        if "def clean_df" not in code or code == winners[index]["code"]:
            continue
        task = tasks[index]
        jobs.append((code, task.dirty_csv_path, "", task.contract, blind_env.timeout_sec))
        revisions.append((index, code))
    for (index, code), result in zip(revisions, blind_env.sandbox.run_batch(jobs), strict=True):
        rows = result.get("out_shape", [0])[0]
        if result["contract_ok"] and not result["crashed"] and rows > 0:
            winners[index] = {
                **winners[index],
                "code": code,
                "out_rows": rows,
                "out_hash": result["out_hash"],
                "out_summary": result["out_summary"],
                "audited_revised": True,
            }
    return audit_tokens


def _score_candidates(tasks, candidates, winners, sandbox):
    """Open references only after all selection and optional revisions are complete."""
    jobs = []
    for task, group, winner in zip(tasks, candidates, winners, strict=True):
        for candidate in group:
            jobs.append((candidate["code"], task.dirty_csv_path, task.gold_json_path, task.contract, 5.0))
        if winner.get("audited_revised"):
            jobs.append((winner["code"], task.dirty_csv_path, task.gold_json_path, task.contract, 5.0))
    results = iter(sandbox.run_batch(jobs))
    for group, winner in zip(candidates, winners, strict=True):
        scores = [next(results) for _ in group]
        final = next(results) if winner.get("audited_revised") else scores[winner["cand_idx"]]
        yield [bool(score["exact_ok"]) for score in scores], final


def evaluate_blind_best_of_k(
    model: torch.nn.Module,
    tokenizer: Any,
    sandbox: TableETLSandbox,
    tasks: list[TableETLTask],
    lora_paths: list[str],
    dev: torch.device,
    best_of_k: int = 4,
    max_turns: int = 3,
    max_new_tokens: int = 1024,
    anchor_temp: float = 0.2,
    sample_temp: float = 0.45,
    max_gpu_batch: int = 16,
    base_seed: int = 42,
    tag: str = "blind_bok4",
    out_json: str | None = None,
    blind_self_audit: bool = False,
) -> dict[str, Any]:
    """Generate and rank candidates using only public checks. Score against references afterwards."""
    if not tasks or not lora_paths or min(best_of_k, max_turns, max_new_tokens, max_gpu_batch) < 1:
        raise ValueError("Provide tasks, at least one model and positive K, turn, token and batch sizes")
    if any(not task.gold_json_path for task in tasks):
        raise ValueError("A reference path is required for post-selection scoring")
    if out_json and Path(out_json).exists():
        raise FileExistsError(f"Choose a new --out-json to preserve the previous evaluation: {out_json}")

    start_time = time.perf_counter()
    model.eval()
    _set_grad_ckpt(model, False)
    blind_env = TableETLEnv(sandbox, max_turns=max_turns, timeout_sec=5.0, blind_contract_only=True)
    candidates_by_task: list[list[dict[str, Any]]] = [[] for _ in tasks]
    for index in range(best_of_k):
        checkpoint = lora_paths[index % len(lora_paths)]
        temperature = anchor_temp if index == 0 else sample_temp
        seed_everything(base_seed + index * 1009)
        engine = MultiTurnRolloutEngine(model, tokenizer, blind_env, max_new_tokens, temperature)
        with _adapter_context(model, checkpoint, dev):
            for start in range(0, len(tasks), max_gpu_batch):
                batch = tasks[start : start + max_gpu_batch]
                groups = engine.rollout_flat_groups_batch(
                    batch,
                    group_size=1,
                    policy_version=0,
                    max_gpu_batch=max_gpu_batch,
                )
                if len(groups) != len(batch):
                    raise RuntimeError("Missing candidate groups for an evaluation batch")
                for offset, group in enumerate(groups):
                    trajectory = group.trajectories[0]
                    result = trajectory.metadata
                    candidates_by_task[start + offset].append(
                        {
                            "cand_idx": index,
                            "lora": os.path.basename(checkpoint),
                            "code": extract_python_code(trajectory.turns[-1].action_text),
                            "turns_used": len(trajectory.turns),
                            "gen_tokens": sum(len(turn.action_token_ids) for turn in trajectory.turns),
                            "crashed": result["crashed"],
                            "contract_ok": result["contract_ok"],
                            "out_rows": result.get("out_shape", [0])[0],
                            "out_hash": result.get("out_hash", ""),
                            "out_summary": result.get("out_summary", ""),
                        }
                    )
        passed = sum(group[-1]["contract_ok"] for group in candidates_by_task)
        print(
            f"[Blind-BoK] {tag} k={index + 1}/{best_of_k} {os.path.basename(checkpoint)} T={temperature} contract={passed}/{len(tasks)}",
            flush=True,
        )

    winners = [select_blind_winner(group) for group in candidates_by_task]
    prefix_winners = [select_blind_winner(group[:4]) for group in candidates_by_task] if best_of_k > 4 else []
    audit_tokens = [0] * len(tasks)
    if blind_self_audit:
        seed_everything(base_seed + 9999)
        with _adapter_context(model, lora_paths[0], dev):
            audit_tokens = _audit_winners(engine, tasks, winners, max_gpu_batch)

    records = []
    prefix_records = []
    scores = _score_candidates(tasks, candidates_by_task, winners, sandbox)
    for index, (task, winner, group, (exact, final)) in enumerate(
        zip(tasks, winners, candidates_by_task, scores, strict=True)
    ):
        common = {
            "task_id": task.task_id,
            "source_domain": task.source_domain,
            "is_raha": task.source_domain.startswith("raha_"),
            "has_hidden_edge_rows": task.has_hidden_edge_rows,
            "difficulty": task.difficulty,
            "anchor_pass": float(exact[0]),
        }
        records.append(
            {
                **common,
                "winner_cand_idx": winner["cand_idx"],
                "winner_lora": winner["lora"],
                "audited_revised": winner.get("audited_revised", False),
                "turns_used": winner["turns_used"],
                "audit_gen_tokens": audit_tokens[index],
                "total_gen_tokens": sum(c["gen_tokens"] for c in group) + audit_tokens[index],
                "pre_audit_pass": float(exact[winner["cand_idx"]]),
                "final_pass": float(final["exact_ok"]),
                "oracle_pass_at_k": float(any(exact)),
                "contract_pass": float(winner["contract_ok"]),
                "final_crashed": float(winner["crashed"]),
                "n_contract_ok_cands": sum(c["contract_ok"] for c in group),
                "n_unique_hashes": len({c["out_hash"] for c in group if c["out_hash"]}),
                "last_obs": final.get("feedback", "")[:240],
            }
        )
        if prefix_winners:
            prefix = prefix_winners[index]
            prefix_records.append(
                {
                    **common,
                    "turns_used": prefix["turns_used"],
                    "total_gen_tokens": sum(c["gen_tokens"] for c in group[:4]),
                    "final_pass": float(exact[prefix["cand_idx"]]),
                    "oracle_pass_at_k": float(any(exact[:4])),
                    "contract_pass": float(prefix["contract_ok"]),
                    "final_crashed": float(prefix["crashed"]),
                }
            )
    summary = _summarize_records(
        records, tag, max_turns, best_of_k, max_new_tokens, time.perf_counter() - start_time
    )
    summary.update(
        scoring_version=SCORING_VERSION,
        seed=base_seed,
        model=getattr(model, "name_or_path", None),
        lora_paths=[os.path.basename(path) for path in lora_paths],
        anchor_temp=anchor_temp,
        sample_temp=sample_temp,
        blind_self_audit=blind_self_audit,
        pre_audit_exact_pass=sum(row["pre_audit_pass"] for row in records) / len(records),
        n_audited_revised=sum(row["audited_revised"] for row in records),
    )
    prefix_summaries = {}
    if prefix_records:
        prefix_summaries["bok4"] = _summarize_records(
            prefix_records,
            f"{tag}_prefix_k4",
            max_turns,
            4,
            max_new_tokens,
            eval_sec=None,
        )
    payload = {"summary": summary, "prefix_summaries": prefix_summaries, "records": records}
    if out_json:
        _atomic_write_json(out_json, payload)
    print(f"[Blind-BoK DONE] {tag} -> {json.dumps(summary)}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate with reference-guided repair or blind Best-of-K selection"
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/table_etl/tasks_v1")
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["multiturn", "blind_bok"], default="multiturn")
    parser.add_argument("--lora-paths", type=str, nargs="+", default=["base"])
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--best-of-k", type=int, default=4)
    parser.add_argument("--anchor-temp", type=float, default=0.2)
    parser.add_argument("--sample-temp", type=float, default=0.45)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--sandbox-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="eval_tts")
    parser.add_argument("--blind-self-audit", action="store_true")
    args = parser.parse_args()

    if args.mode == "multiturn" and (len(args.lora_paths) != 1 or args.blind_self_audit):
        parser.error("multiturn evaluates one checkpoint and does not run blind self-audit")
    if args.mode == "blind_bok" and len(args.lora_paths) > args.best_of_k:
        parser.error("More checkpoints than candidates; increase --best-of-k")
    heldout_tasks = load_etl_tasks(os.path.join(args.data_dir, "heldout_real_tasks.json"))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_lora_causal_lm(
        args.model,
        device=dev,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        gradient_checkpointing=False,
        cache_dir=args.cache_dir,
    )
    sandbox = TableETLSandbox(max_workers=args.sandbox_workers)
    try:
        if args.mode == "multiturn":
            checkpoint = None if args.lora_paths[0].lower() == "base" else args.lora_paths[0]
            seed_everything(args.seed)
            evaluate_etl_benchmark(
                model,
                tokenizer,
                sandbox,
                heldout_tasks,
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                temperature=args.anchor_temp,
                max_gpu_batch=args.eval_batch,
                tag=args.tag,
                lora_path=checkpoint,
                dev=dev,
                out_json=args.out_json,
            )
        else:
            evaluate_blind_best_of_k(
                model,
                tokenizer,
                sandbox,
                heldout_tasks,
                lora_paths=args.lora_paths,
                dev=dev,
                best_of_k=args.best_of_k,
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                anchor_temp=args.anchor_temp,
                sample_temp=args.sample_temp,
                max_gpu_batch=args.eval_batch,
                base_seed=args.seed,
                tag=args.tag,
                out_json=args.out_json,
                blind_self_audit=args.blind_self_audit,
            )
    finally:
        sandbox.close()


if __name__ == "__main__":
    main()
