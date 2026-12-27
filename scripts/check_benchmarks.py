"""Recompute archived metrics and compare the matched Best-of-4 runs. No model or data needed."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean


def summarize(records: list[dict]) -> dict:
    def average(rows, key="final_pass"):
        return mean(row[key] for row in rows) if rows else 0.0

    domains = {
        "raha": [row for row in records if row["is_raha"]],
        "industry": [row for row in records if not row["is_raha"]],
    }
    summary = {
        "n_tasks": len(records),
        "final_exact_pass": average(records),
        "zero_crash_rate": 1 - average(records, "final_crashed"),
    }
    if "contract_pass" in records[0]:
        summary["contract_pass_rate"] = average(records, "contract_pass")
    for domain, rows in domains.items():
        summary[f"{domain}_final_pass"] = average(rows)
    for level in (1, 2, 3):
        summary[f"d{level}_final_pass"] = average([row for row in records if row["difficulty"] == level])
    if "turn1_pass" in records[0]:
        failed = [row for row in records if not row["turn1_pass"]]
        summary.update(
            turn1_exact_pass=average(records, "turn1_pass"),
            avg_turns=average(records, "turns_used"),
            avg_gen_tokens=average(records, "gen_tokens"),
            repair_rescue_rate=average(failed, "repaired"),
        )
        for domain, rows in domains.items():
            summary[f"{domain}_turn1_pass"] = average(rows, "turn1_pass")
    else:
        summary.update(
            anchor_exact_pass=average(records, "anchor_pass"),
            oracle_pass_at_k=average(records, "oracle_pass_at_k"),
            avg_turns_winner=average(records, "turns_used"),
            avg_total_gen_tokens=average(records, "total_gen_tokens"),
        )
        if "pre_audit_pass" in records[0]:
            summary.update(
                pre_audit_exact_pass=average(records, "pre_audit_pass"),
                n_audited_revised=sum(row["audited_revised"] for row in records),
            )
    return summary


def check_archive(root: Path) -> dict:
    files = sorted(root.glob("*/eval_*.json"))
    if not files:
        raise FileNotFoundError(f"No archived evaluations under {root}")
    expected = None
    checked = 0
    runs = {}
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows, reported = payload["records"], payload["summary"]
        tasks = {
            row["task_id"]: (row["source_domain"], row["difficulty"], row["has_hidden_edge_rows"])
            for row in rows
        }
        if len(tasks) != len(rows) or not rows or (expected is not None and tasks != expected):
            raise ValueError(f"{path.name}: missing, duplicated or mismatched tasks")
        expected = tasks
        for name, value in summarize(rows).items():
            if not math.isclose(reported[name], value, abs_tol=1e-12):
                raise ValueError(f"{path.name}: {name} reports {reported[name]}, expected {value}")
            checked += 1
        if path.parent.name == "table_etl_coder7b":
            runs[path.stem] = payload
    baseline = runs["eval_base_blind_bok4"]
    ensemble = runs["eval_ensemble_7b_blind_bok4"]
    for key in ("mode", "best_of_k", "max_turns", "max_new_tokens"):
        if baseline["summary"][key] != ensemble["summary"][key]:
            raise ValueError(f"Different protocols for {key}")
    before = {row["task_id"]: int(row["final_pass"]) for row in baseline["records"]}
    after = {row["task_id"]: int(row["final_pass"]) for row in ensemble["records"]}
    wins = sum(after[k] > before[k] for k in before)
    losses = sum(after[k] < before[k] for k in before)
    return {
        "evaluations": len(files),
        "checked_summary_fields": checked,
        "tasks_per_evaluation": len(before),
        "base_correct": sum(before.values()),
        "ensemble_correct": sum(after.values()),
        "wins": wins,
        "losses": losses,
        "change_percentage_points": round(100 * (wins - losses) / len(before), 2),
    }


if __name__ == "__main__":
    print(json.dumps(check_archive(Path(__file__).resolve().parents[1] / "benchmarks"), indent=2))
