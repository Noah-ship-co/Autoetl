"""Build the benchmark and verify every reference with the same worker as evaluation."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

from autoetl_rl.data import HELDOUT_INDUSTRY_TABLES
from autoetl_rl.data._industry_tasks import build_industry_tasks
from autoetl_rl.data._raha_tasks import build_raha_tasks
from autoetl_rl.envs.table_etl_env import TableETLSandbox, TableETLTask


def _read_source_csv(path: str) -> pd.DataFrame | None:
    try:
        table = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        table = pd.read_csv(path, encoding="latin1")
    return table if len(table) >= 25 and len(table.columns) >= 3 else None


def build_all_table_etl_datasets(
    data_root: str,
    verify_workers: int = 8,
    *,
    output_dir: str | None = None,
) -> dict[str, Any]:
    raw_raha = os.path.join(data_root, "raw", "raha")
    raw_ind = os.path.join(data_root, "raw", "train_tables")
    out_root = output_dir or os.path.join(data_root, "tasks_v1")
    os.makedirs(out_root, exist_ok=True)

    rng = random.Random(2026)

    heldout_tasks = build_raha_tasks(raw_raha, out_root)
    print(f"[Build] Raha tasks: {len(heldout_tasks)}", flush=True)

    train_tasks: list[TableETLTask] = []
    heldout_sources: set[str] = set()
    for path in sorted(Path(raw_ind).glob("*.csv"), key=lambda path: path.name):
        table_name = path.stem
        table = _read_source_csv(str(path))
        if table is None:
            print(f"[Skip] {table_name}: fewer than 25 rows or 3 columns")
            continue
        is_heldout = table_name in HELDOUT_INDUSTRY_TABLES
        split = "heldout_real" if is_heldout else "train"
        slices = [table_name] if is_heldout else [f"{table_name}_r0", f"{table_name}_r1"]
        for slice_name in slices:
            generated = build_industry_tasks(slice_name, table, split, out_root, rng)
            if not generated:
                print(f"[Skip] {table_name}: fewer than two eligible numeric columns")
                break
            if is_heldout:
                heldout_sources.add(table_name)
                heldout_tasks.extend(generated)
            else:
                train_tasks.extend(generated)

    if not train_tasks or heldout_sources != HELDOUT_INDUSTRY_TABLES:
        missing = sorted(HELDOUT_INDUSTRY_TABLES - heldout_sources)
        raise ValueError(
            f"Incomplete benchmark: {len(train_tasks)} training tasks, missing held-out tables {missing}"
        )

    return _verify_and_write(out_root, train_tasks, heldout_tasks, verify_workers)


def _verify_and_write(
    out_root: str, train_tasks: list[TableETLTask], heldout_tasks: list[TableETLTask], verify_workers: int
) -> dict[str, Any]:
    print(
        f"[Build] Verifying {len(train_tasks)} training and {len(heldout_tasks)} held-out tasks", flush=True
    )
    all_tasks = heldout_tasks + train_tasks
    if len({task.task_id for task in all_tasks}) != len(all_tasks):
        raise ValueError("Duplicate task IDs across the benchmark")
    sandbox = TableETLSandbox(max_workers=verify_workers)
    try:
        jobs = [
            (
                t.ref_code,
                os.path.join(out_root, t.dirty_csv_path),
                os.path.join(out_root, t.gold_json_path),
                t.contract,
                30.0,
            )
            for t in all_tasks
        ]
        results = sandbox.run_batch(jobs)
    finally:
        sandbox.close()

    failed = [
        (t.task_id, r)
        for t, r in zip(all_tasks, results, strict=True)
        if not (r.get("exact_ok") and r.get("contract_ok"))
    ]
    if failed:
        for tid, r in failed[:5]:
            print(f"[SELF-VERIFY FAIL] {tid}: {r}", flush=True)
        raise RuntimeError(
            f"{len(failed)}/{len(all_tasks)} tasks failed reference sandbox self-verification!"
        )

    train_json = os.path.join(out_root, "train_tasks.json")
    held_json = os.path.join(out_root, "heldout_real_tasks.json")
    with open(train_json, "w", encoding="utf-8") as f:
        json.dump([t.to_dict() for t in train_tasks], f, indent=2, ensure_ascii=False)
    with open(held_json, "w", encoding="utf-8") as f:
        json.dump([t.to_dict() for t in heldout_tasks], f, indent=2, ensure_ascii=False)

    summary = {
        "n_train_tasks": len(train_tasks),
        "n_heldout_real_tasks": len(heldout_tasks),
        "n_raha_tasks": sum(1 for t in heldout_tasks if t.source_domain.startswith("raha_")),
        "n_train_tables": len({re.sub(r"_r\d+$", "", task.source_domain) for task in train_tasks}),
        "n_heldout_tables": len({task.source_domain for task in heldout_tasks}),
        "all_ref_verified": True,
        "train_json": train_json,
        "heldout_json": held_json,
    }
    print(f"[Build VERIFIED 100%] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def build_example_dataset(output_dir: str, verify_workers: int = 4) -> dict[str, Any]:
    """Provide small generated inputs for testing the pipeline without external datasets."""
    rng = random.Random(2026)
    train = pd.DataFrame({"price": range(10, 50), "units": range(1, 41), "group": ["A", "B"] * 20})
    heldout = pd.DataFrame({"distance": range(50, 130, 2), "hours": range(3, 43), "area": ["E", "W"] * 20})
    train_tasks = build_industry_tasks("example_orders", train, "train", output_dir, rng)
    heldout_tasks = build_industry_tasks("example_trips", heldout, "heldout_real", output_dir, rng)
    return _verify_and_write(output_dir, train_tasks, heldout_tasks, verify_workers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", default=str(Path(__file__).resolve().parents[2] / "data" / "table_etl")
    )
    parser.add_argument("--output-dir", help="Defaults to DATA_ROOT/tasks_v1")
    parser.add_argument("--verify-workers", type=int, default=8)
    parser.add_argument(
        "--example", action="store_true", help="Build a separate synthetic example in data/example_tasks"
    )
    args = parser.parse_args()
    if args.example:
        build_example_dataset(args.output_dir or "data/example_tasks", args.verify_workers)
        return
    build_all_table_etl_datasets(args.data_root, args.verify_workers, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
