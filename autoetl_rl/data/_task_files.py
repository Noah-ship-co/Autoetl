"""Save benchmark inputs, public contracts and private references."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd

from autoetl_rl.envs.table_etl_env import (
    TableETLTask,
    profile_dataframe_for_prompt,
    serialize_gold_df,
)


def save_task_artifacts(
    out_root: str,
    task_id: str,
    split: str,
    source_domain: str,
    df_dirty: pd.DataFrame,
    instruction: str,
    ref_code: str,
    contract: dict[str, Any],
    has_hidden_edge_rows: bool,
    difficulty: int,
) -> TableETLTask:
    task_dir = os.path.join(out_root, split, task_id)
    os.makedirs(task_dir, exist_ok=True)
    dirty_path = os.path.join(task_dir, "dirty.csv")
    gold_path = os.path.join(task_dir, "gold.json")

    df_dirty.to_csv(dirty_path, index=False)
    # Reload with standard pd.read_csv so prompt profile & reference gold match runtime 100%!
    df_reloaded = pd.read_csv(dirty_path)
    namespace: dict[str, Any] = {"pd": pd, "np": np, "re": re}
    exec(compile(ref_code, f"<ref:{task_id}>", "exec"), namespace, namespace)
    df_gold = namespace["clean_df"](df_reloaded.copy())
    if not isinstance(df_gold, pd.DataFrame) or df_gold.empty:
        raise ValueError(f"Empty reference output for {task_id}")

    gold_payload = serialize_gold_df(df_gold)
    with open(gold_path, "w", encoding="utf-8") as f:
        json.dump(gold_payload, f, ensure_ascii=False)

    # Derive the public schema from the reference if the specification leaves it implicit.
    final_contract = dict(contract)
    final_contract.setdefault("required_columns", gold_payload["columns"])
    final_contract.setdefault("col_types", gold_payload["col_kinds"])

    profile = profile_dataframe_for_prompt(df_reloaded, preview_rows=8)
    rel_dirty = os.path.relpath(dirty_path, out_root).replace("\\", "/")
    rel_gold = os.path.relpath(gold_path, out_root).replace("\\", "/")
    return TableETLTask(
        task_id=task_id,
        source_domain=source_domain,
        split=split,
        dirty_csv_path=rel_dirty,
        gold_json_path=rel_gold,
        instruction=instruction.strip(),
        profile_summary=profile,
        contract=final_contract,
        has_hidden_edge_rows=has_hidden_edge_rows,
        ref_code=ref_code.strip(),
        difficulty=difficulty,
    )
