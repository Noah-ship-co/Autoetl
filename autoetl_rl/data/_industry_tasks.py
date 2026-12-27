"""Apply the eight cleaning task templates to sampled source tables."""

from __future__ import annotations

import random
import re
from datetime import date, timedelta

import pandas as pd

from autoetl_rl.data._task_files import save_task_artifacts
from autoetl_rl.envs.table_etl_env import TableETLTask


def _pick_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_columns = []
    text_columns = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            if df[c].notna().sum() >= max(15, int(0.6 * len(df))) and df[c].nunique(dropna=True) >= 4:
                numeric_columns.append(str(c))
        elif df[c].dtype == object or str(df[c].dtype) == "string":
            if df[c].notna().sum() >= max(15, int(0.6 * len(df))) and 2 <= df[c].nunique(dropna=True) <= 200:
                # Avoid huge text paragraphs
                avg_len = df[c].dropna().astype(str).str.len().mean()
                if avg_len <= 32:
                    text_columns.append(str(c))
    return numeric_columns, text_columns


def build_industry_tasks(
    table_name: str,
    df_base: pd.DataFrame,
    split: str,
    out_root: str,
    rng: random.Random,
) -> list[TableETLTask]:
    """Generate diverse, multi-step, hidden-edge-row ETL tasks on a real industry base table."""
    tasks: list[TableETLTask] = []
    numeric_columns, text_columns = _pick_columns(df_base)
    if len(numeric_columns) < 2:
        return []

    n_rows = min(85, len(df_base))
    base_slice = df_base.sample(n=n_rows, random_state=rng.randint(1, 99999)).reset_index(drop=True)

    # Family 0 (Difficulty 1): Clean focused 2-3 rule unit/currency + null + sort task (with hidden rare suffix!)
    first_column, second_column = numeric_columns[0], numeric_columns[1]
    category_column = text_columns[0] if text_columns else None
    first_values = pd.to_numeric(base_slice[first_column], errors="coerce").round(2).tolist()
    second_values = pd.to_numeric(base_slice[second_column], errors="coerce").round(2).tolist()

    d1_unit_pool = [
        ("kg", " kg", " kilograms"),
        ("usd", "$", "USD "),
        ("ms", " ms", " millisec"),
        ("pct", "%", " pct"),
    ]
    d1_tag, d1_vis, d1_hid = rng.choice(d1_unit_pool)
    units_raw = pd.DataFrame()
    units_raw["row_id"] = list(range(1, len(base_slice) + 1))
    units_raw["raw_value"] = [
        ("N/A" if i < 8 else "empty")
        if (pd.isna(x) or (i >= 10 and i % 15 == 0))
        else (
            f"{d1_hid}{x:.2f}"
            if (d1_tag == "usd" and i >= 9 and i % 4 == 0)
            else (
                f"{d1_vis}{x:.2f}"
                if d1_tag == "usd"
                else (f"{x:.2f}{d1_hid}" if (i >= 9 and i % 4 == 0) else f"{x:.2f}{d1_vis}")
            )
        )
        for i, x in enumerate(first_values)
    ]
    units_raw["tag"] = [
        f"  {(str(base_slice[category_column].iloc[i]).strip() if category_column and pd.notna(base_slice[category_column].iloc[i]) else 'item').lower()} "
        for i in range(len(base_slice))
    ]
    units_instruction = (
        "1. Extract the numeric float value from `raw_value` (ignoring any currency/unit text and treating `'N/A'`/`'empty'`/blank as `NaN`).\n"
        "2. Strip whitespace and uppercase `tag`.\n"
        "3. Drop rows where `raw_value` is null, cast `row_id` to int, sort by `row_id` ascending and reset index."
    )
    units_reference = """
import pandas as pd
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['row_id', 'raw_value', 'tag']].copy()
    out['row_id'] = pd.to_numeric(out['row_id'], errors='coerce')
    out['raw_value'] = pd.to_numeric(out['raw_value'].astype(str).str.replace(',', '', regex=False).str.extract(r'([-+]?\\d+(?:\\.\\d+)?)')[0], errors='coerce')
    out['tag'] = out['tag'].fillna('').astype(str).str.strip().str.upper()
    out = out.dropna(subset=['row_id', 'raw_value'])
    out['row_id'] = out['row_id'].astype(int)
    return out.sort_values('row_id', ascending=True).reset_index(drop=True)
"""
    tasks.append(
        save_task_artifacts(
            out_root,
            f"{split}_{table_name}_d1_units",
            split,
            f"tbl_{table_name}",
            units_raw,
            units_instruction,
            units_reference,
            {"no_null_cols": ["row_id", "raw_value"]},
            True,
            1,
        )
    )

    # Family 0b (Difficulty 1): Clean focused dedup + whitespace + numeric rounding
    dedup_raw = pd.DataFrame()
    dedup_raw["code"] = [f"C{i:03d}" for i in range(len(base_slice))]
    dedup_raw["score"] = [
        f"{abs(float(x)):,.2f}" if pd.notna(x) else ("-" if i >= 9 else "N/A")
        for i, x in enumerate(second_values)
    ]
    dedup_raw = pd.concat([dedup_raw, dedup_raw.iloc[[1, 4, 10]].copy()], ignore_index=True)
    dedup_instruction = (
        "1. Strip whitespace from `code` and parse `score` to float (removing commas; `'-'`/`'N/A'`/blank -> `NaN`).\n"
        "2. Drop rows where `score` is null and remove duplicate `code` rows keeping the first occurrence.\n"
        "3. Sort by `code` ascending and reset index (`drop=True`)."
    )
    dedup_reference = """
import pandas as pd
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['code', 'score']].copy()
    out['code'] = out['code'].astype(str).str.strip()
    out['score'] = pd.to_numeric(out['score'].astype(str).str.replace(',', '', regex=False).str.strip(), errors='coerce')
    out = out.dropna(subset=['score']).drop_duplicates(subset=['code'], keep='first')
    return out.sort_values('code', ascending=True).reset_index(drop=True)
"""
    tasks.append(
        save_task_artifacts(
            out_root,
            f"{split}_{table_name}_d1_dedup",
            split,
            f"tbl_{table_name}",
            dedup_raw,
            dedup_instruction,
            dedup_reference,
            {"no_null_cols": ["code", "score"], "unique_key_cols": ["code"]},
            True,
            1,
        )
    )

    # Family 1: Mixed Currency/Units + Hidden Rare Suffixes + Pseudo-Nulls + Dedup
    unit_sets = [
        ("kg", [" kg", "kg", " KG"], [" kilograms", " kgs."]),
        ("usd", ["$", "USD "], ["€", "EUR "]),
        ("ms", [" ms", "ms"], [" millisec", " ms."]),
        ("pct", ["%", " %"], [" pct", " percent"]),
    ]
    unit, visible_units, hidden_units = rng.choice(unit_sets)
    mixed_units_raw = pd.DataFrame()
    mixed_units_raw["record_id"] = [f"REC-{1000 + i}" for i in range(len(base_slice))]
    if category_column:
        cats_raw = base_slice[category_column].fillna("Unknown").astype(str).str.strip().tolist()
        mixed_units_raw["category"] = [
            f"  {v.lower()} " if i % 3 == 0 else (v.upper() if i % 3 == 1 else v)
            for i, v in enumerate(cats_raw)
        ]
    else:
        mixed_units_raw["category"] = [
            rng.choice([" alpha ", "BETA", "Gamma  "]) for _ in range(len(base_slice))
        ]

    dirty_v1 = []
    dirty_v2 = []
    for i, (x1, x2) in enumerate(zip(first_values, second_values)):
        if pd.isna(x1) or (i >= 10 and i % 19 == 0):
            dirty_v1.append("N/A" if i < 8 else rng.choice(["empty", "-", "NULL", "--"]))
        else:
            number_text = f"{x1:,.2f}" if unit == "usd" else f"{x1:.2f}"
            unit_text = (
                visible_units[i % len(visible_units)]
                if i < 8
                else (
                    hidden_units[i % len(hidden_units)]
                    if i % 4 == 0
                    else visible_units[i % len(visible_units)]
                )
            )
            dirty_v1.append(f"{unit_text}{number_text}" if unit == "usd" else f"{number_text}{unit_text}")

        if pd.isna(x2) or (i >= 12 and i % 23 == 0):
            dirty_v2.append("N/A" if i < 8 else rng.choice(["empty", "?", "none"]))
        else:
            dirty_v2.append(f"{x2:.2f}%" if unit != "pct" else f"{x2:.2f}")

    mixed_units_raw["metric_a"] = dirty_v1
    mixed_units_raw["metric_b"] = dirty_v2
    # Inject 4 duplicate record_id rows near the end
    dups = mixed_units_raw.iloc[[2, 5, 11, 17]].copy()
    mixed_units_raw = pd.concat([mixed_units_raw, dups], ignore_index=True)

    mixed_units_task_id = f"{split}_{table_name}_f1_{unit}"
    mixed_units_instruction = (
        "1. Normalize `category` by stripping whitespace and converting to lowercase (empty/missing -> `NaN`).\n"
        "2. Parse `metric_a` to float: strip any currency symbols, unit labels (`kg`/`kilograms`/`ms`/`millisec`/`%`/`pct`/`percent`/`USD`/`EUR`/`$`), and thousands commas; treat placeholders (`N/A`, `empty`, `-`, `--`, `NULL`, `?`, `none`, blank) as `NaN`.\n"
        "3. Parse `metric_b` to float (stripping any `%` or whitespace; placeholders -> `NaN`).\n"
        "4. Drop rows where `metric_a` or `metric_b` is null, and deduplicate by `record_id` keeping the first occurrence.\n"
        "5. Add `combined_score` equal to `(metric_a + metric_b).round(2)`.\n"
        "6. Return columns `['record_id', 'category', 'metric_a', 'metric_b', 'combined_score']` sorted by `record_id` ascending and reset index."
    )
    mixed_units_reference = """
import re
import pandas as pd

def _to_float(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in ('n/a', 'na', 'null', 'none', 'empty', '-', '--', '?', 'nan'):
        return None
    s = s.replace(',', '')
    m = re.search(r'[-+]?\\d+(?:\\.\\d+)?', s)
    return float(m.group(0)) if m else None

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['record_id', 'category', 'metric_a', 'metric_b']].copy()
    out['record_id'] = out['record_id'].astype(str).str.strip()
    cat = out['category'].fillna('').astype(str).str.strip().str.lower()
    out['category'] = cat.mask(cat.isin(['', 'nan', 'none', 'null', 'empty']), pd.NA)
    out['metric_a'] = out['metric_a'].map(_to_float)
    out['metric_b'] = out['metric_b'].map(_to_float)
    out = out.dropna(subset=['metric_a', 'metric_b'])
    out = out.drop_duplicates(subset=['record_id'], keep='first')
    out['combined_score'] = (out['metric_a'] + out['metric_b']).round(2)
    return out[['record_id', 'category', 'metric_a', 'metric_b', 'combined_score']].sort_values('record_id', ascending=True).reset_index(drop=True)
"""
    mixed_units_contract = {
        "no_null_cols": ["record_id", "metric_a", "metric_b", "combined_score"],
        "unique_key_cols": ["record_id"],
        "forbid_tokens": {"category": ["empty", "n/a"]},
    }
    tasks.append(
        save_task_artifacts(
            out_root,
            mixed_units_task_id,
            split,
            f"tbl_{table_name}",
            mixed_units_raw,
            mixed_units_instruction,
            mixed_units_reference,
            mixed_units_contract,
            True,
            2,
        )
    )

    # Family 2: Mixed Dates (hidden formats after row 8!) + Keep Latest per Entity ID
    dates_raw = pd.DataFrame()
    entity_count = max(18, len(base_slice) // 2)
    ent_ids = [f"ENT_{i:03d}" for i in range(entity_count)]
    chosen_ents = [ent_ids[i % entity_count] for i in range(len(base_slice))]
    dates_raw["entity_id"] = chosen_ents
    dates_dirty = []
    start_date = date(2022, 1, 1)
    for i in range(len(base_slice)):
        dt = start_date + timedelta(days=i * 7 + rng.randint(0, 5))
        if i < 8:
            # Preview ONLY shows ISO and MM/DD/YYYY!
            dates_dirty.append(dt.strftime("%Y-%m-%d") if i % 2 == 0 else dt.strftime("%m/%d/%Y"))
        else:
            # Hidden rows inject harder formats: '15-Mar-2022', 'Mar 15, 2022', '2022.03.15', and invalid 'TBD'
            r_mod = i % 5
            if i % 21 == 0:
                dates_dirty.append("TBD")
            elif r_mod == 0:
                dates_dirty.append(dt.strftime("%Y-%m-%d"))
            elif r_mod == 1:
                dates_dirty.append(dt.strftime("%d-%b-%Y"))
            elif r_mod == 2:
                dates_dirty.append(dt.strftime("%b %d, %Y"))
            elif r_mod == 3:
                dates_dirty.append(dt.strftime("%Y.%m.%d"))
            else:
                dates_dirty.append(dt.strftime("%m/%d/%Y"))
    dates_raw["event_date"] = dates_dirty
    dates_raw["amount"] = [
        f"${x:,.2f}" if (not pd.isna(x) and i % 3 == 0) else (f"{x:.2f}" if not pd.isna(x) else "N/A")
        for i, x in enumerate(first_values)
    ]
    dates_raw["is_active"] = [
        rng.choice(["Yes", "No", "true", "false"])
        if i < 8
        else rng.choice(["Y", "N", "1", "0", "T", "F", "yes", "no"])
        for i in range(len(base_slice))
    ]
    dates_task_id = f"{split}_{table_name}_f2_dates_dedup"
    dates_instruction = (
        "1. Parse `event_date` across mixed date formats (including `YYYY-MM-DD`, `MM/DD/YYYY`, `DD-Mon-YYYY`, `Mon DD, YYYY`, `YYYY.MM.DD`) into canonical ISO string `'YYYY-MM-DD'`; invalid dates like `'TBD'` become `NaN`.\n"
        "2. Parse `amount` to float (stripping `$`, commas, whitespace; invalid/missing -> `NaN`).\n"
        "3. Normalize `is_active` to strict Python `bool` (`Yes`/`Y`/`true`/`T`/`1` -> `True`, `No`/`N`/`false`/`F`/`0` -> `False`, case-insensitive).\n"
        "4. Drop rows where `event_date` or `amount` is null.\n"
        "5. For duplicate `entity_id` rows, keep the row with the LATEST `event_date` (tie-break by highest `amount`).\n"
        "6. Return columns `['entity_id', 'event_date', 'amount', 'is_active']` sorted by `entity_id` ascending and reset index."
    )
    dates_reference = """
import pandas as pd

def _parse_date(val):
    if pd.isna(val):
        return pd.NA
    s = str(val).strip()
    if not s:
        return pd.NA
    for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%d-%b-%Y', '%b %d, %Y', '%Y.%m.%d'):
        try:
            return pd.to_datetime(s, format=fmt).strftime('%Y-%m-%d')
        except Exception:
            pass
    dt = pd.to_datetime(s, errors='coerce')
    return dt.strftime('%Y-%m-%d') if pd.notna(dt) else pd.NA

def _parse_bool(val):
    s = str(val).strip().lower()
    if s in ('yes', 'y', 'true', 't', '1'):
        return True
    if s in ('no', 'n', 'false', 'f', '0'):
        return False
    return pd.NA

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['entity_id', 'event_date', 'amount', 'is_active']].copy()
    out['entity_id'] = out['entity_id'].astype(str).str.strip()
    out['event_date'] = out['event_date'].map(_parse_date)
    out['amount'] = pd.to_numeric(out['amount'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False).str.strip(), errors='coerce')
    out['is_active'] = out['is_active'].map(_parse_bool)
    out = out.dropna(subset=['event_date', 'amount', 'is_active'])
    out['is_active'] = out['is_active'].astype(bool)
    out = out.sort_values(['entity_id', 'event_date', 'amount'], ascending=[True, False, False])
    out = out.drop_duplicates(subset=['entity_id'], keep='first')
    return out[['entity_id', 'event_date', 'amount', 'is_active']].sort_values('entity_id', ascending=True).reset_index(drop=True)
"""
    dates_contract = {
        "no_null_cols": ["entity_id", "event_date", "amount", "is_active"],
        "unique_key_cols": ["entity_id"],
        "regex_patterns": {"event_date": r"^\d{4}-\d{2}-\d{2}$"},
    }
    tasks.append(
        save_task_artifacts(
            out_root,
            dates_task_id,
            split,
            f"tbl_{table_name}",
            dates_raw,
            dates_instruction,
            dates_reference,
            dates_contract,
            True,
            3,
        )
    )

    # Family 3: Dirty Column Headers + Compound Split ('Tag [Region]') + Sentinel (-999) + Impute Median
    sentinels_raw = pd.DataFrame()
    sentinels_raw[" Item ID "] = [f"ID_{i:04d}" for i in range(len(base_slice))]
    regions = ["US", "EU", "APAC", "LATAM"]
    sentinels_raw["Group (Region)"] = [
        f"{(re.sub(r'[()]', '', str(base_slice[category_column].iloc[i])).strip() if category_column and pd.notna(base_slice[category_column].iloc[i]) else 'Core')} ({regions[i % 4]})"
        for i in range(len(base_slice))
    ]
    sent_vals = []
    for i, x in enumerate(first_values):
        if i >= 10 and i % 13 == 0:
            sent_vals.append("-999")
        elif i >= 12 and i % 17 == 0:
            sent_vals.append("999999")
        elif pd.isna(x):
            sent_vals.append("missing")
        else:
            vx = round(abs(float(x)) % 5000.0, 2)
            # Hidden footnote marker after row 8!
            sent_vals.append(f"{vx:.2f}*" if (i >= 10 and i % 6 == 0) else f"{vx:.2f}")
    sentinels_raw[" Raw Score ($) "] = sent_vals
    sentinels_raw["Weight (%)"] = [f"{abs(float(x)):.1f}%" if pd.notna(x) else "-" for x in second_values]
    sentinels_task_id = f"{split}_{table_name}_f3_headers_sentinel"
    sentinels_instruction = (
        "1. Clean and rename columns to `['item_id', 'group_name', 'region', 'raw_score', 'weight_pct']`:\n"
        "   - `item_id` from `' Item ID '` (stripped)\n"
        "   - Split `'Group (Region)'` into `group_name` (text before `'('`, stripped) and `region` (text inside `(...)`, stripped uppercase)\n"
        "2. Parse `' Raw Score ($) '` into float `raw_score`, stripping footnote markers like `'*'`, currency symbols, or spaces; treat `'missing'`, negative sentinels (`< 0`, e.g. `-999`), and extreme sentinels (`>= 99999`) as `NaN`.\n"
        "3. Impute any remaining `NaN` values in `raw_score` with the median of valid `raw_score` values, then round `raw_score` to 2 decimals.\n"
        "4. Parse `'Weight (%)'` into float `weight_pct` (stripping `'%'`; `'-'`/invalid -> `NaN`), and drop rows where `weight_pct` is null.\n"
        "5. Return columns `['item_id', 'group_name', 'region', 'raw_score', 'weight_pct']` sorted by `item_id` ascending and reset index."
    )
    sentinels_reference = """
import re
import pandas as pd

def _parse_score(val):
    if pd.isna(val):
        return None
    s = str(val).strip().replace('$', '').replace(',', '').replace('*', '')
    if not s or s.lower() in ('missing', 'n/a', 'na', 'null', 'none', '-', 'empty'):
        return None
    m = re.search(r'[-+]?\\d+(?:\\.\\d+)?', s)
    if not m:
        return None
    v = float(m.group(0))
    if v < 0 or v >= 99999:
        return None
    return v

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out['item_id'] = df[' Item ID '].astype(str).str.strip()
    gr = df['Group (Region)'].astype(str)
    out['group_name'] = gr.str.extract(r'^([^()]+)')[0].str.strip()
    out['region'] = gr.str.extract(r'\\(([^()]+)\\)')[0].str.strip().str.upper()
    sc = df[' Raw Score ($) '].map(_parse_score)
    med = float(sc.dropna().median())
    out['raw_score'] = sc.fillna(med).round(2)
    out['weight_pct'] = pd.to_numeric(df['Weight (%)'].astype(str).str.replace('%', '', regex=False).str.strip(), errors='coerce')
    out = out.dropna(subset=['weight_pct', 'group_name', 'region'])
    return out[['item_id', 'group_name', 'region', 'raw_score', 'weight_pct']].sort_values('item_id', ascending=True).reset_index(drop=True)
"""
    sentinels_contract = {
        "no_null_cols": ["item_id", "group_name", "region", "raw_score", "weight_pct"],
        "unique_key_cols": ["item_id"],
        "regex_patterns": {"region": r"^[A-Z]+$"},
        "value_ranges": {"raw_score": [0.0, 99998.9]},
    }
    tasks.append(
        save_task_artifacts(
            out_root,
            sentinels_task_id,
            split,
            f"tbl_{table_name}",
            sentinels_raw,
            sentinels_instruction,
            sentinels_reference,
            sentinels_contract,
            True,
            3,
        )
    )

    # Family 4: Multi-Step Clean + Group-By KPI Aggregation (Ratio & Rank)
    if category_column:
        grouped_raw = pd.DataFrame()
        raw_grp = base_slice[category_column].fillna("other").astype(str).str.strip().tolist()
        grouped_raw["segment"] = [
            f" {g.upper()} " if i % 2 == 0 else g.lower() for i, g in enumerate(raw_grp)
        ]
        # Historical tasks use dollar amounts for all non-missing values.
        grouped_raw["revenue"] = [
            f"${abs(float(x)):,.2f}" if pd.notna(x) else ("N/A" if i < 8 else "empty")
            for i, x in enumerate(first_values)
        ]
        grouped_raw["units"] = [
            f"{max(1, int(abs(float(x))))} pcs"
            if (pd.notna(x) and i >= 9 and i % 4 == 0)
            else (str(max(1, int(abs(float(x))))) if pd.notna(x) else "-")
            for i, x in enumerate(second_values)
        ]
        grouped_task_id = f"{split}_{table_name}_f4_groupby_kpi"
        grouped_instruction = (
            "1. Normalize `segment` by stripping whitespace and converting to uppercase (blanks -> `NaN`).\n"
            "2. Parse `revenue` to float (handling `$`, `USD`, commas; `'N/A'`/`'empty'`/blank -> `NaN`).\n"
            "3. Parse `units` to float/int (extracting the numeric value even when suffixes like `'pcs'` appear; `'-'`/blank -> `NaN`).\n"
            "4. Drop rows where `segment`, `revenue`, or `units` is null, or where `units <= 0`.\n"
            "5. Group by `segment` and compute:\n"
            "   - `row_count`: number of valid rows (int)\n"
            "   - `total_revenue`: sum of `revenue` rounded to 2 decimals (float)\n"
            "   - `rev_per_unit`: `(sum(revenue) / sum(units))` rounded to 2 decimals (float)\n"
            "6. Return columns `['segment', 'row_count', 'total_revenue', 'rev_per_unit']` sorted by `segment` ascending and reset index."
        )
        grouped_reference = """
import re
import pandas as pd

def _num(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in ('n/a', 'na', 'empty', 'null', 'none', '-'):
        return None
    s = s.replace(',', '')
    m = re.search(r'[-+]?\\d+(?:\\.\\d+)?', s)
    return float(m.group(0)) if m else None

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['segment', 'revenue', 'units']].copy()
    seg = out['segment'].fillna('').astype(str).str.strip().str.upper()
    out['segment'] = seg.mask(seg == '', pd.NA)
    out['revenue'] = out['revenue'].map(_num)
    out['units'] = out['units'].map(_num)
    out = out.dropna(subset=['segment', 'revenue', 'units'])
    out = out[out['units'] > 0]
    rows = []
    for seg_val, g in out.groupby('segment'):
        tot_rev = float(g['revenue'].sum())
        tot_u = float(g['units'].sum())
        rows.append({
            'segment': str(seg_val),
            'row_count': int(len(g)),
            'total_revenue': round(tot_rev, 2),
            'rev_per_unit': round(tot_rev / tot_u, 2),
        })
    res = pd.DataFrame(rows, columns=['segment', 'row_count', 'total_revenue', 'rev_per_unit'])
    return res.sort_values('segment', ascending=True).reset_index(drop=True)
"""
        grouped_contract = {
            "no_null_cols": ["segment", "row_count", "total_revenue", "rev_per_unit"],
            "unique_key_cols": ["segment"],
        }
        tasks.append(
            save_task_artifacts(
                out_root,
                grouped_task_id,
                split,
                f"tbl_{table_name}",
                grouped_raw,
                grouped_instruction,
                grouped_reference,
                grouped_contract,
                True,
                3,
            )
        )

    # Family 5: Accounting Negatives '(123.45)' + Whitespace Collapse + Top-K Filtering per Group
    accounting_raw = pd.DataFrame()
    accounting_raw["tx_id"] = [f"TX{2000 + i}" for i in range(len(base_slice))]
    accounting_raw["label"] = [
        f"  {(str(base_slice[category_column].iloc[i]) if category_column and pd.notna(base_slice[category_column].iloc[i]) else 'Main')}   Item  "
        for i in range(len(base_slice))
    ]
    acc_vals = []
    for i, x in enumerate(first_values):
        if pd.isna(x):
            acc_vals.append("N/A")
        elif i >= 9 and i % 5 == 0:
            # Hidden accounting-format negative '(123.45)' ONLY after row 8!
            acc_vals.append(f"(${abs(float(x)):,.2f})")
        elif i % 3 == 0:
            acc_vals.append(f"-${abs(float(x)):,.2f}")
        else:
            acc_vals.append(f"${abs(float(x)):,.2f}")
    accounting_raw["net_amount"] = acc_vals
    accounting_raw["tax_rate"] = [
        f"{(i % 15) + 5}%" if i % 11 != 0 else "exempt" for i in range(len(base_slice))
    ]

    accounting_task_id = f"{split}_{table_name}_f5_accounting_neg"
    accounting_instruction = (
        "1. Clean `label` by collapsing multiple spaces into a single space and stripping leading/trailing whitespace.\n"
        "2. Parse `net_amount` to float: handle `$` and commas, standard negative signs (`-$12.50`), AND accounting-style parenthesized negatives (`($12.50)` -> `-12.50`); `'N/A'`/blank -> `NaN`.\n"
        "3. Parse `tax_rate` to decimal fraction (e.g. `'10%'` -> `0.10`, `'exempt'` -> `0.0`).\n"
        "4. Drop rows where `net_amount` is null, and compute `gross_amount = (net_amount * (1 + tax_rate)).round(2)`.\n"
        "5. Return columns `['tx_id', 'label', 'net_amount', 'tax_rate', 'gross_amount']` sorted by `tx_id` ascending and reset index."
    )
    accounting_reference = """
import re
import pandas as pd

def _parse_acc(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in ('n/a', 'na', 'null', 'none', 'empty', '-'):
        return None
    neg = s.startswith('(') and s.endswith(')')
    if neg:
        s = s[1:-1].strip()
    s = s.replace('$', '').replace(',', '').strip()
    try:
        v = float(s)
        return -abs(v) if neg else v
    except ValueError:
        return None

def _parse_tax(val):
    if pd.isna(val):
        return 0.0
    s = str(val).strip().lower()
    if s in ('exempt', 'none', '0', '0%'):
        return 0.0
    s = s.replace('%', '').strip()
    return round(float(s) / 100.0, 4)

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['tx_id', 'label', 'net_amount', 'tax_rate']].copy()
    out['tx_id'] = out['tx_id'].astype(str).str.strip()
    out['label'] = out['label'].astype(str).str.replace(r'\\s+', ' ', regex=True).str.strip()
    out['net_amount'] = out['net_amount'].map(_parse_acc)
    out['tax_rate'] = out['tax_rate'].map(_parse_tax)
    out = out.dropna(subset=['net_amount'])
    out['gross_amount'] = (out['net_amount'] * (1.0 + out['tax_rate'])).round(2)
    return out[['tx_id', 'label', 'net_amount', 'tax_rate', 'gross_amount']].sort_values('tx_id', ascending=True).reset_index(drop=True)
"""
    accounting_contract = {
        "no_null_cols": ["tx_id", "label", "net_amount", "tax_rate", "gross_amount"],
        "unique_key_cols": ["tx_id"],
        "value_ranges": {"tax_rate": [0.0, 1.0]},
    }
    tasks.append(
        save_task_artifacts(
            out_root,
            accounting_task_id,
            split,
            f"tbl_{table_name}",
            accounting_raw,
            accounting_instruction,
            accounting_reference,
            accounting_contract,
            True,
            3,
        )
    )

    # Family 6: Multi-value Tag Expansion/Count + Range Clipping + Percentage Share
    tags_raw = pd.DataFrame()
    tags_raw["row_key"] = [f"K{i:03d}" for i in range(len(base_slice))]
    tag_vocab = ["urgent", "verified", "legacy", "vip", "beta", "audited"]
    raw_tags = []
    for i in range(len(base_slice)):
        if i % 9 == 0:
            raw_tags.append("" if i < 8 else "none")
        elif i >= 10 and i % 4 == 0:
            # Hidden semicolon delimiter after row 8!
            raw_tags.append("; ".join(rng.sample(tag_vocab, k=2)))
        else:
            raw_tags.append(", ".join(rng.sample(tag_vocab, k=rng.choice([1, 2, 3]))))
    tags_raw["tags"] = raw_tags
    tags_raw["val"] = [f"{abs(float(x)):.2f}" if pd.notna(x) else "N/A" for x in first_values]
    tags_task_id = f"{split}_{table_name}_f6_tags_share"
    tags_instruction = (
        "1. Parse `tags` splitting on BOTH commas `,` and semicolons `;`: strip & lowercase each token, ignore empty tokens and `'none'`/`'null'`, compute:\n"
        "   - `tag_count`: number of unique valid tags (int)\n"
        "   - `primary_tag`: alphabetically FIRST valid tag (or `'untagged'` if none)\n"
        "2. Parse `val` to float (`'N/A'`/blank -> `NaN`), drop rows where `val` is null.\n"
        "3. Compute `val_share_pct` equal to `(val / val.sum() * 100).round(2)` (or `0.0` if `val.sum() == 0`).\n"
        "4. Return columns `['row_key', 'primary_tag', 'tag_count', 'val', 'val_share_pct']` sorted by `row_key` ascending and reset index."
    )
    tags_reference = """
import re
import pandas as pd

def _parse_tags(val):
    if pd.isna(val):
        return []
    parts = [p.strip().lower() for p in re.split(r'[,;]', str(val))]
    uniq = sorted({p for p in parts if p and p not in ('none', 'null', 'nan', 'n/a')})
    return uniq

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['row_key', 'tags', 'val']].copy()
    out['row_key'] = out['row_key'].astype(str).str.strip()
    parsed = out['tags'].map(_parse_tags)
    out['tag_count'] = parsed.map(len).astype(int)
    out['primary_tag'] = parsed.map(lambda xs: xs[0] if xs else 'untagged')
    out['val'] = pd.to_numeric(out['val'], errors='coerce')
    out = out.dropna(subset=['val']).copy()
    tot = float(out['val'].sum())
    out['val_share_pct'] = ((out['val'] / tot) * 100.0).round(2) if tot != 0 else 0.0
    return out[['row_key', 'primary_tag', 'tag_count', 'val', 'val_share_pct']].sort_values('row_key', ascending=True).reset_index(drop=True)
"""
    tags_contract = {
        "no_null_cols": ["row_key", "primary_tag", "tag_count", "val", "val_share_pct"],
        "unique_key_cols": ["row_key"],
        "value_ranges": {"tag_count": [0, 20]},
    }
    tasks.append(
        save_task_artifacts(
            out_root,
            tags_task_id,
            split,
            f"tbl_{table_name}",
            tags_raw,
            tags_instruction,
            tags_reference,
            tags_contract,
            True,
            2,
        )
    )

    return tasks
