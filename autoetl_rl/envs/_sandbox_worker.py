"""Execute one clean_df candidate in a separate process. This does not restrict OS access."""

import hashlib
import json
import math
import re
import sys
import traceback
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd


def _canonical_df_hash(out_df):
    """Group matching candidate outputs for blind voting. This is not the exact-match test."""
    h = hashlib.sha256()
    cols = [str(c) for c in out_df.columns]
    h.update(json.dumps({"cols": cols, "n": int(len(out_df))}).encode("utf-8"))
    got_df = out_df.reset_index(drop=True)
    for col in cols:
        s = got_df[col]
        k = column_kind(s)
        vals = []
        for v in s.tolist():
            if pd.isna(v):
                vals.append(None)
            elif k == "bool":
                vals.append(bool(v))
            elif k in ("int", "float"):
                try:
                    fv = float(v)
                    vals.append(round(fv, 4) if math.isfinite(fv) else str(fv))
                except (TypeError, ValueError, OverflowError):
                    vals.append(str(v))
            else:
                vals.append(str(v))
        h.update(json.dumps(vals, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:16]


def column_kind(series):
    dt = series.dtype
    if pd.api.types.is_bool_dtype(dt):
        return "bool"
    if pd.api.types.is_integer_dtype(dt):
        return "int"
    if pd.api.types.is_float_dtype(dt):
        return "float"
    return "str"


def _check_contract(out_df, contract):
    errors = []
    required_columns = contract.get("required_columns", [])
    if required_columns:
        got_cols = [str(c) for c in out_df.columns]
        if got_cols != required_columns:
            missing = [c for c in required_columns if c not in got_cols]
            extra = [c for c in got_cols if c not in required_columns]
            if missing or extra:
                errors.append(
                    f"Schema mismatch: missing={missing}, extra={extra}, expected_cols={required_columns}"
                )
            else:
                errors.append(f"Column order mismatch: got={got_cols}, expected={required_columns}")
            return errors

    col_types = contract.get("col_types", {})
    for col, expected_type in col_types.items():
        if col not in out_df.columns:
            continue
        actual_type = column_kind(out_df[col])
        if expected_type in ("float", "numeric"):
            if actual_type not in ("float", "int"):
                bad = [repr(x) for x in out_df[col].dropna().astype(str).head(4).tolist()]
                errors.append(
                    f"Dtype error on column {col!r}: got dtype={out_df[col].dtype}, expected numeric (sample values={bad})"
                )
        elif expected_type == "int":
            if actual_type == "int":
                pass
            elif actual_type == "float":
                non_na = out_df[col].dropna()
                if len(non_na) > 0 and not np.all(
                    np.isclose(
                        non_na.to_numpy(dtype=float),
                        np.round(non_na.to_numpy(dtype=float)),
                        atol=1e-6,
                        rtol=0.0,
                    )
                ):
                    bad = non_na.head(4).tolist()
                    errors.append(
                        f"Type error on column {col!r}: expected integer values, found non-integers e.g. {bad}"
                    )
            else:
                bad = [repr(x) for x in out_df[col].dropna().astype(str).head(4).tolist()]
                errors.append(
                    f"Dtype error on column {col!r}: got dtype={out_df[col].dtype}, expected integer (sample values={bad})"
                )
        elif expected_type == "bool":
            if actual_type != "bool":
                bad = [repr(x) for x in out_df[col].dropna().head(4).tolist()]
                errors.append(
                    f"Dtype error on column {col!r}: got dtype={out_df[col].dtype}, expected bool (samples={bad})"
                )
        elif expected_type == "str":
            if actual_type not in ("str",):
                errors.append(
                    f"Dtype error on column {col!r}: got dtype={out_df[col].dtype}, expected string"
                )

    for col in contract.get("no_null_cols", []):
        if col in out_df.columns:
            n_na = int(out_df[col].isna().sum())
            if n_na > 0:
                errors.append(
                    f"Null contract violated on {col!r}: found {n_na} NaN/null values (expected 0)."
                )
            elif column_kind(out_df[col]) == "str":
                n_empty = int((out_df[col].astype(str).str.strip() == "").sum())
                if n_empty > 0:
                    errors.append(f"Null contract violated on {col!r}: found {n_empty} empty string values.")

    for key_spec in contract.get("unique_key_cols", []):
        cols_k = key_spec if isinstance(key_spec, list) else [key_spec]
        if all(c in out_df.columns for c in cols_k):
            n_dup = int(out_df.duplicated(subset=cols_k).sum())
            if n_dup > 0:
                errors.append(f"Uniqueness violated on {cols_k}: found {n_dup} duplicate rows.")

    for col, pat in contract.get("regex_patterns", {}).items():
        if col in out_df.columns:
            rx = re.compile(pat)
            s_nn = out_df[col].dropna().astype(str)
            bad_vals = [v for v in s_nn.tolist() if not rx.match(v)]
            if bad_vals:
                errors.append(
                    f"Format error on {col!r}: {len(bad_vals)} values do not match pattern {pat!r}, e.g. {bad_vals[:4]!r}"
                )

    for col, bad_toks in contract.get("forbid_tokens", {}).items():
        if col in out_df.columns:
            s_nn = out_df[col].dropna().astype(str).str.strip().str.lower()
            bad_set = {t.lower() for t in bad_toks}
            found = [v for v in s_nn.tolist() if v in bad_set]
            if found:
                errors.append(
                    f"Dirty token remaining in {col!r}: found {len(found)} forbidden placeholder values e.g. {found[:4]!r}"
                )

    for col, bounds in contract.get("value_ranges", {}).items():
        if col in out_df.columns and column_kind(out_df[col]) in ("float", "int"):
            lo, hi = bounds[0], bounds[1]
            vals = out_df[col].dropna().astype(float)
            oob = vals[(vals < lo) | (vals > hi)]
            if len(oob) > 0:
                errors.append(
                    f"Range error on {col!r}: {len(oob)} values outside [{lo}, {hi}], e.g. {oob.head(4).tolist()}"
                )

    if contract.get("min_rows") is not None and len(out_df) < int(contract["min_rows"]):
        errors.append(
            f"Row count error: returned only {len(out_df)} rows (expected at least {contract['min_rows']})."
        )
    if contract.get("max_rows") is not None and len(out_df) > int(contract["max_rows"]):
        errors.append(
            f"Row count error: returned {len(out_df)} rows (expected at most {contract['max_rows']})."
        )
    return errors[:5]


def _summarize_output_df(out_df):
    """Summarize only the candidate output, with a bounded prompt length."""
    lines = [f"Your output shape: {out_df.shape[0]} rows x {out_df.shape[1]} cols"]
    col_stats = []
    for c in list(out_df.columns)[:12]:
        s = out_df[c]
        k = column_kind(s)
        n_na = int(s.isna().sum())
        if k in ("int", "float"):
            nn = s.dropna()
            if len(nn) > 0:
                col_stats.append(
                    f"{c}({s.dtype}, na={n_na}, min={float(nn.min()):.4g}, max={float(nn.max()):.4g})"
                )
            else:
                col_stats.append(f"{c}({s.dtype}, all_na)")
        else:
            ex = [repr(str(v)[:24]) for v in s.dropna().head(2).tolist()]
            col_stats.append(f"{c}({s.dtype}, na={n_na}, ex={ex})")
    lines.append("Column summary: " + "; ".join(col_stats))
    if len(out_df) > 0:
        head_csv = out_df.head(3).to_csv(index=False).splitlines()[:4]
        head_csv = [ln[:200] + ("..." if len(ln) > 200 else "") for ln in head_csv]
        lines.append("Your output head(3):\n" + "\n".join(head_csv))
    return "\n".join(lines)[:680]


def _check_gold_exact(out_df, gold):
    expected_columns = gold["columns"]
    if [str(c) for c in out_df.columns] != expected_columns:
        return False, "gold_col_mismatch"
    if len(out_df) != int(gold["n_rows"]):
        return False, f"gold_row_mismatch:got={len(out_df)},exp={gold['n_rows']}"
    kinds = gold["col_kinds"]
    expected_rows = gold["rows"]
    got_df = out_df.reset_index(drop=True)
    for column_index, col in enumerate(expected_columns):
        k = kinds[col]
        got_vals = got_df[col].tolist()
        for row_index, actual_value in enumerate(got_vals):
            expected_value = expected_rows[row_index][column_index]
            is_missing = pd.isna(actual_value)
            if expected_value is None:
                if not is_missing:
                    return False, f"cell_mismatch:{col}:row={row_index}"
                continue
            if is_missing:
                return False, f"cell_mismatch:{col}:row={row_index}"
            if k == "bool":
                if not isinstance(actual_value, (bool, np.bool_)) or bool(actual_value) != expected_value:
                    return False, f"cell_mismatch:{col}:row={row_index}"
            elif k == "int":
                # Relative tolerance can accept a different primary key on every row.
                try:
                    integer_value = Decimal(str(actual_value))
                except InvalidOperation:
                    return False, f"cell_type_mismatch:{col}:row={row_index}"
                if not integer_value.is_finite() or integer_value != expected_value:
                    return False, f"cell_num_mismatch:{col}:row={row_index}"
            elif k == "float":
                if isinstance(actual_value, (bool, np.bool_)):
                    return False, f"cell_type_mismatch:{col}:row={row_index}"
                try:
                    actual_number = float(actual_value)
                    expected_number = float(expected_value)
                except (TypeError, ValueError, OverflowError):
                    return False, f"cell_type_mismatch:{col}:row={row_index}"
                if not math.isclose(actual_number, expected_number, rel_tol=1e-4, abs_tol=1e-4):
                    return False, f"cell_num_mismatch:{col}:row={row_index}"
            else:
                if str(actual_value) != str(expected_value):
                    return False, f"cell_str_mismatch:{col}:row={row_index}"
    return True, "EXACT_OK"


def _export_studio_csv(df_dirty: pd.DataFrame, out_df: pd.DataFrame, path: str) -> dict:
    """Export one execution result without any benchmark checking."""
    columns = [str(col) for col in out_df.columns]
    if not columns:
        return {
            "ok": False,
            "crashed": False,
            "feedback": "Data quality error: returned DataFrame has 0 columns.",
        }
    if len(set(columns)) != len(columns):
        return {
            "ok": False,
            "crashed": False,
            "feedback": "Data quality error: CSV output needs unique column names.",
        }
    preview = out_df.head(12).astype("string").fillna("NaN")
    preview.columns = columns
    result = {
        "ok": True,
        "crashed": False,
        "feedback": "Executed successfully. Check the output against the specification.",
        "rows_in": len(df_dirty),
        "cols_in": len(df_dirty.columns),
        "nulls_in": int(df_dirty.isna().sum().sum()),
        "dups_in": int(df_dirty.duplicated().sum()),
        "rows_out": len(out_df),
        "cols_out": len(columns),
        "nulls_out": int(out_df.isna().sum().sum()),
        "dups_out": int(out_df.duplicated().sum()),
        "columns_out": columns,
        "dtypes_out": dict(zip(columns, map(str, out_df.dtypes))),
        "preview_rows": preview.to_dict(orient="records"),
    }
    out_df.to_csv(path, index=False)
    return result


def main():
    meta_path = sys.argv[1]
    code_path = sys.argv[2]
    res_path = sys.argv[3]

    def _emit(payload):
        with open(res_path, "w", encoding="utf-8") as rf:
            json.dump(payload, rf)

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    with open(code_path, encoding="utf-8") as f:
        user_code = f.read()

    namespace = {"pd": pd, "np": np, "re": re, "math": math}
    user_lines = user_code.splitlines()
    try:
        exec(compile(user_code, code_path, "exec"), namespace, namespace)
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        line_number = getattr(exc, "lineno", None)
        source_line = (
            user_lines[line_number - 1].strip()
            if (isinstance(line_number, int) and 1 <= line_number <= len(user_lines))
            else ""
        )
        feedback = (
            f"Syntax/Import Error (line {line_number}): {source_line}\n{error_message}"
            if source_line
            else f"Syntax/Import Error:\n{error_message}"
        )
        _emit({"crashed": True, "contract_ok": False, "exact_ok": False, "feedback": feedback[:500]})
        return

    fn = namespace.get("clean_df")
    if not callable(fn):
        _emit(
            {
                "crashed": True,
                "contract_ok": False,
                "exact_ok": False,
                "feedback": "Function `clean_df(df)` was not defined.",
            }
        )
        return

    df_dirty = pd.read_csv(meta["dirty_csv_path"])
    try:
        out_df = fn(df_dirty.copy())
    except Exception as exc:
        frames = traceback.extract_tb(exc.__traceback__)
        candidate_frames = [frame for frame in frames if frame.filename == code_path]
        location = ""
        if candidate_frames:
            frame = candidate_frames[-1]
            source_line = (
                user_lines[frame.lineno - 1].strip()
                if (1 <= frame.lineno <= len(user_lines))
                else (frame.line or "")
            )
            location = f"At line {frame.lineno} in `{frame.name}`:\n  {source_line}\n"
        feedback = f"Runtime Exception in clean_df(df):\n{location}{type(exc).__name__}: {exc}"
        _emit({"crashed": True, "contract_ok": False, "exact_ok": False, "feedback": feedback[:550]})
        return

    if not isinstance(out_df, pd.DataFrame):
        _emit(
            {
                "crashed": True,
                "contract_ok": False,
                "exact_ok": False,
                "feedback": f"Return type error: clean_df(df) returned {type(out_df).__name__}, expected pandas.DataFrame.",
            }
        )
        return

    if "out_csv_path" in meta:
        _emit(_export_studio_csv(df_dirty, out_df, meta["out_csv_path"]))
        return

    out_df = out_df.rename(columns=str)
    if not out_df.columns.is_unique:
        _emit(
            {
                "crashed": False,
                "contract_ok": False,
                "exact_ok": False,
                "feedback": "Duplicate column names in the output.",
            }
        )
        return
    contract_errs = _check_contract(out_df, meta.get("contract", {}))
    contract_ok = len(contract_errs) == 0

    gold_path = meta.get("gold_json_path")
    if gold_path:
        with open(gold_path, encoding="utf-8") as f:
            gold = json.load(f)
        exact_ok, gold_reason = _check_gold_exact(out_df, gold)
    else:
        exact_ok = None  # Blind evaluation never claims a match against a missing reference.
        gold_reason = "CONTRACT_ONLY"

    out_summary = _summarize_output_df(out_df)
    if not contract_ok:
        feedback = (
            "Data quality contract checks failed:\n- " + "\n- ".join(contract_errs) + "\n\n" + out_summary
        )
    elif exact_ok is False:
        # Gold-assisted feedback gives a failure signal, never the expected values.
        feedback = (
            "Your code ran without errors and passed basic schema checks, "
            "but output values/row filtering/sorting do not fully satisfy the specification.\n"
            f"{out_summary}\n"
            "Inspect your output above against every rule in the specification (hidden edge rows, units/scaling, rounding, deduplication, sort order) and fix the bug."
        )
    else:
        feedback = "All checks passed."

    _emit(
        {
            "crashed": False,
            "contract_ok": contract_ok,
            "exact_ok": exact_ok,
            "gold_reason": gold_reason,
            "out_shape": [int(out_df.shape[0]), int(out_df.shape[1])],
            "out_hash": _canonical_df_hash(out_df),
            "out_summary": out_summary,
            "feedback": feedback,
        }
    )


if __name__ == "__main__":
    main()
