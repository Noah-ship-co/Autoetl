from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from autoetl_rl.envs._sandbox_worker import column_kind

SCORING_VERSION = "v2-exact-integers"


def extract_python_code(text: str) -> str:
    """Extract Python source from the last fenced ```python ... ``` block (or raw text)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def profile_dataframe_for_prompt(df: pd.DataFrame, preview_rows: int = 8) -> str:
    """Build a concise table profile + first-`preview_rows` preview for the model.

    Strictly inspects ONLY the first `preview_rows` rows for sample values so rare
    edge cases placed in hidden rows (`>= preview_rows`) are never leaked in the prompt.
    """
    head = df.head(preview_rows)
    lines = [
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns",
        "Columns (name | dtype | non-null | sample values from first rows):",
    ]
    for col in df.columns:
        non_null_count = int(df[col].notna().sum())
        samples: list[str] = []
        for v in head[col].tolist():
            s = "NaN" if pd.isna(v) else repr(str(v)[:48])
            if s not in samples:
                samples.append(s)
            if len(samples) >= 4:
                break
        lines.append(
            f"  - {col!r} | {df[col].dtype} | non_null={non_null_count}/{len(df)} | samples=[{', '.join(samples)}]"
        )

    lines.append(f"\nFirst {min(preview_rows, len(df))} rows (CSV preview):")
    preview_csv = head.to_csv(index=False)
    preview_lines = preview_csv.splitlines()
    if len(preview_lines) > preview_rows + 1:
        preview_lines = preview_lines[: preview_rows + 1]
    clipped = [ln[:260] + ("..." if len(ln) > 260 else "") for ln in preview_lines]
    lines.extend(clipped)
    return "\n".join(lines)


def serialize_gold_df(df: pd.DataFrame) -> dict[str, Any]:
    """Serialize the supported reference cell types into the benchmark JSON format."""
    col_kinds = {str(col): column_kind(df[col]) for col in df.columns}
    rows: list[list[Any]] = []
    for row in df.itertuples(index=False, name=None):
        rec: list[Any] = []
        for col, val in zip(df.columns, row):
            if pd.isna(val):
                rec.append(None)
            elif col_kinds[str(col)] == "bool":
                rec.append(bool(val))
            elif col_kinds[str(col)] == "int":
                rec.append(int(val))
            elif col_kinds[str(col)] == "float":
                rec.append(float(val))
            else:
                rec.append(str(val))
        rows.append(rec)

    return {
        "columns": [str(c) for c in df.columns],
        "col_kinds": col_kinds,
        "n_rows": len(rows),
        "rows": rows,
    }


@dataclass
class TableETLTask:
    task_id: str
    source_domain: str
    split: str  # "train" | "heldout_real"
    dirty_csv_path: str
    gold_json_path: str
    instruction: str
    profile_summary: str
    contract: dict[str, Any] = field(default_factory=dict)
    has_hidden_edge_rows: bool = False
    ref_code: str = ""
    difficulty: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any], base_dir: str = "") -> TableETLTask:
        dirty_path = d["dirty_csv_path"]
        gold_path = d["gold_json_path"]
        if base_dir and not os.path.isabs(dirty_path):
            dirty_path = os.path.join(base_dir, dirty_path)
        if base_dir and gold_path and not os.path.isabs(gold_path):
            gold_path = os.path.join(base_dir, gold_path)
        return cls(
            task_id=d["task_id"],
            source_domain=d["source_domain"],
            split=d["split"],
            dirty_csv_path=dirty_path,
            gold_json_path=gold_path,
            instruction=d["instruction"],
            profile_summary=d["profile_summary"],
            contract=d.get("contract", {}),
            has_hidden_edge_rows=bool(d.get("has_hidden_edge_rows", False)),
            ref_code=d.get("ref_code", ""),
            difficulty=int(d.get("difficulty", 1)),
        )


_WORKER_PATH = Path(__file__).with_name("_sandbox_worker.py").resolve()
SandboxJob = tuple[str, str, str, dict[str, Any], float]


def run_etl_subprocess(code_str: str, metadata: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
    """Run a trusted local candidate in its own working directory with a wall time limit.

    The JSON result is separate from stdout. A subprocess is not a security boundary.
    """
    start = time.perf_counter()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    for name in ("ETL_STUDIO_API_KEY", "OPENAI_API_KEY", "HF_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        env.pop(name, None)
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONIOENCODING="utf-8",
    )
    with tempfile.TemporaryDirectory(prefix="autoetl_") as tmpdir:
        root = Path(tmpdir)
        meta_path = root / "meta.json"
        code_path = root / "candidate.py"
        result_path = root / "result.json"
        meta_path.write_text(json.dumps(metadata), encoding="utf-8")
        code_path.write_text(code_str, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-B", _WORKER_PATH, meta_path, code_path, result_path],
                cwd=tmpdir,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            reason = "timeout"
            feedback = f"TimeoutError: clean_df(df) exceeded {timeout_sec:.1f}s time limit."
        else:
            if proc.returncode == 0 and result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                result["elapsed_sec"] = time.perf_counter() - start
                return result
            reason = "subprocess_error"
            feedback = f"Sandbox execution failed:\n{proc.stderr.strip()[-600:]}"
        return {
            "crashed": True,
            "contract_ok": False,
            "exact_ok": False,
            "gold_reason": reason,
            "feedback": feedback,
            "elapsed_sec": time.perf_counter() - start,
        }


def _run_one_etl_job(job: SandboxJob) -> dict[str, Any]:
    code, dirty_csv, gold_json, contract, timeout = job
    metadata = {"dirty_csv_path": os.path.abspath(dirty_csv), "contract": contract}
    if gold_json:
        metadata["gold_json_path"] = os.path.abspath(gold_json)
    return run_etl_subprocess(code, metadata, timeout)


class TableETLSandbox:
    """Threads schedule independent Python subprocesses. No candidate runs in a thread."""

    def __init__(self, max_workers: int = 8) -> None:
        self.max_workers = max(1, int(max_workers))
        self._pool: ThreadPoolExecutor | None = None

    def _get_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.max_workers)
        return self._pool

    def run_batch(self, jobs: Sequence[SandboxJob]) -> list[dict[str, Any]]:
        if not jobs:
            return []
        if len(jobs) == 1 or self.max_workers == 1:
            return [_run_one_etl_job(j) for j in jobs]
        pool = self._get_pool()
        return list(pool.map(_run_one_etl_job, jobs))

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None


def canonical_etl_state(code_str: str, feedback: str) -> str:
    norm_code = re.sub(r"#.*", "", code_str)
    norm_code = re.sub(r"\s+", " ", norm_code).strip()
    normalized_feedback = re.sub(r"line \d+", "line N", feedback).strip()[:300]
    digest = hashlib.sha1(f"{norm_code}||{normalized_feedback}".encode()).hexdigest()[:16]
    return f"etl:{digest}"


class TableETLEnv:
    """Run code on the full CSV and request repairs for unsuccessful attempts.

    With a reference, success means cell-level equivalence under the benchmark
    comparison rules. In blind mode only the public contract controls stopping.
    The last batch's execution metadata is available in task order for scoring.
    """

    def __init__(
        self,
        sandbox: TableETLSandbox,
        max_turns: int = 2,
        timeout_sec: float = 4.0,
        blind_contract_only: bool = False,
    ) -> None:
        self.sandbox = sandbox
        self.last_results: list[dict[str, Any]] = []
        self.max_turns = max_turns
        self.timeout_sec = timeout_sec
        self.blind_contract_only = bool(blind_contract_only)

    def format_initial_messages(self, task: TableETLTask) -> list[dict[str, str]]:
        sys_msg = (
            "You are an expert data engineer specializing in robust Pandas ETL on messy real-world CSV tables. "
            "Write a clean, self-contained Python function `def clean_df(df: pd.DataFrame) -> pd.DataFrame:` "
            "that handles ALL edge cases across the entire dataset (not just the preview rows). "
            "Output ONLY the complete Python code inside a single ```python ... ``` block, with NO prose before or after. "
            "If execution or data-quality validation fails, carefully inspect the error feedback and output ONLY the "
            "corrected complete ```python ... ``` block."
        )
        user_msg = (
            f"Input DataFrame (`df`, loaded with standard `pd.read_csv`):\n"
            f"{task.profile_summary.strip()}\n\n"
            f"Cleaning & Transformation Specification:\n"
            f"{task.instruction.strip()}\n\n"
            f"Implement `def clean_df(df: pd.DataFrame) -> pd.DataFrame:` (you may use `pandas as pd`, `numpy as np`, `re`)."
        )
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]

    def step_batch(
        self,
        tasks: Sequence[TableETLTask],
        action_texts: Sequence[str],
        turn_idx: int,
    ) -> list[tuple[str, bool, bool, float, float, str]]:
        if len(tasks) != len(action_texts):
            raise ValueError("Expected one generated action per task")
        if not self.blind_contract_only and any(not task.gold_json_path for task in tasks):
            raise ValueError("Reference evaluation requires gold_json_path")
        codes = [extract_python_code(txt) for txt in action_texts]
        is_last = turn_idx >= (self.max_turns - 1)
        jobs = [
            (
                code,
                t.dirty_csv_path,
                ("" if self.blind_contract_only else t.gold_json_path),
                t.contract,
                self.timeout_sec,
            )
            for code, t in zip(codes, tasks)
        ]
        self.last_results = self.sandbox.run_batch(jobs)

        outputs: list[tuple[str, bool, bool, float, float, str]] = []
        for code, res in zip(codes, self.last_results, strict=True):
            exact_ok = bool(res.get("exact_ok", False))
            contract_ok = bool(res.get("contract_ok", False))
            crashed = bool(res.get("crashed", False))
            feedback = str(res.get("feedback", "Unknown error"))

            success = contract_ok if self.blind_contract_only else exact_ok
            if success:
                obs = "Public contract passed." if self.blind_contract_only else "Reference output matched."
                outputs.append((obs, True, False, 1.0, 1.0, canonical_etl_state(code, obs)))
            elif is_last:
                # Only the final unsuccessful turn gets partial credit.
                # 0.0 = runtime/syntax crash | 0.05 = zero-crash DataFrame | 0.15 = full contract pass | 1.0 = exact match
                shaped = 0.0 if crashed else (0.15 if contract_ok else 0.05)
                outputs.append((feedback, True, True, 0.0, shaped, canonical_etl_state(code, feedback)))
            else:
                if crashed or not contract_ok:
                    obs = (
                        f"Validation failed:\n{feedback}\n\n"
                        "Fix the issue carefully for ALL rows (including unseen formats outside the preview) "
                        "and output ONLY the complete corrected ```python ... ``` code."
                    )
                else:
                    obs = f"{feedback}\n\nOutput ONLY the complete corrected ```python ... ``` code."
                outputs.append((obs, False, True, 0.0, 0.0, canonical_etl_state(code, feedback)))
        return outputs
