"""Local Auto-ETL Studio, available as a FastAPI app and a CLI.

Demo uses fixed scripts. The other backends run generated Python in a child
process with the host user's permissions. Use a separate environment for
untrusted input. OpenAI-compatible requests include a preview of the data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd

_APP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _APP_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from autoetl_rl.envs.table_etl_env import (
    extract_python_code,
    profile_dataframe_for_prompt,
    run_etl_subprocess,
)

_DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"


def _csv_paths(dirty_csv_path: str, out_csv_path: str) -> tuple[Path, Path]:
    source = Path(dirty_csv_path).resolve()
    target = Path(out_csv_path).resolve()
    if source == target:
        raise ValueError("Choose a different output path to preserve the source CSV.")
    return source, target


def execute_clean_df_isolated(
    code_str: str,
    dirty_csv_path: str,
    out_csv_path: str,
    timeout_sec: float = 8.0,
) -> dict[str, Any]:
    """Publish the CSV only after the worker has completed successfully."""
    source, target = _csv_paths(dirty_csv_path, out_csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="autoetl_export_") as folder:
        staged_csv = Path(folder) / "clean.csv"
        result = run_etl_subprocess(
            code_str,
            {"dirty_csv_path": str(source), "out_csv_path": str(staged_csv)},
            timeout_sec,
        )
        result.setdefault("ok", False)
        if result["ok"]:
            staged_csv.replace(target)
        return result


def build_etl_messages(profile_summary: str, instruction: str) -> list[dict[str, str]]:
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
        f"{profile_summary.strip()}\n\n"
        f"Cleaning & Transformation Specification:\n"
        f"{instruction.strip()}\n\n"
        f"Implement `def clean_df(df: pd.DataFrame) -> pd.DataFrame:` (you may use `pandas as pd`, `numpy as np`, `re`)."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


class ETLCodeGenerator:
    """Unified generator interface supporting local HF+LoRA, OpenAI-compat API, and zero-GPU Demo."""

    def __init__(
        self,
        backend: str = "demo",
        model_name: str = _DEFAULT_MODEL,
        lora_path: str | None = None,
        cache_dir: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        max_new_tokens: int = 768,
        temperature: float = 0.2,
    ) -> None:
        if lora_path and backend != "local-hf":
            raise ValueError("--lora requires --backend local-hf.")
        if lora_path and lora_path.endswith(".pt") and not Path(lora_path).is_file():
            raise FileNotFoundError(f"LoRA checkpoint not found: {lora_path}")
        self.backend = backend
        self.model_name = "fixed templates" if backend == "demo" else model_name
        self._model_lock = Lock()
        self.lora_path = lora_path
        self.cache_dir = cache_dir
        self.api_base = api_base or os.environ.get("ETL_STUDIO_API_BASE", "http://127.0.0.1:8001/v1")
        self.api_key = api_key or os.environ.get("ETL_STUDIO_API_KEY", "EMPTY")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._tokenizer = None

    def _ensure_hf_loaded(self) -> None:
        if self._model is not None:
            return
        import torch

        from autoetl_rl.model_utils import (
            load_base_causal_lm,
            load_lora_causal_lm,
            load_lora_checkpoint,
        )

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        if self.lora_path and self.lora_path.endswith(".pt"):
            model, tokenizer = load_lora_causal_lm(
                self.model_name,
                device=device,
                dtype=dtype,
                gradient_checkpointing=False,
                cache_dir=self.cache_dir,
            )
            load_lora_checkpoint(model, self.lora_path, device)
        else:
            model, tokenizer = load_base_causal_lm(
                self.model_name, device=device, dtype=dtype, cache_dir=self.cache_dir
            )
            if self.lora_path:
                from peft import PeftModel

                # Standard PEFT directory or Hub ID with optional @subfolder.
                adapter, _, subfolder = self.lora_path.partition("@")
                options = {"subfolder": subfolder} if subfolder else {}
                model = PeftModel.from_pretrained(model, adapter, cache_dir=self.cache_dir, **options).to(
                    device
                )
        model.eval()
        self._model = model
        self._tokenizer = tokenizer

    def generate(self, messages: list[dict[str, str]], turn_idx: int = 0) -> str:
        if self.backend == "demo":
            return self._generate_demo(messages, turn_idx=turn_idx)
        if self.backend == "openai-compat":
            return self._generate_openai_compat(messages)
        if self.backend == "local-hf":
            # Web requests run on worker threads and share one model.
            with self._model_lock:
                return self._generate_local_hf(messages)
        raise ValueError(f"Unsupported backend: {self.backend}")

    def _generate_local_hf(self, messages: list[dict[str, str]]) -> str:
        import torch

        self._ensure_hf_loaded()
        assert self._model is not None and self._tokenizer is not None
        prompt_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            do_sample = self.temperature > 1e-4
            out = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=(self.temperature if do_sample else None),
                pad_token_id=self._tokenizer.pad_token_id,
            )
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(gen_ids, skip_special_tokens=True)

    def _generate_openai_compat(self, messages: list[dict[str, str]]) -> str:
        url = self.api_base.rstrip("/") + "/chat/completions"
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_new_tokens,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _generate_demo(self, messages: list[dict[str, str]], turn_idx: int = 0) -> str:
        """Select fixed examples using only column names, never the requested instruction."""
        profile = messages[1]["content"].partition("\nCleaning & Transformation Specification:")[0]
        is_beers = all(f"  - '{column}' |" in profile for column in ("abv", "ounces"))
        script = "generic.py"
        if is_beers:
            script = "beers_first.py" if turn_idx == 0 else "beers_repaired.py"
        code = (_APP_DIR / "demo" / script).read_text(encoding="utf-8")
        return f"```python\n{code}```"


def run_multiturn_auto_etl(
    dirty_csv_path: str,
    out_csv_path: str,
    instruction: str,
    generator: ETLCodeGenerator,
    max_turns: int = 2,
    timeout_sec: float = 8.0,
) -> dict[str, Any]:
    """Execute end-to-end Profile -> Generate -> Isolated Sandbox -> Self-Repair loop."""
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1.")
    # Validate paths before submitting previews to any configured endpoint.
    source, target = _csv_paths(dirty_csv_path, out_csv_path)
    df_dirty = pd.read_csv(source)
    profile_summary = profile_dataframe_for_prompt(df_dirty, preview_rows=8)
    messages = build_etl_messages(profile_summary, instruction)

    turns: list[dict[str, Any]] = []

    for turn_idx in range(max_turns):
        t0 = time.perf_counter()
        raw_reply = generator.generate(messages, turn_idx=turn_idx)
        gen_sec = round(time.perf_counter() - t0, 3)
        code_str = extract_python_code(raw_reply)

        if not code_str:
            result = {
                "ok": False,
                "crashed": True,
                "feedback": "No valid ```python ... ``` code block found.",
                "elapsed_sec": 0.0,
            }
        else:
            result = execute_clean_df_isolated(
                code_str=code_str,
                dirty_csv_path=str(source),
                out_csv_path=str(target),
                timeout_sec=timeout_sec,
            )

        turns.append(
            {
                "turn": turn_idx + 1,
                "code": code_str,
                "ok": result["ok"],
                "crashed": bool(result.get("crashed", False)),
                "feedback": result.get("feedback", ""),
                "gen_sec": gen_sec,
                "sandbox_sec": round(result["elapsed_sec"], 3),
            }
        )
        if result["ok"] or turn_idx + 1 == max_turns:
            break

        messages.append({"role": "assistant", "content": raw_reply})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Execution/Validation feedback:\n{result.get('feedback', '')}\n\n"
                    "Fix the issue above and output ONLY the corrected complete `clean_df(df)` inside ```python ... ```."
                ),
            }
        )

    before_preview = df_dirty.head(12).astype("string").fillna("NaN").to_dict(orient="records")
    return {
        "ok": result["ok"],
        "turns_used": len(turns),
        "repaired": result["ok"] and len(turns) > 1,
        "backend": generator.backend,
        "model": generator.model_name,
        "profile_summary": profile_summary,
        "final_code": code_str,
        "turns": turns,
        "before": {
            "rows": int(df_dirty.shape[0]),
            "cols": int(df_dirty.shape[1]),
            "nulls": int(df_dirty.isna().sum().sum()),
            "dups": int(df_dirty.duplicated().sum()),
            "columns": [str(c) for c in df_dirty.columns],
            "preview_rows": before_preview,
        },
        "after": {
            "rows": result.get("rows_out"),
            "cols": result.get("cols_out"),
            "nulls": result.get("nulls_out"),
            "dups": result.get("dups_out"),
            "columns": result.get("columns_out", []),
            "dtypes": result.get("dtypes_out", {}),
            "preview_rows": result.get("preview_rows", []),
        },
    }


def _discover_sample_csvs(backend: str = "demo") -> list[dict[str, str]]:
    raha_dir = _REPO_ROOT / "data" / "table_etl" / "raw" / "raha"
    presets = {
        "beers": "Strip whitespace and normalize placeholder nulls ('N/A', 'NULL', ''); parse numeric `ounces` stripping units like 'oz.'; parse `abv` as decimal fraction in [0, 1] rounded to 4 decimals; parse numeric `ibu`; drop exact duplicate rows.",
        "flights": "Trim whitespace and replace blank/placeholder tokens with NaN; normalize flight schedule timestamps to clean string format; deduplicate identical rows.",
        "hospital": "Trim whitespace, replace dirty placeholder tokens ('x', 'N/A', '') with NaN, standardize state codes to uppercase 2-letter strings, and drop duplicate rows.",
        "movies_1": "Trim whitespace, extract 4-digit numeric year from dirty year strings, normalize missing values to NaN, and deduplicate rows.",
        "rayyan": "Trim whitespace across all text columns, normalize missing/placeholder strings to NaN, clean publication year to numeric where present, and drop duplicate rows.",
    }
    samples = [
        {
            "id": "example_beers",
            "label": "Beers (synthetic, 5 rows)",
            "path": str(_REPO_ROOT / "examples" / "beers.csv"),
            "default_spec": presets["beers"],
        }
    ]
    generic = "Normalize whitespace and placeholder nulls, then drop empty and duplicate rows."
    for sample_path in sorted(raha_dir.glob("*/dirty.csv")):
        name = sample_path.parent.name
        spec = generic if backend == "demo" and name != "beers" else presets.get(name, generic)
        samples.append(
            {
                "id": f"raha_{name}",
                "label": f"BigDaMa/raha — {name}/dirty.csv",
                "path": str(sample_path),
                "default_spec": spec,
            }
        )
    return samples


def create_app(generator: ETLCodeGenerator, work_dir: str | None = None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse

    temporary = tempfile.TemporaryDirectory(prefix="autoetl_studio_") if work_dir is None else None
    storage_dir = Path(temporary.name if temporary is not None else work_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    samples = _discover_sample_csvs(generator.backend)
    sample_by_id = {sample["id"]: sample for sample in samples}
    job_outputs: dict[str, Path] = {}

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if temporary is not None:
                temporary.cleanup()

    app = FastAPI(title="Auto-ETL Studio", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (_APP_DIR / "studio.html").read_text(encoding="utf-8")

    @app.get("/api/samples")
    def get_samples():
        return {
            "backend": generator.backend,
            "model": generator.model_name,
            "lora_path": generator.lora_path,
            "samples": [{key: sample[key] for key in ("id", "label", "default_spec")} for sample in samples],
        }

    @app.post("/api/clean")
    def clean_endpoint(body: dict[str, Any]):
        instruction = body.get("instruction")
        max_turns = body.get("max_turns", 2)
        sample_id = str(body.get("sample_id", "")).strip()
        csv_text = body.get("csv_text")

        if not isinstance(instruction, str) or not instruction.strip():
            raise HTTPException(status_code=400, detail="Cleaning instruction is required.")
        if type(max_turns) is not int or not 1 <= max_turns <= 3:
            raise HTTPException(status_code=400, detail="max_turns must be an integer from 1 to 3.")

        job_id = uuid.uuid4().hex[:12]
        out_csv = storage_dir / f"{job_id}_clean.csv"
        # Uploaded input is needed only for this request. Keep downloads until shutdown.
        with tempfile.TemporaryDirectory(dir=storage_dir) as folder:
            if isinstance(csv_text, str) and csv_text.strip():
                dirty_csv = Path(folder) / "dirty.csv"
                dirty_csv.write_text(csv_text, encoding="utf-8", newline="")
            elif sample_id in sample_by_id:
                dirty_csv = Path(sample_by_id[sample_id]["path"])
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Provide either csv_text or a valid sample_id.",
                )

            try:
                result = run_multiturn_auto_etl(
                    dirty_csv_path=str(dirty_csv),
                    out_csv_path=str(out_csv),
                    instruction=instruction.strip(),
                    generator=generator,
                    max_turns=max_turns,
                )
            except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}") from exc
        if result["ok"]:
            job_outputs[job_id] = out_csv
            result["download_url"] = f"/api/download/{job_id}"
        return result

    @app.get("/api/download/{job_id}")
    def download_clean(job_id: str):
        path = job_outputs.get(job_id)
        if not path or not path.is_file():
            raise HTTPException(status_code=404, detail="Cleaned CSV not found.")
        return FileResponse(path, media_type="text/csv", filename=f"cleaned_{job_id}.csv")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-ETL Studio (Web UI + CLI)")
    commands = parser.add_subparsers(dest="cmd", required=True)
    serve = commands.add_parser("serve", help="Launch local FastAPI Auto-ETL Studio")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    clean = commands.add_parser("clean", help="Clean a local messy CSV via CLI")
    clean.add_argument("--input", required=True, help="Path to dirty CSV")
    clean.add_argument("--output", required=True, help="Separate path for the cleaned CSV")
    clean.add_argument(
        "--spec",
        required=True,
        help="Cleaning specification (ignored by fixed demo templates)",
    )
    clean.add_argument("--max-turns", type=int, default=2)

    for command in (serve, clean):
        command.add_argument("--backend", choices=["demo", "local-hf", "openai-compat"], default="demo")
        command.add_argument("--model", default=_DEFAULT_MODEL)
        command.add_argument("--lora", help="Local .pt adapter, PEFT directory or Hub ID[@subfolder]")
        command.add_argument("--cache-dir")
        command.add_argument("--api-base")

    args = parser.parse_args()
    try:
        generator = ETLCodeGenerator(
            backend=args.backend,
            model_name=args.model,
            lora_path=args.lora,
            cache_dir=args.cache_dir,
            api_base=args.api_base,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run(create_app(generator), host=args.host, port=args.port)
        return

    try:
        result = run_multiturn_auto_etl(
            dirty_csv_path=args.input,
            out_csv_path=args.output,
            instruction=args.spec,
            generator=generator,
            max_turns=args.max_turns,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    summary = {
        "ok": result["ok"],
        "backend": generator.backend,
        "model": generator.model_name,
        "turns_used": result["turns_used"],
        "repaired": result["repaired"],
        "output_csv": args.output if result["ok"] else None,
    }
    for stage in ("before", "after"):
        summary[stage] = {key: result[stage][key] for key in ("rows", "cols", "nulls", "dups")}
    if not result["ok"]:
        summary["feedback"] = result["turns"][-1]["feedback"]
    print(json.dumps(summary, indent=2))
    if not result["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
