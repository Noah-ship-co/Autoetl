# AutoETL-RL

[中文说明](README_ZH.md) · [Experiment guide](docs/experiments.md) · [Archived scores](benchmarks)

AutoETL-RL turns a CSV preview and a cleaning specification into a Pandas function. It runs `clean_df(df)` on the complete input, returns an error or a diagnostic summary, and allows another attempt. The project includes a local web and command-line application, a reinforcement learning pipeline with executable rewards, and two evaluation protocols.

## Try a two-turn repair

The [five-row example](examples/beers.csv) mixes percentages and decimal fractions. The first script fails when it casts `5%` directly to a float. The second converts it to `0.05`, keeps `0.062` unchanged, extracts `16` from `16 oz. Silo Can`, and removes a duplicate.

Run from the repository root with Python 3.10+.

```bash
python -m pip install "pandas>=2.1,<3" numpy fastapi uvicorn
python app/etl_studio.py serve --backend demo --port 8000
```

Open [Studio](http://127.0.0.1:8000), select the built-in beer example and allow two turns. Alternatively, run the CLI.

```bash
python app/etl_studio.py clean --input examples/beers.csv --output cleaned_beers.csv --spec "Clean abv, ibu, ounces and deduplicate rows." --backend demo --max-turns 2
```

Expect `repaired=true`, four rows, six columns and two missing IBU values. Demo selects fixed scripts by column names and ignores custom instructions. Use `local-hf` for model generation or `openai-compat` to send the preview, specification and feedback to a configured endpoint.

**Execution boundary.** Generated Python runs with the host user's permissions. The subprocess has a temporary working directory, a timeout and a separate JSON result file. It can still access the host and network. Keep Studio on localhost. Use a separate restricted environment without credentials or sensitive files for untrusted inputs or models. Check the business rules before using exported results.

## Verify the project

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/check_benchmarks.py
python -m autoetl_rl.data.table_etl_builder --example
python scripts/plot_table_etl_results.py
```

The example builder creates eight training and eight held-out tasks using synthetic tables and verifies every reference program. The standard-library score checker aligns task IDs across 34 archived evaluations and recomputes 496 summary fields. The repository includes redacted per-task scores and training histories. Raw tables, generated benchmark inputs, reference tables, unrestricted logs and model weights stay outside version control.

## What the numbers measure

The historical training split contains 390 tasks derived from 25 source tables. The held-out split contains 85 tasks from 10 other tables. Its 40 industry tasks reuse the eight training templates on different source tables. The remaining 45 use slices of five Raha tables with separate specifications. Project reference programs generate the expected outputs.

A prompt includes the shape, types, non-null counts and up to eight preview rows. The verifier checks the full result in row and column order, including missing values. Current scoring compares integers exactly. Floating-point comparisons use relative and absolute tolerances of `1e-4`. **Reference-guided** repair uses match status to decide when to stop. **Blind Best-of-4** generates and selects using execution results, public contracts and agreement between outputs. It scores against references after selection.

### Archived Qwen2.5-Coder-7B evaluations

| Protocol | Configuration | Exact tasks | Industry | Raha |
|---|---|---:|---:|---:|
| Reference-guided, up to 2 turns | Base | 32/85 (37.6%) | 18/40 | 14/45 |
| Reference-guided, up to 2 turns | Dr.GRPO | 57/85 (67.1%) | 38/40 | 19/45 |
| Reference-guided, up to 2 turns | Stage 2 Tree-Repair | 62/85 (72.9%) | 40/40 | 22/45 |
| Blind Best-of-4 | [Base](benchmarks/table_etl_coder7b/eval_base_blind_bok4.json) | 48/85 (56.5%) | 26/40 | 22/45 |
| Blind Best-of-4 | [Single adapter](benchmarks/table_etl_coder7b/eval_drgrpo_full_s42_blind_bok4.json) | 65/85 (76.5%) | 40/40 | 25/45 |
| Blind Best-of-4 | [Multiple adapters](benchmarks/table_etl_coder7b/eval_ensemble_7b_blind_bok4.json) | **67/85 (78.8%)** | 40/40 | 27/45 |

The last three runs allowed up to three turns per candidate and 800 new tokens per turn. Compared with the base run, the ensemble gained 20 tasks and lost one, a net gain of 19 tasks (22.35 percentage points). It solved two more tasks than the single-adapter run. The four ensemble slots used three distinct adapters, separate from the Stage 2 checkpoint. The chosen output passed the public contract on 84 tasks and matched the reference on 67.

These results describe archived runs whose numeric tolerance also applied to integer columns. Tasks share sources and templates, and multiple settings were evaluated on the same split. The 1.5B GRPO runs scored 22/85 and 4/85 with different seeds. Historical reference-guided crash and contract flags were partly inferred from feedback text. New runs use structured verdicts. The archive lacks some training histories, individual candidate outputs and checkpoints, so the aggregate scores can be checked but a full replay requires additional artifacts.

![Model scale and separate evaluation protocols](docs/figures/etl_scaling_15b_3b_7b.png)

[Model comparison](docs/figures/etl_main_comparison.png) · [Breakdown and cost](docs/figures/etl_breakdown_efficiency.png) · [Training histories](docs/figures/etl_training_curves.png)

## Source map

| Component | Entry point |
|---|---|
| UI, CLI, model backends and templates | [app/etl_studio.py](app/etl_studio.py), [app/demo](app/demo) |
| Task generation and reference checks | [table_etl_builder.py](autoetl_rl/data/table_etl_builder.py) |
| Prompts, feedback, stopping and rewards | [table_etl_env.py](autoetl_rl/envs/table_etl_env.py) |
| Subprocess, contracts and reference comparison | [_sandbox_worker.py](autoetl_rl/envs/_sandbox_worker.py) |
| Sampling, trajectory encoding, advantages and updates | [core](autoetl_rl/core), [types.py](autoetl_rl/types.py), [algos](autoetl_rl/algos) |
| Training, evaluation and candidate selection | [run_table_etl_rlvr.py](scripts/run_table_etl_rlvr.py), [eval_table_etl_tts.py](scripts/eval_table_etl_tts.py) |
