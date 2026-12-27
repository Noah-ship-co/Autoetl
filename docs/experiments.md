# Running AutoETL-RL

From the repository root, install the full environment with `python -m pip install -e ".[dev]"`. The demo and score checker can also run independently as described in the [README](../README.md). The scripts below use a fresh `runs/` directory to keep archived results intact.

## Local generation

```bash
python app/etl_studio.py serve --backend local-hf --model Qwen/Qwen2.5-Coder-3B-Instruct
```

Use a local model directory for an offline run. Hub identifiers require access to the requested files. The Studio model loader supports an optional project `.pt` checkpoint, a PEFT directory, or a Hub adapter ID with an optional `@subfolder`. A checkpoint must match the base model. For an OpenAI-compatible endpoint set `ETL_STUDIO_API_BASE` and `ETL_STUDIO_API_KEY` in the environment and select `--backend openai-compat --model MODEL_ID`. The endpoint receives task content and later feedback.

The local web server accepts 1–3 turns. The CLI returns a nonzero status when execution fails. A successful export means the function produced a writable table with distinct column names. Studio has no reference table for user uploads. Inspect units, row counts, duplicate policy and missing values before use.

## Generate tasks

```bash
python -m autoetl_rl.data.table_etl_builder --example --verify-workers 4
```

The example writes `data/example_tasks`. It uses two generated source tables, one for each split. It exercises all eight industry templates and can be used with `--data-dir data/example_tasks`. It cannot reproduce historical scores.

To rebuild the full benchmark, provide the original local source files in this layout.

```text
data/table_etl/raw/
  raha/{beers,flights,hospital,movies_1,rayyan}/dirty.csv
  train_tables/*.csv
```

```bash
python -m autoetl_rl.data.table_etl_builder --output-dir data/rebuilt --verify-workers 8
```

The original `train_tables` directory had 39 files. Size and numeric-column filters removed nine. The held-out industry tables are `airports`, `avengers`, `finance_apple`, `police_killings` and `taxis`. The builder sorts the files and uses a seeded random stream. Changing files, input order or parsing can change the sampled rows. The builder runs reference functions on reloaded CSVs and checks each output in a separate process. It writes `train_tasks.json` and `heldout_real_tasks.json` with paths relative to their directory. Keep those manifests local because they contain data previews and reference programs. Always rebuild in a separate folder when comparing versions.

## Train and evaluate

These are example commands for the current implementation. Use an appropriate GPU and a configured model cache. Supply the data directory for the desired split. Use a fresh run directory or tag for different configurations. Partial checkpoints are not resumable optimizer states.

```bash
python scripts/run_table_etl_rlvr.py --model Qwen/Qwen2.5-Coder-7B-Instruct --data-dir data/rebuilt --out-dir runs/stage1 --algos drgrpo_full --steps 45 --groups-per-step 4 --group-size 8 --max-new-tokens 640 --lr 1.2e-4 --kl-coef 0.02 --cosine-lr --micro-batch-size 1 --chunk-size 32 --eval-every 25
python scripts/run_table_etl_rlvr.py --model Qwen/Qwen2.5-Coder-7B-Instruct --data-dir data/rebuilt --out-dir runs/stage2 --algos drgrpo_tree_wide --steps 30 --start-step 45 --init-lora runs/stage1/lora_drgrpo_full_s42.pt --groups-per-step 4 --group-size 8 --lr 8e-5 --kl-coef 0.02 --cosine-lr --micro-batch-size 1 --chunk-size 32 --skip-probe
```

`--init-lora` loads adapter tensors. `--start-step` advances the shuffled task deck. The second run starts a new optimizer and learning-rate schedule. `--eval-every` saves intermediate adapters and evaluates them on the same held-out split. Reusing that split for model selection makes the results exploratory.

| Option | Implementation |
|---|---|
| `grpo` | Standardize rewards within each task group and normalize loss by active action tokens. |
| `drgrpo_full` | Center rewards and use the active trajectory count times the configured token limit as the loss denominator. |
| `dapo_full` | Project variant with upper clipping at 1.28, up to three sampling rounds and zero KL coefficient. |
| `tree_repair` | Two initial drafts with four leaves each at group size eight. |
| `tree_repair_wide` | Four drafts with two leaves each. Sibling repairs share feedback and duplicate prefixes are masked. |
| `drgrpo_tree_wide` | Four-draft tree credit assignment with the constant length denominator. |

In reference-guided mode, a table match ends the episode with reward 1. Unsuccessful final attempts receive 0 for a crash, 0.05 for an output failing the contract, or 0.15 for a contract pass with a reference mismatch. Earlier failed attempts receive feedback and zero immediate reward. The contract and exact verdicts are tracked independently.

## Blind candidate selection

```bash
python scripts/eval_table_etl_tts.py --model Qwen/Qwen2.5-Coder-7B-Instruct --data-dir data/rebuilt --mode blind_bok --best-of-k 4 --max-turns 3 --max-new-tokens 800 --lora-paths base --out-json runs/base_bok4.json
python scripts/eval_table_etl_tts.py --model Qwen/Qwen2.5-Coder-7B-Instruct --data-dir data/rebuilt --mode blind_bok --best-of-k 4 --max-turns 3 --max-new-tokens 800 --lora-paths runs/stage1/lora_drgrpo_full_s42.pt --out-json runs/stage1_bok4.json
```

Provide multiple `.pt` paths after `--lora-paths` to cycle through them in order. The archive's ensemble used four slots. Winner metadata indicates two slots for Dr.GRPO step 45, one for Dr.GRPO step 25 and one for `tree_repair_wide` step 40. That last checkpoint comes from a separate run. The two training commands above do not recreate all four slots.

The selector prefers nonempty contract passes, then empty passes, then other executions, then crashes. It votes on normalized outputs within the best tier. Ties favor candidate zero, fewer turns and then smaller candidate indices. After selection, the evaluator scores every original candidate to measure the first candidate and whether any candidate matched. Optional `--blind-self-audit` adds a separate revision using the selected output summary. New runs track its token cost separately and exclude that revision from the original K-candidate oracle.

## Interpreting archived runs

`benchmarks/table_etl_coder15b` is the historical directory for **1.5B**. The other directories are `table_etl_coder3b` and `table_etl_coder7b`. The names preserve existing result paths. Archived JSON files omit raw feedback. The 13 training histories and 34 evaluations do not contain all settings or weights. Some older evaluation files have no per-task contract flag. The score checker verifies only fields supported by the stored rows.

The historical verifier also applied float tolerance to integer columns. The current scoring version requires exact integer values, tightens Boolean matching, reads structured execution flags and accounts for optional self-audits separately. These changes do not alter archived files. A fresh evaluation can differ. To plot fresh results with the same model directories and file names, pass `--results-dir results --output-dir runs/figures` to `scripts/plot_table_etl_results.py`.
