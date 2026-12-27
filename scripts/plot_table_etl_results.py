"""Redraw four README figures from the archived, task-level benchmark JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"1.5B": "table_etl_coder15b", "3B": "table_etl_coder3b", "7B": "table_etl_coder7b"}
METHODS = {
    "grpo": "GRPO",
    "dapo_full": "DAPO",
    "drgrpo_full": "Dr.GRPO",
    "tree_repair": "Tree 2×4",
    "tree_repair_wide": "Tree 4×2",
    "drgrpo_tree_wide": "Dr.GRPO + tree",
}
INK, MUTED, BLUE, TEAL = "#172C43", "#44586E", "#0066A1", "#007566"
GRID = "#DAE4ED"


def load_runs(root: Path):
    """Pair training logs and evaluations by filename, preserving each seed separately."""
    evaluations, training = {}, {}
    tasks = None
    for model, folder in MODELS.items():
        runs = {}
        evaluations[model] = runs
        for path in sorted((root / folder).glob("eval_*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            records, summary = data["records"], data["summary"]
            labels = {r["task_id"]: (r["is_raha"], r["difficulty"]) for r in records}
            if tasks is None:
                tasks = labels
            if labels != tasks or len(labels) != len(records) or len(records) != summary["n_tasks"]:
                raise ValueError(f"Inconsistent held-out tasks in {path}")
            key = path.stem.removeprefix("eval_").removesuffix("_heldout")
            runs[key] = summary
        for path in sorted((root / folder).glob("train_*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            key = path.stem.removeprefix("train_")
            label = f"{METHODS[run['algo']]}  s{run['seed']}"
            history = run["step_history"]
            if [step["step"] for step in history] != list(range(1, run["steps"] + 1)):
                raise ValueError(f"Incomplete training steps in {path}")
            training[model, key] = label, history
    if not tasks or not training:
        raise ValueError(f"No benchmark data under {root}")
    return evaluations, training, tasks


def save(fig: Figure, directory: Path, name: str, title: str, note: str) -> None:
    fig.text(0.035, 0.96, title, fontsize=17, weight="bold", va="top")
    fig.text(0.035, 0.035, note, fontsize=10.5, color=MUTED, va="bottom", linespacing=1.45)
    path = directory / f"etl_{name}.png"
    fig.savefig(path, dpi=200, facecolor="white", metadata={"Title": title, "Description": note})
    print(f"Saved {path}")


def comparison(directory, name, title, note, groups, headings, *, heatmap=False):
    """Show individual runs with directly labelled percentages and optional token counts."""
    count = sum(len(rows) for _, rows in groups)
    height = count + 2 * len(groups)
    fig = Figure(figsize=(11.6, height * 0.34 + 1.6))
    ax = fig.add_axes([0.035, 0.145, 0.93, 0.735])
    label_x = -0.29 * len(headings)
    ax.set(xlim=(label_x, len(headings)), ylim=(height - 1.15, -0.5))
    ax.axis("off")
    y = 0
    for group, rows in groups:
        ax.text(label_x, y, group, color=BLUE, weight="bold", size=12, va="center")
        for col, label in enumerate(headings):
            ax.text(col + 0.5, y, label, size=10.5, weight="bold", ha="center", va="center")
        ax.axhline(y + 0.55, color=GRID, lw=1)
        for method, values in rows:
            y += 1
            ax.text(label_x, y, method, va="center", size=11.5)
            for col, value in enumerate(values):
                if value is None:
                    ax.text(col + 0.5, y, "—", ha="center", va="center", color=MUTED)
                elif heatmap:
                    tokens = headings[col] == "Tokens (k)"
                    fill = "#EFF3F7" if tokens else mpl.colormaps["Blues"](0.035 + 0.50 * value)
                    color = "#0A1F33"
                    label = f"{value:,.1f}" if tokens else f"{value * 100:.1f}"
                    ax.barh(y, 0.985, left=col + 0.0075, height=0.94, color=fill)
                    ax.text(col + 0.5, y, label, ha="center", va="center", color=color, size=11)
                else:
                    left = col + 0.035
                    width = 0.90 - len(headings) * 0.061
                    ax.barh(y, width, height=0.4, left=left, color="#E6EDF3")
                    ax.barh(
                        y,
                        width * value,
                        height=0.4,
                        left=left,
                        color=BLUE if col < len(headings) - 2 else TEAL,
                    )
                    ax.text(col + 0.955, y, f"{value * 100:.1f}", ha="right", va="center", size=10.5)
        y += 2
    save(fig, directory, name, title, note)


def plot_small_models(directory, evaluations, training, tasks):
    metrics, breakdown = [], []
    for model in ["1.5B", "3B"]:
        runs = evaluations[model]
        choices = [("base_1turn", "Base  1 turn", None), ("base_2turn", "Base  2 turns", None)]
        for (size, key), (label, history) in training.items():
            if size == model:
                tokens = sum(step["total_gen_tokens"] for step in history) / 1000
                choices.append((key, label, tokens))
        main_rows, domain_rows = [], []
        for key, label, tokens in choices:
            row = runs[key]
            rescue = row["repair_rescue_rate"] if row["max_turns"] > 1 else None
            main_rows.append(
                (label, [row["turn1_exact_pass"], row["final_exact_pass"], rescue, row["zero_crash_rate"]])
            )
            domain_rows.append(
                (
                    label,
                    [row[f"{g}_final_pass"] for g in ("raha", "industry", "d1", "d2", "d3")]
                    + [row["final_exact_pass"], tokens],
                )
            )
        metrics.append((f"Coder {model}", main_rows))
        breakdown.append((f"Coder {model}", domain_rows))
    comparison(
        directory,
        "main_comparison",
        f"Execution and exact match on {len(tasks)} held-out tasks",
        "Bars span 0–100%. Rescue is the share of first-turn failures fixed on retry. A dash means no retry.\n"
        "Two-turn evaluation uses the reference to decide whether to retry. Each s-number identifies a training seed.",
        metrics,
        ["First match", "Final match", "Rescue", "No crash"],
    )
    raha = sum(is_raha for is_raha, _ in tasks.values())
    tiers = [sum(difficulty == i for _, difficulty in tasks.values()) for i in (1, 2, 3)]
    comparison(
        directory,
        "breakdown_efficiency",
        "Exact match by task group and training token cost",
        "Blue cells show final exact match (%) by source, difficulty and overall. Header counts refer to tasks.\n"
        "Training tokens are summed over rollouts, in thousands. A dash marks the base model. s = seed.\n"
        "Two-turn runs use reference-assisted retries. Industry tasks reuse instruction templates seen in training.",
        breakdown,
        [
            f"Raha ({raha})",
            f"Industry ({len(tasks) - raha})",
            *[f"D{i} ({n})" for i, n in enumerate(tiers, 1)],
            f"All ({len(tasks)})",
            "Tokens (k)",
        ],
        heatmap=True,
    )


def plot_scaling(directory, evaluations, training, tasks):
    def scores(row):
        return [
            row["final_exact_pass"],
            row["industry_final_pass"],
            row["raha_final_pass"],
            row["d3_final_pass"],
            row.get("contract_pass_rate"),
            row["zero_crash_rate"],
        ]

    sizes = []
    for model, runs in evaluations.items():
        for key in ("base_1turn", "base_2turn", "drgrpo_full_s42"):
            row = runs[key]
            label = "Base" if key.startswith("base") else training[model, key][0]
            sizes.append((f"{model}   {label}   {row['max_turns']}T", scores(row)))
    runs = evaluations["7B"]
    stages = [
        ("Dr.GRPO", "drgrpo_full_s42_step25"),
        ("Dr.GRPO", "drgrpo_full_s42"),
        ("Stage 2", "drgrpo_tree_wide_s42_stage2_ws_step15"),
        ("Stage 2", "drgrpo_tree_wide_s42_stage2_ws_step30"),
    ]
    checkpoints = []
    for method, key in stages:
        step = key.split("_step")[-1] if "_step" in key else len(training["7B", key][1])
        checkpoints.append((f"{method}   step {step}", scores(runs[key])))
    blind = []
    for label, key in (
        ("Base", "base"),
        (training["7B", "drgrpo_full_s42"][0], "drgrpo_full_s42"),
        ("Multi-LoRA", "ensemble_7b"),
    ):
        row = runs[f"{key}_blind_bok4"]
        if row["mode"] != "blind_best_of_k" or row["best_of_k"] != 4 or row["max_turns"] != 3:
            raise ValueError(f"Unexpected blind selection protocol for {key}")
        blind.append((label, scores(row)))
    comparison(
        directory,
        "scaling_15b_3b_7b",
        f"Qwen2.5-Coder   /   Outcomes on {len(tasks)} held-out tasks",
        "First four columns show exact match. All bars span 0–100%. Dashes mark missing contract rates.\n"
        "T = turn limit, s42 = training seed 42. Two-turn runs use the reference to decide whether to retry.\n"
        "Blind selection ranks without the reference. The multi-LoRA run uses no Stage 2 checkpoints.",
        [("Across sizes", sizes), ("7B   2T  /  s42", checkpoints), ("7B   Blind best of 4    3T", blind)],
        ["Overall", "Industry", "Raha", "D3", "Contract", "No crash"],
    )


def plot_training(directory, training):
    """Show raw steps per run, reserving gaps for missing KL measurements."""
    fig = Figure(figsize=(11.6, len(training) * 0.56 + 2.3))
    axes = fig.subplots(len(training), 3, squeeze=False)
    fig.subplots_adjust(left=0.247, right=0.965, bottom=0.14, top=0.85, hspace=0.24, wspace=0.1)
    logs = []
    for (model, key), (label, history) in training.items():
        reward = [row["shaped_mean"] for row in history]
        tokens = np.cumsum([row["total_gen_tokens"] / 1000 for row in history])
        kl = [row.get("kl", np.nan) for row in history] if not key.startswith("dapo") else None
        logs.append((f"{model}    {label}", reward, tokens, kl))
    max_tokens = np.ceil(max(log[2][-1] for log in logs) / 100) * 100
    max_kl = np.ceil(max(np.nanmax(log[3]) for log in logs if log[3] is not None) * 100) / 100
    max_steps = max(len(log[1]) for log in logs)
    columns = [("Shaped reward", 1), ("Cumulative tokens (k)", max_tokens), ("Recorded KL", max_kl)]
    for i, (label, *traces) in enumerate(logs):
        for j, (series, (name, limit)) in enumerate(zip(traces, columns)):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f"{name}\n0–{limit:g}", size=11, weight="bold", pad=8)
            if j == 0:
                ax.text(-0.07, 0.5, label, transform=ax.transAxes, ha="right", va="center", size=10.5)
            ax.set(xlim=(1, max_steps), ylim=(0, limit), yticks=[])
            ax.set_xticks([1, *range(10, max_steps, 10), max_steps])
            ax.tick_params(labelbottom=i == len(logs) - 1, length=0, colors=MUTED)
            ax.set_facecolor("#F2F6F9")
            ax.grid(axis="x", color=GRID, linewidth=0.65)
            ax.spines[:].set_visible(False)
            if series is None:
                ax.text(
                    0.5, 0.5, "KL disabled", transform=ax.transAxes, ha="center", va="center", color=MUTED
                )
            else:
                ax.plot(np.arange(1, len(series) + 1), series, lw=1.4, color=(BLUE, TEAL, "#7B4588")[j])
    save(
        fig,
        directory,
        "training_curves",
        "Training logs by model, method and seed",
        "Horizontal axis = training step. Each row shows one run. Column scales are shared across all rows.\n"
        "Raw values are unsmoothed. Missing KL entries leave gaps. DAPO disables the KL term. k = thousand.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "figures")
    args = parser.parse_args()
    evaluations, training, tasks = load_runs(args.results_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.color": INK}):
        plot_small_models(args.output_dir, evaluations, training, tasks)
        plot_scaling(args.output_dir, evaluations, training, tasks)
        plot_training(args.output_dir, training)


if __name__ == "__main__":
    main()
