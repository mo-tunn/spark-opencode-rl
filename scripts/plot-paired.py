"""Render the measured common-subset comparison after the holdout seals."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def read_tasks(path: Path) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row["arm"]
            arms = tasks.setdefault(row["task_id"], {})
            if arm not in ("base", "tuned") or arm in arms:
                raise ValueError("Unexpected or duplicate arm for a plotted task")
            arms[arm] = row
    if any(set(arms) != {"base", "tuned"} for arms in tasks.values()):
        raise ValueError("Task table does not account for both arms")
    return tasks


def measured_value(row: dict, columns: tuple[str, ...]) -> float | None:
    if any(not row.get(column) for column in columns):
        return None
    numbers = [float(row[column]) for column in columns]
    return math.fsum(numbers) if all(math.isfinite(v) and v >= 0 for v in numbers) else None


def plot_runtime(tasks: dict, output: Path) -> None:
    measures = (("Duration (seconds)", ("elapsed_seconds",)),
                ("Input + output tokens", ("input_tokens", "output_tokens")),
                ("Emitted tool calls", ("assistant_tool_calls",)))
    lines = []
    for number, arms in enumerate(tasks.values(), 1):
        if not all(arms[arm]["reward"] in ("0", "1", "0.0", "1.0") for arm in ("base", "tuned")):
            continue
        lines.append((number, arms))
    if not lines:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5), layout="constrained")
    any_metric = False
    for ax, (label, columns) in zip(axes, measures, strict=True):
        count = 0
        for number, arms in lines:
            base = measured_value(arms["base"], columns)
            tuned = measured_value(arms["tuned"], columns)
            if base is None or tuned is None:
                continue
            count += 1
            any_metric = True
            both_pass = float(arms["base"]["reward"]) == float(arms["tuned"]["reward"]) == 1
            slots = [number - .15, number + .15]
            ax.plot([base, tuned], slots, color="#b0b0b0", linewidth=1, zorder=1)
            ax.scatter([base, tuned], slots, color=["#345995", "#268174"], marker="D" if both_pass else "o",
                       s=23, alpha=.85, zorder=2)
        ax.set(xlabel=label, title=f"Measured pairs: {count}", ylim=(.5, lines[-1][0] + .5))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        ax.grid(axis="x", alpha=.22)
    axes[0].set_ylabel("Position in the frozen task order")
    fig.suptitle("Native runtime by matched task\nBlue: base · green: LoRA · diamonds: both pass")
    if any_metric:
        fig.savefig(output, dpi=170)
    plt.close(fig)


def missing_reason_group(reason: str) -> str:
    if reason in ("not reached before paired budget cutoff", "insufficient time for the common agent limit"):
        return "Paired time limit"
    if not reason or reason == "not attempted":
        return "Other unstarted"
    return "Unscored attempt"


def plot_coverage(tasks: dict, summary: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
    labels = ["Both pass", "Base only", "LoRA only", "Both fail"]
    values = [summary[key] for key in ("both_pass", "base_only", "tuned_only", "both_fail")]
    bars = axes[0].barh(labels, values, color="#345995")
    axes[0].bar_label(bars, padding=3)
    axes[0].set(xlabel="Common scored tasks", title="Paired contingency", xlim=(0, max(values) + 1.5))
    unscored = {arm: Counter(missing_reason_group(row[arm]["missing_reason"]) for row in tasks.values()
                            if not row[arm]["reward"]) for arm in ("base", "tuned")}
    groups = ("Paired time limit", "Other unstarted", "Unscored attempt")
    for index, (arm, name, color) in enumerate((("base", "Base", "#345995"), ("tuned", "LoRA", "#268174"))):
        points = [unscored[arm][group] for group in groups]
        missing = axes[1].barh([n + .18 * (index * 2 - 1) for n in range(len(groups))], points,
                               height=.34, color=color, label=name)
        axes[1].bar_label(missing, padding=3)
    axes[1].set(yticks=range(len(groups)), yticklabels=groups, xlabel="Missing task-arm scores",
                title=f"Coverage: {summary['paired_n']}/{summary['intended_n']} matched tasks",
                xlim=(0, max((counts[group] for counts in unscored.values() for group in groups), default=0) + 1.5))
    axes[1].legend(frameon=False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="?", default=Path("reports/paired/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures/paired-bf16.png"))
    parser.add_argument("--tasks", type=Path, help="Task CSV; defaults to tasks.csv beside the summary")
    args = parser.parse_args()
    summary = json.loads(args.summary.read_bytes())
    n = summary["paired_n"]
    if not n:
        print("No common scored tasks; no paired estimate to plot.")
        return
    a, b = (summary[f"{arm}_success"] for arm in ("base", "tuned"))
    delta = summary["delta_pp"]
    low, high = summary["ci95_pp"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    bars = left.bar(["Base BF16", "GRPO LoRA BF16"], [100 * a / n, 100 * b / n], color=["#345995", "#268174"])
    left.bar_label(bars, labels=[f"{a}/{n}", f"{b}/{n}"], padding=3)
    left.set(ylim=(0, 108), ylabel="Completed tasks (%)", title=f"Matched subset: {n}/{summary['intended_n']} tasks")
    right.axvline(0, color="#777", linestyle="--", linewidth=1)
    right.errorbar(delta, 0, xerr=[[delta - low], [high - delta]], fmt="o", color="#268174", capsize=5)
    right.set(xlabel="Tuned minus base (percentage points)", title="Paired bootstrap 95% interval", yticks=[])
    right.set_ylim(-.5, .5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)
    tasks = read_tasks(args.tasks or args.summary.with_name("tasks.csv"))
    plot_runtime(tasks, args.output.with_name(f"{args.output.stem}-runtime.png"))
    plot_coverage(tasks, summary, args.output.with_name(f"{args.output.stem}-coverage.png"))


if __name__ == "__main__":
    main()
