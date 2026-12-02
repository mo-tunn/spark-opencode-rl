"""Render the measured common-subset comparison after the holdout seals."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="?", default=Path("reports/paired/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures/paired-bf16.png"))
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


if __name__ == "__main__":
    main()
