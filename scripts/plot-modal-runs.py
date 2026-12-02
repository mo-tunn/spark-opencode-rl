"""Render measured Modal GPU telemetry and optimizer signals when present."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def series(root: Path, filename: str) -> dict:
    groups = defaultdict(list)
    if not (root / filename).is_file():
        return {}
    with (root / filename).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            groups[row["run_id"]].append(row)
    return dict(groups)


def figure(groups: dict, x: str, x_label: str, fields: tuple, dest: Path) -> None:
    plot, axes = plt.subplots(len(fields), 1, sharex=True, figsize=(9.8, 2.4 * len(fields)),
                             layout="constrained", squeeze=False)
    for ax, (key, unit, transform) in zip(axes[:, 0], fields, strict=True):
        for name, rows in groups.items():
            points = [(float(row[x]), transform(float(row[key]))) for row in rows if row[key]]
            if points:
                xs, ys = zip(*points, strict=True)
                scale = 60 if x == "elapsed_seconds" else 1
                ax.plot([value / scale for value in xs], ys, label=name, linewidth=1.25, marker=".", ms=2.5)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=.25)
        if ax.lines:
            ax.legend(frameon=False, loc="upper right")
    axes[-1, 0].set_xlabel(x_label)
    dest.parent.mkdir(parents=True, exist_ok=True)
    plot.savefig(dest, dpi=170)
    plt.close(plot)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports/modal"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    hardware = series(args.reports, "hardware.csv")
    if hardware:
        figure(hardware, "elapsed_seconds", "Elapsed minutes since GPU function start",
               (("gpu_util_percent", "GPU use (%)", float), ("used_vram_mib", "VRAM used (GiB)", lambda x: x / 1024),
                ("power_w", "GPU power (W)", float)), args.figures / "modal-hardware.png")
    steps = series(args.reports, "optimizer.csv")
    if steps:
        figure(steps, "optimizer_step", "Actual optimizer update",
               (("loss", "GRPO loss", float), ("gradient_norm", "Gradient norm", float),
                ("learning_rate", "Learning rate", float)),
               args.figures / "modal-optimizer.png")
    episodes = series(args.reports, "episodes.csv")
    if episodes:
        figure(episodes, "scored_index", "Scored episode number within run",
               (("reward", "Binary reward", float), ("cumulative_pass_rate", "Cumulative pass rate", float),
                ("rolling_pass_rate_8", "Last 8 pass rate", float),
                ("episode_seconds", "Episode duration (s)", float)),
               args.figures / "modal-pilot-episodes.png")
        if any(row["generated_tokens_per_engine_second"] for rows in episodes.values() for row in rows):
            figure(episodes, "scored_index", "Scored episode number within run",
                   (("generated_tokens_per_engine_second", "Generated tokens / engine s", float),),
                   args.figures / "modal-pilot-throughput.png")
    groups = series(args.reports, "groups.csv")
    if groups:
        figure(groups, "group_index", "Group record number within each run",
               (("observed_valid_groups", "Complete groups", float), ("reward_mean", "Group reward mean", float),
                ("sample_reward_variance", "Group reward variance", float)), args.figures / "modal-groups.png")


if __name__ == "__main__":
    main()
