"""Render a measured local prefill figure from the generated CSV."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path("reports/prefill.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures/local-prefill.png"))
    args = parser.parse_args()
    series = defaultdict(list)
    with args.table.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            series[row["run_id"]].append(
                (int(row["request_index"]), float(row["prefill_ms"]) / 1000)
            )
    if not series:
        raise ValueError("No measured request rows")
    figure, axes = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for index, points in enumerate(series.values(), 1):
        request, elapsed = zip(*points, strict=True)
        axes.plot(request, elapsed, marker="o", linewidth=1.6,
                  label=f"Run {index} ({len(points)} requests)")
    axes.set(title="Local Spark Q4_K_M prefill during native OpenCode",
             xlabel="Request order within each run", ylabel="Uncached prefill time (seconds)")
    axes.set_xticks(range(1, max(map(len, series.values())) + 1))
    axes.set_ylim(bottom=0)
    axes.grid(axis="y", alpha=0.25)
    axes.legend(frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170)


if __name__ == "__main__":
    main()
