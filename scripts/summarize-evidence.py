"""Generate the local experiment summary and per-request prefill table."""

import argparse
import csv
import io
import json
from pathlib import Path

from spark_opencode_rl.artifacts import summarize_smoke
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    local = []
    table = io.StringIO(newline="")
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["run_id", "request_index", "uncached_prefill_tokens", "prefill_ms"])
    for path in sorted(args.artifacts.glob("local-smoke-*")):
        if not (path / "result.json").exists():
            continue
        result = summarize_smoke(path)
        local.append(result)
        for index, row in enumerate(result["engine_prefill_calls"], 1):
            writer.writerow([path.name, index, row["uncached_tokens"], row["milliseconds"]])
    probes = []
    for path in sorted(args.artifacts.glob("local-bf16-probe-*/probe.json")):
        probes.append({"run_id": path.parent.name, "sha256": hash_file(path),
                       "numerical_probe": json.loads(path.read_text())})
    record = {
        "schema_version": 1, "local_gguf_wiring": local, "local_bf16_numerical_probes": probes,
        "paired_bf16_evaluation": None, "online_grpo_training": None,
    }
    atomic_write(args.output / "summary.json", canonical_json(record))
    atomic_write(args.output / "prefill.csv", table.getvalue().encode())


if __name__ == "__main__":
    main()
