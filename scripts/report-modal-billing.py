"""Extract project usage from the Modal CLI's hourly billing JSON."""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from spark_opencode_rl.config import atomic_write, canonical_json, hash_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/modal/billing.json"))
    parser.add_argument("--observed-at", required=True, help="UTC timestamp of the CLI query")
    args = parser.parse_args()
    observed_at = datetime.fromisoformat(args.observed_at)
    if observed_at.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Billing query timestamp must be UTC")
    billing = json.loads(args.input.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    rows = []
    costs: dict[str, Decimal] = defaultdict(Decimal)
    for row in billing:
        # CLI 1.4 emits display headings; CLI 1.6 emits snake case keys.
        row = {key.lower().replace(" ", "_"): value for key, value in row.items()}
        name = row["description"]
        if not isinstance(name, str) or not name.startswith("spark-opencode-rl"):
            continue
        cost = Decimal(str(row["cost"]))
        object_id = row["object_id"]
        costs[object_id] += cost
        rows.append({"object_id": object_id, "description": name,
                     "interval_start": row["interval_start"], "usd": str(cost)})
    record = {
        "schema_version": 1, "observed_at_utc": observed_at.isoformat(),
        "profile": "metekizilcik", "cli_command": "python -m modal billing report --start 2026-12-01 --resolution h --json",
        "input_sha256": hash_file(args.input), "project_filter": "Description starts with spark-opencode-rl",
        "posted_usage_usd": str(sum(costs.values(), Decimal(0))) if rows else None,
        "posted_usage_by_object_usd": {key: str(value) for key, value in costs.items()},
        "current_credit_usd": None, "rows": rows,
    }
    atomic_write(args.output, canonical_json(record))


if __name__ == "__main__":
    main()
