from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

from .artifacts import create_checksums, summarize_smoke, verify_checksums
from .budget import Budget
from .config import canonical_json, hash_file, load_toml
from .data import prepare


def main() -> None:
    parser = argparse.ArgumentParser(description="Spark OpenCode experiment utilities")
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare-data")
    data.add_argument("--dataset", type=Path, default=Path(".cache/dataset-lf"))
    data.add_argument("--config", type=Path, default=Path("configs/local.toml"))
    data.add_argument("--output", type=Path, default=Path("data/split_manifest.json"))
    budget = commands.add_parser("budget-check")
    budget.add_argument("stage", choices=("pilot", "train", "eval"))
    budget.add_argument("--verified-credit", type=Decimal)
    budget.add_argument("--committed-total", type=Decimal, default=Decimal(0))
    budget.add_argument("--committed-stage", type=Decimal, default=Decimal(0))
    budget.add_argument("--hourly-rate-ceiling", type=Decimal, required=True)
    for name in ("seal-artifacts", "verify-artifacts", "summarize-smoke"):
        command = commands.add_parser(name)
        command.add_argument("directory", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "prepare-data":
            manifest = prepare(args.dataset, load_toml(args.config)["data"], args.output)
            print(canonical_json({
                "counts": manifest["counts"], "eligible_count": manifest["eligible_count"],
                "manifest_sha256": hash_file(args.output),
            }).decode().strip())
        if args.command == "budget-check":
            policy = Budget(args.stage, args.verified_credit, args.committed_total,
                            args.committed_stage, args.hourly_rate_ceiling)
            print(canonical_json({"execution_timeout_seconds": policy.timeout_seconds()}).decode().strip())
        if args.command == "seal-artifacts":
            create_checksums(args.directory)
            print(args.directory / "checksums.sha256")
        if args.command == "verify-artifacts":
            verify_checksums(args.directory)
            print(f"Verified {args.directory}")
        if args.command == "summarize-smoke":
            print(canonical_json(summarize_smoke(args.directory)).decode().strip())
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
