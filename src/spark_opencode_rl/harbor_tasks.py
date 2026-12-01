"""Package only the task inputs and its separate verifier for Harbor."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import urlsplit

from .config import canonical_json, hash_file, load_toml
from .data import ID_PATTERN, digest_tree

WORKSPACE_SENTINEL = "spark-project-workspace:1"
SMOKE_TASK = "py-air-quality--pm25-breakpoint"


def stage_task(source: Path, output: Path, broker_url: str, *, live: bool) -> None:
    import tomli_w

    if not ID_PATTERN.fullmatch(source.name):
        raise ValueError("Unexpected task ID")
    host = urlsplit(broker_url).hostname
    if live and (urlsplit(broker_url).scheme != "https" or not host):
        raise ValueError("Expected a TLS capture endpoint")
    output.mkdir(parents=True, exist_ok=False)
    raw = load_toml(source / "task.toml")
    config = {
        "task": raw["task"], "metadata": raw["metadata"],
        "environment": {
            "docker_image": WORKSPACE_SENTINEL, "workdir": "/workdir",
            "cpus": 1, "memory_mb": 1536,
            "network_mode": "allowlist" if live else "no-network",
        },
        "agent": {"timeout_sec": 240},
        "verifier": {
            "timeout_sec": 90, "environment_mode": "separate", "network_mode": "no-network",
            "environment": {"workdir": "/seed",
                            "cpus": 1, "memory_mb": 1536, "network_mode": "no-network"},
        },
        # Harbor transfers this final tree into a new verifier sandbox.
        "artifacts": [{"source": "/workdir", "destination": "candidate",
                       "exclude": [".git", ".pytest_cache", "__pycache__"]}],
    }
    if live:
        config["environment"]["allowed_hosts"] = [host]
    (output / "task.toml").write_text(tomli_w.dumps(config), encoding="utf-8")
    shutil.copy2(source / "instruction.md", output / "instruction.md")
    shutil.copytree(source / "environment" / "workdir", output / "environment")
    shutil.copytree(source / "tests", output / "tests")


def upload_inputs(dataset: Path, manifest_path: Path, destination: Path) -> None:
    """Copy frozen inputs after rechecking the hashes from their original checkout."""
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in metadata["tasks"]}
    task_ids = sorted(set(rows) | {SMOKE_TASK})
    destination.mkdir(parents=True, exist_ok=True)
    for task_id in task_ids:
        if not ID_PATTERN.fullmatch(task_id):
            raise ValueError(f"Unexpected task ID: {task_id}")
        source = dataset / "tasks" / task_id
        task = destination / task_id
        row = rows.get(task_id)
        if row and (hash_file(source / "instruction.md") != row["instruction_sha256"]
                    or hash_file(source / "task.toml") != row["task_config_sha256"]
                    or digest_tree(source / "environment") != row["environment_sha256"]
                    or digest_tree(source / "tests") != row["verifier_sha256"]):
            raise ValueError(f"Frozen task inputs changed: {task_id}")
        task.mkdir(exist_ok=True)
        for file in ("instruction.md", "task.toml"):
            shutil.copy2(source / file, task / file)
        for directory in ("environment", "tests"):
            shutil.copytree(source / directory, task / directory, dirs_exist_ok=True)
    (destination / "input_manifest.json").write_bytes(canonical_json(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(".cache/dataset-lf"))
    parser.add_argument("--manifest", type=Path, default=Path("data/split_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path(".cache/modal/tasks"))
    args = parser.parse_args()
    upload_inputs(args.dataset, args.manifest, args.output)
