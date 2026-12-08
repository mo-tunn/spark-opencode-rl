"""Freeze trusted runtime and separate verifier inputs for the step-19 Kaggle screen."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from spark_opencode_rl.config import canonical_json, hash_file
from spark_opencode_rl.data import digest_tree

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
SELECTION_PATH = ARTIFACTS / "kaggle-step19-offline-train-20261204/selection.json"
AGENT_PACKAGE = ARTIFACTS / "kaggle-step19-offline-private-upload/train-inputs.tar.gz"
OUTPUT = ARTIFACTS / "kaggle-step19-offline-screen-resources-upload"
DATASET_ID = "metekizilcik/spark-step19-offline-screen-resources"
TASKS = ROOT / ".cache/dataset-lf/tasks"


def sha256(path: Path) -> str:
    return hash_file(path)


def copy_tree(source: Path, target: Path) -> list[dict]:
    rows = []
    for path in sorted(source.rglob("*"), key=lambda item: item.relative_to(source).as_posix().lower()):
        if path.is_symlink():
            raise ValueError(f"Symlink is not allowed in upload package: {path}")
        if path.is_dir() and "__pycache__" in path.parts:
            continue
        if path.is_file() and path.suffix == ".pyc":
            continue
        relative = path.relative_to(source)
        dest = target / relative
        if path.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        rows.append({"path": dest.relative_to(OUTPUT).as_posix(), "sha256": sha256(dest)})
    return rows


def main() -> None:
    selection = json.loads(SELECTION_PATH.read_bytes())
    if selection["status"] != "prepared_not_run" or selection["planned_episodes"] != 164:
        raise ValueError("The frozen step-19 screen selection changed")
    if selection["split_sha256"] != sha256(ROOT / "data/split_manifest.json"):
        raise ValueError("The Kaggle task selection no longer matches the frozen split")
    if not AGENT_PACKAGE.is_file():
        raise FileNotFoundError(AGENT_PACKAGE)

    if OUTPUT.resolve().parent != ARTIFACTS.resolve():
        raise ValueError("Refusing to rebuild an output outside the artifacts directory")
    shutil.rmtree(OUTPUT, ignore_errors=True)
    runtime_root = OUTPUT / "runtime"
    runtime_root.mkdir(parents=True)
    runtime_rows = []
    runtime_sources = [
        (ROOT / "src/spark_opencode_rl", runtime_root / "src/spark_opencode_rl"),
        (ROOT / "configs", runtime_root / "configs"),
    ]
    for source, target in runtime_sources:
        runtime_rows.extend(copy_tree(source, target))
    for name in ("kaggle_vm_probe.py", "kaggle_vm_transport.py", "kaggle_vm_guest.py"):
        source = ROOT / "scripts" / name
        target = runtime_root / "scripts" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        runtime_rows.append({"path": target.relative_to(OUTPUT).as_posix(), "sha256": sha256(target)})

    verifier_root = OUTPUT / "verifiers"
    verifier_root.mkdir()
    verifier_rows = []
    for row in selection["tasks"]:
        if row["split"] != "train":
            raise ValueError(f"Non-training task reached the offline screen: {row['id']}")
        task = TASKS / row["id"]
        source = task / "tests"
        if digest_tree(source) != row["verifier_sha256"]:
            raise ValueError(f"Verifier differs from the frozen manifest: {row['id']}")
        target = verifier_root / row["id"] / "tests"
        copied = copy_tree(source, target)
        if digest_tree(target) != row["verifier_sha256"]:
            raise ValueError(f"Verifier upload copy differs: {row['id']}")
        verifier_rows.append({"task_id": row["id"], "verifier_sha256": row["verifier_sha256"],
                              "files": copied})

    runtime_rows.sort(key=lambda item: item["path"].lower())
    resources = {
        "schema_version": 1,
        "run_id": selection["run_id"],
        "purpose": "trusted_runtime_and_separate_verifiers_for_fp16_task_screen",
        "selection_sha256": sha256(SELECTION_PATH),
        "agent_input_archive_sha256": sha256(AGENT_PACKAGE),
        "split_sha256": selection["split_sha256"],
        "base_revision": selection["base_revision"],
        "policy": selection["policy"],
        "runtime_files": runtime_rows,
        "verifiers": verifier_rows,
        "agent_vm_receives": ["task instruction", "initial environment", "OpenCode config"],
        "agent_vm_excludes": ["hidden verifier tree", "adapter weights", "host filesystem", "credentials"],
    }
    (OUTPUT / "resources-manifest.json").write_bytes(canonical_json(resources))
    metadata = {
        "id": DATASET_ID,
        "title": "Spark Step19 Offline Screen Resources",
        "licenses": [{"name": "other"}],
        "is_private": True,
        "description": (
            "Private trusted Kaggle host runtime and separate verifier inputs for the step-19 "
            "train-split task screen. The isolated OpenCode guest receives no verifier files."
        ),
    }
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps({
        "dataset": DATASET_ID,
        "tasks": len(verifier_rows),
        "episodes": selection["planned_episodes"],
        "runtime_files": len(runtime_rows),
        "verifier_files": sum(len(item["files"]) for item in verifier_rows),
        "upload_bytes": sum(path.stat().st_size for path in OUTPUT.rglob("*") if path.is_file()),
        "resource_manifest_sha256": sha256(OUTPUT / "resources-manifest.json"),
        "private": True,
    }, indent=2))


if __name__ == "__main__":
    main()
