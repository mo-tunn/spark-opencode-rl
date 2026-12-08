"""Freeze the untested or incomplete train candidates for a standalone Kaggle screen."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.data import digest_tree

ARTIFACTS = Path("artifacts")
PRIOR = ARTIFACTS / "kaggle-training-task-screen-20261203/interactive-screen-summary.json"
PROOF = ARTIFACTS / "train-20261204-mixed5-launch/final-checkpoint-proof.json"
SPLIT = Path("data/split_manifest.json")
RUN_ID = "kaggle-step19-offline-train-20261204"
OUTPUT = ARTIFACTS / RUN_ID


def main():
    old = json.loads(PRIOR.read_bytes())
    proof = json.loads(PROOF.read_bytes())
    split = json.loads(SPLIT.read_bytes())
    split_hash = hash_file(SPLIT)
    if proof["split_sha256"] != split_hash or not proof["separate_process_reload"]:
        raise ValueError("Step-19 reload proof does not match the train split")
    checkpoint = ARTIFACTS / proof["checkpoint_path"]
    adapter = checkpoint / "adapter"
    if (proof["optimizer_step"] != 19
            or hash_file(adapter / "adapter_model.safetensors") != proof["adapter_file_sha256"]):
        raise ValueError("The pinned step-19 adapter changed")

    train = {row["id"]: row for row in split["tasks"] if row["split"] == "train"}
    seen = {row["task"]: row for row in old["tasks"]}
    if not set(seen).issubset(train):
        raise ValueError("Previous screen includes a non-training task")
    incomplete = [key for key in seen if seen[key]["scored"] < 4]
    selected = incomplete + [key for key in train if key not in seen]
    if len(train) != 50 or len(incomplete) != 3 or len(selected) != 41:
        raise ValueError("Unexpected frozen task coverage")
    entries = []
    for task_id in selected:
        row = train[task_id]
        src = Path(".cache/dataset-lf/tasks") / task_id
        if (hash_file(src / "instruction.md") != row["instruction_sha256"]
                or hash_file(src / "task.toml") != row["task_config_sha256"]
                or digest_tree(src / "environment") != row["environment_sha256"]
                or digest_tree(src / "tests") != row["verifier_sha256"]):
            raise ValueError(f"Input fingerprints differ for {task_id}")
        target = OUTPUT / "agent-inputs" / task_id
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "instruction.md", target / "instruction.md")
        shutil.copytree(src / "environment", target / "environment", dirs_exist_ok=True)
        seeds = [
            int.from_bytes(hashlib.sha256(f"{RUN_ID}:{task_id}:{index}".encode()).digest()[:4], "big")
            for index in range(4)
        ]
        entries.append(row | {"seeds": seeds, "prior_status": "incomplete" if task_id in seen else "untested"})
    payload = {
        "run_id": RUN_ID, "status": "prepared_not_run", "purpose": "fp16_train_split_screen",
        "base_revision": proof["base_revision"], "policy": proof["policy"],
        "checkpoint": proof["checkpoint_path"], "adapter_file_sha256": proof["adapter_file_sha256"],
        "adapter_config_sha256": hash_file(adapter / "adapter_config.json"),
        "split_sha256": split_hash, "prior_screen_sha256": hash_file(PRIOR),
        "runtime": old["runtime"], "device": "one T4 (GPU 0)", "tasks": entries,
        "planned_episodes": 4 * len(entries), "hidden_verifiers_uploaded": False,
    }
    atomic_write(OUTPUT / "selection.json", canonical_json(payload))
    print(f"Prepared {len(entries)} train-only tasks with {payload['planned_episodes']} seeds")


if __name__ == "__main__":
    main()
