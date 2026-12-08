"""Freeze fifty disjoint training tasks and qualify their independent verifiers in WSL."""
from __future__ import annotations

import itertools
import json
import runpy
import shutil
import subprocess
import tempfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.data import GENERIC_VERIFIER_FILES, ID_PATTERN, TASK_TYPES, TRAIN_SPLITS
from spark_opencode_rl.data import digest_tree, instruction_shingles, rank

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / ".cache/dataset-lf"
OUT = ROOT / "artifacts/kaggle-step19-fresh50"
SEED = 20261204


def selection_candidates(rows, frozen, *, pool_per_difficulty=30, seed=SEED, namespace="fresh50",
                         difficulties=(1, 2), task_types=TASK_TYPES, additional_exclusions=(),
                         unique_codebases=True):
    prior = [row for manifest in frozen for row in manifest["tasks"]]
    original = prior + list(additional_exclusions)
    blocked_bases = {row["codebase"] for row in prior}
    blocked_ids = {row["id"] for row in original}
    names = ("environment_sha256", "instruction_sha256", "test_fingerprint")
    blocked_hashes = {key: {row[key] for row in original} for key in names}
    prior_text = [instruction_shingles((DATASET / "tasks" / row["id"] / "instruction.md").read_text(encoding="utf-8"))
                  for row in original]
    buckets = {}
    for row in sorted(rows, key=lambda row: rank(seed, namespace, row["id"])):
        if (row["split"] not in TRAIN_SPLITS or row["codebase"] in blocked_bases or row["id"] in blocked_ids
                or row["language"] != "python" or row["instruction_language"] != "en"
                or row["difficulty"] not in difficulties or row["task_type"] not in task_types):
            continue
        if not ID_PATTERN.fullmatch(row["id"]) or row["path"] != f"tasks/{row['id']}":
            raise ValueError("Unexpected dataset task path")
        key = (row["difficulty"], row["task_type"])
        buckets.setdefault(key, deque()).append(row)

    def next_for_difficulty(difficulty):
        group = [buckets[key] for key in sorted(buckets) if key[0] == difficulty]
        for bucket in itertools.cycle(group):
            if not any(group):
                break
            if bucket:
                yield bucket.popleft()

    counts = Counter()
    for candidates in itertools.zip_longest(*(next_for_difficulty(d) for d in difficulties)):
        for row in candidates:
            if row is None or row["codebase"] in blocked_bases or counts[row["difficulty"]] >= pool_per_difficulty:
                continue
            task = DATASET / row["path"]
            text = instruction_shingles((task / "instruction.md").read_text(encoding="utf-8"))
            hashes = {"instruction_sha256": hash_file(task / "instruction.md"),
                      "environment_sha256": digest_tree(task / "environment"),
                      "test_fingerprint": digest_tree(task / "tests", GENERIC_VERIFIER_FILES)}
            if any(value in blocked_hashes[key] for key, value in hashes.items()) or any(
                    len(text & other) / len(text | other) >= .8 for other in prior_text):
                continue
            if unique_codebases:
                blocked_bases.add(row["codebase"])
            prior_text.append(text)
            for key, value in hashes.items():
                blocked_hashes[key].add(value)
            counts[row["difficulty"]] += 1
            yield {"id": row["id"], "codebase": row["codebase"], "split": "train",
                   "source_split": row["split"], "type": row["task_type"], "difficulty": row["difficulty"],
                   **hashes, "task_config_sha256": hash_file(task / "task.toml"),
                   "verifier_sha256": digest_tree(task / "tests"),
                   "seeds": [int(rank(seed, f"{namespace}-seed-{i}", row["id"])[:8], 16) for i in range(4)]}
        if all(counts[d] >= pool_per_difficulty for d in difficulties):
            break


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split_path = ROOT / "data/split_manifest.json"
    original = json.loads(split_path.read_bytes())
    validation_path = ROOT / "artifacts/step19-interim-eval/validation-manifest.json"
    validation = json.loads(validation_path.read_bytes())
    git_exe = shutil.which("git.exe") if str(DATASET).startswith("/mnt/") else None
    git_dir = subprocess.check_output(["wslpath", "-w", str(DATASET)], text=True).strip() if git_exe else str(DATASET)
    git = [git_exe or "git", "-C", git_dir]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != original["revision"] or subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Dataset differs from its pinned, clean checkout")
    rows = jsonl(DATASET / "manifest.jsonl")
    candidates = list(selection_candidates(rows, (original, validation)))
    if len(candidates) < 50:
        raise ValueError("Insufficient disjoint candidates")
    atomic_write(OUT / "candidate-pool.json", canonical_json(candidates))
    controls = runpy.run_path(str(ROOT / "scripts/qualify-data.py"))["task_controls"]
    log_root = OUT / "qualification-logs"
    log_root.mkdir(exist_ok=True)
    outcomes_path = OUT / "qualification.json"
    outcomes = json.loads(outcomes_path.read_bytes()) if outcomes_path.exists() else {}

    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=4) as workers:
        pending = [row for row in candidates if row["id"] not in outcomes]
        for start in range(0, len(pending), 4):
            if all(sum(row["difficulty"] == difficulty and outcomes.get(row["id"], {}).get("accepted", False)
                   for row in candidates) >= 25 for difficulty in (1, 2)):
                break
            batch = pending[start:start + 4]
            # A separate directory per batch preserves diagnostics from interrupted checks.
            logs = Path(tempfile.mkdtemp(prefix="check-", dir=log_root))
            for result in workers.map(lambda row: controls(ROOT, DATASET / "tasks" / row["id"],
                                                           Path(temp), logs), batch):
                outcomes[result["id"]] = result
                atomic_write(outcomes_path, canonical_json(outcomes))
                verdict = "qualified" if result["accepted"] else "rejected"
                print(f"{result['id']}: {verdict}", flush=True)

    chosen = {d: [row for row in candidates if row["difficulty"] == d
                  and outcomes.get(row["id"], {}).get("accepted")][:25] for d in (1, 2)}
    selected = [row for pair in zip(chosen[1], chosen[2], strict=True) for row in pair]
    if len(selected) != 50 or len({row["codebase"] for row in selected}) != 50:
        raise ValueError("Could not qualify 50 disjoint tasks with the frozen difficulty mix")
    previous = json.loads((ROOT / "artifacts/kaggle-step19-offline-train-20261204/selection.json").read_bytes())
    data = {"purpose": "exploratory_fp16_fresh_train_task_screen", "run_id": "kaggle-step19-fresh50",
            "source_split_manifest_sha256": hash_file(split_path), "validation_sha256": hash_file(validation_path),
            "qualification_sha256": hash_file(outcomes_path), "dataset_revision": revision,
            "source_policy": previous["policy"], "runtime": previous["runtime"], "planned_episodes": 200,
            "task_selection": [{**r, "task_id": r["id"], "episodes": [{"seed": v} for v in r["seeds"]]}
                               for r in selected]}
    frozen_path = OUT / "selection.json"
    blob = canonical_json(data)
    if frozen_path.exists() and frozen_path.read_bytes() != blob:
        raise ValueError("The existing frozen 50-task selection differs")
    atomic_write(frozen_path, blob)
    print(f"Frozen 50 disjoint qualified tasks, 200 seeds, selection SHA-256 {hash_file(frozen_path)}", flush=True)


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


if __name__ == "__main__":
    main()
