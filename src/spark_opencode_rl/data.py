from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from .config import atomic_write, canonical_json, hash_file, load_toml

TRAIN_SPLITS = {"train", "new_train"}
TEST_SPLITS = {"test_seen_types", "test_ood", "new_test"}
TASK_TYPES = {
    "fix_bug", "add_feature", "locate_fix", "edge_case", "implement_stub",
    "add_validation", "find_and_change", "add_cli_flag", "handle_missing_file",
    "traceback_fix", "config_change", "update_call_sites",
}
GENERIC_VERIFIER_FILES = {"test.sh", "swe_check.py", "swe_check2.py"}
ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]+")


def digest_tree(root: Path, skip: set[str] | frozenset[str] = frozenset()) -> str:
    """Use the frozen manifest's Windows path ordering on both hosts."""
    entries = []
    order = lambda path: tuple(part.lower() for part in path.relative_to(root).parts)
    visible_paths: set[tuple[str, ...]] = set()
    for path in sorted(root.rglob("*"), key=order):
        key = order(path)
        if key in visible_paths:
            raise ValueError(f"Case-colliding paths in {root}: {path.relative_to(root)}")
        visible_paths.add(key)
        if path.is_symlink():
            raise ValueError(f"Unexpected link in {root}: {path.relative_to(root)}")
        if path.is_file() and path.name not in skip:
            entries.append((path.relative_to(root).as_posix(), hash_file(path)))
    if not entries:
        raise ValueError(f"Empty fingerprint input: {root}")
    return hashlib.sha256(canonical_json(entries)).hexdigest()


def instruction_shingles(instruction: str) -> frozenset[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", instruction.lower())
    width = min(5, len(words))
    if width == 0:
        raise ValueError("Empty task instruction")
    return frozenset(tuple(words[i:i + width]) for i in range(len(words) - width + 1))


def rank(seed: int, split: str, task_id: str) -> str:
    return hashlib.sha256(f"{seed}:{split}:{task_id}".encode()).hexdigest()


def prepare(dataset: Path, settings: dict, output: Path) -> dict:
    revision = subprocess.check_output(
        ["git", "-C", str(dataset), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != settings["revision"]:
        raise ValueError(f"Dataset checkout is {revision}, expected {settings['revision']}")
    dirty = subprocess.check_output(
        ["git", "-C", str(dataset), "status", "--porcelain"], text=True
    ).strip()
    if dirty:
        raise ValueError("Dataset checkout differs from the pinned revision")
    with (dataset / "manifest.jsonl").open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate task IDs in source")
    train_codebases = {row["codebase"] for row in rows if row["split"] in TRAIN_SPLITS}
    test_codebases = {row["codebase"] for row in rows if row["split"] in TEST_SPLITS}
    if train_codebases & test_codebases:
        raise ValueError("Source train and test codebases overlap")

    candidates = []
    excluded = Counter()
    for row in rows:
        if row["language"] != "python" or row["instruction_language"] != "en":
            excluded["locale_or_language"] += 1
            continue
        if row["task_type"] not in TASK_TYPES or row["difficulty"] > 2:
            excluded["task_type_or_difficulty"] += 1
            continue
        task_id = row["id"]
        if not ID_PATTERN.fullmatch(task_id) or row["path"] != f"tasks/{task_id}":
            raise ValueError(f"Unexpected task path: {task_id}")
        task = dataset / row["path"]
        instruction = (task / "instruction.md").read_text(encoding="utf-8")
        record = {
            "id": task_id,
            "codebase": row["codebase"],
            "source_split": row["split"],
            "type": row["task_type"],
            "difficulty": row["difficulty"],
            "instruction_sha256": hash_file(task / "instruction.md"),
            "task_config_sha256": hash_file(task / "task.toml"),
            "environment_sha256": digest_tree(task / "environment"),
            "verifier_sha256": digest_tree(task / "tests"),
            "test_fingerprint": digest_tree(task / "tests", GENERIC_VERIFIER_FILES),
        }
        candidates.append((record, instruction_shingles(instruction)))

    selected: list[tuple[dict, frozenset, str]] = []
    seen_codebases: set[str] = set()
    for split, allowed in (("test", TEST_SPLITS), ("validation", TRAIN_SPLITS), ("train", TRAIN_SPLITS)):
        target = settings[f"{split}_target"]
        count = 0
        ranked = sorted(candidates, key=lambda item: rank(settings["seed"], split, item[0]["id"]))
        for record, shingles in ranked:
            if count == target:
                break
            if record["source_split"] not in allowed or record["codebase"] in seen_codebases:
                continue
            for previous, previous_shingles, other in selected:
                if other == split:
                    continue
                same_files = any(
                    record[key] == previous[key]
                    for key in ("environment_sha256", "test_fingerprint", "instruction_sha256")
                )
                similar = len(shingles & previous_shingles) / len(shingles | previous_shingles)
                if same_files or similar >= 0.8:
                    excluded[f"{split}_cross_split_similarity"] += 1
                    break
            else:
                selected.append((record, shingles, split))
                seen_codebases.add(record["codebase"])
                count += 1
        if count != target:
            raise ValueError(f"Could not reach {split} target: {count}/{target}")

    result = {
        "schema_version": 1,
        "source": settings["repository"],
        "revision": revision,
        "seed": settings["seed"],
        "source_count": len(rows),
        "eligible_count": len(candidates),
        "excluded": dict(excluded),
        "counts": dict(Counter(split for _, _, split in selected)),
        "tasks": [dict(record, split=split) for record, _, split in selected],
    }
    content = canonical_json(result)
    if output.exists() and output.read_bytes() != content:
        raise ValueError(f"Frozen manifest differs; choose a new output path: {output}")
    atomic_write(output, content)
    return result
