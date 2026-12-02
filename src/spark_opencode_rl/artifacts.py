from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .config import atomic_write, hash_file

CHECKSUMS = "checksums.sha256"


def checksum_inventory(root: Path) -> bytes:
    lines = []
    # Preserve the Linux manifest order on case-insensitive Windows paths.
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).parts):
        if path.is_symlink():
            raise ValueError(f"Unexpected link in artifact directory: {path}")
        if path.is_file() and path != root / CHECKSUMS:
            name = path.relative_to(root).as_posix()
            if "\n" in name or "\r" in name:
                raise ValueError("Unexpected newline in artifact path")
            lines.append(f"{hash_file(path)}  {name}\n")
    if not lines:
        raise ValueError(f"No artifacts in {root}")
    return "".join(lines).encode()


def create_checksums(root: Path) -> None:
    output = root / CHECKSUMS
    if output.exists():
        verify_checksums(root)
    else:
        atomic_write(output, checksum_inventory(root))


def verify_checksums(root: Path) -> None:
    if (root / CHECKSUMS).read_bytes() != checksum_inventory(root):
        raise ValueError(f"Artifact inventory or bytes changed in {root}")


def summarize_smoke(root: Path) -> dict:
    result_path = root / "result.json"
    controls_path = root / "controls.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    controls = json.loads(controls_path.read_text()) if controls_path.exists() else None
    events_path = root / "opencode.jsonl"
    events = ([json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()
               if line.strip()] if events_path.exists() else [])
    turns = [event for event in events if event.get("type") == "step_finish"]
    tool_uses = [event["part"] for event in events if event.get("type") == "tool_use"]
    tool_outcomes = Counter(f"{part['tool']}:{part['state']['status']}" for part in tool_uses)
    timestamps = [event["timestamp"] for event in events if "timestamp" in event]
    llm_log = root / "llama.log"
    llama = llm_log.read_text(encoding="utf-8") if llm_log.exists() else ""
    truncation = [int(value) for value in re.findall(r"truncated = (\d+)", llama)]
    prefill = re.findall(r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens", llama)
    return {
        "run_id": root.name, "artifact_kind": "local_native_gguf_wiring",
        "controls": controls, "result": result, "completed_native_turns": len(turns),
        "tool_calls": len(tool_uses), "tool_outcomes": dict(tool_outcomes),
        "event_span_seconds": (max(timestamps) - min(timestamps)) / 1000 if timestamps else None,
        "engine_prefill_calls": [
            {"uncached_tokens": int(tokens), "milliseconds": float(ms)} for ms, tokens in prefill
        ],
        "truncated_engine_releases": sum(value > 0 for value in truncation) if truncation else None,
        "event_sha256": hash_file(events_path) if events_path.exists() else None,
        "diff_sha256": hash_file(root / "agent.diff") if (root / "agent.diff").exists() else None,
    }
