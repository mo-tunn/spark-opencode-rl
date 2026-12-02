"""Measured assistant tool calls from an OpenEnv capture, excluding tool schemas."""

import json
import math
from collections import Counter
from pathlib import Path


def assistant_tool_counts(capture: dict) -> dict[str, int]:
    calls: Counter[str] = Counter()
    for turn in capture["turns"]:
        if turn["role"] != "agent" or turn["discarded"]:
            continue
        for call in turn["tool_calls"]:
            calls[call.get("name") or call.get("function", {}).get("name") or "unknown"] += 1
    return dict(sorted(calls.items()))


def native_tool_status(path: Path) -> dict | None:
    """Summarize terminal OpenCode events without retaining IDs, arguments or output."""
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 8 * 1024 * 1024:
        return None
    calls: dict[str, dict] = {}
    saw_step = False
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            saw_step |= event.get("type") == "step_finish"
            if event.get("type") != "tool_use":
                continue
            part = event.get("part")
            if not isinstance(part, dict) or part.get("type") != "tool":
                continue
            call_id = part.get("callID", part.get("id"))
            state = part.get("state")
            if isinstance(call_id, str) and call_id and isinstance(state, dict):
                calls[call_id] = state
    if not saw_step and not calls:
        return None
    counts: Counter[str] = Counter()
    durations = []
    for state in calls.values():
        status = state.get("status")
        counts[status if status in ("completed", "error") else "without_terminal_status"] += 1
        time = state.get("time")
        if isinstance(time, dict):
            start, end = time.get("start"), time.get("end")
            if type(start) in (int, float) and type(end) in (int, float) and 0 <= start <= end <= 10**15:
                durations.append(end - start)
    return {"observed": len(calls), "completed": counts["completed"], "error": counts["error"],
            "without_terminal_status": counts["without_terminal_status"],
            "timed_calls": len(durations), "sum_duration_ms": math.fsum(durations) if durations else None}
