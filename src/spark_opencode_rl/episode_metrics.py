"""Measured assistant tool calls from an OpenEnv capture, excluding tool schemas."""

from collections import Counter


def assistant_tool_counts(capture: dict) -> dict[str, int]:
    calls: Counter[str] = Counter()
    for turn in capture["turns"]:
        if turn["role"] != "agent" or turn["discarded"]:
            continue
        for call in turn["tool_calls"]:
            calls[call.get("name") or call.get("function", {}).get("name") or "unknown"] += 1
    return dict(sorted(calls.items()))
