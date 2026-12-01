# Telemetry schema

All committed reports distinguish schema version 1 local wiring evidence from paid BF16 training evidence. Unknown values are represented by JSON `null`. Rewards are binary for scored attempts.

| Record | Evidence | Values and interpretation |
|---|---|---|
| Smoke controls | `controls.json`, per-control verifier outputs | One reward each for untouched, oracle, and wrong control. A missing payload or `verifier_error` invalidates the result. |
| Native episode | `opencode.jsonl`, `result.json`, `agent.diff` | Native event records. `step_finish` counts agent step finishes. `tool_use` counts emitted tool events, grouped by tool and status. Agent event span is last minus first timestamp in seconds. |
| llama.cpp request | `llama.log` | Prefill time in milliseconds and uncached tokens as printed by llama.cpp. This is not the full input token count for cached requests. Release lines record prompt truncation. |
| BF16 numerical probe | `probe.json` when emitted | Exact sampled/tokenizer IDs, behavior log probabilities, exact teacher-forced replay and parity. This is a short probe, not a scored episode. Any adapter it emits belongs to the numerical probe. |
| Integrity | `checksums.sha256` | Sorted relative file paths and SHA-256 hashes, verified against current bytes. |

A future trained run requires additional manifest, gate, trace, episode, group, optimizer, hardware, and cost records. Each trace turn needs call ID, policy ID, exact IDs, aligned sampled log probabilities and loss mask. Group rewards and normalized advantages use four episodes from a single task and policy version. A policy version includes the optimizer step and adapter SHA-256. CUDA memory samples are separate from allocator peaks. No such training telemetry is available from this stage.
