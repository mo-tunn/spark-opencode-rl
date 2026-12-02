# Telemetry schema

All committed reports distinguish schema version 1 local wiring evidence from paid BF16 training evidence. Unknown values are represented by JSON `null`. Rewards are binary for scored attempts.

| Record | Evidence | Values and interpretation |
|---|---|---|
| Smoke controls | `controls.json`, per-control verifier outputs | One reward each for untouched, oracle, and wrong control. A missing payload or `verifier_error` invalidates the result. |
| Native episode | `opencode.jsonl`, `result.json`, `agent.diff` | Native event records. `step_finish` counts agent step finishes. `tool_use` counts emitted tool events, grouped by tool and status. Agent event span is last minus first timestamp in seconds. |
| llama.cpp request | `llama.log` | Prefill time in milliseconds and uncached tokens as printed by llama.cpp. This is not the full input token count for cached requests. Release lines record prompt truncation. |
| BF16 numerical probe | `probe.json` when emitted | Exact sampled/tokenizer IDs, behavior log probabilities, exact teacher-forced replay and parity. This is a short probe, not a scored episode. Any adapter it emits belongs to the numerical probe. |
| Integrity | `checksums.sha256` | Sorted relative file paths and SHA-256 hashes, verified against current bytes. |

Modal runs also store an immutable launch manifest, heartbeat and final state, individual episode attempts, complete or rejected groups, and compressed captured model calls. Each trace turn contains the engine IDs, sampled log probabilities and mask. The policy version is the optimizer step and adapter SHA-256. An incomplete group never contributes an optimizer step. NVML snapshots store utilization, used and total VRAM, temperature and power separately from the allocator's observed peak. The final state records a conservative composite resource cost estimate.

OpenEnv's `n_tools` is the count of declared tool schemas in a request. For pilot and main training reports use the count of emitted calls recovered from `tool_calls` on retained agent turns in the sealed capture. A proposed call does not establish successful execution. The paired reporting script computes the same call count from the raw trace, and marks invalid-call rate missing where execution status was unavailable.

The evaluation broker also summarizes Harbor's downloaded `agent/opencode.txt` when available. It counts each native `tool_use` call ID once using its last recorded status, and retains only aggregate counts and total native tool time in milliseconds. The reported tool error rate uses native `error / (completed + error)` over tasks where both arms have native status telemetry. Tool errors can represent invalid inputs or downstream execution errors. The invalid-call rate remains unmeasured without a reliable way to distinguish them.

`report-runs.py` counts episode attempts separately from distinct episode IDs. A retry is a recorded attempt index greater than zero. Rejection categories come from the recorded failure messages. `seconds_since_first_attempt` uses UTC attempt timestamps, so it excludes work before the first recorded attempt. The rolling success fraction includes up to eight scored episodes. Group reward variance uses the sample denominator and is absent for an incomplete group. `nvml_sample_pair_energy_wh` is a trapezoidal estimate for adjacent valid GPU power samples no more than 30 seconds apart; `nvml_integrated_seconds` identifies its coverage. The estimate excludes gaps, prestart time, CPU, RAM and sandbox consumption. Neither energy nor costs are extrapolated from missing telemetry.
