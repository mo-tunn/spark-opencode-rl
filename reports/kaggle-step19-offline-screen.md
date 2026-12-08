# Kaggle step-19 offline task screen

Started 4 December 2026. This is an exploratory, train-split-only FP16 task qualification run using step 19 of the Spark adapter.

## Frozen inputs

- Model: XHToken/Spark-X2.6-1.7B, revision 0e60633b345b19ba9f56ed1fda197acd271e8546.
- Policy: 19:921929025265bb2d3efbd861121343c16e4495b515b0e80f958be6e90be5240e.
- Adapter file SHA-256: 3b7988fd227d2a1791c441812002bed2ec032902e5442751ce48e32b7a36c9d2.
- Split manifest SHA-256: af6a48f7c10c6ec8591730a2cddfa159d9fe106ed7a5e899ee785ebda29f1e73.
- Candidate set: 41 train tasks, four frozen seeds each (164 base episodes). Three previously incomplete groups are included.
- Runtime: OpenCode 1.19.6, 2,048 output tokens per call, 8,192 episode token cap, 12,288 model context, reasoning effort high, Spark thinking disabled. This preserves the screening configuration; reasoning_effort=high does not enable model thinking.
- Accelerator request: one Kaggle Tesla T4, with CUDA_VISIBLE_DEVICES=0 and an explicit runtime gate requiring exactly one visible T4. The other T4 is not used.
- Maximum runtime: Kaggle kernel limit 43,200 seconds; internal wall budget 42,600 seconds, with checkpointed receipts after every episode. The internal budget uses at most 11 h 50 min of one T4 session; any remaining account quota is not automatically consumed by this kernel.

## Isolation and measurement

The Spark FP16 policy and verifier run in the trusted Kaggle process. OpenCode runs inside an offline QEMU guest with no Kaggle input mounts, no network interface, and an unprivileged UID. Only its task instruction, initial source tree, and OpenCode configuration enter that guest. Candidate files return through a bounded console protocol and are checked for paths, file types, links, count, and size. Each hidden verifier runs in a separate, networkless QEMU guest after OpenCode has stopped. The private verifier dataset is not copied into the agent guest.

Each inference call records the policy identity, exact prompt and generated token IDs, sampled behavior log probabilities, tool names, token counts, and timing. This is exploratory FP16 screening only: replay parity and optimizer eligibility are unmeasured, no optimizer update is run, and these records are not training traces. Kaggle reward outcomes are binary hidden-verifier results; infrastructure failures are recorded as unscored.

The first task must produce four verifier-scored episodes with valid token/probability alignment. If it does not, the notebook stops before screening the rest of the tasks. After base groups finish, up to 24 additional rounds may sample tasks whose latest complete group was mixed, subject to the time limit. This adaptive extension uses only train-split rewards.

## Kaggle artifacts

- Worker A kernel: metekizilcik/spark-step19-offline-task-screen, private.
- Private task input: metekizilcik/spark-step19-offline-train-inputs.
- Private runtime/verifier input: metekizilcik/spark-step19-offline-screen-resources.
- Launch and hash manifest: [launch-manifest.json](../artifacts/kaggle-step19-offline-task-screen-launch/launch-manifest.json).
- Output path on Kaggle: /kaggle/working/spark-step19-offline-screen/.

At launch, Kaggle reported 23.31 GPU quota hours remaining. Worker A and worker B version 1 both loaded the exact private adapter file, then stopped before any task because the runtime gate compared an FP16-loaded adapter tensor hash directly with the BF16 source identity. Neither attempted or scored an episode, so these were infrastructure/configuration failures and provide no reward evidence. Their run states, empty summaries, and kernel logs are preserved under the launch artifact directory.

The fix validates the source tensor hash against the sealed step-19 identity, verifies loaded adapter values after runtime dtype conversion, and records a separate FP16 runtime policy identity. Both version-2 workers loaded the same FP16 policy. Worker A used the original frozen seeds and worker B used separate deterministic seeds. Each process exposed one Tesla T4.

## Version 2 results

Kaggle CLI reports `COMPLETE` for both kernels. The archived run states report `smoke_gate_failed` at 01:06:35 UTC for A and 01:10:47 UTC for B on 4 December 2026. Both workers attempted the same first task, `py-sensor-calibration--decimal-comma`, with four initial seeds and two replacements each. The other 40 tasks were never attempted.

| Worker | Attempts | Scored | Broken pipe | Invalid verifier receipt | OpenCode nonzero exit |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 6 | 0 | 3 | 1 | 2 |
| B | 6 | 0 | 2 | 4 | 0 |

The five invalid verifier receipts carry `verifier_error=1.0`. The runner preserves the numeric receipt but drops the verifier log tail on that branch, so the underlying exception is absent from the archived outputs. The broken pipes also lack a saved exception message. There are zero scored rewards and no new mixed tasks. At the 14:04 Istanbul check, Kaggle CLI reported 22.26 GPU hours remaining. These were FP16 screening jobs with zero optimizer updates.

Downloaded terminal artifacts: [worker A](../artifacts/kaggle-step19-offline-task-screen-launch/final-v2-a/spark-step19-offline-screen/summary.json) and [worker B](../artifacts/kaggle-step19-offline-task-screen-launch/final-v2-b/spark-step19-offline-screen-b/summary.json).

## Recovery using WSL and Kaggle inference

Both offline workers passed the FP16 model load and generated tokens. None of the five verifier-error receipts represents a measured task failure. Four of the five broken pipes occurred after 16 captured calls and one after 12, at 266–302 seconds of agent wall time. This is consistent with the guest exiting while an inference response was in flight; the missing transport diagnostic prevents confirming the exact cause. The two zero-call OpenCode exits also lack the guest stderr needed to diagnose their cause.

Use the prior WSL sandbox path for OpenCode and the separate verifier, with only step-19 inference on Kaggle. The Kaggle connection stays in the trusted Windows controller; WSL OpenCode receives only a loopback endpoint, its episode key and the task workspace. The WSL verifier checks passed on both initial tasks with rewards `0` for untouched, `1` for oracle, and `0` for wrong. [Control results](../artifacts/kaggle-step19-wsl-screen/verifier-preflight/results.json)

The recovery retains the 41 task IDs and 164 frozen seeds, original runtime caps and expected step-19 FP16 policy. It checks for a complete scored group among the first two tasks before opening the rest of the schedule and preserves individual receipts for resumption. It stops after four consecutive infrastructure failures. A CUDA OOM is caught within the notebook and abandoned allocations are cleared; the affected attempt remains unscored. Run `python scripts/start_kaggle_step19_wsl.py` with an active T4 Jupyter connection, then `python -u scripts/run_kaggle_step16_screen.py --step19 --smoke-then-remaining`. Check `artifacts/kaggle-step19-wsl-screen/interactive-screen-summary.json` for results.

## Task selection for the next training run

Approved 2026-12-04. During discovery, nominate a training task if the same policy produced both a verified success and a verified failure, even when fewer than four attempts scored. Also nominate tasks with a verified success and an agent timeout under the screening budget. Record long or token-heavy successful runs as cost evidence for prioritization. GPU OOM, transport errors, and verifier errors on their own do not qualify a task as uncertain.

Before building the next training schedule, recompute this shortlist from the final screen and preserve the reason for each nomination. At the 83-attempt snapshot, this rule nominated eight tasks: four complete mixed groups, three incomplete groups with both binary outcomes, and one task with success and timeout (SQL parameter ordering). These counts are provisional.

Qualify nominees using fresh online BF16 OpenCode rollouts. Each GRPO group requires four complete, independently seeded, valid episodes on the same policy revision. Binary verifier rewards and replay gates apply as usual. Screening timeouts remain unscored in the source records and serve as task selection evidence.
