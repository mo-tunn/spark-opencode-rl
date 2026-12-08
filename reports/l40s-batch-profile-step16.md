# L40S cached inference batch profile — step 16

**Date:** 2026-12-03 (Europe/Istanbul)  
**Run:** `inference-profile-20261203-step16b`  
**Checkpoint:** `train-20261203k/checkpoints/00016-00062`  
**GPU:** NVIDIA L40S  
**Status:** Partial profile; app stopped and no active containers remain.

## Purpose and fixed gates

This capped profile exercised the repository's cached dense microbatch decoder at widths 4 and 16, using the independently reloaded step-16 adapter and the pinned Spark base revision `0e60633b345b19ba9f56ed1fda197acd271e8546`. It generated at most 32 tokens per row over identical, long-identical, nearby, and uneven prompt sets. Replay acceptance limits remained unchanged at MAE `<= 0.03` and maximum absolute error `<= 0.22`.

The profile is inference-only. It does not run native OpenCode rollouts, verifier work, or an optimizer update, and its throughput must not be interpreted as end-to-end training throughput.

## Measurements

The complete matched subset consists of the first three prompt cases (48 rows per configuration). The `uneven` case completed only for cached width 16 before the profile subprocess reached its 285-second timeout.

| Configuration | Cases | Output tok/s | Mean GPU utilization | Peak used VRAM | Replay rejects |
| --- | ---: | ---: | ---: | ---: | ---: |
| HF serial | 3/4 | 16.41 | 63.20% | 8.04 GiB | 1/48 |
| Cached batch 4 | 3/4 | 49.59 | 78.72% | 12.46 GiB | 2/48 |
| Cached batch 16 | 4/4 | 82.60 | 86.88% | 33.99 GiB (75.55% of device) | 2/64 |

For the matched first three cases, cached batch 16 reached `84.87 tok/s`: `1.71x` cached batch 4 and `5.17x` HF serial. These are short 32-token inference microbenchmarks. Across all four cases, batch 16 measured `82.60 tok/s` over 2,048 output tokens and 24.79 seconds of measured profile work.

Batch-16 device telemetry had 26 NVML samples: weighted mean GPU utilization `86.88%`, peak `100%`; mean/peak used VRAM `26.02/33.99 GiB`; mean/peak power `290.14/342.83 W`. Peak PyTorch allocated VRAM was `61.06%` of device capacity. The profile reached the nominal 80% GPU-utilization figure during inference, but it is too short and does not include the rollout/tool/verifier/backward mix required by the 600-second native-training target. The separate 80% VRAM target was not reached.

The prefill length guards split two requested width-16 cases into physical groups: `long-identical` as `[10, 6]` and `uneven` as `[4, 4, 8]`. The other two cases used `[16]`.

## Replay gate and decision

Cached batch 16 produced 64 captured rows. Two exceeded the fixed replay thresholds:

| Prompt case / row | MAE | Maximum error | Result |
| --- | ---: | ---: | --- |
| `long-identical` / 14 | 0.032515 | 0.239446 | Reject |
| `uneven` / 0 | 0.058935 | 0.426295 | Reject |

The other 62 rows passed. Since every row must pass, batch 16 is **not qualified for training**. The final width gate did not run because the profile timed out before cached batch 4 and HF serial completed the `uneven` case. The timeout therefore leaves the full width comparison and final profile qualification incomplete. No tolerance was changed and neither failed trace was accepted.

## Modal closure and spend evidence

The final app, `ap-o8ajYLbm9R4VRnnRnl4rsR`, stopped at `2026-12-03 17:43:45+03:00`; Modal CLI reported zero tasks and an empty container list. A final Modal CLI inventory showed the other Spark inference-profile and `train-20261203k` apps stopped with zero tasks as well.

The launch manifest reserved a conservative `$0.67` for this attempt against the user's earlier `$0.96` balance report, subtracting the posted `$0.23413009` training use and holding `$0.05586991` for unposted failed-profile usage. Modal's workspace billing snapshot showed no posted hourly row for this profile app and did not expose live credit. Therefore the exact cost of this profile and the remaining account balance are **unmeasured**; the workspace-level metered total is not an app-level charge.

## Reproducibility and evidence

The exact app/run IDs, checkpoint and adapter hashes, source hashes, timeout, credit-cap basis, billing snapshots, raw partial measurements, and closure state are recorded under [`artifacts/inference-profile-20261203-step16b/`](../artifacts/inference-profile-20261203-step16b/). The checkpoint's optimizer lineage and independent-process reload proof is `checkpoint-proof.json`. The artifact-file SHA-256 inventory is `SHA256SUMS.txt` in that directory. `launch.json` records the final profile as partial and unqualified.

