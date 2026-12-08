# Decision 009: Keep the L40S width-16 path as the priority scale-up candidate

**Status:** Important candidate, not qualified for training  
**Date:** 2026-12-03

## Decision

Keep the prepared `l40s_cached` width-16 profile as the priority candidate for a future large-scale L40S run. The prepared configuration is `scaled-16-cached-16`: GRPO group size 4, 16 physical rollout slots, four GRPO groups per optimizer window, and maximum inference batch 16. Preserve its current profile gates and use the step-16 profile evidence when planning the next qualification.

This is a priority for the **next test**, not permission to train with width 16. Only inference batching at width 16 was exercised. Native rollout concurrency 16 and four groups per update remain unmeasured. The tested inference profile failed replay on 2 of 64 rows, so it is not currently valid for an optimizer run.

## Evidence

On the reloaded step-16 checkpoint, the partial 32-token inference profile measured 82.60 output tok/s across its four width-16 prompt cases (84.87 tok/s on the three cases matched with HF serial and width 4), 86.88% sample-weighted GPU utilization, and 33.99 GiB peak NVML VRAM (75.55% of the device). Peak PyTorch allocation was 61.06%. It demonstrated that dense cached microbatching can use the L40S more heavily in a short inference microbenchmark than the prior serial path.

Two width-16 rows exceeded unchanged replay limits (MAE 0.032515 / max 0.239446 and MAE 0.058935 / max 0.426295). The run timed out before the remaining width-4/HF measurements and final gate. It does not prove an 80% average for a 600-second native training workload, 80% VRAM allocation, or increased effective training tokens per dollar.

## Required before a future training launch

1. Complete a checkpoint- and source-bound profile with every generated row passing the unchanged replay gates; also complete width 4 and HF comparison cases.
2. Pass token ID, logprob, action-mask, tool parsing, policy-identity, and replay correctness checks for the batch path.
3. Start native training only at a width that passed the inference gate. Measure a 600-second workload with OpenCode rollouts, verifier, replay, and backward phases; preserve one-policy-per-group and update barriers.
4. Record effective loss tokens per GPU-hour and per USD. GPU utilization or VRAM fill alone is not a go/no-go measure.

Evidence: [`reports/l40s-batch-profile-step16.md`](../../reports/l40s-batch-profile-step16.md), its raw files and checksum inventory in `artifacts/inference-profile-20261203-step16b/`, and `configs/concurrency-profiles.toml`.

