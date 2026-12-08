# L40S utilization check: `train-20261203k`

## Measurement

The run resumed verified checkpoint `train-20261203i/checkpoints/00015-00059` and used one NVIDIA L40S, BF16 LoRA, the real OpenCode harness, four concurrent rollout slots, GRPO group size four, and HF serial inference (`max_batch_size=1`). The newer cached batching path was not enabled because it still requires a fresh checkpoint-bound profile.

NVML collected 32 hardware samples over 294.7 seconds. The first model-load samples are excluded from the post-load estimate (`elapsed_seconds >= 20`): 29 samples spanning 257.1 seconds.

| Metric | Measurement |
| --- | ---: |
| Mean GPU utilization, entire run | 58.5% |
| Mean GPU utilization, post-load window | 64.6% |
| Peak GPU utilization | 100% |
| Zero-utilization samples after load | 3 / 29 |
| Mean / peak VRAM after load | 9.94 / 12.20 GiB |
| Peak NVML VRAM as share of 45 GiB | 27.1% |
| Peak PyTorch allocation | 6.95 GiB (15.4% of 45 GiB) |
| Mean / peak GPU power after load | 227.0 / 346.1 W |
| Mean / peak CPU utilization | 27.2 / 67.3% |
| Mean / peak system RAM | 6.38 / 7.49 GiB of 16 GiB |
| Model calls / maximum inference batch | 44 / 1 |
| Generated output tokens / aggregate decode rate | 3,425 / 24.36 tokens/s |
| Mean inference queue wait per scored episode | 68.76 s |

The post-load utilization sample is **15.4 percentage points below** the 80% compute target. It is shorter than the defined 600-second measurement window, so it is a provisional native-run result, not a full-window target assessment. The VRAM peak was 27.1% of device capacity by NVML (15.4% by PyTorch allocated bytes); free VRAM did not itself limit this batch-1 run.

## Training and shutdown

Group `g00062` scored all four episodes with rewards `[0, 0, 1, 0]`, producing one non-zero-advantage optimizer update. Step 16 used 3,354 effective loss tokens; group metrics report 43,456 effective loss tokens per GPU-hour and 12,416 per USD at the configured conservative cost bound. The checkpoint is `train-20261203k/checkpoints/00016-00062` with adapter SHA-256 `4d451c3600479ce1bf3b23a7d7e671830ac7577d67340c62e92de57a242ebb94`. A fresh-process reload verified adapter, optimizer, and RNG lineage.

The worker ended successfully after 294.7 seconds, before the 565-second worker cap. It refused to begin group 63 because a complete rollout wave could not fit in the remaining budget. Modal posted $0.21037168 for the runner and $0.02375841 for its sandbox ($0.23413009 total); the worker's conservative resource upper bound was $0.28653052. Both Modal apps were stopped and verified at zero containers. The sealed artifact inventory SHA-256 is `ba8233e9538f01982922e210d60cf146b022344a988de4debbb3abdea27ee9e`.

## Limits

This run measures the current native concurrency path with **HF serial inference**, not the new cached microbatch path. Its 64.6% post-load average cannot qualify cached widths 2, 4, 8, or 16, nor can it establish the full 600-second average. The earlier `train-20261203j` result (46.8% over its shorter window) is not a controlled comparison: that run used cached inference with physical batch-2 requests. A source-bound cached profile plus a full native window needs more budget than the user-reported $0.96 available at launch.

Evidence: `artifacts/train-20261203k/`, `artifacts/train-20261203k-launch/`, and the Modal CLI app and billing records for `ap-RSlguR9TeoLubVMBffhRp6` / `ap-7CEfzn7pEAIUwJ4YhtGJwa`.
