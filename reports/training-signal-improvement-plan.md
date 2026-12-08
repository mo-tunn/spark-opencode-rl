# Training-signal improvement plan

**As of:** 2026-12-03  
**Evidence cutoff:** independently verified checkpoint `train-20261203k/checkpoints/00016-00062`  
**Scope:** improve the share of native OpenCode rollouts that produce valid GRPO updates. This is not a new training run or a claim about evaluation gains.

## Finding

Yes, most scored episodes did not reach a policy-gradient update. The loss happens at two different stages, so a single fix will not solve it:

1. **Trace eligibility:** 222 of 308 attempts (72.1%) were scored and replay-valid. There were 86 rejects; 82 were replay-parity rejects. The raw verifier records show that 28 rejected attempts had reward 1, but their traces could not be used for training.
2. **Group informativeness:** Of 45 complete four-episode groups, 16 (35.6%) had mixed rewards and updated the adapter. The other 29 were tied and had zero relative advantages. Another 24 of 69 started groups did not complete.

Only 64 of the 222 scored episodes entered an update (28.8%); this is 20.8% of all attempts. The 16 updates used 46,731 effective action tokens. The pool-wide 51.4% pass rate does not describe the learning signal: GRPO compares four outcomes for the *same task and policy*, and tied groups supply no reward-relative gradient here because `beta=0`.

This supports a sample-efficiency problem in trace admission and task/group selection. It does not establish that the reward function or GRPO implementation is broken, that the model is too capable, or that solving this problem will yield a particular benchmark improvement.

## What relevant work does

The [Hugging Face harness-adapters-at-scale report](https://huggingface.co/blog/harness-adapters-at-scale) separates task validity from task difficulty. Their tasks first pass verifier controls; then their Qwen3.8-27B policy attempts each task four times, with eight attempts on a stratified subset. Out of 442 scored tasks, 151 were always solved, 120 never solved, and 171 were solved intermittently. They qualified the intermittent group for GRPO. The report also describes short training comparisons between unvalidated, validated, always/never-solved, and intermittently-solved task sets. This is a useful process precedent, not an effect-size prediction for Spark: the model, scale, task pool, hardware, and trainer differ.

The [DAPO recipe](https://arxiv.org/abs/2503.14476) uses dynamic group filtering. The [verl recipe](https://github.com/volcengine/verl/blob/main/docs/algo/dapo.md) and [SkyRL documentation](https://docs.skyrl.ai/docs/algorithms/dapo#dynamic-sampling) describe sampling more prompts/rollouts until the batch contains enough groups with nonzero reward variance, subject to a sampling limit. That can raise the fraction of *optimizer batches* containing a signal, but costs additional rollouts. DAPO's reported setup is large-scale mathematical reasoning; this is a design reference, not evidence that the same setting will improve a 1.7B OpenCode agent.

The [LFM3-1.7B OpenCode model card](https://huggingface.co/harness-hub/LFM3-1.7B-opencode) is a closer scale/harness reference: it reports eight rollouts per task and 400 optimizer steps, but uses a different model, tasks, serving stack, hardware and asynchronous trainer. Its scale is not directly convertible into Spark steps or a predicted gain.

## What our current sampler does

`src/spark_opencode_rl/adaptive_sampling.py` is a bounded, train-split-only reweighting scheme. It tracks whether each complete group was mixed or tied; it does not estimate the task's actual pass probability, and it does not resample until a mixed group appears. A task with a mixed history and an unseen task both have weight 1; tasks with tied history are downweighted to a floor. With sparse history this leaves most selection probability on unseen tasks. The recent launch history comprised 12 complete groups across 12 tasks, only three of which were mixed; 89.7% of initial selection mass went to tasks without history, while known mixed tasks got 7.1%.

The latest step-16 manifest confirms the target policy regime for the next qualification: Spark revision `0e60633b…`, 2,048 generated tokens per call, 8,192 per episode, four rollouts per GRPO group, thinking disabled, and real OpenCode. `reasoning_effort=high` does not enable Spark's thinking mode. Prior task outcomes from other checkpoints or the 512-token regime are useful for choosing calibration candidates, but should not be treated as permanent difficulty labels.

## Recommended next work, in order

### 1. Fix trace admission before scaling rollout volume

Use saved rejected traces and fixed model/checkpoint artifacts for an offline parity investigation. Compare captured behavior log-probabilities against the exact scoring path used by the GRPO loss, and stratify error by prompt length, action turn, batch size, attention/cache path and dtype. Keep the existing `MAE ≤ 0.03` and `max error ≤ 0.22` gates. Correct the generation/replay numerical path or fail closed; do not widen tolerances to improve acceptance statistics.

Record parity, missing-capture, timeout and verifier failures separately. Only valid, exact traces can contribute to training. The batch-16 inference profile is not cleared for training: two of 64 rows failed the unchanged replay gate, and native 16-way rollout training remains unmeasured.

### 2. Measure task difficulty on the training split under the intended policy

Use checkpoint 16 as the calibration baseline and keep OpenCode, token, timeout, thinking and reward settings fixed. The Kaggle T4 screen uses FP16 inference, so treat its outcomes as exploratory candidates for the BF16 training run. Select a stratified 12–20 task subset from the frozen **training split only**, using existing history only to nominate candidates. For each task, collect four independently seeded, complete episodes with independent verifier outcomes. If those outcomes are mixed or near a boundary, collect up to four more. A completed verifier-scored episode still informs task-difficulty statistics when its trace fails replay parity; record its reward and parity result separately. A timeout, infrastructure failure, missing verifier result or incomplete episode is censored from the reward estimate and gets its own reason. Only complete, parity-valid BF16 traces enter GRPO training. Keep tasks with repeated mixed outcomes in the core candidate pool; deprioritize repeated all-pass/all-fail tasks provisionally, and recheck them after meaningful policy changes.

Store the success count and valid-attempt count, not just a mixed/tied Boolean, alongside task family, task hash, checkpoint/policy hash, runtime hash, seed, completion and rejection reasons. This makes the estimate auditable and lets the sampler distinguish a 1/4 result from 3/4.

### 3. Make sampling history recent, bounded and policy-aware

Initialize from the latest verified training history, including the step-16 run, rather than only the earlier 12-group snapshot. Keep a nonzero exploration allocation for unseen/under-sampled training tasks and enforce diversity across task families. Favor tasks whose recent valid outcomes are plausibly mixed; decrease priority for confidently tied tasks. Recompute from recent history after policy changes instead of treating old pass rates as permanent labels.

After an uninformative but valid group, the DAPO-style option is to mark that group as scored-but-zero-signal and sample a different eligible training task, with a strict maximum number of extra groups per update window. Preserve the four independent episodes per task, one policy revision per group, and the update barrier. Bound this retry policy and measure its additional cost; never keep rolling out indefinitely to manufacture a mixed group.

### 4. Keep groups complete and account for every failed slot

Plan the worker budget around complete groups, reserve time for bounded replacement seeds after invalid traces, and do not stop collecting the remaining seeds merely because one attempt was rejected. Keep group size four and apply updates only after a complete group (or a set of complete groups) has been generated under the same policy. Persist explicit censor reasons for incomplete groups. Increase `groups_per_update` only after the selected L40S inference/batching path passes replay and end-to-end training-window gates; the width-16 profile currently does not.

### 5. Use sample-efficiency gates, then evaluate separately

Track at minimum: attempt acceptance rate and reasons; complete groups / groups started; mixed groups / complete groups; groups skipped for zero advantage; effective action tokens per update, GPU-hour and USD; task-family coverage; and current probability mass allocated to explored versus unexplored tasks. The existing proposed operational goals—at least 90% of attempts scored and at least 50% of complete groups mixed—are qualification targets, not proven optima.

Keep the held-out evaluation split out of calibration, sampling, reward design and checkpoint selection. A higher mixed-group rate means more optimizer-usable data; it does not by itself prove a higher pass@1. Measure model benefit only afterward with a fresh, matched evaluation protocol and enough tasks to resolve the intended effect.

## Immediate decision

Do not buy or start more GPU time just to repeat the old schedule. First finish the offline parity diagnosis and build a training-only difficulty calibration/sampler plan from the step-16 checkpoint. Then use a short, gated run to verify the acceptance and mixed-group rates before committing the larger training budget. Keep binary verifier reward and GRPO group size four for this qualification; arbitrary partial credit or larger groups would change the experiment and would not repair invalid traces.

## Where to run the next steps

The laptop was confirmed as an RTX 3050 Ti Laptop GPU with 4 GiB VRAM and 16 GiB system RAM. It is suitable for local JSONL analysis, train-only candidate selection, sampler development and CPU checks, but not for a reliable full-model screen. The pinned model has 1,724,405,248 parameters: FP16 weights alone are about 3.45 GB (3.21 GiB). A 16 GB T4 therefore looks plausible for batch-one FP16 inference, especially because the screen does not run backward/optimizer state; actual Spark load, long-context KV cache and peak VRAM still need a short smoke. FP16 results can discover likely easy/mixed/hard training candidates, but they do not prove identical BF16 rewards or replay parity.

Kaggle currently provides two T4 GPUs, not an L4. NVIDIA lists T4 at compute capability 7.5; native BF16 support starts with Ampere-class devices (compute capability 8.0+). A T4 therefore cannot establish the target BF16 behavior or replay parity. The two cards do not combine their memory, and this experiment's single-GPU gate means one T4 at a time; do not parallelize one qualification across both cards. A single-T4 FP16 exploratory screen could help nominate training-only candidates after confirming the device and passing an isolated OpenCode→inference→verifier→trace smoke. Its pass rates would be provisional candidate-prioritization evidence only, not target-regime task qualification or training data. The earlier Kaggle preflight is not proof of T4 execution: it requested `NvidiaL4X1`, remote metadata had `enable_gpu=false`, and the receipt had no GPU. The reported 26.03 GPU-hour quota is historical. WSL isolation passed locally, but the Kaggle-to-WSL round trip remains unverified.

Fast path: aggregate records and nominate training-only candidates locally. Then run a short single-T4 FP16 smoke that records actual GPU visibility, model load, context fit and peak VRAM. If it passes, screen 12 training tasks with four independent seeds each at the fixed 2,048-token call / 8,192-token episode budget and thinking disabled; add up to four seeds only for mixed or boundary tasks. Record verifier reward separately from trace parity and infrastructure outcome. This gives us a useful task map now; the next BF16 training run rechecks selected tasks online and uses only its own parity-valid traces for updates. The old 20–45-minute smoke and 3–8-hour calibration estimates assumed an L4 and do not apply; single-T4 throughput and wall time are still unmeasured. Keep calibration inputs on the training split only.

## Sources

- Hugging Face, [Introducing harness adapters: adapt your favorite model to your harness](https://huggingface.co/blog/harness-adapters-at-scale), 2026-11-20.
- DAPO, [An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476), 2025.
- verl, [DAPO recipe: dynamic sampling with group filtering](https://github.com/volcengine/verl/blob/main/docs/algo/dapo.md).
- SkyRL, [DAPO dynamic sampling documentation](https://docs.skyrl.ai/docs/algorithms/dapo#dynamic-sampling).
- Hugging Face model card, [LFM3-1.7B · Harbor · OpenCode (LoRA)](https://huggingface.co/harness-hub/LFM3-1.7B-opencode).
- NVIDIA, [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus) (T4 is 7.5; L4/L40S are 8.9).
- NVIDIA, [Ampere Architecture in Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) (Ampere Tensor Core datatype support includes BF16).
