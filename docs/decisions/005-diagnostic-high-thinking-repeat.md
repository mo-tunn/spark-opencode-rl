# ADR 005. High-thinking repeat as an exploratory diagnostic

The first 30-task holdout and its failure traces have already been inspected. Repeating the same task IDs is therefore an exploratory diagnostic, not a fresh blind confirmation and not an independent benchmark estimate. The run may diagnose whether the prior runtime settings contributed to failures. It must not be presented as an unbiased confirmatory result.

Use the exact 30 frozen task IDs, base and checkpoint `train-20261202a/checkpoints/00003-00012`, paired task seeds, verifier, OpenCode 1.19.6, one L40S, and one attempt per arm. Base and LoRA receive identical settings. No weights, prompts, verifier, tools, or task data are changed.

The pinned Spark 1.7B template supports `enable_thinking` and `reasoning_effort` values `low` and `high`. Use thinking enabled with `high`, the closest supported setting to the requested medium-high range. The initial run used `enable_thinking=false` and `thinking=none`.

Set 4,096 output tokens per model call, 16,384 generated tokens per episode, 16,384 OpenCode input context, and a 20,480-token model sequence limit. Keep the common 180-second agent timeout. Record the high-thinking mode, budgets, generation totals, and calls that actually end at the generation limit. This is eight times the prior per-call ceiling; an actual length stop remains observable and will be reported.

The user attested 21.94 USD remains. The Modal CLI confirms 8.06729180 USD in posted project usage but does not expose current available credit. Posted usage for the two prior evaluation workers and their sandboxes is 3.25508546 USD. Transfer 3 USD of unused training allocation to evaluation, keeping the 30 USD total envelope and 3 USD reserve: pilot 3, training 13, evaluation/export 11, reserve 3. Cap this run at 7,200 worker seconds and 7.62 USD conservative authorization. The remaining stage allocation and the 27 USD automatic ceiling are checked immediately before launch.

The only primary comparison is paired base versus LoRA under this new common runtime. Report all 30 intended tasks, scored coverage, per-arm success, paired interval/test, timeout and verifier failures, token use, and count of per-call generation-limit stops. Compare descriptively with the earlier `none`/512 run; do not pool the two protocols.
