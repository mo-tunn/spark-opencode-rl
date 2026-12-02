# ADR 005. High-thinking repeat as an exploratory diagnostic

The first 30-task holdout and its failure traces have already been inspected. Repeating the same task IDs is therefore an exploratory diagnostic, not a fresh blind confirmation and not an independent benchmark estimate. The run may diagnose whether the prior runtime settings contributed to failures. It must not be presented as an unbiased confirmatory result.

Use the exact 30 frozen task IDs, base and checkpoint `train-20261202a/checkpoints/00003-00012`, paired task seeds, verifier, OpenCode 1.19.6, one L40S, and one attempt per arm. Base and LoRA receive identical settings. No weights, prompts, verifier, tools, or task data are changed.

The pinned Spark 1.7B template supports `enable_thinking` and `reasoning_effort` values `low` and `high`. Use thinking enabled with `high`, the closest supported setting to the requested medium-high range. The initial run used `enable_thinking=false` and `thinking=none`.

Set 4,096 output tokens per model call, 16,384 generated tokens per episode, 16,384 OpenCode input context, and a 20,480-token model sequence limit. Keep the common 180-second agent timeout. Record the high-thinking mode, budgets, generation totals, and calls that actually end at the generation limit. This is eight times the prior per-call ceiling; an actual length stop remains observable and will be reported.

The user attested 21.94 USD remained before run `eval-20261202c`. The Modal CLI showed 8.06729180 USD in posted project usage before launch. The run used a 7,200-second worker deadline and a 7,290-second hard timeout. Its launch used an 11 USD evaluation ceiling in code. The active AGENTS.md caps evaluation and export at 4 USD. The code and config now enforce the 4 USD ceiling.

The only primary comparison is paired base versus LoRA under this new common runtime. Report all 30 intended tasks, scored coverage, per-arm success, paired interval/test, timeout and verifier failures, token use, and count of per-call generation-limit stops. Compare descriptively with the earlier `none`/512 run; do not pool the two protocols.

## Interrupted run and next configuration

The Modal CLI stopped `eval-20261202c` after 934.58 seconds and the checksum inventory verified locally. Three pairs and one unpaired base attempt scored. Both policies passed two of the three pairs. The two models passed `expense-rules` after both failed under the earlier runtime. The base action in `blood-bank` reached 4,096 output tokens before completing its response. The LoRA episode reached the 180-second agent timeout. In `sparklines`, the base model passed after the separate title request reached 4,096 tokens. The OpenEnv capture call budget recorded zero stops in the seven scored episodes. See [partial report](../../reports/paired-high-partial/analysis.md).

The next configuration starts all 30 pairs from the beginning with Spark high thinking. Each arm has 8,192 tokens per call, 24,576 generated tokens per episode, 32,768 model context tokens, 20 action calls and 300 seconds of agent time. Disable OpenCode's built-in title agent via its native config. Return Spark thinking in the provider's reasoning field and parse tool calls from the answer after the thinking delimiter. Keep exact sampled tokens for the capture audit. The three-hour worker deadline may leave some pairs unstarted. Report any output, call budget or time stops and actual coverage. A cloud run is needed to verify this configuration end to end.

Posted evaluation spend is 3.88952747 USD, including 0.63444202 USD for the interrupted run. The remaining 0.11047253 USD falls below the launch's 0.25 USD fixed-cost allowance. The candidate's 10,890-second hard timeout plus 120 seconds of cleanup at 3.50 USD/hour and 0.25 USD fixed costs gives a bound of 10.95416667 USD. It needs an evaluation ceiling of 15 USD total when combined with posted spend. If approved, moving 11 USD from the finished training stage within the same 30 USD envelope gives pilot 3, training 9, evaluation/export 15 and reserve 3. The candidate remains gated by the current 4 USD ceiling.
