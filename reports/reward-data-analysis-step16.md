# Reward-eligible training data review through step 16

**As of:** 2026-12-03  
**Latest checkpoint:** `train-20261203k/checkpoints/00016-00062`  
**Scope:** Main online OpenCode/GRPO training lineage through `train-20261203k`; excludes pilots, paid inference profiles, and evaluation runs.

## Finding

Yes. A large share of the observed training data did not reach a policy-gradient update. The useful distinction is between (a) attempts the verifier could score, (b) complete same-task groups with reward variation, and (c) valid action tokens that actually entered loss. The model was not simply producing no reward, and GRPO did update when a complete mixed-reward group arrived. Data qualification and group-level task difficulty are the main measured bottlenecks.

## Counts through the verified step-16 checkpoint

The prior audit counted 304 attempts through `train-20261203j`. The finalized step-16 run adds four fully scored episodes and one mixed group update.

| Measure | Through step 16 | Interpretation |
| --- | ---: | --- |
| Recorded episode attempts | 308 | Multiple continuation runs and historical policies/configurations |
| Scored, replay-valid episodes | 222 (72.1%) | 114 reward 1; 108 reward 0 |
| Rejected attempts | 86 (27.9%) | 82 replay-parity rejects; 4 other capture/timeout rejects |
| Parity rejects / all attempts | 82 / 308 (26.6%) | The largest avoidable loss before training |
| Started GRPO groups | 69 | At least one episode was recorded |
| Complete groups | 45 | Four valid same-task episodes under one policy |
| Mixed-reward complete groups | 16 (35.6%) | These supplied nonzero relative advantages and updates |
| Tied complete groups | 29 (64.4%) | 14 all-zero, 15 all-one; no relative reward signal |
| Incomplete groups | 24 / 69 (34.8%) | No group update was possible |
| Optimizer updates | 16 | One for each mixed group in this lineage |
| Effective action tokens in updates | 46,731 | About 2,921 per update on average |

The 86 rejected attempts are not all model failures. Sealed records show a verifier reward of 1 on 28 rejected attempts; those apparent successes were excluded because their training traces were invalid. They represent 9.1% of all attempts and 32.6% of rejected attempts. The reward was retained as diagnostic evidence, not admitted to the optimizer.

## What “did not contribute to loss” means here

The experiment uses binary reward, group size 4, and `beta = 0`. `WindowGRPO` explicitly skips groups whose normalized advantages are all zero. Consequently, tied groups do not contribute policy-gradient loss in this setup. Incomplete groups and rejected traces also do not update the model.

Of the 222 scored episodes, 64 belonged to the 16 mixed complete groups and entered the optimizer: **28.8% of scored episodes**, or **20.8% of all 308 attempts**. The remaining 158 scored episodes (71.2%) split into 116 in tied groups and 42 in incomplete groups. Thus the statement that “most scored episodes did not contribute to loss” is supported by the current records. It does not mean that 71.2% of tokens in completed optimizer batches were masked out; it is an episode/group accounting measure.

The pool-wide pass rate was 114/222 = 51.4%, but that aggregate hides within-task outcomes. In the 45 complete groups, 29 were all-pass or all-fail. Overall success rate alone therefore does not measure GRPO signal quality: the algorithm needs reward differences among the four rollouts for the same task and policy.

## The latest update is real, but not evidence of improvement

Group `g00062`, task `py-flaky-tests--find-flaky`, produced rewards `[0, 0, 1, 0]` from four independent, replay-valid OpenCode episodes. It contributed 3,354 effective action tokens, recorded gradient norm `0.204945`, and changed the adapter hash from `5ad98c…` to `4d451c…`. The checkpoint was independently reloaded. This proves a valid update happened; there is no post-update held-out result establishing that this update improved task completion.

The step-16 training manifest records a 2,048-token turn limit, 8,192-token episode limit, GRPO group size 4, four rollout slots, one group per update, serial HF inference, `enable_thinking=false`, and `reasoning_effort=high`. In this setup, `reasoning_effort=high` did **not** turn Spark thinking on. Difficulty calibration for a future run must use the exact runtime policy that future run will use; changing thinking or token budgets changes which tasks count as borderline.

## Diagnosed causes

1. **Replay parity removes valid-looking successes.** The 82 parity rejects are 95.3% of all rejects. The 0.03 MAE / 0.22 maximum-error gates were correctly left fixed, but their execution-path mismatch currently discards a material share of rollouts, including the 28 verifier-pass cases described above.
2. **The 50-task training pool was not calibrated for mixed outcomes under a frozen policy.** Historical task qualification checked whether the verifier distinguished oracle, untouched, and wrong solutions; it did not measure how often this Spark policy solves each task. Global pass rate is roughly balanced while nearly two thirds of complete groups are tied.
3. **The adaptive sampler started with sparse, stale history.** The three recent runs initialized from 12 old complete groups across 12 tasks: nine tasks had only tied outcomes and three had mixed history. The remaining 38 tasks had 89.7% of initial selection probability; known mixed tasks had 7.1%. The newest training outcomes were not automatically carried into later continuations.
4. **Many groups never completed.** 24 of 69 started groups lacked four valid episodes. Wall-clock limits and early group closure convert scored partial groups into no update.

These observations point to weak sample efficiency before and at group construction. They do not show that the model is too capable to learn, or that the GRPO loss is broken. When a mixed group is delivered, all 16 mixed groups in the history produced a real optimizer update.

## Existing training-task examples

These are useful candidates for a fresh train-only calibration, not permanent difficulty labels. Their observations come from different checkpoints and run settings.

| Training task | Existing valid outcomes | Data-quality note |
| --- | ---: | --- |
| `py-flaky-tests--find-flaky` | 1/4 pass at step 16 | Fresh, current-policy mixed group; produced 3,354 effective loss tokens |
| `py-sensor-calibration--decimal-comma` | 2/4 pass | Borderline in an earlier continuation |
| `py-race-pace--implement-riegel` | 2/4 pass | Borderline in an earlier continuation |
| `py-csv-join--keep-unmatched` | 2/4 pass among four valid; two rejects | Candidate only after trace reliability is resolved |
| `py-timesheet-pay--raise-overtime-threshold` | 9/9 pass | Too easy for the observed policies; recheck after meaningful policy change |
| `py-sitemap--lastmod` | 0/7 pass; five more rejected | Do not call this reliably hard while many attempts fail trace qualification |

The step-16 task is the strongest immediate example: it generated four valid completions at one policy version and split 1–3, exactly the kind of group the current binary GRPO objective can use. It is one task observation, not proof that the task will remain mixed after training.

## Training-only task calibration for the next run

- Before large-scale training, freeze the starting checkpoint, OpenCode/runtime settings, token budgets, and a calibration seed list. Use only the qualified **training split**; do not inspect evaluation tasks for selection.
- Screen a diverse 12–20 training-task subset with four independently seeded episodes per task. Count only complete, replay-valid episodes for difficulty labels. For tasks near the mixed range, add seeds to reach eight valid episodes.
- Put tasks with repeatable mixed outcomes (initially 1/4–3/4 or 2/8–6/8 valid rewards) in the core update pool. Keep an exploration/recheck allocation for unobserved tasks. Treat repeated 0/4 and 4/4 as low-signal for the current policy, not permanent labels.
- Keep parity/capture failure rate separate from task difficulty. A task with unstable capture or replay is a systems-quality issue until it supplies enough valid episodes.
- Persist per-task valid counts, reward history, policy/checkpoint, runtime configuration, source/task hash, and sample probability across continuations. Recalibrate after meaningful policy changes; do not let old outcomes become fixed task labels.
- Measure acceptance rate, complete-group rate, mixed-group fraction, updates, effective action tokens per GPU-hour and per USD. A reasonable initial operational target is at least 90% of attempts scored and at least half of complete groups mixed; these are proposed gates, not proven optima.

The detailed historical per-run breakdown and verifier controls remain in [`training-signal-audit.md`](training-signal-audit.md). This report adds the finalized step-16 delta and supersedes the earlier aggregate counts for current status.
