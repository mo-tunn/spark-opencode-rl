# Five-task BF16 signal pilot

This pilot measures whether five training tasks nominated by the Kaggle FP16 screen produce useful loss on Modal. It starts a separate continuation run from the independently reloaded step-16 checkpoint and collects one group of four parity-valid episodes per task, with the existing replacement seed limit. Binary verifier rewards, OpenCode, the frozen rollout profile and replay thresholds match the qualified training path. The worker uses one L40S, four concurrent rollouts, serial HF inference and one group per optimizer window. Adaptive sampling is disabled so each selected task is scheduled once. [Pilot configuration](../configs/mixed-task-pilot.toml)

## Decision metrics

The comparison uses the three completed HF, efficient SDPA continuations `train-20261203h`, `train-20261203i` and `train-20261203k`. Their raw logs contain 75 attempts, 54 scored episodes, 27 positive rewards, 15 started groups, 10 complete groups, four mixed and updated groups, and 13,681 effective loss tokens in 7,478.27 worker seconds. That gives 50.0% positive reward among scored episodes, 40.0% mixed among complete groups, 26.7% updates per started group and 6,586 effective loss tokens per worker GPU hour.

Use actual optimizer updates and effective loss tokens per worker GPU hour as the primary pilot readouts. Report positive reward among scored episodes, attempt acceptance, and mixed outcomes per complete and per scheduled group alongside them. A four-success group supplies zero reward variance. As an exploratory decision rule, at least three contributing groups out of five with effective loss tokens per GPU hour above the historical level would justify looking for more candidates. Earlier policies and different rollout slot counts limit attribution. Five groups are insufficient for a reliable population estimate, and this pilot measures training signal rather than held-out performance.

## Launch status

The local preflight passed the existing native pilot, checkpoint reload, input hash, and replay proof gates. Modal CLI reported $29.47082856 in project usage and zero active project tasks at the preflight. The operator subsequently approved a launch attempt despite low credit and waived the balance and reserve checks for this pilot. The worker limit is 2,280 seconds, with a 2,370-second hard timeout. The $3.50/hour resource ceiling plus fixed cost and cleanup allowances bounds the run at $2.67, within the approved $2.70 cap. The workspace balance is unverified. [Local preflight receipt](../artifacts/train-20261204-mixed5-launch/local-preflight.json) · [Budget authorization record](../artifacts/train-20261204-mixed5-launch/budget-authorization.json)

Modal accepted `train-20261204-mixed5` and started it detached on one L40S. The remote receipt confirmed step 16, all 336 optimizer slots, RNG restoration and start at group 63. The scheduled task file contains exactly the five tasks named in the pilot configuration. A local archive watcher will collect and verify the sealed artifacts. [Launch manifest](../artifacts/train-20261204-mixed5-launch/launch.json) · [Remote resume receipt](../artifacts/train-20261204-mixed5-launch/live-resume_receipt.json)

## Results

The worker finished cleanly after 1,981.15 seconds and sixteenth-step weights advanced to step 19. Modal CLI showed zero tasks in both the runner and its sandbox app, with $1.25927426 posted for the runner and $0.20780848 for the sandbox. The fifth group had two valid rollouts when the remaining worker time could no longer fit another wave. The recorded stop reason was the execution budget. [Terminal state](../artifacts/train-20261204-mixed5-launch/final-worker-state.json) · [Groups](../artifacts/train-20261204-mixed5/groups.jsonl)

| Task | Valid BF16 rewards | Optimizer step | Effective loss tokens |
| --- | --- | ---: | ---: |
| Keep unmatched CSV rows | 1, 1, 1, 0 | 17 | 2,933 |
| Find flaky tests | 0, 1, 0, 1 | 18 | 3,809 |
| Free shipping threshold | 1, 1, 1, 1 | | 0 |
| Mortgage monthly payment | 0, 0, 0, 1 | 19 | 3,586 |
| Remove deprecated pickup text helper | 1, 1 (group incomplete) | | 0 |

| Measure | Prior three runs | This pilot |
| --- | ---: | ---: |
| Valid attempts | 54/75 (72%) | 18/25 (72%) |
| Positive reward among valid attempts | 27/54 (50%) | 12/18 (67%) |
| Mixed groups among complete groups | 4/10 (40%) | 3/4 (75%) |
| Updates per started group | 4/15 (27%) | 3/5 (60%) |
| Effective loss tokens per worker GPU hour | 6,586 | 18,767 |

The pilot met the exploratory decision rule with three contributing groups and about 2.85 times the historical token rate. Five of the seven rejected attempts failed replay parity. One timed out, and one lacked capture fields. The acceptance rate held steady, and complete groups showed more reward variation. Historical differences in policies and rollout concurrency limit causal attribution. Held-out performance remains unmeasured. The next search for more tasks can prioritize mixed FP16 groups and validate them against the BF16 gates.
