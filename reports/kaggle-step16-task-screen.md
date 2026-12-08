# Spark step 16 on Kaggle T4

The private screening input contains 12 frozen training tasks with four independent seeds per task. The pinned model is Spark X2.6 1.7B revision `0e60633b345b19ba9f56ed1fda197acd271e8546` with the adapter from `train-20261203k/checkpoints/00016-00062`. The input contains task instructions and agent-visible source trees. Hidden verifier tests, oracle solutions, held-out tasks and credentials stay outside the notebook package. [Task and seed manifest](../artifacts/kaggle-training-task-screen-20261203/selection.json)

## Results

| Check | Result |
| --- | --- |
| Step-16 model and adapter load on one T4 | Passed twice in FP16. The model loaded in 25.18 and 26.00 seconds. |
| Short generation | 24 tokens after a 77-token prompt at 9.95 and 9.45 tokens/s. Peak PyTorch allocation was 3.23 GiB and reservation was 3.46 GiB. |
| Synthetic long context | All three prompt lengths reached 64 generated tokens on one T4. The 10,240-token case reserved 13.91 GiB of the 14.56 GiB device. The full completion budget and native OpenCode episode remain unmeasured. |
| OpenCode 1.19.6 inside Kaggle | The version command works in the notebook host environment. In a minimal chroot, the Bun runtime aborts even without the project seccomp filter. Copying selected startup files into the chroot repeated the abort. |
| PRoot trial | The trial with a broad procfs mapping started OpenCode but failed the isolation probe. The narrower variant both failed to start OpenCode and exposed the source adapter. |
| OpenCode and verifier in WSL | Synthetic preflight passed. OpenCode started in a sandbox with access to its task fixture and the loopback listener. The separate verifier kept the candidate read-only and had no network access. |
| Kaggle task screen | Four of 48 initial attempts scored through the split runner. The first training task had one success and three failures. |

Receipts for [T4 v2](../artifacts/kaggle-step16-t4-smoke/attempt-2-output/spark-step16-t4-smoke.json), [T4 v3](../artifacts/kaggle-step16-t4-smoke/attempt-3-output/spark-step16-t4-smoke.json), [chroot v10](../artifacts/kaggle-isolation-capability-probe-20261203/output-v10/chroot-capability-v7.json), [PRoot v14](../artifacts/kaggle-isolation-capability-probe-20261203/output-v14/chroot-capability-v7.json), [chroot v15 without mounted datasets](../artifacts/kaggle-isolation-capability-probe-20261203/output-v15/opencode-rootfs-probe.json) and [WSL](../artifacts/kaggle-training-task-screen-20261203/wsl-isolation-recheck.json).

| Synthetic input tokens | Prefill + 64 output tokens | Peak PyTorch allocated | Peak PyTorch reserved |
| ---: | ---: | ---: | ---: |
| 2,048 | 5.33 s | 3.67 GiB | 3.80 GiB |
| 8,192 | 8.03 s | 8.19 GiB | 10.19 GiB |
| 10,240 | 10.30 s | 10.76 GiB | 13.91 GiB |

The context probe used eager attention, batch size one, FP16 and the step-16 adapter. The 10,240-token case left 0.66 GiB between PyTorch reservation and reported device capacity, before accounting for allocations outside PyTorch. These cases time prefill and generation together. [Context probe receipt](../artifacts/kaggle-step16-t4-context-smoke/output-v1/spark-step16-t4-context-smoke.json)

At the short probe rate, generating 2,048 tokens in one turn would take about 3.4–3.6 minutes before OpenCode tool work and subsequent calls. The first native episodes below show how close the 240-second timeout can be even with fewer tokens spread across several calls.

## Historical candidates

The following tasks each had four scored, independent rollouts within the same group and policy version, with at least one success and one failure. These older attempts used 2,048 tokens per turn, 8,192 per episode and thinking disabled. Step numbers refer to the policy that generated the group. [Machine-readable evidence](../artifacts/kaggle-training-task-screen-20261203/prior-training-evidence.json)

| Task | Reward 1 | Policy step | Run and group |
| --- | ---: | ---: | --- |
| `py-flaky-tests--find-flaky` | 1/4 | 15 | `train-20261203k/g00062` |
| `py-race-pace--implement-riegel` | 2/4 | 11 | `train-20261202g/g00045` |
| `py-csv-join--keep-unmatched` | 2/4 | 10 | `train-20261202g/g00043` |
| `py-sensor-calibration--decimal-comma` | 2/4 | 9 | `train-20261202g/g00038` |
| `py-shop-tax--free-shipping` | 3/4 | 8 | `train-20261202e/g00029` |

## First native task on Kaggle and WSL

The user opened the private T4 notebook and provided the Jupyter connection locally. Once internet access was enabled, the notebook loaded the hash-verified checkpoint on GPU 0. Two local attempts stopped during OpenCode startup before their first model request. OpenCode was waiting for EOF on the controller pipe inherited as standard input. Giving the OpenCode subprocess a closed input fixed startup while preserving the controller pipe for model responses.

OpenCode 1.19.6 executed tool calls in the WSL sandbox. The frozen agent and verifier inputs were rehashed locally. The separate verifier scored all four seeds for `py-flaky-tests--find-flaky`.

| Seed | Reward | Wall time | Model calls | Generated tokens | Largest prompt |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 218922023 | 0 | 228.3 s | 16 | 1,856 | 9,714 |
| 3110529862 | 0 | 68.9 s | 8 | 356 | 6,895 |
| 1248559925 | 1 | 83.0 s | 9 | 461 | 7,161 |
| 3713099182 | 0 | 181.4 s | 15 | 1,282 | 10,548 |

The successful patch tracked passes and failures by test name and returned the intersection. In the first failure, the patch used a local variable before assignment. The second assumed each report had separate `test`, `pass` and `fail` fields. The last failed the verifier’s protected-file check. The longest prompt exceeded the 10,240 tokens advertised in OpenCode metadata and remained within the model engine’s 12,288-token cap. No sampled call in the four episodes reported a length stop. [Episode receipts, artifact hashes and settings](../artifacts/kaggle-training-task-screen-20261203/interactive-first-task-summary.json)

These four scores establish a mixed FP16 outcome on one training task. The run captured sampled IDs and log probabilities. It did not construct loss masks or measure replay parity. At the first task’s mean of 140.4 seconds per episode, the remaining 44 episodes would take about 1 hour 43 minutes in series. The estimate assumes similar episode lengths and an uninterrupted Kaggle connection.

## Remaining initial screen

The user authorized the remaining 44 frozen seeds on 3 December 2026. The local controller began the continuation at 23:51 Istanbul time and recorded the first new Kaggle inference call. It uses the loaded step-16 FP16 policy and fresh WSL agent and verifier sandboxes. All 12 frozen input bundles passed the local hash check. The controller updates the summary after each attempt, including attempts with no verifier score. Status and final outcomes are recorded in the [screen summary](../artifacts/kaggle-training-task-screen-20261203/interactive-screen-summary.json) and [controller log](../artifacts/kaggle-training-task-screen-20261203/remaining.stdout.log).

The first controller stopped on a generic Windows I/O error after the sixth distinct seed reached the 240-second episode deadline. A local reproduction returned errno 22 on both writing to and closing the exited child's input pipe. The resumed controller handles that pipe closure while retaining the timeout receipt and continues with the next seed. It also retries transient Kaggle network failures and requests that Windows keep the machine awake during the run. The 42 new seeds run first, followed by one retry of the timed-out seed. [Resume log](../artifacts/kaggle-training-task-screen-20261203/resume.stdout.log)
