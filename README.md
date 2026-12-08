# Spark X2.6 1.7B in native OpenCode — online GRPO feasibility study

This repository is the full working record of an experiment that trains a small
open coding model **inside the real OpenCode CLI tool loop** with online GRPO
and PEFT LoRA, then measures the trained adapter against the frozen base policy
on held-out tasks.

Everything here was produced on a single GPU at a time: one Modal L40S for BF16
training and evaluation, plus exploratory FP16 screening on Colab/Kaggle T4.
The harness owns the tool loop; the model only chooses tool calls.

**Headline result: the training pipeline works end to end, but no reliable
improvement in task completion was measured.** The primary paired evaluation
finished 8/30 for both base and LoRA (0.0 pp, 95% CI −13.3 to +13.3,
McNemar p = 1.0). Every later evaluation agrees: differences are within noise.
The experiment is reported as **INCONCLUSIVE**, not as a win.

---

## Türkçe özet

Spark X2.6 1.7B modeli, resmi OpenCode CLI'nin araç döngüsü içinde çevrimiçi
GRPO + LoRA ile eğitildi. Eğitim hattı uçtan uca çalışıyor: gerçek OpenCode
bölümleri, bağımsız doğrulayıcı ödülü, token/log-olasılık yakalama, parite
kapısı, optimizer adımı ve ayrı süreçte checkpoint doğrulama. 64 optimizer adımı
atıldı. Buna karşın dondurulmuş 30 test görevinde taban model de eğitilmiş
adaptör de 8/30 çözdü; eşli fark 0 yüzde puan. Q4/llama.cpp ve FP16/T4
tekrarlarında da farklar güven aralığı içinde kaldı. Yani **eğitim mühendisliği
kanıtlandı, görev başarısında ölçülebilir bir iyileşme kanıtlanamadı.**
Ayrıntılı Türkçe makale: [`reports/article.md`](reports/article.md).

---

## Research question

Does an RL update on the post-trained Spark policy make it complete more
software tasks on the first attempt, when success is decided by an independent
test suite rather than by the model's own claim or by a tool exit code?

The measurement is the paired success-rate difference between the frozen base
policy and a reloaded LoRA adapter on the same tasks, seeds, prompts and runtime.

## What was built

- **Native harness.** Official OpenCode `v1.19.6` owns prompt construction, tool
  choice and the tool loop. No re-implementation of the agent.
- **Exact capture.** The provider/broker records observed token IDs, sampled
  behavior log-probabilities, action masks, and a policy ID stamped onto every
  engine response. No decode→retokenize approximation anywhere.
- **Independent verifier.** Hidden tests run in a separate sandbox after the
  agent exits; the reward is the upstream binary result. Agent commands and
  patches are treated as untrusted input.
- **Replay parity gate.** Each captured turn is teacher-forced re-scored through
  the same loss path. A trace is accepted only if `MAE ≤ 0.03` and
  `max_error ≤ 0.22`; otherwise it is **rejected, never approximated**.
- **Synchronous GRPO adapter.** Four independently seeded episodes per task and
  policy revision, group-relative advantages, stock TRL loss on per-turn rows
  weighted so that a longer episode does not get more weight.
- **PEFT LoRA.** rank 16, alpha 32, dropout 0, 16,748,032 trainable parameters,
  frozen BF16 base weights.
- **Isolation and lifecycle.** Bubblewrap/WSL for local runs, Harbor + Modal
  sandboxes on the GPU host, allowlisted TLS for the model endpoint, sealed
  artifact inventories and independent checkpoint reloads.

See [`docs/architecture.md`](docs/architecture.md) and
[`docs/experiment_protocol.md`](docs/experiment_protocol.md).

## Results

### 1. Primary paired evaluation — BF16, 30 frozen test tasks

One attempt per task and arm, identical seeds and initial prompts, 512 output
tokens per model call, thinking disabled.

| Metric | Base | RL LoRA (step 3) |
| --- | ---: | ---: |
| Passed tasks | 8/30 (26.7%) | 8/30 (26.7%) |
| Both passed / both failed | 6 / 20 | — |
| Base-only / LoRA-only wins | 2 / 2 | — |
| Paired difference | **0.0 pp** | 95% CI [−13.3, +13.3], McNemar p = 1.0 |

The 512-token cap was reached in 21 of 44 failed episodes and in none of the 16
passing episodes, so the ceiling — not the policy — explains much of the failure
mass. Full report: [`reports/evaluation_report.md`](reports/evaluation_report.md).

### 2. Q4 llama.cpp evaluation — 32K context, 300 s agent limit

Later checkpoints were converted to F32 LoRA GGUF and evaluated on the same 30
frozen test tasks with the pinned Q4_K_M base, four parallel L40S slots and one
attempt per task/arm.

| Run | Thinking | Jointly scored | Base | Adapter | Paired difference |
| --- | --- | ---: | ---: | ---: | --- |
| Step 41 | high | 28 | 19 | 17 | −7.1 pp, CI [−25.0, +10.7], p = 0.73 |
| Step 41 | off | 30 | 15 | 15 | 0.0 pp, CI [−16.7, +16.7], p = 1.0 |
| Step 19 | off | 27 | 11 | 10 | −3.7 pp, CI [−18.5, +11.1], p = 1.0 |
| Step 64 | off | 28 | 15 (historical) | 13 | −7.1 pp, CI [−25.0, +14.3] |

High thinking raised both arms (base 15 → 19, Step 41 14 → 17 on the 28 tasks
scored in all four combinations), but did not create an adapter advantage. On
the 26 tasks scored by Steps 19, 41 and 64, success counts were 10, 13 and 13.
Full analysis: [`reports/step19-vs-step41-q4-nothink.md`](reports/step19-vs-step41-q4-nothink.md).

### 3. Intermediate FP16/T4 validation (Step 41)

10 validation tasks × 4 seeds × 2 arms on Tesla T4 FP16, native OpenCode and
the isolated verifier: **13/27 vs 13/27**, three discordant wins each,
timeout-as-failure sensitivity 14 vs 15 of 35. No signal.
[`reports/step41-interim-evaluation.md`](reports/step41-interim-evaluation.md)

### 4. Training lineage

| Measurement | Value |
| --- | ---: |
| Optimizer steps in the lineage | 64 |
| Audited attempts through step 15 | 304 |
| Scored episodes | 218 (113 pass / 105 fail) |
| Parity or capture rejects | 86 (82 parity, 4 other) — 28.3% |
| Complete groups / started groups | 44 / 68 |
| Mixed groups → updates | 15 / 15 |
| Scored episodes that entered an update | 64 / 222 (28.8%) |
| Effective action tokens through Step 41 | 128,852 |
| Effective action tokens, Steps 50–64 | +91,850 |

The bottleneck was not the optimizer. Tied groups (all-pass or all-fail) carry
zero advantage at `beta = 0`, and roughly a quarter of rollouts were rejected by
the parity gate before they could be scored. A 5-task pilot with pre-screened
mixed-reward tasks raised the update rate from 4/15 to 3/5 and the effective
token throughput from 6,586 to 18,767 per worker GPU-hour, but that is a
training-signal result, not a held-out improvement.
[`reports/training-signal-audit.md`](reports/training-signal-audit.md) ·
[`reports/mixed-task-modal-pilot.md`](reports/mixed-task-modal-pilot.md)

### 5. Efficiency work

Inference throughput on one L40S, matched prompts and unchanged replay gates:

| Backend | Aggregate output tok/s |
| --- | ---: |
| HF serial (batch 1) | 16.2–25 |
| Cached eager, width 4 | 24.0–49.6 |
| Cached eager, width 16 | **82.6** (86.9% sample-weighted GPU util., 33.99 GiB NVML) |

Width 16 was **not approved for training**: 2 of 64 rows crossed the unchanged
replay error gate, and the profile measured inference service, not end-to-end
training utilization. Native training runs with four concurrent rollouts
measured 30–65% mean GPU utilization, which is why batching and a 16,384-token
context path were pursued at all.
[`reports/l40s-batch-profile-step16.md`](reports/l40s-batch-profile-step16.md) ·
[`reports/efficiency-architecture-comparison.md`](reports/efficiency-architecture-comparison.md)

## What worked, and what did not

**Worked**

- Running the official OpenCode tool loop against a local/remote policy without
  touching the agent implementation.
- Exact capture plus a hard parity gate: 72% of attempts were accepted with no
  approximation of the loss path.
- Real GRPO updates from genuinely mixed reward groups, with adapter hashes and
  optimizer state independently reloaded in fresh processes.
- Sealed, checksum-verified artifacts for every run; failures were kept rather
  than cleaned up.

**Did not work, or stayed unresolved**

- No measured held-out gain at any checkpoint (3, 19, 41, 64).
- 27% of rollouts rejected by replay parity. The root cause was localized to
  BF16 execution-shape dependence between the cached generation path and the
  full-sequence loss forward, not to a wrong token or mask.
- Tied groups dominate: only 28.8% of scored episodes carried gradient.
- Kaggle T4 is FP16-only and cannot qualify the BF16 target; the QEMU-isolated
  screening kernels mostly failed on infrastructure, not on tasks.
- Kaggle TPU v5e-8 failed before any episode; Lightning L40S returned HTTP 403
  (payment verification) on every attempt; Colab T4 sessions disconnected
  mid-run. None of these produced usable training compute.

## Repository layout

```
src/spark_opencode_rl/   harness, capture contract, GRPO window, evaluation, reporting
modal_app.py             pinned L40S image, training/eval entrypoints, sandbox lifecycle
modal_*.py               inference profiles, parity probes, Q4 evaluation workers
configs/                 frozen run configurations (TOML) and OpenCode provider config
scripts/                 launchers, checkpoint verifiers, report/plot generators
tests/                   contract, export and reporting tests (pytest)
docs/                    architecture, protocol, data card, runbooks, decision records
reports/                 experiment reports, figures, ledgers and analysis
adapters/                three LoRA checkpoints (Git LFS) + usage notes
data/                    frozen split manifest
licenses/                upstream license text
```

## Reproducing

Windows + PowerShell 7, Python 3.12, `uv`, WSL2 Ubuntu 24.04:

```powershell
./scripts/bootstrap-local.ps1
$env:PYTHONPATH='src'
uv run --locked --python 3.12 pytest -q
python -m spark_opencode_rl prepare-data
wsl -d Ubuntu -- bash scripts/local-smoke.sh
```

The bootstrap verifies public asset digests and extracts dependencies into the
project cache. The smoke is CPU-only and uses a loopback-only network namespace
and Bubblewrap. `bash scripts/local-smoke.sh controls` runs only the verifier
controls. Per-run evidence lands in `artifacts/`.

```powershell
python -m spark_opencode_rl summarize-smoke artifacts/<run-id>
python -m spark_opencode_rl seal-artifacts artifacts/<run-id>
python -m spark_opencode_rl verify-artifacts artifacts/<run-id>
```

GPU runs go through the Modal CLI; see
[`docs/modal_runbook.md`](docs/modal_runbook.md) for the budget gates and
lifecycle, and [`reports/reproduction.md`](reports/reproduction.md) for the
independent checkpoint and paired-statistics steps.

## Adapters

Three checkpoints are included as Git LFS objects (`git lfs pull` after clone):

| Path | Step | SHA-256 of `adapter_model.safetensors` |
| --- | ---: | --- |
| `adapters/step19` | 19 | `3b7988fd…a36c9d2` |
| `adapters/step41` | 41 | `d7d86704…2e03f8` |
| `adapters/step64` | 64 | `fe406612…d2d06b` |

They are research artifacts, not a general coding model, and they did not beat
the base policy. See [`adapters/README.md`](adapters/README.md) for loading code
and full hashes.

## Cost

The operator's cumulative Modal allocation was **$30** across three stages:
$1.35 pilot, $20.86 training, $4.79 evaluation/export, with a $3 reserve. The
last recorded pre-launch billing snapshot was $31.08 metered with $30.00 in
credits applied and $1.01 billed, inside the operator-managed workspace limit.
Every paid launch was bounded by a hard timeout and a conservative cost ceiling
before it started; a launch without a verified gate was refused.
[`docs/cost_model.md`](docs/cost_model.md) · [`reports/cost_analysis.md`](reports/cost_analysis.md)

## Limitations

- One training seed and one small task pool. 30 tasks cannot resolve a 5–7 pp
  effect; the observed intervals are ±13–25 pp.
- Test tasks are frozen, but the base policy's pretraining data is unknown, so
  contamination cannot be ruled out.
- The primary evaluation used 512 output tokens per call; later Q4 runs used
  32K context and a 300 s agent limit. They are reported separately, not pooled.
- Replay rejection removes traces non-randomly (longer episodes are rejected
  more often), which biases the surviving training signal.
- GPU utilization, throughput and token counts are not dollar savings.
- Results on other models, harnesses or task distributions are unknown.

## What is not in this repository

No API keys, tokens, credentials or `.env` files. No model weights. The 15 GB
of run artifacts (checkpoints, logs, sealed ledgers) stay local; only the three
adapters above are published, via LFS. Modal app IDs and account names that
appear in reports are not credentials.

## Documentation index

- [`reports/article.md`](reports/article.md) — full Turkish write-up
- [`reports/main_results.md`](reports/main_results.md) — verified primary numbers
- [`reports/training_report.md`](reports/training_report.md) — training run detail
- [`docs/progress.md`](docs/progress.md) — dated, append-only research log (149 entries)
- [`docs/decisions/`](docs/decisions) — architecture decision records
- [`docs/data_card.md`](docs/data_card.md) — dataset and split
- [`docs/compatibility_matrix.md`](docs/compatibility_matrix.md) — version pins
- [`docs/upstream_audit.md`](docs/upstream_audit.md) — source and license audit

## License

Experiment code in this repository is provided as-is for research use. The
adapters are derivative works of Spark X2.6 1.7B (Apache 2.0); the dataset is
`smol-software-harbor` (Apache 2.0). Upstream license text is in
[`licenses/`](licenses).

## Citation

If you use this work, cite the upstream pieces it builds on: Spark X2.6 1.7B,
OpenCode, OpenEnv/Harbor, TRL GRPO, PEFT/LoRA, and `smol-software-harbor`.
