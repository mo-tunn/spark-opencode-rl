# Research audit

| Gate | Status | Evidence |
|---|---|---|
| G0 | PASS | Pinned upstream sources and runtime lock, offline tokenizer/config, installed package imports, authenticated CLI, frozen split, 16 passing tests. |
| G1 | PASS for local wiring | An official OpenCode episode performed read, edit and pytest and received 1.0. Controls received untouched 0.0, oracle 1.0 and wrong 0.0. The successful 8K attempt had a final truncated request. The 12K attempts are retained. |
| G2 | BLOCKED | CPU numerical replay matched two sampled tokens. No exact, multi-turn BF16 native OpenCode capture with OpenEnv and an independent verifier has qualified. |
| G3 | BLOCKED | Available workspace credit unverified. Private Modal broker transport and the G2 result are required before a paid online update. No GPU app ID exists. |
| G4 | BLOCKED | G3 was not reached. |
| G5 | SKIPPED | No GRPO adapter or checkpoint exists to export. |

Training and test selection share no codebase or selected fingerprint. Semantic or pretraining overlap could remain. The local sample does not provide an estimate of treatment effect.

The first WSL smoke attempt encountered Windows CRLF in the dataset shell scripts and was retained. The next control run produced correct scores but shell output contaminated the JSON capture. The corrected runner separates verifier output and numeric scores. A full BF16 probe attempt forced unsupported SDPA and failed at model construction. A second attempt exposed Transformers applying the model's top-p default and was stopped. A third probe disabled model defaults explicitly and completed. Final run evidence, data selection, and code have separate checksums. [Upstream audit](../docs/upstream_audit.md) · [Summary](summary.json)
