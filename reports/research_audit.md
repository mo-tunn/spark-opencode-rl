# Research audit

| Gate | Status | Evidence |
|---|---|---|
| G0 | PASS | Pinned upstream sources and runtime lock, offline tokenizer/config, installed package imports, authenticated CLI, frozen split, 26 passing tests. |
| G1 | PASS for local wiring | An official OpenCode episode performed read, edit and pytest and received 1.0. Controls received untouched 0.0, oracle 1.0 and wrong 0.0. The successful 8K attempt had a final truncated request. The 12K attempts are retained. |
| G2 | PASS for verified episodes | Real L40S Spark BF16 supplied exact sampled values to unmodified OpenCode via OpenEnv/Harbor. Separate verifier emitted binary grades. Some trajectories failed a fixed replay tolerance and were marked unscored. |
| G3 | PASS | Final capped pilot `ap-I6RC4t23M1PvezisFicw9i` completed a mixed group, a real optimizer update and a later native episode on the new policy. The [separate checkpoint reload](modal/pilot-f-reload.json) verified the adapter, optimizer and sealed native policy identity. |
| G4 | IN PROGRESS | Main run produced its first native update and saved checkpoint `00001-00003`. Paired evaluation remains untouched, pending the separately reloaded final checkpoint. |
| G5 | WAITING FOR G4 | The optional export depends on the online GRPO checkpoint. |

Training and test selection share no codebase or selected fingerprint. Semantic or pretraining overlap could remain. The local sample does not provide an estimate of treatment effect.

The first WSL smoke attempt encountered Windows CRLF in the dataset shell scripts and was retained. The next control run produced correct scores but shell output contaminated the JSON capture. The corrected runner separates verifier output and numeric scores. A full BF16 probe attempt forced unsupported SDPA and failed at model construction. A second attempt exposed Transformers applying the model's top-p default and was stopped. A third probe disabled model defaults explicitly and completed. Final run evidence, data selection, and code have separate checksums. [Upstream audit](../docs/upstream_audit.md) · [Summary](summary.json)

The cloud log distinguishes CPU builds, a provider alias construction error, repeatable sampled versus teacher-forced log probability outliers, and a capture port collision. The valid anchor trace contains 1,527 active tokens across six actual action turns, with SHA-256 `7094cc44b820d2d63654b3ac7f5745aa5271bd188794c0fae43cc16b2382bb88`. The final pilot showed a nonzero adapter update from a mixed verifier reward group under the 512 token cap with full precision BF16 reductions. [Modal audit](modal/operations.json) · [Sealed run summaries](modal/summary.json) · [Per-token trace audit](modal/trace_audit.json)

The final evidence join binds the two sealed stages to the independent reload, compares the reported paired table to the sealed per-episode outcomes, recomputes the primary statistics, and checks exact CLI app and container status. The three local final-report tests use labeled fixture data only. [Reproduction commands](reproduction.md)

The [local optimizer resume smoke](modal/pilot-f-optimizer-resume.json) used the sealed f pilot state. Two separate CPU loads reproduced the same RNG probe and in-memory AdamW continuation with all 336 slot counters advancing once. All gradients in this smoke were zero, no task data or objective was used, and the resulting weights were discarded. Its evidence is limited to CPU state continuity; the live step and next native episode remain the GPU evidence.
