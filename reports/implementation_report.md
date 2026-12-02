# Implementation report

The official OpenCode v1.19.6 executable ran its native tool loop with a pinned llama.cpp b12902 backend. Local workspaces used Bubblewrap and a loopback-only Linux network namespace. The dataset's verifier scripts ran in a separate namespace. The model did not get the oracle, verifier tree, weights, or host filesystem mounts.

The Python code freezes data selection, computes fingerprints, checks artifact integrity and budget bounds, and validates exact traces. PEFT owns adapter construction and persistence. The buffered Spark Chat engine adapts XML-KV argument parsing from the Apache-licensed Spark plugin. The private OpenEnv/Harbor broker collected real accepted native BF16 episodes on Modal. The custom synchronous adapter feeds stock TRL `GRPOTrainer.compute_loss` with the original action paths, using equal total weight per episode. [Trace audit](modal/trace_audit.json) · [Architecture](../docs/architecture.md)

The dependency lock resolved 187 packages. Policy and broker environments installed separately. 18 contract tests passed. The historical environment failures and fixes remain documented in the audit. [Pytest log](../artifacts/local-preflight/pytest.txt) · [Compatibility matrix](../docs/compatibility_matrix.md)

Both training-split controls and actual native tools were exercised, including one successful stock-verifier result under the original 8K setup. The context cap changed to 12K after one observed engine truncation. The later smoke attempts are recorded separately. [Local evidence summary](summary.json)
