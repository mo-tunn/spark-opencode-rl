# Implementation report

The official OpenCode v1.19.6 executable ran its native tool loop with a pinned llama.cpp b12902 backend. Local workspaces used Bubblewrap and a loopback-only Linux network namespace. The dataset's verifier scripts ran in a separate namespace. The model did not get the oracle, verifier tree, weights, or host filesystem mounts.

The local Python code freezes data selection, computes file fingerprints, checks artifact integrity and budget bounds, validates exact traces, and maps prefix-compatible groups to the upstream TRL rollout contract. PEFT owns adapter construction and persistence. The candidate buffered Spark Chat engine adapts XML-KV argument parsing from the Apache-licensed Spark plugin. The upstream capture broker was import-tested and constructed the OpenCode seam. A live private Harbor/Modal BF16 collector remains unqualified.

The dependency lock resolved 187 packages. Policy and broker environments installed separately. 16 contract tests passed. The historical environment failures and fixes remain documented in the audit. [Pytest log](../artifacts/local-preflight/pytest.txt) · [Compatibility matrix](../docs/compatibility_matrix.md)

Both training-split controls and actual native tools were exercised, including one successful stock-verifier result under the original 8K setup. The context cap changed to 12K after one observed engine truncation. The later smoke attempts are recorded separately. [Local evidence summary](summary.json)
