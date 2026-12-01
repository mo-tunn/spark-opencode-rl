# Dataset card

The source dataset is `efederici/smol-software-harbor` at revision `3f3cfaf6c8ebcc43335296a50f164f7ade6612ad` under Apache-2.0. The 1,002 source tasks cover 576 codebases and 12 languages. The source defines `train` and `new_train` for training, with `test_seen_types`, `test_ood`, and `new_test` held out by codebase.

`data/split_manifest.json` records 50 training candidates, 10 validation candidates and 30 test tasks. Seed 20261201 ranks the eligible English Python tasks in approved categories and difficulty levels 1–2. Selection uses one task per codebase, with disjoint codebases, environment hashes, verifier fixture fingerprints, exact instruction hashes and five-word instruction shingle Jaccard similarity below 0.8 across selected splits. The held-out tasks were selected from source metadata and file fingerprints before any policy evaluation. There are 256 eligible candidates. This check does not establish freedom from pretraining contamination or semantic duplication.

Smoke task `py-air-quality--pm25-breakpoint` comes from `new_train`. A dedicated Bubblewrap namespace runs the native agent. A fresh verifier process uses the upstream task test script with a separate network namespace and read-only candidate and verifier mounts. The oracle and deliberately wrong patch are executed only in control workspaces.

All 50 training and 10 validation candidates passed the oracle, untouched and wrong-answer controls on WSL. Results and per-control logs are sealed under `artifacts/local-task-qualification/`. Qualification SHA-256 `abe9eb5993fea1c07e4f2159269c315852fc695668b15d1ce8944f56d46eba1a`. The training pilot still measures mixed outcomes under the BF16 policy. Held-out tasks were excluded from these verifier checks.
