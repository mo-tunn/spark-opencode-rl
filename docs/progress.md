# Progress

Date 2026-12-01 UTC. Status **INCONCLUSIVE** for the research question. Local preparation and harness wiring completed. Remote work is at a no-launch gate.

1. Modal CLI 1.4.1 authenticated and verified `metekizilcik`. Use only the CLI for Modal. Available credit is unverified because the CLI reports usage intervals. No experiment app or container was created.
2. Windows 11, i5-12500H, 16 GB nominal RAM, RTX 3050 Ti 4 GB and driver 610.91. Ubuntu 24.04 on WSL2 supplied local isolation. Docker was unavailable on Windows PATH and in WSL. The checked-out tooling stayed in the project cache. Python 3.12 policy and broker environments are separately locked.
3. Spark model/tokenizer and data revisions pinned. The LF dataset checkout reproduced 50/10/30 task candidates with manifest SHA-256 `af6a48f7c10c6ec8591730a2cddfa159d9fe106ed7a5e899ee785ebda29f1e73`.
4. Official native OpenCode plus local llama.cpp GGUF passed wiring and all three reward controls. Initial successful attempt logged context truncation. Subsequent runs disable context shifting and retain the outcome of every attempt.
5. CPU BF16 numerical probe completed exact sampled-token replay and reload. It is outside the online GRPO run. The upstream OpenEnv/Harbor seam has passed constructor preflight. Live exact multi-turn BF16 OpenCode capture remains outstanding.
6. The synchronous TRL adapter can form a group only from exact causal token paths and refuses prompt forks. Prove a suitable private broker path and per-episode weighting for any disconnected turns before a main run.

Resume from `reports/research_audit.md` and `reports/summary.json`. Preserve the existing held-out set and local evidence. No checkpoint from a GRPO run is available.
