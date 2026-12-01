# Progress

Date 2026-12-01 UTC. Status **INCONCLUSIVE** for the research question. Local preparation and harness wiring completed. A bounded L40S pilot is being qualified.

1. Modal CLI 1.4.1 authenticated and verified `metekizilcik`. Operator attested 30 USD of usable credit, satisfying the operator balance check. Browser access host remained unavailable. Modal operations use CLI, with pinned Modal 1.6.3 for the Harbor sandbox backend.
2. Windows 11, i5-12500H, 16 GB nominal RAM, RTX 3050 Ti 4 GB and driver 610.91. Ubuntu 24.04 on WSL2 supplied local isolation. Docker was unavailable on Windows PATH and in WSL. The checked-out tooling stayed in the project cache. Python 3.12 policy and broker environments are separately locked.
3. Spark model/tokenizer and data revisions pinned. The LF dataset checkout reproduced 50/10/30 task candidates with manifest SHA-256 `af6a48f7c10c6ec8591730a2cddfa159d9fe106ed7a5e899ee785ebda29f1e73`.
4. Official native OpenCode plus local llama.cpp GGUF passed wiring and all three reward controls. Initial successful attempt logged context truncation. Subsequent runs disable context shifting and retain the outcome of every attempt.
5. CPU BF16 numerical probe completed exact sampled-token replay and reload. A separate actual BF16 OpenEnv HTTP round trip captured all six sampled tokens with exact IDs and log probabilities and rejected a request without authentication. The real upstream TRL loss passed a synthetic CPU fixture with token forks, mixed rewards, and tied rewards. Pilot qualification cannot be inferred from these checks.
6. CPU cloud workspace preflight produced image `im-ZQt0hujNuGuFDV5AUFSUhD`. Direct Modal sandbox checked pinned OpenCode, denied unrelated outbound traffic, denied an unauthenticated request, and reached the sole allowlisted TLS hostname with a valid session key. CPU model cache committed 10 verified files and 3,425,512,511 bytes.
7. First GPU app setup `ap-nBJZr1XaQwSJ6E12lSjQ2U` stopped at image lock validation before GPU execution. The second pilot is `pilot-20261201b` in app `ap-5b8JDOY7LjMPnDVWGoV4Ti`. 2,050 s hard timeout, 1,900 s worker budget, 3.5 USD/h conservative combined rate, 0.60 USD charged against the pilot budget as a prep reservation. Exact local launch log is `artifacts/pilot-20261201b-launch/cli.log`.

Read the current pilot log, then check the exact app with the CLI and fetch its committed output volume path. Retain prior failure evidence. Preserve the held-out set. The existing reports cover the local investigation and need updating after the cloud results.
