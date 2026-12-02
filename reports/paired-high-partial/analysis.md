# Interrupted high thinking evaluation

Run `eval-20261202c` stopped after 934.58 seconds. The Modal worker `ap-Jt8dm4fRSiEHSzwePpWro1` and its sandboxes `ap-pKVGsMTolhn6yOmT28CFLW` and `ap-BNOXRgsprzU54Mwfq2s1Qe` are stopped. The local checksum inventory verified and hashes to `f6d162b20bbae10c802b202a01e0b67150412dba7ba0978262a1504bb818558b`. Posted spend for these three applications is 0.63444202 USD. [Modal billing](modal-billing.json)

| Task | Original base / LoRA | High thinking base / LoRA | Observed stops with high thinking |
|---|---|---|---|
| Expense rules | Fail / Fail | Pass / Pass | Neither arm reached a limit |
| IBAN check | Pass / Pass | Pass / Pass | Neither arm reached a limit |
| Blood bank | Fail / Fail | Fail / Fail | Base reached the 4,096-token output cap in an action call before the thinking block closed. LoRA reached the 180-second agent timeout. |
| Sparklines | Fail / Fail | Pass / Unmeasured | The base title request reached the 4,096-token cap. The task action calls finished and the verifier passed. |

The matched sample covers 3 of 30 tasks. Each policy passed two of those three tasks. The unpaired base success is excluded from the matched score. The full high thinking result remains unmeasured. Both thinking and token budget changed since the original evaluation, so the observed differences cannot isolate either setting's effect. [Measured summary](summary.json)

The policy traces report two length stops, one in an action call and one in the separate title request. OpenEnv's harness call counter recorded no budget stops. These counters measure different limits. [Task rows](tasks.csv)
