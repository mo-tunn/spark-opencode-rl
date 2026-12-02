# Cost analysis

| Stage | Authorized cap, USD | Status |
|---|---:|---|
| Local preparation and smoke | 0 | Device only |
| Pilot and CPU preparation | 3 | CPU workspace and cache preparation, sequential single-L40S attempts |
| Training | 20 | Waiting for pilot qualification |
| Paired evaluation and required export | 4 | Waiting for actual training artifact |
| Reserve | 3 | Reserved |

The operator attested 30 USD available. The Modal CLI's hourly usage report exposed posted costs by app. The 2026-12-01 20:42 UTC snapshot contained 0.63483464 USD in project rows, including activity already posted for the running pilot. The snapshot reports usage, and may lag current jobs. [Billing snapshot](../artifacts/modal-billing-snapshot.json)

The operating ceiling is 3.5 USD/h including reserved CPU, RAM and nested agent/verifier sandbox costs. Pilot b ran for 61.85 function seconds, pilot c for 543.76, and pilot d for 174.27. Their composite upper-bound estimates were 0.0601, 0.5287 and 0.1694 USD respectively. The estimates exclude separate preparation and are not invoice rows. The 3 USD stage cap also budgets fixed costs, teardown and recorded preparation. The official L40S list rate was 1.9908 USD/h before CPU, memory and sandbox overhead. [Cost model](../docs/cost_model.md) · [Run ledger](modal/summary.json)
