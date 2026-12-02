# Cost analysis

| Stage | Authorized cap, USD | Status |
|---|---:|---|
| Local preparation and smoke | 0 | Device only |
| Pilot and CPU preparation | 3 | CPU workspace and cache preparation, sequential single-L40S attempts finished |
| Training | 20 | Running with a 7.4542 planning upper bound |
| Paired evaluation and required export | 4 | Planned upper bound 3.9542 pending actual training artifact |
| Reserve | 3 | Reserved |

The operator attested 30 USD available. The Modal CLI's 2026-12-02 09:00 UTC hourly report contained 1.72330676 USD in posted project usage. Of that, 1.34126258 USD was pilot and preparation and 0.38204418 USD was the first posted interval of still running training. The final pilot runner and sandbox accounted for 0.44483976 USD of the posted pilot amount. Running jobs can accrue further charges before the next interval posts. The CLI supplies no live credit balance. [Filtered billing rows](modal/billing.json)

The operating ceiling is 3.5 USD/h including reserved CPU, RAM and nested agent/verifier sandbox costs. Pilot b ran for 61.85 function seconds, pilot c for 543.76, pilot d for 174.27, pilot e for 502.43, and pilot f for 666.27. Their respective composite execution estimates were 0.0601, 0.5287, 0.1694, 0.4885 and 0.6478 USD. They total approximately 1.8945 USD and exclude separate preparation, fixed and cleanup allowances. The conservative authorization for the final pilot was 1.55 USD previously reserved plus 1,090 s execution, 120 s cleanup and 0.25 USD fixed, totaling 2.9764 USD. The official L40S list rate was 1.9908 USD/h before CPU, memory and sandbox overhead. [Cost model](../docs/cost_model.md) · [Run ledger](modal/summary.json) · [Main stage bounds](../docs/decisions/003-main-run-budget.md)
