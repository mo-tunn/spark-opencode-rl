# Cost model

Stage maxima in USD are pilot 3, training 20, and paired evaluation plus required export 4. The automatic ceiling is 27. A further 3 is reserved. Official Modal list rates observed on 2026-12-01 are 0.000553 USD per L40S second, 0.0000131 USD per physical CPU core second and 0.00000222 USD per GiB of memory second. Sandbox and any workspace storage/network charges apply separately. [Modal pricing](https://modal.com/pricing)

Use the lowest of verified remaining credit less reserve, the remaining stage cap, and the remaining automatic ceiling. Subtract fixed costs and teardown margin. Convert the balance to a whole-second absolute timeout with a conservative total hourly resource rate. `budget-check` computes this bound. An illustrative GPU container using 4 physical CPU cores and 16 GiB totals approximately 2.31 USD/h before sandbox, storage, latency, and other charges. No live stage projection was measured.

The CLI workspace billing report returns completed usage intervals. No current credit balance or experiment billing rows were confirmed. Project-initiated paid resources were zero. The workspace-wide checkout balance and broader workspace spend are unknown. The local work took place on the user's device. The experiment has no measured cost per rollout or update.
