# ADR 003. Schedule for the main run and matched evaluation

This schedule is conditional on the separately reloaded G3 checkpoint. Freeze it before any held-out episode is run. The pilot checkpoint is a qualification artifact; initialize the main run from the original pinned model with a fresh LoRA adapter.

Use the existing 512 generated tokens per turn and full precision CUDA reduction for BF16 matrix multiplication. Keep full-vocabulary sampling, a 12,288 token context, 4,096 generated tokens per episode, one episode at a time and a 180 s maximum agent duration. The workflow derives independent seeds from the fixed run configuration, group index and task ID. No outcome from the held-out set informs these settings.

The f pilot completed two groups and one post-update episode in 666.27 GPU function seconds, including one 89.30 s update. At two valid groups per 666.27 s, 16 groups would take about 5,330 s. The sample is small and the scheduled tasks vary in length. Allow 7,200 s for the policy worker, with a 7,290 s hard timeout. At 3.50 USD/h with 120 s teardown and 0.25 USD fixed, the planned upper bound is 7.4542 USD. Use the first 16 tasks in frozen training manifest order that pass the three verifier controls. Log an incomplete group if the remaining time cannot support all four episodes. This reduces the cost and limits conclusions to a small run; neither the number of valid groups nor the number of updates is guaranteed.

Persist each effective optimizer step. Select the highest completed, sealed checkpoint that can be loaded in a fresh process. No held-out result or validation score will select the checkpoint.

Evaluate the original and reloaded BF16 policies in pairs on the 30 frozen holdout IDs in manifest order. Use the same settings and seed across arms for each task, including the full common 180 s agent limit. Evaluate for at most 3,600 worker seconds under a 3,690 s hard timeout. The planned upper bound including teardown and fixed costs is 3.9542 USD. This budget may complete fewer than 30 pairs. Report ordered coverage, missing outcomes, and the common scored subset. Optional quantization does not draw from the matched evaluation allocation.
