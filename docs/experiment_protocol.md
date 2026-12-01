# Pre-analysis protocol

Research question. Will online multi-turn grouped GRPO with LoRA improve Spark X2.6 1.7B task completion under the same OpenCode CLI? The two arms use the same base revision at BF16. The tuned arm enables the final adapter reloaded from disk. No results have informed this protocol.

The experimental unit is a task. Training uses four fresh episodes per group with distinct deterministic seeds, one task and one policy revision. The independent stock verifier supplies reward 1 only when correctness, regressions and invariants pass. Ordinary agent failure can score 0. Missing verifier results, stale policy, trace issues and infrastructure failures remain unscored and trigger bounded retry. Mixed-reward groups are needed to establish a nonzero reward-relative update.

The working settings in `configs/experiment.toml` use full vocabulary sampling, temperature 1, top-p 1, neutral penalties and disabled thinking. Test runs must share the prompt, tools, policy template, device class and ceilings. Measure prompt size, stop reasons and throughput in the pilot. Freeze any pilot changes before testing either held-out arm.

Use the same 30 frozen held-out task IDs and one matched attempt per arm. Report intended and common scored N and missing reasons. Primary effect is tuned minus base in percentage points. Report the 2×2 paired contingency, two-sided exact McNemar test, and 95% task-level paired percentile bootstrap with 10,000 draws and seed 20261202. Report token, tool and wall time comparisons on paired scored tasks and the paired both-pass subset. Validation guides an explicitly predeclared checkpoint rule, if enabled. The default is the final checkpoint that passes integrity checks.

Stop a paid stage at its elapsed time ceiling or earlier if the next episode and teardown cannot fit. A failed GPU trace, normalization, sync, or checkpoint gate prevents the main run. No general coding benchmark or across-seed conclusion follows from this task subset.
