# Spark OpenCode RL experiment

Read the master prompt, `docs/progress.md`, and the current run manifest before continuing work. The research question, fixed model, native harness, one GPU, and gates in the master prompt apply to each run.

- Use Spark X2.6 1.7B post-trained at the pinned revision and the official OpenCode CLI. The harness owns the tool loop. Reuse upstream GRPO and capture implementations.
- Keep training online with four complete, independently seeded episodes per task and policy revision. Require observed token IDs, sampled behavior log probabilities, action masks, reward, and policy identity. Decline incompatible traces without approximation.
- Treat model commands and generated patches as untrusted. Keep model weights, host credentials, other workspaces, and verifier material outside the agent sandbox. Use an isolated verifier.
- Use only the Modal CLI for account operations. Confirm actual credit and all stage gates before paid execution. Use one L40S. After the user moved new evaluation to Kaggle, the cumulative Modal allocations in USD are 1.35 pilot, 20.86 training, and 4.79 evaluation and export. The pilot and evaluation allocations cover past usage. Preserve 3 USD of the 30 USD limit. Use hard time limits and persist app and run IDs.
- The BF16 base/LoRA comparison uses frozen matched test IDs and equal runtime settings. Test data is excluded from qualification and model selection.
- Record failures, gates, artifact hashes, spend provenance, and measured outcomes. Leave absent results unmeasured. Do not publish or push remotely.
