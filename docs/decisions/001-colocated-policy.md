# ADR 001. Colocated policy with a separate capture process

The experiment is limited to one L40S. The documented async GRPO launcher expects separate inference and training GPUs. Spark's vLLM plugin does not declare LoRA support on its model class. OpenEnv 0.15.0 and Transformers 4.57.1 also have incompatible Hub dependencies in one Python environment.

Use an independently locked OpenEnv/Harbor broker and a single Spark+PEFT policy for sequential generation and training. Keep exact IDs and sampling probabilities in the engine's response and use the upstream capture rule to retain model action turns. The original policy is evaluated by disabling the adapter on the pinned BF16 base. The tuned arm requires a verified adapter reload.

The candidate synchronous TRL adapter can use one line per episode when the token paths are exact prefixes. Any prompt fork invalidates this candidate mapping. The alternatives are lossless fork collation with explicit episode normalization or a validated upstream single device trainer. Running the reference async launcher would exceed the authorized GPU count.

Decision status: proposed for GPU integration. The CPU model probe, data and native GGUF wiring are verified. The Modal transport, fork-aware training path and combined G2/G3 rollout remain open. [Compatibility matrix](../compatibility_matrix.md)
