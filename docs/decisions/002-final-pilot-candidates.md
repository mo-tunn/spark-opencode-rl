# ADR 002. Final bounded pilot retry

Pilot e closed with four qualified reward-1 episodes for the pantry task. The second group, for the air-quality task, yielded no usable episode because a replay log probability exceeded the fixed 0.22 absolute-error limit. No optimizer step occurred.

On 2026-12-02 the Modal CLI showed 0.89642282 USD in posted project charges for the completed prior-day interval. The sum of composite execution bounds for pilots b through e was about 1.247 USD. Reserve 1.55 USD for those runs and their preparation, including the earlier workspace, cache and sandbox work. At 3.5 USD/hour, a new 1,090-second hard limit consumes at most 1.060 USD of that model. With 0.25 USD for fixed costs and 120 seconds of cleanup headroom, the modeled total stays under the 3 USD pilot ceiling.

The final retry uses the existing qualified 512-token cap and FP32 CUDA reduction setting. Choose `py-wordle-hints--duplicate-letters`, then `py-sensor-calibration--decimal-comma` in that order. Both are in the frozen training split and passed independent oracle, untouched and wrong-answer checks. A local GGUF Wordle smoke reached the native test tool and displayed a failing visible test. The record is incomplete and supplies no BF16 label. The decimal-comma task has a shorter reproduction and gives a second chance to find a mixed group within the time cap. No held-out outcome was used.

Do not allocate the training budget unless a mixed four-episode group leads to a nonzero native update, a verified post-update rollout, and a reloaded checkpoint with matching provenance.
