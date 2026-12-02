# Evaluation report

The matched BF16 comparison is pending final training. The frozen test set contains 30 tasks; no policy has attempted them yet. Common scored N is 0. Base pass@1, tuned pass@1, difference in percentage points, paired bootstrap interval, McNemar p-value and relative efficiency are unmeasured. The paired statistics implementation was tested using a labeled synthetic fixture. The evaluation budget supports at most 3,600 worker seconds, so the common scored subset may be smaller than the fixed 30-task set. [Frozen split](../data/split_manifest.json) · [Protocol](../docs/experiment_protocol.md)

The local GGUF task used a source training split and addressed harness wiring and verifier isolation. Each observed local result is reported with its context configuration and evidence. [Local results](summary.json)
