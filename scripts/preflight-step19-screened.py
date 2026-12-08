"""Run the screened Step 19 launch gates locally without allocating Modal resources."""

import contextlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    os.chdir(ROOT)
    os.environ["SPARK_MODAL_STAGE"] = "train"
    os.environ["SPARK_MODAL_HARD_TIMEOUT"] = "7290"
    os.environ["MODAL_PROFILE"] = "metekizilcik"
    import modal_app

    out = Path("artifacts/train-20261204-screened19-preflight")
    out.mkdir(exist_ok=True)
    kwargs = dict(
        run_id="train-20261204-screened19", workspace_image="im-ZQt0hujNuGuFDV5AUFSUhD", seconds=7200,
        groups=18, checkpoint="train-20261204-mixed5/checkpoints/00019-00066",
        main_resume_from="artifacts/train-20261204-mixed5", main_training=True,
        checkpoint_proof="artifacts/train-20261204-mixed5-launch/final-checkpoint-proof.json",
        pilot_proof="artifacts/pilot-20261202h-launch/final-checkpoint-proof.json",
        qualification="artifacts/local-task-qualification/qualification.json",
        prior_parity_proof="artifacts/parity-diagnostic-20261202/parity-fix-probe-b-proof.json",
        parity_proof="artifacts/parity-diagnostic-20261203/parity-fix-probe-a-proof.json",
        attention_backend="efficient_sdpa", turn_limit=2048, episode_token_limit=8192,
        model_context_limit=12288, opencode_context_limit=10240, agent_timeout_seconds=240, action_limit=16,
        disable_title=True, full_precision_bf16_reduction=True, rollout_concurrency=4,
        screened_continuation="configs/step19-screened-continuation.toml", prepare_only=True,
    )
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        modal_app.launch(**kwargs)
    line = next(line for line in buffer.getvalue().splitlines() if line.startswith("Spark local preflight "))
    spec = json.loads(line.removeprefix("Spark local preflight "))
    if spec["groups"] != 18 or spec["start_group_index"] != 68 or len(spec["qualified_tasks"]) != 18:
        raise ValueError("Expected the reviewed 18-task schedule after the final parent group")
    (out / "launch-preview.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    (out / "launcher-inputs.json").write_text(json.dumps(kwargs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: spec[key] for key in (
        "run_id", "groups", "start_group_index", "resume", "screened_continuation",
        "training_payload_sha256")}, indent=2))


if __name__ == "__main__":
    main()
