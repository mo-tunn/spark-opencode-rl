"""Launch the single-L40S final Q4 comparison as a detached Modal function call."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import modal

from modal_q4_runtime import image as runtime_image

RUN_ID = "eval-20261207-step41-q4"
OUTPUT = Path("artifacts") / (RUN_ID + "-launch")
INPUTS = OUTPUT / "tasks"
STEP = int(os.environ.get("SPARK_Q4_CHECKPOINT_STEP", "41"))
CHECKPOINTS = {
    19: (Path("artifacts/step19-interim-eval/independent-reload.json"),
         "3b7988fd227d2a1791c441812002bed2ec032902e5442751ce48e32b7a36c9d2",
         "17b012dbc7e04cc76f2237ba4f599d6b5cdc09925265829dc5738fb045a89efe"),
    41: (Path("artifacts/train-20261205-modal31-launch/checkpoint-proof-00041.json"),
         "d7d86704b0e0ebdfdfa4e5a29ae225f1eafd14abda335c137dcc18a78f2e03f8",
         "7ea75cc702894bf3d1bf4db9d66ec3a628d8fb2019ba36b1073b3b16a6989471"),
    64: (Path("artifacts/train-20261205-pool100-16k49-launch/checkpoint-proof-00064.json"),
         "fe406612e6cc304f9368cfe1547ada5f33c1e259369392ff7e43ba2d53d2d06b",
         "7b276ab591eeeaf60933088ecc528de4efef5ba1bae022297562d5744a5db592"),
}
PROOF, SOURCE_ADAPTER_HASH, GGUF_ADAPTER_HASH = CHECKPOINTS[STEP]
ADAPTER_NAME = f"step{STEP}-f32.gguf"
ADAPTER_PATH = {19: Path("artifacts/eval-20261207-step19-q4-nothink-launch"),
                41: OUTPUT, 64: Path("local-inference/models")}[STEP] / ADAPTER_NAME
ASSETS = {ADAPTER_PATH: ADAPTER_NAME,
          Path("local-inference/models/chat_template.jinja"): "chat_template.jinja"}
app = modal.App(f"spark-step{STEP}-q4-final-eval")
volume = modal.Volume.from_name("spark-opencode-rl-runs-v1", create_if_missing=False)

image = runtime_image.env({"PYTHONPATH": "/opt/source", "PYTHONUNBUFFERED": "1", "MODAL_SANDBOX_V2": "1"})
for asset, name in ASSETS.items():
    image = image.add_local_file(asset, remote_path=f"/opt/eval-model/{name}", copy=True)
image = image.add_local_dir("src/spark_opencode_rl", remote_path="/opt/source/spark_opencode_rl",
                            ignore=["**/__pycache__/**"], copy=True)
image = image.add_local_dir(INPUTS, remote_path="/opt/eval-tasks", copy=True)


@app.function(image=image, gpu="L40S", cpu=(4, 4), memory=(12288, 12288), max_containers=1,
              timeout=10800, startup_timeout=600, retries=0, scaledown_window=2,
              volumes={"/spark-runs": volume}, serialized=True)
def final_eval(launch: dict):
    import subprocess

    command = ["/opt/venv-broker/bin/python", "-c",
               "import json, sys; from pathlib import Path; import modal; "
               "from spark_opencode_rl.q4_eval import run; "
               "v = modal.Volume.from_name('spark-opencode-rl-runs-v1'); "
               "spec = json.loads(sys.argv[1]); "
               "run(Path('/spark-runs') / spec['run_directory'], v, spec)", json.dumps(launch)]
    result = subprocess.run(command)
    if result.returncode:
        raise RuntimeError(f"Q4 evaluation controller exited with code {result.returncode}")


def prepare_inputs() -> dict:
    """Stage only the frozen test inputs and the established wiring smoke task."""
    import hashlib

    source = Path(".cache/modal/tasks")
    raw = (source / "input_manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "af6a48f7c10c6ec8591730a2cddfa159d9fe106ed7a5e899ee785ebda29f1e73":
        raise ValueError("Frozen test manifest differs")
    tasks = [row["id"] for row in json.loads(raw)["tasks"] if row["split"] == "test"]
    if len(set(tasks)) != 30 or len(tasks) != 30:
        raise ValueError("Expected thirty distinct held-out test tasks")
    INPUTS.mkdir(parents=True, exist_ok=True)
    (INPUTS / "input_manifest.json").write_bytes(raw)
    for task in [*tasks, "py-air-quality--pm25-breakpoint"]:
        shutil.copytree(source / task, INPUTS / task, dirs_exist_ok=True)
    manifest = json.loads(PROOF.read_bytes())
    if (manifest["optimizer_step"] != STEP or not manifest["separate_process_reload"]
            or manifest["adapter_file_sha256"] != SOURCE_ADAPTER_HASH):
        raise ValueError(f"Step {STEP} independent reload proof differs")
    return {"run_id": RUN_ID, "tasks": tasks, "test_per_arm": len(tasks), "attempts_per_task_per_arm": 1,
            "gpu": "L40S", "quantization": "Q4_K_M", "kv_cache": "q8_0", "per_slot_context": 32768,
            "parallel_tasks": 4, "agent_timeout_seconds": 300, "worker_timeout_seconds": 10800,
            "output_limit_per_call": 8192, "thinking": True, "reasoning_effort": "high",
            "opencode": "1.19.6", "llama_cpp": "b12902", "checkpoint": manifest["checkpoint_path"],
            "base_revision": manifest["base_revision"], "source_adapter_sha256": manifest["adapter_file_sha256"],
            "gguf_adapter_sha256": hashlib.sha256(ADAPTER_PATH.read_bytes()).hexdigest(),
            "elapsed_reward_policy": "AgentTimeoutError = 0; unscored infrastructure outcomes excluded",
            "budget_source": "operator-managed workspace stop limit", "test_previously_inspected": True}


@app.local_entrypoint()
def launch(attempt: int = 1, no_thinking: bool = False):
    spec = prepare_inputs()
    if not 1 <= attempt <= 9:
        raise ValueError("Invalid launch attempt")
    suffix = "" if attempt == 1 else f"-r{attempt}"
    if STEP in (19, 64) and not no_thinking:
        raise ValueError(f"The Step {STEP} comparison must use the same thinking-disabled settings as Step 41")
    run_id = f"eval-20261207-step{STEP}-q4" + ("-nothink" if no_thinking else "")
    launch_output = Path("artifacts") / (run_id + "-launch")
    launch_output.mkdir(parents=True, exist_ok=True)
    receipt = launch_output / f"spawn-receipt{suffix}.json"
    if receipt.exists():
        raise ValueError("This run already has a detached spawn receipt")
    spec.update(app_id=app.app_id, run_id=run_id, run_directory=run_id + suffix, checkpoint_step=STEP,
                thinking=not no_thinking, reasoning_effort=None if no_thinking else "high",
                launched_at_local=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if STEP == 64:
        spec["arms"] = ["tuned"]
        spec["historical_base_run_ids"] = ["eval-20261207-step41-q4-nothink", "eval-20261207-step19-q4-nothink"]
    if spec["gguf_adapter_sha256"] != GGUF_ADAPTER_HASH:
        raise ValueError(f"Converted Step {STEP} GGUF hash differs")
    (launch_output / f"launch{suffix}.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    call = final_eval.spawn(spec)
    result = {"run_id": run_id, "run_directory": spec["run_directory"], "app_id": app.app_id,
              "function_call_id": call.object_id}
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Spark Q4 spawned " + json.dumps(result), flush=True)
