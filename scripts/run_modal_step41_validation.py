"""Resume the frozen Step 41 paired validation using one Modal T4."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import modal

APP_NAME = "spark-step41-validation-modal-t4"
ARM_POLICY = {
    "base": "base-fp16:0e60633b345b19ba9f56ed1fda197acd271e8546",
    "tuned": "41-fp16:b7f7bce0fc4b614d47f1ccff7c756aedfdbb3b72d305b68a10513b7c8ef0f9ea",
}
MANIFEST_HASH = "8454037c8f6ae980ce920838a98569e2aed4d1cd5f6a271ac488c36495958ac7"
REMOTE_BUNDLE = "/opt/spark-step41/inference-only.zip"

_bundle_candidates = (
    Path.cwd() / "artifacts/step41-interim-eval/colab-fp16/inference-only.zip",
    Path(__file__).resolve().parent.parent / "artifacts/step41-interim-eval/colab-fp16/inference-only.zip",
)
bundle_path = next((path for path in _bundle_candidates if path.is_file()), None)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.1",
        "peft==0.18.1",
        "accelerate==1.12.0",
        "huggingface-hub==0.36.2",
        "safetensors>=0.5.3",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.3",
    )
    .env({
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    })
)
if bundle_path is not None:
    image = image.add_local_file(str(bundle_path), remote_path=REMOTE_BUNDLE, copy=True)

app = modal.App(APP_NAME)


@app.cls(
    image=image,
    gpu="T4",
    max_containers=1,
    scaledown_window=900,
    timeout=300,
    startup_timeout=1200,
)
class Step41Inference:
    @modal.enter()
    def load_policy(self):
        import torch

        root = Path("/opt/spark-step41/runtime")
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(REMOTE_BUNDLE) as archive:
            archive.extractall(root)
        sys.path.insert(0, str(root))
        import loader

        settings = json.loads((root / "model-settings.json").read_bytes())
        if (settings["policy"] != "41:fdb4bf66d669fc2475126cbbee10d8573c54132dee2dbc053ade356f186f0cfc"
                or settings["base_revision"] != "0e60633b345b19ba9f56ed1fda197acd271e8546"
                or sha_file(root / "adapter/adapter_model.safetensors") != settings["adapter_file_sha256"]
                or sha_file(root / "adapter/adapter_config.json") != settings["adapter_config_sha256"]):
            raise ValueError("Modal inference bundle or Step 41 checkpoint identity differs")
        selection = {
            "base_revision": settings["base_revision"],
            "policy": settings["policy"],
            "runtime": settings["runtime"],
        }
        self.engine, self.device = loader.load_policy(selection, root / "adapter/adapter_model.safetensors")
        expected = ARM_POLICY["tuned"]
        if self.engine.revision != expected:
            raise ValueError(f"Loaded FP16 policy differs: {self.engine.revision}")
        self.arm = "tuned"
        self.active_policy = expected
        self.device["bundle_sha256"] = ""  # populated by the caller's manifest
        torch.cuda.synchronize(0)

    @modal.method()
    def device_info(self):
        return self.device

    @modal.method()
    def complete(self, request: dict, seed: int, index: int, arm: str, policy: str):
        import torch
        from dataclasses import asdict

        expected = ARM_POLICY[arm]
        if arm not in ARM_POLICY or policy != expected:
            raise ValueError("Unexpected policy request")
        if self.active_policy != policy or self.arm != arm:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            self.engine.revision = policy
            self.active_policy = policy
            self.arm = arm
        try:
            if arm == "base":
                with self.engine.policy.disable_adapter():
                    reply = self.engine.complete(request, seed=seed, call_index=index)
            else:
                reply = self.engine.complete(request, seed=seed, call_index=index)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            return {"error": "CUDA OutOfMemoryError"}
        result = asdict(reply)
        if result.get("policy") != policy:
            raise ValueError("Completion policy differs from the requested arm")
        return result


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows_now():
    path = OUTPUT / "episodes.jsonl"
    return [json.loads(line) for line in path.read_bytes().splitlines() if line] if path.exists() else []


def write_status(status: str, *, device=None, current=None):
    rows = rows_now()
    scored = [row for row in rows if row.get("reward") in (0, 1)]
    selection = json.loads(VALIDATION_SELECTION.read_bytes())
    slots = len(selection["tasks"]) * 4 * 2
    value = {
        "run_id": "step41-interim-eval-modal-t4",
        "status": status,
        "snapshot_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu": "NVIDIA T4",
        "precision": "FP16",
        "backend": "Modal CLI, one serialized T4 inference container",
        "checkpoint": checkpoint,
        "checkpoint_proof_sha256": sha_file(PROOF),
        "selection_sha256": MANIFEST_HASH,
        "tuned_policy": ARM_POLICY["tuned"],
        "completed_attempt_rows": len(rows),
        "scored_attempts": len(scored),
        "base_passes": sum(row["reward"] == 1 for row in scored if row.get("arm") == "base"),
        "tuned_passes": sum(row["reward"] == 1 for row in scored if row.get("arm") == "tuned"),
        "total_arm_slots": slots,
        "remaining_arm_slots": slots - len({(row["task"], row["seed"], row["arm"])
                                              for row in rows if row.get("reward") is not None
                                              or row.get("stop_reason") == "agent_timeout"}),
        "bundle_sha256": bundle_sha256,
        "profile": "theelamet10",
        "device": device,
        "current": current,
    }
    STATUS_PATH.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def record_manifest():
    from run_colab_step19_validation import attempts_remaining

    current_runtime = json.loads(RUNTIME_PATH.read_bytes())
    selection = json.loads(VALIDATION_SELECTION.read_bytes())
    value = {
        "run_id": "step41-interim-eval-modal-t4",
        "parent_run_id": "step41-interim-eval-colab-t4",
        "status": "prepared",
        "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "modal_profile": "theelamet10",
        "gpu": "T4",
        "precision": "FP16",
        "checkpoint": checkpoint,
        "checkpoint_proof_sha256": sha_file(PROOF),
        "checkpoint_adapter_sha256": sha_file(adapter_settings[0] / "adapter_model.safetensors"),
        "bundle_sha256": bundle_sha256,
        "base_revision": "0e60633b345b19ba9f56ed1fda197acd271e8546",
        "selection_sha256": MANIFEST_HASH,
        "runtime": current_runtime,
        "pending_slots_before_launch": sum(
            len(attempts_remaining(rows_now(), task["id"], seed, arm)) > 0
            for task in selection["tasks"] for seed in task["seeds"] for arm in ARM_POLICY
        ),
        "inference_only": True,
        "verifier_location": "local isolated WSL; no verifier data sent to Modal",
    }
    RUN_MANIFEST.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return value


@app.local_entrypoint()
def main(max_new_slots: int = 0):
    global ROOT, VALIDATION_SELECTION, OUTPUT, PROOF, RUNTIME_PATH, RUN_MANIFEST, STATUS_PATH
    global adapter_settings, checkpoint, bundle, bundle_sha256
    from kaggle_wsl_episode import ROOT, VALIDATION_SELECTION
    from run_colab_step19_validation import (
        audit,
        attempts_remaining,
        infrastructure_failure,
        package,
        select_checkpoint,
        sha,
    )
    from run_kaggle_step16_screen import keep_windows_awake, run_episode

    ROOT = ROOT
    OUTPUT = ROOT / "artifacts/step41-interim-eval/colab-fp16"
    PROOF = ROOT / "artifacts/train-20261205-modal31-launch/checkpoint-proof-00041.json"
    RUNTIME_PATH = OUTPUT / "runtime.json"
    RUN_MANIFEST = OUTPUT / "modal-run-manifest.json"
    STATUS_PATH = OUTPUT / "run-status.json"
    if not PROOF.is_file() or bundle_path is None:
        raise FileNotFoundError("Step 41 proof or frozen inference bundle is missing")
    adapter_settings, checkpoint = select_checkpoint(
        41, PROOF, json.loads(VALIDATION_SELECTION.read_bytes())
    )
    bundle, runtime = package(adapter_settings)
    bundle_sha256 = sha(bundle)
    if max_new_slots < 0:
        raise ValueError("--max-new-slots must be zero or positive")
    if sha_file(VALIDATION_SELECTION) != MANIFEST_HASH:
        raise ValueError("Frozen validation selection hash differs")
    manifest = record_manifest()
    pending = manifest["pending_slots_before_launch"]
    if pending == 0:
        print("No unattempted or retryable validation slots remain", flush=True)
        write_status("complete")
        return
    if max_new_slots:
        print(f"Diagnostic cap: {max_new_slots} previously untouched arm slots", flush=True)
    keep_windows_awake()
    write_status("starting")
    inference = Step41Inference()
    device = inference.device_info.remote()
    if (device.get("device_name") != "Tesla T4"
            or device.get("policy") != ARM_POLICY["tuned"]
            or device.get("adapter_file_sha256") != manifest["checkpoint_adapter_sha256"]
            or device.get("adapter_values_match_source_after_dtype_conversion") is not True):
        raise ValueError("Modal T4 device or Step 41 FP16 reload proof differs")
    manifest["status"] = "running"
    manifest["device"] = device
    manifest["started_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    RUN_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Loaded verified Step 41 policy on {device['device_name']}; preserving existing ledger", flush=True)
    write_status("running", device=device)

    previous = rows_now()
    failures = 0
    new_slots = 0
    try:
        for task in json.loads(VALIDATION_SELECTION.read_bytes())["tasks"]:
            for index, seed in enumerate(task["seeds"]):
                arms = ("base", "tuned") if index % 2 == 0 else ("tuned", "base")
                for arm in arms:
                    candidates = list(attempts_remaining(previous, task["id"], seed, arm))
                    for attempt in candidates:
                        if max_new_slots and new_slots >= max_new_slots:
                            return
                        policy = ARM_POLICY[arm]
                        print(f"{arm} {task['id']} seed={seed} attempt={attempt + 1}", flush=True)
                        current = {"task": task["id"], "seed": seed, "arm": arm,
                                   "attempt": attempt + 1}
                        write_status("running", device=device, current=current)
                        try:
                            row = run_episode(
                                None, task["id"], seed, policy, output_root=OUTPUT,
                                arm=arm, wall_limit=470,
                                inference_call=lambda request, episode_seed, call_index, requested_policy:
                                    inference.complete.remote(request, episode_seed, call_index,
                                                              arm, requested_policy),
                            )
                            audit(row, policy)
                        except (OSError, RuntimeError, TimeoutError, ValueError) as error:
                            row = {"task": task["id"], "seed": seed, "reward": None,
                                   "stop_reason": type(error).__name__,
                                   "errors": [str(error)[:240]]}
                        row.update(arm=arm, policy=policy, attempt=attempt + 1,
                                   backend="modal_t4", run_id="step41-interim-eval-modal-t4")
                        with (OUTPUT / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                        previous.append(row)
                        new_slots += 1
                        failures = failures + 1 if infrastructure_failure(row) else 0
                        write_status("running", device=device)
                        print(f"Recorded {row['stop_reason'] if row.get('reward') is None else 'scored'}; "
                              f"reward={row.get('reward')}", flush=True)
                        if failures >= 4:
                            raise RuntimeError("Four consecutive controller, verifier, or provider failures")
                        if row.get("reward") is not None or row.get("stop_reason") == "agent_timeout":
                            break
    except BaseException as error:
        manifest["status"] = "failed" if isinstance(error, Exception) else "interrupted"
        manifest["last_error"] = f"{type(error).__name__}: {str(error)[:400]}"
        raise
    else:
        manifest["status"] = "complete"
    finally:
        manifest["finished_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        RUN_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        write_status(manifest["status"], device=device)
        from summarize_colab_step19_validation import main as summarize

        summarize(OUTPUT)
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except AttributeError:
            pass
