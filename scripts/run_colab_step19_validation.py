"""Run paired FP16 validation with Colab inference and local WSL isolation."""
from __future__ import annotations

import base64
import argparse
import hashlib
import json
import math
import queue
import subprocess
import threading
import time
import zipfile
from pathlib import Path

from kaggle_wsl_episode import ROOT, TASKS, VALIDATION_BASE, VALIDATION_SELECTION, verify_inputs
from run_kaggle_step16_screen import STEP19_FP16_POLICY, keep_windows_awake, run_episode

SESSION = "spark-step19-validation"
CLI = ["wsl.exe", "-d", "Ubuntu", "--exec", "bash", "scripts/colab-step19-cli.sh"]
ARM_POLICY = {"base": "base-fp16:0e60633b345b19ba9f56ed1fda197acd271e8546", "tuned": STEP19_FP16_POLICY}
MANIFEST_HASH = "8454037c8f6ae980ce920838a98569e2aed4d1cd5f6a271ac488c36495958ac7"
CHECKPOINT64 = "train-20261205-pool100-16k49/checkpoints/00064-00175"
CHECKPOINT41 = "train-20261205-modal31/checkpoints/00041-00113"


def select_checkpoint(step, proof_path, selection):
    global SESSION, VALIDATION_BASE
    from safetensors.torch import load_file
    import torch

    proof = json.loads(proof_path.read_bytes())
    base_revision = ARM_POLICY["base"].split(":", 1)[1]
    checkpoint = {41: CHECKPOINT41, 64: CHECKPOINT64}[step]
    if (proof.get("checkpoint_path") != checkpoint or proof.get("optimizer_step") != step
            or proof.get("base_revision") != base_revision
            or not all(proof.get(key) is True for key in ("separate_process_reload", "optimizer_lineage_verified",
                                                        "optimizer_loaded_on_cpu", "cpu_rng_restored"))):
        raise ValueError(f"Step {step} requires an independently verified training checkpoint")
    archive = ROOT / "artifacts"
    if step == 41:
        archive /= "train-20261205-modal31-launch/status-after-stop"
    adapter = archive / checkpoint / "adapter"
    weights = adapter / "adapter_model.safetensors"
    if sha(weights) != proof["adapter_file_sha256"]:
        raise ValueError(f"Step {step} adapter differs from the independently verified checkpoint")

    heldout = {t["codebase"] for t in selection["tasks"]}
    split = {"source_split_manifest_sha256": selection["parent_split_sha256"]}
    for task in selection["tasks"]:
        if task["source_split"] not in {"train", "new_train"}:
            raise ValueError("Interim validation expects train-source validation tasks")
        verify_inputs(TASKS / task["id"], task, split)
    for ledger in (ROOT / "artifacts").glob("train-*/**/episodes.jsonl"):
        for line in ledger.read_bytes().splitlines():
            row = json.loads(line)
            if row["task_id"].split("--", 1)[0] in heldout:
                raise ValueError(f"Validation codebase appears in training: {row['task_id']}")
    SESSION = f"spark-step{step}-validation"
    VALIDATION_BASE = ROOT / f"artifacts/step{step}-interim-eval/colab-fp16"
    digest = hashlib.sha256()
    for name, tensor in sorted(load_file(weights, device="cpu").items()):
        half = tensor.to(dtype=torch.float16).contiguous()
        digest.update(name.encode() + b"\0" + str((tuple(half.shape), half.dtype)).encode() + b"\0")
        digest.update(half.view(torch.uint8).numpy().tobytes())
    ARM_POLICY["tuned"] = f"{step}-fp16:{digest.hexdigest()}"
    settings = {"policy": proof["policy"], "base_revision": proof["base_revision"],
                "adapter_file_sha256": proof["adapter_file_sha256"],
                "adapter_config_sha256": sha(adapter / "adapter_config.json")}
    return (adapter, settings), checkpoint


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def colab(*args, timeout=180):
    result = subprocess.run([*CLI, *args], cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        lines = [line.strip() for line in (result.stdout + "\n" + result.stderr).splitlines() if line.strip()]
        raise RuntimeError(f"Colab {args[0]} failed: {' '.join(lines[-3:])[:550]}")
    return result.stdout


def allocate():
    for index in range(2):
        try:
            colab("new", "-s", SESSION, "--gpu", "T4", timeout=100)
            return
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            try:
                current = colab("status", "-s", SESSION, timeout=20)
            except (RuntimeError, subprocess.TimeoutExpired):
                current = ""
            if "Hardware: T4" in current:
                return
            if index or (isinstance(error, RuntimeError) and not any(
                    mark in str(error).lower()
                    for mark in ("503", "service unavailable", "capacity", "temporarily"))):
                raise
            print("Colab allocation did not return a session. Retrying once after 20 seconds.", flush=True)
            time.sleep(20)


def current_session_ready():
    try:
        return "Hardware: T4" in colab("status", "-s", SESSION, timeout=20)
    except (RuntimeError, subprocess.TimeoutExpired):
        return False


class ColabKernel:
    def __init__(self):
        self.process = None
        self.messages = None

    def start(self):
        command = ["wsl.exe", "-d", "Ubuntu", "--exec", "bash", "scripts/colab-step19-bridge.sh", SESSION]
        with (VALIDATION_BASE / "bridge.stderr.log").open("a", encoding="utf-8") as log:
            self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=log, text=True, encoding="utf-8")
        self.messages = queue.Queue()
        process, messages = self.process, self.messages

        def read_replies():
            for line in process.stdout:
                messages.put(line)
            messages.put(None)

        threading.Thread(target=read_replies, daemon=True).start()

    def result(self, code, *, timeout=180):
        if self.process is None or self.process.poll() is not None:
            self.close()
            self.start()
        try:
            self.process.stdin.write(json.dumps({"code": code, "timeout": timeout}) + "\n")
            self.process.stdin.flush()
            line = self.messages.get(timeout=timeout + 20)
        except (OSError, queue.Empty) as error:
            self.close()
            raise RuntimeError("Colab kernel bridge stopped responding") from error
        if line is None:
            self.close()
            raise RuntimeError("Colab kernel bridge exited")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def close(self):
        if self.process is None:
            return
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait(timeout=10)
        self.process = None


def package(adapter_settings=None):
    artifacts = ROOT / "artifacts"
    launch_dir = artifacts / "kaggle-step19-offline-task-screen-launch"
    launch = json.loads((launch_dir / "launch-manifest.json").read_bytes())
    resources = artifacts / "kaggle-step19-offline-screen-resources-upload"
    manifest_path = resources / "resources-manifest.json"
    if sha(manifest_path) != launch["resource_manifest_sha256"]:
        raise ValueError("Frozen source manifest differs")
    pins = {row["path"]: row["sha256"] for row in json.loads(manifest_path.read_bytes())["runtime_files"]}
    source_dir = artifacts / "kaggle-step19-offline-private-upload"
    selection = source_dir / "selection.json"
    if sha(selection) != launch["selection_sha256"]:
        raise ValueError("Frozen checkpoint selection differs")
    frozen = json.loads(selection.read_bytes())
    checkpoint = {"adapter_model.safetensors": frozen["adapter_file_sha256"],
                  "adapter_config.json": frozen["adapter_config_sha256"]}
    runner = (launch_dir / "remote-a-v2/spark-step19-offline-task-screen.py").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(runner).hexdigest() != launch["corrected_runner_sha256"]:
        raise ValueError("Frozen Spark loader differs")
    if adapter_settings:
        source_dir, new_settings = adapter_settings
        frozen = frozen | new_settings
        checkpoint = {"adapter_model.safetensors": frozen["adapter_file_sha256"],
                      "adapter_config.json": frozen["adapter_config_sha256"]}
        # Reuse the exact Step 19 loader with the source step and runtime identity changed.
        step = frozen["policy"].split(":", 1)[0].encode("ascii")
        for old, new in ((b'!= "19"):', b'!= "%s"):' % step),
                         (b'f"19-fp16:{runtime_hash}"', b'f"%s-fp16:{runtime_hash}"' % step),
                         (b'not the frozen step-19 Spark checkpoint', b'not the verified step-%s Spark checkpoint' % step),
                         (b'the sealed step-19 source policy', b'the sealed step-%s source policy' % step)):
            if runner.count(old) != 1:
                raise ValueError("Checkpoint loader cannot be derived from the frozen source")
            runner = runner.replace(old, new)
    target = VALIDATION_BASE / "inference-only.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in ("__init__.py", "config.py", "model.py", "provider.py", "traces.py"):
            member = f"spark_opencode_rl/{name}"
            relative = f"runtime/src/{member}"
            path = resources / relative
            if sha(path) != pins[relative]:
                raise ValueError(f"Frozen source differs: {member}")
            archive.write(path, member)
        for name, digest in checkpoint.items():
            path = source_dir / name
            if sha(path) != digest:
                raise ValueError("Sealed adapter differs")
            archive.write(path, f"adapter/{name}")
        archive.writestr("loader.py", runner)
        archive.writestr("model-settings.json", json.dumps({key: frozen[key] for key in (
            "policy", "base_revision", "runtime", "adapter_file_sha256", "adapter_config_sha256")}))
    return target, frozen["runtime"]


def kernel_transfer(kernel, bundle, remote):
    offset = 0
    with bundle.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            payload = base64.b64encode(chunk).decode("ascii")
            code = f"""
import base64, json
from pathlib import Path
target = Path({remote!r})
with target.open({'wb' if offset == 0 else 'r+b'!r}) as output:
    output.seek({offset})
    output.write(base64.b64decode({payload!r}, validate=True))
    end = output.tell()
print('SPARK_RESULT '+json.dumps(end))
"""
            for attempt in range(3):
                try:
                    end = kernel.result(code, timeout=35)
                    break
                except (RuntimeError, subprocess.TimeoutExpired):
                    if attempt == 2:
                        raise
                    print(f"Retrying bundle offset {offset}", flush=True)
            offset += len(chunk)
            if end != offset:
                raise RuntimeError("Colab inference bundle transfer was incomplete")
            if offset % (8 * 1024 * 1024) == 0:
                print(f"Transferred {offset // (1024 * 1024)} MiB of inference bundle", flush=True)


def bootstrap(kernel, bundle):
    remote = f"/content/{SESSION}-inference.zip"
    checksum = sha(bundle)
    kernel_transfer(kernel, bundle, remote)
    return kernel.result(f"""
import base64, gc, hashlib, json, sys, zipfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
bundle = Path({remote!r})
with bundle.open('rb') as stream:
    if hashlib.file_digest(stream, 'sha256').hexdigest() != {checksum!r}:
        raise ValueError('Inference bundle hash differs')
root = Path({f"/content/{SESSION}-runtime"!r})
with zipfile.ZipFile(bundle) as archive:
    archive.extractall(root)
sys.path.insert(0, str(root))
import loader
settings = json.loads((root / 'model-settings.json').read_bytes())
spark_screen_engine, device = loader.load_policy(settings, root / 'adapter/adapter_model.safetensors')
if spark_screen_engine.revision != {ARM_POLICY["tuned"]!r}:
    raise ValueError('Unexpected FP16 policy')
arm = 'tuned'
def prepare_arm(name, revision):
    global arm
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    arm = name
    spark_screen_engine.revision = revision
    return {{'policy': revision, 'free_cuda_bytes': torch.cuda.mem_get_info(0)[0]}}
def respond(engine, request, seed, index):
    import torch
    try:
        if arm == 'base':
            with engine.policy.disable_adapter():
                return asdict(engine.complete(request, seed=seed, call_index=index))
        return asdict(engine.complete(request, seed=seed, call_index=index))
    except torch.cuda.OutOfMemoryError:
        pass
    gc.collect()
    torch.cuda.empty_cache()
    return {{'error': 'CUDA OutOfMemoryError'}}
spark_screen_runtime = SimpleNamespace(respond=respond)
print('SPARK_RESULT '+json.dumps(device))
""", timeout=450)


def audit(row, policy):
    if row["reward"] is None:
        return
    if row["reward"] not in (0, 1) or row["verifier"]["reward"] != row["reward"]:
        raise ValueError("Invalid validation reward")
    path = VALIDATION_BASE / row["folder"] / "inference.jsonl"
    records = path.read_bytes().splitlines()
    for line, call in zip(records, row["calls"], strict=True):
        actual = json.loads(line)
        sample, usage = actual["sample"], actual["response"]["usage"]
        if (actual["policy"] != policy or call["policy"] != policy or call["usage"] != usage
                or len(sample["prompt_ids"]) != usage["prompt_tokens"]
                or len(sample["output_ids"]) != usage["completion_tokens"]
                or len(sample["logprobs"]) != usage["completion_tokens"]
                or not all(math.isfinite(x) for x in sample["logprobs"])):
            raise ValueError("Invalid validation capture")
    if not records:
        raise ValueError("Validation capture is empty")


def infrastructure_failure(row):
    if row["reward"] is not None or row.get("stop_reason") == "agent_timeout":
        return False
    if any("OutOfMemoryError" in error for error in row.get("errors", ())):
        return False  # Prompt-specific failures have an independent per-seed retry cap.
    return True


def attempts_remaining(previous, task, seed, arm, interrupted_pair=None):
    tried = [r for r in previous if (r["task"], r["seed"], r["arm"]) == (task, seed, arm)]
    if any(r["reward"] is not None or r.get("stop_reason") == "agent_timeout" for r in tried):
        return range(0)
    limit = 4 if (task, seed) == interrupted_pair else 2
    return range(len(tried), limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--step41-proof", type=Path)
    checkpoints.add_argument("--step64-proof", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--retry-colab-interruption", nargs=2, metavar=("TASK", "SEED"),
                        help="Restore the two attempts per arm lost to a recorded Colab disconnect")
    args = parser.parse_args()
    if sha(VALIDATION_SELECTION) != MANIFEST_HASH:
        raise ValueError("Frozen validation manifest differs")
    selection = json.loads(VALIDATION_SELECTION.read_bytes())
    if len(selection["tasks"]) != 10 or any(row["split"] != "validation" for row in selection["tasks"]):
        raise ValueError("Expected ten validation tasks")
    proof_path = args.step41_proof or args.step64_proof
    adapter_settings = None
    if proof_path:
        step = 41 if args.step41_proof else 64
        adapter_settings, checkpoint = select_checkpoint(step, proof_path, selection)
    VALIDATION_BASE.mkdir(parents=True, exist_ok=True)
    records = VALIDATION_BASE / "episodes.jsonl"
    previous = [json.loads(line) for line in records.read_bytes().splitlines()] if records.exists() else []
    interrupted_pair = None
    if args.retry_colab_interruption:
        task_id, seed_text = args.retry_colab_interruption
        interrupted_pair = task_id, int(seed_text)
        recorded = [row for row in previous if (row["task"], row["seed"]) == interrupted_pair
                    and row["attempt"] <= 2]
        if ({(row["arm"], row["attempt"]) for row in recorded}
                != {(arm, attempt) for arm in ARM_POLICY for attempt in (1, 2)}
                or not all(infrastructure_failure(row) for row in recorded)
                or not any("kernel transport error" in error.lower()
                           for row in recorded for error in row.get("errors", ()) or ())):
            raise ValueError("Expected four interrupted attempts and a recorded kernel transport error")
        print(f"Retrying {task_id} seed={seed_text} after recorded Colab disconnect", flush=True)
    pending = sum(len(attempts_remaining(previous, task["id"], seed, arm, interrupted_pair)) > 0
                  for task in selection["tasks"] for seed in task["seeds"] for arm in ARM_POLICY)
    if not pending:
        print("No unattempted or retryable validation slots remain", flush=True)
        return
    print(f"Preserving {len(previous)} existing attempts. Remaining or retryable slots: {pending}", flush=True)
    bundle, runtime = package(adapter_settings)
    runtime_path = VALIDATION_BASE / "runtime.json"
    frozen_config = {"precision": "FP16", "rollout": runtime,
        "gpu": "Tesla T4", "selection_sha256": MANIFEST_HASH,
        "arm_policy": ARM_POLICY, "max_attempts_per_arm_and_seed": 2}
    if adapter_settings:
        frozen_config.update(checkpoint=checkpoint, checkpoint_proof_sha256=sha(proof_path),
                             paired_base="rerun in same runtime")
    if runtime_path.exists() and json.loads(runtime_path.read_bytes()) != frozen_config:
        raise ValueError("Existing evaluation runtime does not match the frozen configuration")
    runtime_path.write_text(json.dumps(frozen_config, indent=2) + "\n", encoding="utf-8")
    if args.prepare_only:
        print(f"Prepared {pending} slots; bundle SHA-256 {sha(bundle)}", flush=True)
        return
    keep_windows_awake()
    if not current_session_ready():
        allocate()
    kernel = ColabKernel()
    try:
        device = bootstrap(kernel, bundle)
        (VALIDATION_BASE / "device.json").write_text(json.dumps(device, indent=2) + "\n", encoding="utf-8")
        print(f"Loaded both arms on {device['device_name']} FP16", flush=True)
        failures = 0
        for task in selection["tasks"]:
            for index, seed in enumerate(task["seeds"]):
                arms = ("base", "tuned") if index % 2 == 0 else ("tuned", "base")
                for arm in arms:
                    for attempt in attempts_remaining(previous, task["id"], seed, arm, interrupted_pair):
                        policy = ARM_POLICY[arm]
                        print(f"{arm} {task['id']} seed={seed} attempt={attempt + 1}", flush=True)
                        try:
                            ready = kernel.result(f"print('SPARK_RESULT '+json.dumps(prepare_arm({arm!r}, {policy!r})))", timeout=35)
                            if ready["policy"] != policy:
                                raise ValueError("Unexpected active arm")
                            row = run_episode(kernel, task["id"], seed, policy, output_root=VALIDATION_BASE,
                                              arm=arm, wall_limit=440)
                            audit(row, policy)
                            row["free_cuda_bytes_at_start"] = ready["free_cuda_bytes"]
                        except (OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as error:
                            row = {"task": task["id"], "seed": seed, "reward": None,
                                   "stop_reason": type(error).__name__}
                        row.update(arm=arm, policy=policy, attempt=attempt + 1)
                        if (task["id"], seed) == interrupted_pair:
                            row["retry_reason"] = "colab_session_interruption"
                        with records.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                        failures = failures + 1 if infrastructure_failure(row) else 0
                        if failures >= 4:
                            raise RuntimeError("Four consecutive controller, verifier or provider failures")
                        if row["reward"] is not None or row["stop_reason"] == "agent_timeout":
                            break
    finally:
        kernel.close()
        if current_session_ready():
            print(colab("stop", "-s", SESSION, timeout=45), flush=True)
        from summarize_colab_step19_validation import main as summarize
        summarize(VALIDATION_BASE)


if __name__ == "__main__":
    main()
