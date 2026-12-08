"""Screen frozen train tasks with step-19 Spark through isolated native OpenCode."""
from __future__ import annotations

import base64
import binascii
import difflib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path, PurePosixPath

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/spark-step19-offline-screen")
RUN_ID = "kaggle-step19-offline-train-20261204"
KERNEL_WALL_BUDGET_SECONDS = 42600
MIN_EPISODE_START_BUDGET_SECONDS = 420
MAX_REPLACEMENT_SEEDS = 2
MAX_ADAPTIVE_ROUNDS = 24


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n")
    os.replace(temporary, path)


def find_unique(filename: str) -> Path:
    candidates = sorted(path for path in INPUT.rglob(filename) if path.is_file())
    if len(candidates) != 1:
        raise ValueError(f"Expected one Kaggle input {filename}; found {len(candidates)}")
    return candidates[0]


def tree_digest(root: Path) -> str:
    entries = []
    visible = set()
    for path in sorted(root.rglob("*"), key=lambda item: tuple(
            part.lower() for part in item.relative_to(root).parts)):
        relative = path.relative_to(root)
        key = tuple(part.lower() for part in relative.parts)
        if key in visible:
            raise ValueError(f"Case-colliding input path: {relative.as_posix()}")
        visible.add(key)
        if path.is_symlink():
            raise ValueError(f"Symlink is not allowed in input tree: {relative.as_posix()}")
        if path.is_file():
            entries.append((relative.as_posix(), sha256_file(path)))
    if not entries:
        raise ValueError(f"Empty input tree: {root}")
    return hashlib.sha256(canonical_json(entries)).hexdigest()


def load_inputs():
    selection_path = find_unique("selection.json")
    resource_path = find_unique("resources-manifest.json")
    selection = json.loads(selection_path.read_bytes())
    resources = json.loads(resource_path.read_bytes())
    if (selection["run_id"] != RUN_ID or selection["status"] != "prepared_not_run"
            or selection["purpose"] != "fp16_train_split_screen"
            or selection["planned_episodes"] != 164
            or resources["run_id"] != RUN_ID
            or resources["selection_sha256"] != sha256_file(selection_path)
            or resources["policy"] != selection["policy"]
            or resources["split_sha256"] != selection["split_sha256"]):
        raise ValueError("Frozen Kaggle run manifests disagree")
    if any(row["split"] != "train" for row in selection["tasks"]):
        raise ValueError("The task screen must use training split only")
    if len(selection["tasks"]) != 41 or len({row["id"] for row in selection["tasks"]}) != 41:
        raise ValueError("Unexpected task count or duplicate task IDs")

    resource_root = resource_path.parent
    for item in resources["runtime_files"]:
        path = resource_root / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Trusted runtime file hash differs: {item['path']}")
    expected_verifiers = {row["task_id"]: row["verifier_sha256"] for row in resources["verifiers"]}
    if expected_verifiers != {row["id"]: row["verifier_sha256"] for row in selection["tasks"]}:
        raise ValueError("Verifier inventory differs from the frozen train selection")
    verifier_root = resource_root / "verifiers"
    for task_id, expected in expected_verifiers.items():
        if tree_digest(verifier_root / task_id / "tests") != expected:
            raise ValueError(f"Private verifier hash differs for {task_id}")

    adapter_path = find_unique("adapter_model.safetensors")
    adapter_config = find_unique("adapter_config.json")
    if (sha256_file(adapter_path) != selection["adapter_file_sha256"]
            or sha256_file(adapter_config) != selection["adapter_config_sha256"]):
        raise ValueError("Step-19 adapter files differ from the frozen checkpoint")
    agent_input_dirs = sorted(path for path in INPUT.rglob("agent-inputs") if path.is_dir())
    if len(agent_input_dirs) != 1:
        raise ValueError(f"Expected one agent-input tree; found {len(agent_input_dirs)}")
    agent_root = agent_input_dirs[0]
    for row in selection["tasks"]:
        task = agent_root / row["id"]
        if not (task / "instruction.md").is_file() or not (task / "environment/setup.sh").is_file():
            raise ValueError(f"Incomplete public task input: {row['id']}")
        if tree_digest(task / "environment") != row["environment_sha256"]:
            raise ValueError(f"Public environment hash differs: {row['id']}")
        if sha256_file(task / "instruction.md") != row["instruction_sha256"]:
            raise ValueError(f"Task instruction hash differs: {row['id']}")
    runtime_root = resource_root / "runtime"
    return selection, resources, adapter_path, agent_root, verifier_root, runtime_root


def install_python_runtime() -> None:
    from importlib.metadata import PackageNotFoundError, version

    pins = (("transformers", "4.57.1"), ("peft", "0.18.1"))
    try:
        needed = any(version(name) != target for name, target in pins)
    except PackageNotFoundError:
        needed = True
    if needed:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--retries", "1",
             "--timeout", "12", "transformers==4.57.1", "peft==0.18.1", "accelerate>=1.10.1"],
            check=True, timeout=240,
        )


def load_policy(selection: dict, adapter_path: Path, *, tpu_device=None):
    install_python_runtime()
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    if tpu_device is None:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f"Expected exactly one visible CUDA GPU; found {torch.cuda.device_count()}")
        device_name = torch.cuda.get_device_name(0)
        if "T4" not in device_name.upper():
            raise RuntimeError(f"Expected a Kaggle T4 on GPU 0; found {device_name}")
    else:
        import torch_xla.runtime as xr

        if xr.device_type() != "TPU":
            raise RuntimeError("Expected an actual TPU device")
        device_name = "TPU"

    from spark_opencode_rl.model import REPOSITORY, REVISION, adapter_hash, verify_snapshot
    from spark_opencode_rl.provider import SparkChat

    step = selection.get("checkpoint_step", 19)
    if (type(step) is not int or step < 1 or selection["base_revision"] != REVISION
            or selection["policy"].split(":", 1)[0] != str(step)):
        raise ValueError("The selected policy differs from the frozen Spark checkpoint")
    snapshot = Path(snapshot_download(
        REPOSITORY, revision=REVISION,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.py"],
    ))
    verify_snapshot(snapshot)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16 if tpu_device is not None else torch.float16,
        attn_implementation="eager", device_map={"": "cpu" if tpu_device is not None else 0},
    )
    source_state = load_file(str(adapter_path), device="cpu")
    source_digest = hashlib.sha256()
    for name, tensor in sorted(source_state.items()):
        cpu = tensor.detach().contiguous().cpu()
        source_digest.update(name.encode() + b"\0")
        source_digest.update(str((tuple(cpu.shape), cpu.dtype)).encode() + b"\0")
        source_digest.update(cpu.view(torch.uint8).numpy().tobytes())
    expected_source_hash = selection["policy"].split(":", 1)[1]
    if source_digest.hexdigest() != expected_source_hash:
        raise ValueError("Adapter tensor contents differ from the sealed source policy")

    policy = PeftModel.from_pretrained(
        base, str(adapter_path.parent), is_trainable=False, autocast_adapter_dtype=False,
    ).eval()
    loaded_state = get_peft_model_state_dict(policy)
    if set(loaded_state) != set(source_state):
        raise ValueError("Loaded adapter tensor names differ from the sealed checkpoint")
    for name, source_tensor in source_state.items():
        loaded_tensor = loaded_state[name].detach().cpu()
        expected_tensor = source_tensor.to(dtype=loaded_tensor.dtype)
        if tuple(loaded_tensor.shape) != tuple(expected_tensor.shape) or not torch.equal(
                loaded_tensor, expected_tensor):
            raise ValueError(f"Loaded adapter values differ after runtime dtype conversion: {name}")
    runtime_hash = adapter_hash(policy)
    actual_policy = f"{step}-{'tpu-bf16' if tpu_device is not None else 'fp16'}:{runtime_hash}"
    if tpu_device is not None:
        policy.to(tpu_device)
    runtime = selection["runtime"]
    engine = SparkChat(
        policy, tokenizer, revision=actual_policy,
        context_limit=runtime["model_context_limit"],
        turn_limit=runtime["turn_limit"],
        enable_thinking=runtime["thinking"],
        reasoning_effort=runtime["reasoning_effort"],
    )
    if tpu_device is None:
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
    return engine, {
        "device_name": device_name,
        "visible_cuda_device_count": torch.cuda.device_count(),
        "device_total_memory_bytes": (torch.cuda.get_device_properties(0).total_memory if tpu_device is None else None),
        "model_dtype": str(next(policy.parameters()).dtype),
        "model_device": str(next(policy.parameters()).device),
        "base_revision": REVISION,
        "source_policy": selection["policy"],
        "policy": actual_policy,
        "adapter_file_sha256": sha256_file(adapter_path),
        "source_adapter_tensor_hash": source_digest.hexdigest(),
        "runtime_adapter_tensor_hash": runtime_hash,
        "runtime_dtype_conversion": str(next(policy.parameters()).dtype),
        "adapter_values_match_source_after_dtype_conversion": True,
        "model_load_finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def make_overlay_base(root: Path, task_root: Path, instruction: str, runtime: dict,
                      config_template: Path) -> None:
    (root / "fixture").mkdir(parents=True)
    (root / "workdir").mkdir(parents=True)
    shutil.copytree(task_root / "environment/workdir", root / "workdir",
                    dirs_exist_ok=True, symlinks=False)
    shutil.copy2(task_root / "environment/setup.sh", root / "fixture/setup.sh")
    shutil.copy2(config_template, root / "fixture/opencode-template.json")
    (root / "fixture/instruction.md").write_text(instruction, encoding="utf-8")
    (root / "fixture/meta.json").write_text(json.dumps({
        "mode": "agent", "runtime": runtime,
    }, ensure_ascii=False) + "\n", encoding="utf-8")


def safe_candidate(files: object) -> tuple[dict[str, bytes], str | None]:
    if not isinstance(files, dict) or len(files) > 512:
        return {}, "candidate_file_count"
    candidate: dict[str, bytes] = {}
    total = 0
    for name, encoded in files.items():
        if not isinstance(name, str) or "\\" in name or not isinstance(encoded, str):
            return {}, "candidate_path_or_encoding"
        path = PurePosixPath(name)
        if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
            return {}, "candidate_path_escape"
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            return {}, "candidate_base64"
        total += len(data)
        if total > 1_000_000:
            return {}, "candidate_size"
        candidate[path.as_posix()] = data
    return candidate, None


def write_candidate(root: Path, candidate: dict[str, bytes]) -> None:
    root.mkdir(parents=True)
    for name, data in candidate.items():
        target = root / PurePosixPath(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o644)


def candidate_diff(initial: Path, candidate: dict[str, bytes], output: Path) -> None:
    old = {}
    for path in sorted(initial.rglob("*")):
        if path.is_file() and not path.is_symlink():
            old[path.relative_to(initial).as_posix()] = path.read_bytes()
    lines = []
    for name in sorted(set(old) | set(candidate)):
        before, after = old.get(name), candidate.get(name)
        if before == after:
            continue
        try:
            old_text = before.decode("utf-8").splitlines(keepends=True) if before is not None else []
            new_text = after.decode("utf-8").splitlines(keepends=True) if after is not None else []
        except UnicodeDecodeError:
            lines.extend([f"binary change: {name}\n"])
            continue
        lines.extend(difflib.unified_diff(old_text, new_text, fromfile=f"a/{name}",
                                          tofile=f"b/{name}"))
    output.write_text("".join(lines), encoding="utf-8")


def add_verifier_overlay(root: Path, candidate: dict[str, bytes], tests_root: Path) -> None:
    (root / "fixture").mkdir(parents=True)
    (root / "verifier").mkdir(parents=True)
    (root / "fixture/meta.json").write_text('{"mode":"verify"}\n', encoding="utf-8")
    write_candidate(root / "workdir", candidate)
    shutil.copytree(tests_root, root / "verifier", dirs_exist_ok=True, symlinks=False)


def run_episode(task_row: dict, seed: int, group_id: str, selection: dict, agent_root: Path,
                verifier_root: Path, config_template: Path, engine, runtime_build, *, runtime_precision="FP16") -> dict:
    from kaggle_vm_transport import run_guest
    import torch

    task_id = task_row["id"]
    task_root = agent_root / task_id
    episode_dir = OUTPUT / "episodes" / task_id / group_id / str(seed)
    episode_dir.mkdir(parents=True, exist_ok=True)
    trace_path = episode_dir / "inference.jsonl"
    trace_path.write_text("", encoding="utf-8")
    started = time.perf_counter()
    calls = []
    trace_errors = []
    runtime = selection["runtime"]

    def on_request(message: dict) -> dict:
        index = int(message["index"])
        if index != len(calls) or index >= runtime["action_limit"]:
            raise ValueError("OpenCode inference call index is outside the episode contract")
        request = message["request"]
        reply = engine.complete(request, seed=seed, call_index=index)
        sampled = reply.sample
        usage = reply.response["usage"]
        if (reply.policy != engine.revision
                or len(sampled.prompt_ids) != usage["prompt_tokens"]
                or len(sampled.output_ids) != usage["completion_tokens"]
                or len(sampled.logprobs) != usage["completion_tokens"]
                or any(not math.isfinite(value) or value > 0 for value in sampled.logprobs)):
            trace_errors.append("token_id_or_logprob_alignment")
            raise ValueError("Captured token IDs and sampled log probabilities failed validation")
        record = {
            "index": index,
            "policy": reply.policy,
            "request_sha256": hashlib.sha256(canonical_json(request)).hexdigest(),
            "usage": usage,
            "finish_reason": reply.response["choices"][0]["finish_reason"],
            "prompt_ids": list(sampled.prompt_ids),
            "output_ids": list(sampled.output_ids),
            "sampled_logprobs": list(sampled.logprobs),
            "prefill_seconds": reply.prefill_seconds,
            "decode_seconds": reply.decode_seconds,
            "generation_seconds": reply.elapsed_seconds,
            "parsed_tool_names": [
                call["function"]["name"]
                for call in reply.response["choices"][0]["message"].get("tool_calls", [])
            ],
        }
        with trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        calls.append(record)
        return {"response": reply.response}

    agent_guest = None
    agent_error = None
    agent_started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="agent-root-", dir=episode_dir) as directory:
            overlay = Path(directory) / "root"
            overlay.mkdir()
            make_overlay_base(overlay, task_root,
                              (task_root / "instruction.md").read_text(encoding="utf-8"),
                              runtime, config_template)
            agent_guest = run_guest(
                runtime_build[0], runtime_build[1], runtime_build[2], overlay, on_request,
                timeout=450,
            )
    except Exception as error:
        agent_error = type(error).__name__
    agent_seconds = time.perf_counter() - agent_started

    result = {
        "task_id": task_id,
        "group_id": group_id,
        "seed": seed,
        "policy": selection["policy"],
        "runtime_policy": engine.revision,
        "runtime_precision": runtime_precision,
        "split": task_row["split"],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scored": False,
        "reward": None,
        "status": "unscored",
        "reason": None,
        "calls": len(calls),
        "tool_names": [name for call in calls for name in call["parsed_tool_names"]],
        "output_tokens": sum(call["usage"]["completion_tokens"] for call in calls),
        "prompt_tokens": sum(call["usage"]["prompt_tokens"] for call in calls),
        "generation_seconds": sum(call["generation_seconds"] for call in calls),
        "prefill_seconds": sum(call["prefill_seconds"] for call in calls),
        "decode_seconds": sum(call["decode_seconds"] for call in calls),
        "agent_wall_seconds": agent_seconds,
        "replay": "unmeasured",
        "trace_errors": trace_errors,
        "trace_sha256": sha256_file(trace_path),
    }
    if agent_guest is None:
        result["reason"] = agent_error or "guest_no_receipt"
    elif agent_guest.get("kind") != "agent":
        result["reason"] = agent_guest.get("error", agent_guest.get("kind", "guest_error"))
        result["guest_diagnostic"] = agent_guest.get("detail")
    elif agent_guest.get("errors") or agent_guest.get("exit") != 0 or agent_guest.get("native_errors"):
        result["reason"] = ",".join(agent_guest.get("errors", [])) or (
            "opencode_native_error" if agent_guest.get("native_errors") else "opencode_nonzero_exit"
        )
        result["native_errors"] = agent_guest.get("native_errors")
        result["tool_events"] = agent_guest.get("tool_events")
        result["guest_diagnostic"] = agent_guest.get("stderr_tail")
    elif trace_errors or not calls:
        result["reason"] = "inference_capture_invalid" if trace_errors else "no_model_calls"
    else:
        candidate, reason = safe_candidate(agent_guest.get("files"))
        if reason:
            result["reason"] = reason
        else:
            result["native_errors"] = agent_guest.get("native_errors", 0)
            result["tool_events"] = agent_guest.get("tool_events", 0)
            candidate_dir = episode_dir / "candidate"
            write_candidate(candidate_dir, candidate)
            candidate_diff(task_root / "environment/workdir", candidate, episode_dir / "candidate.diff")
            verify_started = time.perf_counter()
            verify_guest = None
            verify_error = None
            try:
                with tempfile.TemporaryDirectory(prefix="verifier-root-", dir=episode_dir) as directory:
                    overlay = Path(directory) / "root"
                    overlay.mkdir()
                    add_verifier_overlay(overlay, candidate, verifier_root / task_id / "tests")
                    verify_guest = run_guest(
                        runtime_build[0], runtime_build[1], runtime_build[2], overlay,
                        lambda _message: {"error": "unexpected_verifier_inference"},
                        timeout=180,
                    )
            except Exception as error:
                verify_error = type(error).__name__
            result["verifier_wall_seconds"] = time.perf_counter() - verify_started
            if verify_guest is None or verify_guest.get("kind") != "verifier":
                result["reason"] = verify_error or (
                    verify_guest.get("error", "verifier_unavailable") if verify_guest else "verifier_unavailable"
                )
                result["verifier_receipt"] = verify_guest
            else:
                receipt = verify_guest.get("result", {})
                reward = receipt.get("reward")
                result["verifier_log_tail"] = verify_guest.get("log_tail", "")
                if (receipt.get("verifier_error") or reward not in (0, 0.0, 1, 1.0)
                        or verify_guest.get("error")):
                    result["reason"] = "invalid_verifier_receipt"
                    result["verifier_receipt"] = receipt
                else:
                    result["scored"] = True
                    result["reward"] = int(reward)
                    result["status"] = "scored"
                    result["reason"] = None
                    result["verifier_receipt"] = receipt
                    result["verifier_log_tail"] = verify_guest.get("log_tail", "")
            shutil.rmtree(candidate_dir, ignore_errors=True)

    if runtime_precision == "FP16":
        torch.cuda.synchronize(0)
        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
        result["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
    result["episode_wall_seconds"] = time.perf_counter() - started
    result["generation_tokens_per_second"] = (
        result["output_tokens"] / result["generation_seconds"]
        if result["generation_seconds"] > 0 else None
    )
    result["trace_sha256"] = sha256_file(trace_path)
    atomic_json(episode_dir / "receipt.json", result)
    return result


def summary(episodes: list[dict], selection: dict, status: str) -> dict:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for episode in episodes:
        grouped.setdefault((episode["task_id"], episode["group_id"]), []).append(episode)
    group_rows = []
    group_order = lambda item: (item[0][0], 0 if item[0][1] == "initial" else 1,
                                int(item[0][1].split("-")[-1])
                                if item[0][1].startswith("adaptive-") else 0)
    for (task_id, group_id), rows in sorted(grouped.items(), key=group_order):
        scored = [row for row in rows if row["scored"]]
        rewards = [row["reward"] for row in scored[:4]]
        complete = len(rewards) == 4
        passed = sum(rewards)
        group_rows.append({
            "task_id": task_id, "group_id": group_id,
            "attempted": len(rows), "scored": len(scored),
            "rewards": rewards,
            "status": "mixed" if complete and 0 < passed < 4
            else "all_pass" if complete and passed == 4
            else "all_fail" if complete and passed == 0
            else "incomplete",
            "mean_reward": (passed / 4) if complete else None,
        })
    task_rows = []
    for task in selection["tasks"]:
        rows = [row for row in group_rows if row["task_id"] == task["id"]]
        task_rows.append({
            "task_id": task["id"], "prior_status": task["prior_status"],
            "groups": rows,
        })
    group_counts = {name: sum(row["status"] == name for row in group_rows)
                    for name in ("mixed", "all_pass", "all_fail", "incomplete")}
    return {
        "run_id": RUN_ID,
        "status": status,
        "purpose": "exploratory_fp16_train_split_native_opencode_task_screen",
        "policy": selection["policy"],
        "runtime_policy": episodes[0]["runtime_policy"] if episodes else None,
        "runtime_precision": "FP16",
        "base_revision": selection["base_revision"],
        "split_sha256": selection["split_sha256"],
        "selection_sha256": sha256_file(find_unique("selection.json")),
        "planned_base_tasks": len(selection["tasks"]),
        "planned_base_episodes": selection["planned_episodes"],
        "attempted": len(episodes),
        "scored": sum(row["scored"] for row in episodes),
        "passes": sum(row["reward"] == 1 for row in episodes if row["scored"]),
        "unscored": sum(not row["scored"] for row in episodes),
        "mixed_groups": group_counts["mixed"],
        "group_counts": group_counts,
        "optimizer_steps": 0,
        "effective_loss_tokens": 0,
        "replay": "unmeasured",
        "runtime": selection["runtime"],
        "tasks": task_rows,
        "episodes": episodes,
    }


def seed_for(task_id: str, group_id: str, index: int, used: set[int]) -> int:
    salt = 0
    while True:
        token = f"{RUN_ID}:{task_id}:{group_id}:{index}:{salt}".encode()
        seed = int.from_bytes(hashlib.sha256(token).digest()[:4], "big")
        if seed not in used:
            return seed
        salt += 1


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    deadline = started + KERNEL_WALL_BUDGET_SECONDS
    run_state = {"run_id": RUN_ID, "status": "preflight", "started_utc":
                 time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "kvm_present": Path("/dev/kvm").exists(),
                 "nvidia_smi": None}
    atomic_json(OUTPUT / "run-state.json", run_state)
    all_episodes: list[dict] = []
    selection = None
    try:
        selection, resources, adapter_path, agent_root, verifier_root, runtime_root = load_inputs()
        runtime_src = runtime_root / "src"
        runtime_scripts = runtime_root / "scripts"
        config_template = runtime_root / "configs/opencode.local.json"
        if not config_template.is_file():
            raise FileNotFoundError("OpenCode configuration template is missing")
        sys.path.insert(0, str(runtime_src))
        sys.path.insert(0, str(runtime_scripts))

        from kaggle_vm_probe import OPEN_CODE, SHA256 as OPENCODE_SHA256
        from kaggle_vm_transport import build_runtime
        import torch

        run_state.update({
            "status": "loading_step19_policy",
            "resources_manifest_sha256": sha256_file(find_unique("resources-manifest.json")),
            "selection_sha256": sha256_file(find_unique("selection.json")),
            "adapter_file_sha256": sha256_file(adapter_path),
            "opencode_version": selection["runtime"]["opencode_version"],
            "opencode_release_sha256": OPENCODE_SHA256,
            "opencode_release_url": OPEN_CODE,
        })
        try:
            run_state["nvidia_smi"] = subprocess.run(
                ["nvidia-smi", "-L"], text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=15, check=True,
            ).stdout.strip()
        except Exception as error:
            run_state["nvidia_smi"] = type(error).__name__
        atomic_json(OUTPUT / "run-state.json", run_state)

        load_started = time.perf_counter()
        engine, device_receipt = load_policy(selection, adapter_path)
        load_seconds = time.perf_counter() - load_started
        run_state.update({"status": "building_isolated_guest", "device": device_receipt,
                          "model_load_seconds": load_seconds,
                          "runtime": selection["runtime"]})
        atomic_json(OUTPUT / "run-state.json", run_state)

        with tempfile.TemporaryDirectory(prefix="spark-kaggle-vm-", dir="/kaggle/working") as temp:
            scratch = Path(temp)
            scratch.chmod(0o755)
            guest_script = runtime_scripts / "kaggle_vm_guest.py"
            vm_started = time.perf_counter()
            kernel_path, base_archive = build_runtime(scratch, guest_script)
            vm_seconds = time.perf_counter() - vm_started
            runtime_build = (scratch, kernel_path, base_archive)
            run_state.update({"status": "running_screen", "vm_build_seconds": vm_seconds})
            atomic_json(OUTPUT / "run-state.json", run_state)

            def execute(task_row: dict, group_id: str, seed: int) -> dict:
                remaining = deadline - time.perf_counter()
                if remaining < MIN_EPISODE_START_BUDGET_SECONDS:
                    raise TimeoutError("screen_wall_budget")
                result = run_episode(task_row, seed, group_id, selection, agent_root,
                                     verifier_root, config_template, engine, runtime_build)
                result["remaining_budget_seconds_after"] = max(0, deadline - time.perf_counter())
                all_episodes.append(result)
                current = summary(all_episodes, selection, "running")
                atomic_json(OUTPUT / "summary.json", current)
                print(
                    f"SCREEN {len(all_episodes)} task={task_row['id']} group={group_id} "
                    f"seed={seed} status={result['status']} reward={result['reward']} "
                    f"calls={result['calls']} seconds={result['episode_wall_seconds']:.1f} "
                    f"groups_mixed={current['mixed_groups']}",
                    flush=True,
                )
                return result

            smoke_passed = False
            for task_index, task_row in enumerate(selection["tasks"]):
                used = set(task_row["seeds"])
                for seed in task_row["seeds"]:
                    try:
                        execute(task_row, "initial", seed)
                    except TimeoutError:
                        break
                scored = [row for row in all_episodes
                          if row["task_id"] == task_row["id"] and row["group_id"] == "initial"
                          and row["scored"]]
                replacement_index = 0
                while len(scored) < 4 and replacement_index < MAX_REPLACEMENT_SEEDS:
                    try:
                        replacement = seed_for(task_row["id"], "replacement", replacement_index, used)
                        used.add(replacement)
                        result = execute(task_row, "initial", replacement)
                    except TimeoutError:
                        break
                    if result["scored"]:
                        scored.append(result)
                    replacement_index += 1
                if task_index == 0:
                    smoke_passed = len(scored) >= 4
                    run_state.update({
                        "smoke_gate": "passed" if smoke_passed else "failed",
                        "smoke_task": task_row["id"],
                        "smoke_scored": len(scored),
                    })
                    atomic_json(OUTPUT / "run-state.json", run_state)
                    if not smoke_passed:
                        run_state["status"] = "smoke_gate_failed"
                        run_state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                        atomic_json(OUTPUT / "run-state.json", run_state)
                        atomic_json(OUTPUT / "summary.json",
                                    summary(all_episodes, selection, "smoke_gate_failed"))
                        print("SMOKE_GATE_FAILED; remaining task screen was not started", flush=True)
                        return
                if time.perf_counter() >= deadline - MIN_EPISODE_START_BUDGET_SECONDS:
                    break

            if not smoke_passed:
                run_state["status"] = "smoke_gate_failed"
                atomic_json(OUTPUT / "run-state.json", run_state)
                return

            # Adaptive extension is train-split-only. Add a fresh full group only after a
            # completed mixed group; tied groups do not receive more screening budget.
            extension_stop_reason = "round_limit"
            for round_index in range(1, MAX_ADAPTIVE_ROUNDS + 1):
                latest = {}
                groups = summary(all_episodes, selection, "running")["tasks"]
                for task_entry in groups:
                    completed = [g for g in task_entry["groups"] if g["status"] in
                                 ("mixed", "all_pass", "all_fail")]
                    if completed and completed[-1]["status"] == "mixed":
                        latest[task_entry["task_id"]] = completed[-1]
                if not latest:
                    extension_stop_reason = "no_latest_mixed_groups"
                    break
                schedule = sorted(
                    latest.items(),
                    key=lambda item: (abs(item[1]["mean_reward"] - 0.5), item[0]),
                )
                round_complete = True
                for task_id, _group in schedule:
                    if time.perf_counter() >= deadline - MIN_EPISODE_START_BUDGET_SECONDS:
                        round_complete = False
                        break
                    task_row = next(row for row in selection["tasks"] if row["id"] == task_id)
                    group_id = f"adaptive-{round_index:02d}"
                    used = set(task_row["seeds"])
                    used.update(row["seed"] for row in all_episodes if row["task_id"] == task_id)
                    for index in range(4):
                        try:
                            seed = seed_for(task_id, group_id, index, used)
                            execute(task_row, group_id, seed)
                            used.add(seed)
                        except TimeoutError:
                            round_complete = False
                            break
                if not round_complete:
                    extension_stop_reason = "wall_budget"
                    break
            final_summary = summary(all_episodes, selection, "running")
            initial_complete = sum(
                any(group["group_id"] == "initial" and group["status"] in
                    ("mixed", "all_pass", "all_fail") for group in task["groups"])
                for task in final_summary["tasks"]
            )
            time_limited = (time.perf_counter() >= deadline - MIN_EPISODE_START_BUDGET_SECONDS
                            or extension_stop_reason == "wall_budget")
            final_status = (
                "partial_time_budget" if time_limited and initial_complete < len(selection["tasks"])
                else "base_groups_incomplete" if initial_complete < len(selection["tasks"])
                else "partial_time_budget" if time_limited
                else "completed"
            )

        final = summary(all_episodes, selection, final_status)
        final["adaptive_round_limit"] = MAX_ADAPTIVE_ROUNDS
        final["adaptive_stop_reason"] = extension_stop_reason
        final["complete_initial_groups"] = initial_complete
        final["screen_wall_seconds"] = time.perf_counter() - started
        final["model_load_seconds"] = load_seconds
        final["vm_build_seconds"] = vm_seconds
        final["device"] = device_receipt
        atomic_json(OUTPUT / "summary.json", final)
        run_state.update({
            "status": final_status,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "screen_wall_seconds": final["screen_wall_seconds"],
            "attempted": final["attempted"],
            "scored": final["scored"],
            "mixed_groups": final["mixed_groups"],
        })
    except Exception as error:
        run_state.update({
            "status": "failed",
            "error_type": type(error).__name__,
            "error_message": str(error)[:1000],
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        if selection is not None:
            atomic_json(OUTPUT / "summary.json", summary(all_episodes, selection, "failed"))
        print(f"SCREEN_FAILED {type(error).__name__}: {str(error)[:500]}", flush=True)
    atomic_json(OUTPUT / "run-state.json", run_state)
    if selection is not None and not (OUTPUT / "summary.json").exists():
        atomic_json(OUTPUT / "summary.json", summary(all_episodes, selection, run_state["status"]))
    print(json.dumps(run_state, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
