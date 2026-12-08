"""Run a native OpenCode episode and a separate verifier with a pipe-mediated model."""
from __future__ import annotations

import hmac
import argparse
import json
import os
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / ".cache/dataset-lf/tasks"
TOOLS = ROOT / ".cache/tools"
BASE = ROOT / "artifacts/kaggle-training-task-screen-20261203"
STEP19_BASE = ROOT / "artifacts/kaggle-step19-wsl-screen"
STEP19_SELECTION = ROOT / "artifacts/kaggle-step19-offline-train-20261204/selection.json"
STEP19_FRESH_BASE = ROOT / "artifacts/kaggle-step19-fresh50"
VALIDATION_BASE = ROOT / "artifacts/step19-interim-eval/colab-fp16"
VALIDATION_OUTPUTS = ("step41-interim-eval", "step64-interim-eval")
VALIDATION_SELECTION = VALIDATION_BASE.parent / "validation-manifest.json"


def load_selection(step19=False, fresh50=False):
    path = STEP19_FRESH_BASE / "selection.json" if fresh50 else STEP19_SELECTION if step19 else BASE / "selection.json"
    selected = json.loads(path.read_bytes())
    if step19 and not fresh50:
        selected["source_split_manifest_sha256"] = selected["split_sha256"]
        selected["task_selection"] = [
            {**row, "task_id": row["id"],
             "episodes": [{"seed": seed} for seed in row["seeds"]]}
            for row in selected["tasks"]
        ]
    return selected, path


def verify_inputs(task, row, selected):
    sys.path.insert(0, str(ROOT / "src"))
    from spark_opencode_rl.config import hash_file
    from spark_opencode_rl.data import digest_tree

    if hash_file(ROOT / "data/split_manifest.json") != selected["source_split_manifest_sha256"]:
        raise ValueError("Frozen split hash differs")
    actual = {
        "instruction_sha256": hash_file(task / "instruction.md"),
        "task_config_sha256": hash_file(task / "task.toml"),
        "environment_sha256": digest_tree(task / "environment"),
        "verifier_sha256": digest_tree(task / "tests"),
    }
    if any(row[name] != digest for name, digest in actual.items()):
        raise ValueError("Task payload differs from frozen selection")


def send(value):
    print(json.dumps(value, ensure_ascii=True, allow_nan=False), flush=True)


def common():
    return [str(TOOLS / "bwrap/usr/bin/bwrap"), "--unshare-all", "--die-with-parent",
            "--new-session", "--clearenv",
            "--ro-bind", "/usr/bin", "/usr/bin", "--ro-bind", "/usr/lib", "/usr/lib",
            "--ro-bind", "/usr/lib64", "/usr/lib64", "--ro-bind", "/usr/share", "/usr/share",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--tmpfs", "/tmp", "--tmpfs", "/home",
            "--dir", "/home/smoke", "--dev", "/dev", "--proc", "/proc",
            "--setenv", "HOME", "/home/smoke", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "TZ", "UTC",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--ro-bind", str(TOOLS / "pydeps"), "/opt/pydeps",
            "--setenv", "PYTHONPATH", "/opt/pydeps",
            "--chdir", "/workdir"]


def chunks(response):
    choice = response["choices"][0]
    message = choice["message"]
    base = {key: response[key] for key in ("id", "model")}
    base.update(object="chat.completion.chunk", created=int(time.time()))
    yield dict(base, choices=[dict(index=0, delta={"role": "assistant"}, finish_reason=None)])
    if message.get("content"):
        yield dict(base, choices=[dict(index=0, delta={"content": message["content"]},
                                       finish_reason=None)])
    if message.get("tool_calls"):
        calls = [dict(call, index=i) for i, call in enumerate(message["tool_calls"])]
        yield dict(base, choices=[dict(index=0, delta={"tool_calls": calls}, finish_reason=None)])
    yield dict(base, choices=[dict(index=0, delta={}, finish_reason=choice["finish_reason"])],
               usage=response.get("usage"))


def episode(task, seed, output, runtime, *, model_name="Spark X2.6 1.7B step 16 FP16"):
    output.mkdir(parents=True)
    start = time.monotonic()
    secret = secrets.token_urlsafe(32)
    lock = threading.Lock()
    calls = []
    errors = []
    token_budget = runtime["episode_token_limit"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def body(self, status, value):
            payload = json.dumps(value, ensure_ascii=True).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            nonlocal token_budget
            if self.path != "/v1/chat/completions" or not hmac.compare_digest(
                self.headers.get("Authorization", ""), f"Bearer {secret}"
            ):
                self.body(403, {"error": {"message": "Invalid endpoint or episode key"}})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2_000_000:
                    raise ValueError("request size")
                request = json.loads(self.rfile.read(size))
                stream = request.pop("stream", False)
                request.pop("stream_options", None)
                with lock:
                    if len(calls) >= runtime["action_limit"] or token_budget <= 0 or errors:
                        raise ValueError("episode limit or failed model call")
                    index = len(calls)
                    requested = request.get("max_completion_tokens") or request.get("max_tokens")
                    request["max_completion_tokens"] = min(
                        requested if type(requested) is int and requested > 0 else runtime["turn_limit"],
                        runtime["turn_limit"], token_budget,
                    )
                    send({"event": "inference", "request": request, "seed": seed, "index": index})
                    reply = json.loads(sys.stdin.readline())
                    if "error" in reply:
                        raise RuntimeError(reply["error"])
                    response = reply["response"]
                    token_budget -= response["usage"]["completion_tokens"]
                    calls.append({
                        "index": index, "usage": response["usage"], "policy": reply["policy"],
                        "finish_reason": response["choices"][0]["finish_reason"],
                        "seconds": reply["elapsed_seconds"],
                    })
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in chunks(response):
                        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self.body(200, response)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:
                errors.append(str(error)[:240])
                self.body(500, {"error": {"message": "Model call unavailable"}})

    with tempfile.TemporaryDirectory(prefix="spark-wsl-episode-") as directory:
        session = Path(directory)
        candidate = session / "candidate"
        verify_logs = session / "verify"
        shutil.copytree(task / "environment/workdir", candidate)
        verify_logs.mkdir()
        shared = common()
        with (output / "setup.log").open("w") as log:
            subprocess.run(shared + ["--bind", str(candidate), "/workdir",
                                      "--ro-bind", str(task / "environment/setup.sh"), "/setup.sh",
                                      "--", "/bin/bash", "/setup.sh"],
                           stdout=log, stderr=subprocess.STDOUT, timeout=30, check=True)
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as listener:
            worker = threading.Thread(target=listener.serve_forever, daemon=True)
            worker.start()
            cfg = json.loads((ROOT / "configs/opencode.local.json").read_text())
            cfg["agent"]["build"]["steps"] = runtime["action_limit"]
            cfg["agent"]["title"] = {"disable": True}
            provider = cfg["provider"]["spark-local"]
            provider["options"] = {"baseURL": f"http://127.0.0.1:{listener.server_port}/v1",
                                   "apiKey": secret}
            provider["models"]["spark"].update(
                name=model_name,
                limit={"context": runtime["opencode_context_limit"], "output": runtime["turn_limit"]},
            )
            config = session / "opencode.json"
            config.write_text(json.dumps(cfg), encoding="utf-8")
            agent = shared + ["--share-net", "--bind", str(candidate), "/workdir",
                              "--ro-bind", str(TOOLS / "oc/opencode"), "/opt/opencode",
                              "--ro-bind", str(config), "/opt/opencode.json",
                              "--setenv", "OPENCODE_CONFIG", "/opt/opencode.json",
                              "--setenv", "OPENCODE_CLIENT", "cli"]
            for key in ("AUTOUPDATE", "MODELS_FETCH", "DEFAULT_PLUGINS", "SHARE",
                        "PROJECT_CONFIG", "EXTERNAL_SKILLS", "LSP_DOWNLOAD"):
                agent += ["--setenv", f"OPENCODE_DISABLE_{key}", "1"]
            exit_code = None
            timed_out = False
            try:
                with (output / "opencode.jsonl").open("w") as events, (
                    output / "opencode.stderr").open("w") as stderr:
                    completed = subprocess.run(
                        agent + ["--", "/opt/opencode", "--print-logs", "--log-level", "INFO",
                                 "run", "--pure", "--agent", "build",
                                 "--model", "spark-local/spark", "--format", "json", "--dir",
                                 "/workdir", (task / "instruction.md").read_text(encoding="utf-8")],
                        stdin=subprocess.DEVNULL, stdout=events, stderr=stderr,
                        timeout=runtime["agent_timeout_seconds"],
                    )
                    exit_code = completed.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                listener.shutdown()
                worker.join(timeout=8)
        # A generation may still be in flight after OpenCode reaches its wall limit.
        # Snapshot the already recorded calls before the next controller command.
        calls = list(calls)
        reward = None
        verifier = None
        verifier_error = None
        safe = True
        for path in candidate.rglob("*"):
            info = path.lstat()
            if not (stat.S_ISDIR(info.st_mode) or
                    (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
                safe = False
                break
        if safe:
            from spark_opencode_rl.broker import candidate_patch

            (output / "candidate.diff").write_text(
                candidate_patch(task / "environment/workdir", candidate), encoding="utf-8",
            )
        try:
            events = [json.loads(line) for line in (output / "opencode.jsonl").read_text().splitlines()
                      if line.strip()]
        except (OSError, ValueError):
            events = []
        native_error = any(event.get("type") == "error" for event in events)
        if exit_code == 0 and calls and not errors and not native_error and safe:
            with (output / "verifier.log").open("w") as log:
                try:
                    subprocess.run(
                        shared + ["--ro-bind", str(candidate), "/workdir",
                                  "--ro-bind", str(task / "tests"), "/verifier",
                                  "--bind", str(verify_logs), "/logs", "--setenv", "SWE_PYTHONPATH",
                                  "/opt/pydeps", "--", "/bin/bash", "/verifier/test.sh"],
                        stdout=log, stderr=subprocess.STDOUT, timeout=135, check=True,
                    )
                    verifier = json.loads((verify_logs / "verifier/reward.json").read_text())
                    if not verifier.get("verifier_error") and verifier.get("reward") in (0, 1):
                        reward = verifier["reward"]
                    else:
                        verifier_error = "invalid_verifier_receipt"
                except (subprocess.SubprocessError, OSError, ValueError) as error:
                    verifier_error = type(error).__name__
                    errors.append("verifier unavailable")
        if reward is not None:
            reason = "scored"
        elif not safe:
            reason = "invalid_candidate"
        elif verifier_error:
            reason = verifier_error
        elif errors:
            reason = "provider_error"
        elif timed_out:
            reason = "agent_timeout"
        elif native_error or exit_code != 0:
            reason = "opencode_error"
        else:
            reason = "no_model_calls"
        result = {"task": task.name, "seed": seed, "reward": reward, "opencode_exit": exit_code,
                  "errors": errors, "calls": calls, "elapsed_seconds": time.monotonic() - start,
                  "verifier": verifier, "safe_candidate": safe, "native_error": native_error,
                  "native_tool_events": sum(event.get("type") == "tool_use" for event in events),
                  "replay": "unmeasured", "stop_reason": reason}
        pending = output / "result.tmp"
        pending.write_text(json.dumps(result, indent=2) + "\n")
        pending.replace(output / "result.json")
        send({"event": "result", "result": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id")
    parser.add_argument("seed", type=int)
    parser.add_argument("folder")
    parser.add_argument("--step19", action="store_true")
    parser.add_argument("--fresh50", action="store_true")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--validation-output", choices=VALIDATION_OUTPUTS)
    args = parser.parse_args()
    task_id, seed, folder = args.task_id, args.seed, args.folder
    if Path(folder).name != folder or folder in ("", ".", ".."):
        raise ValueError("Output folder must be a single path component")
    if args.validation_output and not args.validation:
        raise ValueError("A validation output requires the frozen validation split")
    validation_base = (ROOT / "artifacts" / args.validation_output / "colab-fp16"
                       if args.validation_output else VALIDATION_BASE)
    if args.validation:
        selected = json.loads(VALIDATION_SELECTION.read_bytes())
        runtime = json.loads((validation_base / "runtime.json").read_bytes())
        selected["runtime"] = runtime["rollout"]
        selected["source_split_manifest_sha256"] = selected["parent_split_sha256"]
        selected["task_selection"] = [
            {**row, "task_id": row["id"], "episodes": [{"seed": seed} for seed in row["seeds"]]}
            for row in selected["tasks"]
        ]
    else:
        selected, _ = load_selection(args.step19, args.fresh50)
    task = next(row for row in selected["task_selection"] if row["task_id"] == task_id)
    expected_split = "validation" if args.validation else "train"
    if task["split"] != expected_split or seed not in {item["seed"] for item in task["episodes"]}:
        raise ValueError("Task and seed must match the frozen training manifest")
    if socket.if_nameindex() != [(1, "lo")]:
        raise RuntimeError("The episode supervisor requires a loopback-only network namespace")
    verify_inputs(TASKS / task_id, task, selected)
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    base = validation_base if args.validation else STEP19_FRESH_BASE if args.fresh50 else STEP19_BASE if args.step19 else BASE
    step = 19 if args.step19 or args.fresh50 else 16
    model_name = "Spark X2.6 1.7B" if args.validation else f"Spark X2.6 1.7B step {step} FP16"
    episode(TASKS / task_id, seed, base / folder, selected["runtime"],
            model_name=model_name)


if __name__ == "__main__":
    main()
