"""Trusted initramfs supervisor. The OpenCode subprocess is unprivileged."""
import base64
import hmac
import json
import os
import secrets
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OUTPUT = sys.stdout
RPC_LOCK = threading.Lock()


def send(value):
    print("SPARK:" + json.dumps(value, ensure_ascii=True), file=OUTPUT, flush=True)


def stream_chunks(reply):
    choice = reply["choices"][0]
    message = choice["message"]
    core = {"id": reply["id"], "model": reply["model"], "object": "chat.completion.chunk",
            "created": int(time.time())}
    pieces = [{"role": "assistant"}]
    if message.get("content"):
        pieces.append({"content": message["content"]})
    if message.get("tool_calls"):
        pieces.append({"tool_calls": [dict(call, index=i) for i, call in enumerate(message["tool_calls"])]})
    for delta in pieces:
        yield dict(core, choices=[{"index": 0, "delta": delta, "finish_reason": None}])
    yield dict(core, choices=[{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
               usage=reply.get("usage"))


def agent(meta):
    workspace = Path("/workdir")
    subprocess.run(["/bin/busybox", "ifconfig", "lo", "up"], check=True)
    for path in [workspace, *workspace.rglob("*")]:
        os.chown(path, 65534, 65534, follow_symlinks=False)
    home = Path("/home/agent")
    home.mkdir(parents=True)
    home.chmod(0o700)
    os.chown(home, 65534, 65534)
    token = secrets.token_urlsafe(24)
    runtime = meta["runtime"]
    calls = 0
    available = runtime["episode_token_limit"]
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            nonlocal calls, available
            if (self.path != "/v1/chat/completions" or not hmac.compare_digest(
                    self.headers.get("Authorization", ""), f"Bearer {token}")):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 500000:
                    raise ValueError("request_size")
                request = json.loads(self.rfile.read(size))
                stream = request.pop("stream", False)
                request.pop("stream_options", None)
                with RPC_LOCK:
                    if calls >= runtime["action_limit"] or available <= 0 or errors:
                        raise ValueError("episode_limit")
                    request["max_completion_tokens"] = min(
                        int(request.get("max_completion_tokens") or request.get("max_tokens")
                            or runtime["turn_limit"]), runtime["turn_limit"], available)
                    send({"kind": "inference", "index": calls, "request": request})
                    line = sys.stdin.readline(750000)
                    answer = json.loads(line)
                    if answer.get("error"):
                        raise RuntimeError(answer["error"])
                    reply = answer["response"]
                    available -= reply["usage"]["completion_tokens"]
                    calls += 1
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in stream_chunks(reply):
                        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    data = json.dumps(reply).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                errors.append(type(error).__name__)
                self.send_error(500)

    env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
           "OPENCODE_CONFIG": "/fixture/opencode.json", "OPENCODE_CLIENT": "cli",
           "PYTHONPATH": "/opt/pydeps", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("AUTOUPDATE", "MODELS_FETCH", "DEFAULT_PLUGINS", "PROJECT_CONFIG",
                "EXTERNAL_SKILLS", "SHARE", "LSP_DOWNLOAD"):
        env[f"OPENCODE_DISABLE_{key}"] = "1"
    run_options = dict(stdin=subprocess.DEVNULL, cwd=workspace, env=env,
                       user=65534, group=65534, extra_groups=[])
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as listener:
        cfg = json.loads(Path("/fixture/opencode-template.json").read_bytes())
        cfg["agent"] = {"build": {"steps": runtime["action_limit"]}, "title": {"disable": True}}
        provider = cfg["provider"]["spark-local"]
        provider["options"] = {"baseURL": f"http://127.0.0.1:{listener.server_port}/v1", "apiKey": token}
        provider["models"]["spark"]["limit"] = {
            "context": runtime["opencode_context_limit"], "output": runtime["turn_limit"]}
        Path(env["OPENCODE_CONFIG"]).write_text(json.dumps(cfg))
        worker = threading.Thread(target=listener.serve_forever, daemon=True)
        worker.start()
        stdout = Path("/tmp/opencode.jsonl")
        exit_code = None
        try:
            with stdout.open("w") as events, Path("/tmp/opencode.stderr").open("w") as diagnostic:
                subprocess.run(["/usr/bin/bash", "/fixture/setup.sh"], stdout=diagnostic,
                               stderr=diagnostic, timeout=30, check=True, **run_options)
                proc = subprocess.run(
                    ["/bin/opencode", "run", "--pure", "--agent", "build", "--model",
                     "spark-local/spark", "--dir", str(workspace), "--format", "json",
                     Path("/fixture/instruction.md").read_text()],
                    stdout=events, stderr=diagnostic, timeout=runtime["agent_timeout_seconds"],
                    **run_options,
                )
                exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            errors.append("agent_timeout")
        except subprocess.CalledProcessError:
            errors.append("workspace_setup_failed")
        finally:
            listener.shutdown()
    files = {}
    size = 0
    for path in sorted(workspace.rglob("*")):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            errors.append("invalid_candidate_file")
            break
        size += info.st_size
        if size > 1000000 or len(files) >= 512:
            errors.append("candidate_too_large")
            break
        files[path.relative_to(workspace).as_posix()] = base64.b64encode(path.read_bytes()).decode()
    events = [json.loads(line) for line in stdout.read_text().splitlines()]
    step_usage = [event.get("part", {}).get("tokens", {}).get("output")
                  for event in events if event.get("type") == "step_finish"]
    send({"kind": "agent", "exit": exit_code, "calls": calls, "errors": errors,
          "native_errors": sum(event.get("type") == "error" for event in events),
          "stderr_tail": Path("/tmp/opencode.stderr").read_text(errors="replace")[-2000:],
          "step_output_tokens": step_usage,
          "tool_events": sum(event.get("type") == "tool_use" for event in events),
          "files": files})


def verify():
    logs = Path("/logs")
    logs.mkdir()
    logs.chmod(0o777)
    verifier_log = Path("/tmp/verifier.log")
    with verifier_log.open("w") as log:
        subprocess.run(["/usr/bin/bash", "/verifier/test.sh"], cwd="/workdir",
                       env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
                            "HOME": "/tmp", "TMPDIR": "/tmp", "SWE_PYTHONPATH": "/opt/pydeps"},
                       stdout=log, stderr=log, stdin=subprocess.DEVNULL, timeout=135,
                       check=True, user=65534, group=65534, extra_groups=[])
    receipt = logs / "verifier/reward.json"
    if receipt.is_symlink():
        raise ValueError("Unexpected verifier receipt link")
    send({"kind": "verifier", "result": json.loads(receipt.read_bytes()),
          "log_tail": verifier_log.read_text(errors="replace")[-4000:]})


try:
    meta = json.loads(Path("/fixture/meta.json").read_bytes())
    if meta["mode"] == "verify":
        verify()
    else:
        agent(meta)
except Exception as error:
    send({"kind": "guest_error", "error": type(error).__name__, "detail": str(error)[-1000:]})
