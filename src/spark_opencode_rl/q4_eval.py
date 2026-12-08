"""Detached, single-GPU Q4 checkpoint benchmark using native OpenCode and Harbor."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import socket
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from urllib.parse import urlsplit

from starlette.requests import Request

from .config import atomic_write, canonical_json, hash_file
from .evaluate import paired_summary
from .harbor_tasks import SMOKE_TASK, stage_task, verify_packaged_split

RUN_ID = "eval-20261207-step41-q4"
ARM_SCALE = {"base": 0.0, "tuned": 1.0}
CONTEXT = 32768
PARALLEL = 4
TURN_LIMIT = 8192
AGENT_SECONDS = 300
HARD_SECONDS = 10800
WORKSPACE_IMAGE = "im-OOULkwi6D30u7l8vUDVThU"
MODEL_FILES = Path("/opt/eval-model")
TASKS = Path("/opt/eval-tasks")
BASE_HASH = "7abd9859c10924be3c583945456fa9b25d0569484876105a7b7376f7938fffb7"
ADAPTERS = {
    19: ("step19-f32.gguf", "17b012dbc7e04cc76f2237ba4f599d6b5cdc09925265829dc5738fb045a89efe"),
    41: ("step41-f32.gguf", "7ea75cc702894bf3d1bf4db9d66ec3a628d8fb2019ba36b1073b3b16a6989471"),
    64: ("step64-f32.gguf", "7b276ab591eeeaf60933088ecc528de4efef5ba1bae022297562d5744a5db592"),
}
TEMPLATE_HASH = "480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929"
MANIFEST_HASH = "af6a48f7c10c6ec8591730a2cddfa159d9fe106ed7a5e899ee785ebda29f1e73"
TASK_PAYLOAD_HASH = "d20f6b599b5ad7f59eb400bd3d0bff7441c26d8b75bc48b17b08a77e0da6e266"


def seed_for(task: str, call: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{RUN_ID}:{task}:{call}".encode()).digest()[:4], "big") & 0x7fffffff


def template_kwargs(thinking: bool) -> dict:
    return {"enable_thinking": True, "reasoning_effort": "high"} if thinking else {"enable_thinking": False}


@dataclass
class Session:
    arm: str
    task: str
    launched: int = 0
    active: bool = False
    calls: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def proxy_app(engine_url: str, sessions: dict[str, Session], client, *, thinking: bool,
              arms: tuple[str, ...]):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse
    import httpx

    proxy = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @proxy.post("/v1/chat/completions")
    async def complete(request: Request):
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        session = sessions.get(token)
        if session is None or session.arm not in arms:
            return JSONResponse({"error": "Unknown evaluation session"}, status_code=401)
        if session.active:
            return JSONResponse({"error": "One active model request per session"}, status_code=429)
        content = await request.body()
        if len(content) > 2_000_000:
            return JSONResponse({"error": "Oversized model request"}, status_code=413)
        try:
            body = json.loads(content)
        except ValueError:
            return JSONResponse({"error": "Malformed model request"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            return JSONResponse({"error": "Expected chat messages"}, status_code=400)
        if session.active or sessions.get(token) is not session:
            return JSONResponse({"error": "Evaluation session unavailable"}, status_code=409)
        payload = {key: body[key] for key in ("messages", "tools", "tool_choice", "parallel_tool_calls")
                   if key in body}
        streaming = body.get("stream") is True
        payload.update(model="spark", stream=streaming, max_tokens=TURN_LIMIT,
                       chat_template_kwargs=template_kwargs(thinking), seed=seed_for(session.task, session.launched),
                       lora=[{"id": 0, "scale": ARM_SCALE[session.arm]}],
                       temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, repeat_penalty=1.0)
        if streaming:
            payload["stream_options"] = {"include_usage": True}
        session.launched += 1
        session.active = True
        started = time.monotonic()
        meta = {"finish_reason": None, "usage": None, "reasoning_seen": False, "tool_calls_seen": False}

        def observe(item):
            if item.get("error"):
                session.errors.append("llama.cpp reported a completion error")
            if item.get("usage"):
                meta["usage"] = {k: item["usage"][k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                                 if k in item["usage"]}
            for choice in item.get("choices", ()):
                message = choice.get("delta", choice.get("message", {}))
                meta["reasoning_seen"] |= bool(message.get("reasoning_content"))
                meta["tool_calls_seen"] |= bool(message.get("tool_calls"))
                if choice.get("finish_reason"):
                    meta["finish_reason"] = choice["finish_reason"]

        def finish():
            session.active = False
            session.calls.append(meta | {"seconds": round(time.monotonic() - started, 3)})

        try:
            reply = await client.send(client.build_request("POST", engine_url + "/v1/chat/completions",
                                                           json=payload), stream=True)
        except (httpx.HTTPError, asyncio.CancelledError) as error:
            if not isinstance(error, asyncio.CancelledError):
                session.errors.append(type(error).__name__)
            finish()
            if isinstance(error, asyncio.CancelledError):
                raise
            return JSONResponse({"error": "Inference unavailable"}, status_code=502)
        if reply.is_error or not streaming:
            try:
                raw = await reply.aread()
                if reply.is_error:
                    session.errors.append(f"llama.cpp HTTP {reply.status_code}")
                    return JSONResponse({"error": "Inference request failed"}, status_code=reply.status_code)
                item = json.loads(raw)
                observe(item)
                return JSONResponse(item)
            finally:
                await reply.aclose()
                finish()

        async def events():
            try:
                async for line in reply.aiter_lines():
                    if line.startswith("data: {"):
                        observe(json.loads(line[6:]))
                    yield line + "\n"
            except (httpx.HTTPError, ValueError) as error:
                session.errors.append(type(error).__name__)
                raise
            finally:
                try:
                    await reply.aclose()
                finally:
                    finish()

        return StreamingResponse(events(), media_type="text/event-stream")

    return proxy


def assert_checkpoint_inputs(adapter: Path, adapter_hash: str) -> dict:
    for path, expected in ((Path("/opt/weights/base.gguf"), BASE_HASH),
                           (adapter, adapter_hash),
                           (MODEL_FILES / "chat_template.jinja", TEMPLATE_HASH)):
        if hash_file(path) != expected:
            raise ValueError(f"Artifact hash mismatch: {path.name}")
    audit = verify_packaged_split(TASKS, MANIFEST_HASH, "test")
    if audit["task_count"] != 30 or audit["payload_sha256"] != TASK_PAYLOAD_HASH:
        raise ValueError("Frozen test set changed")
    return audit


def run_engine(log: Path, adapter: Path, *, thinking: bool, tuned_only: bool) -> subprocess.Popen:
    engine = Path("/opt/llama-server-path").read_text().strip()
    libs = Path("/opt/llama-lib-path").read_text().strip()
    command = [engine, "--model", "/opt/weights/base.gguf", "--alias", "spark",
               "--lora", str(adapter),
               "--host", "127.0.0.1", "--port", "18080", "--no-ui", "--no-context-shift",
               "--ctx-size", str(CONTEXT * PARALLEL), "--parallel", str(PARALLEL), "--no-kv-unified",
               "--n-gpu-layers", "all", "--flash-attn", "on", "--cache-ram", "0",
               "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--batch-size", "2048",
               "--ubatch-size", "512", "--threads", "4", "--threads-batch", "4",
               "--jinja", "--chat-template-file", str(MODEL_FILES / "chat_template.jinja"),
               "--chat-template-kwargs", json.dumps(template_kwargs(thinking)),
               "--reasoning", "on" if thinking else "off",
               "--reasoning-format", "deepseek", "--reasoning-budget", "-1", "--verbosity", "4"]
    if not tuned_only:
        command.append("--lora-init-without-apply")
    with log.open("wb") as output:
        return subprocess.Popen(command, env=os.environ | {
            "LD_LIBRARY_PATH": f"{libs}:{os.environ.get('LD_LIBRARY_PATH', '')}"
        }, stdout=output, stderr=subprocess.STDOUT)


async def engine_preflight(engine, client, engine_url: str, log: Path, *, thinking: bool,
                           arms: tuple[str, ...], adapter: Path) -> dict:
    import httpx

    for _ in range(120):
        if engine.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {engine.returncode}: "
                               f"{log.read_text(encoding='utf-8', errors='replace')[-1400:]}")
        try:
            response = await client.get(engine_url + "/health", timeout=2)
            if response.is_success:
                break
        except httpx.HTTPError:
            pass
        await asyncio.sleep(1)
    else:
        raise TimeoutError("llama-server did not become ready")

    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                  text=True).strip()
    gpu_layers = re.search(rb"offloaded (\d+)/(\d+) layers to GPU", log.read_bytes())
    if "L40S" not in gpu or len(gpu.splitlines()) != 1 or not gpu_layers or gpu_layers[1] != gpu_layers[2]:
        raise RuntimeError("One L40S with all model layers offloaded is required")
    slots = (await client.get(engine_url + "/slots")).raise_for_status().json()
    if len(slots) != PARALLEL or {slot["n_ctx"] for slot in slots} != {CONTEXT}:
        raise RuntimeError("Wrong GPU server context per slot")

    req = {"messages": [{"role": "user", "content": "What is 31 times 12?"}],
           "chat_template_kwargs": template_kwargs(thinking)}
    template = (await client.post(engine_url + "/apply-template", json=req)).raise_for_status().json()["prompt"]
    expected_suffix = "<think>" if thinking else "</think>"
    if (not template.rstrip().endswith(expected_suffix)
            or ("thinking_effort=high" in template) != thinking):
        raise RuntimeError("Spark's rendered thinking instructions or prefix disagree with the requested mode")

    if arms == ("tuned",):
        adapters = (await client.get(engine_url + "/lora-adapters")).raise_for_status().json()
        if (len(adapters) != 1 or adapters[0]["id"] != 0 or adapters[0]["scale"] != 1.0
                or Path(adapters[0]["path"]).name != adapter.name):
            raise RuntimeError("Expected only the pinned adapter at scale 1")
    probes = {}
    for arm in arms:
        req = {"prompt": template, "n_predict": 1, "n_probs": 8, "seed": 41,
               "temperature": 1.0, "top_k": 0, "lora": [{"id": 0, "scale": ARM_SCALE[arm]}]}
        response = (await client.post(engine_url + "/completion", json=req)).raise_for_status().json()
        probes[arm] = response.get("completion_probabilities")
    if not all(probes.values()):
        raise RuntimeError("Missing token distribution for an enabled inference arm")
    if "base" in probes and probes["base"] == probes["tuned"]:
        raise RuntimeError("LoRA did not produce a distinct token distribution")
    evidence = {"gpu": gpu, "layers_on_gpu": int(gpu_layers[1]), "contexts": [s["n_ctx"] for s in slots],
                "rendered_high_thinking": thinking, "rendered_thinking_enabled": thinking,
                "verified_generation_suffix": expected_suffix, "probed_arms": list(arms)}
    if "base" in probes:
        evidence["distinct_base_and_lora_distribution"] = True
    else:
        evidence.update(active_adapter=adapter.name, lora_scale=1.0)
    return evidence


def duration(timing):
    return ((timing.finished_at - timing.started_at).total_seconds()
            if timing and timing.started_at and timing.finished_at else None)


async def episode(task, arm, public_url, scratch, sessions, *, run_id: str, smoke=False):
    from openenv.harbor.rollout import build_trial_config
    from harbor.trial.trial import Trial
    from .broker import _prepare_opencode, candidate_patch
    from .episode_metrics import native_tool_status

    token = secrets.token_urlsafe(32)
    session = sessions[token] = Session(arm, task)
    name = f"{arm}-{task}"
    root = scratch / name
    staged = root / "task" / task
    started = time.monotonic()
    config = build_trial_config(
        task_dir=staged, harness="opencode", sandbox="modal", intercept_url=public_url,
        session_id=token, model="spark", trial_name=name, trials_dir=root / "trials",
        agent_timeout_sec=AGENT_SECONDS, training=True,
        environment_kwargs={"app_name": f"spark-opencode-rl-sb-{run_id}",
                            "sandbox_timeout_secs": 560, "sandbox_idle_timeout_secs": 120,
                            "labels": {"spark.run": run_id}},
    )
    config.environment.import_path = "spark_opencode_rl.modal_harbor:ProjectModalEnvironment"
    config.environment_build_timeout_multiplier = 0.15
    config.agent.env.update({f"OPENCODE_DISABLE_{flag}": "1" for flag in (
        "AUTOUPDATE", "MODELS_FETCH", "DEFAULT_PLUGINS", "EXTERNAL_SKILLS", "PROJECT_CONFIG", "SHARE",
        "LSP_DOWNLOAD")})
    result, exc_type, patch = None, None, None
    try:
        stage_task(TASKS / task, staged, public_url, live=True)
        trial = await Trial.create(config)
        _prepare_opencode(trial)
        result = await asyncio.wait_for(trial.run(), timeout=550)
        exc_type = result.exception_info.exception_type if result.exception_info else None
        candidate = root / "trials" / name / "artifacts" / "candidate"
        if candidate.is_dir() and not candidate.is_symlink():
            patch = candidate_patch(TASKS / task / "environment/workdir", candidate)
            if token in patch:
                patch = None
    except Exception as error:
        exc_type = type(error).__name__
        print(json.dumps({"trial": name, "exception_type": exc_type,
                          "detail": str(error).replace(token, "[redacted]")[:500]}), flush=True)
    finally:
        sessions.pop(token, None)

    native = native_tool_status(root / "trials" / name / "agent" / "opencode.txt")
    rewards = dict(result.verifier_result.rewards or {}) if result and result.verifier_result else {}
    verified = {key: val for key, val in rewards.items()
                if key in ("reward", "steps", "answer", "collateral", "text") and val in (0, 1)}
    raw = verified.get("reward")
    verifier_mode = result.verifier_environment_mode if result else None
    if session.errors:
        reason = "provider_error"
        score = None
    elif exc_type == "AgentTimeoutError":
        reason = "agent_timeout"
        score = 0
    elif raw not in (0, 1) or verifier_mode != "separate" or not any(c["usage"] for c in session.calls):
        reason = "unscored"
        score = None
    else:
        reason = "scored"
        score = int(raw)
    return {"task": task, "arm": arm, "attempt": 1, "seed": seed_for(task, 0),
            "quantization": "Q4_K_M", "lora_scale": ARM_SCALE[arm], "smoke": smoke,
            "stop_reason": reason, "score": score, "verifier_reward": raw, "verifier": verified,
            "verifier_mode": verifier_mode, "exception_type": exc_type, "provider_errors": session.errors,
            "agent_seconds": duration(result.agent_execution) if result else None,
            "elapsed_seconds": round(time.monotonic() - started, 3), "native_tool_status": native,
            "model_calls": session.launched, "calls": session.calls,
            "agent_setup_seconds": duration(result.agent_setup) if result else None,
            "environment_setup_seconds": duration(result.environment_setup) if result else None,
            "verifier_seconds": duration(result.verifier) if result else None}, patch


def summarize(tasks: list[str], rows: list[dict], arms: tuple[str, ...]) -> dict:
    metrics = {}
    for arm in arms:
        rr = [row for row in rows if row["arm"] == arm]
        observed = [row for row in rr if row["score"] is not None]
        def tokens(row, key):
            calls = [call["usage"] for call in row["calls"] if call["usage"]]
            return sum(usage[key] for usage in calls) if calls and all(key in usage for usage in calls) else None
        def avg(values):
            available = [value for value in values if value is not None]
            return {"mean": mean(available) if available else None, "observed_n": len(available)}
        metrics[arm] = {"attempted": len(rr), "confirmed_successes": sum(row["score"] == 1 for row in rr),
                        "score_coverage": len(observed), "stop_reasons": Counter(r["stop_reason"] for r in rr),
                        "mean_agent_seconds": avg([r["agent_seconds"] for r in observed]),
                        "mean_output_tokens": avg([tokens(r, "completion_tokens") for r in observed]),
                        "mean_input_tokens": avg([tokens(r, "prompt_tokens") for r in observed]),
                        "mean_native_tools": avg([(r["native_tool_status"] or {}).get("observed") for r in observed])}
    result = {"planned_per_arm": len(tasks), "by_arm": metrics}
    if "base" in arms:
        scores = {arm: {row["task"]: row["score"] for row in rows if row["arm"] == arm} for arm in arms}
        result["paired"] = paired_summary(tasks, scores["base"], scores["tuned"], seed=41)
    return result


async def evaluate(engine, log: Path, root: Path, scratch: Path, volume, tasks: list[str],
                   *, thinking: bool, run_id: str, arms: tuple[str, ...], adapter: Path) -> None:
    import httpx
    import modal
    import uvicorn

    engine_url = "http://127.0.0.1:18080"
    sessions = {}
    planned = len(arms) * len(tasks)
    async with httpx.AsyncClient(timeout=httpx.Timeout(310.0, connect=10.0), trust_env=False) as client:
        check = await engine_preflight(engine, client, engine_url, log, thinking=thinking, arms=arms, adapter=adapter)
        atomic_write(root / "llama.log", log.read_bytes())
        atomic_write(root / "engine-preflight.json", canonical_json(check))
        print("Spark Q4 GPU ready " + json.dumps(check), flush=True)
        await volume.commit.aio()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("0.0.0.0", 0))
            sock.listen(32)
            port = sock.getsockname()[1]
            proxy = proxy_app(engine_url, sessions, client, thinking=thinking, arms=arms)
            server = uvicorn.Server(uvicorn.Config(proxy, access_log=False, log_level="warning",
                                                  timeout_graceful_shutdown=5))
            server_task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                for _ in range(100):
                    if server.started:
                        break
                    if server_task.done():
                        raise RuntimeError("Inference proxy exited during init")
                    await asyncio.sleep(0.05)
                else:
                    raise TimeoutError("Inference proxy did not start")
                with modal.forward(port) as tunnel:
                    url = tunnel.url.rstrip("/")
                    if urlsplit(url).scheme != "https":
                        raise RuntimeError("Expected an HTTPS Modal tunnel")
                    denied = await client.post(url + "/v1/chat/completions", json={})
                    if denied.status_code != 401:
                        raise RuntimeError("Inference proxy did not deny unregistered requests")
                    smoke, _ = await episode(SMOKE_TASK, arms[0], url, scratch, sessions, run_id=run_id, smoke=True)
                    atomic_write(root / "native-preflight.json", canonical_json(smoke))
                    await volume.commit.aio()
                    if (smoke["stop_reason"] != "scored" or not (smoke["native_tool_status"] or {}).get("completed")
                            or any(call["reasoning_seen"] for call in smoke["calls"]) != thinking):
                        raise RuntimeError("Native thinking mode, tool execution or isolated verifier preflight failed")
                    atomic_write(root / "state.json", canonical_json({"status": "running", "recorded": 0,
                                                                      "planned": planned}))
                    await volume.commit.aio()
                    rows = []
                    lock = asyncio.Lock()

                    async def one(task, arm):
                        print(f"Spark Q4 start {arm} {task}", flush=True)
                        row, patch = await episode(task, arm, url, scratch, sessions, run_id=run_id)
                        async with lock:
                            key = f"{arm}-{task}"
                            atomic_write(root / "episodes" / f"{key}.json", canonical_json(row))
                            if patch is not None:
                                atomic_write(root / "patches" / f"{key}.diff", patch.encode())
                            rows.append(row)
                            atomic_write(root / "state.json", canonical_json({
                                "status": "running", "recorded": len(rows), "planned": planned}))
                            await volume.commit.aio()
                            print(f"Spark Q4 result {arm} {task} {row['stop_reason']} score={row['score']}", flush=True)

                    for i in range(0, len(tasks), PARALLEL):
                        batch = tasks[i:i + PARALLEL]
                        phase_arms = arms if (i // PARALLEL) % 2 == 0 else arms[::-1]
                        for arm in phase_arms:
                            if engine.poll() is not None:
                                raise RuntimeError("llama-server exited during evaluation")
                            await asyncio.gather(*(one(task, arm) for task in batch))
                    atomic_write(root / "episodes.jsonl", b"".join(canonical_json(row) for row in rows))
                    atomic_write(root / "summary.json", canonical_json(summarize(tasks, rows, arms)))
                    atomic_write(root / "state.json", canonical_json({"status": "complete", "recorded": len(rows)}))
                    await volume.commit.aio()
            finally:
                server.should_exit = True
                await server_task


def run(root: Path, volume, launch: dict) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    atomic_write(root / "manifest.json", canonical_json(launch))
    atomic_write(root / "state.json", canonical_json({"status": "starting", "recorded": 0}))
    volume.commit()
    engine = None
    try:
        thinking = launch["thinking"]
        run_id = launch["run_id"]
        step = launch.get("checkpoint_step", 41)
        if type(thinking) is not bool or step not in ADAPTERS or (step in (19, 64) and thinking):
            raise ValueError("Unexpected evaluation checkpoint or thinking mode")
        expected_run_id = f"eval-20261207-step{step}-q4" + ("" if thinking else "-nothink")
        if run_id != expected_run_id:
            raise ValueError("Unexpected evaluation thinking mode or run ID")
        arms = tuple(launch.get("arms", ARM_SCALE))
        if arms != (("tuned",) if step == 64 else tuple(ARM_SCALE)):
            raise ValueError("Unexpected inference arms for the requested checkpoint")
        adapter_name, adapter_hash = ADAPTERS[step]
        if launch["gguf_adapter_sha256"] != adapter_hash:
            raise ValueError("Manifest GGUF identity differs from the pinned checkpoint")
        adapter = MODEL_FILES / adapter_name
        task_audit = assert_checkpoint_inputs(adapter, adapter_hash)
        tasks = [row["id"] for row in task_audit["tasks"]]
        os.environ.update(SPARK_TURN_LIMIT=str(TURN_LIMIT), SPARK_CONTEXT_LIMIT=str(CONTEXT),
                          SPARK_DISABLE_TITLE="1", SPARK_WORKSPACE_IMAGE=WORKSPACE_IMAGE)
        with tempfile.TemporaryDirectory(prefix="spark-q4-eval-") as directory:
            scratch = Path(directory)
            log = scratch / "llama.log"
            engine = run_engine(log, adapter, thinking=thinking, tuned_only=arms == ("tuned",))
            try:
                asyncio.run(evaluate(engine, log, root, scratch, volume, tasks, thinking=thinking,
                                     run_id=run_id, arms=arms, adapter=adapter))
            finally:
                if engine.poll() is None:
                    engine.terminate()
                    try:
                        engine.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        engine.kill()
                        engine.wait(timeout=5)
                atomic_write(root / "llama.log", log.read_bytes())
        return json.loads((root / "summary.json").read_bytes())
    except BaseException as error:
        atomic_write(root / "state.json", canonical_json({"status": "failed", "error_type": type(error).__name__,
                                                           "error": str(error)[:1200]}))
        raise
    finally:
        volume.commit()
