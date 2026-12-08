from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import os
import socket
from copy import deepcopy
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

from .config import atomic_write, canonical_json
from .episode_metrics import native_tool_status
from .harbor_tasks import stage_task

def candidate_patch(base: Path, candidate: Path) -> str:
    def files(root: Path) -> dict[str, Path]:
        if root.is_symlink():
            raise ValueError("Workspace artifact root is a symbolic link")
        return {
            path.relative_to(root).as_posix(): path for path in root.rglob("*")
            if path.is_file() and not path.is_symlink()
            and not set(path.relative_to(root).parts).intersection({".git", ".pytest_cache", "__pycache__"})
        }

    original, final = files(base), files(candidate)
    diffs = []
    total = 0
    for name in sorted(original.keys() | final.keys()):
        a, b = original.get(name), final.get(name)
        if any(path and path.stat().st_size > 262144 for path in (a, b)):
            diffs.append(f"Large file omitted: {name}\n")
            continue
        before, after = (path.read_bytes() if path else b"" for path in (a, b))
        if before == after and bool(a) == bool(b):
            continue
        try:
            change = "".join(difflib.unified_diff(
                before.decode().splitlines(keepends=True), after.decode().splitlines(keepends=True),
                f"a/{name}" if a else "/dev/null", f"b/{name}" if b else "/dev/null",
            ))
        except UnicodeError:
            change = f"Binary file differs: {name}\n"
        total += len(change)
        if total > 262144:
            diffs.append("Patch output truncated at 262144 characters\n")
            break
        diffs.append(change)
    return "".join(diffs)


def _prepare_opencode(trial) -> None:
    """Configure the upstream installed-agent wrapper without changing OpenCode."""
    agent = trial.agent
    config = deepcopy(agent._opencode_config)
    providers = config["provider"]
    if len(providers) != 1:
        raise ValueError("Expected one OpenEnv capture provider")
    provider = next(iter(providers))
    models = providers[provider]["models"]
    if len(models) != 1:
        raise ValueError("Expected one Spark model")
    model = next(iter(models))
    turn_limit = int(os.environ.get("SPARK_TURN_LIMIT", "768"))
    context_limit = int(os.environ.get("SPARK_CONTEXT_LIMIT", "12288"))
    config["provider"][provider]["models"][model].update(
        {"tool_call": True, "limit": {"context": context_limit, "output": turn_limit}}
    )
    config.update({"enabled_providers": [provider], "small_model": f"{provider}/{model}",
                   "autoupdate": False, "share": "disabled", "compaction": {"auto": False},
                   "permission": {"*": "deny", "read": "allow", "list": "allow",
                                  "glob": "allow", "grep": "allow", "edit": "allow",
                                  "bash": "allow", "todowrite": "allow"}})
    if os.environ.get("SPARK_DISABLE_TITLE") == "1":
        config.setdefault("agent", {}).setdefault("title", {})["disable"] = True
    agent._opencode_config = config

    async def verify_install(self, environment):
        result = await self.exec_as_agent(environment, command=(
            "set -e; test \"$(opencode --version)\" = 1.19.6; "
            "test ! -e /tests; test ! -e /solution; test ! -d /spark-model; "
            "test ! -f /root/.modal.toml; test -z \"${MODAL_TOKEN_ID:-}\"; "
            "if curl -fsS --connect-timeout 2 --max-time 4 https://example.com >/dev/null 2>&1; then exit 1; fi"
        ))
        if result.return_code != 0:
            raise RuntimeError("Workspace pin, forbidden mounts, or outbound network check failed")

    agent.install = MethodType(verify_install, agent)


async def run_modal_episode(args, app, public_url: str):
    from openenv.harbor import rollout

    base_build = rollout.build_trial_config

    def build_config(**kwargs):
        cfg = base_build(**kwargs)
        cfg.environment.import_path = "spark_opencode_rl.modal_harbor:ProjectModalEnvironment"
        cfg.environment_build_timeout_multiplier = 0.08
        cfg.agent.env.update({
            "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1", "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
            "OPENCODE_DISABLE_PROJECT_CONFIG": "1", "OPENCODE_DISABLE_SHARE": "1",
            "OPENCODE_DISABLE_LSP_DOWNLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1",
        })
        return cfg

    rollout.build_trial_config = build_config
    try:
        task = args.output / "task" / args.input.name
        stage_task(args.input, task, public_url, live=True)
        return await rollout.run_rollout(
            task_dir=task, harness="opencode", sandbox="modal", model="spark",
            registry=app.state.registry, intercept_url=public_url,
            trials_dir=args.output / "trial", reward_key="reward", purpose="train",
            capture_level="tokens", sampling={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
            agent_step_limit=int(os.environ.get("SPARK_ACTION_LIMIT", "12")),
            agent_timeout_sec=args.agent_timeout,
            inference=app.state.inference, on_trial_created=_prepare_opencode,
            environment_kwargs={"app_name": args.hub_app,
                                "sandbox_timeout_secs": args.sandbox_timeout,
                                "sandbox_idle_timeout_secs": 90,
                                "labels": {"spark.run": args.run_id}},
        )
    finally:
        rollout.build_trial_config = base_build


@contextmanager
def capture_listener(port: int, engine_url: str, engine_key: str, admin_key: str,
                     *, bind: str = "127.0.0.1") -> Iterator:
    import threading

    import uvicorn
    from openenv.core.harness.capture.server import create_app

    app = create_app(llm_url=engine_url, model="spark", provider="openai",
                     max_output_tokens=int(os.environ.get("SPARK_TURN_LIMIT", "768")),
                     max_model_calls=12, require_registered=True,
                     capture_level="tokens", admin_key=admin_key, api_key=engine_key)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((bind, port))
        sock.listen(32)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            yield app, sock.getsockname()[1]
        finally:
            server.should_exit = True
            worker.join(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated OpenEnv capture broker process")
    commands = parser.add_subparsers(dest="command", required=True)
    listener = commands.add_parser("listen")
    listener.add_argument("port_file", type=Path)
    rollout = commands.add_parser("modal-rollout")
    rollout.add_argument("--input", type=Path, required=True)
    rollout.add_argument("--output", type=Path, required=True)
    rollout.add_argument("--hub-app", required=True)
    rollout.add_argument("--run-id", required=True)
    rollout.add_argument("--agent-timeout", type=int, required=True)
    rollout.add_argument("--sandbox-timeout", type=int, required=True)
    args = parser.parse_args()
    if args.command == "modal-rollout":
        import modal

        with capture_listener(0, os.environ["SPARK_ENGINE_URL"],
                              os.environ["SPARK_ENGINE_KEY"],
                              os.environ["SPARK_CAPTURE_ADMIN"], bind="0.0.0.0") as (app, port):
            with modal.forward(port) as tunnel:
                result = asyncio.run(run_modal_episode(args, app, tunnel.url.rstrip("/")))
        payload = result.model_dump(mode="json", exclude={"session_id", "task_id"})
        from .modal_harbor import SANDBOX_INITIALIZATION_SECONDS

        payload["sandbox_initialization_seconds"] = list(SANDBOX_INITIALIZATION_SECONDS)
        try:
            trial_root = (args.output / "trial").resolve()
            native_logs = [path for path in trial_root.glob("*/agent/opencode.txt")
                           if path.resolve().is_relative_to(trial_root)]
            payload["native_tool_status"] = native_tool_status(native_logs[0]) if len(native_logs) == 1 else None
        except (OSError, RuntimeError):
            payload["native_tool_status"] = None
        encoded = canonical_json(payload)
        sensitive = (result.session_id, os.environ["SPARK_ENGINE_KEY"], os.environ["SPARK_CAPTURE_ADMIN"])
        if any(value and value.encode() in encoded for value in sensitive):
            raise ValueError("Capture contains a per-rollout credential and cannot be exported")
        atomic_write(args.output / "capture.json", encoded)
        for source in (args.output / "trial").rglob("reward.json"):
            if source.stat().st_size < 65536:
                atomic_write(args.output / "verifier.json", canonical_json(json.loads(source.read_bytes())))
                break
        for candidate in (args.output / "trial").glob("*/artifacts/candidate"):
            patch = candidate_patch(args.input / "environment/workdir", candidate)
            if any(value and value in patch for value in sensitive):
                raise ValueError("Workspace patch contains a per-rollout credential")
            atomic_write(args.output / "candidate.diff", patch.encode())
            break
        print(json.dumps({"ok": result.ok, "reward": result.reward, "turns": result.n_turns,
                          "exception_type": result.exception_type}), flush=True)
        return
    with capture_listener(0, os.environ["SPARK_ENGINE_URL"], os.environ["SPARK_ENGINE_KEY"],
                          os.environ["SPARK_CAPTURE_ADMIN"]) as (_, port):
        atomic_write(args.port_file, str(port).encode())
        import time

        while True:
            time.sleep(1)


if __name__ == "__main__":
    main()
