"""Run the frozen train-only screen through a trusted Kaggle Jupyter inference link."""
from __future__ import annotations

import argparse
import base64
import ctypes
import errno
import hashlib
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

from kaggle_wsl_episode import STEP19_BASE, STEP19_FRESH_BASE, VALIDATION_OUTPUTS, load_selection

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/kaggle-training-task-screen-20261203"
CONNECTION_FILE = BASE / "jupyter-url.txt"
STEP19_FP16_POLICY = "19-fp16:ac789e6b84707ef81faade5e95e4f478b217a339c1f876bd49ed4992517b7ec3"
RECONNECT_ERRORS = {
    "TimeoutError", "WebSocketConnectionClosedException", "WebSocketBadStatusException",
    "ConnectionError", "ConnectTimeout", "ReadTimeout",
}


def open_kernel(policy):
    from kaggle_jupyter_link import KaggleKernel

    last_error = None
    for wait in (0, 3, 8, 15, 25, 40, 55):
        if wait:
            time.sleep(wait)
        kernel = None
        try:
            kernel = KaggleKernel(CONNECTION_FILE)
            ready = kernel.result(
                "import json; print('SPARK_RESULT '+json.dumps("
                "spark_screen_engine.revision if 'spark_screen_engine' in globals() else None))",
                timeout=30,
            )
            if ready != policy:
                raise ValueError("Expected the frozen policy in the active Kaggle kernel")
            return kernel
        except ValueError:
            if kernel:
                kernel.close()
            raise
        except Exception as error:
            if kernel:
                close_kernel(kernel)
            last_error = error
            # HTTP 401/403/404 usually requires a fresh notebook URL.
            if str(error) in {f"Kaggle kernel listing returned HTTP {code}" for code in (401, 403, 404)}:
                break
            print(f"Kaggle reconnect pending ({type(error).__name__})", flush=True)
    raise RuntimeError(f"Unable to open the Kaggle kernel ({type(last_error).__name__})")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close_kernel(kernel):
    try:
        kernel.close()
    except Exception as error:
        print(f"Kaggle connection cleanup: {type(error).__name__}", flush=True)


def is_closed_pipe(error):
    return (isinstance(error, BrokenPipeError)
            or getattr(error, "winerror", None) in {109, 232, 233}
            or (sys.platform == "win32" and error.errno == errno.EINVAL))


def keep_windows_awake():
    if sys.platform == "win32":
        # Scoped to this controller thread. The display can still sleep.
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    return False


def collect(selection, policy):
    frozen = {(task["task_id"], episode["seed"]) for task in selection["task_selection"]
              for episode in task["episodes"] if task["split"] == "train"}
    episodes = {}
    prior_attempts = {}
    for path in sorted(BASE.glob("interactive-*/result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        key = (row["task"], row["seed"])
        if key not in frozen:
            raise ValueError("Unexpected task or seed in local receipts")
        prior_attempts.setdefault(key, []).append(path.parent.name)
        if row["reward"] is None:
            if key not in episodes or episodes[key]["reward"] is None:
                episodes[key] = {"reward": None, "folder": path.parent.name,
                                 "seconds": row["elapsed_seconds"], "errors": row["errors"],
                                 "opencode_exit": row["opencode_exit"],
                                 "stop_reason": row.get("stop_reason") or (
                                     "agent_timeout" if row["opencode_exit"] is None
                                     and not row["errors"] else "unscored"),
                                 }
            continue
        if (row["reward"] not in (0, 1) or row["opencode_exit"] != 0 or row["errors"]
                or row["native_error"] or row["verifier"]["reward"] != row["reward"]):
            raise ValueError("Invalid scoring receipt")
        if key in episodes and episodes[key]["reward"] is not None:
            raise ValueError("Duplicate scored seed")
        log = path.parent / "inference.jsonl"
        recorded = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        if not recorded or len(recorded) != len(row["calls"]):
            raise ValueError("Incomplete inference log")
        output_tokens, peak_prompt = 0, 0
        for expected, actual in zip(row["calls"], recorded, strict=True):
            sample = actual["sample"]
            usage = actual["response"]["usage"]
            if (expected["policy"] != policy or actual["policy"] != policy
                    or expected["usage"] != usage
                    or len(sample["prompt_ids"]) != usage["prompt_tokens"]
                    or len(sample["output_ids"]) != usage["completion_tokens"]
                    or len(sample["logprobs"]) != usage["completion_tokens"]
                    or not all(math.isfinite(value) for value in sample["logprobs"])):
                raise ValueError("Inference evidence does not match the scoring receipt")
            output_tokens += usage["completion_tokens"]
            peak_prompt = max(peak_prompt, usage["prompt_tokens"])
        episodes[key] = {
            "reward": row["reward"], "seconds": row["elapsed_seconds"], "folder": path.parent.name,
            "calls": len(recorded), "output_tokens": output_tokens, "peak_prompt_tokens": peak_prompt,
            "sha256": {name: digest(path.parent / name)
                       for name in ("result.json", "inference.jsonl", "opencode.jsonl", "candidate.diff")},
        }
    return episodes, prior_attempts


def summarize(selection, policy):
    episodes, attempts = collect(selection, policy)
    tasks = []
    for task in selection["task_selection"]:
        seeds = [entry["seed"] for entry in task["episodes"]]
        name = task["task_id"]
        rows = [{"seed": seed, "attempts": attempts.get((name, seed), []),
                 **episodes.get((name, seed), {})} for seed in seeds]
        scored = [row["reward"] for row in rows if row.get("reward") is not None]
        passes = sum(reward == 1 for reward in scored)
        tasks.append({"task": name, "scored": len(scored), "passes": passes,
                      "group": ("mixed" if 0 < passes < 4 else "all_pass" if passes == 4 else "all_fail")
                      if len(scored) == 4 else "incomplete", "episodes": rows})
    summary = {
        "purpose": "exploratory_fp16_native_opencode_train_task_screen",
        "policy": policy, "selection_sha256": digest(load_selection(BASE == STEP19_BASE, BASE == STEP19_FRESH_BASE)[1]),
        "runtime": selection["runtime"],
        "planned": sum(len(task["episodes"]) for task in tasks),
        "attempted": sum(bool(row["attempts"]) for task in tasks for row in task["episodes"]),
        "scored": sum(task["scored"] for task in tasks),
        "passes": sum(task["passes"] for task in tasks),
        "optimizer_steps": 0, "replay": "unmeasured", "tasks": tasks,
    }
    dest = BASE / "interactive-screen-summary.json"
    temporary = dest.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for delay in (0.1, 0.3, 1, None):
        try:
            temporary.replace(dest)
            break
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)
    if BASE == STEP19_FRESH_BASE:
        candidates = []
        for task in tasks:
            if not task["passes"]:
                continue
            if task["group"] == "mixed":
                reason = "complete_mixed"
            elif task["passes"] < task["scored"]:
                reason = "partial_mixed"
            elif any(row.get("stop_reason") == "agent_timeout" for row in task["episodes"]):
                reason = "success_and_timeout"
            else:
                continue
            candidates.append({"task": task["task"], "nomination_reason": reason,
                               "valid_scores": task["scored"], "passed": task["passes"],
                               "episode_outcomes": task["episodes"]})
        shortlist = {"policy": policy, "screen_summary_sha256": digest(dest),
                     "complete_screen": summary["attempted"] == summary["planned"], "tasks": candidates}
        candidate_path = BASE / "training-candidate-shortlist.json"
        pending = candidate_path.with_suffix(".tmp")
        pending.write_text(json.dumps(shortlist, indent=2) + "\n", encoding="utf-8")
        for delay in (0.1, 0.3, 1, None):
            try:
                pending.replace(candidate_path)
                break
            except PermissionError:
                if delay is None:
                    raise
                time.sleep(delay)
    return summary


def main():
    global BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task")
    parser.add_argument("--episodes", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--seed", action="append", type=int, help="Run only these frozen seeds")
    parser.add_argument("--remaining", action="store_true", help="Run all initially unattempted seeds")
    parser.add_argument("--retry-unscored", action="store_true",
                        help="Retry already attempted unscored seeds once, after new seeds")
    parser.add_argument("--step19", action="store_true", help="Use the frozen step-19 scan and separate output directory")
    parser.add_argument("--fresh50", action="store_true", help="Use the fifty new Step 19 discovery tasks")
    parser.add_argument("--smoke-then-remaining", action="store_true",
                        help="Continue beyond the first two task groups only after a complete scored group")
    args = parser.parse_args()
    is_step19 = args.step19 or args.fresh50
    if is_step19:
        BASE = STEP19_FRESH_BASE if args.fresh50 else STEP19_BASE
        BASE.mkdir(parents=True, exist_ok=True)
    selection, _ = load_selection(args.step19, args.fresh50)
    default_task = selection["task_selection"][0]["task_id"] if is_step19 else "py-flaky-tests--find-flaky"
    task_id = args.task or default_task
    task = next(row for row in selection["task_selection"] if row["task_id"] == task_id)
    if task["split"] != "train":
        raise ValueError("Expected a frozen training task")
    frozen = [item["seed"] for item in task["episodes"]]
    seeds = args.seed if args.seed else frozen[:args.episodes]
    if len(seeds) != len(set(seeds)) or not set(seeds).issubset(frozen):
        raise ValueError("Requested seeds must be unique entries from the frozen selection")
    policy = STEP19_FP16_POLICY if is_step19 else "16:" + selection["adapter_sha256"]
    gate_tasks = {row["task_id"] for row in selection["task_selection"][:2]}
    if args.remaining or args.smoke_then_remaining:
        summary = summarize(selection, policy)
        schedule = [(task["task"], row["seed"]) for task in summary["tasks"]
                    for row in task["episodes"] if not row["attempts"]]
        if args.retry_unscored:
            schedule += [(task["task"], row["seed"]) for task in summary["tasks"]
                         for row in task["episodes"] if len(row["attempts"]) == 1
                         and row.get("reward") is None]
        if args.smoke_then_remaining:
            schedule.sort(key=lambda item: item[0] not in gate_tasks)
    else:
        schedule = [(task["task_id"], seed) for seed in seeds]
    print(f"Scheduled {len(schedule)} episodes", flush=True)
    if not schedule:
        return
    awake = keep_windows_awake()
    print(f"Windows automatic sleep guard: {awake}", flush=True)
    kernel = open_kernel(policy)
    infrastructure_failures = 0
    try:
        for task_id, seed in schedule:
            if args.smoke_then_remaining and task_id not in gate_tasks:
                if not any(item["task"] in gate_tasks and item["scored"] == 4
                           for item in summary["tasks"]):
                    print("STOP: neither smoke task yielded four valid scores", flush=True)
                    return
            try:
                result = run_episode(kernel, task_id, seed, policy)
            except (OSError, RuntimeError) as error:
                print(f"Episode controller interruption: {task_id} seed={seed} "
                      f"{type(error).__name__} errno={getattr(error, 'errno', None)}", flush=True)
                result = None
            finally:
                summary = summarize(selection, policy)
                print(f"Screen: {summary['attempted']}/{summary['planned']} attempted, "
                      f"{summary['scored']} scored", flush=True)
            infrastructure_failure = result is None or (
                result["reward"] is None and result.get("stop_reason") in {
                    "invalid_verifier_receipt", "provider_error", "no_model_calls", "CalledProcessError",
                }
            )
            infrastructure_failures = infrastructure_failures + 1 if infrastructure_failure else 0
            if is_step19 and infrastructure_failures >= 4:
                print("STOP: four consecutive infrastructure failures; receipts preserved", flush=True)
                return
            if result is not None and any(
                warning.split(":")[0] in RECONNECT_ERRORS
                or warning == "RuntimeError: Kaggle kernel connection closed"
                for warning in result["errors"]
            ):
                close_kernel(kernel)
                kernel = open_kernel(policy)
    finally:
        close_kernel(kernel)
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def run_episode(kernel, task_id, seed, policy, *, output_root=None, arm=None, wall_limit=450,
                inference_call=None):
    base = BASE if output_root is None else output_root
    prefix = f"validation-{arm}" if arm else "interactive"
    folder = f"{prefix}-{task_id}-{seed}-{time.time_ns()}"
    out = base / folder
    command = ["wsl", "-d", "Ubuntu", "--exec", "unshare", "--user", "--map-root-user",
               "--net", "--", "python3", "scripts/kaggle_wsl_episode.py", task_id, str(seed), folder]
    if arm:
        command.append("--validation")
        if base.parent.name in VALIDATION_OUTPUTS:
            command.extend(("--validation-output", base.parent.name))
    elif base == STEP19_FRESH_BASE:
        command.append("--fresh50")
    elif base == STEP19_BASE:
        command.append("--step19")
    print(f"Starting {task_id}, seed {seed}", flush=True)
    result = None
    with (base / f"{folder}.supervisor.stderr").open("w", encoding="utf-8") as diagnostic, (
        subprocess.Popen(command, cwd=ROOT, text=True, encoding="utf-8",
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostic)
    ) as workspace:
        def stop_stalled_workspace():
            if workspace.poll() is None:
                print(f"Workspace watchdog expired: seed={seed}", flush=True)
                try:
                    workspace.terminate()
                except OSError:
                    pass

        watchdog = threading.Timer(wall_limit, stop_stalled_workspace)
        watchdog.daemon = True
        watchdog.start()
        try:
            for line in workspace.stdout:
                message = json.loads(line)
                if message["event"] == "result":
                    result = message["result"]
                    print(f"Episode result: seed={seed} reward={result['reward']} "
                          f"seconds={result['elapsed_seconds']:.1f} "
                          f"calls={len(result['calls'])} errors={result['errors']}", flush=True)
                    continue
                if message["event"] != "inference":
                    raise ValueError("Unexpected sandbox supervisor message")
                try:
                    payload = base64.b64encode(
                        json.dumps(message["request"], ensure_ascii=True).encode()
                    ).decode()
                    index = int(message["index"])
                    if message["seed"] != seed or not 0 <= index < 16:
                        raise ValueError("Inference identifier mismatch")
                    if inference_call is not None:
                        reply = inference_call(message["request"], seed, index, policy)
                    else:
                        reply = kernel.result(f"""
_spark_request = json.loads(base64.b64decode({payload!r}))
_spark_reply = spark_screen_runtime.respond(spark_screen_engine, _spark_request, {seed}, {index})
print('SPARK_RESULT '+json.dumps(_spark_reply, allow_nan=False))
""", timeout=235)
                    if reply.get("error") == "CUDA OutOfMemoryError":
                        raise RuntimeError("CUDA OutOfMemoryError")
                    if reply["policy"] != policy:
                        raise ValueError("Response policy differs from the frozen policy")
                    with (out / "inference.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(reply, ensure_ascii=True, allow_nan=False) + "\n")
                    print(f"Call {index + 1} {reply['response']['usage']} "
                          f"seconds={reply['elapsed_seconds']:.1f}", flush=True)
                except Exception as exc:
                    error = type(exc).__name__
                    if isinstance(exc, RuntimeError):
                        error += f": {exc}"
                    print(f"Model call failed: {error}", flush=True)
                    reply = {"error": error}
                try:
                    workspace.stdin.write(json.dumps(reply, ensure_ascii=True) + "\n")
                    workspace.stdin.flush()
                except OSError as error:
                    if not is_closed_pipe(error):
                        raise
                    # The WSL episode may have timed out while inference was in flight.
                    # Drain its final receipt before waiting for the process.
                    continue
        finally:
            watchdog.cancel()
            try:
                workspace.stdin.close()
            except OSError as error:
                if not is_closed_pipe(error):
                    raise
            if workspace.poll() is None:
                try:
                    workspace.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    workspace.terminate()
                    workspace.wait(timeout=10)
    if result is None and (out / "result.json").is_file():
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        print(f"Recovered episode receipt for seed={seed} reward={result['reward']}", flush=True)
    if result is None:
        raise RuntimeError(f"Native episode supervisor did not report a result ({workspace.returncode})")
    return {**result, "folder": folder} if arm else result


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        detail = f": {exc}" if type(exc) is RuntimeError else ""
        print(f"Screen stopped: {type(exc).__name__}{detail}", file=sys.stderr)
        raise SystemExit(1) from None
