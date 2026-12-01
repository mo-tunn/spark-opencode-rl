"""Run the pinned OpenEnv HTTP proxy against the actual BF16 policy transport."""

import argparse
import json
import os
import secrets
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from spark_opencode_rl.config import atomic_write, canonical_json
from spark_opencode_rl.engine_http import PolicyEndpoint
from spark_opencode_rl.model import adapter_hash, load_policy, replay_logprobs
from spark_opencode_rl.provider import SparkChat
from spark_opencode_rl.traces import parity


def request(url: str, data=None, *, key: str = "", admin: str = ""):
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if admin:
        headers["Authorization"] = f"Bearer {admin}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, json.dumps(data).encode() if data is not None else None, headers)
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--broker-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.manual_seed(20261201)
    model, tokenizer = load_policy(args.snapshot, "cpu")
    version = "cpu-" + adapter_hash(model)
    endpoint = PolicyEndpoint(SparkChat(model, tokenizer, revision=version, turn_limit=8), secrets.token_urlsafe(32))
    endpoint.begin(seed=20261201, revision=version, token_budget=8)
    with endpoint.listen() as engine_url, (args.output / "broker.log").open("wb") as log:
        port_file = args.output / "broker.port"
        admin = secrets.token_urlsafe(32)
        process = subprocess.Popen(
            [str(args.broker_python.resolve()), "-m", "spark_opencode_rl.broker",
             "listen", str(port_file.resolve())],
            env=dict(os.environ, SPARK_ENGINE_URL=engine_url, SPARK_ENGINE_KEY=endpoint.key,
                     SPARK_CAPTURE_ADMIN=admin), stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(150):
                if port_file.exists():
                    break
                if process.poll() is not None:
                    raise RuntimeError("Capture process exited before becoming ready")
                time.sleep(.2)
            proxy = f"http://127.0.0.1:{int(port_file.read_text())}"
            key = secrets.token_hex(24)
            req = {"model": "spark", "messages": [{"role": "user", "content": "Say hello once."}],
                   "max_tokens": 6, "temperature": 1.0, "stream": False}
            try:
                request(proxy + "/v1/chat/completions", req)
            except HTTPError as error:
                if error.code != 401:
                    raise
            else:
                raise ValueError("Capture proxy accepted an unauthenticated model call")
            request(proxy + "/sessions", {"session_id": key, "purpose": "train",
                    "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": -1}}, admin=admin)
            request(proxy + "/v1/chat/completions", req, key=key)
            document = request(proxy + f"/sessions/{key}/trace_entries", admin=admin)
        finally:
            process.terminate()
            process.wait(timeout=15)
    if len(endpoint.replies) != 1:
        raise ValueError("Expected one actual model call")
    engine = endpoint.replies[0]
    entries = document["entries"]
    if len(entries) != 1:
        raise ValueError("Expected one OpenEnv trace entry")
    expected = ((engine.sample.prompt_ids, engine.sample.output_ids, engine.sample.logprobs),
                ("prompt_token_ids", "completion_token_ids", "per_token_logps"))
    for values, field in zip(*expected, strict=True):
        if tuple(entries[0][field]) != values:
            raise ValueError(f"OpenEnv and engine differ on {field}")
    document.pop("session_id", None)
    with torch.no_grad():
        replay = tuple(replay_logprobs(model, engine.sample).tolist())
    measures = parity(engine.sample.logprobs, replay, (1,) * len(replay))
    atomic_write(args.output / "capture.json", canonical_json(document))
    atomic_write(args.output / "probe.json", canonical_json({
        "kind": "actual_bf16_openenv_transport", "policy": version, "prompt_ids": engine.sample.prompt_ids,
        "sampled_ids": engine.sample.output_ids, "behavior_logprobs": engine.sample.logprobs,
        "parity": measures, "unauthenticated_call_rejected": True,
    }))


if __name__ == "__main__":
    main()
