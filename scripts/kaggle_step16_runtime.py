"""Model-only FP16 inference in the trusted Kaggle notebook kernel."""
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from spark_opencode_rl.model import REPOSITORY, REVISION, verify_snapshot
from spark_opencode_rl.provider import SparkChat

POLICY = "16:4d451c3600479ce1bf3b23a7d7e671830ac7577d67340c62e92de57a242ebb94"


def load():
    from importlib.metadata import PackageNotFoundError, version

    pins = ("transformers==4.57.1", "peft==0.18.1")
    try:
        install_needed = any(version(name) != target for name, target in
                             (pin.split("==") for pin in pins))
    except PackageNotFoundError:
        install_needed = True
    if install_needed:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--retries", "1",
                        "--timeout", "10", *pins, "accelerate>=1.10.1"],
                       check=True, timeout=180, capture_output=True)
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("Expected one visible T4")
    adapters = list(Path("/kaggle/input").rglob("adapter_model.safetensors"))
    if len(adapters) != 1:
        raise RuntimeError("Expected one private adapter")
    expected = {
        "adapter_model.safetensors": "eb47afe2fb1abaa6cfb50bbd94204d8d06bee47dfb193a6da12e57920794ec61",
        "adapter_config.json": "b57b8a867ebd20d32232d07f6175b0e180153ebaf5c52a3dc2dd430ac8c9247a",
    }
    for name, digest in expected.items():
        with (adapters[0].parent / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise RuntimeError("Unexpected adapter bytes")
    snapshot = Path(snapshot_download(REPOSITORY, revision=REVISION,
                                     allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.py"]))
    verify_snapshot(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16,
        attn_implementation="eager", device_map={"": 0}, use_safetensors=True,
    )
    model = PeftModel.from_pretrained(base, str(adapters[0].parent), is_trainable=False,
                                     autocast_adapter_dtype=False).eval()
    return SparkChat(model, tokenizer, revision=POLICY, context_limit=12288, turn_limit=2048,
                     enable_thinking=False, reasoning_effort="high")


def respond(engine, request, seed, index):
    reply = engine.complete(request, seed=seed, call_index=index)
    return asdict(reply)
