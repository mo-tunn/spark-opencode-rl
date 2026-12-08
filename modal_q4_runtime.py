"""Pinned CUDA/llama.cpp image for the Step 41 Q4 evaluation."""

import modal

BASE_HASH = "7abd9859c10924be3c583945456fa9b25d0569484876105a7b7376f7938fffb7"
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12902"
HF_MODEL = ("https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF/resolve/"
            "c4bc25be0e537d55266d90a08bdef931f4cf580a/Spark-X2.6-1.7B-Q4_K_M.gguf")
ASSETS = (
    ("llama-b12902-bin-ubuntu-cuda-12.8-x64.tar.gz",
     "fc05f5ce05731b4c544be96f9a6613e14eb0f66fc1eab51bb8868671866dbeae"),
    ("cudart-llama-b12902-bin-ubuntu-cuda-12.8-x64.tar.gz",
     "79c27925cfcb18decbb9c56db65f9db40ebe3d856df65f38b137fef569807677"),
)
app = modal.App("spark-q4-runtime-preflight")
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("bash", "ca-certificates", "curl", "git", "libgomp1")
    .run_commands("mkdir -p /opt/llama /opt/weights")
    .run_commands(*(
        f"curl -fLsS --retry 3 --connect-timeout 20 --max-time 600 -o /tmp/{name} {RELEASE}/{name}"
        f" && echo '{sha}  /tmp/{name}' | sha256sum -c -"
        f" && tar -xzf /tmp/{name} -C /opt/llama && rm /tmp/{name}"
        for name, sha in ASSETS
    ))
    .run_commands(
        "set -eu; test $(find /opt/llama -type f -name llama-server | wc -l) -eq 1; "
        "find /opt/llama -type f -name llama-server > /opt/llama-server-path; "
        "find /opt/llama \( -type f -o -type l \) -name '*.so*' -printf '%h\\n' "
        "| sort -u | paste -sd: - > /opt/llama-lib-path"
    )
    .run_commands(
        f"curl -fLsS --retry 3 --connect-timeout 20 --max-time 900 -o /opt/weights/base.gguf {HF_MODEL}"
        f" && echo '{BASE_HASH}  /opt/weights/base.gguf' | sha256sum -c -"
    )
    .pip_install("uv==0.12.20")
    .add_local_file("pyproject.toml", remote_path="/opt/lock/pyproject.toml", copy=True)
    .add_local_file("uv.lock", remote_path="/opt/lock/uv.lock", copy=True)
    .run_commands(
        'cd /opt/lock && UV_PROJECT_ENVIRONMENT=/opt/venv-broker uv sync --frozen --only-group broker '
        '--no-install-project --python "$(command -v python)"',
        "/opt/venv-broker/bin/python -c 'import fastapi, httpx, uvicorn; from openenv.harbor import rollout'",
    )
)


@app.function(image=image, timeout=60, startup_timeout=600, max_containers=1)
def inspect_runtime():
    from pathlib import Path
    import os
    import subprocess

    engine = Path("/opt/llama-server-path").read_text().strip()
    libs = Path("/opt/llama-lib-path").read_text().strip()
    env = os.environ | {"LD_LIBRARY_PATH": f"{libs}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    loaded = subprocess.run([engine, "--version"], env=env, text=True, capture_output=True, check=True)
    version = (loaded.stdout + loaded.stderr).strip()
    if "386e414" not in version:
        raise RuntimeError(f"Unexpected llama.cpp binary: {version}")
    return {"llama_cpp": version, "base_bytes": Path("/opt/weights/base.gguf").stat().st_size}


@app.local_entrypoint()
def prepare():
    import json

    print("Spark Q4 runtime " + json.dumps(inspect_runtime.remote(), sort_keys=True), flush=True)
