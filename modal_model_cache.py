"""Populate the private pinned model volume on a bounded CPU function."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import modal

MODEL_VOLUME = "spark-opencode-rl-model-v1"
app = modal.App("spark-opencode-rl-model-cache")
volume = modal.Volume.from_name(MODEL_VOLUME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12.12").apt_install("curl", "ca-certificates")
    .env({"PYTHONPATH": "/opt/source"})
    .add_local_dir("src/spark_opencode_rl", remote_path="/opt/source/spark_opencode_rl",
                   ignore=["**/__pycache__/**"])
    .add_local_file("scripts/fetch-policy.py", remote_path="/opt/fetch-policy.py")
)


@app.function(image=image, volumes={"/spark-model": volume}, timeout=420, cpu=(1, 1),
              memory=(1024, 1024), max_containers=1, retries=0, scaledown_window=2)
def warm_model() -> dict:
    from spark_opencode_rl import model

    start = time.monotonic()
    target = Path("/spark-model") / model.REVISION
    subprocess.run([sys.executable, "/opt/fetch-policy.py", str(target)],
                   env=dict(os.environ, PYTHONPATH="/opt/source"), check=True, timeout=390)
    model.verify_snapshot(target)
    volume.commit()
    return {"revision": model.REVISION, "files": len(model.SNAPSHOT_HASHES),
            "bytes": sum((target / name).stat().st_size for name in model.SNAPSHOT_HASHES),
            "seconds": time.monotonic() - start}


@app.local_entrypoint()
def warm():
    print(warm_model.remote())
