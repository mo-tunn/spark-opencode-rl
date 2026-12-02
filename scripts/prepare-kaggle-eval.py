"""Build the local Kaggle GPU and isolation preflight notebook and test input receipt."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.harbor_tasks import verify_packaged_split
from spark_opencode_rl.model import REPOSITORY, REVISION


SETUP = """from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request

root = Path('/kaggle/working/spark-preflight-tools')
root.mkdir(parents=True, exist_ok=True)

def download(filename, url, sha256):
    path = root / filename
    with urllib.request.urlopen(url, timeout=60) as response, path.open('wb') as out:
        shutil.copyfileobj(response, out)
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != sha256:
            raise RuntimeError(f'Pinned download mismatch: {filename}')
    return path

archive = download('opencode-linux-x64.tar.gz',
    'https://github.com/anomalyco/opencode/releases/download/v1.19.6/opencode-linux-x64.tar.gz',
    '47734e08968b30cc22a0bffb6d9feeed76ad4aa743213a12122040392d09a057')
opencode = root / 'opencode'
with tarfile.open(archive, 'r:gz') as tar:
    member = next(m for m in tar.getmembers() if m.isfile() and Path(m.name).name == 'opencode')
    with tar.extractfile(member) as stream, opencode.open('wb') as out:
        shutil.copyfileobj(stream, out)
opencode.chmod(0o700)

bwrap = shutil.which('bwrap')
if not bwrap:
    package = download('bubblewrap.deb',
        'https://archive.ubuntu.com/ubuntu/pool/main/b/bubblewrap/bubblewrap_0.9.0-1ubuntu0.3_amd64.deb',
        '2461f1beee9cb04c8942739fe1a2b37e7b7c2a3d518f0779dc75f9245baa3094')
    subprocess.run(['dpkg-deb', '-x', str(package), str(root)], check=True, timeout=20)
    bwrap = str(root / 'usr/bin/bwrap')
"""


def cell(kind: str, source: str) -> dict:
    record = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        record.update(execution_count=None, outputs=[])
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/kaggle-eval-preflight"))
    args = parser.parse_args()
    config_path = Path("configs/kaggle-eval.toml")
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    eval_cfg = cfg["paired_eval"]
    if (cfg["model"]["repository"], cfg["model"]["revision"]) != (REPOSITORY, REVISION):
        raise ValueError("Kaggle configuration differs from the pinned base")
    audit = verify_packaged_split(Path(".cache/modal/tasks"), eval_cfg["split_sha256"], "test")
    if audit["task_count"] != eval_cfg["task_count"] or audit["payload_sha256"] != eval_cfg["payload_sha256"]:
        raise ValueError("Frozen evaluation task payload differs from config")
    probe = Path("scripts/kaggle-preflight.py").read_text(encoding="utf-8")
    run = (
        f"probe = {probe!r}\n"
        "script = root / 'kaggle-preflight.py'\n"
        "script.write_text(probe, encoding='utf-8')\n"
        "output = Path('/kaggle/working/spark-preflight.json')\n"
        "result = subprocess.run([sys.executable, str(script), '--opencode', str(opencode),\n"
        "                         '--bwrap', bwrap, '--output', str(output)], timeout=120)\n"
        "if not output.is_file():\n"
        "    result.check_returncode()\n"
        "    raise RuntimeError('Preflight receipt not produced')\n"
        "print(output.read_text(encoding='utf-8'))"
    )
    notebook = {"nbformat": 4, "nbformat_minor": 4,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": [cell("markdown", "# Spark Kaggle preflight\n"
                               "Use one accelerator and enable internet for the two pinned tool downloads.\n"
                               "This notebook uses a synthetic file and no model, credentials, or holdout inputs."),
                          cell("code", SETUP), cell("code", run)]}
    target = args.output / "spark-kaggle-preflight.ipynb"
    atomic_write(target, canonical_json(notebook))
    atomic_write(args.output / "test-input-audit.json", canonical_json(audit))
    atomic_write(args.output / "package-receipt.json", canonical_json({
        "schema_version": 1, "status": "prepared_locally", "remote_preflight": None,
        "config_sha256": hash_file(config_path), "notebook_sha256": hash_file(target),
        "test_input_audit_sha256": hash_file(args.output / "test-input-audit.json"),
    }))
    print(f"Prepared {target} and verified {audit['task_count']} frozen task inputs")


if __name__ == "__main__":
    main()
