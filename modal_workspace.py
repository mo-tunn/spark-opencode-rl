"""Build and inspect the preinstalled OpenCode sandbox image with Modal CLI."""

from __future__ import annotations

import json
import subprocess

import modal

APP_NAME = "spark-opencode-rl-workspace"
OPENCODE_HASH = "47734e08968b30cc22a0bffb6d9feeed76ad4aa743213a12122040392d09a057"
OPENCODE_URL = "https://github.com/anomalyco/opencode/releases/download/v1.19.6/opencode-linux-x64.tar.gz"
app = modal.App(APP_NAME)

workspace_image = (
    modal.Image.debian_slim(python_version="3.12.12")
    .apt_install("bash", "ca-certificates", "curl", "git", "ripgrep")
    .pip_install("pytest==9.0.2", "iniconfig==2.3.1", "packaging==26.4", "pluggy==1.7.0", "pygments==2.21.0")
    .run_commands(
        "set -eu; curl -fsSL --retry 2 --connect-timeout 10 --max-time 120 "
        f"-o /tmp/opencode.tar.gz {OPENCODE_URL}; "
        f"echo '{OPENCODE_HASH}  /tmp/opencode.tar.gz' | sha256sum -c -; "
        "tar -C /usr/local/bin -xzf /tmp/opencode.tar.gz; rm /tmp/opencode.tar.gz; "
        "test \"$(OPENCODE_DISABLE_AUTOUPDATE=1 opencode --version)\" = 1.19.6; "
        "python3 -m pytest --version"
    )
    .env({
        "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1", "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1", "OPENCODE_DISABLE_SHARE": "1",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1",
    })
)


@app.function(image=workspace_image, timeout=30, cpu=(1, 1), memory=(512, 512),
              max_containers=1, retries=0, scaledown_window=2, serialized=True,
              include_source=False)
def preflight_workspace() -> dict:
    """This CPU function exposes only runtime version evidence."""
    return {
        "opencode": subprocess.check_output(["opencode", "--version"], text=True).strip(),
        "python": subprocess.check_output(["python3", "--version"], text=True).strip(),
        "pytest": subprocess.check_output(["python3", "-m", "pytest", "--version"], text=True).strip(),
    }


@app.local_entrypoint()
def preflight():
    runtime = preflight_workspace.remote()
    if runtime["opencode"] != "1.19.6":
        raise ValueError("Workspace lacks the pinned OpenCode binary")
    workspace_image.hydrate()
    print(json.dumps(runtime | {"workspace_image_id": workspace_image.object_id}, sort_keys=True))
