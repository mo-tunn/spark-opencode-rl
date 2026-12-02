"""Check native BF16 and the local OpenCode sandbox boundary before benchmarking."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile


def command(*args: str) -> str:
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=25).stdout.strip()


def gpu_probe() -> dict:
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Assign one CUDA accelerator before preflight")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Assigned accelerator does not support native BF16")
    values = torch.full((128, 128), 0.5, dtype=torch.bfloat16, device="cuda")
    output = values @ values
    torch.cuda.synchronize()
    if output.dtype != torch.bfloat16 or not torch.all(output == 32).item():
        raise RuntimeError("Native BF16 matrix multiplication failed")
    device = torch.cuda.get_device_properties(0)
    return {"name": device.name, "compute_capability": list(torch.cuda.get_device_capability(0)),
            "vram_bytes": device.total_memory, "torch": torch.__version__, "cuda": torch.version.cuda,
            "native_bf16_matmul": True}


def sandbox_probe(bwrap: str, opencode: Path) -> dict:
    if socket.if_nameindex() != [(1, "lo")]:
        raise RuntimeError("The parent network namespace is not loopback-only")
    command("ip", "link", "set", "lo", "up")
    with tempfile.TemporaryDirectory(prefix="spark-kaggle-preflight-") as tmp:
        root = Path(tmp)
        work = root / "candidate"
        hidden = root / "hidden"
        logs = root / "logs"
        for directory in (work, hidden, logs):
            directory.mkdir()
        (work / "fixture").write_text("candidate", encoding="utf-8")
        (hidden / "marker").write_text("private", encoding="utf-8")

        common = [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                  "--ro-bind", "/usr/bin", "/usr/bin", "--ro-bind", "/usr/lib", "/usr/lib",
                  "--ro-bind", "/usr/lib64", "/usr/lib64", "--ro-bind", "/usr/share", "/usr/share",
                  "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
                  "--symlink", "usr/lib64", "/lib64", "--tmpfs", "/tmp", "--tmpfs", "/home",
                  "--dir", "/home/smoke", "--dev", "/dev", "--proc", "/proc",
                  "--setenv", "HOME", "/home/smoke", "--setenv", "PATH", "/usr/bin:/bin",
                  "--chdir", "/workdir"]
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = str(listener.getsockname()[1])
            agent_check = """
test -f /workdir/fixture && test ! -e /verifier && test ! -e /logs &&
test ! -e /kaggle/input && test ! -e /kaggle/working &&
test ! -e /run/secrets && test ! -e /root/.kaggle && test ! -e /proc/1/root/kaggle &&
test -z "${SPARK_PREFLIGHT_SECRET:-}" && test -z "${KAGGLE_API_TOKEN:-}" &&
test "$(ip -o link show | wc -l)" -eq 1 &&
python3 -c 'import socket,sys; socket.create_connection(("127.0.0.1", int(sys.argv[1])), 2).close()' "$1" &&
test "$(/opt/opencode --version)" = 1.19.6 &&
printf changed > /workdir/agent-marker
"""
            command(*common, "--share-net", "--bind", str(work), "/workdir",
                    "--ro-bind", str(opencode), "/opt/opencode", "--", "/bin/bash", "-ec",
                    agent_check, "agent-check", port)
            listener.settimeout(2)
            connection, _ = listener.accept()
            connection.close()
            verifier_check = """
test -f /workdir/agent-marker
test -f /verifier/marker
test ! -e /opt/opencode
test ! -e /kaggle/input
test -z "${SPARK_PREFLIGHT_SECRET:-}"
if (printf leaked > /workdir/escape) 2>/dev/null; then exit 1; fi
if python3 -c 'import socket,sys; socket.create_connection(("127.0.0.1", int(sys.argv[1])), 2)' "$1" 2>/dev/null; then exit 1; fi
printf verified > /logs/result
"""
            command(*common, "--ro-bind", str(work), "/workdir", "--ro-bind", str(hidden), "/verifier",
                    "--bind", str(logs), "/logs", "--", "/bin/bash", "-ec",
                    verifier_check, "verifier-check", port)
        if (logs / "result").read_text(encoding="utf-8") != "verified":
            raise RuntimeError("Verifier write boundary did not produce its receipt")
    return {"opencode_version": "1.19.6", "loopback_only": True, "agent_reaches_broker": True,
            "agent_private_mounts_hidden": True, "verifier_network_isolated": True,
            "candidate_read_only_in_verifier": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencode", type=Path, required=True)
    parser.add_argument("--bwrap", default="bwrap")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--isolation-only", action="store_true")
    parser.add_argument("--inside-private-net", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    opencode = args.opencode.resolve(strict=True)
    bwrap = shutil.which(args.bwrap)
    if not bwrap:
        raise SystemExit("bubblewrap is required; do not run OpenCode directly in the notebook")
    if args.inside_private_net:
        print(json.dumps(sandbox_probe(bwrap, opencode)))
        return
    with opencode.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "aab0a58cd7fc5a1f17495b76c08e79989d331653d8b63156aca2f6e9e36d1173":
        raise SystemExit("OpenCode binary does not match the pinned release")
    report = {"schema_version": 1, "status": "failed", "gpu": None, "isolation": None,
              "opencode_sha256": digest, "failures": {}}
    if not args.isolation_only:
        try:
            report["gpu"] = gpu_probe()
        except (OSError, RuntimeError, ImportError, ValueError) as error:
            report["failures"]["gpu"] = str(error)
    try:
        environment = os.environ | {"SPARK_PREFLIGHT_SECRET": "test-marker"}
        result = subprocess.run(
            ["unshare", "--user", "--map-root-user", "--net", "--", sys.executable, __file__,
             "--opencode", str(opencode), "--bwrap", bwrap, "--output", str(args.output),
             "--inside-private-net"], check=True, text=True, capture_output=True,
            timeout=60, env=environment)
        report["isolation"] = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        details = {"message": str(error)}
        if isinstance(error, subprocess.CalledProcessError):
            details["stderr"] = error.stderr
        report["failures"]["isolation"] = details
    if not report["failures"]:
        report["status"] = "isolation_only_pass" if args.isolation_only else "pass"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if report["failures"]:
        raise SystemExit("Preflight failed; see the JSON receipt.")


if __name__ == "__main__":
    main()
