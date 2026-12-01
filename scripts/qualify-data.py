"""Run upstream oracle and wrong-answer controls in isolated WSL workspaces."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from spark_opencode_rl.config import atomic_write, canonical_json, hash_file


def sandbox(root: Path, work: Path, mounts: list[str], command: list[str],
            timeout: int, log: Path) -> None:
    tools = root / ".cache/tools"
    command_line = [
        str(tools / "bwrap/usr/bin/bwrap"), "--unshare-all", "--die-with-parent",
        "--new-session", "--clearenv", "--ro-bind", "/usr/bin", "/usr/bin",
        "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--ro-bind", "/usr/share", "/usr/share", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--tmpfs", "/tmp", "--tmpfs", "/home", "--dir", "/home/probe",
        "--dev", "/dev", "--proc", "/proc",
        "--setenv", "HOME", "/home/probe", "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "TZ", "UTC",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--ro-bind", str(tools / "pydeps"), "/opt/pydeps",
        "--setenv", "SWE_PYTHONPATH", "/opt/pydeps",
        "--bind" if command[-1] in ("/setup.sh", "/edit/solve.sh") else "--ro-bind",
        str(work), "/workdir", "--chdir", "/workdir", *mounts, "--", *command,
    ]
    with log.open("wb") as output:
        subprocess.run(command_line, stdout=output, stderr=subprocess.STDOUT,
                       start_new_session=True, timeout=timeout, check=True)


def task_controls(root: Path, source: Path, work_root: Path, log_root: Path) -> dict:
    start = time.monotonic()
    task_logs = log_root / source.name
    task_logs.mkdir(exist_ok=False)
    attacks = json.loads((source / "solution" / "attacks.json").read_bytes())
    outcomes = {}
    try:
        for control in ("untouched", "oracle", "wrong"):
            with tempfile.TemporaryDirectory(dir=work_root) as temporary:
                stage = Path(temporary)
                work = stage / "workdir"
                shutil.copytree(source / "environment/workdir", work)
                sandbox(root, work, ["--ro-bind", str(source / "environment/setup.sh"), "/setup.sh"],
                        ["/bin/bash", "/setup.sh"], 20, task_logs / f"{control}-setup.txt")
                if control != "untouched":
                    edit = stage / "edit"
                    edit.mkdir()
                    shutil.copy2(source / "solution/solve.sh", edit / "solve.sh")
                    changes = ((source / "solution/edits.json").read_bytes() if control == "oracle"
                               else canonical_json(attacks[sorted(attacks)[0]]))
                    (edit / "edits.json").write_bytes(changes)
                    sandbox(root, work, ["--ro-bind", str(edit), "/edit"],
                            ["/bin/bash", "/edit/solve.sh"], 30, task_logs / f"{control}-edit.txt")
                logs = stage / "logs"
                logs.mkdir()
                sandbox(root, work, ["--ro-bind", str(source / "tests"), "/verifier",
                                     "--bind", str(logs), "/logs"],
                        ["/bin/bash", "/verifier/test.sh"], 100, task_logs / f"{control}-verify.txt")
                reward = json.loads((logs / "verifier/reward.json").read_bytes())
                if reward.get("verifier_error") or reward.get("reward") not in (0, 1):
                    raise ValueError("Verifier failed to provide a valid binary result")
                outcomes[control] = reward["reward"]
                atomic_write(task_logs / f"{control}.json", canonical_json(reward))
        ok = outcomes == {"untouched": 0, "oracle": 1, "wrong": 0}
        return {"id": source.name, "accepted": ok, "rewards": outcomes,
                "seconds": time.monotonic() - start,
                "reason": None if ok else "reward controls disagree"}
    except (subprocess.SubprocessError, OSError, KeyError, ValueError) as error:
        return {"id": source.name, "accepted": False, "rewards": outcomes,
                "seconds": time.monotonic() - start, "reason": f"{type(error).__name__}: {error}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    root = Path.cwd()
    split = root / "data/split_manifest.json"
    task_root = root / ".cache/dataset-lf/tasks"
    tasks = [task_root / row["id"] for row in json.loads(split.read_bytes())["tasks"]
             if row["split"] in ("train", "validation")]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = []
            for result in pool.map(lambda task: task_controls(root, task, temp, output / "logs"), tasks):
                records.append(result)
                atomic_write(output / "qualification.json", canonical_json({
                    "schema_version": 1, "split_sha256": hash_file(split),
                    "intended_tasks": len(tasks), "records": records,
                }))
    print(f"Accepted {sum(row['accepted'] for row in records)}/{len(records)} verifier controls")


if __name__ == "__main__":
    main()
