"""Fetch and verify the exact Spark weights, tokenizer and Python sources."""

import argparse
import subprocess
from pathlib import Path

from spark_opencode_rl.config import hash_file
from spark_opencode_rl.model import REPOSITORY, REVISION, SNAPSHOT_HASHES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, expected in SNAPSHOT_HASHES.items():
        path = args.destination / name
        if path.is_file() and hash_file(path) == expected:
            print(f"Verified {name}", flush=True)
            continue
        partial = path.with_name(f"{name}.part")
        if not partial.is_file() or hash_file(partial) != expected:
            url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}"
            subprocess.run([
                "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                "--connect-timeout", "15", "--max-time", "600", "--continue-at", "-",
                "--output", str(partial), url,
            ], check=True)
        if hash_file(partial) != expected:
            raise ValueError(f"Digest mismatch: {name}")
        partial.replace(path)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
