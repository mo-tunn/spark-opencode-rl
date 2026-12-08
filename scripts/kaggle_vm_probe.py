"""Check whether a Kaggle CPU job can boot OpenCode in a networkless Linux guest."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

OPEN_CODE = "https://github.com/anomalyco/opencode/releases/download/v1.19.6/opencode-linux-x64.tar.gz"
SHA256 = "47734e08968b30cc22a0bffb6d9feeed76ad4aa743213a12122040392d09a057"
OUT = Path("/kaggle/working/spark-vm-receipt.json")


def run(command, timeout=90, **options):
    return subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=timeout, check=True, **options).stdout


def unpack(root, scratch):
    archive = scratch / "opencode.tar.gz"
    with urllib.request.urlopen(OPEN_CODE, timeout=50) as response, archive.open("wb") as target:
        shutil.copyfileobj(response, target)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise RuntimeError("OpenCode archive hash mismatch")
    binary = root / "bin/opencode"
    with tarfile.open(archive) as tar:
        member = next(item for item in tar.getmembers() if item.isfile()
                      and Path(item.name).name == "opencode")
        with tar.extractfile(member) as source, binary.open("wb") as target:
            shutil.copyfileobj(source, target)
    binary.chmod(0o755)
    libraries = re.findall(r"(?:^\s*|=> )(/\S+) \(", run(["ldd", str(binary)]), re.MULTILINE)
    for name in libraries:
        target = root / name.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, target)


def main():
    receipt = {"status": "failed", "stage": "setup", "guest_network": "none",
               "gpu_requested": False, "kvm_present": Path("/dev/kvm").exists(),
               "opencode_archive_sha256": SHA256}
    try:
        with tempfile.TemporaryDirectory(prefix="spark-vm-probe-") as directory:
            scratch = Path(directory)
            os.chmod(scratch, 0o755)
            server = "http://archive.ubuntu.com/ubuntu"
            # Use the image's configured package cache first. No kernel installation or host changes.
            run(["apt-get", "install", "-y", "-q", "--no-install-recommends",
                 "qemu-system-x86", "busybox-static", "cpio"], timeout=140)
            image_meta = run(["apt-cache", "depends", "linux-image-virtual"])
            package = next(match for match in re.findall(r"linux-image-[a-z0-9.-]+-generic", image_meta)
                           if re.search(r"linux-image-\d", match))
            run(["apt-get", "download", package], timeout=95, cwd=scratch)
            package_file = next(scratch.glob(f"{package}_*.deb"))
            run(["dpkg-deb", "-x", str(package_file), str(scratch / "kernel")])
            kernel = next((scratch / "kernel/boot").glob("vmlinuz-*"))
            receipt["kernel_package"] = package_file.name
            receipt["qemu"] = run(["qemu-system-x86_64", "--version"]).splitlines()[0]
            receipt["stage"] = "guest_build"
            root = scratch / "guest"
            for path in ("bin", "dev", "proc", "sys", "tmp", "root"):
                (root / path).mkdir(parents=True)
            shutil.copy2(shutil.which("busybox"), root / "bin/busybox")
            (root / "bin/sh").symlink_to("busybox")
            unpack(root, scratch)
            init = root / "init"
            init.write_text("""#!/bin/sh
export PATH=/bin HOME=/root LANG=C
export OPENCODE_DISABLE_AUTOUPDATE=1 OPENCODE_DISABLE_MODELS_FETCH=1
/bin/busybox mount -t devtmpfs devtmpfs /dev
/bin/busybox mount -t proc proc /proc
/bin/busybox mount -t sysfs sysfs /sys
echo SPARK_GUEST_BOOTED
if test ! -e /kaggle/input && test ! -e /run/secrets && test ! -e /mnt/c; then
    echo SPARK_GUEST_NO_HOST_MOUNTS
fi
if version="$(/bin/opencode --version)" && test "$version" = 1.19.6; then
    echo SPARK_GUEST_OPENCODE_1_19_6
fi
/bin/busybox poweroff -f
""")
            init.chmod(0o755)
            ramdisk = scratch / "guest.cpio.gz"
            run(["bash", "-o", "pipefail", "-c",
                 'find . -print0 | cpio --null -o -H newc --quiet | gzip -1 > "$1"',
                 "guest-image", str(ramdisk)], timeout=75, cwd=root)
            receipt["stage"] = "boot"
            command = ["qemu-system-x86_64", "-machine", "q35,accel=tcg", "-cpu", "max",
                       "-m", "1024", "-smp", "2", "-display", "none", "-serial", "stdio",
                       "-monitor", "none", "-nic", "none", "-no-reboot",
                       "-kernel", str(kernel), "-initrd", str(ramdisk),
                       "-append", "console=ttyS0 rdinit=/init panic=1 quiet"]
            try:
                console = run(command, timeout=125)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                raw = error.stdout or ""
                console = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
                receipt["boot_error"] = type(error).__name__
            receipt["console_tail"] = console[-5000:]
            if all(marker in console for marker in ("SPARK_GUEST_BOOTED",
                   "SPARK_GUEST_NO_HOST_MOUNTS", "SPARK_GUEST_OPENCODE_1_19_6")):
                receipt["status"] = "passed_version_probe"
    except (OSError, RuntimeError, subprocess.SubprocessError, StopIteration) as error:
        receipt["error"] = type(error).__name__
        raw = getattr(error, "stdout", None)
        if raw:
            receipt["setup_tail"] = (raw.decode(errors="replace") if isinstance(raw, bytes) else raw)[-3500:]
    OUT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
