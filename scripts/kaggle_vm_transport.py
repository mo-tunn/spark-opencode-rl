"""Build a minimal Linux guest and exchange bounded JSON over its console."""
from __future__ import annotations

import json
import os
import re
import selectors
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

from kaggle_vm_probe import run, unpack


def copy_elf(path, root, relative):
    path = Path(path).resolve(strict=True)
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    target.chmod(0o755)
    result = run(["ldd", str(path)])
    if "not found" in result:
        raise RuntimeError("Missing dependency in guest executable")
    for name in re.findall(r"(?:^\s*|=> )(/\S+) \(", result, re.MULTILINE):
        dest = root / name.lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, dest)


def make_archive(root, target):
    run(["bash", "-o", "pipefail", "-c",
         'find . -print0 | cpio --null -o -H newc --quiet | gzip -1 > "$1"',
         "vm-image", str(target)], timeout=110, cwd=root)


def _apt(command, *, timeout, **options):
    try:
        return run(command, timeout=timeout, **options)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"APT {command[1]} failed: {error.stdout[-3500:]}") from error


def build_runtime(scratch, guest_script):
    install = ["apt-get", "install", "-y", "-q", "--no-install-recommends",
               "qemu-system-x86", "busybox-static", "cpio"]
    try:
        _apt(install, timeout=140)
    except RuntimeError as error:
        print(str(error), flush=True)
        _apt(["apt-get", "update", "-o", "Acquire::Retries=1", "-o", "Acquire::http::Timeout=15"], timeout=105)
        _apt(install, timeout=140)
    image_meta = run(["apt-cache", "depends", "linux-image-virtual"])
    package = next(match for match in re.findall(r"linux-image-[a-z0-9.-]+-generic", image_meta)
                   if re.search(r"linux-image-\d", match))
    os.chmod(scratch, 0o755)
    _apt(["apt-get", "download", package], timeout=95, cwd=scratch)
    run(["dpkg-deb", "-x", str(next(scratch.glob(f"{package}_*.deb"))), str(scratch / "kernel")])
    kernel = next((scratch / "kernel/boot").glob("vmlinuz-*"))
    root = scratch / "base"
    for path in ("bin", "usr/bin", "dev", "proc", "sys", "tmp", "root", "etc", "fixture", "opt"):
        (root / path).mkdir(parents=True)
    (root / "root").chmod(0o700)
    (root / "tmp").chmod(0o1777)
    (root / "etc/passwd").write_text("root:x:0:0:root:/root:/bin/sh\nagent:x:65534:65534:agent:/home/agent:/bin/sh\n")
    (root / "etc/group").write_text("root:x:0:\nagent:x:65534:\n")
    (root / "etc/hosts").write_text("127.0.0.1 localhost\n")
    shutil.copy2(shutil.which("busybox"), root / "bin/busybox")
    for name in ("sh", "cat", "find", "chmod", "echo", "ls", "sed", "grep", "head", "tail",
                 "cp", "mv", "rm", "mkdir", "env", "touch", "pwd", "diff", "sort", "cut",
                 "uname", "which", "id", "wc", "tr", "xargs", "stat", "sleep", "readlink",
                 "dirname", "basename"):
        (root / "bin" / name).symlink_to("busybox")
    copy_elf("/usr/bin/bash", root, "usr/bin/bash")
    (root / "bin/bash").symlink_to("/usr/bin/bash")
    locale = Path("/usr/lib/locale/C.utf8")
    if locale.is_dir():
        shutil.copytree(locale, root / locale.relative_to("/"))
    copy_elf(shutil.which("git"), root, "usr/bin/git")
    unpack(root, scratch)
    executable = Path(sys.executable)
    copy_elf(executable, root, str(executable).lstrip("/"))
    if executable != Path("/usr/bin/python3"):
        (root / "usr/bin/python3").symlink_to(str(executable))
    stdlib = Path(sysconfig.get_path("stdlib"))
    shutil.copytree(stdlib, root / str(stdlib).lstrip("/"), symlinks=True,
                    ignore=shutil.ignore_patterns("dist-packages", "site-packages", "__pycache__", "test", "tests"))
    extensions = root / str(stdlib).lstrip("/") / "lib-dynload"
    for module in extensions.glob("*.so"):
        relative = module.relative_to(root)
        copy_elf(stdlib / "lib-dynload" / module.name, root, str(relative))
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--quiet",
         "--target", str(root / "opt/pydeps"), "pytest==8.4.2"], timeout=120)
    shutil.copy2(guest_script, root / "fixture/guest.py")
    init = root / "init"
    init.write_text("""#!/bin/sh
export PATH=/bin:/usr/bin HOME=/root LANG=C.UTF-8
/bin/busybox mount -t devtmpfs devtmpfs /dev
/bin/busybox mount -t proc proc /proc
/bin/busybox mount -t sysfs sysfs /sys
/bin/busybox chmod 600 /dev/ttyS0
/bin/busybox stty -F /dev/ttyS0 raw -echo
exec </dev/ttyS0 >/dev/ttyS0 2>&1
/usr/bin/python3 /fixture/guest.py
/bin/busybox poweroff -f
""")
    init.chmod(0o755)
    base = scratch / "base.cpio.gz"
    make_archive(root, base)
    return kernel, base


def run_guest(scratch, kernel, base, overlay, on_request, timeout=420):
    extra = overlay.parent / "overlay.cpio.gz"
    package = overlay.parent / "initrd.gz"
    make_archive(overlay, extra)
    with package.open("wb") as out:
        for path in (base, extra):
            with path.open("rb") as chunk:
                shutil.copyfileobj(chunk, out)
    cmd = ["qemu-system-x86_64", "-machine", "q35,accel=tcg", "-cpu", "max",
           "-m", "1536", "-smp", "2", "-display", "none", "-serial", "stdio",
           "-monitor", "none", "-nic", "none", "-no-reboot", "-kernel", str(kernel),
           "-initrd", str(package), "-append", "console=ttyS0 rdinit=/init panic=1 quiet"]
    console = overlay.parent / "guest-console.log"
    deadline = time.monotonic() + timeout
    with console.open("wb") as log, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=0) as proc, selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        pending = b""
        try:
            while time.monotonic() < deadline:
                if not selector.select(max(0, min(1, deadline - time.monotonic()))):
                    continue
                data = os.read(proc.stdout.fileno(), 65536)
                if not data:
                    break
                log.write(data)
                pending += data
                if len(pending) > 2000000:
                    raise ValueError("Guest console frame exceeded its limit")
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if not line.startswith(b"SPARK:"):
                        continue
                    message = json.loads(line.removeprefix(b"SPARK:"))
                    if message["kind"] == "inference":
                        answer = json.dumps(on_request(message), allow_nan=False).encode() + b"\n"
                        view = memoryview(answer)
                        try:
                            while view:
                                view = view[os.write(proc.stdin.fileno(), view):]
                        except BrokenPipeError:
                            # The agent may have timed out while inference was still running.
                            # Drain its terminal receipt if the VM already wrote it.
                            continue
                    else:
                        return message
            raise RuntimeError("Guest exited or timed out before providing a receipt")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
