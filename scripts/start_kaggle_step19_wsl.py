"""Load the sealed step-19 FP16 policy in an authorized Kaggle notebook session."""
from __future__ import annotations

import base64
import argparse
import hashlib
import json

from kaggle_jupyter_link import KaggleKernel
from kaggle_wsl_episode import ROOT, STEP19_BASE, STEP19_FRESH_BASE, load_selection
from run_kaggle_step16_screen import CONNECTION_FILE, STEP19_FP16_POLICY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh50", action="store_true", help="Keep the new model receipt in the fresh-screen directory")
    args = parser.parse_args()
    output = STEP19_FRESH_BASE if args.fresh50 else STEP19_BASE
    _, selection_path = load_selection(True)
    selection = json.loads(selection_path.read_bytes())
    launch = ROOT / "artifacts/kaggle-step19-offline-task-screen-launch"
    manifest = json.loads((launch / "launch-manifest.json").read_bytes())
    if hashlib.sha256(selection_path.read_bytes()).hexdigest() != manifest["selection_sha256"]:
        raise ValueError("Frozen selection hash differs")
    frozen = ROOT / "artifacts/kaggle-step19-offline-screen-resources-upload/runtime/src/spark_opencode_rl"
    resources_bytes = (frozen.parents[2] / "resources-manifest.json").read_bytes()
    if hashlib.sha256(resources_bytes).hexdigest() != manifest["resource_manifest_sha256"]:
        raise ValueError("Frozen notebook resources manifest hash differs")
    resources = json.loads(resources_bytes)
    pins = {row["path"]: row["sha256"] for row in resources["runtime_files"]}
    modules = ("__init__.py", "config.py", "model.py", "provider.py", "traces.py")
    files = {f"spark_opencode_rl/{name}": (frozen / name).read_bytes() for name in modules}
    for name, data in files.items():
        if hashlib.sha256(data).hexdigest() != pins[f"runtime/src/{name}"]:
            raise ValueError("Frozen notebook runtime source hash differs")
    runner = launch / "remote-a-v2/spark-step19-offline-task-screen.py"
    runner_bytes = runner.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(runner_bytes).hexdigest() != manifest["corrected_runner_sha256"]:
        raise ValueError("Frozen FP16 loader hash differs")
    files["spark_step19_loader.py"] = runner_bytes
    encoded = {name: base64.b64encode(data).decode() for name, data in files.items()}
    kernel = KaggleKernel(CONNECTION_FILE)
    try:
        state = kernel.result(f"""
import base64, hashlib, json, os, sys
from pathlib import Path
def _spark_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
_spark_selection = {selection!r}
_spark_expected = {{'adapter_model.safetensors': _spark_selection['adapter_file_sha256'],
                    'adapter_config.json': _spark_selection['adapter_config_sha256']}}
def _spark_adapter_ok(path):
    return all((path / name).is_file() and _spark_hash(path / name) == digest
               for name, digest in _spark_expected.items())
_spark_work = Path('/kaggle/working/spark-step19-wsl-runtime')
_spark_work.mkdir(mode=0o700, parents=True, exist_ok=True)
_spark_adapter = next((p.parent for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
                       if _spark_adapter_ok(p.parent)), _spark_work / 'adapter')
_spark_old = getattr(globals().get('spark_screen_engine'), 'revision', None)
print('SPARK_RESULT '+json.dumps({{'existing': _spark_old, 'adapter_ready': _spark_adapter_ok(_spark_adapter)}}))
""", timeout=45)
        if not state["adapter_ready"]:
            source = ROOT / "artifacts/kaggle-step19-offline-private-upload"
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                path = source / name
                expected = selection["adapter_config_sha256" if name.endswith(".json") else "adapter_file_sha256"]
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError("Local sealed adapter differs")
                    stream.seek(0)
                    offset = 0
                    while chunk := stream.read(512 * 1024):
                        payload = base64.b64encode(chunk).decode()
                        ack = kernel.result(f"""
_spark_adapter.mkdir(mode=0o700, exist_ok=True)
_spark_part = _spark_adapter / {name + '.part'!r}
with _spark_part.open({'wb' if offset == 0 else 'r+b'!r}) as stream:
    stream.seek({offset})
    stream.write(base64.b64decode({payload!r}))
    _spark_offset = stream.tell()
print('SPARK_RESULT '+json.dumps(_spark_offset))
""", timeout=35)
                        offset += len(chunk)
                        if ack != offset:
                            raise RuntimeError("Incomplete private adapter transfer")
                        if offset % (8 * 1024 * 1024) == 0:
                            print(f"Transferred {offset // (1024 * 1024)} MiB of step-19 adapter", flush=True)
                kernel.execute(f"""
_spark_part = _spark_adapter / {name + '.part'!r}
if _spark_hash(_spark_part) != {expected!r}:
    raise ValueError('Step-19 adapter transfer hash mismatch')
_spark_part.replace(_spark_adapter / {name!r})
""", timeout=35)
        result = kernel.result(f"""
if not _spark_adapter_ok(_spark_adapter):
    raise ValueError('Sealed checkpoint hash mismatch')
if getattr(globals().get('spark_screen_engine'), 'revision', None) != {STEP19_FP16_POLICY!r}:
    if 'spark_screen_engine' in globals():
        del spark_screen_engine
        import gc
        gc.collect()
        if 'torch' in sys.modules:
            sys.modules['torch'].cuda.empty_cache()
    for _spark_name, _spark_blob in {encoded!r}.items():
        _spark_file = _spark_work / _spark_name
        _spark_file.parent.mkdir(parents=True, exist_ok=True)
        _spark_file.write_bytes(base64.b64decode(_spark_blob))
    for _spark_module in list(sys.modules):
        if _spark_module == 'spark_step19_loader' or _spark_module.split('.')[0] == 'spark_opencode_rl':
            sys.modules.pop(_spark_module)
    sys.path.insert(0, str(_spark_work))
    import spark_step19_loader
    spark_screen_engine, spark_step19_device = spark_step19_loader.load_policy(
        _spark_selection, _spark_adapter / 'adapter_model.safetensors')
    if spark_screen_engine.revision != {STEP19_FP16_POLICY!r}:
        raise ValueError('FP16 runtime policy differs from the separate Kaggle load receipts')
from dataclasses import asdict as _spark_asdict
def _spark_step19_respond(engine, request, seed, index):
    from torch import cuda
    try:
        return _spark_asdict(engine.complete(request, seed=seed, call_index=index))
    except cuda.OutOfMemoryError:
        pass
    # Clear abandoned allocations outside the except block so IPython does not
    # retain a CUDA traceback across episodes. This attempt remains unscored.
    import gc
    gc.collect()
    cuda.empty_cache()
    return {{'error': 'CUDA OutOfMemoryError'}}
from types import SimpleNamespace as _spark_namespace
spark_screen_runtime = _spark_namespace(respond=_spark_step19_respond)
print('SPARK_RESULT '+json.dumps(spark_step19_device))
""", timeout=420)
        output.mkdir(parents=True, exist_ok=True)
        (output / "interactive-model-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    finally:
        kernel.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        detail = f": {error}" if type(error) is RuntimeError else ""
        raise SystemExit(f"Step-19 bootstrap stopped: {type(error).__name__}{detail}") from None
