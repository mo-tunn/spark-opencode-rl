"""Load the frozen checkpoint in the authorized, already running Kaggle session."""
from __future__ import annotations

import base64
import json
from pathlib import Path

from kaggle_jupyter_link import KaggleKernel

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "artifacts/kaggle-training-task-screen-20261203"


def main():
    module_names = ("__init__.py", "config.py", "model.py", "provider.py", "traces.py")
    files = {f"spark_opencode_rl/{name}": ROOT / "src/spark_opencode_rl" / name
             for name in module_names}
    files["kaggle_step16_runtime.py"] = ROOT / "scripts/kaggle_step16_runtime.py"
    encoded = {name: base64.b64encode(p.read_bytes()).decode() for name, p in files.items()}
    kernel = KaggleKernel(ARTIFACT / "jupyter-url.txt")
    try:
        result = kernel.result(f"""
import base64, json, sys, tempfile
from pathlib import Path
if 'spark_screen_engine' not in globals():
    spark_source_directory = Path(tempfile.mkdtemp(prefix='spark-screen-'))
    for name, data in {encoded!r}.items():
        path = spark_source_directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data))
    sys.path.insert(0, str(spark_source_directory))
    sys.modules.pop('kaggle_step16_runtime', None)
    import kaggle_step16_runtime as spark_screen_runtime
    spark_screen_engine = spark_screen_runtime.load()
print('SPARK_RESULT '+json.dumps({{'policy':spark_screen_engine.revision,'loaded':True,'device':'T4','precision':'FP16'}}))
""", timeout=320)
        (ARTIFACT / "interactive-model-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    except Exception as exc:
        if type(exc) is RuntimeError:
            print(f"Kaggle bootstrap failed: {exc}")
        else:
            print(f"Kaggle bootstrap failed: {type(exc).__name__}")
        raise SystemExit(1) from None
    finally:
        kernel.close()


if __name__ == "__main__":
    main()
