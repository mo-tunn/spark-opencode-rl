# Kaggle evaluation preparation

The local read-only account check is `./scripts/kaggle-doctor.ps1`. It uses the supplied credential file for that process and restores the original environment. Keep credential files outside any notebook package.

Build the local preflight notebook and input receipt from the repository root.

```powershell
$env:PYTHONPATH='src'
python scripts/prepare-kaggle-eval.py
```

The outputs are under `artifacts/kaggle-eval-preflight/`. The notebook runs a synthetic isolation probe and requires internet for the pinned public OpenCode archive and, when needed, bubblewrap. Use a private notebook and one accelerator. The local build verifies the 30 frozen task hashes and emits a separate receipt. The notebook itself contains neither task inputs nor model files. Run `./scripts/kaggle-preflight-status.ps1` to read the exact submitted version and fetch its receipt after completion.

The sandbox probe starts a private network namespace with loopback only, then checks native OpenCode 1.19.6 in a disposable agent namespace. The agent sees its candidate directory and can reach only the probe listener in that namespace. The verifier gets a separate network namespace, a read-only view of the candidate and its own writable logs. The probe must pass on the actual notebook host. The local WSL result verifies only the probe on WSL.

The accelerator check requires one CUDA device with native BF16 support and executes a BF16 matrix multiply. It does not establish model memory capacity. After the final continuation checkpoint has been independently reloaded, verify model loading and the configured context in the trusted process, then verify a native OpenCode and capture round trip on a training-only smoke task. If Kaggle denies the required namespace operations, use only its accelerator with a separately isolated harness after establishing a private authenticated connection. Keep the frozen test set excluded from these checks.

The planned comparison uses [kaggle-eval.toml](../configs/kaggle-eval.toml). The two arms are pinned base BF16 and the continuation's final reloaded LoRA BF16. The 30 frozen tasks were used in the original experiment, so repeat results apply to this task set. The user approved private Kaggle uploads for this evaluation on 2026-12-02. The notebook package omits credentials and runs preflight before any transfer of model or benchmark material.

The synthetic GPU preflight was uploaded as private notebook `metekizilcik/spark-bf16-preflight-20261202-152702/1` with `NvidiaL4X1` requested and a 360-second runtime cap. Private visibility was confirmed from metadata fetched through the CLI. The separate `-cpu/1` diagnostic runs the sandbox test while the GPU is queued. Its receipt cannot verify the GPU host. Read that status with `./scripts/kaggle-preflight-status.ps1 -Cpu`.

The CPU notebook completed and returned a failed isolation gate. Its kernel denied creation of the private user and network namespace with `Operation not permitted`. Its receipt is in `artifacts/kaggle-eval-preflight/cpu-kaggle-output/spark-preflight.json` with SHA-256 `c78c05d5e860e4a9b837c25b7366de41370d3334ff367aea6313bd70e96ad290`. The GPU notebook remained queued at the last observation. A successful notebook run status indicates the diagnostic wrote its receipt, and only the receipt can establish a passed gate.

If the GPU host denies the namespace too, a candidate split setup uses the official Kaggle Jupyter Server connection for inference. WSL runs the isolated OpenCode agent and separate verifier. Only the trusted inference broker holds the authenticated Kaggle endpoint. This route requires an active Kaggle Jupyter server with a BF16-capable GPU and a passing isolated round trip before benchmarking. [Kaggle Jupyter Server documentation](https://www.kaggle.com/docs/notebooks)
