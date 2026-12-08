# Kaggle evaluation preparation

## Hardware correction — 2026-12-03

The available Kaggle accelerator is **2× NVIDIA T4**, not an L4. T4 is compute capability 7.5; NVIDIA's compute-capability table places BF16-capable Ampere GPUs at 8.0 and above. Do not run the required BF16 base/LoRA comparison or label T4 measurements as BF16 qualification. FP16 on T4 can support exploratory screening only, reported separately from the target BF16 experiment.

The two T4 devices have separate memory. Each run selects one T4. The step-16 FP16 short probe passed twice. A synthetic follow-up with 10,240 input and 64 output tokens peaked at 10.76 GiB PyTorch allocated and 13.91 GiB reserved on the 14.56 GiB device. Native OpenCode in WSL used the authenticated Kaggle Jupyter session for the first training task. The separate verifier scored four seeds in 69–228 seconds per episode. Full episode memory remains unmeasured. See [the task-screen status report](../reports/kaggle-step16-task-screen.md).

For the exact experiment, keep the configured BF16 comparison and wait for a BF16-capable accelerator. A separate T4 task-screen notebook can use FP16 inference on one T4; 1.724B FP16 weights need about 3.21 GiB, so a batch-one screen is plausible on 16 GB, subject to measuring actual context/KV-cache memory. Use training-split tasks only. Count complete verifier-scored episodes toward the exploratory task success estimate even if their trace fails parity; log parity separately, and never feed those FP16 traces to GRPO. Timeouts and infrastructure failures are censored with explicit reasons. Recheck nominated tasks online in the BF16 training run, where only parity-valid traces can update the policy. Do not use the held-out evaluation set for task selection. See the [training-signal plan](../reports/training-signal-improvement-plan.md).

The local read-only account check is `./scripts/kaggle-doctor.ps1`. It uses the supplied credential file for that process and restores the original environment. Keep credential files outside any notebook package.

Build the local preflight notebook and input receipt from the repository root.

```powershell
$env:PYTHONPATH='src'
python scripts/prepare-kaggle-eval.py
```

The outputs are under `artifacts/kaggle-eval-preflight/`. The notebook runs a synthetic isolation probe and requires internet for the pinned public OpenCode archive and, when needed, bubblewrap. Use a private notebook. The local build verifies the 30 frozen task hashes and emits a separate receipt. The notebook itself contains neither task inputs nor model files. Run `./scripts/kaggle-preflight-status.ps1` to read the exact submitted version and fetch its receipt after completion. The existing BF16 preflight is expected to fail on T4; it must not be changed to FP16 and then treated as the required BF16 gate.

The sandbox probe starts a private network namespace with loopback only, then checks native OpenCode 1.19.6 in a disposable agent namespace. The agent sees its candidate directory and can reach only the probe listener in that namespace. The verifier gets a separate network namespace, a read-only view of the candidate and its own writable logs. The probe must pass on the actual notebook host. The local WSL result verifies only the probe on WSL.

The exact-comparison accelerator check requires native BF16 support and executes a BF16 matrix multiply. It does not establish model memory capacity. T4 does not satisfy this gate. After the final continuation checkpoint has been independently reloaded on a BF16-capable device, verify model loading and the configured context in the trusted process, then verify a native OpenCode and capture round trip on a training-only smoke task. If Kaggle denies the required namespace operations, use only its accelerator with a separately isolated harness after establishing a private authenticated connection. Keep the frozen test set excluded from these checks.

The planned comparison uses [kaggle-eval.toml](../configs/kaggle-eval.toml). The two arms are pinned base BF16 and the continuation's final reloaded LoRA BF16. The 30 frozen tasks were used in the original experiment, so repeat results apply to this task set. The user approved private Kaggle uploads for this evaluation on 2026-12-02. The notebook package omits credentials and runs preflight before any transfer of model or benchmark material. This plan is **not executable on the available T4×2 hardware as a BF16 comparison**; use a BF16-capable device or clearly label any FP16 T4 run exploratory and outside the confirmatory BF16 result.

The synthetic GPU preflight was uploaded as private notebook `metekizilcik/spark-bf16-preflight-20261202-152702/1` with `NvidiaL4X1` requested and a 360-second runtime cap. Private visibility was confirmed from metadata fetched through the CLI. The separate `-cpu/1` diagnostic runs the sandbox test while the GPU is queued. Its receipt cannot verify the GPU host. Read that status with `./scripts/kaggle-preflight-status.ps1 -Cpu`. These are historical L4-request artifacts, not a T4×2 validation.

The CPU notebook completed and returned a failed isolation gate. Its kernel denied creation of the private user and network namespace with `Operation not permitted`. Its receipt is in `artifacts/kaggle-eval-preflight/cpu-kaggle-output/spark-preflight.json` with SHA-256 `c78c05d5e860e4a9b837c25b7366de41370d3334ff367aea6313bd70e96ad290`. The GPU notebook remained queued at the last observation. A successful notebook run status indicates the diagnostic wrote its receipt, and only the receipt can establish a passed gate.

If the GPU host denies the namespace too, a candidate split setup uses the official Kaggle Jupyter Server connection for inference. WSL runs the isolated OpenCode agent and separate verifier. Only the trusted inference broker holds the authenticated Kaggle endpoint. This route requires an active Kaggle Jupyter server and a passing isolated round trip. It still cannot provide the required BF16 comparison on T4×2; a BF16-capable GPU is required for that result. [Kaggle Jupyter Server documentation](https://www.kaggle.com/docs/notebooks)

Sources: NVIDIA, [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus) (T4 7.5; L4/L40S 8.9) and [Ampere Architecture in Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) (BF16 Tensor Core support).
