#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
root="$PWD"
export PYTHONPATH="$root/src"
export PYTHONUNBUFFERED=1
export OPENENV_HARBOR_AGENT_VERSIONS='{"opencode":"1.19.6"}'
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export SPARK_QEMU_BROKER="$root/scripts/lightning_qemu_capture.py"
export SPARK_OPENCODE_CONFIG="$root/configs/opencode.local.json"
export SPARK_QEMU_IMAGE="$root/guest-image"
export SPARK_BROKER_PYTHON="$root/.venv-broker/bin/python"

sha256sum --check inputs.sha256
mkdir -p "$SPARK_QEMU_IMAGE" "$SPARK_OUTPUT"
echo 'SPARK_LIGHTNING_SETUP environment'
export UV_PROJECT_ENVIRONMENT="$root/.venv-policy"
uv sync --locked --only-group policy --no-install-project --python /usr/bin/python3
export UV_PROJECT_ENVIRONMENT="$root/.venv-broker"
uv sync --locked --only-group broker --no-install-project --python /usr/bin/python3

echo 'SPARK_LIGHTNING_SETUP offline guest'
sudo -n /usr/bin/apt-get update -o Acquire::Retries=1 -o Acquire::http::Timeout=20
sudo -n /usr/bin/apt-get install -y -q --no-install-recommends python3-pip git
sudo -n env PIP_BREAK_SYSTEM_PACKAGES=1 SPARK_QEMU_IMAGE="$SPARK_QEMU_IMAGE" /usr/bin/python3 - "$root" <<'PY'
import os
from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1])
sys.path.insert(0, str(root / 'scripts'))
from kaggle_vm_transport import build_runtime

image = Path(os.environ['SPARK_QEMU_IMAGE'])
kernel, archive = build_runtime(image, root / 'scripts/kaggle_vm_guest.py')
guest_kernel = image / 'vmlinuz'
shutil.copy2(kernel, guest_kernel)
guest_kernel.chmod(0o644)
assert archive == image / 'base.cpio.gz'
PY

echo 'SPARK_LIGHTNING_SETUP CUDA and model'
"$root/.venv-policy/bin/python" - "$root" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
import torch
from spark_opencode_rl.model import REPOSITORY, REVISION, verify_snapshot

if (torch.cuda.device_count() != 1 or 'L40S' not in torch.cuda.get_device_name(0)
        or not torch.cuda.is_bf16_supported() or torch.version.cuda != '12.8'):
    raise SystemExit(f'Expected one BF16 L40S with CUDA 12.8, found torch {torch.__version__}')
print(f'SPARK_LIGHTNING_GPU {torch.cuda.get_device_name(0)} torch={torch.__version__}', flush=True)
root = Path(sys.argv[1])
snapshot = Path(snapshot_download(REPOSITORY, revision=REVISION,
    allow_patterns=['*.json', '*.jinja', '*.safetensors', '*.py']))
verify_snapshot(snapshot)
(root / 'model-path.txt').write_text(str(snapshot), encoding='utf-8')
PY

adapter_hash="$($SPARK_BROKER_PYTHON -c 'import json; print(json.load(open("checkpoint-reload.json"))["adapter_sha256"])')"
exec "$root/.venv-policy/bin/python" -m spark_opencode_rl.policy_job \
  --stage train --main-training --run-id train-20261205-lightning31 \
  --workspace-image isolated-qemu --sandbox-app lightning-job \
  --seconds "$SPARK_TRAIN_SECONDS" --groups 17 --output "$SPARK_OUTPUT" \
  --model "$(cat model-path.txt)" --tasks "$root/tasks" --adapter "$root/checkpoint/adapter" \
  --resume-state "$root/checkpoint/training.pt" --resume-optimizer-step 31 \
  --resume-adapter-sha256 "$adapter_hash" --start-group-index 97 \
  --qualified-tasks "$root/tasks.json" --training-task-order "$root/tasks.json" \
  --full-precision-bf16-reduction --attention-backend efficient_sdpa \
  --turn-limit 2048 --episode-token-limit 8192 --model-context-limit 12288 \
  --opencode-context-limit 10240 --agent-timeout-seconds 240 --action-limit 16 \
  --disable-title --rollout-concurrency 4 --replacement-seeds 2 --max-groups-without-update 3
