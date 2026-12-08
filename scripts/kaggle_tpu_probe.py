"""Verify that the requested accelerator actually runs a PyTorch/XLA graph."""

import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time


os.environ['PJRT_DEVICE'] = 'TPU'
output = Path('/kaggle/working/tpu-probe.json')
receipt = {'status': 'starting', 'python': sys.version.split()[0]}
for package in ('torch', 'torch-xla', 'libtpu', 'jax'):
    try:
        receipt[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        receipt[package] = None
print(json.dumps(receipt), flush=True)
try:
    import torch
    import torch_xla
    import torch_xla.runtime as xr

    device = torch_xla.device()
    started = time.monotonic()
    lhs = torch.full((1024, 1024), 2, device=device, dtype=torch.bfloat16)
    rhs = torch.full((1024, 1024), 3, device=device, dtype=torch.bfloat16)
    result = (lhs @ rhs)[0, 0].item()
    if result != 6144 or xr.device_type() != 'TPU':
        raise ValueError('Unexpected TPU BF16 computation result')
    receipt.update(status='passed', device_type=xr.device_type(), device=str(device),
                   runtime_devices=xr.global_runtime_device_count(), seconds=time.monotonic() - started)
except Exception as error:
    receipt.update(status='failed', reason=f'{type(error).__name__}: {error}')
    raise
finally:
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)
