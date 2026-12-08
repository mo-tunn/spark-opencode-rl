"""Measure the Colab device before transferring any evaluation inputs."""
import json

import torch


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The evaluation requires one visible CUDA device")

    device = torch.cuda.get_device_properties(0)
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    sample = torch.ones((64, 64), device="cuda:0", dtype=dtype)
    result = sample @ sample
    torch.cuda.synchronize()
    if not torch.all(result == 64).item() or result.dtype != dtype:
        raise RuntimeError("The accelerator precision probe failed")

    print(json.dumps({
        "device": device.name,
        "cuda_capability": [device.major, device.minor],
        "vram_bytes": device.total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "native_bf16": native_bf16,
        "verified_dtype": str(dtype),
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
