"""Source and checkpoint binding for an opt-in cached inference profile."""

import math
from pathlib import Path

from .config import hash_file
from .model import REVISION

THRESHOLDS = {"mae": .03, "max_error": .22}
PROFILE_CASES = ("identical", "long-identical", "nearby", "uneven")
PROFILE_WIDTHS = (2, 4, 8, 16)
MAX_PROFILE_VRAM = 38 * 1024**3
SOURCE_FILES = ("model.py", "fast_decode.py", "parity_attention.py", "episode_grpo.py",
                "provider.py", "inference_queue.py", "engine_http.py", "inference_gate.py", "modal_cli.py")
ROOT_SOURCE_FILES = ("modal_inference_profile.py", "scripts/profile-spark-inference.py")


def inference_source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    package = Path(__file__).parent
    files = {f"src/spark_opencode_rl/{name}": package / name for name in SOURCE_FILES}
    files.update({name: root / name for name in ROOT_SOURCE_FILES})
    return {name: hash_file(path) for name, path in sorted(files.items())}


def passes_parity(rows: list[dict]) -> bool:
    return bool(rows) and all(
        isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) and 0 <= row[key] <= limit
        for row in rows for key, limit in THRESHOLDS.items()
    )


def verify_inference_profile(report: dict, *, checkpoint: str, adapter_sha256: str, width: int,
                             context_limit: int = 12288) -> None:
    if (report.get("schema_version") != 5 or report.get("status") != "finished"
            or report.get("gpu") != "NVIDIA L40S"
            or report.get("torch") != "2.8.0+cu128" or report.get("base_revision") != REVISION
            or report.get("checkpoint") != checkpoint or report.get("adapter_sha256") != adapter_sha256
            or report.get("source_hashes") != inference_source_hashes()
            or type(report.get("total_vram_bytes")) is not int or report["total_vram_bytes"] <= 0
            or report.get("vram_utilization_basis") != "peak PyTorch allocated bytes; not NVML device-wide usage"
            or report.get("thresholds") != THRESHOLDS
            or report.get("context_limit", 12288) != context_limit
            or report.get("bf16_reduced_precision_reduction") is not False):
        raise ValueError("Inference profile differs from the selected L40S runtime or checkpoint")

    cases = report.get("cases", [])
    if tuple(case.get("id") for case in cases) != PROFILE_CASES:
        raise ValueError("Inference profile is missing a required prompt set")
    if context_limit > 12288:
        probe = report.get("long_context_backward", {})
        if (not context_limit - 32 <= probe.get("sequence_tokens", 0) <= context_limit
                or not math.isfinite(probe.get("loss", math.nan))
                or not 0 < probe.get("gradient_norm", 0) < math.inf
                or not 0 < probe.get("peak_allocated_bytes", 0) <= MAX_PROFILE_VRAM):
            raise ValueError("Extended context requires replay-valid backward evidence near the context limit")
    candidate = [case.get("measurements", {}).get(f"cached_{width}", {}) for case in cases]
    baseline = [case.get("measurements", {}).get("hf", {}) for case in cases]
    if width not in PROFILE_WIDTHS or not any(width in row.get("batch_sizes", []) for row in candidate):
        raise ValueError(f"Cached inference width {width} was not exercised")
    for case, row, reference in zip(cases, candidate, baseline, strict=True):
        audits = row.get("trl_parity", [])
        reference_audits = reference.get("trl_parity", [])
        accelerated = row.get("accelerated_rows", [])
        fallback_matches = row.get("fallback_matches_reference", [])
        expected_rows = len(case.get("prompt_tokens", []))
        if (expected_rows < width or len(audits) != expected_rows or len(reference_audits) != expected_rows
                or len(accelerated) != expected_rows or len(fallback_matches) != expected_rows):
            raise ValueError("Inference profile lacks row-level backend or replay evidence")
        for stats, reference_stats, cached, fallback_match in zip(
                audits, reference_audits, accelerated, fallback_matches, strict=True):
            if cached is True and fallback_match is None and passes_parity([stats]):
                continue
            if cached is False and fallback_match is True and stats == reference_stats:
                continue
            raise ValueError(f"Cached inference width {width} did not pass TRL replay parity or exact HF fallback")
    if not any(any(row["accelerated_rows"]) for row in candidate):
        raise ValueError(f"Cached inference width {width} did not pass TRL replay parity")
    if any(not 0 < row.get("peak_allocated_bytes", 0) <= MAX_PROFILE_VRAM
           or row.get("total_vram_bytes") != report["total_vram_bytes"]
           or not math.isclose(row.get("peak_allocated_vram_percent", -1),
                               100.0 * row["peak_allocated_bytes"] / report["total_vram_bytes"],
                               rel_tol=1e-5, abs_tol=1e-5)
           for row in candidate):
        raise ValueError("Cached inference did not leave the required L40S memory headroom")
    for row in candidate + baseline:
        for key in ("seconds", "output_tokens"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Inference profile lacks valid timing or token evidence")
    tokens_per_second = lambda rows: sum(row["output_tokens"] for row in rows) / sum(row["seconds"] for row in rows)
    if tokens_per_second(candidate) <= tokens_per_second(baseline):
        raise ValueError(f"Cached inference width {width} did not improve measured token throughput")
