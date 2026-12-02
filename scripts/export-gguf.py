"""Convert a reloaded merged BF16 export with the pinned local llama.cpp tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from spark_opencode_rl.artifacts import create_checksums, verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file


LLAMA_REVISION = "386e41466bcb547203abdbf700a3bab45c7a2067"


def metadata(source: Path, gguf: Path, model: Path, quantization: str) -> dict:
    sys.path.insert(0, str(source / "gguf-py"))
    from gguf import GGUFReader, LlamaFileType

    reader = GGUFReader(gguf)

    def field(name: str):
        item = reader.get_field(name)
        if item is None:
            raise ValueError(f"GGUF is missing required metadata: {name}")
        return item.contents()

    cfg = json.loads((model / "config.json").read_bytes())
    arch = field("general.architecture")
    tokens = field("tokenizer.ggml.tokens")
    tmpl = field("tokenizer.chat_template")
    expected_type = getattr(LlamaFileType, f"MOSTLY_{quantization}").value
    if (arch != "spark2_5" or int(field("general.file_type")) != expected_type
            or len(tokens) != cfg["vocab_size"] or int(field("tokenizer.ggml.bos_token_id")) != cfg["bos_token_id"]
            or int(field("tokenizer.ggml.eos_token_id")) != cfg["eos_token_id"]
            or tmpl != (model / "chat_template.jinja").read_text(encoding="utf-8")):
        raise ValueError("GGUF architecture, format, vocabulary or chat template differs from the verified export")
    return {"architecture": arch, "file_type": expected_type, "vocabulary_size": len(tokens),
            "chat_template_sha256": hashlib.sha256(tmpl.encode()).hexdigest(), "tensor_count": len(reader.tensors)}


def run_command(command: list[str], log: Path, timeout: int) -> None:
    with log.open("wb") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merged", type=Path)
    parser.add_argument("--reload-proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quantization", choices=("Q8_0", "Q4_K_M"), default="Q8_0")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if not args.output.resolve().is_relative_to(root / "artifacts"):
        raise ValueError("Use a new output directory inside artifacts/")
    verify_checksums(args.merged)
    proof = json.loads(args.reload_proof.read_bytes())
    merge = json.loads((args.merged / "merge.json").read_bytes())
    if (not proof["separate_process_reload"] or not merge["parity_pass"]
            or proof["export_checksums_sha256"] != hash_file(args.merged / "checksums.sha256")
            or proof["comparison_sha256"] != merge["comparison_sha256"]):
        raise ValueError("Only the verified local BF16 merge can be converted")

    source = root / ".cache/tools/llama-source-b12902"
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True)
    if revision != LLAMA_REVISION or changed.strip():
        raise ValueError("llama.cpp source does not match the clean pinned revision")
    args.output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(args.output).free < 6 * 1024**3:
        raise ValueError("GGUF conversion needs at least 6 GiB of working disk space")
    model = args.merged / "model"
    gguf = args.output / f"Spark-X2.6-1.7B-GRPO-{args.quantization}.gguf"
    intermediate = gguf if args.quantization == "Q8_0" else args.output / "Spark-X2.6-1.7B-GRPO-BF16.gguf"
    outtype = "q8_0" if args.quantization == "Q8_0" else "bf16"
    converter = source / "convert_hf_to_gguf.py"
    run_command([sys.executable, str(converter), str(model), "--outtype", outtype, "--outfile", str(intermediate)],
                args.output / "conversion.log", 600)
    quantizer_sha = None
    if args.quantization == "Q4_K_M":
        quantizer = Path(".cache/tools/llama/llama-b12902/llama-quantize")
        quantizer_sha = hash_file(quantizer)
        # WSL starts in the repository. Relative POSIX paths avoid host path parsing.
        run_command(["wsl", "-d", "Ubuntu", "--", "timeout", "--kill-after=5s", "570s", "env",
                     "LD_LIBRARY_PATH=.cache/tools/libgomp/usr/lib/x86_64-linux-gnu",
                     quantizer.as_posix(), intermediate.resolve().relative_to(root).as_posix(),
                     gguf.resolve().relative_to(root).as_posix(), "Q4_K_M", "8"], args.output / "quantization.log", 600)
    record = {"schema_version": 1, "llama_revision": LLAMA_REVISION, "converter_sha256": hash_file(converter),
              "quantizer_sha256": quantizer_sha, "merge_reload_proof_sha256": hash_file(args.reload_proof),
              "comparison_sha256": proof["comparison_sha256"], "gguf_name": gguf.name,
              "gguf_sha256": hash_file(gguf), "gguf_bytes": gguf.stat().st_size, "quantization": args.quantization,
              **metadata(source, gguf, model, args.quantization)}
    atomic_write(args.output / "gguf.json", canonical_json(record))
    create_checksums(args.output)
    print(canonical_json(record).decode(), end="")


if __name__ == "__main__":
    main()
