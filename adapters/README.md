# LoRA adapters

Three PEFT LoRA checkpoints from the training lineage, published as Git LFS
objects. All three were trained on the pinned Spark X2.6 1.7B post-trained
checkpoint (`XHToken/Spark-X2.6-1.7B` at revision
`0e60633b345b19ba9f56ed1fda197acd271e8546`) with rank 16, alpha 32, dropout 0
and BF16 master weights.

| Directory | Optimizer step | Source run | File SHA-256 (adapter_model.safetensors) |
| --- | ---: | --- | --- |
| `step19/` | 19 | `train-20261204-screened19` (`00019-00066`) | `3b7988fd227d2a1791c441812002bed2ec032902e5442751ce48e32b7a36c9d2` |
| `step41/` | 41 | `train-20261205-modal31` (`00041-00113`) | `d7d86704b0e0ebdfdfa4e5a29ae225f1eafd14abda335c137dcc18a78f2e03f8` |
| `step64/` | 64 | `train-20261205-pool100-16k49` (`00064-00175`) | `fe406612e6cc304f9368cfe1547ada5f33c1e259369392ff7e43ba2d53d2d06b` |

Every checkpoint in the lineage was reloaded in a fresh process (adapter,
optimizer state and RNG) before it was used as a parent. The file hashes above
are the ones on disk in this repository; the reload proofs in
`reports/` and `docs/progress.md` record the separate state-dict digests.

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(
    "XHToken/Spark-X2.6-1.7B",
    revision="0e60633b345b19ba9f56ed1fda197acd271e8546",
    torch_dtype="bfloat16",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base, "adapters/step41")
```

The adapters are research artifacts, not a general-purpose coding model. The
paired evaluations found no statistically reliable improvement over the base
policy; see the main README.

## License

The adapters are derivative works of Spark X2.6 1.7B, which is distributed
under Apache 2.0. See `licenses/Spark-plugin.txt` and the upstream model card
for the full terms.
