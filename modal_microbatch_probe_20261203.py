"""Check long-prompt Spark microbatch sampling and replay on one L40S."""

import json
import subprocess
import time
from pathlib import Path

import modal

from spark_opencode_rl.model import REVISION

app = modal.App("spark-opencode-rl-microbatch-probe-20261203")
RUN_ID = "microbatch-probe-20261203b"
TIMEOUT = 300
outputs = modal.Volume.from_name("spark-opencode-rl-runs-v1", create_if_missing=False)
weights = modal.Volume.from_name("spark-opencode-rl-model-v1", create_if_missing=False)

if modal.is_local():
    from modal_app import image

    probe_image = image
else:
    probe_image = modal.Image.debian_slim()


@app.function(image=probe_image, gpu="L40S", cpu=(4, 4), memory=(16384, 16384), timeout=TIMEOUT,
              startup_timeout=180, scaledown_window=2, max_containers=1, retries=0,
              volumes={"/spark-runs": outputs, "/spark-model": weights})
def probe():
    run = Path("/spark-runs") / RUN_ID
    run.mkdir(exist_ok=False)
    result_path = run / "result.json"
    try:
        code = r'''
import json, time, torch
from pathlib import Path
from peft import PeftModel
from spark_opencode_rl.model import REVISION, load_policy, sample_batch, replay_logprobs
from spark_opencode_rl.parity_attention import shared_attention

base, tokenizer = load_policy(Path('/spark-model/' + REVISION), 'cuda', enable_lora=False)
policy = PeftModel.from_pretrained(base, '/spark-runs/train-20261202g/checkpoints/00012-00045/adapter', is_trainable=False).eval()
texts = [
  'Fix the Python repository bug described below. Read the source, make a patch, and verify it. ' * 420,
  'Implement and test the requested Python change. Preserve existing behavior outside the bug. ' * 760,
]
prompts = [tuple(tokenizer.encode(text, add_special_tokens=False)) for text in texts]
prompts = [(tokenizer.bos_token_id, *p) for p in prompts]
if max(map(len, prompts)) + 8 > 12288:
    raise ValueError('Probe prompt exceeded the pinned context budget')
with shared_attention(base):
  start = time.perf_counter()
  batched = sample_batch(policy, tokenizer, prompts, seeds=[113, 229], max_new_tokens=[8, 8], context_limit=12288)
  elapsed = time.perf_counter() - start
  audits=[]
  for item in batched:
    scores = replay_logprobs(policy, item).float().tolist()
    errors=[abs(a-b) for a,b in zip(item.logprobs, scores, strict=True)]
    audits.append({'prompt_tokens':len(item.prompt_ids),'output_tokens':len(item.output_ids),
                   'max_replay_error':max(errors),'mae':sum(errors)/len(errors),
                   'loss_mask_tokens':len(item.output_ids)})
  report={'schema_version':1,'run_id':'microbatch-probe-20261203b','status':'passed',
          'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
          'batch_size':len(batched),'elapsed_seconds':elapsed,
          'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'audits':audits}
  if any(a['max_replay_error']>.22 or a['mae']>.03 or a['output_tokens']<1 for a in audits):
    report['status']='failed_parity'
    raise ValueError(json.dumps(report))
  print(json.dumps(report),flush=True)
  open('/tmp/probe-result.json','w').write(json.dumps(report))
'''
        script = Path("/tmp/probe.py")
        script.write_text(code)
        subprocess.run(["/opt/venv-policy/bin/python", str(script)], check=True, timeout=TIMEOUT - 20)
        result_path.write_bytes(Path("/tmp/probe-result.json").read_bytes())
    finally:
        outputs.commit()
    return json.loads(result_path.read_bytes())


@app.local_entrypoint()
def launch():
    print(json.dumps(probe.remote()), flush=True)
