"""Revalidate the current shared attention scorer on the pinned L40S image."""

import json
import subprocess
from decimal import Decimal
from pathlib import Path

import modal

from spark_opencode_rl.budget import Budget
from spark_opencode_rl.model import REVISION

app = modal.App('spark-opencode-rl-parity-fix-probe-20261203')
LOCAL = Path('artifacts/parity-diagnostic-20261202')
RUN_ID = 'parity-fix-probe-20261203a'
TIMEOUT = 300
outputs = modal.Volume.from_name('spark-opencode-rl-runs-v1', create_if_missing=False)
weights = modal.Volume.from_name('spark-opencode-rl-model-v1', create_if_missing=False)

if modal.is_local():
    from modal_app import image

    probe_image = (image.add_local_file('scripts/check-parity-attention.py', '/opt/check-parity-attention.py')
                   .add_local_file(LOCAL / 'replay_cases.step9.json', '/opt/parity-cases.json'))
else:
    probe_image = modal.Image.debian_slim()


@app.function(image=probe_image, gpu='L40S', cpu=(4, 4), memory=(16384, 16384), timeout=TIMEOUT,
              startup_timeout=180, scaledown_window=2, max_containers=1, retries=0,
              volumes={'/spark-runs': outputs, '/spark-model': weights})
def probe():
    run = Path('/spark-runs') / RUN_ID
    run.mkdir(exist_ok=False)
    report = run / 'result.json'
    try:
        subprocess.run(['/opt/venv-policy/bin/python', '/opt/check-parity-attention.py',
                        '--model', '/spark-model/' + REVISION, '--cases', '/opt/parity-cases.json',
                        '--adapter', '/spark-runs/train-20261202e/checkpoints/00009-00029/adapter',
                        '--output', str(report)], check=True, timeout=TIMEOUT - 20)
    finally:
        outputs.commit()
    return json.loads(report.read_bytes())


@app.local_entrypoint()
def launch(credit: str, committed_total: str, committed_stage: str):
    timeout = Budget('train', Decimal(credit), Decimal(committed_total), Decimal(committed_stage),
                     Decimal('3.5'), cleanup_seconds=120, fixed_cost_ceiling=Decimal('.25')).timeout_seconds()
    if timeout < TIMEOUT:
        raise ValueError('Training budget does not cover the capped acceptance check')
    (LOCAL / f'{RUN_ID}-app-id.txt').write_text(app.app_id + '\n', encoding='utf-8')
    print(f'{RUN_ID} {app.app_id}', flush=True)
    print(json.dumps(probe.remote()), flush=True)
