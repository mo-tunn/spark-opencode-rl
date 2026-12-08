"""Replay captured tokens on the same pinned L40S image as training."""

import json
from decimal import Decimal
from pathlib import Path, PurePosixPath
import subprocess

import modal

from spark_opencode_rl.budget import Budget
from spark_opencode_rl.model import REVISION

app = modal.App('spark-opencode-rl-replay-probe')
LOCAL = Path('artifacts/parity-diagnostic-20261202')
REMOTE = PurePosixPath('/opt/replay-probe')
RUN = Path('/spark-runs/replay-probe-20261202b')
PARENT = Path('/spark-runs/train-20261202b/checkpoints/00007-00025/adapter')
TIMEOUT = 480
MODEL_PATH = '/spark-model/' + REVISION
outputs = modal.Volume.from_name('spark-opencode-rl-runs-v1', create_if_missing=False)
weights = modal.Volume.from_name('spark-opencode-rl-model-v1', create_if_missing=False)
if modal.is_local():
    from modal_app import image

    probe_image = (image.add_local_file(LOCAL / 'replay_diagnostic.py', str(REMOTE / 'replay_diagnostic.py'))
                   .add_local_file(LOCAL / 'replay_cases.v3.json', str(REMOTE / 'cases.json')))
else:
    probe_image = modal.Image.debian_slim()


@app.function(image=probe_image, gpu='L40S', cpu=(4, 4), memory=(16384, 16384), timeout=TIMEOUT,
              startup_timeout=180, scaledown_window=2, max_containers=1, retries=0,
              volumes={'/spark-runs': outputs, '/spark-model': weights})
def probe():
    RUN.mkdir(exist_ok=False)
    script = ('from pathlib import Path; import json, sys; '
              'from replay_diagnostic import measure; '
              'measure(json.loads(Path(sys.argv[1]).read_bytes()), '
              '*map(Path, sys.argv[2:]), l40s=True)')
    try:
        subprocess.run(['/opt/venv-policy/bin/python', '-c', script, str(REMOTE / 'cases.json'),
                        MODEL_PATH, str(PARENT), str(RUN / 'parity-diagnostic.json')],
                       cwd=REMOTE, check=True, timeout=TIMEOUT - 30)
    finally:
        outputs.commit()
    return json.loads((RUN / 'parity-diagnostic.json').read_bytes())


@app.local_entrypoint()
def launch(credit: str, committed_total: str, committed_stage: str):
    timeout = Budget('train', Decimal(credit), Decimal(committed_total), Decimal(committed_stage),
                     Decimal('3.5'), cleanup_seconds=120, fixed_cost_ceiling=Decimal('.25')).timeout_seconds()
    if timeout < TIMEOUT:
        raise ValueError('Remaining training budget cannot cover the bounded GPU replay probe')
    print(f'Diagnostic app {app.app_id}, {RUN.name}, maximum worker seconds {TIMEOUT}', flush=True)
    (LOCAL / 'modal-app-id.txt').write_text(app.app_id + '\n', encoding='utf-8')
    print(json.dumps(probe.remote(), indent=2))
