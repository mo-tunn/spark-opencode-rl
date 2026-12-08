"""Submit the 100-task private TPU screen after the hardware and model gates."""

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fresh_handoff', ROOT / 'scripts/start-kaggle-fresh50-detached.py')
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)
SOURCE = ROOT / 'artifacts/kaggle-step19-tpu100'
LAUNCH = SOURCE / 'launch'
DATASET = 'metekizilcik/spark-step19-tpu100-inputs'
PILOT = 'metekizilcik/spark-step19-tpu100-pilot'
FULL = 'metekizilcik/spark-step19-tpu100'
HARDWARE = 'metekizilcik/spark-tpu-v5e8-probe/1'


def prepare():
    selection_path = SOURCE / 'selection.json'
    selection = json.loads(selection_path.read_bytes())
    tasks = selection['task_selection']
    if len(tasks) != 100 or len({row['id'] for row in tasks}) != 100:
        raise ValueError('Expected 100 verified training-only tasks')
    fresh = ROOT / 'artifacts/kaggle-step19-fresh50'
    old = json.loads((fresh / 'selection.json').read_bytes())['task_selection']
    if ({row['id'] for row in tasks} & {row['id'] for row in old}
            or {row['codebase'] for row in tasks} & {row['codebase'] for row in old}):
        raise ValueError('TPU tasks overlap the previous 50-task pool')
    receipt = json.loads((fresh / 'interactive-model-receipt.json').read_bytes())
    handoff.put(SOURCE / 'interactive-model-receipt.json', receipt)
    handoff.put(SOURCE / 'interactive-screen-summary.json', dict(
        attempted=0, policy=receipt['policy'], selection_sha256=handoff.hash_file(selection_path),
        tasks=[dict(task=row['id'], episodes=[dict(seed=ep['seed'], attempts=[]) for ep in row['episodes']])
               for row in tasks]))
    handoff.SOURCE, handoff.OUT, handoff.DATASET = SOURCE, LAUNCH, DATASET
    for row in tasks:
        edits = json.loads((ROOT / '.cache/dataset-lf/tasks' / row['id'] / 'solution/edits.json').read_bytes())
        if edits and all(edit['tool'] == 'str_replace' for edit in edits):
            handoff.CONTROL = row['id']
            break
    else:
        raise ValueError('No suitable isolated verifier control fixture')
    handoff.prepare(extra_runtime=('tpu_decode.py',))
    (LAUNCH / 'dataset/fresh50-detached.zip').rename(LAUNCH / 'dataset/tpu100.zip')
    metadata_path = LAUNCH / 'dataset/dataset-metadata.json'
    metadata = json.loads(metadata_path.read_bytes())
    metadata['title'] = 'Spark Step19 TPU100 Inputs'
    handoff.put(metadata_path, metadata)
    upload = handoff.command('datasets', 'create', '-p', str(LAUNCH / 'dataset'), '--keep-tabular')
    (LAUNCH / 'dataset-submit.log').write_text(upload, encoding='utf-8')


def submit(*, pilot, inline_gate=False):
    kernel = PILOT if pilot else FULL
    target = LAUNCH / ('pilot-kernel' if pilot else 'full-kernel')
    if target.exists():
        prior = target / 'submission.log'
        if not prior.is_file() or 'Maximum batch TPU session count' not in prior.read_text(encoding='utf-8'):
            raise ValueError('Submission folder exists, check Kaggle status before any retry')
        prior.rename(target / 'first-rejected-submission.log')
    if not inline_gate:
        hardware = handoff.command('kernels', 'status', HARDWARE)
        if 'KernelWorkerStatus.COMPLETE' not in hardware:
            raise ValueError('The TPU hardware probe has not completed')
        if '"status": "passed"' not in handoff.command('kernels', 'logs', HARDWARE).replace('\\"', '"'):
            raise ValueError('The TPU hardware probe has no passing receipt')
    dataset = handoff.command('datasets', 'status', DATASET, '--format', 'json')
    if json.loads(dataset.strip().splitlines()[-1])['status'].lower() != 'ready':
        raise ValueError('Private TPU inputs are still being processed')
    skipped = []
    if not pilot and not inline_gate:
        state = handoff.command('kernels', 'status', PILOT)
        if 'KernelWorkerStatus.COMPLETE' not in state:
            raise ValueError('The native TPU pilot has not completed')
        outputs = LAUNCH / 'pilot-results'
        handoff.command('kernels', 'output', PILOT, '-p', str(outputs), '--force')
        states = list(outputs.rglob('state.json'))
        receipts = [json.loads(path.read_bytes()) for path in outputs.rglob('receipt.json')]
        if (len(states) != 1 or len(receipts) < 4 or sum(bool(r['scored']) for r in receipts) < 4
                or 'short_prompt_parity' not in json.loads(states[0].read_bytes())):
            raise ValueError('TPU pilot did not yield four valid isolated rewards and passing decode parity')
        skipped = [row['seed'] for row in receipts]
    target.mkdir(exist_ok=True)
    meta = dict(id=kernel, title='Spark Step19 TPU100 Pilot' if pilot else 'Spark Step19 TPU100',
                code_file='kaggle_tpu100_screen.py', language='python', kernel_type='script', is_private=True,
                enable_gpu=False, enable_tpu=True, enable_internet=True, machine_shape='TpuV5E8',
                dataset_sources=[DATASET, handoff.ADAPTER], competition_sources=[], kernel_sources=[], model_sources=[])
    handoff.put(target / 'kernel-metadata.json', meta)
    archive = LAUNCH / 'dataset/tpu100.zip'
    manifest = LAUNCH / 'bundle/fresh50-detached-manifest.json'
    pins = (f'BUNDLE_SHA256 = {handoff.hash_file(archive)!r}\nMANIFEST_SHA256 = {handoff.hash_file(manifest)!r}\n'
            f'PILOT = {pilot!r}\nSKIP_PILOT_SEEDS = {skipped!r}\n')
    (target / meta['code_file']).write_text(pins + (ROOT / 'scripts/kaggle_tpu100_screen.py').read_text(encoding='utf-8'),
                                         encoding='utf-8')
    log = handoff.command('kernels', 'push', '-p', str(target), '-t', '2400' if pilot else '34200',
                          '--accelerator', 'TpuV5E8')
    (target / 'submission.log').write_text(log, encoding='utf-8')
    print(log)
    if 'successfully pushed' not in log:
        raise RuntimeError('Kaggle did not accept a new TPU version')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'pilot', 'full', 'full-with-inline-gate'])
    action = parser.parse_args().action
    if action == 'prepare':
        prepare()
    else:
        submit(pilot=action == 'pilot', inline_gate=action == 'full-with-inline-gate')
