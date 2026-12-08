"""Stage the latest committed screen receipts and submit a private Kaggle version."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from spark_opencode_rl.config import canonical_json, hash_file
from spark_opencode_rl.data import digest_tree

SOURCE = Path('artifacts/kaggle-step19-fresh50')
OUT = SOURCE / 'detached-launch'
DATASET = 'metekizilcik/spark-fresh50-detached-inputs'
KERNEL = 'metekizilcik/spark-fresh50-detached'
CONTROL_KERNEL = 'metekizilcik/spark-fresh50-detached-controls'
ADAPTER = 'metekizilcik/spark-step19-offline-train-inputs'
CONTROL = 'py-ci-cache-key--os-flag'


def put(path, value):
    path.write_bytes(canonical_json(value))


def command(*args):
    credentials = json.loads(Path('kaggle (1).json').read_bytes())
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    if credentials.get('token'):
        env['KAGGLE_API_TOKEN'] = credentials['token']
    elif credentials.get('username') == DATASET.split('/')[0] and credentials.get('key'):
        env.update(KAGGLE_USERNAME=credentials['username'], KAGGLE_KEY=credentials['key'])
    else:
        raise ValueError('Kaggle credential does not match the authorized account')
    process = subprocess.run([sys.executable, '-m', 'kaggle', *args], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding='utf-8', timeout=150)
    if process.returncode:
        raise RuntimeError(f'Kaggle CLI {args[0]} {args[1]} failed (exit {process.returncode})')
    return process.stdout


def prepare(*, extra_runtime=()):
    OUT.mkdir(exist_ok=False)
    bundle = OUT / 'bundle'
    bundle.mkdir()
    selection = json.loads((SOURCE / 'selection.json').read_bytes())
    summary_path = OUT / 'prior-summary.json'
    summary_path.write_bytes((SOURCE / 'interactive-screen-summary.json').read_bytes())
    summary = json.loads(summary_path.read_bytes())
    if summary['selection_sha256'] != hash_file(SOURCE / 'selection.json'):
        raise ValueError('Latest summary does not identify the frozen fresh50 selection')
    by_id = {row['id']: row for row in selection['task_selection']}
    pending = []
    for group in summary['tasks']:
        ident = group['task']
        row = by_id[ident]
        if (row['split'] != 'train' or row['source_split'] not in {'train', 'new_train'}
                or [ep['seed'] for ep in group['episodes']] != [ep['seed'] for ep in row['episodes']]):
            raise ValueError('The continuation must preserve the frozen train-only seeds')
        pending.extend({'id': ident, 'seed': ep['seed']} for ep in group['episodes'] if not ep['attempts'])
    if len(pending) + summary['attempted'] != selection['planned_episodes']:
        raise ValueError('Pending episode counts do not reconcile')
    original = json.loads(Path('data/split_manifest.json').read_bytes())
    forbidden = {row['codebase'] for row in original['tasks']}
    if any(row['codebase'] in forbidden for row in by_id.values()):
        raise ValueError('Unexpected overlap with original experiment split')
    dataset = Path('.cache/dataset-lf/tasks')
    for ident in sorted({item['id'] for item in pending} | {CONTROL}):
        src = dataset / ident
        row = by_id[ident]
        if (hash_file(src / 'instruction.md') != row['instruction_sha256']
                or digest_tree(src / 'environment') != row['environment_sha256']
                or digest_tree(src / 'tests') != row['verifier_sha256']):
            raise ValueError('Task inputs changed: ' + ident)
        target = bundle / 'agent' / ident
        shutil.copytree(src / 'environment', target / 'environment')
        shutil.copy2(src / 'instruction.md', target)
        shutil.copytree(src / 'tests', bundle / 'verifiers' / ident / 'tests')
    untouched = bundle / 'controls' / 'untouched'
    oracle = bundle / 'controls' / 'oracle'
    shutil.copytree(dataset / CONTROL / 'environment/workdir', untouched)
    shutil.copytree(untouched, oracle)
    for edit in json.loads((dataset / CONTROL / 'solution/edits.json').read_bytes()):
        target = oracle / edit['path']
        if edit['tool'] != 'str_replace' or not target.resolve().is_relative_to(oracle.resolve()):
            raise ValueError('Unexpected verifier control edit')
        content = target.read_bytes().decode('utf-8')
        if content.count(edit['old']) != 1:
            raise ValueError('Oracle control does not match frozen input')
        target.write_bytes(content.replace(edit['old'], edit['new']).encode('utf-8'))
    frozen = Path('artifacts/kaggle-step19-offline-screen-resources-upload/runtime')
    for name in ('__init__.py', 'config.py', 'model.py', 'provider.py', 'traces.py', 'fast_decode.py', 'parity_attention.py'):
        target = bundle / 'runtime/src/spark_opencode_rl' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(frozen / 'src/spark_opencode_rl' / name, target)
    for name in extra_runtime:
        shutil.copy2(Path('src/spark_opencode_rl') / name, bundle / 'runtime/src/spark_opencode_rl' / name)
    for name in ('kaggle_step19_offline_screen.py', 'kaggle_vm_transport.py', 'kaggle_vm_probe.py', 'kaggle_vm_guest.py'):
        target = bundle / 'runtime/scripts' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path('scripts') / name, target)
    config = bundle / 'runtime/configs/opencode.local.json'
    config.parent.mkdir(parents=True)
    shutil.copy2(frozen / 'configs/opencode.local.json', config)
    previous = json.loads(Path('artifacts/kaggle-step19-offline-train-20261204/selection.json').read_bytes())
    model = json.loads((SOURCE / 'interactive-model-receipt.json').read_bytes())
    if model['policy'] != summary['policy'] or model['source_policy'] != previous['policy']:
        raise ValueError('Step 19 policy lineage differs')
    policy = {name: previous[name] for name in ('policy', 'runtime', 'base_revision',
                                               'adapter_file_sha256', 'adapter_config_sha256')}
    manifest = bundle / 'fresh50-detached-manifest.json'
    put(manifest, dict(policy_spec=policy, runtime_policy=model['policy'], control_task=CONTROL, pending=pending,
                       selection_sha256=summary['selection_sha256'], previous_attempted=summary['attempted'],
                       previous_summary_sha256=hash_file(summary_path),
                       files={p.relative_to(bundle).as_posix(): hash_file(p) for p in sorted(bundle.rglob('*'))
                              if p.is_file()}))
    upload = OUT / 'dataset'
    upload.mkdir()
    archive = upload / 'fresh50-detached.zip'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        for path in sorted(bundle.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(bundle).as_posix())
    put(upload / 'dataset-metadata.json', dict(id=DATASET, title='Spark Fresh50 Detached Inputs',
                                               is_private=True, licenses=[{'name': 'other'}]))
    kernel = OUT / 'kernel'
    kernel.mkdir()
    runner = Path('scripts/kaggle_fresh50_detached.py').read_text(encoding='utf-8')
    pins = f'BUNDLE_SHA256 = {hash_file(archive)!r}\nMANIFEST_SHA256 = {hash_file(manifest)!r}\n'
    (kernel / 'kaggle_fresh50_detached.py').write_text(pins + runner, encoding='utf-8')
    put(kernel / 'kernel-metadata.json', dict(id=KERNEL, title='Spark Fresh50 Detached',
         code_file='kaggle_fresh50_detached.py', language='python', kernel_type='script', is_private=True,
         enable_gpu=True, enable_tpu=False, enable_internet=True, machine_shape='NvidiaTeslaT4',
         dataset_sources=[DATASET, ADAPTER], competition_sources=[], kernel_sources=[], model_sources=[]))
    print(f'Frozen {len(pending)} pending seeds after {summary["attempted"]} attempts', flush=True)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'upload', 'launch', 'status', 'output',
                                          'control-launch', 'control-status', 'control-logs', 'retry'])
    action = parser.parse_args().action
    if action == 'prepare':
        prepare()
    elif action == 'upload':
        log = command('datasets', 'create', '-p', str(OUT / 'dataset'), '--keep-tabular')
        (OUT / 'dataset-submit.log').write_text(log, encoding='utf-8')
        print('Private Kaggle dataset submitted')
    elif action == 'launch':
        if (OUT / 'kernel-submit.log').exists():
            raise ValueError('Kernel was already submitted; check its status')
        until = time.monotonic() + 90
        while True:
            response = command('datasets', 'status', DATASET, '--format', 'json')
            status = json.loads(response.strip().splitlines()[-1])
            if str(status.get('status')).lower() in {'ready', 'complete'}:
                break
            if time.monotonic() > until:
                raise RuntimeError(f'Kaggle dataset did not become ready: {status.get("status")}')
            time.sleep(4)
        log = command('kernels', 'push', '-p', str(OUT / 'kernel'), '-t', '34200', '--accelerator', 'NvidiaTeslaT4')
        (OUT / 'kernel-submit.log').write_text(log, encoding='utf-8')
        print(log)
    elif action == 'status':
        print(command('kernels', 'status', KERNEL))
    elif action == 'output':
        print(command('kernels', 'output', KERNEL, '-p', str(OUT / 'remote-output'), '--force'))
    elif action == 'control-launch':
        previous = command('kernels', 'logs', KERNEL + '/1')
        (OUT / 'kernel-v1-execution.log').write_text(previous, encoding='utf-8')
        submit_retry(cpu=True)
    elif action in {'control-status', 'control-logs'}:
        print(command('kernels', action.removeprefix('control-'), CONTROL_KERNEL))
    else:
        status = command('kernels', 'status', CONTROL_KERNEL)
        logs = command('kernels', 'logs', CONTROL_KERNEL)
        if 'KernelWorkerStatus.COMPLETE' not in status or 'Isolated verifier controls passed [0,1]' not in logs:
            raise ValueError('The CPU verifier control gate has not passed')
        (OUT / 'control-execution.log').write_text(logs, encoding='utf-8')
        submit_retry(cpu=False)


def submit_retry(*, cpu):
    original = OUT / 'kernel'
    target = OUT / ('control-kernel-v2' if cpu else 'retry-kernel')
    target.mkdir(exist_ok=False)
    metadata = json.loads((original / 'kernel-metadata.json').read_bytes())
    if cpu:
        metadata.update(id=CONTROL_KERNEL, title='Spark Fresh50 Detached Controls', enable_gpu=False)
        metadata.pop('machine_shape')
        metadata['dataset_sources'] = [DATASET]
    put(target / 'kernel-metadata.json', metadata)
    archive = OUT / 'dataset/fresh50-detached.zip'
    manifest = OUT / 'bundle/fresh50-detached-manifest.json'
    transport = Path('scripts/kaggle_vm_transport.py').read_text(encoding='utf-8')
    pins = (f'BUNDLE_SHA256 = {hash_file(archive)!r}\nMANIFEST_SHA256 = {hash_file(manifest)!r}\n'
            f'VERIFIER_ONLY = {cpu!r}\nVM_TRANSPORT_SOURCE = {transport!r}\n')
    runner = Path('scripts/kaggle_fresh50_detached.py').read_text(encoding='utf-8')
    (target / metadata['code_file']).write_text(pins + runner, encoding='utf-8')
    flags = [] if cpu else ['--accelerator', 'NvidiaTeslaT4']
    log = command('kernels', 'push', '-p', str(target), '-t', '900' if cpu else '34200', *flags)
    (target / 'submission.log').write_text(log, encoding='utf-8')
    print(log)


if __name__ == '__main__':
    main()
