"""Submit two detached T4 screens over disjoint, previously qualified training tasks."""

import argparse
import json
from pathlib import Path
import runpy
import shutil
import re
import time
from zipfile import ZIP_DEFLATED, ZipFile

from spark_opencode_rl.config import canonical_json, hash_file
from spark_opencode_rl.harbor_tasks import verify_packaged_split

OUT = Path('artifacts/kaggle-step31-t4-screens')
PREVIOUS = Path('artifacts/kaggle-step19-tpu100')
DATA = Path('.cache/dataset-lf/tasks')
PACKAGE = Path('artifacts/kaggle-step19-offline-screen-resources-upload/runtime')
DATASET = 'metekizilcik/spark-step31-t4-screen-inputs'
WORKERS = ('spark-step31-t4-screen-a', 'spark-step31-t4-screen-b')
CONTROL = 'py-ci-cache-key--os-flag'
SECONDS = '34200'
command = runpy.run_path('scripts/start-kaggle-fresh50-detached.py')['command']


def put(path, value):
    path.write_bytes(canonical_json(value))


def prepare():
    selection = json.loads((PREVIOUS / 'selection.json').read_bytes())
    qualification = PREVIOUS / 'qualification.json'
    if hash_file(qualification) != selection['qualification_sha256']:
        raise ValueError('Qualified TPU task pool differs from the frozen manifest')
    qualified = json.loads(qualification.read_bytes())
    rows = selection['task_selection']
    old = [json.loads(path.read_bytes()) for path in (
        Path('data/split_manifest.json'),
        Path('artifacts/step19-interim-eval/validation-manifest.json'),
        Path('artifacts/kaggle-step19-fresh50/selection.json'),
    )]
    blocked = [row for obj in old for row in (obj.get('tasks') or obj['task_selection'])]
    cohort = rows[:50]
    for key in ('id', 'codebase', 'instruction_sha256', 'environment_sha256', 'test_fingerprint'):
        values = {row[key] for row in cohort}
        if len(values) != 50 or values & {row[key] for row in blocked}:
            raise ValueError(f'Task overlap on {key}')
    if any(row['split'] != 'train' or row['source_split'] not in {'train', 'new_train'}
           or not qualified[row['id']]['accepted'] for row in cohort):
        raise ValueError('Screen tasks must have passed independent train-only qualification')
    if len({seed for row in cohort for seed in row['seeds']}) != 200:
        raise ValueError('Expected four distinct frozen seeds per task')
    checkpoint = Path('.cache/modal-step31/checkpoint/adapter')
    proof = json.loads(Path('artifacts/lightning-step31-preflight/checkpoint-reload.json').read_bytes())
    if hash_file(checkpoint / 'adapter_model.safetensors') != proof['adapter_file_sha256']:
        raise ValueError('Step 31 adapter differs from the sealed checkpoint')
    plan = dict(checkpoint_step=31, policy=proof['policy'], base_revision=proof['base_revision'],
                runtime=selection['runtime'], adapter_file_sha256=proof['adapter_file_sha256'],
                adapter_config_sha256=hash_file(checkpoint / 'adapter_config.json'))
    upload = OUT / 'dataset'
    upload.mkdir(parents=True, exist_ok=False)
    for name in ('adapter_model.safetensors', 'adapter_config.json'):
        shutil.copyfile(checkpoint / name, upload / name)
    prior = Path('artifacts/kaggle-step19-fresh50/detached-launch/bundle')
    for index, worker in enumerate(WORKERS):
        shard = cohort[index::2]
        bundle = OUT / worker / 'bundle'
        bundle.mkdir(parents=True)
        tasks = bundle / 'packaged'
        tasks.mkdir()
        for row in shard:
            ident = row['id']
            shutil.copytree(DATA / ident / 'environment', tasks / ident / 'environment')
            shutil.copytree(DATA / ident / 'tests', tasks / ident / 'tests')
            for name in ('instruction.md', 'task.toml'):
                shutil.copyfile(DATA / ident / name, tasks / ident / name)
        manifest_path = tasks / 'input_manifest.json'
        put(manifest_path, {'tasks': shard})
        audit = verify_packaged_split(tasks, hash_file(manifest_path), 'train')
        saved = bundle.parent / 'selection.json'
        saved.write_bytes(manifest_path.read_bytes())
        put(bundle.parent / 'input-audit.json', audit)
        for row in shard:
            task = tasks / row['id']
            target = bundle / 'agent' / row['id']
            target.mkdir(parents=True)
            shutil.move(task / 'environment', target / 'environment')
            shutil.move(task / 'instruction.md', target / 'instruction.md')
            target = bundle / 'verifiers' / row['id']
            target.mkdir(parents=True)
            shutil.move(task / 'tests', target / 'tests')
        shutil.copytree(prior / 'controls', bundle / 'controls')
        shutil.copytree(prior / 'verifiers' / CONTROL, bundle / 'verifiers' / CONTROL)
        shutil.copytree(prior / 'runtime', bundle / 'runtime')
        for name in ('kaggle_step19_offline_screen.py', 'kaggle_vm_transport.py',
                     'kaggle_vm_probe.py', 'kaggle_vm_guest.py'):
            shutil.copyfile(Path('scripts') / name, bundle / 'runtime/scripts' / name)
        archive = upload / f'{worker}.zip'
        manifest = bundle / 'fresh50-detached-manifest.json'
        put(manifest, dict(policy_spec=plan, control_task=CONTROL,
                           pending=[{'id': row['id'], 'seed': seed} for row in shard for seed in row['seeds']],
                           previous_attempted=0, selection_sha256=hash_file(saved),
                           previous_summary_sha256=None,
                           files={p.relative_to(bundle).as_posix(): hash_file(p)
                                  for p in sorted(bundle.rglob('*')) if p.is_file()}))
        with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
            for path in sorted(bundle.rglob('*')):
                if path.is_file():
                    z.write(path, path.relative_to(bundle).as_posix())
        kernel = bundle.parent / 'kernel'
        kernel.mkdir()
        runner = Path('scripts/kaggle_fresh50_detached.py').read_text(encoding='utf-8')
        pins = (f'BUNDLE_SHA256 = {hash_file(archive)!r}\nMANIFEST_SHA256 = {hash_file(manifest)!r}\n'
                f'SCREEN_ARCHIVE = {archive.name!r}\nSCREEN_RUN = {worker!r}\n')
        compile(pins + runner, worker, 'exec')
        (kernel / 'screen.py').write_text(pins + runner, encoding='utf-8')
        put(kernel / 'kernel-metadata.json', dict(
            id='metekizilcik/' + worker, title=worker.replace('-', ' ').title(),
            code_file='screen.py', language='python', kernel_type='script', is_private=True,
            enable_gpu=True, enable_tpu=False, enable_internet=True, machine_shape='NvidiaTeslaT4',
            dataset_sources=[DATASET], competition_sources=[], kernel_sources=[], model_sources=[]))
    put(upload / 'dataset-metadata.json', dict(
        id=DATASET, title='Spark Step31 T4 Screen Inputs', is_private=True, licenses=[{'name': 'other'}]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'upload', 'launch', 'status'))
    action = parser.parse_args().action
    if action == 'prepare':
        prepare()
    elif action == 'upload':
        log = command('datasets', 'create', '-p', str(OUT / 'dataset'), '--keep-tabular')
        (OUT / 'dataset-submit.log').write_text(log, encoding='utf-8')
        print(log)
    elif action == 'launch':
        deadline = time.monotonic() + 100
        while True:
            status = command('datasets', 'status', DATASET, '--format', 'json')
            if json.loads(status.strip().splitlines()[-1])['status'].lower() in {'ready', 'complete'}:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('Private input dataset is still processing')
            time.sleep(5)
        for worker in WORKERS:
            receipt = OUT / worker / 'submission.log'
            if receipt.exists():
                continue
            log = command('kernels', 'push', '-p', str(receipt.parent / 'kernel'), '-t', SECONDS,
                          '--accelerator', 'NvidiaTeslaT4')
            if not re.search(r'Kernel version \d+ successfully pushed', log):
                raise RuntimeError(log.strip())
            receipt.write_text(log, encoding='utf-8')
            print(log, flush=True)
    else:
        for worker in WORKERS:
            print(command('kernels', 'status', 'metekizilcik/' + worker).strip())


if __name__ == '__main__':
    main()
