"""Freeze Kaggle discovery receipts and launch the approved detached continuation."""

import contextlib
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import tomli_w

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from spark_opencode_rl.config import canonical_json, hash_file
from spark_opencode_rl.harbor_tasks import upload_inputs
from spark_opencode_rl.screened_continuation import PRIORITY

RUN = 'train-20261205-fresh27'
PARENT = 'train-20261204-screened19'
SOURCE = Path('artifacts/kaggle-step19-fresh50')
OUT = Path(f'artifacts/{RUN}-launch')
CLI = [sys.executable, '-m', 'modal']


def cli(*args):
    return json.loads(subprocess.check_output([*CLI, *args, '--json'], encoding='utf-8'))


def write(name, data):
    (OUT / name).write_bytes(canonical_json(data))


def freeze():
    summary = SOURCE / 'interactive-screen-summary.json'
    shortlist = SOURCE / 'training-candidate-shortlist.json'
    for _ in range(30):
        (OUT / summary.name).write_bytes(summary.read_bytes())
        (OUT / shortlist.name).write_bytes(shortlist.read_bytes())
        candidates = json.loads((OUT / shortlist.name).read_bytes())
        if candidates['screen_summary_sha256'] == hash_file(OUT / summary.name):
            break
        time.sleep(.2)
    else:
        raise ValueError('Screen summary and shortlist are from different updates')
    for candidate in candidates['tasks']:
        for row in candidate['episode_outcomes']:
            for name, digest in row.get('sha256', {}).items():
                if hash_file(SOURCE / row['folder'] / name) != digest:
                    raise ValueError('Scored Kaggle evidence changed')
    return sorted(candidates['tasks'], key=lambda row: PRIORITY.index(row['nomination_reason']))


def main():
    os.chdir(ROOT)
    os.environ.update(MODAL_PROFILE='metekizilcik', SPARK_MODAL_STAGE='train', PYTHONUTF8='1',
                      PYTHONPATH=str(ROOT / 'src'))
    apps = cli('app', 'list', '--limit', '100')
    if any(row['description'].startswith('spark-opencode-rl') and int(row['tasks']) > 0 for row in apps):
        raise ValueError('A Spark project app already has active tasks')
    if sys.argv[1:] == ['--retry-import-failure']:
        if ((OUT / 'spawn-receipt.json').exists() or (OUT / 'app-id.txt').exists()
                or 'ModuleNotFoundError' not in (OUT / 'modal-cli-stderr.log').read_text(encoding='utf-8')):
            raise ValueError('Retry requires a confirmed pre-launch import failure')
        kwargs = json.loads((OUT / 'launcher-inputs.json').read_bytes())
        authorization = json.loads((OUT / 'budget-authorization.json').read_bytes())
        latest = cli('billing', 'summary', '--for', 'this month')
        if Decimal(latest['billed_cost']) > Decimal(kwargs['screened_billed_so_far']):
            raise ValueError('Workspace billed usage increased; recompute the budget')
        os.environ['SPARK_MODAL_HARD_TIMEOUT'] = str(authorization['hard_timeout_seconds'])
        (OUT / 'modal-cli-stderr.log').rename(OUT / 'first-attempt-import-error.log')
        return launch(kwargs)
    billing = cli('billing', 'summary', '--for', 'this month')
    billed = max(Decimal(billing['billed_cost']), Decimal('6.29'))
    limit = Decimal('12.00')
    cap = limit - billed
    timeout = int((cap - Decimal('.25')) * 3600 / Decimal('3.5') - 120)
    if not 600 <= timeout <= 7290:
        raise ValueError('Verified billed headroom does not fit the bounded continuation')
    os.environ['SPARK_MODAL_HARD_TIMEOUT'] = str(timeout)
    import modal_app

    OUT.mkdir(exist_ok=False)
    ranked = freeze()
    tasks = [row['task'] for row in ranked]
    selection = SOURCE / 'selection.json'
    by_id = {row['id']: row for row in json.loads(selection.read_bytes())['task_selection']}
    manifest = OUT / 'fresh-input-manifest.json'
    write(manifest.name, {'tasks': [{k: v for k, v in by_id[ident].items() if k not in {'episodes', 'task_id'}}
                                   for ident in tasks]})
    upload_inputs(Path('.cache/dataset-lf'), manifest, Path('.cache/modal/tasks/fresh27'))
    evidence = dict(selection=selection, screen_summary=OUT / 'interactive-screen-summary.json',
                    shortlist=OUT / 'training-candidate-shortlist.json',
                    screen_model_receipt=SOURCE / 'interactive-model-receipt.json',
                    fresh_qualification=SOURCE / 'qualification.json', fresh_train_manifest=manifest,
                    interim_validation=Path('artifacts/step19-interim-eval/validation-manifest.json'))
    plan = {name: path.as_posix() for name, path in evidence.items()}
    plan.update({name + '_sha256': hash_file(path) for name, path in evidence.items()})
    plan.update(parent_run=PARENT, checkpoint=f'{PARENT}/checkpoints/00027-00085', tasks=tasks,
                fp16_policy=json.loads(evidence['screen_model_receipt'].read_bytes())['policy'],
                worker_seconds=timeout - 90, hard_timeout_seconds=timeout, cap_usd=str(cap))
    plan_path = OUT / 'continuation.toml'
    plan_path.write_text(tomli_w.dumps(plan), encoding='utf-8')
    prior = Path('artifacts/train-20261204-screened19-preflight/launcher-inputs.json')
    kwargs = json.loads(prior.read_bytes())
    kwargs.update(run_id=RUN, seconds=plan['worker_seconds'], groups=len(tasks), checkpoint=plan['checkpoint'],
                  main_resume_from=f'artifacts/{PARENT}',
                  checkpoint_proof=f'artifacts/{PARENT}-launch/final-checkpoint-proof.json',
                  screened_continuation=plan_path.as_posix(), prepare_only=True)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        modal_app.launch(**kwargs)
    preview = json.loads(output.getvalue().split('Spark local preflight ', 1)[1])
    if preview['start_group_index'] != 86 or preview['resume']['optimizer_step'] != 27:
        raise ValueError('Unexpected checkpoint lineage or seed namespace')
    write('launch-preview.json', preview)
    rows = cli('billing', 'report', '--for', 'this month')
    training_ids = {p.read_text(encoding='utf-8-sig').strip() for p in Path('artifacts').glob('train-*-launch/app-id.txt')}
    total = sum(Decimal(str(row['cost'])) for row in rows)
    train = sum(Decimal(str(row['cost'])) for row in rows if row['object_id'] in training_ids
                or row['description'].startswith('spark-opencode-rl-sb-train-'))
    latest = cli('billing', 'summary', '--for', 'this month')
    billed = max(billed, Decimal(latest['billed_cost']))
    if limit - billed < cap:
        raise ValueError('Billed usage increased during preparation; recompute the run duration before launch')
    write('billing-summary-at-launch.json', latest)
    write('budget-authorization.json', {'workspace_limit_usd': str(limit), 'posted_billed_conservative_usd': str(billed),
                                        'cap_usd': str(cap), 'reserve_usd': '0', 'hard_timeout_seconds': timeout})
    del kwargs['prepare_only']
    kwargs.update(committed_total=str(total), committed_stage=str(train), approve_screened_budget=True,
                  screened_usage_limit=str(limit), screened_billed_so_far=str(billed), spawn_detached=True)
    write('launcher-inputs.json', kwargs)
    print(f'Launching Step 27 with {len(tasks)} verified candidates; cap ${cap}, timeout {timeout}s', flush=True)
    launch(kwargs)


def launch(kwargs):
    command = [*CLI, 'run', '--detach', 'modal_app.py::launch']
    for name, value in kwargs.items():
        flag = '--' + name.replace('_', '-')
        command.extend(([flag] if value else []) if isinstance(value, bool) else [flag, str(value)])
    with (OUT / 'modal-cli-stdout.log').open('w', encoding='utf-8') as stdout, \
            (OUT / 'modal-cli-stderr.log').open('w', encoding='utf-8') as stderr:
        process = subprocess.run(command, stdout=stdout, stderr=stderr)
    logs = ''.join((OUT / name).read_text(encoding='utf-8') for name in ('modal-cli-stdout.log', 'modal-cli-stderr.log'))
    app_ids = set(re.findall(r'https://modal\.com/apps/[^/]+/[^/]+/(ap-[A-Za-z0-9]+)', logs))
    if len(app_ids) == 1:
        (OUT / 'app-id.txt').write_text(next(iter(app_ids)) + '\n', encoding='ascii')
    for line in logs.splitlines():
        if line.startswith('Spark launch '):
            write('launch.json', json.loads(line.removeprefix('Spark launch ')))
        if line.startswith('Spark spawned '):
            receipt = json.loads(line.removeprefix('Spark spawned '))
            write('spawn-receipt.json', receipt)
            (OUT / 'function-call-id.txt').write_text(receipt['function_call_id'] + '\n', encoding='ascii')
    if process.returncode or len(app_ids) != 1 or not (OUT / 'function-call-id.txt').is_file():
        raise RuntimeError('Inspect saved Modal CLI logs before retrying the launch')
    print((OUT / 'spawn-receipt.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
