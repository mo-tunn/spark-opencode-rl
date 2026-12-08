"""Freeze a new, disjoint training-only task pool with local verifier controls."""

import json
from pathlib import Path
import runpy
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from prepare_kaggle_fresh50 import ROOT, DATASET, jsonl, selection_candidates
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.data import TASK_TYPES

OUT = ROOT / 'artifacts/kaggle-step19-tpu100'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base_path = ROOT / 'data/split_manifest.json'
    validation_path = ROOT / 'artifacts/step19-interim-eval/validation-manifest.json'
    screen_path = ROOT / 'artifacts/kaggle-step19-fresh50/selection.json'
    base, validation, screen = (json.loads(path.read_bytes()) for path in (base_path, validation_path, screen_path))
    checkout = subprocess.check_output(['wslpath', '-w', str(DATASET)], text=True).strip()
    git = ['git.exe', '-C', checkout]
    revision = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    if revision != base['revision'] or subprocess.check_output([*git, 'status', '--porcelain', '-uno'], text=True).strip():
        raise ValueError('Dataset checkout must match the pinned clean revision')
    rows = jsonl(DATASET / 'manifest.jsonl')
    exclusions = (base, validation, {'tasks': screen['task_selection']})
    options = dict(pool_per_difficulty=62, seed=20261205, namespace='tpu100', difficulties=(1, 2, 3),
                   task_types=TASK_TYPES | {'add_test', 'rename_symbol', 'refactor_extract'})
    pool = list(selection_candidates(rows, exclusions, **options))
    if len(pool) < 112:
        # A supplemental task may share a codebase with this new pool only.
        extra = list(selection_candidates(rows, exclusions, **options, additional_exclusions=pool,
                                          unique_codebases=False))
        pool += extra[:112 - len(pool)]
    atomic_write(OUT / 'candidate-pool.json', canonical_json(pool))
    have = {d: sum(row['difficulty'] == d for row in pool) for d in (1, 2, 3)}
    print(f'Disjoint candidate inventory: {have}', flush=True)
    if len(pool) < 100:
        raise ValueError('Insufficient disjoint Python codebases in the configured difficulties')
    run_control = runpy.run_path(str(ROOT / 'scripts/qualify-data.py'))['task_controls']
    logs = OUT / 'qualification-logs'
    logs.mkdir(exist_ok=True)
    ledger = OUT / 'qualification.json'
    outcomes = json.loads(ledger.read_bytes()) if ledger.exists() else {}
    pending = [row for row in pool if row['id'] not in outcomes]
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(max_workers=6) as workers:
        for start in range(0, len(pending), 6):
            accepted = [r for r in pool if outcomes.get(r['id'], {}).get('accepted')]
            if len(accepted) >= 100:
                break
            batch = pending[start:start + 6]
            batch_logs = Path(tempfile.mkdtemp(dir=logs, prefix='batch-'))
            for receipt in workers.map(lambda r: run_control(ROOT, DATASET / 'tasks' / r['id'],
                                                             Path(work), batch_logs), batch):
                outcomes[receipt['id']] = receipt
                atomic_write(ledger, canonical_json(outcomes))
                print(f"{receipt['id']}: {receipt['accepted']}", flush=True)
    accepted = [r for r in pool if outcomes.get(r['id'], {}).get('accepted')][:100]
    if len(accepted) != 100:
        raise ValueError(f'Only {len(accepted)} tasks passed all three verifier controls')
    print(f"Accepted tasks span {len({r['codebase'] for r in accepted})} codebases", flush=True)
    selection = dict(run_id='kaggle-step19-tpu100', dataset_revision=revision,
                     source_split_manifest_sha256=hash_file(base_path), validation_sha256=hash_file(validation_path),
                     previous_screen_sha256=hash_file(screen_path), qualification_sha256=hash_file(ledger),
                     runtime=screen['runtime'], source_policy=screen['source_policy'], planned_episodes=400,
                     task_selection=[dict(row, task_id=row['id'], episodes=[dict(seed=s) for s in row['seeds']])
                                     for row in accepted])
    atomic_write(OUT / 'selection.json', canonical_json(selection))
    print(f"Frozen 100 accepted tasks / 400 seeds: {hash_file(OUT / 'selection.json')}", flush=True)


if __name__ == '__main__':
    main()
