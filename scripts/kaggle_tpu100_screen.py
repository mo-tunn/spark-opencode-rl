"""Screen frozen fresh training tasks with independent Spark TPU workers."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

os.environ['PJRT_DEVICE'] = 'TPU'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def worker(index, payload_path, adapter_path, runtime_paths, deadline, pilot):
    import torch
    import torch_xla
    import torch_xla.runtime as xr
    import kaggle_step19_offline_screen as screen
    from spark_opencode_rl import provider
    from spark_opencode_rl.model import replay_logprobs
    from spark_opencode_rl.tpu_decode import sample_static

    torch.set_num_threads(1)
    if xr.device_type() != 'TPU':
        raise RuntimeError('Require Google TPU rather than a CPU fallback')
    payload = Path(payload_path)
    manifest = json.loads((payload / 'fresh50-detached-manifest.json').read_bytes())
    plan = manifest['policy_spec']
    device = torch_xla.device()
    cores = 1 if pilot else xr.world_size()
    if not pilot and cores < 2:
        raise RuntimeError('Full screen requires multiple independent TPU workers')
    screen.OUTPUT = Path('/kaggle/working/spark-tpu100') / f'worker-{index:02d}'
    screen.OUTPUT.mkdir(parents=True)
    state = dict(worker=index, device=str(device), cores=cores, status='loading', attempted=0, scored=0,
                 selection_sha256=manifest['selection_sha256'])
    output = screen.OUTPUT / 'state.json'
    gate = screen.OUTPUT.parent / 'native-scoring-gate.json'
    screen.atomic_json(output, state)
    try:
        if not pilot and index and not SKIP_PILOT_SEEDS:
            gate_deadline = min(deadline, time.monotonic() + 2400)
            while not gate.exists() and time.monotonic() < gate_deadline:
                time.sleep(5)
            if not gate.exists() or json.loads(gate.read_bytes())['scored'] < 4:
                raise RuntimeError('The initial TPU worker did not qualify four native scores')
        engine, receipt = screen.load_policy(plan, Path(adapter_path), tpu_device=device)
        state['device_receipt'] = receipt

        def generate(model, tokenizer, prompt, **options):
            return sample_static(model, tokenizer, prompt, synchronize=lambda: torch_xla.sync(wait=True), **options)

        provider.sample = generate
        tokenizer = engine.tokenizer
        tokens = tuple(tokenizer.encode('Summarize this local code change in one sentence.'))
        result = generate(engine.policy, tokenizer, tokens, seed=20261205, max_new_tokens=8,
                          context_limit=engine.context_limit)
        with torch.inference_mode():
            replay = replay_logprobs(engine.policy, result).cpu()
            errors = (replay - torch.tensor(result.logprobs)).abs()
        mae, maximum = errors.mean().item(), errors.max().item()
        if not (mae <= .03 and maximum <= .22):
            raise ValueError(f'TPU decode logprob gate failed: {mae:.6f}, {maximum:.6f}')
        for length in (5800, 8400):
            warm_prompt = (tokens * ((length + len(tokens) - 1) // len(tokens)))[:length]
            generate(engine.policy, tokenizer, warm_prompt, seed=20261205, max_new_tokens=2,
                     context_limit=engine.context_limit)
        state.update(status='screening', short_prompt_parity={'mae': mae, 'max_error': maximum},
                     warmup_decode_seconds=result.decode_seconds)
        screen.atomic_json(output, state)
        pending = manifest['pending'][:8] if pilot else [
            item for item in manifest['pending'] if item['seed'] not in set(SKIP_PILOT_SEEDS)]
        # Four adjacent seed slots stay on the same worker for an unstarted task.
        assigned = [item for i, item in enumerate(pending) if (i // 4) % cores == index]
        runtime = tuple(map(Path, runtime_paths))
        config = payload / 'runtime/configs/opencode.local.json'
        infra_failures = 0
        for item in assigned:
            if time.monotonic() + 500 > deadline:
                state['status'] = 'partial_time_budget'
                break
            ident, seed = item['id'], item['seed']
            row = screen.run_episode({'id': ident, 'split': 'train'}, seed, 'tpu', plan,
                                     payload / 'agent', payload / 'verifiers', config, engine, runtime,
                                     runtime_precision='TPU-BF16')
            state['attempted'] += 1
            state['scored'] += int(row['scored'])
            print(f"TPU worker {index} attempt {state['attempted']} {ident} {seed}: {row['reward']} {row['reason']}", flush=True)
            infra_failures = (0 if row['scored'] else infra_failures +
                              int('agent_timeout' not in str(row['reason'])))
            screen.atomic_json(output, state)
            if not pilot and index == 0 and state['scored'] == 4 and not gate.exists():
                screen.atomic_json(gate, {'scored': 4, 'attempted': state['attempted'], 'policy': engine.revision})
            initial_gate_failed = (not pilot and index == 0 and not gate.exists()
                                   and state['attempted'] >= 8 and state['scored'] < 4)
            if infra_failures >= 4 or initial_gate_failed or (state['attempted'] >= 8 and not state['scored']):
                state['status'] = 'stopped_on_unscored_gate'
                if not pilot and index == 0 and not gate.exists():
                    screen.atomic_json(gate, {'scored': state['scored'], 'attempted': state['attempted']})
                break
        else:
            state['status'] = 'complete'
    except Exception as exc:
        state.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
        if not pilot and index == 0 and not gate.exists():
            screen.atomic_json(gate, {'scored': state['scored'], 'reason': str(exc)})
        raise
    finally:
        screen.atomic_json(output, state)


def summarize(output, manifest, *, pilot):
    import kaggle_step19_offline_screen as screen

    rows = [json.loads(path.read_bytes()) for path in sorted(output.glob('worker-*/episodes/*/tpu/*/receipt.json'))]
    by_task = {}
    for row in rows:
        by_task.setdefault(row['task_id'], []).append(row)
    nominated = []
    for task, attempts in by_task.items():
        scores = [row['reward'] for row in attempts if row['scored']]
        if set(scores) == {0, 1}:
            reason = 'complete_mixed' if len(scores) == 4 else 'partial_mixed'
        elif 1 in scores and any(row['reason'] == 'agent_timeout' for row in attempts):
            reason = 'success_and_timeout'
        else:
            continue
        nominated.append({'task': task, 'nomination_reason': reason, 'valid_scores': len(scores),
                          'passed': scores.count(1), 'seeds': [row['seed'] for row in attempts]})
    screen.atomic_json(output / 'summary.json', dict(
        selection_sha256=manifest['selection_sha256'], planned=8 if pilot else len(manifest['pending']),
        attempted=len(rows), scored=sum(row['scored'] for row in rows), candidates=nominated,
        source_policy=manifest['policy_spec']['policy'], precision='TPU-BF16',
        worker_states=[json.loads(path.read_bytes()) for path in sorted(output.glob('worker-*/state.json'))]))


def main():
    input_root = Path('/kaggle/input')
    manifests = list(input_root.rglob('fresh50-detached-manifest.json'))
    if not manifests:
        archives = list(input_root.rglob('tpu100.zip'))
        if len(archives) != 1:
            raise ValueError('Expected a single private TPU task archive')
        with archives[0].open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != BUNDLE_SHA256:
                raise ValueError('Invalid private TPU task archive')
        folder = Path('/tmp/spark-tpu100-input')
        shutil.unpack_archive(archives[0], folder)
        manifests = [folder / 'fresh50-detached-manifest.json']
    if len(manifests) != 1 or hashlib.sha256(manifests[0].read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError('Unexpected TPU selection manifest')
    payload = manifests[0].parent
    for folder in ('runtime/src', 'runtime/scripts'):
        sys.path.insert(0, str(payload / folder))
    import kaggle_step19_offline_screen as screen
    from kaggle_vm_transport import build_runtime, run_guest

    manifest = json.loads(manifests[0].read_bytes())
    plan = manifest['policy_spec']
    for relative, digest in manifest['files'].items():
        if screen.sha256_file(payload / relative) != digest:
            raise ValueError(f'Frozen TPU input changed: {relative}')
    adapters = [p for p in input_root.rglob('adapter_model.safetensors')
                if screen.sha256_file(p) == plan['adapter_file_sha256']]
    if len(adapters) != 1 or screen.sha256_file(adapters[0].parent / 'adapter_config.json') != plan['adapter_config_sha256']:
        raise ValueError('Missing the pinned Step 19 adapter')
    output = Path('/kaggle/working/spark-tpu100')
    output.mkdir()
    deadline = time.monotonic() + (2250 if PILOT else 33800)
    with tempfile.TemporaryDirectory(dir='/kaggle/working') as directory:
        scratch = Path(directory)
        kernel, base = build_runtime(scratch, payload / 'runtime/scripts/kaggle_vm_guest.py')
        for name, expected in [('untouched', 0), ('oracle', 1)]:
            fixture = payload / 'controls' / name
            files = {p.relative_to(fixture).as_posix(): p.read_bytes() for p in fixture.rglob('*') if p.is_file()}
            overlay = scratch / name / 'root'
            overlay.mkdir(parents=True)
            screen.add_verifier_overlay(overlay, files, payload / 'verifiers' / manifest['control_task'] / 'tests')
            receipt = run_guest(scratch, kernel, base, overlay, lambda _: {'error': 'unexpected inference'}, timeout=180)
            screen.atomic_json(output / f'verifier-{name}.json', receipt)
            result = receipt.get('result', {})
            if result.get('verifier_error') or result.get('reward') != expected:
                raise ValueError(f'TPU host verifier control failed: {name}')
        screen.install_python_runtime()
        import torch_xla

        args = (str(payload), str(adapters[0]), tuple(map(str, (scratch, kernel, base))), deadline, PILOT)
        launch_options = {'args': args, 'start_method': 'fork'}
        if PILOT:
            if 'debug_single_process' in inspect.signature(torch_xla.launch).parameters:
                launch_options['debug_single_process'] = True
            else:
                launch_options['num_processes'] = 1
        try:
            torch_xla.launch(worker, **launch_options)
        finally:
            summarize(output, manifest, pilot=PILOT)


if __name__ == '__main__':
    main()
