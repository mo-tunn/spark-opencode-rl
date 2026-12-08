"""Continue a frozen Kaggle screen inside a private script kernel."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time


def main():
    archive_name = globals().get('SCREEN_ARCHIVE', 'fresh50-detached.zip')
    if 'SCREEN_ARCHIVE' in globals():
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    manifests = list(Path('/kaggle/input').rglob('fresh50-detached-manifest.json'))
    if 'SCREEN_ARCHIVE' in globals():
        manifests = [path for path in manifests if path.parent.name == Path(archive_name).stem]
    if not manifests:
        archives = list(Path('/kaggle/input').rglob(archive_name))
        if len(archives) != 1:
            raise ValueError('Expected one private continuation archive')
        with archives[0].open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != BUNDLE_SHA256:
                raise ValueError('Private continuation archive hash differs')
        extracted = Path('/tmp/spark-fresh50-detached-input')
        shutil.unpack_archive(archives[0], extracted)
        manifests = [extracted / 'fresh50-detached-manifest.json']
    if len(manifests) != 1:
        raise ValueError('Expected one private continuation bundle')
    if hashlib.sha256(manifests[0].read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError('Private continuation manifest hash differs')
    payload = manifests[0].parent
    sys.path[:0] = [str(payload / 'runtime/src'), str(payload / 'runtime/scripts')]
    import kaggle_step19_offline_screen as screen
    import kaggle_vm_transport as transport

    if transport_source := globals().get('VM_TRANSPORT_SOURCE'):
        exec(compile(transport_source, 'kaggle_vm_transport.py', 'exec'), transport.__dict__)
    build_runtime, run_guest = transport.build_runtime, transport.run_guest

    manifest = json.loads(manifests[0].read_bytes())
    pending = manifest['pending']
    plan = manifest['policy_spec']
    output = Path('/kaggle/working') / globals().get('SCREEN_RUN', 'spark-fresh50-detached')
    screen.OUTPUT = output
    output.mkdir()
    state = dict(status='preflight', planned=len(pending), attempted=0, scored=0,
                 screen_selection_sha256=manifest['selection_sha256'],
                 prior_summary_sha256=manifest['previous_summary_sha256'])
    deadline = time.monotonic() + 34000
    screen.atomic_json(output / 'run-state.json', state)
    try:
        for relative, digest in manifest['files'].items():
            if screen.sha256_file(payload / relative) != digest:
                raise ValueError('Continuation bundle receipt mismatch')
        print(f'Screen starts from {manifest["previous_attempted"]} saved attempts; {len(pending)} pending', flush=True)
        agent = payload / 'agent'
        verifier = payload / 'verifiers'
        config = payload / 'runtime/configs/opencode.local.json'
        with tempfile.TemporaryDirectory(dir='/kaggle/working') as temp:
            scratch = Path(temp)
            kernel, base = build_runtime(scratch, payload / 'runtime/scripts/kaggle_vm_guest.py')
            runtime = (scratch, kernel, base)
            control = manifest['control_task']
            controls = {}
            for name, expected in [('untouched', 0), ('oracle', 1)]:
                files = payload / 'controls' / name
                candidate = {p.relative_to(files).as_posix(): p.read_bytes() for p in files.rglob('*') if p.is_file()}
                with tempfile.TemporaryDirectory(dir=scratch) as directory:
                    overlay = Path(directory) / 'root'
                    screen.add_verifier_overlay(overlay, candidate, verifier / control / 'tests')
                    receipt = run_guest(*runtime, overlay, lambda _: {'error': 'unexpected verifier request'}, timeout=180)
                controls[name] = receipt
                screen.atomic_json(output / 'verifier-controls.json', controls)
                result = receipt.get('result', {})
                if receipt['kind'] != 'verifier' or result.get('verifier_error') or result.get('reward') != expected:
                    raise ValueError(f'Isolated verifier control failed: {name}')
            print('Isolated verifier controls passed [0,1]', flush=True)
            if globals().get('VERIFIER_ONLY'):
                state['status'] = 'verified_controls'
                return
            adapters = [p for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
                        if screen.sha256_file(p) == plan['adapter_file_sha256']]
            if len(adapters) != 1 or screen.sha256_file(adapters[0].parent / 'adapter_config.json') != plan['adapter_config_sha256']:
                raise ValueError('Missing sealed Step 19 adapter')
            engine, device = screen.load_policy(plan, adapters[0])
            expected_runtime = manifest.get('runtime_policy')
            if expected_runtime is not None and engine.revision != expected_runtime:
                raise ValueError('FP16 model identity differs from the frozen screen')
            screen.atomic_json(output / 'model-receipt.json', device)
            from contextlib import nullcontext
            from spark_opencode_rl import fast_decode, provider

            fast_decode._decode_kernel = lambda _: nullcontext()

            def cached_sample(model, tokenizer, prompt, *, seed, max_new_tokens, context_limit):
                return fast_decode.sample_cached(model, tokenizer, [prompt], seeds=[seed],
                                                 max_new_tokens=[max_new_tokens], context_limit=context_limit)[0]

            provider.sample = cached_sample
            state.update(status='running', device=device, inference_backend='cached_eager')
            screen.atomic_json(output / 'run-state.json', state)
            failures = 0
            outcomes = {}
            for item in pending:
                if time.monotonic() + 480 > deadline:
                    state['status'] = 'partial_time_budget'
                    break
                ident, seed = item['id'], item['seed']
                row = screen.run_episode({'id': ident, 'split': 'train'}, seed, 'remaining', plan,
                                         agent, verifier, config, engine, runtime)
                state['attempted'] += 1
                state['scored'] += int(row['scored'])
                print(f"{state['attempted']}/{len(pending)} {ident} seed={seed} reward={row['reward']} reason={row['reason']}", flush=True)
                if row['scored']:
                    failures = 0
                elif 'agent_timeout' not in str(row['reason']):
                    failures += 1
                if 'SCREEN_ARCHIVE' in globals():
                    counts = outcomes.setdefault(ident, dict(passes=0, failures=0, model_timeouts=0,
                                                            other_unscored=0))
                    if row['scored']:
                        counts['passes' if row['reward'] == 1 else 'failures'] += 1
                    else:
                        counts['model_timeouts' if 'agent_timeout' in str(row['reason'])
                               else 'other_unscored'] += 1
                    nominees = {task: dict(stats, reason=(
                        'mixed_four_verified' if stats['passes'] + stats['failures'] == 4
                        else 'mixed_verified_partial') if stats['failures'] else 'success_and_timeout')
                        for task, stats in outcomes.items()
                        if stats['passes'] and (stats['failures'] or stats['model_timeouts'])}
                    screen.atomic_json(output / 'task-candidates.json', {
                        'tasks': outcomes, 'nominees': nominees, 'runtime_policy': engine.revision})
                if failures >= 4 or (state['attempted'] >= 8 and state['scored'] == 0):
                    state['status'] = 'stopped_on_unscored_gate'
                    break
                screen.atomic_json(output / 'run-state.json', state)
            else:
                state['status'] = 'complete'
    except Exception as exc:
        state.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        screen.atomic_json(output / 'run-state.json', state)
        print(json.dumps({key: state.get(key) for key in ('status', 'attempted', 'scored', 'reason')}), flush=True)


if __name__ == '__main__':
    main()
