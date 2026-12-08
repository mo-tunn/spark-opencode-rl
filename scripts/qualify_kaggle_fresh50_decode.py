"""Qualify an opt-in decoder on the live, private Step 19 T4 kernel."""

import argparse
import hashlib
import json
from pathlib import Path

from kaggle_jupyter_link import KaggleKernel
from kaggle_wsl_episode import ROOT, STEP19_FRESH_BASE
from run_kaggle_step16_screen import CONNECTION_FILE, STEP19_FP16_POLICY


REMOTE = '''
import math
from contextlib import nullcontext
import torch
from spark_opencode_rl import fast_decode, model as capture, provider
from spark_opencode_rl.parity_attention import shared_attention

qual_engine = spark_screen_engine
qual_model = qual_engine.policy
qual_tokenizer = qual_engine.tokenizer
qual_original_kernel = fast_decode._decode_kernel

def qual_sample(route, model, tokenizer, prompt, *, seed, max_new_tokens, context_limit):
    efficient = route == 'cached_sdpa'
    fast_decode._decode_kernel = qual_original_kernel if efficient else lambda _: nullcontext()
    try:
        with shared_attention(model.get_base_model()) if efficient else nullcontext():
            return fast_decode.sample_cached(model, tokenizer, [prompt], seeds=[seed],
                max_new_tokens=[max_new_tokens], context_limit=context_limit)[0]
    finally:
        fast_decode._decode_kernel = qual_original_kernel

def qual_case(route, prompt, seed):
    kwargs = dict(seed=seed, max_new_tokens=96, context_limit=qual_engine.context_limit)
    torch.cuda.synchronize()
    sample = (capture.sample(qual_model, qual_tokenizer, prompt, **kwargs) if route == 'hf'
              else qual_sample(route, qual_model, qual_tokenizer, prompt, **kwargs))
    with torch.inference_mode():
        ref = capture.replay_logprobs(qual_model, sample)
        error = (ref - torch.tensor(sample.logprobs, device=ref.device)).abs()
        mae, maximum = error.mean().item(), error.max().item()
    assert sample.prompt_ids == prompt and len(sample.output_ids) == len(sample.logprobs)
    assert math.isfinite(mae) and math.isfinite(maximum)
    return dict(tokens=len(sample.output_ids), decode=sample.decode_seconds,
                prefill=sample.prefill_seconds, mae=mae, maximum=maximum,
                token_hash=hashlib.sha256(repr(sample.output_ids).encode()).hexdigest())

qual_receipt = {}
for qual_route in ('hf', 'cached_eager', 'cached_sdpa'):
    try:
        qual_receipt[qual_route] = [qual_case(qual_route, tuple(p), seed) for p, seed in qual_inputs]
    except Exception as exc:
        qual_receipt[qual_route] = {'error': type(exc).__name__, 'detail': str(exc)[:250]}
        torch.cuda.empty_cache()
print('SPARK_RESULT '+json.dumps(qual_receipt, allow_nan=False))
'''


ARM = '''
assert not hasattr(spark_screen_runtime, 'fresh50_route')
qual_original_respond = spark_screen_runtime.respond
qual_active_seed = None

def qual_respond(engine, request, seed, index):
    global qual_active_seed
    if index == 0:
        qual_active_seed = seed
    if seed != qual_active_seed:
        return qual_original_respond(engine, request, seed, index)
    original = provider.sample
    try:
        provider.sample = lambda *a, **kw: qual_sample(qual_selected, *a, **kw)
        reply = qual_original_respond(engine, request, seed, index)
        reply['inference_backend'] = qual_selected
        reply['inference_backend_source_sha256'] = qual_source
        return reply
    finally:
        provider.sample = original

spark_screen_runtime.respond = qual_respond
spark_screen_runtime.fresh50_route = qual_selected
print('SPARK_RESULT '+json.dumps({'armed': qual_selected, 'switch_at': 'next_episode_first_call'}))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', action='store_true')
    args = parser.parse_args()
    target = STEP19_FRESH_BASE / 'decode-qualification.json'
    kernel = KaggleKernel(CONNECTION_FILE)
    try:
        if args.arm:
            receipt = json.loads(target.read_bytes())
            route = receipt['selected']
            if route is None:
                raise ValueError('No candidate passed the speed and numerical gates')
            snapshots = STEP19_FRESH_BASE / 'pre-optimized-snapshot'
            snapshots.mkdir(exist_ok=False)
            for name in ('interactive-screen-summary.json', 'training-candidate-shortlist.json', 'selection.json'):
                (snapshots / name).write_bytes((STEP19_FRESH_BASE / name).read_bytes())
            result = kernel.result(
                f'assert spark_screen_engine.revision == {STEP19_FP16_POLICY!r}\n'
                f'qual_selected = {route!r}\nqual_source = {receipt["source_sha256"]!r}\n' + ARM,
                timeout=45,
            )
            (snapshots / 'activation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
            print(result)
            return

        calls = []
        for path in STEP19_FRESH_BASE.glob('interactive-*/inference.jsonl'):
            if not (path.parent / 'result.json').is_file():
                continue
            calls.extend(json.loads(line)['sample']['prompt_ids'] for line in path.read_text(encoding='utf-8').splitlines())
        prompts = [min(calls, key=lambda tokens: abs(len(tokens) - n)) for n in (5800, 8200)]
        sources = {name: (ROOT / 'src/spark_opencode_rl' / name).read_text(encoding='utf-8')
                   for name in ('fast_decode.py', 'parity_attention.py')}
        source = hashlib.sha256((''.join(sources.values()) + REMOTE + ARM).encode()).hexdigest()
        code = f'''import hashlib, json
assert spark_screen_engine.revision == {STEP19_FP16_POLICY!r}
for name, text in {sources!r}.items():
    (_spark_work / 'spark_opencode_rl' / name).write_text(text, encoding='utf-8')
qual_inputs = {list(zip(prompts, (181, 872), strict=True))!r}
''' + REMOTE
        measured = kernel.result(code, timeout=160)
        rates = {route: sum(row['tokens'] for row in rows) / sum(row['decode'] for row in rows)
                 for route, rows in measured.items() if isinstance(rows, list)}
        eligible = [route for route in ('cached_eager', 'cached_sdpa') if route in rates and
                    rates[route] > rates['hf'] * 1.05 and all(
                        row['mae'] <= .03 and row['maximum'] <= .22 for row in measured[route])]
        receipt = {'policy': STEP19_FP16_POLICY, 'source_sha256': source, 'cases': measured,
                   'decode_tokens_per_second': rates, 'selected': max(eligible, key=rates.get, default=None)}
        target.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(receipt, indent=2))
    finally:
        kernel.close()


if __name__ == '__main__':
    main()
