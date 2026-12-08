"""L40S acceptance check for an attention change; no optimizer step."""

import argparse
import json
import time
from pathlib import Path
import inspect

import torch
from peft import PeftModel
from transformers import GenerationConfig, LogitsProcessor

from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.episode_grpo import EpisodeGRPO
from spark_opencode_rl.model import Sample, adapter_hash, load_policy, replay_logprobs, sample
from spark_opencode_rl.parity_attention import shared_attention
from spark_opencode_rl.traces import parity


def measure(args):
    assert torch.__version__ == '2.8.0+cu128'
    assert torch.cuda.device_count() == 1 and 'L40S' in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(20261201)
    payload = json.loads(args.cases.read_bytes())
    if hash_file(args.adapter / 'adapter_model.safetensors') != payload['adapter_file_sha256']:
        raise ValueError('Unexpected diagnostic adapter file')
    base, tokenizer = load_policy(args.model, 'cuda', enable_lora=False)
    policy = PeftModel.from_pretrained(base, args.adapter, is_trainable=True, autocast_adapter_dtype=True).eval()
    digest = adapter_hash(policy)
    if digest != payload['adapter_hash_expected']:
        raise ValueError('Unexpected diagnostic policy identity')
    report = {'schema_version': 2, 'status': 'running', 'acceptance': 'trl_loss_forward',
              'cases_sha256': hash_file(args.cases),
              'attention_source_sha256': hash_file(Path(inspect.getfile(inspect.unwrap(shared_attention)))),
              'loss_scorer_source_sha256': hash_file(Path(inspect.getfile(EpisodeGRPO))),
              'policy_sha256': digest, 'backend': 'efficient_sdpa', 'torch': torch.__version__,
              'gpu': torch.cuda.get_device_name(0), 'cases': []}

    def save():
        atomic_write(args.output, canonical_json(report))

    save()
    torch.cuda.reset_peak_memory_stats()

    class ForceRecorded(LogitsProcessor):
        def __init__(self, prefix_len, targets):
            self.prefix_len = prefix_len
            self.targets = targets
            self.scores = []

        def __call__(self, input_ids, scores):
            target = self.targets[input_ids.size(-1) - self.prefix_len]
            self.scores.append(scores[0].float().log_softmax(-1)[target])
            forced = torch.full_like(scores, float('-inf'))
            forced[0, target] = 0
            return forced

    def score_attachment(row):
        with torch.no_grad():
            teacher = replay_logprobs(policy, row).tolist()
        train = episode_trainer.replay_loss_logprobs(row)
        mask = (1,) * len(row.output_ids)
        return {'rollout_vs_replay': parity(row.logprobs, teacher, mask),
                'rollout_vs_trl': parity(row.logprobs, train, mask)}

    try:
        with shared_attention(base):
            episode_trainer = EpisodeGRPO(policy, tokenizer, ['parity-probe'], args.output.parent / 'trl')
            policy.eval()
            for case in payload['samples']:
                start = time.monotonic()
                prompt, targets = tuple(case['prompt_ids']), tuple(case['output_ids'])
                ids = torch.tensor([prompt], device=policy.device)
                force = ForceRecorded(len(prompt), targets)
                config = GenerationConfig(max_new_tokens=len(targets), use_cache=True, do_sample=True,
                                          temperature=1., top_p=1., top_k=0, repetition_penalty=1.,
                                          bos_token_id=tokenizer.bos_token_id, eos_token_id=None,
                                          pad_token_id=tokenizer.pad_token_id)
                with torch.inference_mode():
                    generated = policy.generate(ids, generation_config=config, use_model_defaults=False,
                                                attention_mask=torch.ones_like(ids), logits_processor=[force])
                    if tuple(generated[0, len(prompt):].tolist()) != targets:
                        raise ValueError('Forced comparison changed the captured token sequence')
                    behavior = tuple(torch.stack(force.scores).tolist())
                report['cases'].append({'label': case['label'],
                                        **score_attachment(Sample(prompt, targets, behavior, '', 'stop')),
                                        'seconds': time.monotonic() - start})
                save()
                print(json.dumps(report['cases'][-1]), flush=True)

            prompt = tuple(payload['samples'][1]['prompt_ids'])
            live = sample(policy, tokenizer, prompt, seed=20261202, max_new_tokens=64, context_limit=12288)
            report['cases'].append({'label': 'fresh_unforced_decode', **score_attachment(live)})
            ids = lambda values: torch.tensor([values], device=policy.device)
            p, c = ids(live.prompt_ids), ids(live.output_ids)
            batch = {'prompt_ids': p, 'prompt_mask': torch.ones_like(p), 'completion_ids': c,
                     'completion_mask': torch.ones_like(c), 'tool_mask': torch.ones_like(c),
                     'advantages': torch.ones(1, device=policy.device),
                     'old_per_token_logps': ids(live.logprobs).float()}
            probe_scores = episode_trainer.replay_loss_logprobs(live)
            upstream = episode_trainer.trainer
            scorer = upstream._get_per_token_logps_and_entropies
            observed = []

            def capture_loss_scores(*score_args, **score_kwargs):
                values = scorer(*score_args, **score_kwargs)
                observed.append(tuple(values[0][0].detach().float().tolist()))
                return values

            policy.train()
            upstream._get_per_token_logps_and_entropies = capture_loss_scores
            try:
                loss = upstream.compute_loss(policy, batch)
            finally:
                del upstream._get_per_token_logps_and_entropies
            if len(observed) != 1:
                raise ValueError('Expected one actual loss log probability computation')
            equality = parity(probe_scores, observed[0], (1,) * len(live.output_ids))
            report['no_grad_replay_vs_loss_forward'] = equality
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(episode_trainer.trainable, 1.0, error_if_nonfinite=True))
            if not torch.isfinite(loss) or grad_norm <= 0 or adapter_hash(policy) != digest:
                raise ValueError('Loss or gradient audit failed')
            report['loss'] = loss.detach().item()
            report['grad_norm'] = grad_norm
            report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            report['status'] = 'passed' if (
                equality['max_error'] <= 1e-4 and all(
                    case['rollout_vs_trl']['mae'] <= .03 and case['rollout_vs_trl']['max_error'] <= .22
                    for case in report['cases'])) else 'failed_parity'
    except Exception as exc:
        report['status'] = 'failed_execution'
        report['failure'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        save()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'adapter', 'cases', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    print(json.dumps(measure(parser.parse_args())), flush=True)
