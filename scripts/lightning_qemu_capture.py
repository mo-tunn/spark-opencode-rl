"""Transport native OpenCode turns from offline VMs through upstream OpenEnv capture."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

from openenv.core.harness.capture.export import export_session
from openenv.harbor.atif import reconcile
from openenv.harbor.models import turns_from_document
from spark_opencode_rl.broker import capture_listener
from spark_opencode_rl.config import atomic_write, canonical_json

from kaggle_step19_offline_screen import add_verifier_overlay, candidate_diff, make_overlay_base, safe_candidate
from kaggle_vm_transport import run_guest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('timeout', type=int)
    args = parser.parse_args()
    task, output = args.task, args.output
    image = Path(os.environ['SPARK_QEMU_IMAGE'])
    runtime = dict(agent_timeout_seconds=args.timeout, action_limit=int(os.environ['SPARK_ACTION_LIMIT']),
                   turn_limit=int(os.environ['SPARK_TURN_LIMIT']), episode_token_limit=8192,
                   opencode_context_limit=int(os.environ['SPARK_CONTEXT_LIMIT']))
    agent = output / 'agent' / 'root'
    agent.mkdir(parents=True)
    template = Path(os.environ['SPARK_OPENCODE_CONFIG'])
    make_overlay_base(agent, task, (task / 'instruction.md').read_text(encoding='utf-8'), runtime, template)
    vm_args = (image, image / 'vmlinuz', image / 'base.cpio.gz')
    started = time.monotonic()
    with capture_listener(0, os.environ['SPARK_ENGINE_URL'], os.environ['SPARK_ENGINE_KEY'],
                          os.environ['SPARK_CAPTURE_ADMIN']) as (app, port):
        session = app.state.registry.create(purpose='train', capture_level='tokens', harness='opencode',
                                            sandbox='qemu', task=task.name, max_model_calls=runtime['action_limit'],
                                            sampling={'temperature': 1., 'top_p': 1., 'top_k': -1})

        def query(message):
            request = Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                              data=canonical_json(message['request']), headers={
                                  'Content-Type': 'application/json', 'Authorization': f'Bearer {session.session_id}'})
            with urlopen(request, timeout=185) as response:
                return {'response': json.load(response)}

        native = run_guest(*vm_args, agent, query, timeout=args.timeout + 45)
        document = export_session(session, include_messages=True, capture_level='tokens')
    if native.get('kind') != 'agent' or native.get('errors') or native.get('exit') != 0 or native.get('native_errors'):
        raise ValueError(f'OpenCode VM returned no gradeable episode: {native.get("errors")}, exit={native.get("exit")}')
    usage = native.get('step_output_tokens', [])
    if not usage or any(type(n) is not int or n < 0 for n in usage):
        raise ValueError('Native OpenCode token accounting missing')
    report = reconcile(document, {'steps': [{'source': 'agent', 'metrics': {'completion_tokens': n}} for n in usage]})
    if not report.ok or report.aux_node_ids:
        raise ValueError('Independent OpenCode token accounting does not match capture')
    candidate, reason = safe_candidate(native.get('files'))
    if reason:
        raise ValueError(reason)
    verifier = output / 'verifier' / 'root'
    verifier.mkdir(parents=True)
    add_verifier_overlay(verifier, candidate, task / 'tests')
    graded = run_guest(*vm_args, verifier, lambda _: {'error': 'No verifier inference allowed'}, timeout=95)
    rewards = graded.get('result') or {}
    if graded.get('kind') != 'verifier' or rewards.get('verifier_error') or rewards.get('reward') not in (0, 1):
        raise ValueError('Independent verifier did not return a binary reward')
    payload = dict(ok=True, reward=rewards['reward'], capture_level='tokens', rewards=rewards,
                   findings=document.get('validation', []), trace_source='opencode_jsonl_step_finish',
                   turns=[turn.model_dump(mode='json') for turn in turns_from_document(document)],
                   elapsed_seconds=time.monotonic() - started)
    encoded = canonical_json(payload)
    for key in (session.session_id, os.environ['SPARK_ENGINE_KEY'], os.environ['SPARK_CAPTURE_ADMIN']):
        if key.encode() in encoded:
            raise ValueError('Per-episode credential present in capture')
    atomic_write(output / 'capture.json', encoded)
    atomic_write(output / 'verifier.json', canonical_json(rewards))
    candidate_diff(task / 'environment/workdir', candidate, output / 'candidate.diff')


if __name__ == '__main__':
    main()
