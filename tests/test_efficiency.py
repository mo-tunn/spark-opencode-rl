import json
import importlib
import sys
import threading
import time
from types import SimpleNamespace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from spark_opencode_rl.adaptive_sampling import AdaptiveTaskSampler
from spark_opencode_rl.engine_http import PolicyEndpoint
from spark_opencode_rl.fast_decode import AppendLayer, _group_query_heads, prefill_batches, sample_cached
from spark_opencode_rl.inference_gate import THRESHOLDS, inference_source_hashes, verify_inference_profile
from spark_opencode_rl.inference_queue import DynamicBatchQueue
from spark_opencode_rl.modal_cli import normalize_app_rows
from spark_opencode_rl.model import REVISION, Sample, _sampled_logprobs, replay_logprobs, sample, sample_batch
from spark_opencode_rl.parity_lineage import verify_probe_lineage
from spark_opencode_rl.policy_job import collect_group_rollouts
from spark_opencode_rl.provider import EngineReply, format_reply
from spark_opencode_rl.traces import Episode, Turn, parity
from spark_opencode_rl.training_window import GroupPlan, collect_window, validate_window_config
from spark_opencode_rl.window_grpo import WindowGRPO


class ToyTokenizer:
    bos_token_id = 1
    eos_token_id = 7
    pad_token_id = 0

    def decode(self, tokens):
        return ",".join(str(int(token)) for token in tokens)


class ToyPolicy:
    """Small causal model with logits depending only on the current token."""
    training = False
    device = torch.device("cpu")

    def __call__(self, input_ids, attention_mask=None, position_ids=None,
                 cache_position=None, past_key_values=None, logits_to_keep=0,
                 use_cache=False):
        batch, length = input_ids.shape
        vocab = 8
        logits = torch.full((batch, length, vocab), -8.0)
        for row in range(batch):
            for col in range(length):
                current = int(input_ids[row, col])
                next_token = 7 if current == 6 else (current + 1) % 7
                logits[row, col, next_token] = 8.0
                logits[row, col, (next_token + 1) % vocab] = 1.0
        if isinstance(logits_to_keep, int) and logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits, past_key_values=None)

    def generate(self, input_ids, generation_config, attention_mask, logits_processor, **kwargs):
        sequences = input_ids.clone()
        scores = []
        for _ in range(generation_config.max_new_tokens):
            logits = self(input_ids=sequences).logits[:, -1, :]
            for processor in logits_processor:
                logits = processor(sequences, logits)
            token = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            scores.append(logits)
            sequences = torch.cat((sequences, token), dim=1)
            if int(token[0, 0]) == generation_config.eos_token_id:
                break
        return SimpleNamespace(sequences=sequences, scores=scores)


def test_batch_and_single_sampling_preserve_ids_scores_masks_and_replay():
    model, tokenizer = ToyPolicy(), ToyTokenizer()
    prompts = [(1, 2), (1, 2, 3)]
    seeds = [19, 37]
    singles = [sample(model, tokenizer, p, seed=s, max_new_tokens=4, context_limit=16)
               for p, s in zip(prompts, seeds, strict=True)]
    batched = sample_batch(model, tokenizer, prompts, seeds=seeds,
                           max_new_tokens=[4, 4], context_limit=16)
    for single, batch in zip(singles, batched, strict=True):
        assert batch.output_ids == single.output_ids
        assert batch.logprobs == pytest.approx(single.logprobs, abs=1e-6)
        replay = replay_logprobs(model, batch).tolist()
        assert replay == pytest.approx(batch.logprobs, abs=1e-6)
        mask = tuple([0] * len(batch.prompt_ids) + [1] * len(batch.output_ids))
        assert parity(batch.logprobs, tuple(replay), mask[len(batch.prompt_ids):])["max_error"] < 1e-6


def test_chunked_sample_scores_match_scalar_reference_across_chunk_boundaries():
    rng = torch.Generator().manual_seed(23)
    scores = torch.randn(65, 1, 127, generator=rng).to(torch.bfloat16)
    targets = torch.randint(127, (65,), generator=rng)
    expected = tuple(scores[i, 0].float().log_softmax(-1)[target].item()
                     for i, target in enumerate(targets))
    assert _sampled_logprobs(tuple(scores.unbind()), targets) == pytest.approx(expected, abs=1e-6, rel=0)


def test_batch_captures_only_each_requests_sampled_tokens_at_eos_and_length():
    model, tokenizer = ToyPolicy(), ToyTokenizer()
    prompts, seeds, caps = [(1, 6), (1, 2, 3)], [19, 37], [5, 3]
    batched = sample_batch(model, tokenizer, prompts, seeds=seeds,
                           max_new_tokens=caps, context_limit=16)
    assert [(row.stop, row.output_ids, row.text) for row in batched] == [
        ("stop", (7,), ""), ("length", (4, 5, 6), "4,5,6"),
    ]
    for row, prompt, seed, cap in zip(batched, prompts, seeds, caps, strict=True):
        reference = sample(model, tokenizer, prompt, seed=seed, max_new_tokens=cap, context_limit=16)
        assert row.prompt_ids == reference.prompt_ids
        assert row.output_ids == reference.output_ids
        assert row.logprobs == pytest.approx(reference.logprobs, abs=1e-6, rel=0)


def test_pinned_spark_cache_microbatch_replays_tokens_on_cpu():
    modules = Path(".cache/hf-model-modules/transformers_modules")
    if not modules.is_dir():
        pytest.skip("Pinned Spark remote code is not cached in this checkout")
    sys.path.insert(0, str(modules.resolve()))
    config_module = importlib.import_module("model.configuration_spark")
    model_module = importlib.import_module("model.modeling_spark")
    config = config_module.Spark2_5Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        head_dim=8, pad_token_id=0, bos_token_id=1, eos_token_id=31,
        layer_types=["sliding_attention", "full_attention"], sliding_window=4,
        rope_parameters={kind: {"rope_theta": 10000, "partial_rotary_factor": 1.0}
                         for kind in ("full_attention", "sliding_attention")},
    )
    torch.manual_seed(1)
    model = model_module.Spark2_5ForCausalLM(config).eval()
    tokenizer = ToyTokenizer()
    prompts = [(1, 2, 3), (1, 2, 3, 4, 5)]
    singles = [sample(model, tokenizer, prompt, seed=seed, max_new_tokens=4, context_limit=32)
               for prompt, seed in zip(prompts, (123, 456), strict=True)]
    batches = sample_batch(model, tokenizer, prompts, seeds=[123, 456],
                           max_new_tokens=[4, 4], context_limit=32)
    for single, batched in zip(singles, batches, strict=True):
        assert batched.output_ids == single.output_ids
        assert tuple(replay_logprobs(model, batched).tolist()) == pytest.approx(batched.logprobs, abs=1e-6)
    for cached_prompts in (prompts, [prompts[1]] * 2, prompts[:1]):
        caps = [5, 3][:len(cached_prompts)]
        cached = sample_cached(model, tokenizer, cached_prompts, seeds=[123, 456][:len(cached_prompts)],
                               max_new_tokens=caps, context_limit=32)
        for prompt, cap, result in zip(cached_prompts, caps, cached, strict=True):
            assert result.prompt_ids == prompt
            assert 0 < len(result.output_ids) <= cap
            assert tuple(replay_logprobs(model, result).tolist()) == pytest.approx(result.logprobs, abs=1e-6)


def test_append_cache_keeps_independent_rows_after_shared_prefill():
    cache = AppendLayer(8)
    initial = torch.randn(1, 2, 5, 4)
    cache.update(initial, -initial)
    cache.batch_repeat_interleave(2)
    address = cache.key_buffer.data_ptr()
    extra = torch.randn(2, 2, 1, 4)
    keys, values = cache.update(extra, -extra)
    expected = torch.cat((initial.expand(2, -1, -1, -1), extra), dim=-2)
    assert cache.key_buffer.data_ptr() == address
    assert cache.get_seq_length() == 6
    assert torch.equal(keys, expected)
    assert torch.equal(values, -expected)
    with pytest.raises(ValueError, match="capacity"):
        cache.update(extra.expand(2, 2, 3, 4), extra.expand(2, 2, 3, 4))


def test_grouped_decode_attention_matches_repeated_kv_with_per_row_masks():
    query = torch.randn(2, 8, 1, 8)
    key, value = (torch.randn(2, 2, 13, 8) for _ in range(2))
    mask = torch.zeros(2, 1, 1, 13)
    mask[0, :, :, :3] = float("-inf")
    mask[1, :, :, :7] = float("-inf")
    sdpa = torch.nn.functional.scaled_dot_product_attention
    reference = sdpa(query, key.repeat_interleave(4, dim=1), value.repeat_interleave(4, dim=1), attn_mask=mask)
    grouped = sdpa(_group_query_heads(query, key), key, value, attn_mask=mask)
    torch.testing.assert_close(grouped.reshape(query.shape), reference)


def test_prefill_scheduler_bounds_padding_and_keeps_policy_revisions_separate():
    assert prefill_batches([7168, 12163, 7424, 7168], ["a", "a", "a", "b"]) == [[0, 2], [1], [3]]
    assert prefill_batches([8704] * 4, ["a"] * 4) == [[0, 1, 2, 3]]
    assert prefill_batches([7168] * 16, ["a"] * 16) == [list(range(16))]


def test_l40s_profile_gate_rejects_replay_regressions_and_insufficient_headroom():
    checkpoint, adapter = "train-fixture/checkpoints/00013-00051", "a" * 64
    cases = []
    for label in ("identical", "long-identical", "nearby", "uneven"):
        cases.append({"id": label, "prompt_tokens": [7168] * 4, "measurements": {
            "hf": {"seconds": 12, "output_tokens": 100,
                   "trl_parity": [{"mae": .031 if i == 0 else .01, "max_error": .1} for i in range(4)]},
            "cached_2": {"seconds": 8, "output_tokens": 100, "batch_sizes": [2, 2],
                         "accelerated_rows": [True] * 4, "fallback_matches_reference": [None] * 4,
                         "peak_allocated_bytes": 10 * 1024**3,
                         "total_vram_bytes": 45 * 1024**3,
                         "peak_allocated_vram_percent": 100 * 10 / 45,
                         "trl_parity": [{"mae": .01, "max_error": .1} for _ in range(4)]},
        }})
    report = {"schema_version": 5, "status": "finished", "gpu": "NVIDIA L40S", "torch": "2.8.0+cu128",
              "base_revision": REVISION, "checkpoint": checkpoint, "adapter_sha256": adapter,
              "source_hashes": inference_source_hashes(), "thresholds": THRESHOLDS,
              "total_vram_bytes": 45 * 1024**3,
              "vram_utilization_basis": "peak PyTorch allocated bytes; not NVML device-wide usage",
              "bf16_reduced_precision_reduction": False, "cases": cases}
    verify_inference_profile(report, checkpoint=checkpoint, adapter_sha256=adapter, width=2)
    candidate = cases[0]["measurements"]["cached_2"]
    candidate["peak_allocated_bytes"] = 44 * 1024**3
    with pytest.raises(ValueError, match="headroom"):
        verify_inference_profile(report, checkpoint=checkpoint, adapter_sha256=adapter, width=2)
    candidate["trl_parity"][0]["mae"] = .031
    with pytest.raises(ValueError, match="parity"):
        verify_inference_profile(report, checkpoint=checkpoint, adapter_sha256=adapter, width=2)
    candidate["peak_allocated_bytes"] = 10 * 1024**3
    candidate["accelerated_rows"] = [False, False, True, True]
    candidate["fallback_matches_reference"] = [True, True, None, None]
    candidate["batch_sizes"] = [1, 1, 2]
    verify_inference_profile(report, checkpoint=checkpoint, adapter_sha256=adapter, width=2)


def test_modal_cli_app_json_normalizes_current_and_legacy_fields():
    current = json.dumps([{"App ID": "ap-current", "Description": "spark-opencode-rl",
                          "State": "stopped", "Tasks": "0", "Created at": "now", "Stopped at": None}])
    legacy = json.dumps([{"app_id": "ap-legacy", "description": "spark-opencode-rl",
                          "state": "deployed", "tasks": 2, "created_at": "then", "stopped_at": None}])
    assert normalize_app_rows(current)[0] == {
        "app_id": "ap-current", "description": "spark-opencode-rl", "state": "stopped",
        "tasks": 0, "created_at": "now", "stopped_at": None,
    }
    assert normalize_app_rows(legacy)[0]["app_id"] == "ap-legacy"
    with pytest.raises(ValueError, match="missing all recognized fields"):
        normalize_app_rows('[{"App ID":"ap-missing-fields"}]')


def test_tool_parser_result_is_independent_of_inference_batching():
    text = '<tool_call>read_file<arg_key>path</arg_key><arg_value>src/main.py</arg_value></tool_call>'
    tools = [{"function": {"name": "read_file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}}}}]
    single = format_reply(text, tools, "same-id")
    batched = format_reply(text, tools, "same-id")
    assert batched == single
    assert json.loads(batched["tool_calls"][0]["function"]["arguments"]) == {"path": "src/main.py"}
    assert batched["content"] == ""


def test_spark_provider_single_request_returns_timing_and_reply(monkeypatch):
    import spark_opencode_rl.provider as provider

    class Tokenizer:
        def apply_chat_template(self, messages, **_kwargs):
            return [1, 2, 3]

    monkeypatch.setattr(provider, "sample", lambda *_args, **_kwargs:
                        Sample((1, 2, 3), (4,), (-0.25,), "done", "stop"))
    engine = provider.SparkChat(object(), Tokenizer(), revision="test", turn_limit=8, context_limit=16)
    result = engine.complete({"messages": [{"role": "user", "content": "go"}], "model": "spark",
                             "return_token_ids": True},
                             seed=7, call_index=0)
    assert result.batch_size == 1
    assert result.elapsed_seconds >= 0
    assert result.response["choices"][0]["message"]["content"] == "done"
    assert result.response["prompt_token_ids"] == [1, 2, 3]
    assert result.response["choices"][0]["token_ids"] == [4]
    engine.bind_revision("updated")
    with pytest.raises(ValueError, match="retired policy"):
        engine.complete({"messages": [{"role": "user", "content": "go"}], "model": "spark"},
                        seed=7, call_index=1)


def test_cached_provider_preserves_reply_order_after_physical_prefill_splits(monkeypatch):
    from spark_opencode_rl import fast_decode, provider

    class Tokenizer:
        def apply_chat_template(self, messages, **_kwargs):
            return [1] * int(messages[0]["content"])

    def generate(_policy, _tokenizer, prompts, **_kwargs):
        return [Sample(prompt, (len(prompt),), (-0.2,), "", "length") for prompt in prompts]

    monkeypatch.setattr(fast_decode, "sample_cached", generate)
    monkeypatch.setattr(provider, "sample", lambda policy, tokenizer, prompt, **kwargs:
                        generate(policy, tokenizer, [prompt])[0])
    engine = provider.SparkChat(object(), Tokenizer(), revision="12:adapter", inference_backend="l40s_cached")
    widths = [6000, 100, 6500, 6000]
    requests = [({"messages": [{"role": "user", "content": str(width)}], "model": "spark"},
                 index, 0, "12:adapter") for index, width in enumerate(widths)]
    replies = engine.complete_batch(requests)
    assert [reply.sample.output_ids[0] for reply in replies] == widths
    assert [reply.batch_size for reply in replies] == [3, 1, 3, 3]
    assert all(reply.policy == "12:adapter" and reply.queue_wait_seconds >= 0 for reply in replies)


def test_dynamic_batch_queue_batches_without_reordering_and_propagates_errors():
    entered = threading.Event()
    release = threading.Event()

    def process(values):
        entered.set()
        release.wait(1)
        return [value * 2 for value in values]

    queue = DynamicBatchQueue(process, max_batch_size=2, max_queue_size=4, wait_ms=100)
    results = []
    workers = [threading.Thread(target=lambda n=n: results.append((n, queue.submit(n))))
               for n in (3, 8)]
    try:
        for worker in workers:
            worker.start()
        assert entered.wait(1)
        release.set()
        for worker in workers:
            worker.join(2)
        assert sorted(n for n, _ in results) == [3, 8]
        assert all(payload[0] == n * 2 for n, payload in results)
        assert all(payload[2] == 2 for _, payload in results)
    finally:
        release.set()
        queue.close()


def test_expired_queued_request_never_reaches_the_model():
    entered, release = threading.Event(), threading.Event()
    seen = []

    def process(values):
        seen.extend(values)
        if values == [1]:
            entered.set()
            assert release.wait(3)
        return values

    with DynamicBatchQueue(process, max_batch_size=1, max_queue_size=4) as queue:
        worker = threading.Thread(target=queue.submit, args=(1,))
        worker.start()
        try:
            assert entered.wait(2)
            with pytest.raises(TimeoutError):
                queue.submit(2, timeout=.02)
        finally:
            release.set()
            worker.join(2)
        assert queue.submit(3)[0] == 3
    assert seen == [1, 3]


def test_endpoint_keeps_revision_seed_and_reply_state_per_episode():
    class Engine:
        turn_limit = 8

        def complete_batch(self, items):
            replies = []
            for request, seed, index, revision in items:
                sample_value = Sample((1,), (2,), (-0.5,), "ok", "length")
                response = {"id": f"{revision}-{seed}-{index}", "choices": []}
                replies.append(EngineReply(sample_value, revision, f"{seed}-{index}", response, 0.01))
            return replies

    endpoint = PolicyEndpoint(Engine(), "root", max_batch_size=2, max_queue_size=4, batch_wait_ms=50)
    first = endpoint.begin(seed=11, revision="step-one", token_budget=10)
    second = endpoint.begin(seed=22, revision="step-two", token_budget=10)
    barrier = threading.Barrier(3)
    responses = []

    def dispatch(session):
        barrier.wait()
        responses.append(endpoint._dispatch({"max_tokens": 3}, f"Bearer {session.key}"))

    threads = [threading.Thread(target=dispatch, args=(session,)) for session in (first, second)]
    try:
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(2)
        assert {reply.policy for reply in first.replies + second.replies} == {"step-one", "step-two"}
        assert first.token_budget == second.token_budget == 9
        assert len(responses) == 2
    finally:
        endpoint.close()


@pytest.mark.parametrize("concurrency", [1, 2, 4])
def test_rollout_group_joins_every_future_before_return_and_keeps_group_identity(concurrency):
    lock = threading.Lock()
    active = 0
    peak = 0
    revision = "7:adapter-digest"

    def collect_one(index, seed):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return {"index": index, "seed": seed, "policy": revision}

    episodes, timed_out = collect_group_rollouts(collect_one, (10, 11, 12, 13), concurrency)
    assert timed_out is False
    assert len(episodes) == 4
    assert active == 0
    assert peak <= concurrency
    assert {item["policy"] for item in episodes} == {revision}
    assert {item["seed"] for item in episodes} == {10, 11, 12, 13}


def test_rollout_replaces_a_reject_before_the_slow_peer_finishes_without_oversampling():
    replacement_started = threading.Event()
    started = []

    def collect_one(index, seed):
        started.append(index)
        if index == 0:
            assert replacement_started.wait(2)
        elif index == 1:
            return None
        elif index == 2:
            replacement_started.set()
        return seed

    episodes, timed_out = collect_group_rollouts(collect_one, (10, 11, 12, 13, 14, 15), 2)
    assert episodes == [10, 12, 13, 14]
    assert not timed_out
    assert sorted(started) == [0, 1, 2, 3, 4]


def test_training_window_collects_two_independent_groups_concurrently():
    lock = threading.Lock()
    active = 0
    peak = 0

    def make_group(group_id, task_id, seed_base):
        def collect(slot, seed):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.01)
            with lock:
                active -= 1
            return SimpleNamespace(group_id=group_id, task_id=task_id, seed=seed,
                                   policy="15:adapter", reward=slot % 2)

        return GroupPlan(tuple(seed_base + index for index in range(4)), collect)

    groups, timed_out = collect_window([
        make_group("g00062", "task-a", 10), make_group("g00063", "task-b", 20),
    ], concurrency=8)
    assert not timed_out
    assert [len(group) for group in groups] == [4, 4]
    assert peak == 8
    assert {row.policy for group in groups for row in group} == {"15:adapter"}
    assert {row.seed for group in groups for row in group} == set(range(10, 14)) | set(range(20, 24))


def test_multi_group_window_replaces_rejected_episodes_without_changing_policy():
    def plan(group_id, task_id, seed_base, reject_first=False):
        def collect(slot, seed):
            if reject_first and slot == 0:
                return None
            return SimpleNamespace(group_id=group_id, task_id=task_id, seed=seed,
                                   policy="15:adapter", reward=slot % 2)

        return GroupPlan(tuple(seed_base + index for index in range(6)), collect)

    groups, timed_out = collect_window([
        plan("g00062", "task-a", 10, reject_first=True), plan("g00063", "task-b", 20),
    ], concurrency=4)
    assert not timed_out
    assert [len(group) for group in groups] == [4, 4]
    assert groups[0][0].seed != 10
    assert len({row.policy for group in groups for row in group}) == 1


def test_rollout_window_profile_is_bounded_and_requires_cached_training_for_aggregation():
    validate_window_config(stage="train", main_training=True, groups_per_update=2,
                           rollout_concurrency=8, inference_batch_size=4,
                           inference_backend="l40s_cached")
    with pytest.raises(ValueError, match="full native training window"):
        validate_window_config(stage="train", main_training=True, groups_per_update=2,
                               rollout_concurrency=4, inference_batch_size=4,
                               inference_backend="l40s_cached")
    with pytest.raises(ValueError, match="Only main training"):
        validate_window_config(stage="pilot", main_training=True, groups_per_update=2,
                               rollout_concurrency=8, inference_batch_size=4,
                               inference_backend="l40s_cached")


def _window_episode(group_id, task_id, slot, reward, token, policy="0:before"):
    return Episode(f"{group_id}-{slot}", group_id, task_id, "initial-state", policy, slot, reward, (
        Turn(f"call-{group_id}-{slot}", policy, "action", (1, 2), (token,), (-0.2,), (0, 0, 1)),
    ))


def _fake_window_trainer(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        @property
        def device(self):
            return self.weight.device

    class UpstreamLoss:
        _metrics = {"train": {}}

        def __init__(self, model):
            self.model = model

        def compute_loss(self, model, batch):
            token = batch["completion_ids"].float().mean()
            return model.weight * batch["advantages"].sum() * token

    model = Model()
    trainer = object.__new__(WindowGRPO)
    trainer.torch = torch
    trainer.model = model
    trainer.context_limit = 16
    trainer.trainable = [model.weight]
    trainer.optimizer = torch.optim.SGD([model.weight], lr=0.1)
    trainer.step = 0
    trainer.trainer = UpstreamLoss(model)

    def advantages(group):
        rewards = [episode.reward for episode in group]
        if len(set(rewards)) == 1:
            return (0.0,) * 4
        return (-1.0, -1.0, 1.0, 1.0)

    trainer.advantages = advantages
    calls = iter(("before", "after"))
    monkeypatch.setattr("spark_opencode_rl.window_grpo.adapter_hash", lambda _model: next(calls))
    return trainer


def test_window_grpo_averages_across_groups_and_skips_tied_groups(monkeypatch):
    mixed = tuple(_window_episode("g00000", "task-a", slot, reward, token)
                  for slot, (reward, token) in enumerate(((0, 1), (0, 1), (1, 2), (1, 2))))
    tied = tuple(_window_episode("g00001", "task-b", slot, 1, 1)
                 for slot in range(4))
    one_group = _fake_window_trainer(monkeypatch)
    one_result = one_group.update_window([mixed], ["g00000"])
    one_change = 1.0 - float(one_group.model.weight.item())
    assert one_result["updated"] and one_result["effective_loss_tokens"] == 4

    two_groups = _fake_window_trainer(monkeypatch)
    two_result = two_groups.update_window([mixed, tied], ["g00000", "g00001"])
    two_change = 1.0 - float(two_groups.model.weight.item())
    assert two_result["updated"] and two_result["contributing_groups"] == ["g00000"]
    assert two_result["effective_loss_tokens"] == 4
    assert two_change == pytest.approx(one_change / 2, abs=1e-6)

    stale = tuple(_window_episode("g00001", "task-b", slot, reward, token, "1:old")
                  for slot, (reward, token) in enumerate(((0, 1), (0, 1), (1, 2), (1, 2))))
    stale_trainer = _fake_window_trainer(monkeypatch)
    with pytest.raises(ValueError, match="mixes policies"):
        stale_trainer.update_window([mixed, stale], ["g00000", "g00001"])


def test_adaptive_sampler_uses_only_complete_training_groups(tmp_path):
    path = tmp_path / "episodes.jsonl"
    rows = []
    for group, task, reward, split in [
        ("mixed", "a", [0, 0, 1, 1], "train"),
        ("tied", "b", [0, 0, 0, 0], "train"),
        ("eval", "a", [0, 0, 0, 0], "test"),
    ]:
        rows.extend({"group_id": group, "task_id": task, "reward": value,
                     "split": split, "scored": True} for value in reward)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    sampler = AdaptiveTaskSampler(["a", "b"], seed=5)
    receipt = sampler.load_episodes([path])
    assert receipt["eligible_complete_groups"] == 2
    weights = sampler.weights()
    assert weights["a"] == pytest.approx(1.0)
    assert weights["b"] == pytest.approx(0.15)
    assert sampler.choose("g00001")[1]["allowed_split"] == "train"
    selected, receipt = sampler.choose("g00002", exclude={"a"})
    assert selected == "b" and receipt["eligible_task_count"] == 1


def test_fresh_parity_probe_lineage_preserves_fixed_thresholds():
    import copy
    import hashlib

    old_path = Path("artifacts/parity-diagnostic-20261202/parity-fix-probe-b-proof.json")
    new_path = Path("artifacts/parity-diagnostic-20261203/parity-fix-probe-a-proof.json")
    old = json.loads(old_path.read_bytes())
    new = json.loads(new_path.read_bytes())
    old_hash = hashlib.sha256(old_path.read_bytes()).hexdigest()
    new_hash = hashlib.sha256(new_path.read_bytes()).hexdigest()
    lineage = verify_probe_lineage(
        old, new, previous_sha256=old_hash, current_sha256=new_hash,
        pilot_sha256="a" * 64, expected_previous_sha256=old_hash,
        current_attention_sha256=hashlib.sha256(Path("src/spark_opencode_rl/parity_attention.py").read_bytes()).hexdigest(),
        current_scorer_sha256=hashlib.sha256(Path("src/spark_opencode_rl/episode_grpo.py").read_bytes()).hexdigest())
    assert lineage["status"] == "passed"
    assert lineage["thresholds_unchanged"]["max_error"] == 0.22
    changed = copy.deepcopy(new)
    next(case for case in changed["cases"] if case["label"] == "new_long_reject")["rollout_vs_trl"]["max_error"] = 0.23
    with pytest.raises(ValueError, match="fixed MAE or maximum-error threshold"):
        verify_probe_lineage(
            old, changed, previous_sha256=old_hash, current_sha256=new_hash,
            pilot_sha256="a" * 64, expected_previous_sha256=old_hash,
            current_attention_sha256=new["attention_source_sha256"],
            current_scorer_sha256=new["loss_scorer_source_sha256"])
