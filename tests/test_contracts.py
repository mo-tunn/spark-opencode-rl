from dataclasses import replace
from decimal import Decimal

import pytest

from spark_opencode_rl.artifacts import create_checksums, verify_checksums
from spark_opencode_rl.budget import Budget
from spark_opencode_rl.evaluate import paired_summary
from spark_opencode_rl.episode_grpo import action_rows
from spark_opencode_rl.lineage import checkpoint_lineage
from spark_opencode_rl.provider import format_reply
from spark_opencode_rl.traces import Episode, InvalidTrace, PromptFork, Turn, check_group, parity, prefix_rollout
from spark_opencode_rl.train import group_seeds, rollout_rows, scheduled_group_seeds


@pytest.fixture
def episode():
    return Episode("ep", "group", "task", "state", "v0", 1, 1.0, (
        Turn("first", "v0", "action", (4, 5), (6, 7), (-1., -2.), (0, 0, 1, 1)),
        Turn("title", "v0", "auxiliary", (11,), (12,), (-.2,), (0, 0)),
        Turn("last", "v0", "action", (4, 5, 6, 7, 8, 9), (10,), (-.3,), (0, 0, 0, 0, 0, 0, 1)),
    ))


def test_causal_join_masks_tools_and_excludes_title(episode):
    row = prefix_rollout(episode, 16)
    assert row["prompt_ids"] == [4, 5]
    assert row["completion_ids"] == [6, 7, 8, 9, 10]
    assert row["env_mask"] == [1, 1, 0, 0, 1]
    assert row["logprobs"] == [-1., -2., 0., 0., -.3]


def test_causal_join_refuses_a_prompt_fork(episode):
    fork = replace(episode.turns[-1], prompt=(4, 5, 99, 7, 8, 9))
    with pytest.raises(PromptFork):
        prefix_rollout(replace(episode, turns=(*episode.turns[:-1], fork)), 16)


@pytest.mark.parametrize("change", [
    {"behavior_logprobs": ()},
    {"behavior_logprobs": (float("nan"), -2.)},
    {"behavior_logprobs": (float("inf"), -2.)},
    {"loss_mask": (1, 0, 1, 1)},
    {"loss_mask": (0, 0, 0, 0)},
    {"policy": "stale"},
])
def test_invalid_trace_is_rejected(episode, change):
    turns = (replace(episode.turns[0], **change), *episode.turns[1:])
    with pytest.raises(InvalidTrace):
        prefix_rollout(replace(episode, turns=turns), 16)


def test_overflow_and_missing_reward(episode):
    with pytest.raises(InvalidTrace, match="overflowing"):
        prefix_rollout(episode, 6)
    with pytest.raises(InvalidTrace, match="reward"):
        prefix_rollout(replace(episode, reward=None), 16)


def test_group_identity_and_unique_seeds(episode):
    episodes = tuple(replace(episode, episode_id=str(i), seed=i, reward=i % 2) for i in range(4))
    check_group(episodes, 16)
    with pytest.raises(InvalidTrace, match="distinct"):
        check_group((*episodes[:3], replace(episodes[-1], seed=0)), 16)
    with pytest.raises(InvalidTrace, match="initial state"):
        check_group((*episodes[:3], replace(episodes[-1], start_hash="different")), 16)


def test_probability_parity_excludes_inactive_positions():
    measure = parity((-1., -2., -3.), (-1., 9., -2.5), (1, 0, 1))
    assert measure["n"] == 2
    assert measure["mae"] == .25
    assert measure["max_error"] == .5


def test_credit_and_absolute_job_budget():
    pilot = Budget("pilot", Decimal(30), Decimal(0), Decimal(0), Decimal(3))
    assert pilot.timeout_seconds() == 1320
    assert replace(pilot, verified_credit=Decimal(4)).timeout_seconds() == 900
    assert replace(pilot, committed_total=Decimal("26.5")).timeout_seconds() == 300
    with pytest.raises(ValueError, match="unverified"):
        replace(pilot, verified_credit=None).timeout_seconds()
    with pytest.raises(ValueError, match="No execution time"):
        replace(pilot, verified_credit=Decimal(3)).timeout_seconds()
    continuation = Budget("train", Decimal("20.40"), Decimal("9.59269221"), Decimal("3.47094376"),
                          Decimal("3.5"), fixed_cost_ceiling=Decimal(".25"))
    assert continuation.timeout_seconds() >= 17490
    past_eval = replace(continuation, stage="eval", committed_stage=Decimal("4.78048587"))
    with pytest.raises(ValueError, match="No execution time"):
        past_eval.timeout_seconds()


def test_paired_statistics_and_missing():
    result = paired_summary(list("abcdef"), dict(a=1, b=1, c=0, d=0, e=0),
                            dict(a=1, b=0, c=1, d=1, e=0, f=1), seed=20261202)
    assert result["missing"] == ["f"]
    assert [result[key] for key in ("paired_n", "both_pass", "base_only", "tuned_only", "both_fail")] == [5, 1, 1, 2, 1]
    assert result["delta_pp"] == 20
    assert result["mcnemar_p"] == 1
    assert result["scored_per_arm"] == {"base": 5, "tuned": 6}
    assert result["missing_as_failure_sensitivity"]["delta_pp"] == 100 * 2 / 6
    empty = paired_summary(["a"], {}, {}, seed=20261202)
    assert empty["delta_pp"] is None


def test_checkpoint_lineage_reconciles_native_group_and_seeds():
    from spark_opencode_rl.lineage import checkpoint_lineage

    prior, updated = "a" * 64, "b" * 64
    group, task = "g00009", "frozen-train-task"
    rewards = [0, 1, 1, 0]
    step = {"updated": True, "group_id": group, "optimizer_step": 1, "policy_version": f"0:{prior}",
            "adapter_sha256_before": prior, "adapter_sha256_after": updated, "loss": 0.2,
            "gradient_norm": 0.6, "training_rows": 12, "rewards": rewards}
    saved = {"run_id": "train-fixture", "optimizer_step": 1, "group_index": 9,
             "policy": f"1:{updated}", "adapter_sha256": updated}
    launch = {"stage": "train", "run_id": "train-fixture"}
    episodes = [{"episode_id": f"{group}-{i}", "group_id": group, "scored": True, "start_hash": "same",
                 "task_id": task, "split": "train", "policy": f"0:{prior}", "reward": reward,
                 "seed": seed, "action_turns": 3}
                for i, (reward, seed) in enumerate(zip(rewards, group_seeds(20261201, f"train:{group}:{task}")))]
    result = checkpoint_lineage(saved, launch, {"state": "finished"}, [step], [step], episodes)
    assert result["optimizer_lineage_verified"] and result["native_update"]["rewards"] == rewards
    with pytest.raises(ValueError, match="four scored"):
        checkpoint_lineage(saved, launch, {"state": "finished"}, [step], [step], episodes[:-1])
    bad = [*episodes[:-1], episodes[-1] | {"seed": 7}]
    with pytest.raises(ValueError, match="does not reconcile"):
        checkpoint_lineage(saved, launch, {"state": "finished"}, [step], [step], bad)

    from spark_opencode_rl.train import scheduled_group_seeds

    parent = {"optimizer_step": 3, "adapter_sha256": prior}
    resumed = launch | {"checkpoint": "train-parent/checkpoints/00003-00005", "resume": parent,
                        "replacement_seeds": 2, "start_group_index": 8}
    seeds = scheduled_group_seeds("train", group, task, resumed["run_id"], 2)
    next_step = step | {"optimizer_step": 4, "policy_version": f"3:{prior}"}
    reloaded = saved | {"optimizer_step": 4, "policy": f"4:{updated}"}
    replacement_episodes = [row | {"episode_id": f"{group}-{i}", "seed": seeds[i], "policy": f"3:{prior}"}
                            for row, i in zip(episodes, (0, 1, 3, 4), strict=True)]
    assert checkpoint_lineage(reloaded, resumed, {"state": "finished"}, [next_step], [next_step],
                              replacement_episodes)["optimizer_lineage_verified"]
    with pytest.raises(ValueError, match="Broken optimizer"):
        checkpoint_lineage(reloaded, resumed | {"resume": parent | {"adapter_sha256": "c" * 64}},
                           {"state": "finished"}, [next_step], [next_step], replacement_episodes)


def test_spark_tool_reply_preserves_declared_types_and_unknown_call():
    tool = {"type": "function", "function": {"name": "scan", "parameters": {
        "properties": {"path": {"type": "string"}, "depth": {"type": "integer"}}
    }}}
    content = ("<tool_call>scan<arg_key>path</arg_key><arg_value>01</arg_value>"
               "<arg_key>depth</arg_key><arg_value>2</arg_value></tool_call>"
               "<tool_call>unknown</tool_call>")
    reply = format_reply(content, [tool], "abc")
    assert reply["content"] == "<tool_call>unknown</tool_call>"
    assert reply["tool_calls"][0]["function"]["arguments"] == '{"path":"01","depth":2}'


def test_spark_prompt_passes_native_high_thinking_effort():
    from spark_opencode_rl.model import prompt_ids

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            self.kwargs = kwargs
            return [11, 12]

    tokenizer = Tokenizer()
    assert prompt_ids(tokenizer, [{"role": "user", "content": "fix it"}],
                      enable_thinking=True, reasoning_effort="high") == (11, 12)
    assert tokenizer.kwargs["enable_thinking"] is True
    assert tokenizer.kwargs["reasoning_effort"] == "high"
    with pytest.raises(ValueError, match="low or high"):
        prompt_ids(tokenizer, [{"role": "user", "content": "fix it"}], reasoning_effort="medium")


def test_spark_high_thinking_only_parses_tool_calls_after_delimiter():
    tool = {"type": "function", "function": {"name": "read", "parameters": {}}}
    thought_call = "<tool_call>read<arg_key>path</arg_key><arg_value>thought</arg_value></tool_call>"
    action_call = "<tool_call>read<arg_key>path</arg_key><arg_value>action</arg_value></tool_call>"
    reply = format_reply(thought_call + "</think>" + action_call, [tool], "abc", thinking=True)
    assert reply["reasoning_content"] == thought_call
    assert reply["tool_calls"][0]["function"]["arguments"] == '{"path":"action"}'
    assert len(reply["tool_calls"]) == 1
    truncated = format_reply(thought_call, [tool], "abc", thinking=True)
    assert truncated == {"role": "assistant", "content": "", "reasoning_content": thought_call}


def test_trl_adapter_retains_episode_order_and_one_reward_per_episode(episode):
    seeds = group_seeds(20261201, "group")
    episodes = tuple(replace(episode, episode_id=str(i), seed=seed, reward=i % 2)
                     for i, seed in enumerate(seeds))
    result = rollout_rows(["task"] * 4, episodes, "group", "v0", seeds, 16)
    assert result["verified_reward"] == [0, 1, 0, 1]
    assert result["episode_id"] == ["0", "1", "2", "3"]
    assert result["env_mask"] == [[1, 1, 0, 0, 1]] * 4
    with pytest.raises(InvalidTrace, match="scheduled"):
        rollout_rows(["task"] * 4, episodes[::-1], "group", "v0", seeds, 16)


def test_artifact_inventory_detects_mutated_bytes(tmp_path):
    log = tmp_path / "record.jsonl"
    log.write_text('{"reward": 1}\n')
    create_checksums(tmp_path)
    verify_checksums(tmp_path)
    log.write_text('{"reward": 0}\n')
    with pytest.raises(ValueError, match="changed"):
        verify_checksums(tmp_path)


def test_artifact_inventory_uses_case_sensitive_posix_order(tmp_path):
    adapter = tmp_path / "checkpoint" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "README.md").write_text("adapter card")
    (adapter / "adapter_config.json").write_text("{}")
    create_checksums(tmp_path)
    names = [line.split("  ", 1)[1] for line in (tmp_path / "checksums.sha256").read_text().splitlines()]
    assert names == ["checkpoint/adapter/README.md", "checkpoint/adapter/adapter_config.json"]


def test_packaged_task_audit_preserves_frozen_manifest_order_and_bytes(tmp_path):
    import hashlib
    from spark_opencode_rl.config import canonical_json, hash_file
    from spark_opencode_rl.data import digest_tree
    from spark_opencode_rl.harbor_tasks import verify_packaged_split

    root = tmp_path / "catalog"
    task = root / "py-fixture--only-tests"
    for dirname in ("environment", "tests"):
        (task / dirname).mkdir(parents=True)
    for path, contents in (("instruction.md", "fixture"), ("task.toml", "fixture = true"),
                           ("environment/README.md", "readme"), ("environment/pyproject.toml", "project"),
                           ("tests/test_check.py", "def test_value(): pass")):
        (task / path).write_text(contents)
    expected_order = [(name, hash_file(task / "environment" / name)) for name in ("pyproject.toml", "README.md")]
    env_hash = hashlib.sha256(canonical_json(expected_order)).hexdigest()
    assert digest_tree(task / "environment") == env_hash
    manifest = root / "input_manifest.json"
    manifest.write_bytes(canonical_json({"tasks": [{"id": task.name, "split": "test",
        "instruction_sha256": hash_file(task / "instruction.md"), "task_config_sha256": hash_file(task / "task.toml"),
        "environment_sha256": env_hash, "verifier_sha256": digest_tree(task / "tests")}]}))
    receipt = verify_packaged_split(root, hash_file(manifest), "test")
    assert receipt["task_count"] == 1 and receipt["tasks"][0]["environment_sha256"] == env_hash
    subset = verify_packaged_split(root, hash_file(manifest), "test", [task.name])
    assert subset["payload_sha256"] == receipt["payload_sha256"]
    with pytest.raises(ValueError, match="ordered subset"):
        verify_packaged_split(root, hash_file(manifest), "test", ["not-in-frozen-split"])
    (task / "tests/test_check.py").write_text("edited verifier")
    with pytest.raises(ValueError, match="verifier_sha256"):
        verify_packaged_split(root, hash_file(manifest), "test")


def test_assistant_tool_count_uses_emitted_calls_and_ignores_catalog_size():
    from spark_opencode_rl.episode_metrics import assistant_tool_counts

    calls = [{"name": "read"}, {"function": {"name": "bash"}}]
    assert assistant_tool_counts({"turns": [
        {"role": "agent", "discarded": False, "n_tools": 7, "tool_calls": calls},
        {"role": "agent", "discarded": True, "n_tools": 7, "tool_calls": calls},
        {"role": "auxiliary", "discarded": False, "n_tools": 7, "tool_calls": calls},
        {"role": "agent", "discarded": False, "n_tools": 7, "tool_calls": []},
    ]}) == {"bash": 1, "read": 1}


def test_native_tool_metric_keeps_no_arguments_or_raw_error(tmp_path):
    import json
    from spark_opencode_rl.episode_metrics import native_tool_status

    events = [
        {"type": "tool_use", "part": {"type": "tool", "callID": "a", "state": {"status": "running"}}},
        {"type": "tool_use", "part": {"type": "tool", "callID": "a", "state": {
            "status": "error", "input": {"key": "ignore this"}, "error": "untrusted diagnostic",
            "time": {"start": 12, "end": 47}}}},
        {"type": "tool_use", "part": {"type": "tool", "callID": "b", "state": {"status": "completed"}}},
        {"type": "step_finish"},
    ]
    log = tmp_path / "opencode.txt"
    log.write_text("some CLI diagnostic\n" + "\n".join(json.dumps(row) for row in events))
    assert native_tool_status(log) == {"observed": 2, "completed": 1, "error": 1, "without_terminal_status": 0,
                                       "timed_calls": 1, "sum_duration_ms": 35.0}
    assert native_tool_status(tmp_path / "not-captured.txt") is None


def test_forked_turn_rows_use_one_quarter_weight_per_episode(episode):
    fork = replace(episode.turns[-1], prompt=(4, 5, 99, 7, 8, 9))
    varied = replace(episode, turns=(episode.turns[0], fork))
    episodes = tuple(replace(item, episode_id=str(i), seed=i, reward=i % 2)
                     for i, item in enumerate((episode, varied, episode, varied)))
    rows = list(action_rows(episodes, (-1, 1, -1, 1), 16))
    assert len(rows) == 8
    for ep in episodes:
        active = [row for row in rows if row.episode_id == ep.episode_id]
        assert sum(row.scale for row in active) == pytest.approx(.25)
        assert [row.scale for row in active] == pytest.approx([1/6, 1/12])
    assert rows[3].turn.prompt == fork.prompt


def test_checkpoint_lineage_reconciles_one_optimizer_update_across_multiple_groups():
    run_id = "train-window-fixture"
    before, after = "a" * 64, "b" * 64
    policy = f"0:{before}"
    group_ids = ["g00010", "g00011"]
    tasks = {"g00010": "task-a", "g00011": "task-b"}
    group_stats = {}
    group_records = []
    episodes = []
    for group_id in group_ids:
        task_id = tasks[group_id]
        rewards = [0, 0, 1, 1]
        seeds = scheduled_group_seeds("train", group_id, task_id, run_id)
        for slot, (reward, seed) in enumerate(zip(rewards, seeds, strict=True)):
            episodes.append({"episode_id": f"{group_id}-{slot}", "group_id": group_id,
                             "task_id": task_id, "start_hash": "start", "policy": policy,
                             "seed": seed, "reward": reward, "split": "train", "scored": True,
                             "action_turns": 1})
        stats = {"group_id": group_id, "task_id": task_id,
                 "episode_ids": [f"{group_id}-{slot}" for slot in range(4)],
                 "rewards": rewards, "advantages": [-1.0, -1.0, 1.0, 1.0],
                 "training_rows": 4, "processed_action_tokens": 4,
                 "effective_loss_tokens": 4, "zero_advantage_group": False}
        group_stats[group_id] = stats
        group_records.append(stats | {"policy_version": policy, "optimizer_step": 1,
                                      "updated": True, "window_end": group_ids[-1]})
    step = {"group_id": group_ids[-1], "window_groups": group_ids,
            "complete_group_ids": group_ids, "contributing_groups": group_ids,
            "group_stats": group_stats, "policy_version": policy,
            "adapter_sha256_before": before, "adapter_sha256_after": after,
            "optimizer_step": 1, "updated": True, "loss": 0.1, "gradient_norm": 0.2,
            "training_rows": 8, "effective_loss_tokens": 8}
    launch = {"run_id": run_id, "stage": "train", "replacement_seeds": 0,
              "start_group_index": 10}
    saved = {"run_id": run_id, "optimizer_step": 1, "group_index": 11,
             "policy": f"1:{after}", "adapter_sha256": after}
    result = checkpoint_lineage(saved, launch, {"state": "finished"}, [step], group_records, episodes)
    assert result["optimizer_lineage_verified"]
    assert result["native_update"]["contributing_groups"] == group_ids
