"""Local fixtures for the final evidence join. They never call Modal or a model."""

import argparse
import json
import runpy
from pathlib import Path

import pytest

from spark_opencode_rl.artifacts import create_checksums
from spark_opencode_rl.config import canonical_json, hash_file
from spark_opencode_rl.evaluate import paired_summary
from spark_opencode_rl.model import REVISION


@pytest.fixture
def final_join(tmp_path):
    args = argparse.Namespace(artifacts=tmp_path / "artifacts", paired=tmp_path / "paired",
                              split=tmp_path / "split.json", billing=tmp_path / "billing.json",
                              closure=tmp_path / "closure.json", controller=tmp_path / "controller.json")
    train_id, eval_id = "train-fixture", "eval-fixture"
    train, evaluation = (args.artifacts / run_id for run_id in (train_id, eval_id))
    checkpoint = train / "checkpoints/00001-00003"
    checkpoint_ref = f"{train_id}/checkpoints/00001-00003"

    def write(path, item):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(canonical_json(item))

    write(args.split, {"tasks": [{"id": "t", "split": "test"}, {"id": "u", "split": "test"}]})
    (checkpoint / "adapter").mkdir(parents=True)
    adapter, optimizer = checkpoint / "adapter/adapter_model.safetensors", checkpoint / "training.pt"
    adapter.write_bytes(b"fixture adapter")
    optimizer.write_bytes(b"fixture optimizer")
    bf16 = "b" * 64
    train_launch = args.artifacts / f"{train_id}-launch"
    proof = train_launch / "final-checkpoint-proof.json"
    write(proof, {"checkpoint_path": checkpoint_ref, "run_id": train_id, "producer_stage": "train",
                  "optimizer_lineage_verified": True, "separate_process_reload": True, "optimizer_loaded_on_cpu": True,
                  "base_revision": REVISION, "optimizer_step": 1, "bf16_adapter_sha256": bf16,
                  "adapter_file_sha256": hash_file(adapter), "training_state_sha256": hash_file(optimizer),
                  "split_sha256": hash_file(args.split)})
    write(train / "launch.json", {"stage": "train", "run_id": train_id, "split_sha256": hash_file(args.split),
                                  "git_dirty": False})
    write(evaluation / "launch.json", {"stage": "eval", "run_id": eval_id, "checkpoint": checkpoint_ref,
                                       "checkpoint_proof_sha256": hash_file(proof), "bf16_adapter_sha256": bf16,
                                       "adapter_file_sha256": hash_file(adapter), "split_sha256": hash_file(args.split),
                                       "git_dirty": False})
    for root in (train, evaluation):
        write(root / "state.json", {"run_id": root.name, "state": "finished", "resource_upper_bound_usd": 0.4})
    (evaluation / "episodes.jsonl").write_bytes(b"".join(canonical_json(row) for row in (
        {"task_id": "t", "group_id": "eval-000-base", "scored": True, "reward": 0},
        {"task_id": "t", "group_id": "eval-000-tuned", "scored": True, "reward": 1},
    )))
    for root in (train, evaluation):
        create_checksums(root)
    write(train_launch / "measured-training/summary.json", {"runs": [{
        "run_id": train_id, "state": "finished", "elapsed_seconds": 10, "scheduled_groups": 5,
        "observed_episode_attempts": 4, "scored_episodes": 4, "unscored_attempts_by_category": {},
        "valid_groups": 1, "mixed_groups": 1, "optimizer_updates": 1, "peak_observed_vram_mib": 42,
        "trainable_parameters": 40, "total_parameters": 2000, "checksums_sha256": hash_file(train / "checksums.sha256"),
    }]})
    stats = paired_summary(["t", "u"], {"t": 0}, {"t": 1}, seed=20261202)
    write(args.paired / "summary.json", stats | {"run_id": eval_id, "stage_state": "finished",
          "checksums_sha256": hash_file(evaluation / "checksums.sha256"), "bf16_adapter_sha256": bf16,
          "split_sha256": hash_file(args.split)})
    (args.paired / "tasks.csv").write_text("task_id,arm,reward,missing_reason\nt,base,0,\nt,tuned,1,\n"
                                           "u,base,,not attempted\nu,tuned,,not attempted\n")
    write(args.controller, {"training_run": train_id, "evaluation_run": eval_id, "training_app": "t-run",
                            "evaluation_app": "e-run", "evaluation_state": "finished", "checkpoint": checkpoint_ref})
    write(args.billing, {"observed_at_utc": "2026-12-02T10:00:00Z", "posted_usage_by_object_usd": {"t-run": "0.50",
                         "t-sandbox": "0.10"}, "posted_usage_usd": "0.60", "current_credit_usd": None})
    write(args.closure, {"observations": [
        {"stage": stage, "run_id": run_id, "role": role, "app_id": prefix + short,
         "state": "stopped", "tasks": 0, "container_ids": []}
        for stage, run_id, prefix in (("training", train_id, "t-"), ("evaluation", eval_id, "e-"))
        for role, short in (("runner", "run"), ("sandbox", "sandbox"))]})
    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/report-final.py"))
    return args, module


def test_final_report_joins_measured_fields_and_keeps_missing_spend_null(final_join):
    args, module = final_join
    report = module["summarize"](args)
    assert report["scientific_status"] == "INCONCLUSIVE"  # effect from only one pair
    assert report["training"]["optimizer_updates"] == 1
    assert report["paired"]["delta_pp"] == 100
    assert report["paired"]["tasks"][-1] == {"task_id": "u", "base": None, "tuned": None}
    assert report["posted_usage"]["training_usd"] == "0.60"
    assert report["posted_usage"]["evaluation_usd"] is None
    assert report["main_modal_resources_closed"]
    assert "1/2" in module["render"](report)


def test_final_report_rejects_edited_task_outcome(final_join):
    args, module = final_join
    path = args.paired / "tasks.csv"
    path.write_text(path.read_text().replace("t,base,0,", "t,base,1,"))
    with pytest.raises(ValueError, match="inconsistent with sealed scores"):
        module["summarize"](args)


def test_final_report_requires_container_evidence_for_stops(final_join):
    args, module = final_join
    record = json.loads(args.closure.read_bytes())
    record["observations"][0]["container_ids"] = ["fixture-still-running"]
    args.closure.write_bytes(canonical_json(record))
    assert module["summarize"](args)["main_modal_resources_closed"] is False
