"""Join sealed Modal runs, independent reload proof and final measurements."""

from __future__ import annotations

import argparse
import csv
import json
import re
from decimal import Decimal
from pathlib import Path

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.evaluate import paired_summary
from spark_opencode_rl.model import REVISION


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stage(artifacts: Path, run_id: str, kind: str) -> tuple[Path, dict, dict]:
    if not re.fullmatch(rf"{kind}-[a-z0-9][a-z0-9-]{{5,44}}", run_id):
        raise ValueError("Unexpected run identity")
    run = artifacts / run_id
    verify_checksums(run)
    launch, status = read(run / "launch.json"), read(run / "state.json")
    if (launch["run_id"] != run_id or status["run_id"] != run_id or launch["stage"] != kind
            or status["state"] == "running"):
        raise ValueError("The sealed artifact is not a terminal record for the requested stage")
    return run, launch, status


def task_audit(path: Path, split: Path, paired: dict, sealed_episodes: Path) -> list[dict]:
    ids = [row["id"] for row in read(split)["tasks"] if row["split"] == "test"]
    tasks: dict[str, dict] = {task: {} for task in ids}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            task, arm = row["task_id"], row["arm"]
            if arm not in ("base", "tuned") or task not in tasks or arm in tasks[task]:
                raise ValueError("Paired task table has an unexpected or duplicate arm")
            tasks[task][arm] = int(float(row["reward"])) if row["reward"] in ("0", "1", "0.0", "1.0") else None
            if tasks[task][arm] is None and (row["reward"] or not row["missing_reason"]):
                raise ValueError("Missing or non-binary task score is not accounted for")
    if any(set(rows) != {"base", "tuned"} for rows in tasks.values()):
        raise ValueError("Paired table does not account for every frozen task and arm")
    sealed_scores = {}
    for line in sealed_episodes.read_bytes().splitlines() if sealed_episodes.is_file() else []:
        item = json.loads(line)
        if not item["scored"]:
            continue
        identity = (item["task_id"], item["group_id"].rsplit("-", 1)[-1])
        if identity in sealed_scores or item["reward"] not in (0, 1):
            raise ValueError("Duplicate or non-binary scored evaluation record")
        sealed_scores[identity] = item["reward"]
    reported_scores = {(task, arm): score for task, values in tasks.items()
                       for arm, score in values.items() if score is not None}
    if reported_scores != sealed_scores:
        raise ValueError("Paired task table is inconsistent with sealed scores")
    primary = paired_summary(ids, **{arm: {task: scores[arm] for task, scores in tasks.items()}
                                    for arm in ("base", "tuned")}, seed=20261202)
    if any(paired.get(key) != value for key, value in primary.items()):
        raise ValueError("Paired statistics disagree with the frozen task and arm outcomes")
    return [{"task_id": task, **scores} for task, scores in tasks.items()]


def verify_closure(closure: dict | None, outcome: dict) -> tuple[bool | None, set[str], set[str]]:
    stages = {"training": {outcome["training_app"]}, "evaluation": {outcome["evaluation_app"]}}
    if closure is None:
        return None, stages["training"], stages["evaluation"]
    expected = {(s, role) for s in stages for role in ("runner", "sandbox")}
    seen = set()
    closed = True
    for row in closure["observations"]:
        stage_name, role, app_id = row["stage"], row["role"], row["app_id"]
        key = stage_name, role
        if (key not in expected - seen or row["run_id"] != outcome[f"{stage_name}_run"]
                or (role == "runner" and app_id != outcome[f"{stage_name}_app"])):
            raise ValueError("CLI closure record and controller identities disagree")
        seen.add(key)
        if app_id:
            stages[stage_name].add(app_id)
        closed &= row["state"] == "stopped" and row["tasks"] == 0 and row["container_ids"] == []
    return closed and seen == expected, stages["training"], stages["evaluation"]


def decision(paired: dict) -> str:
    if paired["paired_n"] < 2 or paired["mcnemar_p"] >= .05:
        return "INCONCLUSIVE"
    low, high = paired["ci95_pp"]
    return "GO" if low > 0 else "NO-GO" if high < 0 else "INCONCLUSIVE"


def summarize(args: argparse.Namespace) -> dict:
    outcome = read(args.controller)
    training, train_launch, train_status = stage(args.artifacts, outcome["training_run"], "train")
    evaluation, eval_launch, eval_status = stage(args.artifacts, outcome["evaluation_run"], "eval")
    train_dir = args.artifacts / f"{training.name}-launch"
    proof_path = train_dir / "final-checkpoint-proof.json"
    proof = read(proof_path)
    match = re.fullmatch(re.escape(training.name) + r"/(checkpoints/\d{5}-\d{5})", proof["checkpoint_path"])
    if (match is None or proof["checkpoint_path"] != outcome["checkpoint"] or outcome["checkpoint"] != eval_launch["checkpoint"]
            or eval_launch["checkpoint_proof_sha256"] != hash_file(proof_path) or proof["run_id"] != training.name
            or proof["producer_stage"] != "train" or not proof["optimizer_lineage_verified"]
            or not proof["separate_process_reload"] or not proof["optimizer_loaded_on_cpu"]
            or proof["base_revision"] != REVISION or proof["optimizer_step"] < 1
            or proof["bf16_adapter_sha256"] != eval_launch["bf16_adapter_sha256"]):
        raise ValueError("Evaluation is not bound to the independently reloaded final training checkpoint")
    checkpoint = training / match[1]
    adapter = checkpoint / "adapter/adapter_model.safetensors"
    if proof["adapter_file_sha256"] != eval_launch["adapter_file_sha256"] or any(
        hash_file(path) != proof[key] for path, key in (
            (adapter, "adapter_file_sha256"), (checkpoint / "training.pt", "training_state_sha256"))
    ):
        raise ValueError("Checkpoint file bytes disagree with the independent proof")
    split_hash = hash_file(args.split)
    if (any(record["split_sha256"] != split_hash for record in (train_launch, eval_launch, proof))
            or train_launch["git_dirty"] or eval_launch["git_dirty"]):
        raise ValueError("Run records do not share the frozen split and committed code requirement")
    summary_path = train_dir / "measured-training/summary.json"
    (train_metrics,) = [row for row in read(summary_path)["runs"] if row["run_id"] == training.name]
    paired_path = args.paired / "summary.json"
    paired = read(paired_path)
    if (train_metrics["checksums_sha256"] != hash_file(training / "checksums.sha256")
            or paired["checksums_sha256"] != hash_file(evaluation / "checksums.sha256")
            or paired["run_id"] != evaluation.name or paired["split_sha256"] != split_hash
            or paired["bf16_adapter_sha256"] != proof["bf16_adapter_sha256"]
            or paired["stage_state"] != eval_status["state"] or outcome["evaluation_state"] != eval_status["state"]):
        raise ValueError("The derived summaries do not belong to the sealed artifacts")
    task_path = args.paired / "tasks.csv"
    tasks = task_audit(task_path, args.split, paired, evaluation / "episodes.jsonl")
    closure = read(args.closure) if args.closure else None
    closed, train_ids, eval_ids = verify_closure(closure, outcome)
    billing = read(args.billing)
    posted = billing["posted_usage_by_object_usd"]

    def subtotal(apps: set[str]) -> str | None:
        amounts = [Decimal(posted[app]) for app in sorted(apps & posted.keys())]
        return str(sum(amounts, Decimal(0))) if amounts else None

    successful_eval_episodes = sum(row[arm] == 1 for row in tasks for arm in ("base", "tuned"))
    evaluation_posted = subtotal(eval_ids)
    evaluation_estimate = eval_status.get("resource_upper_bound_usd")

    def per_success(amount: str | float | None) -> str | None:
        return str(Decimal(str(amount)) / successful_eval_episodes) if amount is not None and successful_eval_episodes else None

    return {
        "schema_version": 1, "scientific_status": decision(paired),
        "input_sha256": {"controller": hash_file(args.controller), "training_summary": hash_file(summary_path),
                         "paired_summary": hash_file(paired_path), "paired_tasks": hash_file(task_path),
                         "checkpoint_proof": hash_file(proof_path), "billing": hash_file(args.billing),
                         "closure": hash_file(args.closure) if args.closure else None, "frozen_split": split_hash},
        "training": {key: train_metrics[key] for key in (
            "run_id", "state", "elapsed_seconds", "scheduled_groups", "observed_episode_attempts", "scored_episodes",
            "unscored_attempts_by_category", "valid_groups", "mixed_groups", "optimizer_updates", "peak_observed_vram_mib",
            "trainable_parameters", "total_parameters", "checksums_sha256")} | {"app_id": outcome["training_app"]},
        "checkpoint": proof, "paired": paired | {"app_id": outcome["evaluation_app"], "tasks": tasks},
        "posted_usage": {"as_of_utc": billing["observed_at_utc"], "project_usd": billing["posted_usage_usd"],
                         "training_usd": subtotal(train_ids), "evaluation_usd": evaluation_posted,
                         "billing_lag_possible": True, "live_credit_usd": billing["current_credit_usd"]},
        "estimated_execution_usd": {"training": train_status.get("resource_upper_bound_usd"),
                                    "evaluation": evaluation_estimate},
        "evaluation_cost_efficiency": {"successful_task_arm_episodes": successful_eval_episodes,
             "estimated_execution_usd_per_successful_episode": per_success(evaluation_estimate),
             "posted_usage_usd_per_successful_episode": per_success(evaluation_posted),
             "per_arm_costs": None, "scope": "whole evaluation, including startup, retries and both arms"},
        "main_modal_resources_closed": closed,
    }


def render(record: dict) -> str:
    train, trials, proof, billed = (record[key] for key in ("training", "paired", "checkpoint", "posted_usage"))
    n = trials["paired_n"]
    metrics = "Ortak puanlanmış görev yok; etki ölçülmedi."
    if n:
        low, high = trials["ci95_pp"]
        metrics = (f"Ortak puanlanan {n}/{trials['intended_n']} görevde taban {trials['base_success']}/{n}, "
                   f"LoRA {trials['tuned_success']}/{n} görevi çözdü. Fark {trials['delta_pp']:+.2f} yüzde puan "
                   f"(%95 eşli bootstrap GA [{low:+.2f}, {high:+.2f}]; exact McNemar p={trials['mcnemar_p']:.4g}). "
                   f"İkisi de başarılı: {trials['both_pass']}; yalnız taban: {trials['base_only']}; "
                   f"yalnız LoRA: {trials['tuned_only']}; ikisi de başarısız: {trials['both_fail']}.")
    peak = (f"{train['peak_observed_vram_mib']:.0f} MiB" if train["peak_observed_vram_mib"] is not None
            else "ölçülmedi")
    return (f"# Ana deneyin doğrulanmış ölçümleri\n\n"
            f"**Bilimsel sonuç: {record['scientific_status']}.** {metrics} Bu sonuç, tek eğitim koşusuna ve "
            f"ortak puanlanan görev kümesine aittir.\n\n"
            f"Eğitim `{train['run_id']}` (`{train['app_id']}`) `{train['state']}` durumuyla sonlandı: "
            f"{train['observed_episode_attempts']} deneme, {train['scored_episodes']} puanlı bölüm, "
            f"{train['valid_groups']} geçerli grup, {train['mixed_groups']} karma grup, "
            f"{train['optimizer_updates']} optimizer adımı. NVML tepe VRAM: {peak}.\n\n"
            f"Değerlendirme: `{trials['run_id']}` (`{trials['app_id']}`). Bağımsız yüklenen checkpoint: "
            f"`{proof['checkpoint_path']}`; PEFT dosya SHA-256: `{proof['adapter_file_sha256']}`.\n\n"
            f"{billed['as_of_utc']} itibarıyla CLI’ya yansıyan proje kullanımı: "
            f"{billed['project_usd'] or 'ölçülmedi'} USD. CLI’ya son kullanım gecikmeli yansıyabilir.\n\n"
            f"[Eşli görev tablosu](paired/tasks.csv) · [Ölçümler ve kaynak hash’leri](main_results.json)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--paired", type=Path, default=Path("reports/paired"))
    parser.add_argument("--billing", type=Path, default=Path("reports/modal/billing.json"))
    parser.add_argument("--split", type=Path, default=Path("data/split_manifest.json"))
    parser.add_argument("--closure", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    report = summarize(args)
    atomic_write(args.output / "main_results.json", canonical_json(report))
    atomic_write(args.output / "main_results.md", render(report).encode())


if __name__ == "__main__":
    main()
