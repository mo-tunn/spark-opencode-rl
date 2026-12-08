"""Checks that a fresh L40S parity probe supersedes an earlier pilot probe."""

from __future__ import annotations


def verify_probe_lineage(previous: dict, current: dict, *, previous_sha256: str,
                         current_sha256: str, pilot_sha256: str,
                         expected_previous_sha256: str, current_attention_sha256: str,
                         current_scorer_sha256: str) -> dict:
    if previous_sha256 != expected_previous_sha256 or current_sha256 != current_sha256.lower():
        raise ValueError("Parity probe hashes do not match the launch evidence")
    if current.get("attention_source_sha256") != current_attention_sha256:
        raise ValueError("Current parity probe does not cover the submitted attention source")
    if current.get("loss_scorer_source_sha256") != current_scorer_sha256:
        raise ValueError("Current parity probe does not cover the submitted loss scorer")
    shared = ("status", "acceptance", "backend", "gpu", "torch", "attention_source_sha256",
              "cases_sha256", "policy_sha256")
    if (previous.get("status") != "passed" or current.get("status") != "passed"
            or previous.get("acceptance") != "trl_loss_forward"
            or any(previous.get(key) != current.get(key) for key in shared[1:])):
        raise ValueError("The old and fresh probes do not cover the same passing L40S parity cases")
    labels = {"new_short_reject", "new_long_reject", "new_mid_reject",
              "new_accepted_control", "fresh_unforced_decode"}
    for probe in (previous, current):
        cases = probe.get("cases", [])
        if {case.get("label") for case in cases} != labels:
            raise ValueError("Parity probe case set is incomplete")
        if any(case.get("rollout_vs_trl", {}).get("mae", 1) > .03
               or case.get("rollout_vs_trl", {}).get("max_error", 1) > .22 for case in cases):
            raise ValueError("Parity probe exceeds the fixed MAE or maximum-error threshold")
        if probe.get("no_grad_replay_vs_loss_forward", {}).get("max_error", 1) > 1e-4:
            raise ValueError("Replay and actual GRPO loss forward do not match")
    return {"schema_version": 1, "status": "passed",
            "pilot_proof_sha256": pilot_sha256,
            "prior_parity_proof_sha256": previous_sha256,
            "fresh_parity_proof_sha256": current_sha256,
            "attention_source_sha256": current_attention_sha256,
            "loss_scorer_source_sha256": current_scorer_sha256,
            "cases_sha256": current["cases_sha256"],
            "same_l40s_policy_and_cases": True,
            "thresholds_unchanged": {"mae": .03, "max_error": .22,
                                     "replay_vs_loss_forward_max_error": 1e-4}}
