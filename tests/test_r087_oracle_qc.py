from __future__ import annotations

import numpy as np

from opproprank.r087_oracle_qc import (
    aggregate_qc_summaries,
    audit_loss_refinement,
    formal_qc_checks,
)


def test_rank_intervals_certify_strict_and_top1_decisions() -> None:
    coarse = np.asarray([[0.0, 1.0, 3.0], [2.0, 0.0, 4.0]])
    fine = np.asarray([[0.01, 0.99, 3.02], [2.01, 0.01, 3.98]])
    result = audit_loss_refinement(
        coarse=coarse,
        fine=fine,
        candidate_ids=("a", "b", "c"),
        input_ids=("i0", "i1"),
        tie_tolerance=0.05,
        hybrid_absolute_tolerance=0.0,
        hybrid_relative_tolerance=0.03,
    )
    summary = result["summary"]
    assert summary["hybrid_violation_count"] == 0
    assert summary["strict_pair_sign_change_count"] == 0
    assert summary["strict_pair_certificate_coverage"] == 1.0
    assert summary["strict_pair_certified_error_count"] == 0
    assert summary["top1_change_count"] == 0
    assert summary["top1_certificate_coverage"] == 1.0
    assert summary["top1_certified_error_count"] == 0


def test_near_tie_abstains_and_detects_truth_label_transition() -> None:
    coarse = np.asarray([[0.0, 0.04, 2.0]])
    fine = np.asarray([[0.04, 0.0, 2.0]])
    result = audit_loss_refinement(
        coarse=coarse,
        fine=fine,
        candidate_ids=("a", "b", "c"),
        input_ids=("i0",),
        tie_tolerance=0.05,
        hybrid_absolute_tolerance=0.05,
        hybrid_relative_tolerance=0.0,
    )
    pair = result["pair"]
    # a/b remains a tolerance tie, but its strict sign reverses and cannot be
    # certified because the perturbation interval crosses zero.
    assert pair["coarse_strict_label"][0, 0] == 1
    assert pair["fine_strict_label"][0, 0] == -1
    assert not pair["strict_certificate"][0, 0]
    assert pair["coarse_tolerance_label"][0, 0] == 0
    assert pair["fine_tolerance_label"][0, 0] == 0
    assert not pair["tolerance_certificate"][0, 0]
    assert result["summary"]["top1_change_count"] == 1
    assert result["summary"]["top1_certificate_count"] == 0


def test_hybrid_gate_is_scale_covariant_and_aggregate_uses_counts() -> None:
    result = audit_loss_refinement(
        coarse=np.asarray([[1.0e4, 2.0e4]]),
        fine=np.asarray([[1.0e4 + 0.02, 2.0e4 - 0.03]]),
        candidate_ids=("a", "b"),
        input_ids=("i0",),
        tie_tolerance=1.0e-6,
        hybrid_absolute_tolerance=1.0e-8,
        hybrid_relative_tolerance=2.0e-6,
    )
    assert result["summary"]["hybrid_violation_count"] == 0
    pooled = aggregate_qc_summaries([result["summary"], result["summary"]])
    assert pooled["pair_count"] == 2
    assert pooled["input_count"] == 2
    assert pooled["strict_pair_certificate_coverage"] == 1.0


def test_r088_gate_reports_raw_loss_drift_but_hard_fails_certified_error() -> None:
    observation = {
        "hybrid_violation_count": 64,
        "strict_pair_sign_change_count": 3,
        "tolerance_transition_rate": 3 / 537600,
        "top1_change_count": 0,
        "strict_pair_certified_error_count": 0,
        "tolerance_certified_error_count": 0,
        "top1_certified_error_count": 0,
    }
    deployment_mean = {"hybrid_violation_count": 0, "top1_change_count": 0}
    config = {
        "candidate_hybrid_gate_role": "report_only",
        "require_zero_deployment_mean_hybrid_violations": True,
        "require_zero_strict_pair_sign_changes": False,
        "maximum_tolerance_transition_rate": 1.0e-4,
        "require_zero_input_top1_changes": True,
        "require_zero_deployment_mean_top1_changes": True,
        "require_zero_certified_decision_errors": True,
    }
    checks = formal_qc_checks(
        observation=observation,
        deployment_mean=deployment_mean,
        config=config,
        selected_replay_maximum=0.0,
        selected_replay_tolerance=1.0e-8,
    )
    assert all(checks.values())
    observation["strict_pair_certified_error_count"] = 1
    checks = formal_qc_checks(
        observation=observation,
        deployment_mean=deployment_mean,
        config=config,
        selected_replay_maximum=0.0,
        selected_replay_tolerance=1.0e-8,
    )
    assert checks["candidate_hybrid_loss_gate"]
    assert not checks["strict_interval_integrity"]
