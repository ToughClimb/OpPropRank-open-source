from __future__ import annotations

import numpy as np

from scripts.audit_r085_postfailure import _decision_audit, _robust_regret_rows


def test_decision_audit_separates_strict_and_tolerance_changes() -> None:
    summary, transitions, top_changes = _decision_audit(
        population="instancewise",
        cell_id="burgers:fno:r1",
        input_ids=("a", "b"),
        candidate_ids=("c0", "c1"),
        coarse=np.asarray([[0.0, 2.0e-6], [0.0, 0.8e-6]]),
        fine=np.asarray([[0.0, 0.5e-6], [0.0, 1.2e-6]]),
        tolerance=1.0e-6,
    )
    assert summary["pair_total"] == 2
    assert summary["strict_pair_sign_changes"] == 0
    assert summary["tolerance_label_transitions"] == 2
    assert summary["input_top1_changes"] == 0
    assert len(transitions) == 2
    assert top_changes == []


def test_decision_audit_detects_top1_and_certificate_failure() -> None:
    summary, transitions, top_changes = _decision_audit(
        population="deployment",
        cell_id="reaction_diffusion:cno:r1",
        input_ids=("a",),
        candidate_ids=("c0", "c1"),
        coarse=np.asarray([[0.0, 1.0e-7]]),
        fine=np.asarray([[2.0e-7, 0.0]]),
        tolerance=0.0,
    )
    assert summary["strict_pair_sign_changes"] == 1
    assert summary["pair_interval_certificate_coverage"] == 0.0
    assert summary["pair_interval_certified_errors"] == 0
    assert summary["input_top1_changes"] == 1
    assert len(transitions) == 1
    assert len(top_changes) == 1


def test_robust_regret_reports_catastrophic_worst_candidate_sensitivity() -> None:
    route = {
        "cell_id": "reaction_diffusion:cno:r1",
        "audit_panel": "p0",
        "audit_budget": 144,
        "selector": "propagated_physics",
        "selected_checkpoint": "c2",
    }
    rows = _robust_regret_rows(
        [route],
        {"reaction_diffusion:cno:r1": np.asarray([0.0, 0.1, 0.2, 100.0, 0.3, 0.4, 0.5, 0.6])},
        {"reaction_diffusion:cno:r1": tuple(f"c{i}" for i in range(8))},
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["oracle_rank"] == 3
    assert row["span_normalized_regret"] < 0.01
    assert row["trimmed_span_normalized_regret"] > 0.3

