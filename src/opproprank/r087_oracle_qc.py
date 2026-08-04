"""Rank-aware coarse/fine oracle quality control for R087.

The module contains no selector logic and cannot access OOD inputs or models.
It only audits two already-computed loss matrices.  This separation makes the
numerical oracle gate independently testable before the fresh truth reveal.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def tolerance_labels(values: np.ndarray, tolerance: float) -> np.ndarray:
    """Return -1/0/+1 labels with a closed absolute tie interval."""

    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tie tolerance must be finite and non-negative")
    return np.where(values > tolerance, 1, np.where(values < -tolerance, -1, 0))


def _lexicographic_argmin(
    values: np.ndarray,
    candidate_ids: Sequence[str],
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    identifiers = tuple(str(value) for value in candidate_ids)
    if values.ndim != 2 or values.shape[1] != len(identifiers):
        raise ValueError("loss matrix and candidate IDs are misaligned")
    id_rank = np.argsort(np.argsort(np.asarray(identifiers), kind="stable"))
    order = np.lexsort((np.broadcast_to(id_rank, values.shape), values), axis=1)
    return order[:, 0]


def audit_loss_refinement(
    *,
    coarse: np.ndarray,
    fine: np.ndarray,
    candidate_ids: Sequence[str],
    input_ids: Sequence[str],
    tie_tolerance: float,
    hybrid_absolute_tolerance: float,
    hybrid_relative_tolerance: float,
) -> dict[str, Any]:
    """Audit candidate losses, pair decisions and top-1 decisions.

    For candidate ``i`` let ``b_i = |L_{i,H}-L_{i,h}|``.  The coarse pair gap
    ``G_h=L_{j,h}-L_{i,h}`` differs from the fine gap by at most ``b_i+b_j``.
    A strict sign is therefore certified whenever ``|G_h| > b_i+b_j``.
    Tolerance labels are certified only when the complete interval lies in one
    of the three tolerance regions; all other cases abstain.
    """

    coarse = np.asarray(coarse, dtype=np.float64)
    fine = np.asarray(fine, dtype=np.float64)
    identifiers = tuple(str(value) for value in candidate_ids)
    inputs = tuple(str(value) for value in input_ids)
    if coarse.shape != fine.shape or coarse.ndim != 2:
        raise ValueError("coarse/fine losses must be aligned rank-two arrays")
    if coarse.shape != (len(inputs), len(identifiers)):
        raise ValueError("loss rows/columns do not match IDs")
    if len(identifiers) < 2 or len(set(identifiers)) != len(identifiers):
        raise ValueError("candidate IDs must be unique")
    if not np.all(np.isfinite(coarse)) or not np.all(np.isfinite(fine)):
        raise ValueError("oracle losses must be finite")
    if (
        not np.isfinite(hybrid_absolute_tolerance)
        or hybrid_absolute_tolerance < 0.0
        or not np.isfinite(hybrid_relative_tolerance)
        or hybrid_relative_tolerance < 0.0
    ):
        raise ValueError("hybrid tolerances must be finite and non-negative")

    difference = np.abs(fine - coarse)
    scale = np.maximum(1.0, np.maximum(np.abs(coarse), np.abs(fine)))
    allowed = hybrid_absolute_tolerance + hybrid_relative_tolerance * scale
    hybrid_pass = difference <= allowed

    left, right = np.triu_indices(len(identifiers), k=1)
    coarse_gap = coarse[:, right] - coarse[:, left]
    fine_gap = fine[:, right] - fine[:, left]
    radius = difference[:, left] + difference[:, right]
    lower = coarse_gap - radius
    upper = coarse_gap + radius
    coarse_strict = np.sign(coarse_gap).astype(np.int8)
    fine_strict = np.sign(fine_gap).astype(np.int8)
    strict_certificate = (lower > 0.0) | (upper < 0.0)
    strict_certified_error = strict_certificate & (coarse_strict != fine_strict)
    coarse_tolerant = tolerance_labels(coarse_gap, tie_tolerance).astype(np.int8)
    fine_tolerant = tolerance_labels(fine_gap, tie_tolerance).astype(np.int8)
    tolerance_certificate_label = np.full(coarse_gap.shape, 2, dtype=np.int8)
    tolerance_certificate_label[lower > tie_tolerance] = 1
    tolerance_certificate_label[upper < -tie_tolerance] = -1
    tolerance_certificate_label[
        (lower >= -tie_tolerance) & (upper <= tie_tolerance)
    ] = 0
    tolerance_certificate = tolerance_certificate_label != 2
    tolerance_certified_error = tolerance_certificate & (
        tolerance_certificate_label != fine_tolerant
    )

    coarse_best = _lexicographic_argmin(coarse, identifiers)
    fine_best = _lexicographic_argmin(fine, identifiers)
    top1_certificate = np.ones(len(inputs), dtype=bool)
    for candidate_index in range(len(identifiers)):
        competing = candidate_index != coarse_best
        gap = coarse[np.arange(len(inputs)), candidate_index] - coarse[
            np.arange(len(inputs)), coarse_best
        ]
        gap_radius = difference[np.arange(len(inputs)), candidate_index] + difference[
            np.arange(len(inputs)), coarse_best
        ]
        top1_certificate &= (~competing) | (gap > gap_radius)
    top1_change = coarse_best != fine_best
    top1_certified_error = top1_certificate & top1_change

    normalized = difference / scale
    summary = {
        "input_count": len(inputs),
        "candidate_count": len(identifiers),
        "candidate_loss_count": int(difference.size),
        "hybrid_violation_count": int(np.count_nonzero(~hybrid_pass)),
        "maximum_absolute_loss_refinement": float(np.max(difference)),
        "maximum_normalized_loss_refinement": float(np.max(normalized)),
        "pair_count": int(coarse_gap.size),
        "strict_pair_sign_change_count": int(
            np.count_nonzero(coarse_strict != fine_strict)
        ),
        "strict_pair_certificate_count": int(np.count_nonzero(strict_certificate)),
        "strict_pair_certificate_coverage": float(np.mean(strict_certificate)),
        "strict_pair_certified_error_count": int(
            np.count_nonzero(strict_certified_error)
        ),
        "tolerance_transition_count": int(
            np.count_nonzero(coarse_tolerant != fine_tolerant)
        ),
        "tolerance_transition_rate": float(
            np.mean(coarse_tolerant != fine_tolerant)
        ),
        "tolerance_certificate_count": int(
            np.count_nonzero(tolerance_certificate)
        ),
        "tolerance_certificate_coverage": float(np.mean(tolerance_certificate)),
        "tolerance_certified_error_count": int(
            np.count_nonzero(tolerance_certified_error)
        ),
        "top1_change_count": int(np.count_nonzero(top1_change)),
        "top1_certificate_count": int(np.count_nonzero(top1_certificate)),
        "top1_certificate_coverage": float(np.mean(top1_certificate)),
        "top1_certified_error_count": int(np.count_nonzero(top1_certified_error)),
    }
    return {
        "summary": summary,
        "candidate": {
            "absolute_difference": difference,
            "normalized_difference": normalized,
            "hybrid_allowed": allowed,
            "hybrid_pass": hybrid_pass,
        },
        "pair": {
            "left_index": left,
            "right_index": right,
            "coarse_gap": coarse_gap,
            "fine_gap": fine_gap,
            "radius": radius,
            "interval_lower": lower,
            "interval_upper": upper,
            "coarse_strict_label": coarse_strict,
            "fine_strict_label": fine_strict,
            "strict_certificate": strict_certificate,
            "strict_certified_error": strict_certified_error,
            "coarse_tolerance_label": coarse_tolerant,
            "fine_tolerance_label": fine_tolerant,
            "tolerance_certificate_label": tolerance_certificate_label,
            "tolerance_certificate": tolerance_certificate,
            "tolerance_certified_error": tolerance_certified_error,
        },
        "top1": {
            "coarse_best_index": coarse_best,
            "fine_best_index": fine_best,
            "certificate": top1_certificate,
            "change": top1_change,
            "certified_error": top1_certified_error,
        },
    }


def aggregate_qc_summaries(
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate exact counts without averaging cell percentages."""

    summaries = tuple(summaries)
    if not summaries:
        raise ValueError("at least one oracle-QC summary is required")
    sum_keys = (
        "input_count",
        "candidate_loss_count",
        "hybrid_violation_count",
        "pair_count",
        "strict_pair_sign_change_count",
        "strict_pair_certificate_count",
        "strict_pair_certified_error_count",
        "tolerance_transition_count",
        "tolerance_certificate_count",
        "tolerance_certified_error_count",
        "top1_change_count",
        "top1_certificate_count",
        "top1_certified_error_count",
    )
    result = {key: int(sum(int(value[key]) for value in summaries)) for key in sum_keys}
    result.update(
        {
            "maximum_absolute_loss_refinement": max(
                float(value["maximum_absolute_loss_refinement"]) for value in summaries
            ),
            "maximum_normalized_loss_refinement": max(
                float(value["maximum_normalized_loss_refinement"])
                for value in summaries
            ),
            "strict_pair_certificate_coverage": (
                result["strict_pair_certificate_count"] / result["pair_count"]
            ),
            "tolerance_transition_rate": (
                result["tolerance_transition_count"] / result["pair_count"]
            ),
            "tolerance_certificate_coverage": (
                result["tolerance_certificate_count"] / result["pair_count"]
            ),
            "top1_certificate_coverage": (
                result["top1_certificate_count"] / result["input_count"]
            ),
        }
    )
    return result


def formal_qc_checks(
    *,
    observation: Mapping[str, Any],
    deployment_mean: Mapping[str, Any],
    config: Mapping[str, Any],
    selected_replay_maximum: float,
    selected_replay_tolerance: float,
) -> dict[str, bool]:
    """Evaluate the frozen hard gates without conflating reports and gates."""

    certified_hard = bool(config.get("require_zero_certified_decision_errors", True))
    return {
        "candidate_hybrid_loss_gate": (
            int(observation["hybrid_violation_count"]) == 0
            if config.get("candidate_hybrid_gate_role", "hard") == "hard"
            else True
        ),
        "deployment_mean_hybrid_loss_gate": (
            int(deployment_mean["hybrid_violation_count"]) == 0
            if config.get("require_zero_deployment_mean_hybrid_violations", False)
            else True
        ),
        "strict_pair_sign_stability": (
            int(observation["strict_pair_sign_change_count"]) == 0
            if config["require_zero_strict_pair_sign_changes"]
            else True
        ),
        "tolerance_transition_rate": float(observation["tolerance_transition_rate"])
        <= float(config["maximum_tolerance_transition_rate"]),
        "input_top1_stability": (
            int(observation["top1_change_count"]) == 0
            if config["require_zero_input_top1_changes"]
            else True
        ),
        "deployment_mean_top1_stability": (
            int(deployment_mean["top1_change_count"]) == 0
            if config["require_zero_deployment_mean_top1_changes"]
            else True
        ),
        "strict_interval_integrity": (
            int(observation["strict_pair_certified_error_count"]) == 0
            if certified_hard
            else True
        ),
        "tolerance_interval_integrity": (
            int(observation["tolerance_certified_error_count"]) == 0
            if certified_hard
            else True
        ),
        "top1_interval_integrity": (
            int(observation["top1_certified_error_count"]) == 0
            if certified_hard
            else True
        ),
        "selected_checkpoint_replay": float(selected_replay_maximum)
        <= float(selected_replay_tolerance),
    }


__all__ = [
    "aggregate_qc_summaries",
    "audit_loss_refinement",
    "formal_qc_checks",
    "tolerance_labels",
]
