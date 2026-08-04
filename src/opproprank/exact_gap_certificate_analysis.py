"""Truth-free exact cross-grid gap identity and certificate audit.

The audit consumes the frozen pretruth task vectors used by the formal C1/C2
study.  It verifies the exact pair-centered Hilbert identity, compares valid
remainder radii, and measures strict-sign and tolerance-label certificate
coverage.  No oracle truth is loaded or required.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]
CERTIFICATE_NUMERIC_FACTOR = 1024.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table {path.name}")
    fields: list[str] = []
    observed: set[str] = set()
    for row in rows:
        for field in row:
            if field not in observed:
                observed.add(field)
                fields.append(field)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(
            value,
            stream,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")


def _as_bool(value: Any) -> bool:
    if value is True or value == "True":
        return True
    if value is False or value == "False":
        return False
    raise ValueError(f"not a Boolean value: {value!r}")


def _weighted_inner(
    left: FloatArray,
    right: FloatArray,
    weights: FloatArray,
) -> float:
    return float(np.sum(weights * left * right))


def _weighted_norm(value: FloatArray, weights: FloatArray) -> float:
    return math.sqrt(max(0.0, _weighted_inner(value, value, weights)))


def _label(value: float, tolerance: float) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _strict_sign(value: float, tolerance: float) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / max(abs(denominator), np.finfo(np.float64).tiny)


def _finite_quantiles(
    values: Iterable[float],
    probabilities: Sequence[float],
) -> list[float]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return [0.0] * len(probabilities)
    return [
        float(value)
        for value in np.quantile(array, probabilities, method="linear")
    ]


def _tolerance_certificate(
    center: float,
    radius: float,
    label_tolerance: float,
    numeric_tolerance: float,
) -> int | None:
    safe_radius = radius + numeric_tolerance
    lower = center - safe_radius
    upper = center + safe_radius
    if lower > label_tolerance:
        return 1
    if upper < -label_tolerance:
        return -1
    if lower >= -label_tolerance and upper <= label_tolerance:
        return 0
    return None


def compute_pair_geometry(
    *,
    q_h: ArrayLike,
    q_H: ArrayLike,
    y_i_h: ArrayLike,
    y_i_H: ArrayLike,
    y_j_h: ArrayLike,
    y_j_H: ArrayLike,
    weights: ArrayLike,
    label_tolerance: float,
) -> dict[str, Any]:
    """Compute the exact pair-centered identity and safe certificates."""

    q = np.asarray(q_h, dtype=np.float64)
    q_fine = np.asarray(q_H, dtype=np.float64)
    yi = np.asarray(y_i_h, dtype=np.float64)
    yi_fine = np.asarray(y_i_H, dtype=np.float64)
    yj = np.asarray(y_j_h, dtype=np.float64)
    yj_fine = np.asarray(y_j_H, dtype=np.float64)
    metric = np.asarray(weights, dtype=np.float64)
    if (
        q.ndim != 1
        or q_fine.shape != q.shape
        or yi.shape != q.shape
        or yi_fine.shape != q.shape
        or yj.shape != q.shape
        or yj_fine.shape != q.shape
        or metric.shape != q.shape
        or np.any(metric <= 0.0)
        or not all(
            np.all(np.isfinite(value))
            for value in (q, q_fine, yi, yi_fine, yj, yj_fine, metric)
        )
        or not math.isfinite(label_tolerance)
        or label_tolerance < 0.0
    ):
        raise ValueError("pair geometry arrays or tolerance are invalid")

    d_q = q_fine - q
    d_i = yi_fine - yi
    d_j = yj_fine - yj
    y_midpoint = 0.5 * (yi + yj)
    separation = yi - yj
    pair_center_error = q - y_midpoint
    candidate_common_drift = 0.5 * (d_i + d_j)
    differential_drift = d_i - d_j
    diagnostic_center_mismatch = d_q - candidate_common_drift

    score_i_h = _weighted_inner(q - yi, q - yi, metric)
    score_j_h = _weighted_inner(q - yj, q - yj, metric)
    score_i_H = _weighted_inner(q_fine - yi_fine, q_fine - yi_fine, metric)
    score_j_H = _weighted_inner(q_fine - yj_fine, q_fine - yj_fine, metric)
    gap_h_direct = score_j_h - score_i_h
    gap_H_direct = score_j_H - score_i_H
    gap_h_centered = 2.0 * _weighted_inner(
        pair_center_error,
        separation,
        metric,
    )
    delta_gap_first = 2.0 * (
        _weighted_inner(pair_center_error, differential_drift, metric)
        + _weighted_inner(diagnostic_center_mismatch, separation, metric)
    )
    remainder_exact = 2.0 * _weighted_inner(
        diagnostic_center_mismatch,
        differential_drift,
        metric,
    )
    gap_H_first = gap_h_centered + delta_gap_first
    gap_H_reconstructed = gap_H_first + remainder_exact

    norm_dq = _weighted_norm(d_q, metric)
    norm_di = _weighted_norm(d_i, metric)
    norm_dj = _weighted_norm(d_j, metric)
    norm_common = _weighted_norm(candidate_common_drift, metric)
    norm_delta = _weighted_norm(differential_drift, metric)
    norm_c = _weighted_norm(diagnostic_center_mismatch, metric)
    norm_separation = _weighted_norm(separation, metric)
    norm_pair_center = _weighted_norm(pair_center_error, metric)

    exact_radius = abs(remainder_exact)
    cauchy_radius = 2.0 * norm_c * norm_delta
    differential_radius = (
        2.0 * norm_dq * norm_delta + abs(norm_dj**2 - norm_di**2)
    )
    raw_norm_radius = (
        2.0 * norm_dq * (norm_di + norm_dj) + norm_di**2 + norm_dj**2
    )
    # This candidate-drift-only quantity is intentionally *not* a radius.
    # When d_q moves it omits 2 <d_q, d_i-d_j> and can be smaller than the
    # exact remainder.  It is retained solely as a regression negative
    # control for the historical invalid bound.
    omitted_dq_quadratic_quantity = norm_di**2 + norm_dj**2
    magnitude_scale = max(
        1.0,
        abs(gap_h_direct),
        abs(gap_H_direct),
        abs(gap_H_first),
        exact_radius,
        cauchy_radius,
        differential_radius,
        raw_norm_radius,
    )
    numeric_tolerance = (
        CERTIFICATE_NUMERIC_FACTOR
        * np.finfo(np.float64).eps
        * magnitude_scale
    )
    gap_h_identity_error = gap_h_centered - gap_h_direct
    gap_H_identity_error = gap_H_reconstructed - gap_H_direct

    coarse_sign = _strict_sign(gap_h_direct, numeric_tolerance)
    first_sign = _strict_sign(gap_H_first, numeric_tolerance)
    fine_sign = _strict_sign(gap_H_direct, numeric_tolerance)
    coarse_label = _label(gap_h_direct, label_tolerance)
    first_label = _label(gap_H_first, label_tolerance)
    fine_label = _label(gap_H_direct, label_tolerance)

    result: dict[str, Any] = {
        "gap_h_direct": gap_h_direct,
        "gap_h_centered": gap_h_centered,
        "gap_h_identity_error": gap_h_identity_error,
        "gap_H_direct": gap_H_direct,
        "delta_gap_first": delta_gap_first,
        "gap_H_first": gap_H_first,
        "remainder_exact": remainder_exact,
        "gap_H_reconstructed": gap_H_reconstructed,
        "gap_H_identity_error": gap_H_identity_error,
        "numeric_tolerance": numeric_tolerance,
        "pair_separation_norm": norm_separation,
        "pair_center_error_norm": norm_pair_center,
        "diagnostic_drift_norm": norm_dq,
        "candidate_i_drift_norm": norm_di,
        "candidate_j_drift_norm": norm_dj,
        "candidate_common_drift_norm": norm_common,
        "candidate_differential_drift_norm": norm_delta,
        "diagnostic_center_mismatch_norm": norm_c,
        "remainder_exact_radius": exact_radius,
        "remainder_cauchy_radius": cauchy_radius,
        "remainder_differential_radius": differential_radius,
        "remainder_raw_norm_radius": raw_norm_radius,
        "omitted_dq_quadratic_negative_control": (
            omitted_dq_quadratic_quantity
        ),
        "signed_remainder_ratio": _safe_ratio(
            remainder_exact,
            gap_H_first,
        ),
        "absolute_remainder_ratio": _safe_ratio(
            exact_radius,
            gap_H_first,
        ),
        "remainder_cauchy_cosine": (
            exact_radius / cauchy_radius if cauchy_radius > 0.0 else 0.0
        ),
        "coarse_strict_sign": coarse_sign,
        "first_order_strict_sign": first_sign,
        "fine_diagnostic_strict_sign": fine_sign,
        "coarse_tolerance_label": coarse_label,
        "first_order_tolerance_label": first_label,
        "fine_tolerance_label": fine_label,
        "observed_first_order_same_strict_sign": (
            first_sign != 0 and first_sign == fine_sign
        ),
        "one_sided_exact_same_sign_condition": (
            bool(gap_H_first * gap_H_reconstructed > numeric_tolerance**2)
        ),
        "observed_strict_flip": (
            coarse_sign != 0 and fine_sign != 0 and coarse_sign != fine_sign
        ),
        "observed_tolerance_flip": coarse_label != fine_label,
        "first_order_predicts_strict_flip": (
            coarse_sign != 0 and first_sign != 0 and coarse_sign != first_sign
        ),
        "first_order_predicts_tolerance_flip": coarse_label != first_label,
    }
    for name, radius in (
        ("exact", exact_radius),
        ("cauchy", cauchy_radius),
        ("differential", differential_radius),
        ("raw_norm", raw_norm_radius),
    ):
        sign_certified = bool(
            abs(gap_H_first) > radius + numeric_tolerance
            and first_sign != 0
        )
        tolerance_prediction = _tolerance_certificate(
            gap_H_first,
            radius,
            label_tolerance,
            numeric_tolerance,
        )
        result[f"{name}_sign_certified"] = sign_certified
        result[f"{name}_bound_violation"] = bool(
            exact_radius > radius + numeric_tolerance
        )
        result[f"{name}_sign_certificate_error"] = (
            sign_certified and first_sign != fine_sign
        )
        result[f"{name}_tolerance_certified_label"] = (
            "ABSTAIN" if tolerance_prediction is None else tolerance_prediction
        )
        result[f"{name}_tolerance_certified"] = tolerance_prediction is not None
        result[f"{name}_tolerance_certificate_error"] = (
            tolerance_prediction is not None
            and tolerance_prediction != fine_label
        )
    result["omitted_dq_counterexample"] = bool(
        exact_radius > omitted_dq_quadratic_quantity + numeric_tolerance
    )
    result["one_sided_exact_condition_mismatch"] = bool(
        first_sign != 0
        and fine_sign != 0
        and bool(result["one_sided_exact_same_sign_condition"])
        != bool(result["observed_first_order_same_strict_sign"])
    )
    return result


def audit_omitted_dq_negative_control(
    formal_directory: Path,
) -> dict[str, int]:
    """Recheck every formal re-inference pair against the invalid shortcut.

    This is a compact regression audit, not a certificate.  It deliberately
    evaluates the historical quantity ``||d_i||^2 + ||d_j||^2`` only to prove
    that omitting ``d_q`` fails on the frozen formal population.
    """

    pair_count = 0
    counterexample_count = 0
    left_indices = np.asarray(
        [left for left in range(8) for _ in range(left + 1, 8)],
        dtype=np.int64,
    )
    right_indices = np.asarray(
        [right for left in range(8) for right in range(left + 1, 8)],
        dtype=np.int64,
    )
    for pde in ("burgers", "reaction_diffusion"):
        archive_path = (
            formal_directory
            / "pretruth"
            / f"{pde}_diagnostic_transitions.npz"
        )
        with np.load(archive_path, allow_pickle=False) as archive:
            scenarios = np.asarray(archive["scenario"]).astype(str)
            for index in np.flatnonzero(
                scenarios == "checkpoint_reinference"
            ):
                q_h = np.asarray(
                    archive["diagnostic_task_estimate_h"][index],
                    dtype=np.float64,
                )
                q_H = np.asarray(
                    archive["diagnostic_task_estimate_H"][index],
                    dtype=np.float64,
                )
                candidates_h = np.asarray(
                    archive["candidate_task_outputs_h"][index],
                    dtype=np.float64,
                )
                candidates_H = np.asarray(
                    archive["candidate_task_outputs_H"][index],
                    dtype=np.float64,
                )
                weights = np.asarray(
                    archive["quadrature_weights"][index],
                    dtype=np.float64,
                )
                d_q = q_H - q_h
                candidate_drift = candidates_H - candidates_h
                d_i = candidate_drift[left_indices]
                d_j = candidate_drift[right_indices]
                delta = d_i - d_j
                center = d_q[None, :] - 0.5 * (d_i + d_j)
                exact = np.abs(
                    2.0
                    * np.einsum(
                        "pd,d,pd->p",
                        center,
                        weights,
                        delta,
                        optimize=True,
                    )
                )
                norm_di_squared = np.einsum(
                    "nd,d,nd->n",
                    candidate_drift,
                    weights,
                    candidate_drift,
                    optimize=True,
                )
                omitted = (
                    norm_di_squared[left_indices]
                    + norm_di_squared[right_indices]
                )

                score_h = np.einsum(
                    "nd,d,nd->n",
                    q_h[None, :] - candidates_h,
                    weights,
                    q_h[None, :] - candidates_h,
                    optimize=True,
                )
                score_H = np.einsum(
                    "nd,d,nd->n",
                    q_H[None, :] - candidates_H,
                    weights,
                    q_H[None, :] - candidates_H,
                    optimize=True,
                )
                gap_h = score_h[right_indices] - score_h[left_indices]
                gap_H = score_H[right_indices] - score_H[left_indices]
                gap_first = gap_H - (
                    2.0
                    * np.einsum(
                        "pd,d,pd->p",
                        center,
                        weights,
                        delta,
                        optimize=True,
                    )
                )
                norm_dq = _weighted_norm(d_q, weights)
                norm_di = np.sqrt(np.maximum(norm_di_squared, 0.0))
                norm_delta = np.sqrt(
                    np.maximum(
                        np.einsum(
                            "pd,d,pd->p",
                            delta,
                            weights,
                            delta,
                            optimize=True,
                        ),
                        0.0,
                    )
                )
                norm_center = np.sqrt(
                    np.maximum(
                        np.einsum(
                            "pd,d,pd->p",
                            center,
                            weights,
                            center,
                            optimize=True,
                        ),
                        0.0,
                    )
                )
                cauchy = 2.0 * norm_center * norm_delta
                differential = (
                    2.0 * norm_dq * norm_delta
                    + np.abs(
                        norm_di_squared[right_indices]
                        - norm_di_squared[left_indices]
                    )
                )
                raw = (
                    2.0
                    * norm_dq
                    * (
                        norm_di[left_indices]
                        + norm_di[right_indices]
                    )
                    + omitted
                )
                scale = np.maximum.reduce(
                    (
                        np.ones_like(exact),
                        np.abs(gap_h),
                        np.abs(gap_H),
                        np.abs(gap_first),
                        exact,
                        cauchy,
                        differential,
                        raw,
                    )
                )
                tolerance = (
                    CERTIFICATE_NUMERIC_FACTOR
                    * np.finfo(np.float64).eps
                    * scale
                )
                pair_count += exact.size
                counterexample_count += int(
                    np.count_nonzero(exact > omitted + tolerance)
                )
    return {
        "pair_count": pair_count,
        "omitted_dq_counterexample_count": counterexample_count,
    }


def _legacy_lookup(formal_directory: Path) -> dict[tuple[str, str, str, str], dict[str, str]]:
    result: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in _read_csv(formal_directory / "reinference_drift.csv"):
        key = (
            str(row["pde"]),
            str(row["input_id"]),
            str(row["cell_id"]),
            str(row["pair_id"]),
        )
        if key in result:
            raise RuntimeError(f"duplicate legacy pair key {key}")
        result[key] = row
    return result


def _summarize_rows(
    *,
    scope: str,
    group_id: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    pair_count = len(rows)
    if pair_count == 0:
        raise ValueError("cannot summarize an empty group")
    fine_nonzero = sum(int(row["fine_diagnostic_strict_sign"]) != 0 for row in rows)
    first_nonzero = sum(int(row["first_order_strict_sign"]) != 0 for row in rows)
    result: dict[str, Any] = {
        "scope": scope,
        "group_id": group_id,
        "pair_count": pair_count,
        "input_count": len({str(row["input_id"]) for row in rows}),
        "observed_strict_flip_count": sum(
            bool(row["observed_strict_flip"]) for row in rows
        ),
        "observed_tolerance_flip_count": sum(
            bool(row["observed_tolerance_flip"]) for row in rows
        ),
        "first_order_strict_sign_accuracy": (
            sum(bool(row["observed_first_order_same_strict_sign"]) for row in rows)
            / max(first_nonzero, fine_nonzero, 1)
        ),
        "first_order_tolerance_accuracy": (
            sum(
                int(row["first_order_tolerance_label"])
                == int(row["fine_tolerance_label"])
                for row in rows
            )
            / pair_count
        ),
        "maximum_gap_h_identity_error": max(
            abs(float(row["gap_h_identity_error"])) for row in rows
        ),
        "maximum_gap_H_identity_error": max(
            abs(float(row["gap_H_identity_error"])) for row in rows
        ),
        "maximum_legacy_first_order_difference": max(
            abs(float(row["legacy_first_order_difference"])) for row in rows
        ),
        "maximum_legacy_remainder_difference": max(
            abs(float(row["legacy_remainder_difference"])) for row in rows
        ),
        "maximum_legacy_gap_h_difference": max(
            abs(float(row["legacy_gap_h_difference"])) for row in rows
        ),
        "maximum_legacy_gap_H_difference": max(
            abs(float(row["legacy_gap_H_difference"])) for row in rows
        ),
        "legacy_label_mismatch_count": sum(
            bool(row["legacy_label_mismatch"]) for row in rows
        ),
        "one_sided_exact_same_sign_count": sum(
            bool(row["one_sided_exact_same_sign_condition"]) for row in rows
        ),
        "one_sided_exact_condition_mismatch_count": sum(
            bool(row["one_sided_exact_condition_mismatch"]) for row in rows
        ),
        "omitted_dq_counterexample_count": sum(
            bool(row["omitted_dq_counterexample"]) for row in rows
        ),
    }
    for name in ("exact", "cauchy", "differential", "raw_norm"):
        sign_count = sum(bool(row[f"{name}_sign_certified"]) for row in rows)
        tolerance_count = sum(
            bool(row[f"{name}_tolerance_certified"]) for row in rows
        )
        result[f"{name}_sign_certificate_count"] = sign_count
        result[f"{name}_sign_certificate_coverage"] = sign_count / pair_count
        result[f"{name}_sign_abstention_rate"] = 1.0 - sign_count / pair_count
        result[f"{name}_sign_certificate_error_count"] = sum(
            bool(row[f"{name}_sign_certificate_error"]) for row in rows
        )
        result[f"{name}_bound_violation_count"] = sum(
            bool(row[f"{name}_bound_violation"]) for row in rows
        )
        result[f"{name}_tolerance_certificate_count"] = tolerance_count
        result[f"{name}_tolerance_certificate_coverage"] = (
            tolerance_count / pair_count
        )
        result[f"{name}_tolerance_abstention_rate"] = (
            1.0 - tolerance_count / pair_count
        )
        result[f"{name}_tolerance_certificate_error_count"] = sum(
            bool(row[f"{name}_tolerance_certificate_error"]) for row in rows
        )
    ratio_quantiles = _finite_quantiles(
        (float(row["absolute_remainder_ratio"]) for row in rows),
        (0.50, 0.90, 0.95, 0.99),
    )
    cosine_quantiles = _finite_quantiles(
        (float(row["remainder_cauchy_cosine"]) for row in rows),
        (0.10, 0.50, 0.90, 0.99),
    )
    result.update(
        {
            "absolute_remainder_ratio_p50": ratio_quantiles[0],
            "absolute_remainder_ratio_p90": ratio_quantiles[1],
            "absolute_remainder_ratio_p95": ratio_quantiles[2],
            "absolute_remainder_ratio_p99": ratio_quantiles[3],
            "cauchy_cosine_p10": cosine_quantiles[0],
            "cauchy_cosine_p50": cosine_quantiles[1],
            "cauchy_cosine_p90": cosine_quantiles[2],
            "cauchy_cosine_p99": cosine_quantiles[3],
        }
    )
    for name in ("cauchy", "differential", "raw_norm"):
        slack = _finite_quantiles(
            (
                float(row[f"remainder_{name}_radius"])
                / float(row["remainder_exact_radius"])
                for row in rows
                if float(row["remainder_exact_radius"])
                > float(row["numeric_tolerance"])
            ),
            (0.50, 0.90, 0.95, 0.99),
        )
        result[f"{name}_to_exact_slack_p50"] = slack[0]
        result[f"{name}_to_exact_slack_p90"] = slack[1]
        result[f"{name}_to_exact_slack_p95"] = slack[2]
        result[f"{name}_to_exact_slack_p99"] = slack[3]
    return result


def _summarize_bundle_rows(
    *,
    scope: str,
    group_id: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot summarize empty bundle rows")
    result: dict[str, Any] = {
        "scope": scope,
        "group_id": group_id,
        "bundle_count": len(rows),
        "first_order_top1_correct_count": sum(
            bool(row["first_order_top1_correct"]) for row in rows
        ),
        "first_order_top1_accuracy": sum(
            bool(row["first_order_top1_correct"]) for row in rows
        )
        / len(rows),
    }
    for name in ("exact", "cauchy", "differential", "raw_norm"):
        certified = sum(bool(row[f"{name}_top1_certified"]) for row in rows)
        result[f"{name}_top1_certificate_count"] = certified
        result[f"{name}_top1_certificate_coverage"] = certified / len(rows)
        result[f"{name}_top1_abstention_rate"] = 1.0 - certified / len(rows)
        result[f"{name}_top1_certificate_error_count"] = sum(
            bool(row[f"{name}_top1_certificate_error"]) for row in rows
        )
    return result


def _select_exemplars(
    rows_by_cell: Mapping[str, Sequence[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    exemplars: list[dict[str, Any]] = []
    enrichment: list[dict[str, Any]] = []
    keep_fields = (
        "pde",
        "input_id",
        "input_stratum",
        "cell_id",
        "pair_id",
        "bundle_total_candidate_drift_norm",
        "diagnostic_drift_norm",
        "candidate_differential_drift_norm",
        "diagnostic_center_mismatch_norm",
        "remainder_exact",
        "remainder_exact_radius",
        "remainder_cauchy_radius",
        "remainder_cauchy_cosine",
        "gap_H_first",
        "absolute_remainder_ratio",
        "exact_sign_certified",
        "observed_first_order_same_strict_sign",
    )
    for cell_id, cell_rows in sorted(rows_by_cell.items()):
        drift = np.asarray(
            [float(row["bundle_total_candidate_drift_norm"]) for row in cell_rows],
            dtype=np.float64,
        )
        low, high = np.quantile(drift, (0.10, 0.90), method="linear")
        large = [
            row
            for row in cell_rows
            if float(row["bundle_total_candidate_drift_norm"]) >= high
        ]
        small = [
            row
            for row in cell_rows
            if float(row["bundle_total_candidate_drift_norm"]) <= low
        ]
        large_cancellation = [
            row
            for row in large
            if float(row["remainder_cauchy_cosine"]) <= 0.05
        ]
        small_abstain = [
            row for row in small if not bool(row["exact_sign_certified"])
        ]
        enrichment.append(
            {
                "cell_id": cell_id,
                "large_drift_threshold_p90": float(high),
                "small_drift_threshold_p10": float(low),
                "large_drift_pair_count": len(large),
                "large_drift_exact_sign_coverage": sum(
                    bool(row["exact_sign_certified"]) for row in large
                )
                / max(len(large), 1),
                "large_drift_cancellation_pair_count": len(large_cancellation),
                "large_drift_cancellation_fraction": len(large_cancellation)
                / max(len(large), 1),
                "small_drift_pair_count": len(small),
                "small_drift_exact_sign_abstain_count": len(small_abstain),
                "small_drift_exact_sign_abstain_fraction": len(small_abstain)
                / max(len(small), 1),
            }
        )
        for case_type, selected in (
            (
                "LARGE_DRIFT_ORTHOGONAL_REMAINDER",
                sorted(
                    large_cancellation,
                    key=lambda row: (
                        float(row["remainder_cauchy_cosine"]),
                        -float(row["bundle_total_candidate_drift_norm"]),
                    ),
                )[:5],
            ),
            (
                "SMALL_DRIFT_NEAR_TIE_ABSTAIN",
                sorted(
                    small_abstain,
                    key=lambda row: float(row["absolute_remainder_ratio"]),
                    reverse=True,
                )[:5],
            ),
        ):
            for row in selected:
                exemplars.append(
                    {
                        "case_type": case_type,
                        **{field: row[field] for field in keep_fields},
                    }
                )
    return exemplars, enrichment


def run_exact_gap_certificate_audit(
    *,
    repository_root: Path,
    formal_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Run the immutable truth-free exact-gap certificate audit."""

    if output_directory.exists():
        raise FileExistsError(output_directory)
    output_directory.mkdir(parents=True)
    legacy = _legacy_lookup(formal_directory)
    pair_rows: list[dict[str, Any]] = []
    bundle_rows: list[dict[str, Any]] = []
    fixed_summaries: list[dict[str, Any]] = []

    for pde in ("burgers", "reaction_diffusion"):
        archive_path = (
            formal_directory / "pretruth" / f"{pde}_diagnostic_transitions.npz"
        )
        with np.load(archive_path, allow_pickle=False) as archive:
            for index in range(len(archive["scenario"])):
                scenario = str(archive["scenario"][index])
                q_h = np.asarray(
                    archive["diagnostic_task_estimate_h"][index],
                    dtype=np.float64,
                )
                q_H = np.asarray(
                    archive["diagnostic_task_estimate_H"][index],
                    dtype=np.float64,
                )
                candidates_h = np.asarray(
                    archive["candidate_task_outputs_h"][index],
                    dtype=np.float64,
                )
                candidates_H = np.asarray(
                    archive["candidate_task_outputs_H"][index],
                    dtype=np.float64,
                )
                weights = np.asarray(
                    archive["quadrature_weights"][index],
                    dtype=np.float64,
                )
                candidate_ids = [
                    str(value) for value in archive["candidate_ids"][index]
                ]
                identity = {
                    "pde": pde,
                    "input_id": str(archive["input_id"][index]),
                    "input_stratum": str(archive["input_stratum"][index]),
                    "cell_id": str(archive["cell_id"][index]),
                    "scenario": scenario,
                    "coarse_resolution": int(archive["coarse_grid"][index]),
                    "fine_resolution": int(archive["fine_grid"][index]),
                }
                if scenario == "fixed_candidate":
                    maximum_candidate_drift = float(
                        np.max(np.abs(candidates_H - candidates_h))
                    )
                    maximum_remainder = 0.0
                    maximum_identity_error = 0.0
                    for left in range(8):
                        for right in range(left + 1, 8):
                            geometry = compute_pair_geometry(
                                q_h=q_h,
                                q_H=q_H,
                                y_i_h=candidates_h[left],
                                y_i_H=candidates_H[left],
                                y_j_h=candidates_h[right],
                                y_j_H=candidates_H[right],
                                weights=weights,
                                label_tolerance=0.0,
                            )
                            maximum_remainder = max(
                                maximum_remainder,
                                abs(float(geometry["remainder_exact"])),
                            )
                            maximum_identity_error = max(
                                maximum_identity_error,
                                abs(float(geometry["gap_H_identity_error"])),
                                abs(float(geometry["gap_h_identity_error"])),
                            )
                    fixed_summaries.append(
                        {
                            **identity,
                            "candidate_maximum_absolute_drift": (
                                maximum_candidate_drift
                            ),
                            "maximum_absolute_remainder": maximum_remainder,
                            "maximum_absolute_identity_error": (
                                maximum_identity_error
                            ),
                        }
                    )
                    continue
                if scenario != "checkpoint_reinference":
                    raise RuntimeError(f"unexpected scenario {scenario!r}")

                bundle_total_drift = math.sqrt(
                    sum(
                        _weighted_norm(
                            candidates_H[candidate] - candidates_h[candidate],
                            weights,
                        )
                        ** 2
                        for candidate in range(8)
                    )
                )
                bundle_pair_rows: list[dict[str, Any]] = []
                score_h = np.asarray(
                    [
                        _weighted_inner(q_h - value, q_h - value, weights)
                        for value in candidates_h
                    ],
                    dtype=np.float64,
                )
                score_H = np.asarray(
                    [
                        _weighted_inner(q_H - value, q_H - value, weights)
                        for value in candidates_H
                    ],
                    dtype=np.float64,
                )
                d_q = q_H - q_h
                score_first = np.asarray(
                    [
                        score_h[candidate]
                        + 2.0
                        * _weighted_inner(
                            q_h - candidates_h[candidate],
                            d_q
                            - (
                                candidates_H[candidate]
                                - candidates_h[candidate]
                            ),
                            weights,
                        )
                        for candidate in range(8)
                    ],
                    dtype=np.float64,
                )
                for left in range(8):
                    for right in range(left + 1, 8):
                        pair_id = f"{candidate_ids[left]}__{candidate_ids[right]}"
                        key = (
                            pde,
                            identity["input_id"],
                            identity["cell_id"],
                            pair_id,
                        )
                        legacy_row = legacy.pop(key)
                        tolerance = float(
                            legacy_row["diagnostic_label_tolerance_hH"]
                        )
                        geometry = compute_pair_geometry(
                            q_h=q_h,
                            q_H=q_H,
                            y_i_h=candidates_h[left],
                            y_i_H=candidates_H[left],
                            y_j_h=candidates_h[right],
                            y_j_H=candidates_H[right],
                            weights=weights,
                            label_tolerance=tolerance,
                        )
                        row = {
                            **identity,
                            "pair_id": pair_id,
                            "left_candidate": candidate_ids[left],
                            "right_candidate": candidate_ids[right],
                            "label_tolerance": tolerance,
                            "bundle_total_candidate_drift_norm": (
                                bundle_total_drift
                            ),
                            **geometry,
                            "legacy_first_order_difference": (
                                float(geometry["delta_gap_first"])
                                - float(legacy_row["first_order_gap_drift"])
                            ),
                            "legacy_remainder_difference": (
                                float(geometry["remainder_exact"])
                                - float(legacy_row["linearization_remainder"])
                            ),
                            "legacy_gap_h_difference": (
                                float(geometry["gap_h_direct"])
                                - float(legacy_row["gap_h"])
                            ),
                            "legacy_gap_H_difference": (
                                float(geometry["gap_H_direct"])
                                - float(legacy_row["gap_H"])
                            ),
                            "legacy_diagnostic_flip": _as_bool(
                                legacy_row["diagnostic_flip"]
                            ),
                        }
                        row["legacy_label_mismatch"] = (
                            int(row["coarse_tolerance_label"])
                            != int(legacy_row["diagnostic_label_h"])
                            or int(row["fine_tolerance_label"])
                            != int(legacy_row["diagnostic_label_H"])
                            or bool(row["observed_tolerance_flip"])
                            != bool(row["legacy_diagnostic_flip"])
                        )
                        pair_rows.append(row)
                        bundle_pair_rows.append(row)
                first_winner = int(np.argmin(score_first))
                fine_winner = int(np.argmin(score_H))
                bundle_record: dict[str, Any] = {
                    **identity,
                    "first_order_top1": candidate_ids[first_winner],
                    "fine_diagnostic_top1": candidate_ids[fine_winner],
                    "first_order_top1_correct": first_winner == fine_winner,
                }
                pair_lookup = {
                    (str(row["left_candidate"]), str(row["right_candidate"])): row
                    for row in bundle_pair_rows
                }
                for name in ("exact", "cauchy", "differential", "raw_norm"):
                    certified = True
                    for competitor in range(8):
                        if competitor == first_winner:
                            continue
                        left = min(first_winner, competitor)
                        right = max(first_winner, competitor)
                        pair = pair_lookup[
                            (candidate_ids[left], candidate_ids[right])
                        ]
                        predicted_gap = float(pair["gap_H_first"])
                        predicted_favors_winner = (
                            predicted_gap > 0.0
                            if first_winner == left
                            else predicted_gap < 0.0
                        )
                        certified = (
                            certified
                            and predicted_favors_winner
                            and bool(pair[f"{name}_sign_certified"])
                        )
                    bundle_record[f"{name}_top1_certified"] = certified
                    bundle_record[f"{name}_top1_certificate_error"] = (
                        certified and first_winner != fine_winner
                    )
                bundle_rows.append(bundle_record)
    if legacy:
        raise RuntimeError(f"{len(legacy)} legacy pair rows were not consumed")
    if len(pair_rows) != 53_760:
        raise RuntimeError(
            f"expected 53,760 reinference pairs, got {len(pair_rows)}"
        )

    rows_by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pair_rows:
        rows_by_cell[str(row["cell_id"])].append(row)
    cell_summaries = [
        _summarize_rows(scope="cell", group_id=cell_id, rows=rows)
        for cell_id, rows in sorted(rows_by_cell.items())
    ]
    bundles_by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in bundle_rows:
        bundles_by_cell[str(row["cell_id"])].append(row)
    bundle_cell_summaries = [
        _summarize_bundle_rows(
            scope="cell",
            group_id=cell_id,
            rows=rows,
        )
        for cell_id, rows in sorted(bundles_by_cell.items())
    ]
    regime_definitions = {
        "fno_all": lambda row: str(row["cell_id"]).split(":")[1] == "fno",
        "cno_all": lambda row: str(row["cell_id"]).split(":")[1] == "cno",
        "burgers_cno": lambda row: str(row["cell_id"]).startswith("burgers:cno"),
        "reaction_diffusion_cno": lambda row: str(row["cell_id"]).startswith(
            "reaction_diffusion:cno"
        ),
    }
    regime_summaries = [
        _summarize_rows(
            scope="regime",
            group_id=group_id,
            rows=[row for row in pair_rows if predicate(row)],
        )
        for group_id, predicate in regime_definitions.items()
    ]
    bundle_regime_summaries = [
        _summarize_bundle_rows(
            scope="regime",
            group_id=group_id,
            rows=[row for row in bundle_rows if predicate(row)],
        )
        for group_id, predicate in regime_definitions.items()
    ]
    exemplars, drift_enrichment = _select_exemplars(rows_by_cell)

    fixed_grouped: dict[tuple[str, str, int, int], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for row in fixed_summaries:
        fixed_grouped[
            (
                str(row["pde"]),
                str(row["cell_id"]),
                int(row["coarse_resolution"]),
                int(row["fine_resolution"]),
            )
        ].append(row)
    fixed_output = [
        {
            "pde": key[0],
            "cell_id": key[1],
            "coarse_resolution": key[2],
            "fine_resolution": key[3],
            "input_count": len(rows),
            "pair_count": 28 * len(rows),
            "maximum_candidate_absolute_drift": max(
                float(row["candidate_maximum_absolute_drift"]) for row in rows
            ),
            "maximum_absolute_remainder": max(
                float(row["maximum_absolute_remainder"]) for row in rows
            ),
            "maximum_absolute_identity_error": max(
                float(row["maximum_absolute_identity_error"]) for row in rows
            ),
        }
        for key, rows in sorted(fixed_grouped.items())
    ]

    _write_csv(output_directory / "pair_certificates.csv", pair_rows)
    _write_csv(output_directory / "bundle_top1_certificates.csv", bundle_rows)
    _write_csv(output_directory / "cell_certificate_summary.csv", cell_summaries)
    _write_csv(
        output_directory / "cell_top1_certificate_summary.csv",
        bundle_cell_summaries,
    )
    _write_csv(
        output_directory / "regime_certificate_summary.csv",
        regime_summaries,
    )
    _write_csv(
        output_directory / "regime_top1_certificate_summary.csv",
        bundle_regime_summaries,
    )
    _write_csv(
        output_directory / "fixed_candidate_identity_summary.csv",
        fixed_output,
    )
    _write_csv(output_directory / "drift_regime_enrichment.csv", drift_enrichment)
    _write_csv(output_directory / "certificate_exemplars.csv", exemplars)

    all_certificate_errors = sum(
        int(summary[f"{name}_{kind}_certificate_error_count"])
        for summary in cell_summaries
        for name in ("exact", "cauchy", "differential", "raw_norm")
        for kind in ("sign", "tolerance")
    )
    all_bound_violations = sum(
        int(summary[f"{name}_bound_violation_count"])
        for summary in cell_summaries
        for name in ("exact", "cauchy", "differential", "raw_norm")
    )
    all_top1_certificate_errors = sum(
        int(summary[f"{name}_top1_certificate_error_count"])
        for summary in bundle_cell_summaries
        for name in ("exact", "cauchy", "differential", "raw_norm")
    )
    summary = {
        "schema": "exact-gap-certificate-audit-v1",
        "status": "COMPLETE",
        "evidence_class": "POST_ADJUDICATION_EXPLORATORY_TRUTH_FREE_AUDIT",
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "pair_count": len(pair_rows),
        "cell_count": len(cell_summaries),
        "fixed_candidate_pair_count": sum(
            int(row["pair_count"]) for row in fixed_output
        ),
        "maximum_gap_h_identity_error": max(
            float(row["maximum_gap_h_identity_error"])
            for row in cell_summaries
        ),
        "maximum_gap_H_identity_error": max(
            float(row["maximum_gap_H_identity_error"])
            for row in cell_summaries
        ),
        "maximum_legacy_first_order_difference": max(
            float(row["maximum_legacy_first_order_difference"])
            for row in cell_summaries
        ),
        "maximum_legacy_remainder_difference": max(
            float(row["maximum_legacy_remainder_difference"])
            for row in cell_summaries
        ),
        "all_valid_certificate_error_count": all_certificate_errors,
        "all_top1_certificate_error_count": all_top1_certificate_errors,
        "all_valid_bound_violation_count": all_bound_violations,
        "omitted_dq_counterexample_count": sum(
            int(row["omitted_dq_counterexample_count"])
            for row in cell_summaries
        ),
        "one_sided_exact_condition_mismatch_count": sum(
            int(row["one_sided_exact_condition_mismatch_count"])
            for row in cell_summaries
        ),
        "legacy_label_mismatch_count": sum(
            int(row["legacy_label_mismatch_count"]) for row in cell_summaries
        ),
        "fixed_candidate_maximum_absolute_drift": max(
            float(row["maximum_candidate_absolute_drift"])
            for row in fixed_output
        ),
        "fixed_candidate_maximum_absolute_remainder": max(
            float(row["maximum_absolute_remainder"]) for row in fixed_output
        ),
        "formal_directory": str(formal_directory),
        "formal_pretruth_manifest_sha256": _sha256(
            formal_directory / "pretruth" / "artifact_manifest.json"
        ),
        "formal_reinference_csv_sha256": _sha256(
            formal_directory / "reinference_drift.csv"
        ),
        "analysis_source_sha256": _sha256(
            repository_root / "src/opproprank/exact_gap_certificate_analysis.py"
        ),
    }
    _write_json(output_directory / "summary.json", summary)
    files = [
        {
            "path": path.name,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(output_directory.iterdir())
        if path.is_file()
    ]
    manifest = {
        "schema": "exact-gap-certificate-artifact-manifest-v1",
        "files": files,
        "aggregate_sha256": _canonical_sha256(files),
    }
    _write_json(output_directory / "artifact_manifest.json", manifest)
    return summary


__all__ = [
    "audit_omitted_dq_negative_control",
    "compute_pair_geometry",
    "run_exact_gap_certificate_audit",
]
