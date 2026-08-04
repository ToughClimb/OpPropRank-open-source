"""Truth-free detail audit for fixed-grid convergence and drift locality.

This module analyzes already frozen diagnostic artifacts.  It never imports a
truth solver and never reads oracle outputs.  Confirmatory verdicts are treated
as immutable upstream facts; threshold scans and combination models produced
here are explicitly exploratory.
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
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr, rankdata, spearmanr

from opproprank.confirmatory_statistics import (
    grouped_average_precision,
    mann_whitney_auroc,
)


FloatArray = NDArray[np.float64]
IntegerArray = NDArray[np.int64]
BooleanArray = NDArray[np.bool_]

FIXED_RHO_EDGES = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0, math.inf)
THRESHOLD_SCAN = (0.03, 0.1, 0.3, 1.0, 3.0, math.inf)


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
    fieldnames: Sequence[str],
) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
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


def _finite_quantiles(
    values: ArrayLike,
    probabilities: Sequence[float],
) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return [float("nan")] * len(probabilities)
    return [
        float(value)
        for value in np.quantile(array, probabilities, method="linear")
    ]


def _split_pair_id(value: str) -> tuple[str, str]:
    parts = value.split("__")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"invalid pair ID {value!r}")
    return parts[0], parts[1]


def reconstruct_centered_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    gap_key: str,
) -> FloatArray:
    """Recover the eight candidate scores up to their irrelevant common shift."""

    identifiers = sorted(
        {
            candidate
            for row in rows
            for candidate in _split_pair_id(str(row["pair_id"]))
        }
    )
    if len(identifiers) != 8 or len(rows) != 28:
        raise ValueError("a complete eight-candidate pair bundle is required")
    inverse = {identifier: index for index, identifier in enumerate(identifiers)}
    matrix = np.zeros((29, 8), dtype=np.float64)
    target = np.zeros(29, dtype=np.float64)
    for row_index, row in enumerate(rows):
        left, right = _split_pair_id(str(row["pair_id"]))
        matrix[row_index, inverse[left]] = -1.0
        matrix[row_index, inverse[right]] = 1.0
        target[row_index] = float(row[gap_key])
    matrix[-1] = 1.0
    scores, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    residual = matrix[:-1] @ scores - target[:-1]
    scale = max(1.0, float(np.max(np.abs(target))))
    if float(np.max(np.abs(residual))) > 1.0e-9 * scale:
        raise RuntimeError("pair gaps do not define a consistent score bundle")
    return np.asarray(scores - np.mean(scores), dtype=np.float64)


def _pair_discrepancy(row: Mapping[str, Any]) -> float:
    if row.get("normalized_gap_discrepancy") not in (None, ""):
        return float(row["normalized_gap_discrepancy"])
    gap_h = float(row["gap_h"])
    gap_H = float(row["gap_H"])
    tolerance = float(row["diagnostic_label_tolerance_hH"])
    return abs(gap_H - gap_h) / max(abs(gap_h), tolerance)


def _summary_lookup(
    path: Path,
) -> dict[tuple[str, int, int], dict[str, str]]:
    result: dict[tuple[str, int, int], dict[str, str]] = {}
    for row in _read_csv(path):
        key = (
            str(row["cell_id"]),
            int(row["coarse_grid"]),
            int(row["fine_grid"]),
        )
        result[key] = row
    return result


def summarize_c1_source(
    *,
    pair_path: Path,
    summary_path: Path,
    source_id: str,
    evidence_tier: str,
    input_set: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = _read_csv(pair_path)
    summary = _summary_lookup(summary_path)
    grouped: dict[
        tuple[str, int, int],
        list[dict[str, str]],
    ] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["cell_id"]),
                int(row["coarse_grid"]),
                int(row["fine_grid"]),
            )
        ].append(row)
    outputs: list[dict[str, Any]] = []
    flip_rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        cell_id, coarse_grid, fine_grid = key
        cell_rows = grouped[key]
        summary_row = summary[key]
        non_tie = [
            row for row in cell_rows if _as_bool(row["either_endpoint_non_tie"])
        ]
        flips = [row for row in non_tie if _as_bool(row["diagnostic_flip"])]
        absolute_change = np.asarray(
            [
                abs(float(row["gap_H"]) - float(row["gap_h"]))
                for row in cell_rows
            ],
            dtype=np.float64,
        )
        discrepancy = np.asarray(
            [_pair_discrepancy(row) for row in non_tie],
            dtype=np.float64,
        )
        by_input: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in cell_rows:
            by_input[str(row["input_id"])].append(row)
        score_l2: list[float] = []
        score_max: list[float] = []
        for input_rows in by_input.values():
            coarse_scores = reconstruct_centered_scores(
                input_rows,
                gap_key="gap_h",
            )
            fine_scores = reconstruct_centered_scores(
                input_rows,
                gap_key="gap_H",
            )
            change = fine_scores - coarse_scores
            score_l2.append(float(np.linalg.norm(change)))
            score_max.append(float(np.max(np.abs(change))))
        gap_q = _finite_quantiles(
            absolute_change,
            (0.50, 0.90, 0.95, 0.99, 1.0),
        )
        discrepancy_q = _finite_quantiles(
            discrepancy,
            (0.50, 0.90, 0.95, 0.99, 1.0),
        )
        score_l2_q = _finite_quantiles(
            score_l2,
            (0.50, 0.90, 0.95, 0.99, 1.0),
        )
        score_max_q = _finite_quantiles(
            score_max,
            (0.50, 0.90, 0.95, 0.99, 1.0),
        )
        pde = (
            str(cell_rows[0].get("pde"))
            if cell_rows[0].get("pde")
            else cell_id.split(":")[0]
        )
        resolved_input_set = input_set
        if input_set == "original_480":
            resolved_input_set = (
                "original_rd_240"
                if pde == "reaction_diffusion"
                else "original_burgers_240"
            )
        outputs.append(
            {
                "source_id": source_id,
                "evidence_tier": evidence_tier,
                "input_set": resolved_input_set,
                "pde": pde,
                "cell_id": cell_id,
                "coarse_grid": coarse_grid,
                "fine_grid": fine_grid,
                "input_count": len(by_input),
                "pair_count": len(cell_rows),
                "non_tie_pair_count": len(non_tie),
                "pair_flip_count": len(flips),
                "strict_sign_reversal_count": sum(
                    int(row["diagnostic_label_h"])
                    * int(row["diagnostic_label_H"])
                    == -1
                    for row in flips
                ),
                "tolerance_transition_count": sum(
                    int(row["diagnostic_label_h"]) == 0
                    or int(row["diagnostic_label_H"]) == 0
                    for row in flips
                ),
                "top1_flip_count": int(summary_row["top1_flip_count"]),
                "input_event_count": int(summary_row["input_event_count"]),
                "input_event_one_sided_95_upper": float(
                    summary_row["input_event_one_sided_95_upper"]
                ),
                "registered_input_median_discrepancy": float(
                    summary_row["gap_discrepancy_median"]
                ),
                "registered_input_p95_discrepancy": float(
                    summary_row["gap_discrepancy_p95"]
                ),
                "absolute_gap_change_p50": gap_q[0],
                "absolute_gap_change_p90": gap_q[1],
                "absolute_gap_change_p95": gap_q[2],
                "absolute_gap_change_p99": gap_q[3],
                "absolute_gap_change_max": gap_q[4],
                "pair_normalized_discrepancy_p50": discrepancy_q[0],
                "pair_normalized_discrepancy_p90": discrepancy_q[1],
                "pair_normalized_discrepancy_p95": discrepancy_q[2],
                "pair_normalized_discrepancy_p99": discrepancy_q[3],
                "pair_normalized_discrepancy_max": discrepancy_q[4],
                "centered_score_drift_l2_p50": score_l2_q[0],
                "centered_score_drift_l2_p90": score_l2_q[1],
                "centered_score_drift_l2_p95": score_l2_q[2],
                "centered_score_drift_l2_p99": score_l2_q[3],
                "centered_score_drift_l2_max": score_l2_q[4],
                "centered_score_drift_max_p50": score_max_q[0],
                "centered_score_drift_max_p90": score_max_q[1],
                "centered_score_drift_max_p95": score_max_q[2],
                "centered_score_drift_max_p99": score_max_q[3],
                "centered_score_drift_max_max": score_max_q[4],
            }
        )
        if source_id != "prospective_rd_256_512":
            continue
        cell_margins = np.asarray(
            [abs(float(row["gap_h"])) for row in cell_rows],
            dtype=np.float64,
        )
        cell_min_endpoint = np.asarray(
            [
                min(abs(float(row["gap_h"])), abs(float(row["gap_H"])))
                for row in cell_rows
            ],
            dtype=np.float64,
        )
        margin_percentiles = (
            rankdata(cell_margins, method="average") - 1.0
        ) / (cell_margins.size - 1)
        endpoint_percentiles = (
            rankdata(cell_min_endpoint, method="average") - 1.0
        ) / (cell_min_endpoint.size - 1)
        row_to_index = {id(row): index for index, row in enumerate(cell_rows)}
        for row in flips:
            label_h = int(row["diagnostic_label_h"])
            label_H = int(row["diagnostic_label_H"])
            if label_h == 0 and label_H != 0:
                flip_type = "TIE_TO_NON_TIE"
            elif label_h != 0 and label_H == 0:
                flip_type = "NON_TIE_TO_TIE"
            elif label_h * label_H == -1:
                flip_type = "STRICT_SIGN_REVERSAL"
            else:
                flip_type = "OTHER"
            tolerance = float(row["diagnostic_label_tolerance_hH"])
            gap_h = float(row["gap_h"])
            gap_H = float(row["gap_H"])
            index = row_to_index[id(row)]
            flip_rows.append(
                {
                    "input_id": row["input_id"],
                    "input_stratum": row["input_stratum"],
                    "cell_id": cell_id,
                    "pair_id": row["pair_id"],
                    "gap_h": gap_h,
                    "gap_H": gap_H,
                    "tolerance": tolerance,
                    "diagnostic_label_h": label_h,
                    "diagnostic_label_H": label_H,
                    "flip_type": flip_type,
                    "strict_sign_reversal": label_h * label_H == -1,
                    "tolerance_transition": label_h == 0 or label_H == 0,
                    "coarse_gap_over_tolerance": abs(gap_h) / tolerance,
                    "fine_gap_over_tolerance": abs(gap_H) / tolerance,
                    "minimum_endpoint_gap_over_tolerance": (
                        min(abs(gap_h), abs(gap_H)) / tolerance
                    ),
                    "coarse_margin_within_cell_percentile": float(
                        margin_percentiles[index]
                    ),
                    "minimum_endpoint_margin_within_cell_percentile": float(
                        endpoint_percentiles[index]
                    ),
                    "normalized_gap_discrepancy": _pair_discrepancy(row),
                }
            )
    return outputs, flip_rows


def _locality_record(
    *,
    pde: str,
    input_id: str,
    input_stratum: str,
    cell_id: str,
    diagnostic_h: FloatArray,
    diagnostic_H: FloatArray,
    candidates_h: FloatArray,
    candidates_H: FloatArray,
    weights: FloatArray,
) -> dict[str, Any]:
    root = np.sqrt(weights)
    diagnostic_coarse = diagnostic_h * root
    diagnostic_drift = (diagnostic_H - diagnostic_h) * root
    coarse = candidates_h * root[None, :]
    drift = (candidates_H - candidates_h) * root[None, :]
    centered_candidates = coarse - np.mean(coarse, axis=0, keepdims=True)
    mean_drift = np.mean(drift, axis=0, keepdims=True)
    centered_drift = drift - mean_drift
    spread = float(np.linalg.norm(centered_candidates))
    total = float(np.linalg.norm(drift))
    common = float(np.sqrt(drift.shape[0]) * np.linalg.norm(mean_drift))
    centered = float(np.linalg.norm(centered_drift))
    common_mismatch = float(
        np.sqrt(drift.shape[0])
        * np.linalg.norm(mean_drift.ravel() - diagnostic_drift)
    )
    relative = float(np.hypot(centered, common_mismatch))
    baseline_error_vectors = diagnostic_coarse[None, :] - coarse
    error_vector_drift = diagnostic_drift[None, :] - drift
    baseline_error_scale = float(np.linalg.norm(baseline_error_vectors))
    error_vector_drift_scale = float(np.linalg.norm(error_vector_drift))
    _, singular_values, right = np.linalg.svd(
        centered_candidates,
        full_matrices=False,
    )
    tolerance = (
        max(centered_candidates.shape)
        * np.finfo(np.float64).eps
        * (float(singular_values[0]) if singular_values.size else 0.0)
    )
    rank = int(np.count_nonzero(singular_values > tolerance))
    if rank:
        basis = right[:rank]
        tangential_values = (centered_drift @ basis.T) @ basis
    else:
        tangential_values = np.zeros_like(centered_drift)
    normal_values = centered_drift - tangential_values
    denominator = max(spread, np.finfo(np.float64).tiny)
    return {
        "pde": pde,
        "input_id": input_id,
        "input_stratum": input_stratum,
        "cell_id": cell_id,
        "architecture": cell_id.split(":")[1],
        "ensemble": cell_id.split(":")[2],
        "candidate_spread": spread,
        "total_drift": total,
        "common_drift": common,
        "diagnostic_drift": float(np.linalg.norm(diagnostic_drift)),
        "centered_drift": centered,
        "common_diagnostic_mismatch": common_mismatch,
        "relative_candidate_diagnostic_drift": relative,
        "baseline_diagnostic_candidate_scale": baseline_error_scale,
        "relative_error_vector_drift": error_vector_drift_scale,
        "tangential_centered_drift": float(np.linalg.norm(tangential_values)),
        "normal_centered_drift": float(np.linalg.norm(normal_values)),
        "rho_total": total / denominator,
        "rho_centered": centered / denominator,
        "rho_common_diagnostic_mismatch": common_mismatch / denominator,
        "rho_relative": relative / denominator,
        "rho_error_vector": error_vector_drift_scale
        / max(baseline_error_scale, np.finfo(np.float64).tiny),
        "rho_tangential": float(np.linalg.norm(tangential_values)) / denominator,
        "rho_normal": float(np.linalg.norm(normal_values)) / denominator,
        "common_fraction_of_total": common
        / max(total, np.finfo(np.float64).tiny),
    }


def load_locality_records(
    pretruth_directory: Path,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for pde in ("burgers", "reaction_diffusion"):
        path = pretruth_directory / f"{pde}_diagnostic_transitions.npz"
        with np.load(path, allow_pickle=False) as archive:
            selected = np.flatnonzero(
                np.asarray(archive["scenario"]) == "checkpoint_reinference"
            )
            for index in selected:
                result.append(
                    _locality_record(
                        pde=pde,
                        input_id=str(archive["input_id"][index]),
                        input_stratum=str(archive["input_stratum"][index]),
                        cell_id=str(archive["cell_id"][index]),
                        diagnostic_h=np.asarray(
                            archive["diagnostic_task_estimate_h"][index],
                            dtype=np.float64,
                        ),
                        diagnostic_H=np.asarray(
                            archive["diagnostic_task_estimate_H"][index],
                            dtype=np.float64,
                        ),
                        candidates_h=np.asarray(
                            archive["candidate_task_outputs_h"][index],
                            dtype=np.float64,
                        ),
                        candidates_H=np.asarray(
                            archive["candidate_task_outputs_H"][index],
                            dtype=np.float64,
                        ),
                        weights=np.asarray(
                            archive["quadrature_weights"][index],
                            dtype=np.float64,
                        ),
                    )
                )
    expected = 8 * 240
    if len(result) != expected:
        raise RuntimeError(
            f"expected {expected} checkpoint-reinference bundles, got "
            f"{len(result)}"
        )
    return result


def _fit_logistic(
    design: FloatArray,
    labels: BooleanArray,
    *,
    ridge: float = 1.0e-4,
) -> tuple[FloatArray, bool]:
    y = labels.astype(np.float64)
    if design.ndim != 2 or design.shape[0] != y.size:
        raise ValueError("logistic design and labels disagree")
    matrix = np.column_stack(
        (np.ones(design.shape[0], dtype=np.float64), design)
    )

    def objective(parameter: FloatArray) -> tuple[float, FloatArray]:
        linear = matrix @ parameter
        loss = float(np.mean(np.logaddexp(0.0, linear) - y * linear))
        penalty = 0.5 * ridge * float(np.sum(parameter[1:] ** 2))
        gradient = matrix.T @ (expit(linear) - y) / y.size
        gradient[1:] += ridge * parameter[1:]
        return loss + penalty, np.asarray(gradient, dtype=np.float64)

    prevalence = float(np.clip(np.mean(y), 1.0e-6, 1.0 - 1.0e-6))
    initial = np.zeros(matrix.shape[1], dtype=np.float64)
    initial[0] = math.log(prevalence / (1.0 - prevalence))
    result = minimize(
        lambda value: objective(np.asarray(value, dtype=np.float64)),
        initial,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1.0e-12, "gtol": 1.0e-8},
    )
    return np.asarray(result.x, dtype=np.float64), bool(result.success)


def grouped_oof_combination(
    *,
    labels: BooleanArray,
    fragility: FloatArray,
    inverse_margin: FloatArray,
    clusters: Sequence[str],
    strata: Sequence[str],
    fold_count: int = 5,
) -> tuple[FloatArray, list[dict[str, Any]]]:
    """Five-fold group OOF logistic combination of active and margin scores."""

    cluster_array = np.asarray(clusters, dtype=str)
    stratum_array = np.asarray(strata, dtype=str)
    if not (
        labels.size
        == fragility.size
        == inverse_margin.size
        == cluster_array.size
        == stratum_array.size
    ):
        raise ValueError("OOF vectors must have equal lengths")
    unique_clusters = np.unique(cluster_array)
    fold_by_cluster: dict[str, int] = {}
    for stratum in sorted(set(stratum_array.tolist())):
        members = sorted(
            {
                str(cluster)
                for cluster in cluster_array[stratum_array == stratum]
            }
        )
        for index, cluster in enumerate(members):
            fold_by_cluster[cluster] = index % fold_count
    if set(fold_by_cluster) != set(unique_clusters.tolist()):
        raise RuntimeError("OOF cluster assignment is incomplete")
    row_folds = np.asarray(
        [fold_by_cluster[str(cluster)] for cluster in cluster_array],
        dtype=np.int64,
    )
    raw = np.column_stack(
        (
            np.log10(np.maximum(fragility, 1.0e-15)),
            np.log10(np.maximum(inverse_margin, 1.0e-15)),
        )
    )
    predictions = np.empty(labels.size, dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    for fold in range(fold_count):
        train = row_folds != fold
        test = ~train
        mean = np.mean(raw[train], axis=0)
        scale = np.std(raw[train], axis=0)
        scale = np.where(scale > 1.0e-12, scale, 1.0)
        design_train = (raw[train] - mean) / scale
        parameter, converged = _fit_logistic(
            design_train,
            labels[train],
        )
        design_test = (raw[test] - mean) / scale
        predictions[test] = expit(
            parameter[0] + design_test @ parameter[1:]
        )
        fold_records.append(
            {
                "fold": fold,
                "train_rows": int(np.sum(train)),
                "test_rows": int(np.sum(test)),
                "train_clusters": len(set(cluster_array[train].tolist())),
                "test_clusters": len(set(cluster_array[test].tolist())),
                "converged": converged,
                "intercept": float(parameter[0]),
                "standardized_log_fragility_coefficient": float(parameter[1]),
                "standardized_log_inverse_margin_coefficient": float(
                    parameter[2]
                ),
                "log_fragility_mean": float(mean[0]),
                "log_fragility_scale": float(scale[0]),
                "log_inverse_margin_mean": float(mean[1]),
                "log_inverse_margin_scale": float(scale[1]),
            }
        )
    if not np.all(np.isfinite(predictions)):
        raise RuntimeError("OOF combination produced non-finite predictions")
    return predictions, fold_records


def _cluster_bootstrap_counts(
    *,
    clusters: Sequence[str],
    strata: Sequence[str],
    repetitions: int,
    seed: int,
) -> tuple[IntegerArray, IntegerArray]:
    cluster_array = np.asarray(clusters, dtype=str)
    stratum_array = np.asarray(strata, dtype=str)
    if cluster_array.shape != stratum_array.shape or cluster_array.ndim != 1:
        raise ValueError("bootstrap cluster and stratum vectors disagree")
    unique_clusters, inverse = np.unique(cluster_array, return_inverse=True)
    cluster_strata: list[str] = []
    for cluster in unique_clusters:
        observed = set(stratum_array[cluster_array == cluster].tolist())
        if len(observed) != 1:
            raise ValueError(f"cluster {cluster!r} crosses bootstrap strata")
        cluster_strata.append(str(observed.pop()))
    rng = np.random.default_rng(seed)
    counts = np.zeros(
        (repetitions, unique_clusters.size),
        dtype=np.int16,
    )
    cluster_strata_array = np.asarray(cluster_strata, dtype=str)
    for stratum in sorted(set(cluster_strata)):
        members = np.flatnonzero(cluster_strata_array == stratum)
        draws = rng.choice(
            members,
            size=(repetitions, members.size),
            replace=True,
        )
        for repetition in range(repetitions):
            counts[repetition] += np.bincount(
                draws[repetition],
                minlength=unique_clusters.size,
            ).astype(np.int16)
    return counts.astype(np.int64), inverse.astype(np.int64)


def _weighted_auc_batch(
    labels: BooleanArray,
    scores: FloatArray,
    weights: FloatArray,
) -> FloatArray:
    order = np.argsort(scores, kind="mergesort")
    ordered_scores = scores[order]
    starts = np.r_[
        0,
        np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1,
    ]
    ordered_weights = weights[:, order]
    ordered_labels = labels[order].astype(np.float64)
    positive = np.add.reduceat(
        ordered_weights * ordered_labels[None, :],
        starts,
        axis=1,
    )
    negative = np.add.reduceat(
        ordered_weights * (1.0 - ordered_labels)[None, :],
        starts,
        axis=1,
    )
    cumulative_negative_before = np.cumsum(negative, axis=1) - negative
    numerator = np.sum(
        positive * (cumulative_negative_before + 0.5 * negative),
        axis=1,
    )
    positive_total = np.sum(positive, axis=1)
    negative_total = np.sum(negative, axis=1)
    denominator = positive_total * negative_total
    return np.divide(
        numerator,
        denominator,
        out=np.full(weights.shape[0], np.nan, dtype=np.float64),
        where=denominator > 0.0,
    )


def _weighted_ap_batch(
    labels: BooleanArray,
    scores: FloatArray,
    weights: FloatArray,
) -> FloatArray:
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    starts = np.r_[
        0,
        np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1,
    ]
    ordered_weights = weights[:, order]
    ordered_labels = labels[order].astype(np.float64)
    positive = np.add.reduceat(
        ordered_weights * ordered_labels[None, :],
        starts,
        axis=1,
    )
    total = np.add.reduceat(ordered_weights, starts, axis=1)
    cumulative_positive = np.cumsum(positive, axis=1)
    cumulative_total = np.cumsum(total, axis=1)
    positive_total = np.sum(positive, axis=1)
    precision = np.divide(
        cumulative_positive,
        cumulative_total,
        out=np.zeros_like(cumulative_positive),
        where=cumulative_total > 0.0,
    )
    contribution = np.divide(
        positive,
        positive_total[:, None],
        out=np.zeros_like(positive),
        where=positive_total[:, None] > 0.0,
    ) * precision
    result = np.sum(contribution, axis=1)
    result[positive_total <= 0.0] = np.nan
    return result


def bootstrap_metric_intervals(
    *,
    labels: BooleanArray,
    scores: Mapping[str, FloatArray],
    clusters: Sequence[str],
    strata: Sequence[str],
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    counts, cluster_inverse = _cluster_bootstrap_counts(
        clusters=clusters,
        strata=strata,
        repetitions=repetitions,
        seed=seed,
    )
    bootstrap_auc = {
        name: np.full(repetitions, np.nan, dtype=np.float64)
        for name in scores
    }
    bootstrap_ap = {
        name: np.full(repetitions, np.nan, dtype=np.float64)
        for name in scores
    }
    chunk_size = 100
    for start in range(0, repetitions, chunk_size):
        stop = min(repetitions, start + chunk_size)
        row_weights = counts[start:stop, cluster_inverse].astype(np.float64)
        for name, values in scores.items():
            bootstrap_auc[name][start:stop] = _weighted_auc_batch(
                labels,
                values,
                row_weights,
            )
            bootstrap_ap[name][start:stop] = _weighted_ap_batch(
                labels,
                values,
                row_weights,
            )

    def interval(values: FloatArray) -> tuple[float, float, int]:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return float("nan"), float("nan"), 0
        lower, upper = np.quantile(
            finite,
            (0.025, 0.975),
            method="linear",
        )
        return float(lower), float(upper), int(finite.size)

    result: dict[str, Any] = {"repetitions": repetitions}
    for name, values in scores.items():
        auc_lower, auc_upper, auc_valid = interval(bootstrap_auc[name])
        ap_lower, ap_upper, ap_valid = interval(bootstrap_ap[name])
        result[name] = {
            "auroc": mann_whitney_auroc(labels, values),
            "auroc_lower": auc_lower,
            "auroc_upper": auc_upper,
            "auroc_valid": auc_valid,
            "auprc": grouped_average_precision(labels, values),
            "auprc_lower": ap_lower,
            "auprc_upper": ap_upper,
            "auprc_valid": ap_valid,
        }
    for left, right in (
        ("fragility", "margin"),
        ("combination", "margin"),
    ):
        difference = bootstrap_auc[left] - bootstrap_auc[right]
        lower, upper, valid = interval(difference)
        result[f"{left}_minus_{right}"] = {
            "point": result[left]["auroc"] - result[right]["auroc"],
            "lower": lower,
            "upper": upper,
            "valid": valid,
        }
    return result


def _metric_row(
    *,
    scope: str,
    group_id: str,
    rows: Sequence[Mapping[str, Any]],
    bootstrap_repetitions: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    labels = np.asarray(
        [_as_bool(row["diagnostic_flip"]) for row in rows],
        dtype=np.bool_,
    )
    fragility = np.asarray(
        [float(row["rank_active_fragility"]) for row in rows],
        dtype=np.float64,
    )
    margin = np.asarray(
        [float(row["inverse_margin"]) for row in rows],
        dtype=np.float64,
    )
    combination = np.asarray(
        [float(row["combination_score"]) for row in rows],
        dtype=np.float64,
    )
    clusters = [str(row["bootstrap_cluster"]) for row in rows]
    strata = [str(row["bootstrap_stratum"]) for row in rows]
    intervals = bootstrap_metric_intervals(
        labels=labels,
        scores={
            "margin": margin,
            "fragility": fragility,
            "combination": combination,
        },
        clusters=clusters,
        strata=strata,
        repetitions=bootstrap_repetitions,
        seed=bootstrap_seed,
    )
    result: dict[str, Any] = {
        "scope": scope,
        "group_id": group_id,
        "pair_count": len(rows),
        "flip_count": int(np.count_nonzero(labels)),
        "flip_rate": float(np.mean(labels)),
        "input_cluster_count": len(set(clusters)),
        "bootstrap_repetitions": bootstrap_repetitions,
    }
    for name in ("margin", "fragility", "combination"):
        for metric in (
            "auroc",
            "auroc_lower",
            "auroc_upper",
            "auprc",
            "auprc_lower",
            "auprc_upper",
        ):
            result[f"{name}_{metric}"] = intervals[name][metric]
    for name in ("fragility_minus_margin", "combination_minus_margin"):
        result[f"{name}_auroc"] = intervals[name]["point"]
        result[f"{name}_auroc_lower"] = intervals[name]["lower"]
        result[f"{name}_auroc_upper"] = intervals[name]["upper"]
    return result


def _point_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    labels = np.asarray(
        [_as_bool(row["diagnostic_flip"]) for row in rows],
        dtype=np.bool_,
    )
    fragility = np.asarray(
        [float(row["rank_active_fragility"]) for row in rows],
        dtype=np.float64,
    )
    margin = np.asarray(
        [float(row["inverse_margin"]) for row in rows],
        dtype=np.float64,
    )
    combination = np.asarray(
        [float(row["combination_score"]) for row in rows],
        dtype=np.float64,
    )
    return {
        "pair_count": len(rows),
        "flip_count": int(np.count_nonzero(labels)),
        "flip_rate": float(np.mean(labels)),
        "margin_auroc": mann_whitney_auroc(labels, margin),
        "fragility_auroc": mann_whitney_auroc(labels, fragility),
        "fragility_minus_margin_auroc": (
            mann_whitney_auroc(labels, fragility)
            - mann_whitney_auroc(labels, margin)
        ),
        "combination_auroc": mann_whitney_auroc(labels, combination),
        "combination_minus_margin_auroc": (
            mann_whitney_auroc(labels, combination)
            - mann_whitney_auroc(labels, margin)
        ),
        "margin_auprc": grouped_average_precision(labels, margin),
        "fragility_auprc": grouped_average_precision(labels, fragility),
        "combination_auprc": grouped_average_precision(labels, combination),
    }


def _bin_label(lower: float, upper: float) -> str:
    if math.isinf(upper):
        return f"[{lower:g},inf)"
    return f"[{lower:g},{upper:g})"


def analyze_c2(
    *,
    formal_directory: Path,
    bootstrap_repetitions: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    raw_rows: list[dict[str, Any]] = [
        dict(row) for row in _read_csv(formal_directory / "reinference_drift.csv")
    ]
    locality = load_locality_records(formal_directory / "pretruth")
    locality_lookup = {
        (
            str(row["pde"]),
            str(row["input_id"]),
            str(row["cell_id"]),
        ): row
        for row in locality
    }
    if len(locality_lookup) != len(locality):
        raise RuntimeError("locality bundle keys are not unique")
    rows_by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        key = (
            str(row["pde"]),
            str(row["input_id"]),
            str(row["cell_id"]),
        )
        local = locality_lookup[key]
        row.update(
            {
                name: local[name]
                for name in (
                    "rho_total",
                    "rho_centered",
                    "rho_common_diagnostic_mismatch",
                    "rho_relative",
                    "rho_error_vector",
                    "rho_tangential",
                    "rho_normal",
                    "candidate_spread",
                    "total_drift",
                    "centered_drift",
                    "common_diagnostic_mismatch",
                    "relative_candidate_diagnostic_drift",
                    "baseline_diagnostic_candidate_scale",
                    "relative_error_vector_drift",
                    "common_fraction_of_total",
                )
            }
        )
        row["bootstrap_cluster"] = f"{row['pde']}|{row['input_id']}"
        row["bootstrap_stratum"] = f"{row['pde']}|{row['input_stratum']}"
        rows_by_cell[str(row["cell_id"])].append(row)
    fold_rows: list[dict[str, Any]] = []
    for cell_id, cell_rows in sorted(rows_by_cell.items()):
        labels = np.asarray(
            [_as_bool(row["diagnostic_flip"]) for row in cell_rows],
            dtype=np.bool_,
        )
        fragility = np.asarray(
            [float(row["rank_active_fragility"]) for row in cell_rows],
            dtype=np.float64,
        )
        margin = np.asarray(
            [float(row["inverse_margin"]) for row in cell_rows],
            dtype=np.float64,
        )
        prediction, records = grouped_oof_combination(
            labels=labels,
            fragility=fragility,
            inverse_margin=margin,
            clusters=[str(row["bootstrap_cluster"]) for row in cell_rows],
            strata=[str(row["bootstrap_stratum"]) for row in cell_rows],
        )
        for row, value in zip(cell_rows, prediction, strict=True):
            row["combination_score"] = float(value)
        fold_rows.extend({"cell_id": cell_id, **record} for record in records)

    metric_rows: list[dict[str, Any]] = []
    for index, (cell_id, cell_rows) in enumerate(sorted(rows_by_cell.items())):
        metrics = _metric_row(
            scope="cell",
            group_id=cell_id,
            rows=cell_rows,
            bootstrap_repetitions=bootstrap_repetitions,
            bootstrap_seed=bootstrap_seed + index,
        )
        actual = np.asarray(
            [float(row["actual_gap_change"]) for row in cell_rows],
            dtype=np.float64,
        )
        first_order = np.asarray(
            [float(row["first_order_gap_drift"]) for row in cell_rows],
            dtype=np.float64,
        )
        remainder = np.asarray(
            [float(row["linearization_remainder"]) for row in cell_rows],
            dtype=np.float64,
        )
        relative_remainder = np.abs(remainder) / np.maximum(
            np.abs(actual),
            1.0e-12,
        )
        nonzero = (np.abs(actual) > 1.0e-12) & (
            np.abs(first_order) > 1.0e-12
        )
        bundle_values = [
            row for row in locality if str(row["cell_id"]) == cell_id
        ]
        rho_total_q = _finite_quantiles(
            [row["rho_total"] for row in bundle_values],
            (0.05, 0.25, 0.50, 0.75, 0.95, 1.0),
        )
        rho_centered_q = _finite_quantiles(
            [row["rho_centered"] for row in bundle_values],
            (0.05, 0.25, 0.50, 0.75, 0.95, 1.0),
        )
        rho_common_mismatch_q = _finite_quantiles(
            [row["rho_common_diagnostic_mismatch"] for row in bundle_values],
            (0.05, 0.25, 0.50, 0.75, 0.95, 1.0),
        )
        rho_relative_q = _finite_quantiles(
            [row["rho_relative"] for row in bundle_values],
            (0.05, 0.25, 0.50, 0.75, 0.95, 1.0),
        )
        rho_error_vector_q = _finite_quantiles(
            [row["rho_error_vector"] for row in bundle_values],
            (0.05, 0.25, 0.50, 0.75, 0.95, 1.0),
        )
        remainder_q = _finite_quantiles(
            relative_remainder,
            (0.50, 0.90, 0.95),
        )
        metrics.update(
            {
                "pde": cell_id.split(":")[0],
                "architecture": cell_id.split(":")[1],
                "ensemble": cell_id.split(":")[2],
                "rho_total_p05": rho_total_q[0],
                "rho_total_p25": rho_total_q[1],
                "rho_total_p50": rho_total_q[2],
                "rho_total_p75": rho_total_q[3],
                "rho_total_p95": rho_total_q[4],
                "rho_total_max": rho_total_q[5],
                "rho_centered_p05": rho_centered_q[0],
                "rho_centered_p25": rho_centered_q[1],
                "rho_centered_p50": rho_centered_q[2],
                "rho_centered_p75": rho_centered_q[3],
                "rho_centered_p95": rho_centered_q[4],
                "rho_centered_max": rho_centered_q[5],
                "rho_common_diagnostic_mismatch_p05": (
                    rho_common_mismatch_q[0]
                ),
                "rho_common_diagnostic_mismatch_p25": (
                    rho_common_mismatch_q[1]
                ),
                "rho_common_diagnostic_mismatch_p50": (
                    rho_common_mismatch_q[2]
                ),
                "rho_common_diagnostic_mismatch_p75": (
                    rho_common_mismatch_q[3]
                ),
                "rho_common_diagnostic_mismatch_p95": (
                    rho_common_mismatch_q[4]
                ),
                "rho_common_diagnostic_mismatch_max": (
                    rho_common_mismatch_q[5]
                ),
                "rho_relative_p05": rho_relative_q[0],
                "rho_relative_p25": rho_relative_q[1],
                "rho_relative_p50": rho_relative_q[2],
                "rho_relative_p75": rho_relative_q[3],
                "rho_relative_p95": rho_relative_q[4],
                "rho_relative_max": rho_relative_q[5],
                "rho_error_vector_p05": rho_error_vector_q[0],
                "rho_error_vector_p25": rho_error_vector_q[1],
                "rho_error_vector_p50": rho_error_vector_q[2],
                "rho_error_vector_p75": rho_error_vector_q[3],
                "rho_error_vector_p95": rho_error_vector_q[4],
                "rho_error_vector_max": rho_error_vector_q[5],
                "relative_remainder_p50": remainder_q[0],
                "relative_remainder_p90": remainder_q[1],
                "relative_remainder_p95": remainder_q[2],
                "first_order_actual_pearson": float(
                    pearsonr(first_order, actual).statistic
                ),
                "first_order_actual_spearman": float(
                    spearmanr(first_order, actual).statistic
                ),
                "first_order_actual_sign_agreement": float(
                    np.mean(np.sign(first_order[nonzero]) == np.sign(actual[nonzero]))
                ),
            }
        )
        metric_rows.append(metrics)

    architecture_rows: list[dict[str, Any]] = []
    for index, architecture in enumerate(("fno", "cno")):
        selected = [
            row
            for row in raw_rows
            if str(row["cell_id"]).split(":")[1] == architecture
        ]
        architecture_rows.append(
            _metric_row(
                scope="architecture",
                group_id=architecture,
                rows=selected,
                bootstrap_repetitions=bootstrap_repetitions,
                bootstrap_seed=bootstrap_seed + 100 + index,
            )
        )

    rho_distribution: list[dict[str, Any]] = []
    by_locality_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in locality:
        by_locality_cell[str(row["cell_id"])].append(row)
    for cell_id, values in sorted(by_locality_cell.items()):
        result: dict[str, Any] = {
            "cell_id": cell_id,
            "pde": cell_id.split(":")[0],
            "architecture": cell_id.split(":")[1],
            "ensemble": cell_id.split(":")[2],
            "input_count": len(values),
        }
        for variable in (
            "rho_total",
            "rho_centered",
            "rho_common_diagnostic_mismatch",
            "rho_relative",
            "rho_error_vector",
            "rho_tangential",
            "rho_normal",
            "common_fraction_of_total",
        ):
            quantiles = _finite_quantiles(
                [row[variable] for row in values],
                (0.05, 0.25, 0.50, 0.75, 0.95, 1.0),
            )
            for name, value in zip(
                ("p05", "p25", "p50", "p75", "p95", "max"),
                quantiles,
                strict=True,
            ):
                result[f"{variable}_{name}"] = value
        rho_distribution.append(result)

    fixed_bins: list[dict[str, Any]] = []
    for scope, architecture in (
        ("all", None),
        ("architecture", "fno"),
        ("architecture", "cno"),
    ):
        scope_rows = (
            raw_rows
            if architecture is None
            else [
                row
                for row in raw_rows
                if str(row["cell_id"]).split(":")[1] == architecture
            ]
        )
        for lower, upper in zip(
            FIXED_RHO_EDGES[:-1],
            FIXED_RHO_EDGES[1:],
            strict=True,
        ):
            selected = [
                row
                for row in scope_rows
                if float(row["rho_centered"]) >= lower
                and float(row["rho_centered"]) < upper
            ]
            if not selected:
                continue
            metrics = _point_metrics(selected)
            fixed_bins.append(
                {
                    "scope": scope,
                    "architecture": architecture or "all",
                    "rho_lower": lower,
                    "rho_upper": None if math.isinf(upper) else upper,
                    "rho_bin": _bin_label(lower, upper),
                    "input_bundle_count": len(
                        {
                            (row["cell_id"], row["input_id"])
                            for row in selected
                        }
                    ),
                    "cell_count": len(
                        {str(row["cell_id"]) for row in selected}
                    ),
                    "rho_centered_p50": float(
                        np.median(
                            [
                                float(row["rho_centered"])
                                for row in selected
                            ]
                        )
                    ),
                    **metrics,
                }
            )

    quartile_rows: list[dict[str, Any]] = []
    for cell_id, cell_rows in sorted(rows_by_cell.items()):
        input_rho = {
            str(row["input_id"]): float(row["rho_centered"])
            for row in cell_rows
        }
        input_ids = sorted(input_rho, key=lambda value: (input_rho[value], value))
        quartile_by_input = {
            identifier: min(3, index * 4 // len(input_ids))
            for index, identifier in enumerate(input_ids)
        }
        for quartile in range(4):
            selected = [
                row
                for row in cell_rows
                if quartile_by_input[str(row["input_id"])] == quartile
            ]
            metrics = _point_metrics(selected)
            quartile_rows.append(
                {
                    "cell_id": cell_id,
                    "pde": cell_id.split(":")[0],
                    "architecture": cell_id.split(":")[1],
                    "ensemble": cell_id.split(":")[2],
                    "quartile": quartile + 1,
                    "input_count": len(
                        {str(row["input_id"]) for row in selected}
                    ),
                    "rho_centered_p50": float(
                        np.median(
                            [
                                float(row["rho_centered"])
                                for row in selected
                            ]
                        )
                    ),
                    "rho_centered_min": float(
                        np.min(
                            [
                                float(row["rho_centered"])
                                for row in selected
                            ]
                        )
                    ),
                    "rho_centered_max": float(
                        np.max(
                            [
                                float(row["rho_centered"])
                                for row in selected
                            ]
                        )
                    ),
                    **metrics,
                }
            )

    threshold_rows: list[dict[str, Any]] = []
    for threshold in THRESHOLD_SCAN:
        selected = [
            row
            for row in raw_rows
            if float(row["rho_centered"]) < threshold
        ]
        if not selected:
            continue
        metrics = _point_metrics(selected)
        cell_deltas: list[float] = []
        supported_cells: list[str] = []
        for cell_id, cell_rows in sorted(rows_by_cell.items()):
            subset = [
                row
                for row in cell_rows
                if float(row["rho_centered"]) < threshold
            ]
            if not subset:
                continue
            labels = {_as_bool(row["diagnostic_flip"]) for row in subset}
            if len(labels) != 2:
                continue
            cell_deltas.append(
                float(_point_metrics(subset)["fragility_minus_margin_auroc"])
            )
            supported_cells.append(cell_id)
        threshold_rows.append(
            {
                "rho_centered_threshold": (
                    None if math.isinf(threshold) else threshold
                ),
                "threshold_label": (
                    "all" if math.isinf(threshold) else f"<{threshold:g}"
                ),
                "input_bundle_count": len(
                    {
                        (row["cell_id"], row["input_id"])
                        for row in selected
                    }
                ),
                "cell_count": len({str(row["cell_id"]) for row in selected}),
                "supported_cell_count": len(cell_deltas),
                "supported_cells": ";".join(supported_cells),
                "positive_delta_cell_count": int(
                    np.count_nonzero(np.asarray(cell_deltas) > 0.0)
                ),
                "cell_delta_min": (
                    float(np.min(cell_deltas)) if cell_deltas else float("nan")
                ),
                "cell_delta_median": (
                    float(np.median(cell_deltas))
                    if cell_deltas
                    else float("nan")
                ),
                **metrics,
            }
        )

    cell_rho = np.asarray(
        [float(row["rho_centered_p50"]) for row in metric_rows],
        dtype=np.float64,
    )
    cell_total = np.asarray(
        [float(row["rho_total_p50"]) for row in metric_rows],
        dtype=np.float64,
    )
    cell_common_mismatch = np.asarray(
        [
            float(row["rho_common_diagnostic_mismatch_p50"])
            for row in metric_rows
        ],
        dtype=np.float64,
    )
    cell_relative = np.asarray(
        [float(row["rho_relative_p50"]) for row in metric_rows],
        dtype=np.float64,
    )
    cell_error_vector = np.asarray(
        [float(row["rho_error_vector_p50"]) for row in metric_rows],
        dtype=np.float64,
    )
    cell_delta = np.asarray(
        [float(row["fragility_minus_margin_auroc"]) for row in metric_rows],
        dtype=np.float64,
    )
    correlations = {
        "cell_count": len(metric_rows),
        "rho_centered_log10_vs_delta_pearson": float(
            pearsonr(np.log10(cell_rho), cell_delta).statistic
        ),
        "rho_centered_vs_delta_spearman": float(
            spearmanr(cell_rho, cell_delta).statistic
        ),
        "rho_centered_vs_delta_spearman_pvalue": float(
            spearmanr(cell_rho, cell_delta).pvalue
        ),
        "rho_total_log10_vs_delta_pearson": float(
            pearsonr(np.log10(cell_total), cell_delta).statistic
        ),
        "rho_total_vs_delta_spearman": float(
            spearmanr(cell_total, cell_delta).statistic
        ),
        "rho_total_vs_delta_spearman_pvalue": float(
            spearmanr(cell_total, cell_delta).pvalue
        ),
        "rho_common_diagnostic_mismatch_log10_vs_delta_pearson": float(
            pearsonr(np.log10(cell_common_mismatch), cell_delta).statistic
        ),
        "rho_common_diagnostic_mismatch_vs_delta_spearman": float(
            spearmanr(cell_common_mismatch, cell_delta).statistic
        ),
        "rho_common_diagnostic_mismatch_vs_delta_spearman_pvalue": float(
            spearmanr(cell_common_mismatch, cell_delta).pvalue
        ),
        "rho_relative_log10_vs_delta_pearson": float(
            pearsonr(np.log10(cell_relative), cell_delta).statistic
        ),
        "rho_relative_vs_delta_spearman": float(
            spearmanr(cell_relative, cell_delta).statistic
        ),
        "rho_relative_vs_delta_spearman_pvalue": float(
            spearmanr(cell_relative, cell_delta).pvalue
        ),
        "rho_error_vector_log10_vs_delta_pearson": float(
            pearsonr(np.log10(cell_error_vector), cell_delta).statistic
        ),
        "rho_error_vector_vs_delta_spearman": float(
            spearmanr(cell_error_vector, cell_delta).statistic
        ),
        "rho_error_vector_vs_delta_spearman_pvalue": float(
            spearmanr(cell_error_vector, cell_delta).pvalue
        ),
    }
    return {
        "enriched_rows": raw_rows,
        "cell_metrics": metric_rows,
        "architecture_metrics": architecture_rows,
        "rho_distribution": rho_distribution,
        "fixed_bins": fixed_bins,
        "quartile_rows": quartile_rows,
        "threshold_rows": threshold_rows,
        "fold_rows": fold_rows,
        "correlations": correlations,
    }


def _csv_fields(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    if not rows:
        raise ValueError("cannot infer fields from empty rows")
    result: list[str] = []
    observed: set[str] = set()
    for row in rows:
        for key in row:
            if key not in observed:
                observed.add(key)
                result.append(key)
    return tuple(result)


def run_locality_regime_analysis(
    *,
    repository_root: Path,
    formal_directory: Path,
    rd_128_256_directory: Path,
    rd_256_512_directory: Path,
    replication_directory: Path,
    output_directory: Path,
    bootstrap_repetitions: int = 2000,
    bootstrap_seed: int = 73170001,
) -> dict[str, Any]:
    repository_root = repository_root.resolve(strict=True)
    formal_directory = formal_directory.resolve(strict=True)
    rd_128_256_directory = rd_128_256_directory.resolve(strict=True)
    rd_256_512_directory = rd_256_512_directory.resolve(strict=True)
    replication_directory = replication_directory.resolve(strict=True)
    output_directory = output_directory.resolve()
    if output_directory.exists():
        raise FileExistsError(output_directory)
    if bootstrap_repetitions < 100:
        raise ValueError("at least 100 bootstrap repetitions are required")
    formal_result = json.loads(
        (formal_directory / "pipeline_result.json").read_text(encoding="utf-8")
    )
    replication_result = json.loads(
        (replication_directory / "pipeline_result.json").read_text(
            encoding="utf-8"
        )
    )
    if (
        formal_result.get("c1_status") != "NOT_SUPPORTED"
        or formal_result.get("c2_status") != "NOT_SUPPORTED"
        or formal_result.get("fresh_truth_accessed") is not False
        or replication_result.get("verdict") != "SUPPORTED"
        or replication_result.get("fresh_truth_accessed") is not False
    ):
        raise RuntimeError("upstream verdict or truth boundary changed")
    output_directory.mkdir(parents=True)
    c1_rows: list[dict[str, Any]] = []
    replication_flips: list[dict[str, Any]] = []
    for pair_path, summary_path, source_id, tier, input_set in (
        (
            formal_directory / "fixed_candidate_convergence.csv",
            formal_directory / "fixed_candidate_cell_summary.csv",
            "formal_frozen",
            "FORMAL_FROZEN",
            "original_480",
        ),
        (
            rd_128_256_directory / "rd_grid_extension_pairs.csv",
            rd_128_256_directory / "rd_grid_extension_cell_summary.csv",
            "exploratory_rd_128_256",
            "POST_ADJUDICATION_EXPLORATORY",
            "original_rd_240",
        ),
        (
            rd_256_512_directory / "rd_grid_extension_pairs.csv",
            rd_256_512_directory / "rd_grid_extension_cell_summary.csv",
            "exploratory_rd_256_512",
            "POST_ADJUDICATION_EXPLORATORY",
            "original_rd_240",
        ),
        (
            replication_directory / "rd_replication_pairs.csv",
            replication_directory / "rd_replication_cell_summary.csv",
            "prospective_rd_256_512",
            "PROSPECTIVE_FRESH_REPLICATION",
            "replication_rd_240",
        ),
    ):
        summaries, flips = summarize_c1_source(
            pair_path=pair_path,
            summary_path=summary_path,
            source_id=source_id,
            evidence_tier=tier,
            input_set=input_set,
        )
        c1_rows.extend(summaries)
        replication_flips.extend(flips)

    refinement_orders: list[dict[str, Any]] = []
    for cell_id in sorted(
        {
            str(row["cell_id"])
            for row in c1_rows
            if row["pde"] == "reaction_diffusion"
            and row["input_set"] == "original_rd_240"
        }
    ):
        values = sorted(
            [
                row
                for row in c1_rows
                if row["cell_id"] == cell_id
                and row["input_set"] == "original_rd_240"
            ],
            key=lambda row: int(row["coarse_grid"]),
        )
        for previous, current in zip(values[:-1], values[1:], strict=True):
            refinement_orders.append(
                {
                    "cell_id": cell_id,
                    "previous_transition": (
                        f"{previous['coarse_grid']}->{previous['fine_grid']}"
                    ),
                    "current_transition": (
                        f"{current['coarse_grid']}->{current['fine_grid']}"
                    ),
                    "median_discrepancy_order": math.log2(
                        float(previous["registered_input_median_discrepancy"])
                        / float(current["registered_input_median_discrepancy"])
                    ),
                    "p95_discrepancy_order": math.log2(
                        float(previous["registered_input_p95_discrepancy"])
                        / float(current["registered_input_p95_discrepancy"])
                    ),
                    "previous_pair_flip_rate": (
                        float(previous["pair_flip_count"])
                        / float(previous["non_tie_pair_count"])
                    ),
                    "current_pair_flip_rate": (
                        float(current["pair_flip_count"])
                        / float(current["non_tie_pair_count"])
                    ),
                }
            )
    if len(refinement_orders) != 12:
        raise RuntimeError(
            "the four-cell reaction-diffusion refinement chain must contain "
            "three observed-order transitions per cell"
        )

    c2 = analyze_c2(
        formal_directory=formal_directory,
        bootstrap_repetitions=bootstrap_repetitions,
        bootstrap_seed=bootstrap_seed,
    )
    output_tables: dict[str, Sequence[Mapping[str, Any]]] = {
        "c1_transition_distributions.csv": c1_rows,
        "c1_refinement_orders.csv": refinement_orders,
        "c1_replication_flips.csv": replication_flips,
        "c2_cell_metrics.csv": c2["cell_metrics"],
        "c2_architecture_metrics.csv": c2["architecture_metrics"],
        "c2_rho_distribution.csv": c2["rho_distribution"],
        "c2_rho_fixed_bins.csv": c2["fixed_bins"],
        "c2_rho_cell_quartiles.csv": c2["quartile_rows"],
        "c2_threshold_scan.csv": c2["threshold_rows"],
        "c2_combination_folds.csv": c2["fold_rows"],
    }
    for name, rows in output_tables.items():
        _write_csv(
            output_directory / name,
            rows,
            _csv_fields(rows),
        )
    enriched_fields = (
        "pde",
        "input_id",
        "input_stratum",
        "cell_id",
        "pair_id",
        "diagnostic_flip",
        "gap_h",
        "gap_H",
        "pair_margin_h",
        "actual_gap_change",
        "first_order_gap_drift",
        "linearization_remainder",
        "rank_active_fragility",
        "inverse_margin",
        "combination_score",
        "rho_total",
        "rho_centered",
        "rho_common_diagnostic_mismatch",
        "rho_relative",
        "rho_error_vector",
        "rho_tangential",
        "rho_normal",
        "candidate_spread",
        "total_drift",
        "centered_drift",
        "common_diagnostic_mismatch",
        "relative_candidate_diagnostic_drift",
        "baseline_diagnostic_candidate_scale",
        "relative_error_vector_drift",
        "common_fraction_of_total",
    )
    _write_csv(
        output_directory / "c2_enriched_pairs.csv",
        c2["enriched_rows"],
        enriched_fields,
    )
    summary = {
        "schema": "fresh-locality-regime-detail-audit-v1",
        "status": "COMPLETE",
        "evidence_class": "POST_ADJUDICATION_EXPLORATORY_DETAIL_AUDIT",
        "formal_c1_status": "NOT_SUPPORTED",
        "formal_c2_status": "NOT_SUPPORTED",
        "refined_rd_replication_status": "SUPPORTED",
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "bootstrap_repetitions": bootstrap_repetitions,
        "bootstrap_seed": bootstrap_seed,
        "c1_transition_row_count": len(c1_rows),
        "c1_replication_flip_count": len(replication_flips),
        "c1_replication_strict_sign_reversal_count": sum(
            bool(row["strict_sign_reversal"]) for row in replication_flips
        ),
        "c1_replication_tolerance_transition_count": sum(
            bool(row["tolerance_transition"]) for row in replication_flips
        ),
        "c2_pair_count": len(c2["enriched_rows"]),
        "c2_correlations": c2["correlations"],
        "upstream": {
            "formal_directory": str(formal_directory),
            "formal_pipeline_result_sha256": _sha256(
                formal_directory / "pipeline_result.json"
            ),
            "formal_adjudication_manifest_sha256": _sha256(
                formal_directory / "adjudication/artifact_manifest.json"
            ),
            "rd_128_256_directory": str(rd_128_256_directory),
            "rd_128_256_manifest_sha256": _sha256(
                rd_128_256_directory / "artifact_manifest.json"
            ),
            "rd_256_512_directory": str(rd_256_512_directory),
            "rd_256_512_manifest_sha256": _sha256(
                rd_256_512_directory / "artifact_manifest.json"
            ),
            "replication_directory": str(replication_directory),
            "replication_manifest_sha256": _sha256(
                replication_directory / "artifact_manifest.json"
            ),
        },
        "analysis_source_sha256": _sha256(
            repository_root / "src/opproprank/locality_regime_analysis.py"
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
        "schema": "fresh-locality-regime-detail-artifact-manifest-v1",
        "files": files,
        "aggregate_sha256": _canonical_sha256(files),
    }
    _write_json(output_directory / "artifact_manifest.json", manifest)
    return summary


__all__ = [
    "bootstrap_metric_intervals",
    "grouped_oof_combination",
    "load_locality_records",
    "reconstruct_centered_scores",
    "run_locality_regime_analysis",
    "summarize_c1_source",
]
