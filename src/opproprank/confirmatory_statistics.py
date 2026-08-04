"""Frozen statistical primitives for the fresh validation study.

The functions here define the executable meaning of the R061 C1/C2
pre-registration.  Deployment inputs, not candidate pairs, are the
resampling unit.  A sampled ``(pde, input_id)`` cluster always carries every
candidate-bundle cell and every pair record for that PDE input.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit
from scipy.stats import beta as beta_distribution
from scipy.stats import rankdata


STATISTICS_CONTRACT = "opproprank.confirmatory_statistics_v1"
ADJUDICATION_SCHEMA = "fresh-validation-adjudication-v1"
CONSTRUCTION_CONTRACT = "construct_diagnostic_pair_table_v1"
PRETRUTH_DIAGNOSTIC_SCHEMA = "fresh-validation-pretruth-diagnostic-v1"
PRETRUTH_MANIFEST_SCHEMA = "fresh-validation-pretruth-artifact-manifest-v1"
ADJUDICATION_MANIFEST_SCHEMA = (
    "fresh-validation-adjudication-artifact-manifest-v1"
)
PRETRUTH_METADATA_NAME = "pretruth_diagnostic.json"
PRETRUTH_ARRAY_KEYS = frozenset(
    {
        "input_id",
        "input_stratum",
        "cell_id",
        "scenario",
        "coarse_grid",
        "fine_grid",
        "candidate_ids",
        "diagnostic_task_estimate_h",
        "diagnostic_task_estimate_H",
        "candidate_task_outputs_h",
        "candidate_task_outputs_H",
        "quadrature_weights",
    }
)
FROZEN_PDES = ("burgers", "reaction_diffusion")
FROZEN_INPUT_STRATA = (
    "fresh_ood_frequency",
    "fresh_ood_parameter",
    "fresh_ood_combined",
)
FROZEN_STRATA = tuple(
    (pde, stratum)
    for pde in FROZEN_PDES
    for stratum in FROZEN_INPUT_STRATA
)
FROZEN_CELLS_BY_PDE = {
    pde: tuple(
        f"{pde}:{architecture}:{ensemble}"
        for architecture in ("fno", "cno")
        for ensemble in ("e1", "e2")
    )
    for pde in FROZEN_PDES
}
FROZEN_C1_TRANSITIONS = {
    "burgers": ((48, 96), (96, 192), (192, 384)),
    "reaction_diffusion": ((32, 64), (64, 128)),
}
FROZEN_C2_TRANSITIONS = {
    "burgers": (48, 384),
    "reaction_diffusion": (32, 128),
}
FROZEN_INPUTS_PER_STRATUM = 80
FROZEN_CANDIDATES_PER_CELL = 8
FROZEN_PAIRS_PER_CELL = 28
DIAGNOSTIC_ABSOLUTE_FLOOR = 1.0e-10
DIAGNOSTIC_RELATIVE_FACTOR = 1.0e-8
C1_CRITERIA = frozenset(
    {
        "all_finest_top1_flip_counts_zero",
        "all_finest_non_tie_pair_flip_rates_below_0_001",
        "all_finest_input_event_upper_bounds_below_0_05",
        "minimum_six_cells_decline_in_both_statistics",
        "no_cell_statistic_increases_over_20_percent",
        "minimum_228_valid_discrepancy_inputs_per_cell_transition",
    }
)
C2_EVENT_GATES = frozenset(
    {
        "minimum_pooled_flips_pass",
        "minimum_distinct_flip_inputs_pass",
        "minimum_supported_cells_pass",
    }
)
C2_CRITERIA = frozenset(
    {
        "point_delta_auroc_at_least_0_02",
        "delta_auroc_one_sided_95_lower_strictly_positive",
        "minimum_six_cells_positive_delta",
        "no_cell_delta_below_minus_0_02",
        "conditional_active_coefficient_lower_strictly_positive",
        "primary_point_auroc_not_below_total_drift",
        "minimum_9500_valid_delta_bootstrap_replicates",
        "minimum_9500_valid_conditional_bootstrap_replicates",
    }
)
FloatArray = NDArray[np.float64]
IntegerArray = NDArray[np.int64]
BooleanArray = NDArray[np.bool_]


def _finite_vector(values: ArrayLike, *, name: str) -> FloatArray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector")
    return result


def _optional_finite(value: float) -> float | None:
    resolved = float(value)
    return resolved if np.isfinite(resolved) else None


def _binary_labels(values: ArrayLike) -> IntegerArray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError("labels must be a vector")
    if raw.dtype == np.bool_:
        return raw.astype(np.int64)
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("labels must be Boolean or integer")
    result = raw.astype(np.int64)
    if not np.all((result == 0) | (result == 1)):
        raise ValueError("labels must be binary")
    return result


def mann_whitney_auroc(labels: ArrayLike, scores: ArrayLike) -> float:
    """AUROC with half credit for score ties; undefined classes return NaN."""

    y = _binary_labels(labels)
    s = _finite_vector(scores, name="scores")
    if y.size != s.size or y.size < 1:
        raise ValueError("labels and scores must have equal nonzero length")
    positives = int(np.sum(y))
    negatives = int(y.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    positive_rank_sum = float(np.sum(ranks[y == 1]))
    statistic = positive_rank_sum - positives * (positives + 1) / 2.0
    return float(statistic / (positives * negatives))


def grouped_average_precision(labels: ArrayLike, scores: ArrayLike) -> float:
    """Average precision with all equal-score records entering as one group."""

    y = _binary_labels(labels)
    s = _finite_vector(scores, name="scores")
    if y.size != s.size or y.size < 1:
        raise ValueError("labels and scores must have equal nonzero length")
    positive_count = int(np.sum(y))
    if positive_count == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ordered_scores = s[order]
    ordered_labels = y[order]
    boundaries = np.flatnonzero(
        np.r_[ordered_scores[1:] != ordered_scores[:-1], True]
    )
    cumulative_true = np.cumsum(ordered_labels)
    cumulative_total = np.arange(1, y.size + 1)
    true_at_threshold = cumulative_true[boundaries]
    total_at_threshold = cumulative_total[boundaries]
    recall = true_at_threshold / positive_count
    precision = true_at_threshold / total_at_threshold
    recall_increment = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_increment * precision))


def clopper_pearson_one_sided_upper(
    event_count: int,
    trial_count: int,
    *,
    confidence: float = 0.95,
) -> float:
    if (
        type(event_count) is not int
        or type(trial_count) is not int
        or trial_count < 1
        or event_count < 0
        or event_count > trial_count
    ):
        raise ValueError("event/trial counts are invalid")
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if event_count == trial_count:
        return 1.0
    return float(
        beta_distribution.ppf(
            confidence,
            event_count + 1,
            trial_count - event_count,
        )
    )


@dataclass(frozen=True)
class C1CellDiscrepancy:
    cell_id: str
    valid_input_count: int
    excluded_all_tie_input_count: int
    median: float
    p95: float
    per_input_medians: FloatArray


def c1_cell_gap_discrepancy(
    *,
    cell_id: str,
    input_ids: Sequence[str],
    gap_h: ArrayLike,
    gap_H: ArrayLike,
    diagnostic_label_tolerance_hH: ArrayLike,
    either_endpoint_non_tie: ArrayLike,
) -> C1CellDiscrepancy:
    """Aggregate pair discrepancy by pair→input→cell, never by raw pairs."""

    if type(cell_id) is not str or not cell_id:
        raise ValueError("cell_id must be a nonempty string")
    identifiers = np.asarray(input_ids, dtype=str)
    coarse = _finite_vector(gap_h, name="gap_h")
    fine = _finite_vector(gap_H, name="gap_H")
    tolerance = _finite_vector(
        diagnostic_label_tolerance_hH,
        name="diagnostic_label_tolerance_hH",
    )
    non_tie = np.asarray(either_endpoint_non_tie)
    if non_tie.ndim != 1 or non_tie.dtype != np.bool_:
        raise ValueError("either_endpoint_non_tie must be a Boolean vector")
    size = coarse.size
    if not (
        identifiers.ndim == 1
        and identifiers.size == size
        and fine.size == size
        and tolerance.size == size
        and non_tie.size == size
    ):
        raise ValueError("C1 record vectors must have equal lengths")
    if np.any(tolerance <= 0.0):
        raise ValueError("diagnostic tolerances must be positive")
    discrepancy = np.abs(fine - coarse) / np.maximum(
        np.abs(coarse),
        tolerance,
    )
    medians: list[float] = []
    excluded = 0
    for identifier in sorted(set(identifiers.tolist())):
        mask = (identifiers == identifier) & non_tie
        if not np.any(mask):
            excluded += 1
            continue
        medians.append(float(np.median(discrepancy[mask])))
    values = np.asarray(medians, dtype=np.float64)
    if values.size == 0:
        median = float("nan")
        p95 = float("nan")
    else:
        median = float(np.quantile(values, 0.50, method="linear"))
        p95 = float(np.quantile(values, 0.95, method="linear"))
    return C1CellDiscrepancy(
        cell_id=cell_id,
        valid_input_count=int(values.size),
        excluded_all_tie_input_count=excluded,
        median=median,
        p95=p95,
        per_input_medians=values,
    )


def _group_inverse(values: Sequence[str]) -> tuple[NDArray[np.str_], IntegerArray]:
    array = np.asarray(values, dtype=str)
    if array.ndim != 1 or array.size < 1:
        raise ValueError("group labels must be a nonempty vector")
    unique, inverse = np.unique(array, return_inverse=True)
    return unique, inverse.astype(np.int64)


def within_group_average_tie_percentile(
    values: ArrayLike,
    groups: Sequence[str],
) -> FloatArray:
    scores = _finite_vector(values, name="values")
    _, inverse = _group_inverse(groups)
    if inverse.size != scores.size:
        raise ValueError("values and groups must have equal length")
    result = np.empty_like(scores)
    for group_index in np.unique(inverse):
        mask = inverse == group_index
        count = int(np.sum(mask))
        if count == 1:
            result[mask] = 0.5
        else:
            result[mask] = (
                rankdata(scores[mask], method="average") - 1.0
            ) / (count - 1)
    return result


def within_group_margin_decile(
    absolute_margin: ArrayLike,
    groups: Sequence[str],
) -> IntegerArray:
    margin = _finite_vector(absolute_margin, name="absolute_margin")
    if np.any(margin < 0.0):
        raise ValueError("absolute margins must be nonnegative")
    _, inverse = _group_inverse(groups)
    if inverse.size != margin.size:
        raise ValueError("margins and groups must have equal length")
    result = np.empty(margin.size, dtype=np.int64)
    probabilities = np.arange(1, 10, dtype=np.float64) / 10.0
    for group_index in np.unique(inverse):
        mask = inverse == group_index
        edges = np.quantile(
            margin[mask],
            probabilities,
            method="linear",
        )
        result[mask] = np.clip(
            np.searchsorted(edges, margin[mask], side="right"),
            0,
            9,
        )
    return result


@dataclass(frozen=True)
class RidgeLogisticResult:
    coefficient: float
    converged: bool
    iterations: int
    parameter_vector: FloatArray


def _conditional_design(
    *,
    active_percentile: FloatArray,
    margin_decile: IntegerArray,
    cell_ids: Sequence[str],
) -> tuple[FloatArray, int]:
    cells, cell_inverse = _group_inverse(cell_ids)
    if not (
        active_percentile.size
        == margin_decile.size
        == cell_inverse.size
    ):
        raise ValueError("conditional-model vectors must have equal length")
    if np.any((margin_decile < 0) | (margin_decile > 9)):
        raise ValueError("margin deciles must lie in 0,...,9")
    columns = [np.ones(active_percentile.size, dtype=np.float64)]
    for index in range(1, cells.size):
        columns.append((cell_inverse == index).astype(np.float64))
    for decile in range(1, 10):
        columns.append((margin_decile == decile).astype(np.float64))
    columns.append(active_percentile)
    matrix = np.column_stack(columns)
    return matrix, matrix.shape[1] - 1


def fit_margin_conditioned_active_logistic(
    *,
    labels: ArrayLike,
    absolute_gap_drift: ArrayLike,
    absolute_margin: ArrayLike,
    cell_ids: Sequence[str],
    ridge_penalty: float = 1.0e-6,
    maximum_iterations: int = 100,
    coefficient_tolerance: float = 1.0e-10,
) -> RidgeLogisticResult:
    """Ridge IRLS with cell and margin-decile fixed effects."""

    y = _binary_labels(labels).astype(np.float64)
    active = _finite_vector(absolute_gap_drift, name="absolute_gap_drift")
    margin = _finite_vector(absolute_margin, name="absolute_margin")
    if not (
        y.size == active.size == margin.size == len(cell_ids)
        and y.size > 0
    ):
        raise ValueError("conditional-model inputs must have equal nonzero length")
    if np.all(y == y[0]):
        return RidgeLogisticResult(
            coefficient=float("nan"),
            converged=False,
            iterations=0,
            parameter_vector=np.full(1, np.nan),
        )
    if (
        not np.isfinite(ridge_penalty)
        or ridge_penalty <= 0.0
        or type(maximum_iterations) is not int
        or maximum_iterations < 1
        or not np.isfinite(coefficient_tolerance)
        or coefficient_tolerance <= 0.0
    ):
        raise ValueError("ridge IRLS tuning parameters are invalid")
    active_percentile = within_group_average_tie_percentile(
        active,
        cell_ids,
    )
    margin_decile = within_group_margin_decile(margin, cell_ids)
    design, active_index = _conditional_design(
        active_percentile=active_percentile,
        margin_decile=margin_decile,
        cell_ids=cell_ids,
    )
    parameters = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge_penalty
    penalty[0, 0] = 0.0
    converged = False
    iterations = 0
    for iteration in range(1, maximum_iterations + 1):
        probability = expit(design @ parameters)
        weights = np.maximum(
            probability * (1.0 - probability),
            1.0e-12,
        )
        information = design.T @ (weights[:, None] * design) + penalty
        gradient = design.T @ (y - probability) - penalty @ parameters
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError:
            break
        parameters += step
        iterations = iteration
        if float(np.max(np.abs(step))) <= coefficient_tolerance:
            converged = True
            break
    coefficient = (
        float(parameters[active_index]) if converged else float("nan")
    )
    return RidgeLogisticResult(
        coefficient=coefficient,
        converged=converged,
        iterations=iterations,
        parameter_vector=parameters,
    )


@dataclass(frozen=True)
class ClusterTable:
    strata: tuple[tuple[str, str], ...]
    row_indices_by_stratum_cluster: tuple[
        tuple[IntegerArray, ...],
        ...,
    ]


def build_stratified_input_clusters(
    *,
    pdes: Sequence[str],
    input_ids: Sequence[str],
    input_strata: Sequence[str],
    expected_clusters_per_stratum: int | None = None,
    expected_rows_per_cluster: int | None = None,
    expected_strata: Sequence[tuple[str, str]] | None = None,
) -> ClusterTable:
    pde = np.asarray(pdes, dtype=str)
    identifier = np.asarray(input_ids, dtype=str)
    stratum = np.asarray(input_strata, dtype=str)
    if not (
        pde.ndim == identifier.ndim == stratum.ndim == 1
        and pde.size == identifier.size == stratum.size
        and pde.size > 0
    ):
        raise ValueError("cluster metadata vectors must have equal nonzero length")
    cluster_to_rows: dict[tuple[str, str], list[int]] = {}
    cluster_to_stratum: dict[tuple[str, str], tuple[str, str]] = {}
    for row, (pde_value, identifier_value, stratum_value) in enumerate(
        zip(pde, identifier, stratum, strict=True)
    ):
        cluster = (str(pde_value), str(identifier_value))
        group = (str(pde_value), str(stratum_value))
        existing = cluster_to_stratum.setdefault(cluster, group)
        if existing != group:
            raise ValueError("one (pde,input_id) cluster belongs to multiple strata")
        cluster_to_rows.setdefault(cluster, []).append(row)
    if expected_rows_per_cluster is not None:
        if (
            type(expected_rows_per_cluster) is not int
            or expected_rows_per_cluster < 1
        ):
            raise ValueError(
                "expected_rows_per_cluster must be a positive integer"
            )
        for cluster, rows in cluster_to_rows.items():
            if len(rows) != expected_rows_per_cluster:
                raise ValueError(
                    f"cluster {cluster} contains {len(rows)} rows, expected "
                    f"{expected_rows_per_cluster}"
                )
    strata = tuple(sorted(set(cluster_to_stratum.values())))
    if expected_strata is not None:
        frozen_strata = tuple(sorted(expected_strata))
        if strata != frozen_strata:
            raise ValueError(
                f"observed bootstrap strata {strata} do not equal the "
                f"registered domain {frozen_strata}"
            )
    rows_by_stratum: list[tuple[IntegerArray, ...]] = []
    for group in strata:
        clusters = sorted(
            cluster
            for cluster, observed_group in cluster_to_stratum.items()
            if observed_group == group
        )
        if (
            expected_clusters_per_stratum is not None
            and len(clusters) != expected_clusters_per_stratum
        ):
            raise ValueError(
                f"stratum {group} contains {len(clusters)} clusters, "
                f"expected {expected_clusters_per_stratum}"
            )
        rows_by_stratum.append(
            tuple(
                np.asarray(cluster_to_rows[cluster], dtype=np.int64)
                for cluster in clusters
            )
        )
    return ClusterTable(
        strata=strata,
        row_indices_by_stratum_cluster=tuple(rows_by_stratum),
    )


def validate_candidate_bundle_cluster_payload(
    *,
    pdes: Sequence[str],
    input_ids: Sequence[str],
    cell_ids: Sequence[str],
    pair_ids: Sequence[str],
    expected_cells_per_pde: int = 4,
    expected_pairs_per_cell: int = 28,
    expected_cells_by_pde: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Require every input cluster to contain the complete 4×28 bundle."""

    pde = np.asarray(pdes, dtype=str)
    identifier = np.asarray(input_ids, dtype=str)
    cell = np.asarray(cell_ids, dtype=str)
    pair = np.asarray(pair_ids, dtype=str)
    if not (
        pde.ndim == identifier.ndim == cell.ndim == pair.ndim == 1
        and pde.size == identifier.size == cell.size == pair.size
        and pde.size > 0
    ):
        raise ValueError("candidate-bundle payload vectors must align")
    if (
        type(expected_cells_per_pde) is not int
        or expected_cells_per_pde < 1
        or type(expected_pairs_per_cell) is not int
        or expected_pairs_per_cell < 1
    ):
        raise ValueError("candidate-bundle expected dimensions are invalid")
    reference_cells: dict[str, tuple[str, ...]] = {}
    reference_pairs: dict[tuple[str, str], tuple[str, ...]] = {}
    clusters = sorted(set(zip(pde.tolist(), identifier.tolist(), strict=True)))
    if expected_cells_by_pde is not None:
        observed_pdes = set(pde.tolist())
        if observed_pdes != set(expected_cells_by_pde):
            raise ValueError(
                "candidate-bundle PDE domain does not equal the registered "
                "two-PDE domain"
            )
    for pde_value, identifier_value in clusters:
        cluster_mask = (pde == pde_value) & (identifier == identifier_value)
        observed_cells = tuple(sorted(set(cell[cluster_mask].tolist())))
        if len(observed_cells) != expected_cells_per_pde:
            raise ValueError(
                f"cluster {(pde_value, identifier_value)} contains "
                f"{len(observed_cells)} cells, expected "
                f"{expected_cells_per_pde}"
            )
        if expected_cells_by_pde is not None:
            registered_cells = tuple(
                sorted(expected_cells_by_pde[pde_value])
            )
            if observed_cells != registered_cells:
                raise ValueError(
                    f"cluster {(pde_value, identifier_value)} cells "
                    "do not equal the registered architecture/ensemble cells"
                )
        previous_cells = reference_cells.setdefault(
            pde_value,
            observed_cells,
        )
        if previous_cells != observed_cells:
            raise ValueError("candidate-bundle cell identities vary by input")
        for cell_value in observed_cells:
            mask = cluster_mask & (cell == cell_value)
            observed_pairs = pair[mask].tolist()
            if (
                len(observed_pairs) != expected_pairs_per_cell
                or len(set(observed_pairs)) != expected_pairs_per_cell
            ):
                raise ValueError(
                    f"cluster {(pde_value, identifier_value, cell_value)} "
                    "does not contain each candidate pair exactly once"
                )
            pair_tuple = tuple(sorted(observed_pairs))
            key = (pde_value, cell_value)
            previous_pairs = reference_pairs.setdefault(key, pair_tuple)
            if previous_pairs != pair_tuple:
                raise ValueError(
                    "candidate-pair identities vary across input clusters"
                )


def stratified_cluster_bootstrap_indices(
    table: ClusterTable,
    *,
    replicates: int,
    seed: int,
) -> Iterator[IntegerArray]:
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if type(seed) is not int or seed < 1:
        raise ValueError("seed must be a positive integer")
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        sampled_rows: list[IntegerArray] = []
        for clusters in table.row_indices_by_stratum_cluster:
            count = len(clusters)
            if count < 1:
                raise ValueError("bootstrap strata must be nonempty")
            draws = rng.integers(0, count, size=count)
            sampled_rows.extend(clusters[int(index)] for index in draws)
        yield np.concatenate(sampled_rows)


@dataclass(frozen=True)
class DeltaAurocBootstrap:
    point_delta: float
    lower_bound: float
    valid_replicates: int
    requested_replicates: int
    replicate_values: FloatArray


@dataclass(frozen=True)
class ConditionalCoefficientBootstrap:
    point_coefficient: float
    lower_bound: float
    valid_replicates: int
    requested_replicates: int
    replicate_values: FloatArray


def clustered_delta_auroc(
    *,
    labels: ArrayLike,
    primary_scores: ArrayLike,
    baseline_scores: ArrayLike,
    pdes: Sequence[str],
    input_ids: Sequence[str],
    input_strata: Sequence[str],
    cell_ids: Sequence[str],
    pair_ids: Sequence[str],
    replicates: int = 10000,
    seed: int = 73190001,
    lower_quantile: float = 0.05,
    minimum_valid_replicates: int = 9500,
    expected_clusters_per_stratum: int | None = 80,
    expected_cells_per_pde: int = 4,
    expected_pairs_per_cell: int = 28,
    expected_strata: Sequence[tuple[str, str]] | None = FROZEN_STRATA,
    expected_cells_by_pde: Mapping[str, Sequence[str]] | None = (
        FROZEN_CELLS_BY_PDE
    ),
) -> DeltaAurocBootstrap:
    y = _binary_labels(labels)
    primary = _finite_vector(primary_scores, name="primary_scores")
    baseline = _finite_vector(baseline_scores, name="baseline_scores")
    if not (
        y.size
        == primary.size
        == baseline.size
        == len(pdes)
        == len(input_ids)
        == len(input_strata)
        == len(cell_ids)
        == len(pair_ids)
    ):
        raise ValueError("clustered AUROC vectors must have equal length")
    validate_candidate_bundle_cluster_payload(
        pdes=pdes,
        input_ids=input_ids,
        cell_ids=cell_ids,
        pair_ids=pair_ids,
        expected_cells_per_pde=expected_cells_per_pde,
        expected_pairs_per_cell=expected_pairs_per_cell,
        expected_cells_by_pde=expected_cells_by_pde,
    )
    table = build_stratified_input_clusters(
        pdes=pdes,
        input_ids=input_ids,
        input_strata=input_strata,
        expected_clusters_per_stratum=expected_clusters_per_stratum,
        expected_rows_per_cluster=(
            expected_cells_per_pde * expected_pairs_per_cell
        ),
        expected_strata=expected_strata,
    )
    point_delta = mann_whitney_auroc(y, primary) - mann_whitney_auroc(
        y,
        baseline,
    )
    values: list[float] = []
    for indices in stratified_cluster_bootstrap_indices(
        table,
        replicates=replicates,
        seed=seed,
    ):
        primary_auc = mann_whitney_auroc(y[indices], primary[indices])
        baseline_auc = mann_whitney_auroc(y[indices], baseline[indices])
        delta = primary_auc - baseline_auc
        if np.isfinite(delta):
            values.append(float(delta))
    result = np.asarray(values, dtype=np.float64)
    if result.size < minimum_valid_replicates:
        lower_bound = float("nan")
    else:
        lower_bound = float(
            np.quantile(result, lower_quantile, method="linear")
        )
    return DeltaAurocBootstrap(
        point_delta=float(point_delta),
        lower_bound=lower_bound,
        valid_replicates=int(result.size),
        requested_replicates=replicates,
        replicate_values=result,
    )


def clustered_conditional_active_coefficient(
    *,
    labels: ArrayLike,
    absolute_gap_drift: ArrayLike,
    absolute_margin: ArrayLike,
    cell_ids: Sequence[str],
    pdes: Sequence[str],
    input_ids: Sequence[str],
    input_strata: Sequence[str],
    pair_ids: Sequence[str],
    replicates: int = 10000,
    seed: int = 73190001,
    lower_quantile: float = 0.05,
    minimum_valid_replicates: int = 9500,
    expected_clusters_per_stratum: int | None = 80,
    expected_cells_per_pde: int = 4,
    expected_pairs_per_cell: int = 28,
    expected_strata: Sequence[tuple[str, str]] | None = FROZEN_STRATA,
    expected_cells_by_pde: Mapping[str, Sequence[str]] | None = (
        FROZEN_CELLS_BY_PDE
    ),
) -> ConditionalCoefficientBootstrap:
    """Cluster-bootstrap the pre-registered conditional active coefficient."""

    y = _binary_labels(labels)
    active = _finite_vector(
        absolute_gap_drift,
        name="absolute_gap_drift",
    )
    margin = _finite_vector(absolute_margin, name="absolute_margin")
    size = y.size
    if not (
        size
        == active.size
        == margin.size
        == len(cell_ids)
        == len(pdes)
        == len(input_ids)
        == len(input_strata)
        == len(pair_ids)
        and size > 0
    ):
        raise ValueError(
            "conditional cluster-bootstrap vectors must have equal "
            "nonzero length"
        )
    validate_candidate_bundle_cluster_payload(
        pdes=pdes,
        input_ids=input_ids,
        cell_ids=cell_ids,
        pair_ids=pair_ids,
        expected_cells_per_pde=expected_cells_per_pde,
        expected_pairs_per_cell=expected_pairs_per_cell,
        expected_cells_by_pde=expected_cells_by_pde,
    )
    if (
        not np.isfinite(lower_quantile)
        or not 0.0 < lower_quantile < 1.0
        or type(minimum_valid_replicates) is not int
        or minimum_valid_replicates < 1
        or minimum_valid_replicates > replicates
    ):
        raise ValueError("conditional bootstrap thresholds are invalid")
    table = build_stratified_input_clusters(
        pdes=pdes,
        input_ids=input_ids,
        input_strata=input_strata,
        expected_clusters_per_stratum=expected_clusters_per_stratum,
        expected_rows_per_cluster=(
            expected_cells_per_pde * expected_pairs_per_cell
        ),
        expected_strata=expected_strata,
    )
    point = fit_margin_conditioned_active_logistic(
        labels=y,
        absolute_gap_drift=active,
        absolute_margin=margin,
        cell_ids=cell_ids,
    )
    values: list[float] = []
    cell_array = np.asarray(cell_ids, dtype=str)
    for indices in stratified_cluster_bootstrap_indices(
        table,
        replicates=replicates,
        seed=seed,
    ):
        fitted = fit_margin_conditioned_active_logistic(
            labels=y[indices],
            absolute_gap_drift=active[indices],
            absolute_margin=margin[indices],
            cell_ids=cell_array[indices].tolist(),
        )
        if fitted.converged and np.isfinite(fitted.coefficient):
            values.append(fitted.coefficient)
    result = np.asarray(values, dtype=np.float64)
    if result.size < minimum_valid_replicates:
        lower_bound = float("nan")
    else:
        lower_bound = float(
            np.quantile(result, lower_quantile, method="linear")
        )
    return ConditionalCoefficientBootstrap(
        point_coefficient=point.coefficient,
        lower_bound=lower_bound,
        valid_replicates=int(result.size),
        requested_replicates=replicates,
        replicate_values=result,
    )


_PRETRUTH_PROVENANCE_SEAL = object()


def _is_sha256(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(
            character in "0123456789abcdef"
            for character in value
        )
    )


def _is_git_commit(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 40
        and all(
            character in "0123456789abcdef"
            for character in value
        )
    )


@dataclass(frozen=True, init=False)
class PretruthProvenance:
    artifact_schema: str
    state: str
    artifact_sha256: str
    artifact_directory: str
    protocol_canonical_sha256: str
    git_commit: str
    source_manifest_sha256: str
    input_manifest_sha256: str
    candidate_library_aggregate_sha256: str
    fresh_truth_materialized: bool
    fresh_truth_accessed: bool
    truth_payload_keys_present: bool

    def __init__(
        self,
        *,
        artifact_schema: str,
        state: str,
        artifact_sha256: str,
        artifact_directory: str,
        protocol_canonical_sha256: str,
        git_commit: str,
        source_manifest_sha256: str,
        input_manifest_sha256: str,
        candidate_library_aggregate_sha256: str,
        fresh_truth_materialized: bool,
        fresh_truth_accessed: bool,
        truth_payload_keys_present: bool,
        _seal: object,
    ) -> None:
        if _seal is not _PRETRUTH_PROVENANCE_SEAL:
            raise TypeError(
                "PretruthProvenance can only be created from a verified "
                "PRETRUTH_FROZEN artifact"
            )
        for name, value in locals().copy().items():
            if name not in {"self", "_seal"}:
                object.__setattr__(self, name, value)

    def validate(self) -> None:
        if (
            self.artifact_schema
            != PRETRUTH_DIAGNOSTIC_SCHEMA
            or self.state != "PRETRUTH_FROZEN"
            or type(self.artifact_directory) is not str
            or not Path(self.artifact_directory).is_absolute()
            or not _is_sha256(self.protocol_canonical_sha256)
            or not _is_git_commit(self.git_commit)
            or not _is_sha256(self.source_manifest_sha256)
            or not _is_sha256(self.input_manifest_sha256)
            or not _is_sha256(
                self.candidate_library_aggregate_sha256
            )
            or type(self.fresh_truth_materialized) is not bool
            or self.fresh_truth_materialized
            or type(self.fresh_truth_accessed) is not bool
            or self.fresh_truth_accessed
            or type(self.truth_payload_keys_present) is not bool
            or self.truth_payload_keys_present
            or not _is_sha256(self.artifact_sha256)
        ):
            raise ValueError(
                "rank evaluator requires a hash-bound, truth-free "
                "PRETRUTH_FROZEN artifact"
            )


@dataclass(frozen=True)
class DiagnosticTransitionBundle:
    """Truth-free task outputs for one input/cell/grid transition."""

    pde: str
    input_id: str
    input_stratum: str
    cell_id: str
    scenario: str
    coarse_grid: int
    fine_grid: int
    candidate_ids: tuple[str, ...]
    diagnostic_task_estimate_h: ArrayLike
    diagnostic_task_estimate_H: ArrayLike
    candidate_task_outputs_h: ArrayLike
    candidate_task_outputs_H: ArrayLike
    quadrature_weights: ArrayLike


_CONSTRUCTION_SEAL = object()


@dataclass(frozen=True, init=False)
class ConstructedDiagnosticTable:
    provenance_sha256: str
    pair_records: tuple[dict[str, Any], ...]
    bundle_records: tuple[dict[str, Any], ...]
    construction_contract: str
    content_sha256: str

    def __init__(
        self,
        *,
        provenance_sha256: str,
        pair_records: tuple[dict[str, Any], ...],
        bundle_records: tuple[dict[str, Any], ...],
        construction_contract: str,
        content_sha256: str,
        _seal: object,
    ) -> None:
        if _seal is not _CONSTRUCTION_SEAL:
            raise TypeError(
                "ConstructedDiagnosticTable can only be created by "
                "construct_diagnostic_pair_table"
            )
        object.__setattr__(self, "provenance_sha256", provenance_sha256)
        object.__setattr__(self, "pair_records", pair_records)
        object.__setattr__(self, "bundle_records", bundle_records)
        object.__setattr__(
            self,
            "construction_contract",
            construction_contract,
        )
        object.__setattr__(self, "content_sha256", content_sha256)


def _diagnostic_label(gap: float, tolerance: float) -> int:
    if abs(gap) <= tolerance:
        return 0
    return 1 if gap > 0.0 else -1


def _constructed_table_sha256(
    *,
    provenance_sha256: str,
    pair_records: Sequence[Mapping[str, Any]],
    bundle_records: Sequence[Mapping[str, Any]],
) -> str:
    import hashlib

    payload = {
        "construction_contract": CONSTRUCTION_CONTRACT,
        "provenance_sha256": provenance_sha256,
        "pair_records": pair_records,
        "bundle_records": bundle_records,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _make_constructed_table(
    *,
    provenance_sha256: str,
    pair_records: Sequence[Mapping[str, Any]],
    bundle_records: Sequence[Mapping[str, Any]],
) -> ConstructedDiagnosticTable:
    pairs = tuple(dict(record) for record in pair_records)
    bundles = tuple(dict(record) for record in bundle_records)
    content_sha256 = _constructed_table_sha256(
        provenance_sha256=provenance_sha256,
        pair_records=pairs,
        bundle_records=bundles,
    )
    return ConstructedDiagnosticTable(
        provenance_sha256=provenance_sha256,
        pair_records=pairs,
        bundle_records=bundles,
        construction_contract=CONSTRUCTION_CONTRACT,
        content_sha256=content_sha256,
        _seal=_CONSTRUCTION_SEAL,
    )


def _validate_constructed_table(table: ConstructedDiagnosticTable) -> None:
    if (
        not isinstance(table, ConstructedDiagnosticTable)
        or table.construction_contract != CONSTRUCTION_CONTRACT
        or len(table.provenance_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in table.provenance_sha256
        )
        or len(table.content_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in table.content_sha256
        )
    ):
        raise ValueError("diagnostic table construction contract is invalid")
    replayed = _constructed_table_sha256(
        provenance_sha256=table.provenance_sha256,
        pair_records=table.pair_records,
        bundle_records=table.bundle_records,
    )
    if replayed != table.content_sha256:
        raise ValueError("diagnostic table content hash mismatch")


def _validate_transition_bundle(
    bundle: DiagnosticTransitionBundle,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    if bundle.pde not in FROZEN_PDES:
        raise ValueError("diagnostic bundle PDE is outside the frozen domain")
    if bundle.input_stratum not in FROZEN_INPUT_STRATA:
        raise ValueError("diagnostic bundle stratum is outside the frozen domain")
    if bundle.cell_id not in FROZEN_CELLS_BY_PDE[bundle.pde]:
        raise ValueError("diagnostic bundle cell is outside the frozen domain")
    if bundle.scenario not in {"fixed_candidate", "checkpoint_reinference"}:
        raise ValueError("diagnostic bundle scenario is invalid")
    if (
        type(bundle.input_id) is not str
        or not bundle.input_id
        or type(bundle.coarse_grid) is not int
        or type(bundle.fine_grid) is not int
        or bundle.coarse_grid >= bundle.fine_grid
    ):
        raise ValueError("diagnostic bundle identity/grid fields are invalid")
    if (
        len(bundle.candidate_ids) != FROZEN_CANDIDATES_PER_CELL
        or len(set(bundle.candidate_ids)) != FROZEN_CANDIDATES_PER_CELL
        or any(type(value) is not str or not value for value in bundle.candidate_ids)
    ):
        raise ValueError("diagnostic bundle must contain eight unique candidates")
    q_h = _finite_vector(
        bundle.diagnostic_task_estimate_h,
        name="diagnostic_task_estimate_h",
    )
    q_H = _finite_vector(
        bundle.diagnostic_task_estimate_H,
        name="diagnostic_task_estimate_H",
    )
    candidates_h = np.asarray(
        bundle.candidate_task_outputs_h,
        dtype=np.float64,
    )
    candidates_H = np.asarray(
        bundle.candidate_task_outputs_H,
        dtype=np.float64,
    )
    weights = _finite_vector(
        bundle.quadrature_weights,
        name="quadrature_weights",
    )
    expected_shape = (FROZEN_CANDIDATES_PER_CELL, q_h.size)
    if (
        q_h.size < 1
        or q_H.shape != q_h.shape
        or candidates_h.shape != expected_shape
        or candidates_H.shape != expected_shape
        or weights.shape != q_h.shape
        or not np.all(np.isfinite(candidates_h))
        or not np.all(np.isfinite(candidates_H))
        or np.any(weights <= 0.0)
    ):
        raise ValueError("diagnostic bundle task arrays are incompatible")
    return q_h, q_H, candidates_h, candidates_H, weights


def _strict_json_mapping(data: bytes, *, label: str) -> dict[str, Any]:
    def reject_pairs(
        pairs: Sequence[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"{label} contains non-finite constant {value}")

    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=reject_pairs,
            parse_constant=reject_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot parse {label}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON mapping")
    return value


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _rename_directory_noreplace(source: Path, target: Path) -> None:
    """Atomically publish one complete directory without replacement."""

    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError(
            "atomic no-replace directory publication requires renameat2"
        )
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(target),
        1,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == 17:
            raise FileExistsError(
                f"refusing to overwrite output directory: {target}"
            )
        raise OSError(
            error_number,
            os.strerror(error_number),
            str(target),
        )
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(target.parent, directory_flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_atomic_directory(
    target: Path,
    payloads: Mapping[str, bytes],
) -> Path:
    """Publish an exact file set as one atomic, manifest-last directory."""

    from opproprank.frozen import (
        _assert_no_symlink_components,
        _read_regular_file,
        _safe_atomic_write_bytes,
    )

    absolute = Path(os.path.abspath(os.fspath(target)))
    if (
        absolute.name in {"", ".", ".."}
        or absolute == Path(absolute.anchor)
    ):
        raise ValueError("artifact output directory is unsafe")
    absolute.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(absolute.parent)
    parent_status = os.lstat(absolute.parent)
    if not stat.S_ISDIR(parent_status.st_mode):
        raise ValueError("artifact output parent is not a directory")
    if os.path.lexists(absolute):
        raise FileExistsError(
            f"refusing to overwrite output directory: {absolute}"
        )
    if (
        not payloads
        or list(payloads)[-1] != "artifact_manifest.json"
        or any(
            not name
            or Path(name).name != name
            or name in {".", ".."}
            for name in payloads
        )
    ):
        raise ValueError(
            "artifact payloads must be basename-only and manifest-last"
        )
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{absolute.name}.staging-",
            dir=absolute.parent,
        )
    )
    published = False
    try:
        for name, data in payloads.items():
            _safe_atomic_write_bytes(staging / name, data)
        for name, expected in payloads.items():
            observed = _read_regular_file(
                staging / name,
                label="staged artifact payload",
            )
            if observed.data != expected:
                raise RuntimeError(
                    f"staged artifact replay mismatch: {name}"
                )
        _rename_directory_noreplace(staging, absolute)
        published = True
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)
    return absolute


def _npz_bytes(arrays: Mapping[str, NDArray[Any]]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _bundles_to_npz_bytes(
    bundles: Sequence[DiagnosticTransitionBundle],
) -> bytes:
    validated = [
        (bundle, _validate_transition_bundle(bundle))
        for bundle in bundles
    ]
    if not validated:
        raise ValueError("pretruth PDE bundle collection must be nonempty")
    task_dimensions = {
        arrays[0].size for _, arrays in validated
    }
    if len(task_dimensions) != 1:
        raise ValueError(
            "one PDE pretruth array file must have one task dimension"
        )
    return _npz_bytes(
        {
            "input_id": np.asarray(
                [bundle.input_id for bundle, _ in validated],
                dtype=str,
            ),
            "input_stratum": np.asarray(
                [bundle.input_stratum for bundle, _ in validated],
                dtype=str,
            ),
            "cell_id": np.asarray(
                [bundle.cell_id for bundle, _ in validated],
                dtype=str,
            ),
            "scenario": np.asarray(
                [bundle.scenario for bundle, _ in validated],
                dtype=str,
            ),
            "coarse_grid": np.asarray(
                [bundle.coarse_grid for bundle, _ in validated],
                dtype=np.int64,
            ),
            "fine_grid": np.asarray(
                [bundle.fine_grid for bundle, _ in validated],
                dtype=np.int64,
            ),
            "candidate_ids": np.asarray(
                [bundle.candidate_ids for bundle, _ in validated],
                dtype=str,
            ),
            "diagnostic_task_estimate_h": np.stack(
                [arrays[0] for _, arrays in validated]
            ).astype(np.float64, copy=False),
            "diagnostic_task_estimate_H": np.stack(
                [arrays[1] for _, arrays in validated]
            ).astype(np.float64, copy=False),
            "candidate_task_outputs_h": np.stack(
                [arrays[2] for _, arrays in validated]
            ).astype(np.float64, copy=False),
            "candidate_task_outputs_H": np.stack(
                [arrays[3] for _, arrays in validated]
            ).astype(np.float64, copy=False),
            "quadrature_weights": np.stack(
                [arrays[4] for _, arrays in validated]
            ).astype(np.float64, copy=False),
        }
    )


def write_pretruth_diagnostic_artifact(
    *,
    output_directory: Path,
    bundles: Sequence[DiagnosticTransitionBundle],
    protocol_canonical_sha256: str,
    git_commit: str,
    source_manifest_sha256: str,
    input_manifest_sha256: str,
    candidate_library_aggregate_sha256: str,
) -> Path:
    """Freeze truth-free diagnostic task arrays behind an actual manifest."""

    from opproprank.fresh_protocol import (
        FROZEN_PROTOCOL_CANONICAL_SHA256,
    )

    if (
        protocol_canonical_sha256
        != FROZEN_PROTOCOL_CANONICAL_SHA256
        or not _is_git_commit(git_commit)
        or not _is_sha256(source_manifest_sha256)
        or not _is_sha256(input_manifest_sha256)
        or not _is_sha256(candidate_library_aggregate_sha256)
        or not bundles
    ):
        raise ValueError("pretruth diagnostic evidence identity is invalid")
    grouped: dict[str, list[DiagnosticTransitionBundle]] = {}
    for bundle in bundles:
        _validate_transition_bundle(bundle)
        grouped.setdefault(bundle.pde, []).append(bundle)
    diagnostic_files = {
        pde: f"{pde}_diagnostic_transitions.npz"
        for pde in sorted(grouped)
    }
    metadata = {
        "schema": PRETRUTH_DIAGNOSTIC_SCHEMA,
        "state": "PRETRUTH_FROZEN",
        "protocol_canonical_sha256": protocol_canonical_sha256,
        "git_commit": git_commit,
        "source_manifest_sha256": source_manifest_sha256,
        "input_manifest_sha256": input_manifest_sha256,
        "candidate_library_aggregate_sha256": (
            candidate_library_aggregate_sha256
        ),
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "truth_payload_keys_present": False,
        "diagnostic_files": diagnostic_files,
        "bundle_counts": {
            pde: len(values) for pde, values in sorted(grouped.items())
        },
    }
    payloads: dict[str, bytes] = {
        PRETRUTH_METADATA_NAME: _json_bytes(metadata)
    }
    for pde, filename in diagnostic_files.items():
        payloads[filename] = _bundles_to_npz_bytes(grouped[pde])
    records = [
        {
            "path": name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
        for name, data in payloads.items()
    ]
    manifest = {
        "schema": PRETRUTH_MANIFEST_SCHEMA,
        "files": records,
        "aggregate_sha256": _canonical_sha256(records),
        "publication_rule": (
            "artifact_manifest.json is written last inside a staging "
            "directory and the complete directory is atomically renamed"
        ),
    }
    payloads["artifact_manifest.json"] = _json_bytes(manifest)
    return _publish_atomic_directory(output_directory, payloads)


def _verified_pretruth_payloads(
    artifact_directory: Path,
) -> tuple[dict[str, Any], dict[str, bytes], str, Path]:
    from opproprank.frozen import (
        _assert_no_symlink_components,
        _read_regular_file,
    )

    root = Path(os.path.abspath(os.fspath(artifact_directory)))
    _assert_no_symlink_components(root)
    status = os.lstat(root)
    if not stat.S_ISDIR(status.st_mode):
        raise ValueError("pretruth artifact must be a directory")
    manifest_snapshot = _read_regular_file(
        root / "artifact_manifest.json",
        label="pretruth artifact manifest",
    )
    manifest = _strict_json_mapping(
        manifest_snapshot.data,
        label="pretruth artifact manifest",
    )
    if set(manifest) != {
        "schema",
        "files",
        "aggregate_sha256",
        "publication_rule",
    } or manifest["schema"] != PRETRUTH_MANIFEST_SCHEMA:
        raise ValueError("pretruth artifact manifest schema is invalid")
    records = manifest["files"]
    if not isinstance(records, list) or not records:
        raise ValueError("pretruth artifact file manifest is empty")
    payloads: dict[str, bytes] = {}
    snapshots: dict[str, Any] = {}
    observed_records: list[dict[str, Any]] = []
    for record in records:
        if (
            not isinstance(record, dict)
            or set(record) != {"path", "sha256", "bytes"}
            or type(record["path"]) is not str
            or Path(record["path"]).name != record["path"]
            or record["path"] in {"", ".", "..", "artifact_manifest.json"}
            or not _is_sha256(record["sha256"])
            or type(record["bytes"]) is not int
            or record["bytes"] < 0
            or record["path"] in payloads
        ):
            raise ValueError("pretruth artifact file record is invalid")
        snapshot = _read_regular_file(
            root / record["path"],
            label="pretruth artifact payload",
        )
        if (
            snapshot.sha256 != record["sha256"]
            or snapshot.size != record["bytes"]
        ):
            raise ValueError("pretruth artifact payload digest mismatch")
        payloads[record["path"]] = snapshot.data
        snapshots[record["path"]] = snapshot
        observed_records.append(dict(record))
    if (
        manifest["aggregate_sha256"]
        != _canonical_sha256(observed_records)
        or set(path.name for path in root.iterdir())
        != {*payloads, "artifact_manifest.json"}
        or PRETRUTH_METADATA_NAME not in payloads
    ):
        raise ValueError("pretruth artifact exact file set is invalid")
    metadata = _strict_json_mapping(
        payloads[PRETRUTH_METADATA_NAME],
        label="pretruth diagnostic metadata",
    )
    if _read_regular_file(
        root / "artifact_manifest.json",
        label="pretruth artifact manifest replay",
    ) != manifest_snapshot:
        raise RuntimeError("pretruth artifact manifest changed during load")
    for name, expected in snapshots.items():
        if _read_regular_file(
            root / name,
            label="pretruth artifact payload replay",
        ) != expected:
            raise RuntimeError(
                f"pretruth artifact payload changed during load: {name}"
            )
    return (
        metadata,
        payloads,
        manifest_snapshot.sha256,
        root,
    )


def _load_pretruth_diagnostic_bundles(
    artifact_directory: Path,
) -> tuple[PretruthProvenance, tuple[DiagnosticTransitionBundle, ...]]:
    from opproprank.fresh_protocol import (
        FROZEN_PROTOCOL_CANONICAL_SHA256,
    )

    metadata, payloads, manifest_sha256, root = (
        _verified_pretruth_payloads(artifact_directory)
    )
    expected_metadata_keys = {
        "schema",
        "state",
        "protocol_canonical_sha256",
        "git_commit",
        "source_manifest_sha256",
        "input_manifest_sha256",
        "candidate_library_aggregate_sha256",
        "fresh_truth_materialized",
        "fresh_truth_accessed",
        "truth_payload_keys_present",
        "diagnostic_files",
        "bundle_counts",
    }
    diagnostic_files = metadata.get("diagnostic_files")
    bundle_counts = metadata.get("bundle_counts")
    if (
        set(metadata) != expected_metadata_keys
        or metadata["schema"] != PRETRUTH_DIAGNOSTIC_SCHEMA
        or metadata["state"] != "PRETRUTH_FROZEN"
        or metadata["protocol_canonical_sha256"]
        != FROZEN_PROTOCOL_CANONICAL_SHA256
        or not _is_git_commit(metadata["git_commit"])
        or not _is_sha256(metadata["source_manifest_sha256"])
        or not _is_sha256(metadata["input_manifest_sha256"])
        or not _is_sha256(
            metadata["candidate_library_aggregate_sha256"]
        )
        or metadata["fresh_truth_materialized"] is not False
        or metadata["fresh_truth_accessed"] is not False
        or metadata["truth_payload_keys_present"] is not False
        or not isinstance(diagnostic_files, dict)
        or not diagnostic_files
        or set(diagnostic_files) - set(FROZEN_PDES)
        or not isinstance(bundle_counts, dict)
        or set(bundle_counts) != set(diagnostic_files)
    ):
        raise ValueError(
            "pretruth artifact metadata is not a valid truth-free freeze"
        )
    expected_payload_names = {PRETRUTH_METADATA_NAME}
    bundles: list[DiagnosticTransitionBundle] = []
    for pde, filename in sorted(diagnostic_files.items()):
        if (
            type(filename) is not str
            or filename != f"{pde}_diagnostic_transitions.npz"
            or filename not in payloads
            or type(bundle_counts[pde]) is not int
            or bundle_counts[pde] < 1
        ):
            raise ValueError("pretruth diagnostic file mapping is invalid")
        expected_payload_names.add(filename)
        try:
            archive_context = np.load(
                io.BytesIO(payloads[filename]),
                allow_pickle=False,
            )
        except Exception as error:
            raise ValueError(
                f"cannot load verified pretruth NPZ for {pde}: {error}"
            ) from error
        with archive_context as archive:
            if set(archive.files) != PRETRUTH_ARRAY_KEYS:
                raise ValueError(
                    f"{pde} pretruth NPZ keys are invalid"
                )
            arrays = {key: archive[key] for key in PRETRUTH_ARRAY_KEYS}
        count = bundle_counts[pde]
        vector_names = (
            "input_id",
            "input_stratum",
            "cell_id",
            "scenario",
            "coarse_grid",
            "fine_grid",
        )
        if any(arrays[name].shape != (count,) for name in vector_names):
            raise ValueError(f"{pde} pretruth metadata vectors mismatch")
        if (
            arrays["candidate_ids"].shape
            != (count, FROZEN_CANDIDATES_PER_CELL)
            or arrays["candidate_ids"].dtype.kind not in {"U", "S"}
            or any(
                arrays[name].dtype.kind not in {"U", "S"}
                for name in (
                    "input_id",
                    "input_stratum",
                    "cell_id",
                    "scenario",
                )
            )
            or arrays["coarse_grid"].dtype != np.int64
            or arrays["fine_grid"].dtype != np.int64
        ):
            raise ValueError(f"{pde} pretruth identity arrays are invalid")
        q_h = arrays["diagnostic_task_estimate_h"]
        q_H = arrays["diagnostic_task_estimate_H"]
        candidates_h = arrays["candidate_task_outputs_h"]
        candidates_H = arrays["candidate_task_outputs_H"]
        weights = arrays["quadrature_weights"]
        if (
            q_h.dtype != np.float64
            or q_H.dtype != np.float64
            or candidates_h.dtype != np.float64
            or candidates_H.dtype != np.float64
            or weights.dtype != np.float64
            or q_h.ndim != 2
            or q_h.shape[0] != count
            or q_H.shape != q_h.shape
            or candidates_h.shape
            != (count, FROZEN_CANDIDATES_PER_CELL, q_h.shape[1])
            or candidates_H.shape != candidates_h.shape
            or weights.shape != q_h.shape
            or not all(
                np.all(np.isfinite(array))
                for array in (
                    q_h,
                    q_H,
                    candidates_h,
                    candidates_H,
                    weights,
                )
            )
            or np.any(weights <= 0.0)
        ):
            raise ValueError(f"{pde} pretruth task arrays are invalid")
        for index in range(count):
            bundle = DiagnosticTransitionBundle(
                pde=pde,
                input_id=str(arrays["input_id"][index]),
                input_stratum=str(arrays["input_stratum"][index]),
                cell_id=str(arrays["cell_id"][index]),
                scenario=str(arrays["scenario"][index]),
                coarse_grid=int(arrays["coarse_grid"][index]),
                fine_grid=int(arrays["fine_grid"][index]),
                candidate_ids=tuple(
                    str(value)
                    for value in arrays["candidate_ids"][index]
                ),
                diagnostic_task_estimate_h=q_h[index],
                diagnostic_task_estimate_H=q_H[index],
                candidate_task_outputs_h=candidates_h[index],
                candidate_task_outputs_H=candidates_H[index],
                quadrature_weights=weights[index],
            )
            _validate_transition_bundle(bundle)
            bundles.append(bundle)
    if set(payloads) != expected_payload_names:
        raise ValueError("pretruth artifact contains undeclared payloads")
    provenance = PretruthProvenance(
        artifact_schema=metadata["schema"],
        state=metadata["state"],
        artifact_sha256=manifest_sha256,
        artifact_directory=str(root),
        protocol_canonical_sha256=metadata[
            "protocol_canonical_sha256"
        ],
        git_commit=metadata["git_commit"],
        source_manifest_sha256=metadata["source_manifest_sha256"],
        input_manifest_sha256=metadata["input_manifest_sha256"],
        candidate_library_aggregate_sha256=metadata[
            "candidate_library_aggregate_sha256"
        ],
        fresh_truth_materialized=metadata["fresh_truth_materialized"],
        fresh_truth_accessed=metadata["fresh_truth_accessed"],
        truth_payload_keys_present=metadata["truth_payload_keys_present"],
        _seal=_PRETRUTH_PROVENANCE_SEAL,
    )
    provenance.validate()
    return provenance, tuple(bundles)


def _construct_diagnostic_pair_table_from_bundles(
    bundles: Sequence[DiagnosticTransitionBundle],
    *,
    provenance: PretruthProvenance,
) -> ConstructedDiagnosticTable:
    """Internal construction after artifact bytes and provenance are verified."""

    provenance.validate()
    if not bundles:
        raise ValueError("diagnostic bundle collection must be nonempty")
    pair_records: list[dict[str, Any]] = []
    bundle_records: list[dict[str, Any]] = []
    for bundle in bundles:
        q_h, q_H, candidates_h, candidates_H, weights = (
            _validate_transition_bundle(bundle)
        )
        residual_h = candidates_h - q_h[None, :]
        residual_H = candidates_H - q_H[None, :]
        scores_h = np.einsum(
            "nd,d,nd->n",
            residual_h,
            weights,
            residual_h,
            optimize=True,
        )
        scores_H = np.einsum(
            "nd,d,nd->n",
            residual_H,
            weights,
            residual_H,
            optimize=True,
        )
        score_tolerance_h = (
            DIAGNOSTIC_ABSOLUTE_FLOOR
            + DIAGNOSTIC_RELATIVE_FACTOR
            * max(1.0, float(np.max(np.abs(scores_h))))
        )
        score_tolerance_H = (
            DIAGNOSTIC_ABSOLUTE_FLOOR
            + DIAGNOSTIC_RELATIVE_FACTOR
            * max(1.0, float(np.max(np.abs(scores_H))))
        )
        winner_h = tuple(
            bundle.candidate_ids[index]
            for index in np.flatnonzero(
                scores_h <= float(np.min(scores_h)) + score_tolerance_h
            )
        )
        winner_H = tuple(
            bundle.candidate_ids[index]
            for index in np.flatnonzero(
                scores_H <= float(np.min(scores_H)) + score_tolerance_H
            )
        )
        top1_h = bundle.candidate_ids[int(np.argmin(scores_h))]
        top1_H = bundle.candidate_ids[int(np.argmin(scores_H))]
        drift = candidates_H - candidates_h
        total_candidate_drift_norm = float(
            np.sqrt(
                max(
                    0.0,
                    float(
                        np.einsum(
                            "nd,d,nd->",
                            drift,
                            weights,
                            drift,
                            optimize=True,
                        )
                    ),
                )
            )
        )
        bundle_key = {
            "pde": bundle.pde,
            "input_id": bundle.input_id,
            "input_stratum": bundle.input_stratum,
            "cell_id": bundle.cell_id,
            "scenario": bundle.scenario,
            "coarse_grid": bundle.coarse_grid,
            "fine_grid": bundle.fine_grid,
        }
        bundle_records.append(
            {
                **bundle_key,
                "candidate_ids": bundle.candidate_ids,
                "top1_h": top1_h,
                "top1_H": top1_H,
                "winner_set_h": winner_h,
                "winner_set_H": winner_H,
                "top1_flip": not bool(set(winner_h) & set(winner_H)),
                "total_candidate_drift_norm": total_candidate_drift_norm,
            }
        )
        gaps_h = [
            float(scores_h[right] - scores_h[left])
            for left in range(FROZEN_CANDIDATES_PER_CELL)
            for right in range(left + 1, FROZEN_CANDIDATES_PER_CELL)
        ]
        maximum_absolute_gap_h = max(abs(value) for value in gaps_h)
        pair_index = 0
        eta = q_H - q_h
        for left in range(FROZEN_CANDIDATES_PER_CELL):
            for right in range(left + 1, FROZEN_CANDIDATES_PER_CELL):
                gap_h = gaps_h[pair_index]
                pair_index += 1
                gap_H = float(scores_H[right] - scores_H[left])
                label_tolerance = (
                    DIAGNOSTIC_ABSOLUTE_FLOOR
                    + DIAGNOSTIC_RELATIVE_FACTOR
                    * max(1.0, abs(gap_h), abs(gap_H))
                )
                fragility_denominator = (
                    abs(gap_h)
                    + DIAGNOSTIC_ABSOLUTE_FLOOR
                    + DIAGNOSTIC_RELATIVE_FACTOR
                    * max(1.0, maximum_absolute_gap_h)
                )
                xi_i = drift[left]
                xi_j = drift[right]
                # Exact shared-q first-order term for the squared-Hilbert
                # pair-gap expansion.  The only omitted term is the exact
                # quadratic cross-grid remainder; this is not a Taylor
                # approximation of a separate candidate propagation map.
                first_order = float(
                    2.0
                    * np.sum(
                        weights
                        * (candidates_h[left] - candidates_h[right])
                        * eta
                    )
                    + 2.0
                    * np.sum(weights * (q_h - candidates_h[left]) * xi_i)
                    - 2.0
                    * np.sum(weights * (q_h - candidates_h[right]) * xi_j)
                )
                label_h = _diagnostic_label(gap_h, label_tolerance)
                label_H = _diagnostic_label(gap_H, label_tolerance)
                pair_records.append(
                    {
                        **bundle_key,
                        "pair_id": (
                            f"{bundle.candidate_ids[left]}__"
                            f"{bundle.candidate_ids[right]}"
                        ),
                        "left_candidate": bundle.candidate_ids[left],
                        "right_candidate": bundle.candidate_ids[right],
                        "gap_h": gap_h,
                        "gap_H": gap_H,
                        "diagnostic_label_tolerance_hH": label_tolerance,
                        "diagnostic_label_h": label_h,
                        "diagnostic_label_H": label_H,
                        "either_endpoint_non_tie": (
                            label_h != 0 or label_H != 0
                        ),
                        "diagnostic_flip": label_h != label_H,
                        "pair_margin_h": abs(gap_h),
                        "actual_gap_change": gap_H - gap_h,
                        "first_order_gap_drift": first_order,
                        "linearization_remainder": (
                            gap_H - gap_h - first_order
                        ),
                        "rank_active_fragility": (
                            abs(first_order) / fragility_denominator
                        ),
                        "inverse_margin": 1.0 / fragility_denominator,
                        "total_candidate_drift_norm": (
                            total_candidate_drift_norm
                        ),
                        "directed_crossing_score": (
                            -float(np.sign(gap_h))
                            * first_order
                            / fragility_denominator
                        ),
                    }
                )
    return _make_constructed_table(
        provenance_sha256=provenance.artifact_sha256,
        pair_records=pair_records,
        bundle_records=bundle_records,
    )


def construct_diagnostic_pair_table(
    pretruth_artifact_directory: Path,
    *,
    scenario: str,
    expected_pretruth_artifact_sha256: str,
) -> ConstructedDiagnosticTable:
    """Build frozen statistics only from verified pretruth artifact bytes."""

    if scenario not in {"fixed_candidate", "checkpoint_reinference"}:
        raise ValueError("diagnostic table scenario is invalid")
    if not _is_sha256(expected_pretruth_artifact_sha256):
        raise ValueError(
            "expected pretruth artifact SHA-256 is invalid"
        )
    provenance, bundles = _load_pretruth_diagnostic_bundles(
        pretruth_artifact_directory
    )
    if provenance.artifact_sha256 != expected_pretruth_artifact_sha256:
        raise ValueError(
            "pretruth artifact manifest SHA-256 does not match the "
            "pre-authorized digest"
        )
    selected = tuple(
        bundle for bundle in bundles if bundle.scenario == scenario
    )
    if not selected:
        raise ValueError(
            f"verified pretruth artifact has no {scenario!r} bundles"
        )
    return _construct_diagnostic_pair_table_from_bundles(
        selected,
        provenance=provenance,
    )


def _registered_domain_errors(
    table: ConstructedDiagnosticTable,
    *,
    scenario: str,
    transitions: Mapping[str, Sequence[tuple[int, int]]],
) -> list[str]:
    errors: list[str] = []
    bundles = [
        record
        for record in table.bundle_records
        if record["scenario"] == scenario
    ]
    pairs = [
        record
        for record in table.pair_records
        if record["scenario"] == scenario
    ]
    if len(bundles) != len(table.bundle_records):
        errors.append("table mixes scenarios or omits the requested scenario")
    observed_pdes = {str(record["pde"]) for record in bundles}
    if observed_pdes != set(FROZEN_PDES):
        errors.append("the exact two-PDE domain is incomplete")
        return errors
    input_ids_by_stratum: dict[tuple[str, str], set[str]] = {}
    for pde in FROZEN_PDES:
        for stratum in FROZEN_INPUT_STRATA:
            identifiers = {
                str(record["input_id"])
                for record in bundles
                if record["pde"] == pde
                and record["input_stratum"] == stratum
            }
            input_ids_by_stratum[(pde, stratum)] = identifiers
            if len(identifiers) != FROZEN_INPUTS_PER_STRATUM:
                errors.append(
                    f"{pde}/{stratum} contains {len(identifiers)} inputs "
                    f"instead of {FROZEN_INPUTS_PER_STRATUM}"
                )
        pde_sets = [
            input_ids_by_stratum[(pde, stratum)]
            for stratum in FROZEN_INPUT_STRATA
        ]
        if any(
            left & right
            for index, left in enumerate(pde_sets)
            for right in pde_sets[index + 1 :]
        ):
            errors.append(f"{pde} reuses input IDs across OOD strata")
    expected_bundle_keys: set[tuple[Any, ...]] = set()
    for pde in FROZEN_PDES:
        identifiers = set().union(
            *(
                input_ids_by_stratum[(pde, stratum)]
                for stratum in FROZEN_INPUT_STRATA
            )
        )
        for identifier in identifiers:
            for cell_id in FROZEN_CELLS_BY_PDE[pde]:
                for coarse, fine in transitions[pde]:
                    expected_bundle_keys.add(
                        (pde, identifier, cell_id, coarse, fine)
                    )
    observed_bundle_keys = [
        (
            record["pde"],
            record["input_id"],
            record["cell_id"],
            int(record["coarse_grid"]),
            int(record["fine_grid"]),
        )
        for record in bundles
    ]
    if (
        len(observed_bundle_keys) != len(set(observed_bundle_keys))
        or set(observed_bundle_keys) != expected_bundle_keys
    ):
        errors.append(
            "bundle rows do not equal the registered input×cell×transition "
            "Cartesian product"
        )
    pair_groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for record in pairs:
        key = (
            record["pde"],
            record["input_id"],
            record["cell_id"],
            int(record["coarse_grid"]),
            int(record["fine_grid"]),
        )
        pair_groups.setdefault(key, []).append(record)
    if set(pair_groups) != expected_bundle_keys:
        errors.append("pair rows do not cover every registered bundle")
    reference_candidates: dict[tuple[str, str], tuple[str, ...]] = {}
    candidates_by_bundle: dict[tuple[Any, ...], tuple[str, ...]] = {}
    for record in bundles:
        key = (str(record["pde"]), str(record["cell_id"]))
        candidates = tuple(record["candidate_ids"])
        previous = reference_candidates.setdefault(key, candidates)
        if previous != candidates:
            errors.append("candidate identities vary within one frozen cell")
            break
        candidates_by_bundle[
            (
                record["pde"],
                record["input_id"],
                record["cell_id"],
                int(record["coarse_grid"]),
                int(record["fine_grid"]),
            )
        ] = candidates
    for key, records in pair_groups.items():
        pair_ids = [str(record["pair_id"]) for record in records]
        candidates = candidates_by_bundle.get(key, ())
        expected_pair_ids = {
            f"{candidates[left]}__{candidates[right]}"
            for left in range(len(candidates))
            for right in range(left + 1, len(candidates))
        }
        if (
            len(pair_ids) != FROZEN_PAIRS_PER_CELL
            or len(set(pair_ids)) != FROZEN_PAIRS_PER_CELL
            or set(pair_ids) != expected_pair_ids
        ):
            errors.append(
                f"bundle {key} does not contain the exact 28 candidate pairs"
            )
            break
    return errors


def adjudicate_c1(
    table: ConstructedDiagnosticTable,
) -> dict[str, Any]:
    """Execute the complete frozen fixed-candidate convergence decision."""

    _validate_constructed_table(table)
    errors = _registered_domain_errors(
        table,
        scenario="fixed_candidate",
        transitions=FROZEN_C1_TRANSITIONS,
    )
    base = {
        "schema": ADJUDICATION_SCHEMA,
        "claim": "C1_fixed_candidate_diagnostic_convergence",
        "evaluator": STATISTICS_CONTRACT,
        "construction_contract": table.construction_contract,
        "constructed_table_sha256": table.content_sha256,
        "pretruth_artifact_sha256": table.provenance_sha256,
        "fresh_truth_accessed": False,
        "domain_complete": not errors,
        "domain_errors": errors,
    }
    if errors:
        return {
            **base,
            "status": "INCONCLUSIVE",
            "reason": "registered_domain_incomplete",
            "criteria": {},
            "cell_results": [],
            "refinement_results": [],
        }
    pairs = table.pair_records
    bundles = table.bundle_records
    cell_results: list[dict[str, Any]] = []
    discrepancy_lookup: dict[tuple[str, tuple[int, int]], C1CellDiscrepancy] = {}
    for pde in FROZEN_PDES:
        for cell_id in FROZEN_CELLS_BY_PDE[pde]:
            for transition in FROZEN_C1_TRANSITIONS[pde]:
                selected = [
                    record
                    for record in pairs
                    if record["pde"] == pde
                    and record["cell_id"] == cell_id
                    and (
                        int(record["coarse_grid"]),
                        int(record["fine_grid"]),
                    )
                    == transition
                ]
                discrepancy = c1_cell_gap_discrepancy(
                    cell_id=cell_id,
                    input_ids=[
                        str(record["input_id"]) for record in selected
                    ],
                    gap_h=[float(record["gap_h"]) for record in selected],
                    gap_H=[float(record["gap_H"]) for record in selected],
                    diagnostic_label_tolerance_hH=[
                        float(record["diagnostic_label_tolerance_hH"])
                        for record in selected
                    ],
                    either_endpoint_non_tie=np.asarray(
                        [
                            bool(record["either_endpoint_non_tie"])
                            for record in selected
                        ],
                        dtype=np.bool_,
                    ),
                )
                discrepancy_lookup[(cell_id, transition)] = discrepancy
                non_tie = [
                    record
                    for record in selected
                    if bool(record["either_endpoint_non_tie"])
                ]
                flips = [
                    record
                    for record in non_tie
                    if bool(record["diagnostic_flip"])
                ]
                flip_inputs = {
                    str(record["input_id"]) for record in flips
                }
                selected_bundles = [
                    record
                    for record in bundles
                    if record["pde"] == pde
                    and record["cell_id"] == cell_id
                    and (
                        int(record["coarse_grid"]),
                        int(record["fine_grid"]),
                    )
                    == transition
                ]
                input_event_count = len(flip_inputs)
                non_tie_pair_flip_rate = (
                    len(flips) / len(non_tie) if non_tie else None
                )
                cell_results.append(
                    {
                        "pde": pde,
                        "cell_id": cell_id,
                        "coarse_grid": transition[0],
                        "fine_grid": transition[1],
                        "top1_flip_count": sum(
                            bool(record["top1_flip"])
                            for record in selected_bundles
                        ),
                        "non_tie_pair_count": len(non_tie),
                        "non_tie_pair_flip_count": len(flips),
                        "non_tie_pair_flip_rate": non_tie_pair_flip_rate,
                        "input_event_count": input_event_count,
                        "input_event_rate": input_event_count / 240.0,
                        "input_event_one_sided_95_upper": (
                            clopper_pearson_one_sided_upper(
                                input_event_count,
                                240,
                                confidence=0.95,
                            )
                        ),
                        "valid_discrepancy_inputs": (
                            discrepancy.valid_input_count
                        ),
                        "excluded_all_tie_inputs": (
                            discrepancy.excluded_all_tie_input_count
                        ),
                        "gap_discrepancy_median": _optional_finite(
                            discrepancy.median
                        ),
                        "gap_discrepancy_p95": _optional_finite(
                            discrepancy.p95
                        ),
                    }
                )
    finest_rows = []
    refinement_rows = []
    for pde in FROZEN_PDES:
        previous = FROZEN_C1_TRANSITIONS[pde][-2]
        finest = FROZEN_C1_TRANSITIONS[pde][-1]
        for cell_id in FROZEN_CELLS_BY_PDE[pde]:
            finest_row = next(
                row
                for row in cell_results
                if row["cell_id"] == cell_id
                and (row["coarse_grid"], row["fine_grid"]) == finest
            )
            finest_rows.append(finest_row)
            previous_discrepancy = discrepancy_lookup[(cell_id, previous)]
            finest_discrepancy = discrepancy_lookup[(cell_id, finest)]
            median_increase = (
                finest_discrepancy.median - previous_discrepancy.median
            ) / max(
                previous_discrepancy.median,
                DIAGNOSTIC_ABSOLUTE_FLOOR,
            )
            p95_increase = (
                finest_discrepancy.p95 - previous_discrepancy.p95
            ) / max(
                previous_discrepancy.p95,
                DIAGNOSTIC_ABSOLUTE_FLOOR,
            )
            refinement_rows.append(
                {
                    "pde": pde,
                    "cell_id": cell_id,
                    "previous_transition": previous,
                    "finest_transition": finest,
                    "median_declines": (
                        finest_discrepancy.median
                        < previous_discrepancy.median
                    ),
                    "p95_declines": (
                        finest_discrepancy.p95 < previous_discrepancy.p95
                    ),
                    "median_relative_increase": _optional_finite(
                        median_increase
                    ),
                    "p95_relative_increase": _optional_finite(
                        p95_increase
                    ),
                }
            )
    sufficient_precision = all(
        row["valid_discrepancy_inputs"] >= 228
        for row in cell_results
    )
    criteria = {
        "all_finest_top1_flip_counts_zero": all(
            row["top1_flip_count"] == 0 for row in finest_rows
        ),
        "all_finest_non_tie_pair_flip_rates_below_0_001": all(
            row["non_tie_pair_flip_rate"] is not None
            and row["non_tie_pair_flip_rate"] < 0.001
            for row in finest_rows
        ),
        "all_finest_input_event_upper_bounds_below_0_05": all(
            row["input_event_one_sided_95_upper"] < 0.05
            for row in finest_rows
        ),
        "minimum_six_cells_decline_in_both_statistics": sum(
            row["median_declines"] and row["p95_declines"]
            for row in refinement_rows
        )
        >= 6,
        "no_cell_statistic_increases_over_20_percent": all(
            row["median_relative_increase"] is not None
            and row["p95_relative_increase"] is not None
            and row["median_relative_increase"] <= 0.20
            and row["p95_relative_increase"] <= 0.20
            for row in refinement_rows
        ),
        "minimum_228_valid_discrepancy_inputs_per_cell_transition": (
            sufficient_precision
        ),
    }
    supported = all(criteria.values())
    return {
        **base,
        "status": "SUPPORTED" if supported else "NOT_SUPPORTED",
        "reason": (
            "all_registered_criteria_pass"
            if supported
            else (
                "sufficient_precision_failure"
                if not sufficient_precision
                else "one_or_more_registered_criteria_failed"
            )
        ),
        "criteria": criteria,
        "cell_results": cell_results,
        "refinement_results": refinement_rows,
    }


def _c2_arrays(
    table: ConstructedDiagnosticTable,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    records = [
        record
        for record in table.pair_records
        if record["scenario"] == "checkpoint_reinference"
    ]
    arrays = {
        "labels": np.asarray(
            [bool(record["diagnostic_flip"]) for record in records],
            dtype=np.int64,
        ),
        "fragility": np.asarray(
            [float(record["rank_active_fragility"]) for record in records]
        ),
        "inverse_margin": np.asarray(
            [float(record["inverse_margin"]) for record in records]
        ),
        "total_drift": np.asarray(
            [
                float(record["total_candidate_drift_norm"])
                for record in records
            ]
        ),
        "directed": np.asarray(
            [float(record["directed_crossing_score"]) for record in records]
        ),
        "absolute_first_order": np.asarray(
            [abs(float(record["first_order_gap_drift"])) for record in records]
        ),
        "absolute_margin": np.asarray(
            [float(record["pair_margin_h"]) for record in records]
        ),
        "pdes": [str(record["pde"]) for record in records],
        "input_ids": [str(record["input_id"]) for record in records],
        "input_strata": [
            str(record["input_stratum"]) for record in records
        ],
        "cell_ids": [str(record["cell_id"]) for record in records],
        "pair_ids": [str(record["pair_id"]) for record in records],
    }
    return records, arrays


def adjudicate_c2(
    table: ConstructedDiagnosticTable,
) -> dict[str, Any]:
    """Execute the complete frozen rank-active incremental-value decision."""

    _validate_constructed_table(table)
    errors = _registered_domain_errors(
        table,
        scenario="checkpoint_reinference",
        transitions={
            pde: (transition,)
            for pde, transition in FROZEN_C2_TRANSITIONS.items()
        },
    )
    base = {
        "schema": ADJUDICATION_SCHEMA,
        "claim": "C2_rank_active_drift_adds_beyond_margin_only",
        "evaluator": STATISTICS_CONTRACT,
        "construction_contract": table.construction_contract,
        "constructed_table_sha256": table.content_sha256,
        "pretruth_artifact_sha256": table.provenance_sha256,
        "fresh_truth_accessed": False,
        "domain_complete": not errors,
        "domain_errors": errors,
    }
    if errors:
        return {
            **base,
            "status": "INCONCLUSIVE",
            "reason": "registered_domain_incomplete",
            "event_support": {},
            "criteria": {},
            "metrics": {},
        }
    records, values = _c2_arrays(table)
    labels = values["labels"]
    flip_count = int(np.sum(labels))
    distinct_flip_inputs = len(
        {
            (record["pde"], record["input_id"])
            for record in records
            if bool(record["diagnostic_flip"])
        }
    )
    cell_flip_counts = {
        cell_id: sum(
            bool(record["diagnostic_flip"])
            for record in records
            if record["cell_id"] == cell_id
        )
        for pde in FROZEN_PDES
        for cell_id in FROZEN_CELLS_BY_PDE[pde]
    }
    supported_cells = sum(
        count >= 3 for count in cell_flip_counts.values()
    )
    event_support = {
        "pooled_flip_count": flip_count,
        "distinct_flip_input_count": distinct_flip_inputs,
        "cell_flip_counts": cell_flip_counts,
        "cells_with_at_least_three_flips": supported_cells,
        "minimum_pooled_flips_pass": flip_count >= 30,
        "minimum_distinct_flip_inputs_pass": distinct_flip_inputs >= 15,
        "minimum_supported_cells_pass": supported_cells >= 6,
    }
    if not all(
        event_support[key]
        for key in (
            "minimum_pooled_flips_pass",
            "minimum_distinct_flip_inputs_pass",
            "minimum_supported_cells_pass",
        )
    ):
        return {
            **base,
            "status": "INCONCLUSIVE",
            "reason": "event_support_gate_failed",
            "event_support": event_support,
            "criteria": {},
            "metrics": {},
        }
    pooled_auroc = {
        "rank_active_fragility": mann_whitney_auroc(
            labels,
            values["fragility"],
        ),
        "inverse_margin": mann_whitney_auroc(
            labels,
            values["inverse_margin"],
        ),
        "total_candidate_drift_norm": mann_whitney_auroc(
            labels,
            values["total_drift"],
        ),
        "directed_crossing_secondary": mann_whitney_auroc(
            labels,
            values["directed"],
        ),
    }
    pooled_auprc = {
        "rank_active_fragility": grouped_average_precision(
            labels,
            values["fragility"],
        ),
        "inverse_margin": grouped_average_precision(
            labels,
            values["inverse_margin"],
        ),
        "total_candidate_drift_norm": grouped_average_precision(
            labels,
            values["total_drift"],
        ),
        "directed_crossing_secondary": grouped_average_precision(
            labels,
            values["directed"],
        ),
    }
    cell_delta: dict[str, float] = {}
    for cell_id in sorted(cell_flip_counts):
        mask = np.asarray(
            [record["cell_id"] == cell_id for record in records],
            dtype=np.bool_,
        )
        cell_delta[cell_id] = (
            mann_whitney_auroc(labels[mask], values["fragility"][mask])
            - mann_whitney_auroc(
                labels[mask],
                values["inverse_margin"][mask],
            )
        )
    if not all(np.isfinite(value) for value in cell_delta.values()):
        serialized_cell_delta = {
            key: (value if np.isfinite(value) else None)
            for key, value in cell_delta.items()
        }
        serialized_pooled_auroc = {
            key: _optional_finite(value)
            for key, value in pooled_auroc.items()
        }
        serialized_pooled_auprc = {
            key: _optional_finite(value)
            for key, value in pooled_auprc.items()
        }
        return {
            **base,
            "status": "INCONCLUSIVE",
            "reason": "one_or_more_cell_delta_auroc_undefined",
            "event_support": event_support,
            "criteria": {},
            "metrics": {
                "pooled_auroc": serialized_pooled_auroc,
                "pooled_auprc": serialized_pooled_auprc,
                "cell_delta_auroc": serialized_cell_delta,
            },
        }
    delta_bootstrap = clustered_delta_auroc(
        labels=labels,
        primary_scores=values["fragility"],
        baseline_scores=values["inverse_margin"],
        pdes=values["pdes"],
        input_ids=values["input_ids"],
        input_strata=values["input_strata"],
        cell_ids=values["cell_ids"],
        pair_ids=values["pair_ids"],
    )
    conditional_bootstrap = clustered_conditional_active_coefficient(
        labels=labels,
        absolute_gap_drift=values["absolute_first_order"],
        absolute_margin=values["absolute_margin"],
        cell_ids=values["cell_ids"],
        pdes=values["pdes"],
        input_ids=values["input_ids"],
        input_strata=values["input_strata"],
        pair_ids=values["pair_ids"],
    )
    margin_deciles = within_group_margin_decile(
        values["absolute_margin"],
        values["cell_ids"],
    )
    margin_bin_flip_rates = {
        str(decile): {
            "count": int(np.sum(margin_deciles == decile)),
            "flip_rate": (
                float(np.mean(labels[margin_deciles == decile]))
                if np.any(margin_deciles == decile)
                else None
            ),
        }
        for decile in range(10)
    }
    point_delta = delta_bootstrap.point_delta
    criteria = {
        "point_delta_auroc_at_least_0_02": point_delta >= 0.02,
        "delta_auroc_one_sided_95_lower_strictly_positive": (
            np.isfinite(delta_bootstrap.lower_bound)
            and delta_bootstrap.lower_bound > 0.0
        ),
        "minimum_six_cells_positive_delta": sum(
            value > 0.0 for value in cell_delta.values()
        )
        >= 6,
        "no_cell_delta_below_minus_0_02": all(
            value >= -0.02 for value in cell_delta.values()
        ),
        "conditional_active_coefficient_lower_strictly_positive": (
            np.isfinite(conditional_bootstrap.lower_bound)
            and conditional_bootstrap.lower_bound > 0.0
        ),
        "primary_point_auroc_not_below_total_drift": (
            pooled_auroc["rank_active_fragility"]
            >= pooled_auroc["total_candidate_drift_norm"]
        ),
        "minimum_9500_valid_delta_bootstrap_replicates": (
            delta_bootstrap.valid_replicates >= 9500
        ),
        "minimum_9500_valid_conditional_bootstrap_replicates": (
            conditional_bootstrap.valid_replicates >= 9500
        ),
    }
    supported = all(criteria.values())
    return {
        **base,
        "status": "SUPPORTED" if supported else "NOT_SUPPORTED",
        "reason": (
            "all_registered_criteria_pass"
            if supported
            else "one_or_more_registered_criteria_failed"
        ),
        "event_support": event_support,
        "criteria": criteria,
        "metrics": {
            "pooled_auroc": {
                key: _optional_finite(value)
                for key, value in pooled_auroc.items()
            },
            "pooled_auprc": {
                key: _optional_finite(value)
                for key, value in pooled_auprc.items()
            },
            "point_delta_auroc": _optional_finite(point_delta),
            "delta_auroc_one_sided_95_lower": (
                _optional_finite(delta_bootstrap.lower_bound)
            ),
            "delta_bootstrap_valid_replicates": (
                delta_bootstrap.valid_replicates
            ),
            "conditional_active_point_coefficient": (
                _optional_finite(
                    conditional_bootstrap.point_coefficient
                )
            ),
            "conditional_active_one_sided_95_lower": (
                _optional_finite(conditional_bootstrap.lower_bound)
            ),
            "conditional_bootstrap_valid_replicates": (
                conditional_bootstrap.valid_replicates
            ),
            "cell_delta_auroc": cell_delta,
            "margin_decile_flip_rates": margin_bin_flip_rates,
        },
    }


def validate_confirmatory_adjudication(
    value: Mapping[str, Any],
    *,
    claim: str,
) -> dict[str, Any]:
    common = {
        "schema",
        "claim",
        "evaluator",
        "construction_contract",
        "constructed_table_sha256",
        "pretruth_artifact_sha256",
        "fresh_truth_accessed",
        "domain_complete",
        "domain_errors",
        "status",
        "reason",
        "criteria",
    }
    claim_specific = {
        "C1_fixed_candidate_diagnostic_convergence": {
            "cell_results",
            "refinement_results",
        },
        "C2_rank_active_drift_adds_beyond_margin_only": {
            "event_support",
            "metrics",
        },
    }
    if claim not in claim_specific:
        raise ValueError("confirmatory adjudication claim is unknown")
    required = common | claim_specific[claim]
    if (
        not isinstance(value, dict)
        or set(value) != required
        or value["schema"] != ADJUDICATION_SCHEMA
        or value["claim"] != claim
        or value["evaluator"] != STATISTICS_CONTRACT
        or value["construction_contract"] != CONSTRUCTION_CONTRACT
        or value["fresh_truth_accessed"] is not False
        or type(value["domain_complete"]) is not bool
        or not isinstance(value["domain_errors"], list)
        or not isinstance(value["criteria"], dict)
        or value["status"] not in {
            "SUPPORTED",
            "NOT_SUPPORTED",
            "INCONCLUSIVE",
        }
    ):
        raise ValueError("confirmatory adjudication artifact is invalid")
    for sha_key in (
        "constructed_table_sha256",
        "pretruth_artifact_sha256",
    ):
        sha_value = value[sha_key]
        if (
            type(sha_value) is not str
            or len(sha_value) != 64
            or any(
                character not in "0123456789abcdef"
                for character in sha_value
            )
        ):
            raise ValueError(
                f"confirmatory adjudication {sha_key} is invalid"
            )
    if not value["domain_complete"]:
        if (
            not value["domain_errors"]
            or value["status"] != "INCONCLUSIVE"
            or value["reason"] != "registered_domain_incomplete"
            or value["criteria"]
        ):
            raise ValueError(
                "incomplete registered domain must be INCONCLUSIVE"
            )
    elif value["domain_errors"]:
        raise ValueError("complete registered domain has domain errors")
    elif claim == "C1_fixed_candidate_diagnostic_convergence":
        if (
            set(value["criteria"]) != C1_CRITERIA
            or any(
                type(item) is not bool
                for item in value["criteria"].values()
            )
            or not isinstance(value["cell_results"], list)
            or not isinstance(value["refinement_results"], list)
            or len(value["cell_results"]) != 20
            or len(value["refinement_results"]) != 8
        ):
            raise ValueError("C1 adjudication payload is incomplete")
        supported = all(value["criteria"].values())
        expected_status = "SUPPORTED" if supported else "NOT_SUPPORTED"
        expected_reasons = (
            {"all_registered_criteria_pass"}
            if supported
            else {
                "sufficient_precision_failure",
                "one_or_more_registered_criteria_failed",
            }
        )
        if (
            value["status"] != expected_status
            or value["reason"] not in expected_reasons
        ):
            raise ValueError("C1 verdict does not match its frozen criteria")
    else:
        event_support = value["event_support"]
        if not isinstance(event_support, dict):
            raise ValueError("C2 event-support payload is invalid")
        if not C2_EVENT_GATES.issubset(event_support):
            if (
                value["status"] != "INCONCLUSIVE"
                or value["reason"] != "registered_domain_incomplete"
            ):
                raise ValueError("C2 event-support gates are incomplete")
        else:
            if any(
                type(event_support[key]) is not bool
                for key in C2_EVENT_GATES
            ):
                raise ValueError("C2 event-support gate is not Boolean")
            event_gate_passed = all(
                event_support[key] for key in C2_EVENT_GATES
            )
            if not event_gate_passed:
                if (
                    value["status"] != "INCONCLUSIVE"
                    or value["reason"] != "event_support_gate_failed"
                    or value["criteria"]
                ):
                    raise ValueError(
                        "failed C2 event gate must be INCONCLUSIVE"
                    )
            elif value["reason"] == (
                "one_or_more_cell_delta_auroc_undefined"
            ):
                if (
                    value["status"] != "INCONCLUSIVE"
                    or value["criteria"]
                ):
                    raise ValueError(
                        "undefined C2 cell AUROC must be INCONCLUSIVE"
                    )
            else:
                if (
                    set(value["criteria"]) != C2_CRITERIA
                    or any(
                        type(item) is not bool
                        for item in value["criteria"].values()
                    )
                ):
                    raise ValueError("C2 criteria payload is incomplete")
                supported = all(value["criteria"].values())
                expected_status = (
                    "SUPPORTED" if supported else "NOT_SUPPORTED"
                )
                expected_reason = (
                    "all_registered_criteria_pass"
                    if supported
                    else "one_or_more_registered_criteria_failed"
                )
                if (
                    value["status"] != expected_status
                    or value["reason"] != expected_reason
                ):
                    raise ValueError(
                        "C2 verdict does not match its frozen criteria"
                    )
    encoded = json.dumps(
        value,
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=True,
    )
    if not encoded:
        raise ValueError("confirmatory adjudication serialization failed")
    return dict(value)


def write_confirmatory_adjudications(
    *,
    output_directory: Path,
    c1_table: ConstructedDiagnosticTable,
    c2_table: ConstructedDiagnosticTable,
) -> tuple[Path, Path, Path]:
    """Run and atomically publish both frozen adjudications.

    The writer accepts only hash-sealed tables produced from truth-free task
    fields.  It deliberately does not accept caller-supplied verdict maps.
    """

    if c1_table.provenance_sha256 != c2_table.provenance_sha256:
        raise ValueError(
            "C1 and C2 tables must come from the same pretruth artifact"
        )
    resolved_c1 = validate_confirmatory_adjudication(
        adjudicate_c1(c1_table),
        claim="C1_fixed_candidate_diagnostic_convergence",
    )
    resolved_c2 = validate_confirmatory_adjudication(
        adjudicate_c2(c2_table),
        claim="C2_rank_active_drift_adds_beyond_margin_only",
    )
    payloads: dict[str, bytes] = {
        "c1_adjudication.json": _json_bytes(resolved_c1),
        "c2_adjudication.json": _json_bytes(resolved_c2),
    }
    records = [
        {
            "path": name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
        for name, data in payloads.items()
    ]
    manifest = {
        "schema": ADJUDICATION_MANIFEST_SCHEMA,
        "pretruth_artifact_sha256": c1_table.provenance_sha256,
        "constructed_table_sha256": {
            "c1": c1_table.content_sha256,
            "c2": c2_table.content_sha256,
        },
        "files": records,
        "aggregate_sha256": _canonical_sha256(records),
        "publication_rule": (
            "both adjudications and this manifest are staged, replayed, "
            "and atomically published as one no-replace directory"
        ),
    }
    payloads["artifact_manifest.json"] = _json_bytes(manifest)
    output = _publish_atomic_directory(output_directory, payloads)
    return (
        output / "c1_adjudication.json",
        output / "c2_adjudication.json",
        output / "artifact_manifest.json",
    )


__all__ = [
    "ADJUDICATION_SCHEMA",
    "ADJUDICATION_MANIFEST_SCHEMA",
    "C1CellDiscrepancy",
    "ClusterTable",
    "ConditionalCoefficientBootstrap",
    "ConstructedDiagnosticTable",
    "CONSTRUCTION_CONTRACT",
    "DeltaAurocBootstrap",
    "DiagnosticTransitionBundle",
    "FROZEN_C1_TRANSITIONS",
    "FROZEN_C2_TRANSITIONS",
    "FROZEN_CELLS_BY_PDE",
    "FROZEN_STRATA",
    "PretruthProvenance",
    "PRETRUTH_DIAGNOSTIC_SCHEMA",
    "PRETRUTH_MANIFEST_SCHEMA",
    "RidgeLogisticResult",
    "STATISTICS_CONTRACT",
    "adjudicate_c1",
    "adjudicate_c2",
    "build_stratified_input_clusters",
    "c1_cell_gap_discrepancy",
    "clopper_pearson_one_sided_upper",
    "clustered_conditional_active_coefficient",
    "clustered_delta_auroc",
    "construct_diagnostic_pair_table",
    "fit_margin_conditioned_active_logistic",
    "grouped_average_precision",
    "mann_whitney_auroc",
    "stratified_cluster_bootstrap_indices",
    "validate_candidate_bundle_cluster_payload",
    "validate_confirmatory_adjudication",
    "within_group_average_tie_percentile",
    "within_group_margin_decile",
    "write_confirmatory_adjudications",
    "write_pretruth_diagnostic_artifact",
]
