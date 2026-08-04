"""Exploratory candidate-bundle rank-stability audit over frozen R036 data."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata
import yaml

import opproprank.library as library_module
from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    burgers_jacobian_action,
)
from opproprank.candidate_bundle import (
    binary_auroc,
    candidate_drift_decomposition,
    centered_comparison_svd,
    classify_flip,
    combined_pair_adjoint_norm,
    correlation_summary,
    interpret_diagnostic_flip,
    labels_from_gaps,
    modal_gap_attribution,
    pair_gap_matrix,
    project_terminal_fields,
    quantile_bin_indices,
    rank_active_drift,
    solve_terminal_mode_adjoints,
    terminal_inner,
    terminal_norm,
)
from opproprank.multigrid import (
    comparison_principal_angles,
    csr_grid_audit,
    defect_blocks,
    periodic_fourier_resample,
    residual_product_norm,
)
from opproprank.multigrid_pipeline import load_multigrid_config


FloatArray = NDArray[np.float64]

CONFIG_SCHEMA = "candidate-bundle-rank-stability-audit-v1"
OUTPUT_FILES = (
    "CANDIDATE_BUNDLE_AUDIT.md",
    "drift_decomposition.csv",
    "truth_covariant_flips.csv",
    "modal_gap_attribution.csv",
    "rank_active_drift.csv",
    "scaled_drift_paths.csv",
    "restricted_stability.csv",
    "adaptive_rank_results.csv",
)
_THREAD_LIMIT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write_new_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = -1
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=list(fieldnames),
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: (
                    ""
                    if value is None
                    else value
                )
                for key, value in row.items()
            }
        )
    _write_new_bytes(path, stream.getvalue().encode("utf-8"))


def _git_state(repository_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(status), "status": status}


def _require_exact_keys(
    value: Any,
    expected: set[str],
    *,
    name: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    if set(value) != expected:
        raise ValueError(
            f"{name} keys mismatch: missing={sorted(expected-set(value))}, "
            f"extra={sorted(set(value)-expected)}"
        )
    return value


def load_candidate_bundle_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = _require_exact_keys(
        raw,
        {"schema", "mode", "run", "source", "analysis", "execution"},
        name="candidate-bundle config",
    )
    if config["schema"] != CONFIG_SCHEMA:
        raise ValueError("candidate-bundle config schema mismatch")
    if config["mode"] != "exploratory_posttruth_r036_fno8":
        raise ValueError("candidate-bundle audit must remain exploratory")
    run = _require_exact_keys(
        config["run"],
        {"name", "confirmatory_eligible", "reason"},
        name="run config",
    )
    if (
        not isinstance(run["name"], str)
        or not run["name"]
        or run["confirmatory_eligible"] is not False
        or run["reason"] != "analysis_designed_after_r036_truth_reveal"
    ):
        raise ValueError("run provenance is not explicitly post-truth")
    source = _require_exact_keys(
        config["source"],
        {"r036_directory", "multigrid_config", "expected_sha256"},
        name="source config",
    )
    if not isinstance(source["expected_sha256"], dict):
        raise ValueError("source.expected_sha256 must be a mapping")
    if set(source["expected_sha256"]) != {
        "LOSS_GRID_PROTOCOL_FROZEN.json",
        "PRETRUTH_AUDIT.npz",
        "PRETRUTH_AUDIT.json",
        "POSTTRUTH_AUDIT.npz",
        "POSTTRUTH_AUDIT.json",
        "ORACLE_TERMINALS.npz",
        "ORACLE_TERMINALS.json",
    }:
        raise ValueError("source hash inventory mismatch")
    analysis = _require_exact_keys(
        config["analysis"],
        {
            "common_space_points",
            "grid_pairs",
            "modal_ranks",
            "exploratory_core_rank",
            "near_tie_quantile",
            "margin_bin_count",
            "scaled_drift_pair",
            "scaled_drift_values",
            "score_replay_absolute_tolerance",
            "adjoint_relative_tolerance",
            "adjoint_maximum_iterations",
            "descriptive_auroc_support_threshold",
            "descriptive_auroc_advantage_threshold",
            "descriptive_minimum_flip_count",
            "restricted_identity_absolute_tolerance",
            "restricted_envelope_median_ratio_threshold",
            "ordinary_margin_rank4_accuracy_threshold",
            "adaptive_probe_reduction_threshold",
        },
        name="analysis config",
    )
    if int(analysis["common_space_points"]) != 192:
        raise ValueError("the frozen common space must be 192")
    pairs = tuple(tuple(int(v) for v in pair) for pair in analysis["grid_pairs"])
    if pairs != ((48, 96), (96, 192), (48, 192)):
        raise ValueError("grid_pairs must match the R036 audit")
    if tuple(int(v) for v in analysis["modal_ranks"]) != (1, 2, 4, 7):
        raise ValueError("modal ranks must be the frozen 1/2/4/7 pilot")
    if int(analysis["exploratory_core_rank"]) != 4:
        raise ValueError("exploratory core rank must be four")
    if tuple(int(v) for v in analysis["scaled_drift_pair"]) != (96, 192):
        raise ValueError("scaled drift pair must be 96 to 192")
    scaled_values = tuple(float(v) for v in analysis["scaled_drift_values"])
    if (
        len(scaled_values) < 3
        or scaled_values[0] != 0.0
        or scaled_values[-1] != 2.0
        or 1.0 not in scaled_values
        or np.any(np.diff(scaled_values) <= 0.0)
    ):
        raise ValueError("scaled drift path must be ordered from 0 to 2")
    for name in (
        "near_tie_quantile",
        "score_replay_absolute_tolerance",
        "adjoint_relative_tolerance",
        "descriptive_auroc_support_threshold",
        "descriptive_auroc_advantage_threshold",
        "restricted_identity_absolute_tolerance",
        "restricted_envelope_median_ratio_threshold",
        "ordinary_margin_rank4_accuracy_threshold",
        "adaptive_probe_reduction_threshold",
    ):
        value = float(analysis[name])
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"analysis.{name} must be finite and positive")
    if not 0.0 < float(analysis["near_tie_quantile"]) < 0.5:
        raise ValueError("near_tie_quantile must lie in (0, 0.5)")
    if int(analysis["margin_bin_count"]) < 2:
        raise ValueError("margin_bin_count must be at least two")
    if int(analysis["descriptive_minimum_flip_count"]) < 1:
        raise ValueError("descriptive_minimum_flip_count must be positive")
    if int(analysis["adjoint_maximum_iterations"]) < 1:
        raise ValueError("adjoint_maximum_iterations must be positive")
    execution = _require_exact_keys(
        config["execution"],
        {
            "workers",
            "worker_thread_limit",
            "multiprocessing_start_method",
            "artifacts_root",
        },
        name="execution config",
    )
    if int(execution["workers"]) < 1 or int(execution["worker_thread_limit"]) < 1:
        raise ValueError("worker counts must be positive")
    if execution["multiprocessing_start_method"] != "spawn":
        raise ValueError("multiprocessing start method must be spawn")
    return config


def _initialize_worker(thread_limit: int) -> None:
    rendered = str(int(thread_limit))
    for variable in _THREAD_LIMIT_VARIABLES:
        os.environ[variable] = rendered


def _pair_indices(candidate_count: int) -> list[tuple[int, int]]:
    return [
        (left, right)
        for left in range(candidate_count)
        for right in range(left + 1, candidate_count)
    ]


def _label(gap: float, tolerance: float) -> int:
    if gap > tolerance:
        return 1
    if gap < -tolerance:
        return -1
    return 0


def _minimizer_set(values: FloatArray, tolerance: float) -> NDArray[np.int64]:
    minimum = float(np.min(values))
    return np.flatnonzero(values - minimum <= tolerance).astype(np.int64)


def _comparison_scores_for_target(
    target: FloatArray,
    candidates: FloatArray,
    *,
    grid: PeriodicFourierGrid,
) -> FloatArray:
    """CSR-equivalent squared-loss contrasts with candidate zero as anchor."""

    anchor = candidates[0]
    differences = candidates - anchor[None, :]
    norms = grid.physical_spacing * np.einsum(
        "ni,ni->n",
        differences,
        differences,
        optimize=True,
    )
    linear = (
        grid.physical_spacing
        * differences
        @ (target - anchor)
    )
    return np.asarray(norms - 2.0 * linear, dtype=np.float64)


def _pairwise_evaluation(
    scores: FloatArray,
    truth_losses: FloatArray,
    *,
    score_tolerance: float,
    truth_tolerance: float,
    eligible: NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    gaps = pair_gap_matrix(scores)
    truth_gaps = pair_gap_matrix(truth_losses)
    pair_indices = _pair_indices(scores.size)
    comparable = 0
    credit = 0.0
    considered = 0
    for pair_index, (left, right) in enumerate(pair_indices):
        if eligible is not None and not bool(eligible[pair_index]):
            continue
        considered += 1
        truth_label = _label(
            float(truth_gaps[left, right]),
            truth_tolerance,
        )
        if truth_label == 0:
            continue
        comparable += 1
        predicted = _label(float(gaps[left, right]), score_tolerance)
        if predicted == 0:
            credit += 0.5
        elif predicted == truth_label:
            credit += 1.0
    return {
        "pairwise_accuracy": (
            None if comparable == 0 else float(credit / comparable)
        ),
        "pairwise_credit": float(credit),
        "pairwise_comparable": int(comparable),
        "pairwise_considered": int(considered),
        "pairwise_coverage": float(considered / len(pair_indices)),
    }


def _pairwise_label_evaluation(
    predicted_labels: NDArray[np.int8],
    truth_losses: FloatArray,
    *,
    truth_tolerance: float,
    eligible: NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    """Evaluate possibly non-transitive pair decisions.

    An adaptive decoder may use core labels on certified pairs and full-rank
    labels elsewhere.  Such mixed decisions need not be representable by one
    scalar score vector, so evaluating a surrogate score vector would silently
    test the wrong algorithm.
    """

    pair_indices = _pair_indices(truth_losses.size)
    labels = np.asarray(predicted_labels, dtype=np.int8)
    if labels.shape != (len(pair_indices),):
        raise ValueError("predicted pair-label vector has the wrong shape")
    if eligible is not None and eligible.shape != labels.shape:
        raise ValueError("pair eligibility mask has the wrong shape")
    truth_gaps = pair_gap_matrix(truth_losses)
    comparable = 0
    credit = 0.0
    considered = 0
    for pair_index, (left, right) in enumerate(pair_indices):
        if eligible is not None and not bool(eligible[pair_index]):
            continue
        considered += 1
        truth_label = _label(
            float(truth_gaps[left, right]),
            truth_tolerance,
        )
        if truth_label == 0:
            continue
        comparable += 1
        predicted = int(labels[pair_index])
        if predicted == 0:
            credit += 0.5
        elif predicted == truth_label:
            credit += 1.0
    return {
        "pairwise_accuracy": (
            None if comparable == 0 else float(credit / comparable)
        ),
        "pairwise_credit": float(credit),
        "pairwise_comparable": int(comparable),
        "pairwise_considered": int(considered),
        "pairwise_coverage": float(considered / len(pair_indices)),
    }


def _top1_evaluation(
    selected_index: int | None,
    truth_losses: FloatArray,
    *,
    truth_tolerance: float,
) -> dict[str, Any]:
    if selected_index is None:
        return {
            "top1_tolerant": None,
            "top1_strict": None,
            "absolute_regret": None,
        }
    tie_set = _minimizer_set(truth_losses, truth_tolerance)
    optimum = float(np.min(truth_losses))
    return {
        "top1_tolerant": bool(selected_index in tie_set),
        "top1_strict": int(selected_index) == int(np.argmin(truth_losses)),
        "absolute_regret": float(truth_losses[selected_index] - optimum),
    }


def _observed_zero_crossing(
    scaled_values: Sequence[float],
    gaps: Sequence[float],
) -> float | None:
    for left_index in range(len(scaled_values) - 1):
        x0 = float(scaled_values[left_index])
        x1 = float(scaled_values[left_index + 1])
        y0 = float(gaps[left_index])
        y1 = float(gaps[left_index + 1])
        if y0 == 0.0:
            return x0
        if y0 * y1 <= 0.0 and y1 != y0:
            return float(x0 - y0 * (x1 - x0) / (y1 - y0))
    if float(gaps[-1]) == 0.0:
        return float(scaled_values[-1])
    return None


def _sample_worker(arguments: Mapping[str, Any]) -> dict[str, Any]:
    sample_index = int(arguments["sample_index"])
    sample_id = str(arguments["sample_id"])
    split = str(arguments["split"])
    candidate_ids = tuple(str(value) for value in arguments["candidate_ids"])
    candidate_count = len(candidate_ids)
    pair_indices = _pair_indices(candidate_count)
    grids = tuple(int(value) for value in arguments["grids"])
    grid_pairs = tuple(tuple(int(v) for v in pair) for pair in arguments["grid_pairs"])
    common_count = int(arguments["common_space_points"])
    common_grid = PeriodicFourierGrid(
        common_count,
        float(arguments["physical_length"]),
    )
    time_grid = TimeGrid.from_physical(arguments["physical_times"])
    candidates = {
        int(grid): np.asarray(values, dtype=np.float64)
        for grid, values in arguments["candidates"].items()
    }
    initial_state = np.asarray(arguments["initial_state"], dtype=np.float64)
    forcing = np.asarray(arguments["forcing"], dtype=np.float64)
    viscosity = float(arguments["viscosity"])
    rank_tolerance = float(arguments["rank_relative_tolerance"])
    linear_tolerance = float(arguments["linear_relative_tolerance"])
    maximum_iterations = int(arguments["maximum_iterations"])
    score_tolerance = float(arguments["score_tolerance"])
    truth_terminal = np.asarray(arguments["truth_terminal"], dtype=np.float64)
    truth_losses = {
        int(grid): np.asarray(values, dtype=np.float64)
        for grid, values in arguments["truth_losses"].items()
    }
    truth_labels = {
        int(grid): np.asarray(values, dtype=np.int8)
        for grid, values in arguments["truth_labels"].items()
    }
    truth_tolerances = {
        int(grid): float(value)
        for grid, value in arguments["truth_tolerances"].items()
    }
    native_scores = {
        int(grid): np.asarray(values, dtype=np.float64)
        for grid, values in arguments["native_scores"].items()
    }
    expected_common_scores = {
        int(grid): np.asarray(values, dtype=np.float64)
        for grid, values in arguments["expected_common_scores"].items()
    }
    fixed_scores = {
        int(grid): np.asarray(values, dtype=np.float64)
        for grid, values in arguments["fixed_scores"].items()
    }
    cross_metrics = arguments["cross_metrics"]
    core_rank = int(arguments["core_rank"])
    modal_ranks = tuple(int(value) for value in arguments["modal_ranks"])

    audits = {}
    max_score_replay_error = 0.0
    for source_grid in grids:
        audit = csr_grid_audit(
            candidates[source_grid],
            initial_state=initial_state,
            viscosity=viscosity,
            time_grid=time_grid,
            grid=common_grid,
            forcing=forcing,
            rank_relative_tolerance=rank_tolerance,
            linear_relative_tolerance=linear_tolerance,
            maximum_iterations=maximum_iterations,
        )
        audits[source_grid] = audit
        max_score_replay_error = max(
            max_score_replay_error,
            float(
                np.max(
                    np.abs(
                        audit.scores
                        - expected_common_scores[source_grid]
                    )
                )
            ),
        )

    drift_rows: list[dict[str, Any]] = []
    flip_rows: list[dict[str, Any]] = []
    rank_active_rows: list[dict[str, Any]] = []
    decompositions = {}
    for coarse_grid_count, fine_grid_count in grid_pairs:
        coarse_terminal = candidates[coarse_grid_count][:, -1]
        fine_terminal = candidates[fine_grid_count][:, -1]
        decomposition = candidate_drift_decomposition(
            coarse_terminal,
            fine_terminal,
            grid=common_grid,
            relative_tolerance=rank_tolerance,
            core_rank=core_rank,
        )
        decompositions[(coarse_grid_count, fine_grid_count)] = decomposition
        principal = comparison_principal_angles(
            centered_comparison_svd(
                coarse_terminal,
                grid=common_grid,
                relative_tolerance=rank_tolerance,
            ).basis,
            centered_comparison_svd(
                fine_terminal,
                grid=common_grid,
                relative_tolerance=rank_tolerance,
            ).basis,
            coarse_grid=common_grid,
            fine_grid=common_grid,
        )
        minimum_singular = float(
            decomposition.comparison.singular_values[-1]
        )
        drift_rows.append(
            {
                "sample_id": sample_id,
                "split": split,
                "coarse_grid": coarse_grid_count,
                "fine_grid": fine_grid_count,
                "comparison_rank": decomposition.comparison.rank,
                "minimum_singular_value": minimum_singular,
                "common_drift_ratio": decomposition.common_ratio,
                "tangential_drift_ratio": decomposition.tangential_ratio,
                "normal_drift_ratio": decomposition.normal_ratio,
                "core_1_4_drift_ratio": decomposition.core_ratio,
                "tail_5_7_drift_ratio": decomposition.tail_ratio,
                "total_drift_norm": decomposition.total_norm,
                "centered_drift_norm": decomposition.centered_norm,
                "common_drift_norm": decomposition.common_norm,
                "tangential_drift_norm": decomposition.tangential_norm,
                "normal_drift_norm": decomposition.normal_norm,
                "core_1_4_drift_norm": decomposition.core_norm,
                "tail_5_7_drift_norm": decomposition.tail_norm,
                "normal_over_sigma_min": (
                    decomposition.normal_norm
                    / max(minimum_singular, np.finfo(float).tiny)
                ),
                "tangential_over_sigma_min": (
                    decomposition.tangential_norm
                    / max(minimum_singular, np.finfo(float).tiny)
                ),
                "maximum_principal_angle_degrees": float(
                    principal["maximum_angle_degrees"]
                ),
                "r036_maximum_principal_angle_degrees": float(
                    cross_metrics[
                        (coarse_grid_count, fine_grid_count)
                    ]["principal_angle"]
                ),
                "diagnostic_linear_residual_h": float(
                    audits[coarse_grid_count].relative_linear_residual
                ),
                "diagnostic_linear_residual_H": float(
                    audits[fine_grid_count].relative_linear_residual
                ),
                "diagnostic_linear_iterations_h": int(
                    audits[coarse_grid_count].linear_iterations
                ),
                "diagnostic_linear_iterations_H": int(
                    audits[fine_grid_count].linear_iterations
                ),
            }
        )
        diagnostic_gaps_h = pair_gap_matrix(
            audits[coarse_grid_count].scores
        )
        diagnostic_gaps_fine = pair_gap_matrix(
            audits[fine_grid_count].scores
        )
        native_gaps_h = pair_gap_matrix(native_scores[coarse_grid_count])
        native_gaps_fine = pair_gap_matrix(native_scores[fine_grid_count])
        truth_gaps_h = pair_gap_matrix(truth_losses[coarse_grid_count])
        truth_gaps_fine = pair_gap_matrix(truth_losses[fine_grid_count])
        terminal_drift = fine_terminal - coarse_terminal
        for left, right in pair_indices:
            diagnostic_label_h = _label(
                float(diagnostic_gaps_h[left, right]),
                score_tolerance,
            )
            diagnostic_label_fine = _label(
                float(diagnostic_gaps_fine[left, right]),
                score_tolerance,
            )
            truth_label_h = int(truth_labels[coarse_grid_count][left, right])
            truth_label_fine = int(
                truth_labels[fine_grid_count][left, right]
            )
            drift_i = terminal_drift[left]
            drift_j = terminal_drift[right]
            differential = drift_j - drift_i
            differential_coordinates = project_terminal_fields(
                differential,
                decomposition.comparison.basis,
                grid=common_grid,
            )
            tangential_differential = (
                differential_coordinates
                @ decomposition.comparison.basis.T
            )
            core_differential = (
                differential_coordinates[:core_rank]
                @ decomposition.comparison.basis[:, :core_rank].T
            )
            tail_differential = (
                differential_coordinates[core_rank:]
                @ decomposition.comparison.basis[:, core_rank:].T
            )
            normal_differential = differential - tangential_differential
            candidate_drift_norm = float(
                np.sqrt(
                    terminal_inner(drift_i, drift_i, grid=common_grid)
                    + terminal_inner(drift_j, drift_j, grid=common_grid)
                )
            )
            differential_norm = terminal_norm(
                differential,
                grid=common_grid,
            )
            common_classification = classify_flip(
                diagnostic_label_h,
                diagnostic_label_fine,
                truth_label_h,
                truth_label_fine,
            )
            diagnostic_correct_h = diagnostic_label_h == truth_label_h
            diagnostic_correct_fine = (
                diagnostic_label_fine == truth_label_fine
            )
            flip_rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "coarse_grid": coarse_grid_count,
                    "fine_grid": fine_grid_count,
                    "left_candidate": candidate_ids[left],
                    "right_candidate": candidate_ids[right],
                    "diagnostic_context": "COMMON_192",
                    "diagnostic_label_h": diagnostic_label_h,
                    "diagnostic_label_H": diagnostic_label_fine,
                    "truth_label_h": truth_label_h,
                    "truth_label_H": truth_label_fine,
                    "diagnostic_flip": (
                        diagnostic_label_h != diagnostic_label_fine
                    ),
                    "truth_flip": truth_label_h != truth_label_fine,
                    "classification": common_classification,
                    "diagnostic_correct_h": diagnostic_correct_h,
                    "diagnostic_correct_H": diagnostic_correct_fine,
                    "flip_interpretation": interpret_diagnostic_flip(
                        diagnostic_label_h,
                        diagnostic_label_fine,
                        truth_label_h,
                        truth_label_fine,
                    ),
                    "pair_gap_h": float(
                        diagnostic_gaps_h[left, right]
                    ),
                    "pair_gap_H": float(
                        diagnostic_gaps_fine[left, right]
                    ),
                    "pair_margin_h": abs(
                        float(diagnostic_gaps_h[left, right])
                    ),
                    "pair_margin_H": abs(
                        float(diagnostic_gaps_fine[left, right])
                    ),
                    "truth_gap_h": float(truth_gaps_h[left, right]),
                    "truth_gap_H": float(truth_gaps_fine[left, right]),
                    "truth_tolerance_h": truth_tolerances[
                        coarse_grid_count
                    ],
                    "truth_tolerance_H": truth_tolerances[
                        fine_grid_count
                    ],
                    "candidate_drift_norm": candidate_drift_norm,
                    "candidate_differential_drift_norm": differential_norm,
                    "differential_tangential_norm": terminal_norm(
                        tangential_differential,
                        grid=common_grid,
                    ),
                    "differential_normal_norm": terminal_norm(
                        normal_differential,
                        grid=common_grid,
                    ),
                    "differential_core_1_4_norm": terminal_norm(
                        core_differential,
                        grid=common_grid,
                    ),
                    "differential_tail_5_7_norm": terminal_norm(
                        tail_differential,
                        grid=common_grid,
                    ),
                    "end_to_end_diagnostic_label_h": _label(
                        float(native_gaps_h[left, right]),
                        score_tolerance,
                    ),
                    "end_to_end_diagnostic_label_H": _label(
                        float(native_gaps_fine[left, right]),
                        score_tolerance,
                    ),
                    "end_to_end_diagnostic_flip": (
                        _label(
                            float(native_gaps_h[left, right]),
                            score_tolerance,
                        )
                        != _label(
                            float(native_gaps_fine[left, right]),
                            score_tolerance,
                        )
                    ),
                }
            )
            active = rank_active_drift(
                audits[coarse_grid_count].estimated_terminal_truth,
                audits[fine_grid_count].estimated_terminal_truth,
                coarse_terminal[left],
                coarse_terminal[right],
                fine_terminal[left],
                fine_terminal[right],
                grid=common_grid,
            )
            margin = abs(float(diagnostic_gaps_h[left, right]))
            rank_active_rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "coarse_grid": coarse_grid_count,
                    "fine_grid": fine_grid_count,
                    "left_candidate": candidate_ids[left],
                    "right_candidate": candidate_ids[right],
                    "pair_gap_h": float(
                        diagnostic_gaps_h[left, right]
                    ),
                    "pair_gap_H": float(
                        diagnostic_gaps_fine[left, right]
                    ),
                    "actual_gap_change": active.actual_change,
                    "first_order_gap_change": active.first_order,
                    "cross_term": active.cross_term,
                    "quadratic_candidate_term": (
                        active.quadratic_candidate_term
                    ),
                    "exact_reconstruction": active.exact_reconstruction,
                    "linearization_error": (
                        active.actual_change - active.first_order
                    ),
                    "fragility": (
                        abs(active.first_order)
                        / (margin + score_tolerance)
                    ),
                    "directed_fragility": (
                        -np.sign(
                            float(diagnostic_gaps_h[left, right])
                        )
                        * active.first_order
                        / (margin + score_tolerance)
                    ),
                    "margin_only_score": (
                        1.0 / (margin + score_tolerance)
                    ),
                    "pair_margin_h": margin,
                    "candidate_drift_norm": candidate_drift_norm,
                    "candidate_differential_drift_norm": differential_norm,
                    "differential_tangential_norm": terminal_norm(
                        tangential_differential,
                        grid=common_grid,
                    ),
                    "differential_normal_norm": terminal_norm(
                        normal_differential,
                        grid=common_grid,
                    ),
                    "differential_core_1_4_norm": terminal_norm(
                        core_differential,
                        grid=common_grid,
                    ),
                    "differential_tail_5_7_norm": terminal_norm(
                        tail_differential,
                        grid=common_grid,
                    ),
                    "diagnostic_flip": (
                        diagnostic_label_h != diagnostic_label_fine
                    ),
                    "truth_flip": truth_label_h != truth_label_fine,
                    "classification": common_classification,
                    "margin_bin": -1,
                    "within_sample_margin_quantile": -1.0,
                    "near_tie": False,
                }
            )

    modal_rows: list[dict[str, Any]] = []
    modal_summary_rows: list[dict[str, Any]] = []
    modal_objects: dict[int, dict[str, Any]] = {}
    for source_grid in grids:
        terminal_candidates = candidates[source_grid][:, -1]
        comparison = centered_comparison_svd(
            terminal_candidates,
            grid=common_grid,
            relative_tolerance=rank_tolerance,
        )
        if comparison.rank != candidate_count - 1:
            raise RuntimeError("candidate comparison rank changed from seven")
        oracle_attribution = modal_gap_attribution(
            truth_terminal,
            terminal_candidates,
            comparison,
            grid=common_grid,
        )
        diagnostic_attribution = modal_gap_attribution(
            audits[source_grid].estimated_terminal_truth,
            terminal_candidates,
            comparison,
            grid=common_grid,
        )
        modal_objects[source_grid] = {
            "comparison": comparison,
            "oracle": oracle_attribution,
            "diagnostic": diagnostic_attribution,
        }
        full_truth_gaps = pair_gap_matrix(truth_losses[source_grid])
        oracle_common_gaps = np.sum(
            oracle_attribution.contributions,
            axis=2,
        )
        full_diagnostic_gaps = pair_gap_matrix(audits[source_grid].scores)
        oracle_common_direct = pair_gap_matrix(
            _comparison_scores_for_target(
                truth_terminal,
                terminal_candidates,
                grid=common_grid,
            )
        )
        diagnostic_modal_gaps = np.sum(
            diagnostic_attribution.contributions,
            axis=2,
        )
        if (
            np.max(np.abs(oracle_common_gaps - oracle_common_direct))
            > 1.0e-10
            or np.max(
                np.abs(diagnostic_modal_gaps - full_diagnostic_gaps)
            )
            > 1.0e-10
        ):
            raise FloatingPointError("rank-seven modal gap replay failed")
        for left, right in pair_indices:
            for mode_index in range(comparison.rank):
                modal_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": split,
                        "source_grid": source_grid,
                        "left_candidate": candidate_ids[left],
                        "right_candidate": candidate_ids[right],
                        "mode_index": mode_index + 1,
                        "singular_value": float(
                            comparison.singular_values[mode_index]
                        ),
                        "mode_energy_fraction": float(
                            comparison.singular_values[mode_index] ** 2
                            / np.sum(comparison.singular_values**2)
                        ),
                        "oracle_gap_contribution": float(
                            oracle_attribution.contributions[
                                left, right, mode_index
                            ]
                        ),
                        "diagnostic_gap_contribution": float(
                            diagnostic_attribution.contributions[
                                left, right, mode_index
                            ]
                        ),
                        "oracle_common_full_gap": float(
                            oracle_common_gaps[left, right]
                        ),
                        "truth_1344_gap": float(
                            full_truth_gaps[left, right]
                        ),
                        "oracle_common_to_truth_1344_gap_error": float(
                            oracle_common_gaps[left, right]
                            - full_truth_gaps[left, right]
                        ),
                        "diagnostic_full_gap": float(
                            full_diagnostic_gaps[left, right]
                        ),
                        "truth_tolerance": truth_tolerances[source_grid],
                        "diagnostic_tolerance": score_tolerance,
                        "truth_margin_quantile": -1.0,
                        "near_tie": False,
                    }
                )
        for modal_rank in modal_ranks:
            oracle_scores = np.sum(
                oracle_attribution.partial_scores[:, :modal_rank],
                axis=1,
            )
            diagnostic_scores = np.sum(
                diagnostic_attribution.partial_scores[:, :modal_rank],
                axis=1,
            )
            oracle_eval = _pairwise_evaluation(
                oracle_scores,
                truth_losses[source_grid],
                score_tolerance=score_tolerance,
                truth_tolerance=truth_tolerances[source_grid],
            )
            diagnostic_eval = _pairwise_evaluation(
                diagnostic_scores,
                truth_losses[source_grid],
                score_tolerance=score_tolerance,
                truth_tolerance=truth_tolerances[source_grid],
            )
            oracle_top = _top1_evaluation(
                int(np.argmin(oracle_scores)),
                truth_losses[source_grid],
                truth_tolerance=truth_tolerances[source_grid],
            )
            diagnostic_top = _top1_evaluation(
                int(np.argmin(diagnostic_scores)),
                truth_losses[source_grid],
                truth_tolerance=truth_tolerances[source_grid],
            )
            oracle_labels = labels_from_gaps(
                pair_gap_matrix(oracle_scores),
                tolerance=truth_tolerances[source_grid],
            )
            full_truth_labels = truth_labels[source_grid]
            diagnostic_labels = labels_from_gaps(
                pair_gap_matrix(diagnostic_scores),
                tolerance=score_tolerance,
            )
            full_diagnostic_labels = labels_from_gaps(
                full_diagnostic_gaps,
                tolerance=score_tolerance,
            )
            upper = np.triu_indices(candidate_count, 1)
            modal_summary_rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "source_grid": source_grid,
                    "modal_rank": modal_rank,
                    "oracle_pairwise_credit": oracle_eval[
                        "pairwise_credit"
                    ],
                    "oracle_pairwise_comparable": oracle_eval[
                        "pairwise_comparable"
                    ],
                    "diagnostic_pairwise_credit": diagnostic_eval[
                        "pairwise_credit"
                    ],
                    "diagnostic_pairwise_comparable": diagnostic_eval[
                        "pairwise_comparable"
                    ],
                    "oracle_top1_tolerant": oracle_top["top1_tolerant"],
                    "diagnostic_top1_tolerant": diagnostic_top[
                        "top1_tolerant"
                    ],
                    "oracle_regret": oracle_top["absolute_regret"],
                    "diagnostic_regret": diagnostic_top[
                        "absolute_regret"
                    ],
                    "oracle_partial_label_mismatches": int(
                        np.count_nonzero(
                            oracle_labels[upper]
                            != full_truth_labels[upper]
                        )
                    ),
                    "diagnostic_partial_label_mismatches": int(
                        np.count_nonzero(
                            diagnostic_labels[upper]
                            != full_diagnostic_labels[upper]
                        )
                    ),
                }
            )

    restricted_coarse_count = 96
    restricted_fine_count = 192
    restricted_coarse_grid = PeriodicFourierGrid(
        restricted_coarse_count,
        float(arguments["physical_length"]),
    )
    fixed_coarse_candidates = periodic_fourier_resample(
        candidates[48],
        restricted_coarse_count,
    )
    fixed_audit_coarse = csr_grid_audit(
        fixed_coarse_candidates,
        initial_state=periodic_fourier_resample(
            initial_state,
            restricted_coarse_count,
        ),
        viscosity=viscosity,
        time_grid=time_grid,
        grid=restricted_coarse_grid,
        forcing=periodic_fourier_resample(
            forcing,
            restricted_coarse_count,
        ),
        rank_relative_tolerance=rank_tolerance,
        linear_relative_tolerance=linear_tolerance,
        maximum_iterations=maximum_iterations,
    )
    fixed_audit_fine = audits[48]
    max_score_replay_error = max(
        max_score_replay_error,
        float(np.max(np.abs(fixed_audit_coarse.scores - fixed_scores[96]))),
        float(np.max(np.abs(fixed_audit_fine.scores - fixed_scores[192]))),
    )
    fixed_comparison = centered_comparison_svd(
        fixed_coarse_candidates[:, -1],
        grid=restricted_coarse_grid,
        relative_tolerance=rank_tolerance,
    )
    adjoints = solve_terminal_mode_adjoints(
        fixed_audit_coarse.reference_trajectory,
        fixed_comparison.basis.T,
        viscosity=viscosity,
        time_grid=time_grid,
        grid=restricted_coarse_grid,
        relative_tolerance=float(arguments["adjoint_relative_tolerance"]),
        maximum_iterations=int(arguments["adjoint_maximum_iterations"]),
    )
    fine_correction_on_coarse = periodic_fourier_resample(
        fixed_audit_fine.correction_trajectory,
        restricted_coarse_count,
    )
    matched_residual = (
        defect_blocks(
            burgers_jacobian_action(
                fixed_audit_coarse.reference_trajectory,
                fine_correction_on_coarse,
                viscosity=viscosity,
                time_grid=time_grid,
                grid=restricted_coarse_grid,
            )
        )
        + fixed_audit_coarse.reference_defect_blocks
    )
    matched_residual_norm = residual_product_norm(
        matched_residual,
        time_grid=time_grid,
        grid=restricted_coarse_grid,
    )
    fine_target_on_coarse = periodic_fourier_resample(
        fixed_audit_fine.estimated_terminal_truth,
        restricted_coarse_count,
    )
    projected_fine_scores = _comparison_scores_for_target(
        fine_target_on_coarse,
        fixed_coarse_candidates[:, -1],
        grid=restricted_coarse_grid,
    )
    fixed_gaps_96 = pair_gap_matrix(fixed_scores[96])
    fixed_gaps_192 = pair_gap_matrix(fixed_scores[192])
    recomputed_fixed_gaps_96 = pair_gap_matrix(
        fixed_audit_coarse.scores
    )
    projected_fine_gaps = pair_gap_matrix(projected_fine_scores)
    reference_transfer_error = float(
        np.max(
            np.abs(
                periodic_fourier_resample(
                    fixed_audit_fine.reference_trajectory,
                    restricted_coarse_count,
                )
                - fixed_audit_coarse.reference_trajectory
            )
        )
    )
    if reference_transfer_error > 1.0e-11:
        raise FloatingPointError(
            "fixed-candidate references do not commute across 96/192"
        )
    coarse_condition = float(
        fixed_audit_coarse.restricted["restricted_jacobian_condition"]
    )
    fine_condition = float(
        fixed_audit_fine.restricted["restricted_jacobian_condition"]
    )
    coarse_min_gain = float(
        fixed_audit_coarse.restricted["restricted_jacobian_min_gain"]
    )
    fine_min_gain = float(
        fixed_audit_fine.restricted["restricted_jacobian_min_gain"]
    )
    restricted_rows: list[dict[str, Any]] = []
    for mode_index in range(fixed_comparison.rank):
        restricted_rows.append(
            {
                "record_type": "MODE",
                "sample_id": sample_id,
                "split": split,
                "mode_index": mode_index + 1,
                "left_candidate": "",
                "right_candidate": "",
                "kappa_mode": float(
                    adjoints.physical_dual_norms[mode_index]
                ),
                "kappa_pair": None,
                "adjoint_relative_residual": float(
                    adjoints.relative_residuals[mode_index]
                ),
                "adjoint_iterations": int(adjoints.iterations[mode_index]),
                "restricted_jacobian_condition_coarse": coarse_condition,
                "restricted_jacobian_condition_fine": fine_condition,
                "restricted_jacobian_min_gain_coarse": coarse_min_gain,
                "restricted_jacobian_min_gain_fine": fine_min_gain,
                "r036_residual_mismatch": float(
                    cross_metrics[(96, 192)][
                        "residual_mismatch_absolute"
                    ]
                ),
                "r036_restricted_jacobian_mismatch": float(
                    cross_metrics[(96, 192)][
                        "jacobian_epsilon_restricted_max"
                    ]
                ),
                "r036_correction_probe_commutator": float(
                    cross_metrics[(96, 192)][
                        "correction_probe_absolute"
                    ]
                ),
                "matched_coarse_residual_norm": matched_residual_norm,
                "kappa_times_matched_residual": None,
                "fixed_diagnostic_gap_error": None,
                "fixed_native_gap_change": None,
                "fixed_projected_gap_change": None,
                "fixed_frozen_projected_gap_change": None,
                "coarse_score_replay_gap_remainder": None,
                "adjoint_predicted_projected_gap_change": None,
                "adjoint_identity_error": None,
                "fine_task_projection_remainder": None,
                "proxy_envelope_covers_projected_gap": None,
                "envelope_to_projected_gap_ratio": None,
                "reference_transfer_max_error": reference_transfer_error,
                "fixed_coarse_linear_residual": float(
                    fixed_audit_coarse.relative_linear_residual
                ),
                "fixed_fine_linear_residual": float(
                    fixed_audit_fine.relative_linear_residual
                ),
                "fixed_coarse_linear_iterations": int(
                    fixed_audit_coarse.linear_iterations
                ),
                "fixed_fine_linear_iterations": int(
                    fixed_audit_fine.linear_iterations
                ),
            }
        )
    for left, right in pair_indices:
        kappa_pair = combined_pair_adjoint_norm(
            adjoints.euclidean_duals,
            (
                fixed_comparison.coordinates[left]
                - fixed_comparison.coordinates[right]
            ),
            time_grid=time_grid,
            grid=restricted_coarse_grid,
        )
        native_gap_change = float(
            fixed_gaps_192[left, right]
            - fixed_gaps_96[left, right]
        )
        projected_gap_change = float(
            projected_fine_gaps[left, right]
            - recomputed_fixed_gaps_96[left, right]
        )
        frozen_projected_gap_change = float(
            projected_fine_gaps[left, right]
            - fixed_gaps_96[left, right]
        )
        coarse_replay_remainder = float(
            recomputed_fixed_gaps_96[left, right]
            - fixed_gaps_96[left, right]
        )
        coefficients = (
            fixed_comparison.coordinates[left]
            - fixed_comparison.coordinates[right]
        )
        combined_dual = 2.0 * np.einsum(
            "r,rtn->tn",
            coefficients,
            adjoints.euclidean_duals,
            optimize=True,
        )
        adjoint_prediction = float(
            np.einsum(
                "tn,tn->",
                combined_dual,
                matched_residual,
                optimize=True,
            )
        )
        identity_error = adjoint_prediction - projected_gap_change
        proxy = kappa_pair * matched_residual_norm
        restricted_rows.append(
            {
                "record_type": "PAIR",
                "sample_id": sample_id,
                "split": split,
                "mode_index": "",
                "left_candidate": candidate_ids[left],
                "right_candidate": candidate_ids[right],
                "kappa_mode": None,
                "kappa_pair": kappa_pair,
                "adjoint_relative_residual": None,
                "adjoint_iterations": None,
                "restricted_jacobian_condition_coarse": coarse_condition,
                "restricted_jacobian_condition_fine": fine_condition,
                "restricted_jacobian_min_gain_coarse": coarse_min_gain,
                "restricted_jacobian_min_gain_fine": fine_min_gain,
                "r036_residual_mismatch": float(
                    cross_metrics[(96, 192)][
                        "residual_mismatch_absolute"
                    ]
                ),
                "r036_restricted_jacobian_mismatch": float(
                    cross_metrics[(96, 192)][
                        "jacobian_epsilon_restricted_max"
                    ]
                ),
                "r036_correction_probe_commutator": float(
                    cross_metrics[(96, 192)][
                        "correction_probe_absolute"
                    ]
                ),
                "matched_coarse_residual_norm": matched_residual_norm,
                "kappa_times_matched_residual": proxy,
                "fixed_diagnostic_gap_error": abs(native_gap_change),
                "fixed_native_gap_change": native_gap_change,
                "fixed_projected_gap_change": projected_gap_change,
                "fixed_frozen_projected_gap_change": (
                    frozen_projected_gap_change
                ),
                "coarse_score_replay_gap_remainder": (
                    coarse_replay_remainder
                ),
                "adjoint_predicted_projected_gap_change": (
                    adjoint_prediction
                ),
                "adjoint_identity_error": identity_error,
                "fine_task_projection_remainder": (
                    native_gap_change - frozen_projected_gap_change
                ),
                "proxy_envelope_covers_projected_gap": bool(
                    abs(projected_gap_change)
                    <= proxy + 64.0 * np.finfo(float).eps
                ),
                "envelope_to_projected_gap_ratio": (
                    proxy
                    / (abs(projected_gap_change) + score_tolerance)
                ),
                "reference_transfer_max_error": reference_transfer_error,
                "fixed_coarse_linear_residual": float(
                    fixed_audit_coarse.relative_linear_residual
                ),
                "fixed_fine_linear_residual": float(
                    fixed_audit_fine.relative_linear_residual
                ),
                "fixed_coarse_linear_iterations": int(
                    fixed_audit_coarse.linear_iterations
                ),
                "fixed_fine_linear_iterations": int(
                    fixed_audit_fine.linear_iterations
                ),
            }
        )

    scaled_pair = tuple(int(v) for v in arguments["scaled_drift_pair"])
    scaled_values = tuple(float(v) for v in arguments["scaled_drift_values"])
    scaled_coarse, scaled_fine = scaled_pair
    scaled_audits = {}
    drift_trajectory = candidates[scaled_fine] - candidates[scaled_coarse]
    for scale in scaled_values:
        if scale == 0.0:
            scaled_audits[scale] = audits[scaled_coarse]
        elif scale == 1.0:
            scaled_audits[scale] = audits[scaled_fine]
        else:
            scaled_audits[scale] = csr_grid_audit(
                candidates[scaled_coarse] + scale * drift_trajectory,
                initial_state=initial_state,
                viscosity=viscosity,
                time_grid=time_grid,
                grid=common_grid,
                forcing=forcing,
                rank_relative_tolerance=rank_tolerance,
                linear_relative_tolerance=linear_tolerance,
                maximum_iterations=maximum_iterations,
            )
    active_lookup = {
        (row["left_candidate"], row["right_candidate"]): row
        for row in rank_active_rows
        if (
            int(row["coarse_grid"]),
            int(row["fine_grid"]),
        )
        == scaled_pair
    }
    scaled_rows: list[dict[str, Any]] = []
    for left, right in pair_indices:
        pair_key = (candidate_ids[left], candidate_ids[right])
        active_row = active_lookup[pair_key]
        predictor = float(active_row["first_order_gap_change"])
        gaps = [
            float(
                scaled_audits[scale].scores[right]
                - scaled_audits[scale].scores[left]
            )
            for scale in scaled_values
        ]
        predicted_crossing = (
            None
            if predictor == 0.0
            else float(-gaps[0] / predictor)
        )
        observed_crossing = _observed_zero_crossing(scaled_values, gaps)
        for scale, gap in zip(scaled_values, gaps, strict=True):
            linear_prediction = gaps[0] + scale * predictor
            scaled_rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "coarse_grid": scaled_coarse,
                    "fine_grid": scaled_fine,
                    "left_candidate": candidate_ids[left],
                    "right_candidate": candidate_ids[right],
                    "scale": scale,
                    "diagnostic_gap": gap,
                    "linear_prediction": linear_prediction,
                    "linear_error": gap - linear_prediction,
                    "first_order_endpoint_predictor": predictor,
                    "predicted_flip_location": predicted_crossing,
                    "observed_flip_location": observed_crossing,
                    "flip_in_0_2": observed_crossing is not None,
                    "diagnostic_linear_residual": float(
                        scaled_audits[scale].relative_linear_residual
                    ),
                    "diagnostic_linear_iterations": int(
                        scaled_audits[scale].linear_iterations
                    ),
                }
            )

    source_grid = 192
    diagnostic_modal = modal_objects[source_grid]["diagnostic"]
    core_scores = np.sum(
        diagnostic_modal.partial_scores[:, :core_rank],
        axis=1,
    )
    full_scores = np.sum(diagnostic_modal.partial_scores, axis=1)
    audit_gap_error = np.max(
        np.abs(
            pair_gap_matrix(full_scores)
            - pair_gap_matrix(audits[source_grid].scores)
        )
    )
    if audit_gap_error > 1.0e-9:
        raise FloatingPointError("modal full-rank gaps differ from CSR scores")
    core_gaps = pair_gap_matrix(core_scores)
    full_gaps = pair_gap_matrix(full_scores)
    tail_gaps = full_gaps - core_gaps
    core_pair_labels = np.asarray(
        [
            _label(float(core_gaps[left, right]), score_tolerance)
            for left, right in pair_indices
        ],
        dtype=np.int8,
    )
    full_pair_labels = np.asarray(
        [
            _label(float(full_gaps[left, right]), score_tolerance)
            for left, right in pair_indices
        ],
        dtype=np.int8,
    )
    physics_uncertainty = np.abs(fixed_gaps_192 - fixed_gaps_96)
    drift_uncertainty = np.abs(
        pair_gap_matrix(audits[192].scores)
        - pair_gap_matrix(audits[96].scores)
    )
    tail_certified = np.zeros(len(pair_indices), dtype=np.bool_)
    robust_certified = np.zeros(len(pair_indices), dtype=np.bool_)
    for pair_index, (left, right) in enumerate(pair_indices):
        core_magnitude = abs(float(core_gaps[left, right]))
        tail_certified[pair_index] = (
            core_magnitude
            > abs(float(tail_gaps[left, right])) + score_tolerance
        )
        robust_certified[pair_index] = (
            core_magnitude
            > abs(float(tail_gaps[left, right]))
            + float(physics_uncertainty[left, right])
            + float(drift_uncertainty[left, right])
            + score_tolerance
        )

    def top1_covered(mask: NDArray[np.bool_]) -> tuple[int, bool]:
        winner = int(np.argmin(core_scores))
        for pair_index, (left, right) in enumerate(pair_indices):
            if winner not in (left, right):
                continue
            if not bool(mask[pair_index]):
                return winner, False
            opponent = right if winner == left else left
            if not (
                float(core_scores[opponent] - core_scores[winner]) > 0.0
            ):
                return winner, False
        return winner, True

    core_winner, tail_top_covered = top1_covered(tail_certified)
    _, robust_top_covered = top1_covered(robust_certified)
    full_winner = int(np.argmin(full_scores))
    tail_fallback_labels = np.where(
        tail_certified,
        core_pair_labels,
        full_pair_labels,
    ).astype(np.int8)
    robust_fallback_labels = np.where(
        robust_certified,
        core_pair_labels,
        full_pair_labels,
    ).astype(np.int8)
    variants = (
        (
            "FULL_RANK7",
            full_winner,
            full_pair_labels,
            np.ones(len(pair_indices), dtype=np.bool_),
            True,
            7,
            7,
            "FULL",
        ),
        (
            "FIXED_RANK4",
            core_winner,
            core_pair_labels,
            np.ones(len(pair_indices), dtype=np.bool_),
            True,
            4,
            4,
            "EMPIRICAL_UNCERTIFIED",
        ),
        (
            "TAIL_ADAPTIVE_FALLBACK",
            core_winner if tail_top_covered else full_winner,
            tail_fallback_labels,
            np.ones(len(pair_indices), dtype=np.bool_),
            True,
            7,
            7,
            "EMPIRICAL_TAIL_LOOKAHEAD_NO_PROBE_SAVING",
        ),
        (
            "TAIL_ADAPTIVE_ABSTAIN",
            core_winner if tail_top_covered else None,
            core_pair_labels,
            tail_certified,
            tail_top_covered,
            7,
            7,
            "EMPIRICAL_TAIL_LOOKAHEAD_NO_PROBE_SAVING",
        ),
        (
            "ROBUST_ADAPTIVE_FALLBACK",
            core_winner if robust_top_covered else full_winner,
            robust_fallback_labels,
            np.ones(len(pair_indices), dtype=np.bool_),
            True,
            7,
            7,
            "EMPIRICAL_RESOLUTION_LOOKAHEAD_NO_PROBE_SAVING",
        ),
        (
            "ROBUST_ADAPTIVE_ABSTAIN",
            core_winner if robust_top_covered else None,
            core_pair_labels,
            robust_certified,
            robust_top_covered,
            7,
            7,
            "EMPIRICAL_RESOLUTION_LOOKAHEAD_NO_PROBE_SAVING",
        ),
    )
    adaptive_rows: list[dict[str, Any]] = []
    for (
        variant,
        selected,
        pair_labels,
        pair_mask,
        top1_coverage,
        top1_probes,
        pairwise_probes,
        status,
    ) in variants:
        pair_evaluation = _pairwise_label_evaluation(
            pair_labels,
            truth_losses[source_grid],
            truth_tolerance=truth_tolerances[source_grid],
            eligible=pair_mask if "ABSTAIN" in variant else None,
        )
        top_evaluation = _top1_evaluation(
            selected if top1_coverage else None,
            truth_losses[source_grid],
            truth_tolerance=truth_tolerances[source_grid],
        )
        adaptive_rows.append(
            {
                "sample_id": sample_id,
                "split": split,
                "source_grid": source_grid,
                "variant": variant,
                "status": status,
                "selected_candidate": (
                    "" if selected is None else candidate_ids[selected]
                ),
                "top1_covered": bool(top1_coverage),
                "top1_tolerant": top_evaluation["top1_tolerant"],
                "top1_strict": top_evaluation["top1_strict"],
                "absolute_regret": top_evaluation["absolute_regret"],
                "pairwise_accuracy": pair_evaluation["pairwise_accuracy"],
                "pairwise_credit": pair_evaluation["pairwise_credit"],
                "pairwise_comparable": pair_evaluation[
                    "pairwise_comparable"
                ],
                "pairwise_considered": pair_evaluation[
                    "pairwise_considered"
                ],
                "pairwise_coverage": pair_evaluation[
                    "pairwise_coverage"
                ],
                "adjoint_probe_count": top1_probes,
                "top1_adjoint_probe_count": top1_probes,
                "pairwise_adjoint_probe_count": pairwise_probes,
                "csr_primal_solve_count": 1,
                "tail_certified_pair_fraction": float(
                    np.mean(tail_certified)
                ),
                "robust_certified_pair_fraction": float(
                    np.mean(robust_certified)
                ),
                "tail_top1_covered": bool(tail_top_covered),
                "robust_top1_covered": bool(robust_top_covered),
            }
        )

    return {
        "sample_index": sample_index,
        "max_score_replay_error": max_score_replay_error,
        "drift_rows": drift_rows,
        "flip_rows": flip_rows,
        "modal_rows": modal_rows,
        "modal_summary_rows": modal_summary_rows,
        "rank_active_rows": rank_active_rows,
        "scaled_rows": scaled_rows,
        "restricted_rows": restricted_rows,
        "adaptive_rows": adaptive_rows,
    }


def _quantiles(values: Iterable[float]) -> dict[str, float | None]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"median": None, "p95": None, "maximum": None}
    return {
        "median": float(np.quantile(array, 0.5)),
        "p95": float(np.quantile(array, 0.95)),
        "maximum": float(np.max(array)),
    }


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-3 or abs(value) >= 1.0e4:
        return f"{value:.3e}"
    return f"{value:.{digits}f}"


def _assign_margin_metadata(
    rank_active_rows: list[dict[str, Any]],
    modal_rows: list[dict[str, Any]],
    *,
    grid_pairs: Sequence[tuple[int, int]],
    near_tie_quantile: float,
    margin_bin_count: int,
) -> None:
    for coarse_grid, fine_grid in grid_pairs:
        sample_ids = sorted(
            {
                str(row["sample_id"])
                for row in rank_active_rows
                if (
                    int(row["coarse_grid"]),
                    int(row["fine_grid"]),
                )
                == (coarse_grid, fine_grid)
            }
        )
        for sample_id in sample_ids:
            selected = [
                row
                for row in rank_active_rows
                if (
                    int(row["coarse_grid"]),
                    int(row["fine_grid"]),
                    str(row["sample_id"]),
                )
                == (coarse_grid, fine_grid, sample_id)
            ]
            margins = np.asarray(
                [float(row["pair_margin_h"]) for row in selected],
                dtype=np.float64,
            )
            bins = quantile_bin_indices(
                margins,
                bin_count=margin_bin_count,
            )
            ranks = rankdata(margins, method="average") / margins.size
            threshold = float(np.quantile(margins, near_tie_quantile))
            for row, bin_index, margin_rank in zip(
                selected,
                bins,
                ranks,
                strict=True,
            ):
                row["margin_bin"] = int(bin_index)
                row["within_sample_margin_quantile"] = float(margin_rank)
                row["near_tie"] = bool(
                    float(row["pair_margin_h"]) <= threshold
                )
    for source_grid in sorted(
        {int(row["source_grid"]) for row in modal_rows}
    ):
        sample_ids = sorted(
            {
                str(row["sample_id"])
                for row in modal_rows
                if int(row["source_grid"]) == source_grid
            }
        )
        for sample_id in sample_ids:
            pair_keys: dict[tuple[str, str], float] = {}
            for row in modal_rows:
                if (
                    int(row["source_grid"]) != source_grid
                    or str(row["sample_id"]) != sample_id
                ):
                    continue
                key = (
                    str(row["left_candidate"]),
                    str(row["right_candidate"]),
                )
                pair_keys[key] = abs(float(row["truth_1344_gap"]))
            keys = list(pair_keys)
            margins = np.asarray(
                [pair_keys[key] for key in keys],
                dtype=np.float64,
            )
            ranks = rankdata(margins, method="average") / margins.size
            threshold = float(np.quantile(margins, near_tie_quantile))
            metadata = {
                key: (float(rank), bool(pair_keys[key] <= threshold))
                for key, rank in zip(keys, ranks, strict=True)
            }
            for row in modal_rows:
                if (
                    int(row["source_grid"]) != source_grid
                    or str(row["sample_id"]) != sample_id
                ):
                    continue
                key = (
                    str(row["left_candidate"]),
                    str(row["right_candidate"]),
                )
                quantile, near_tie = metadata[key]
                row["truth_margin_quantile"] = quantile
                row["near_tie"] = near_tie


def _modal_aggregate(
    summary_rows: Sequence[Mapping[str, Any]],
    modal_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        groups[(int(row["source_grid"]), int(row["modal_rank"]))].append(row)
    result = []
    for (source_grid, modal_rank), rows in sorted(groups.items()):
        pair_modes: dict[
            tuple[str, str, str],
            list[Mapping[str, Any]],
        ] = defaultdict(list)
        for modal_row in modal_rows:
            if int(modal_row["source_grid"]) != source_grid:
                continue
            pair_modes[
                (
                    str(modal_row["sample_id"]),
                    str(modal_row["left_candidate"]),
                    str(modal_row["right_candidate"]),
                )
            ].append(modal_row)
        truncation = {
            "near_count": 0,
            "ordinary_count": 0,
            "oracle_near_mismatch": 0,
            "oracle_ordinary_mismatch": 0,
            "diagnostic_near_mismatch": 0,
            "diagnostic_ordinary_mismatch": 0,
        }
        common_to_1344_errors: list[float] = []
        for records in pair_modes.values():
            ordered = sorted(
                records,
                key=lambda item: int(item["mode_index"]),
            )
            oracle_partial_gap = sum(
                float(item["oracle_gap_contribution"])
                for item in ordered[:modal_rank]
            )
            diagnostic_partial_gap = sum(
                float(item["diagnostic_gap_contribution"])
                for item in ordered[:modal_rank]
            )
            truth_tolerance = float(ordered[0]["truth_tolerance"])
            diagnostic_tolerance = float(
                ordered[0]["diagnostic_tolerance"]
            )
            oracle_mismatch = (
                _label(oracle_partial_gap, truth_tolerance)
                != _label(
                    float(ordered[0]["truth_1344_gap"]),
                    truth_tolerance,
                )
            )
            diagnostic_mismatch = (
                _label(diagnostic_partial_gap, diagnostic_tolerance)
                != _label(
                    float(ordered[0]["diagnostic_full_gap"]),
                    diagnostic_tolerance,
                )
            )
            common_to_1344_errors.append(
                abs(
                    float(
                        ordered[0][
                            "oracle_common_to_truth_1344_gap_error"
                        ]
                    )
                )
            )
            prefix = "near" if bool(ordered[0]["near_tie"]) else "ordinary"
            truncation[f"{prefix}_count"] += 1
            truncation[f"oracle_{prefix}_mismatch"] += int(
                oracle_mismatch
            )
            truncation[f"diagnostic_{prefix}_mismatch"] += int(
                diagnostic_mismatch
            )
        oracle_comparable = sum(
            int(row["oracle_pairwise_comparable"]) for row in rows
        )
        diagnostic_comparable = sum(
            int(row["diagnostic_pairwise_comparable"]) for row in rows
        )
        oracle_mismatch_total = int(
            truncation["oracle_near_mismatch"]
            + truncation["oracle_ordinary_mismatch"]
        )
        diagnostic_mismatch_total = int(
            truncation["diagnostic_near_mismatch"]
            + truncation["diagnostic_ordinary_mismatch"]
        )
        if oracle_mismatch_total != sum(
            int(row["oracle_partial_label_mismatches"]) for row in rows
        ):
            raise FloatingPointError(
                "oracle modal truncation counts do not reconcile"
            )
        if diagnostic_mismatch_total != sum(
            int(row["diagnostic_partial_label_mismatches"])
            for row in rows
        ):
            raise FloatingPointError(
                "diagnostic modal truncation counts do not reconcile"
            )
        result.append(
            {
                "source_grid": source_grid,
                "modal_rank": modal_rank,
                "oracle_pairwise_accuracy": (
                    None
                    if oracle_comparable == 0
                    else float(
                        sum(
                            float(row["oracle_pairwise_credit"])
                            for row in rows
                        )
                        / oracle_comparable
                    )
                ),
                "diagnostic_pairwise_accuracy": (
                    None
                    if diagnostic_comparable == 0
                    else float(
                        sum(
                            float(row["diagnostic_pairwise_credit"])
                            for row in rows
                        )
                        / diagnostic_comparable
                    )
                ),
                "oracle_top1_tolerant": int(
                    sum(bool(row["oracle_top1_tolerant"]) for row in rows)
                ),
                "diagnostic_top1_tolerant": int(
                    sum(
                        bool(row["diagnostic_top1_tolerant"])
                        for row in rows
                    )
                ),
                "oracle_regret_mean": float(
                    np.mean([float(row["oracle_regret"]) for row in rows])
                ),
                "diagnostic_regret_mean": float(
                    np.mean(
                        [float(row["diagnostic_regret"]) for row in rows]
                    )
                ),
                "oracle_partial_label_mismatches": oracle_mismatch_total,
                "diagnostic_partial_label_mismatches": (
                    diagnostic_mismatch_total
                ),
                "oracle_near_tie_mismatch_rate": float(
                    truncation["oracle_near_mismatch"]
                    / max(truncation["near_count"], 1)
                ),
                "oracle_ordinary_mismatch_rate": float(
                    truncation["oracle_ordinary_mismatch"]
                    / max(truncation["ordinary_count"], 1)
                ),
                "diagnostic_near_tie_mismatch_rate": float(
                    truncation["diagnostic_near_mismatch"]
                    / max(truncation["near_count"], 1)
                ),
                "diagnostic_ordinary_mismatch_rate": float(
                    truncation["diagnostic_ordinary_mismatch"]
                    / max(truncation["ordinary_count"], 1)
                ),
                "near_tie_pair_count": int(truncation["near_count"]),
                "ordinary_pair_count": int(truncation["ordinary_count"]),
                "common_to_1344_gap_error_max": float(
                    max(common_to_1344_errors, default=0.0)
                ),
                "sample_count": len(rows),
            }
        )
    return result


def _rank_active_aggregate(
    rows: Sequence[Mapping[str, Any]],
    *,
    grid_pairs: Sequence[tuple[int, int]],
) -> list[dict[str, Any]]:
    result = []
    for pair in grid_pairs:
        selected = [
            row
            for row in rows
            if (int(row["coarse_grid"]), int(row["fine_grid"])) == pair
        ]
        flips = np.asarray(
            [bool(row["diagnostic_flip"]) for row in selected],
            dtype=np.bool_,
        )
        predictor = np.asarray(
            [float(row["first_order_gap_change"]) for row in selected]
        )
        actual = np.asarray(
            [float(row["actual_gap_change"]) for row in selected]
        )
        fragility = np.asarray([float(row["fragility"]) for row in selected])
        directed_fragility = np.asarray(
            [float(row["directed_fragility"]) for row in selected]
        )
        margin_only = np.asarray(
            [float(row["margin_only_score"]) for row in selected]
        )
        drift_norm = np.asarray(
            [
                float(row["candidate_differential_drift_norm"])
                for row in selected
            ]
        )
        bin_rates = {}
        for bin_index in sorted({int(row["margin_bin"]) for row in selected}):
            mask = np.asarray(
                [int(row["margin_bin"]) == bin_index for row in selected]
            )
            bin_rates[str(bin_index)] = {
                "count": int(np.count_nonzero(mask)),
                "flip_rate": float(np.mean(flips[mask])),
            }
        result.append(
            {
                "grid_pair": pair,
                "flip_count": int(np.count_nonzero(flips)),
                "pair_count": len(selected),
                "predictor_correlation": correlation_summary(
                    predictor,
                    actual,
                ),
                "fragility_auroc": binary_auroc(flips, fragility),
                "directed_fragility_auroc": binary_auroc(
                    flips,
                    directed_fragility,
                ),
                "margin_only_auroc": binary_auroc(flips, margin_only),
                "drift_norm_auroc": binary_auroc(flips, drift_norm),
                "margin_bin_flip_rates": bin_rates,
                "linearization_error": _quantiles(
                    abs(
                        float(row["linearization_error"])
                    )
                    for row in selected
                ),
            }
        )
    return result


def _adaptive_aggregate(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["variant"])].append(row)
    result = []
    for variant, records in sorted(groups.items()):
        top_covered = [
            row for row in records if bool(row["top1_covered"])
        ]
        comparable = sum(
            int(row["pairwise_comparable"]) for row in records
        )
        credit = sum(float(row["pairwise_credit"]) for row in records)
        result.append(
            {
                "variant": variant,
                "sample_count": len(records),
                "top1_coverage": float(len(top_covered) / len(records)),
                "top1_tolerant": (
                    None
                    if not top_covered
                    else float(
                        np.mean(
                            [
                                bool(row["top1_tolerant"])
                                for row in top_covered
                            ]
                        )
                    )
                ),
                "mean_regret": (
                    None
                    if not top_covered
                    else float(
                        np.mean(
                            [
                                float(row["absolute_regret"])
                                for row in top_covered
                            ]
                        )
                    )
                ),
                "pairwise_accuracy": (
                    None if comparable == 0 else float(credit / comparable)
                ),
                "pairwise_coverage": float(
                    np.mean(
                        [
                            float(row["pairwise_coverage"])
                            for row in records
                        ]
                    )
                ),
                "mean_adjoint_probe_count": float(
                    np.mean(
                        [
                            int(row["adjoint_probe_count"])
                            for row in records
                        ]
                    )
                ),
                "mean_top1_adjoint_probe_count": float(
                    np.mean(
                        [
                            int(row["top1_adjoint_probe_count"])
                            for row in records
                        ]
                    )
                ),
                "mean_pairwise_adjoint_probe_count": float(
                    np.mean(
                        [
                            int(row["pairwise_adjoint_probe_count"])
                            for row in records
                        ]
                    )
                ),
                "mean_csr_primal_solve_count": float(
                    np.mean(
                        [
                            int(row["csr_primal_solve_count"])
                            for row in records
                        ]
                    )
                ),
            }
        )
    return result


def _hypothesis_judgments(
    *,
    config: Mapping[str, Any],
    pretruth: Mapping[str, NDArray[Any]],
    flip_rows: Sequence[Mapping[str, Any]],
    drift_rows: Sequence[Mapping[str, Any]],
    modal_rows: Sequence[Mapping[str, Any]],
    modal_aggregate: Sequence[Mapping[str, Any]],
    rank_active_aggregate: Sequence[Mapping[str, Any]],
    restricted_rows: Sequence[Mapping[str, Any]],
    adaptive_aggregate: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    analysis = config["analysis"]
    grids = np.asarray(pretruth["diagnostic_space_points"], dtype=np.int64)
    fixed_index = int(
        np.flatnonzero(
            np.asarray(pretruth["scenario_names"]) == "fixed_candidate"
        )[0]
    )
    index96 = int(np.flatnonzero(grids == 96)[0])
    index192 = int(np.flatnonzero(grids == 192)[0])
    fixed_scores_96 = np.asarray(
        pretruth["scores"][fixed_index, index96],
        dtype=np.float64,
    )
    fixed_scores_192 = np.asarray(
        pretruth["scores"][fixed_index, index192],
        dtype=np.float64,
    )
    if fixed_scores_96.shape != fixed_scores_192.shape:
        raise RuntimeError("fixed-candidate score arrays changed shape")
    audited_sample_count = len(
        {str(row["sample_id"]) for row in flip_rows}
    )
    fixed_scores_96 = fixed_scores_96[:audited_sample_count]
    fixed_scores_192 = fixed_scores_192[:audited_sample_count]
    upper = np.triu_indices(fixed_scores_96.shape[1], 1)
    h1_flips = 0
    for scores_96, scores_192 in zip(
        fixed_scores_96,
        fixed_scores_192,
        strict=True,
    ):
        labels_96 = labels_from_gaps(
            pair_gap_matrix(scores_96),
            tolerance=1.0e-12,
        )
        labels_192 = labels_from_gaps(
            pair_gap_matrix(scores_192),
            tolerance=1.0e-12,
        )
        h1_flips += int(
            np.count_nonzero(labels_96[upper] != labels_192[upper])
        )

    diagnostic_flips = [
        row
        for row in flip_rows
        if (
            int(row["coarse_grid"]),
            int(row["fine_grid"]),
        )
        == (96, 192)
        and bool(row["diagnostic_flip"])
    ]
    covariant = [
        row
        for row in diagnostic_flips
        if bool(row["truth_flip"])
    ]
    covariant_fraction = (
        None
        if not diagnostic_flips
        else len(covariant) / len(diagnostic_flips)
    )

    primary_drift_rows = [
        row
        for row in drift_rows
        if (
            int(row["coarse_grid"]),
            int(row["fine_grid"]),
        )
        == (96, 192)
    ]
    tangential = np.asarray(
        [
            float(row["tangential_drift_ratio"])
            for row in primary_drift_rows
        ]
    )
    normal = np.asarray(
        [float(row["normal_drift_ratio"]) for row in primary_drift_rows]
    )
    angle = np.asarray(
        [
            float(row["maximum_principal_angle_degrees"])
            for row in primary_drift_rows
        ]
    )
    normal_scaled = np.asarray(
        [
            float(row["normal_over_sigma_min"])
            for row in primary_drift_rows
        ]
    )
    tangential_scaled = np.asarray(
        [
            float(row["tangential_over_sigma_min"])
            for row in primary_drift_rows
        ]
    )
    normal_angle = correlation_summary(normal_scaled, angle)["spearman"]
    tangent_angle = correlation_summary(tangential_scaled, angle)["spearman"]
    h3_supported = (
        float(np.median(tangential)) > float(np.median(normal))
    )

    modal_rank4 = next(
        row
        for row in modal_aggregate
        if int(row["source_grid"]) == 192 and int(row["modal_rank"]) == 4
    )
    source192_rows = [
        row for row in modal_rows if int(row["source_grid"]) == 192
    ]
    pair_modes: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in source192_rows:
        pair_modes[
            (
                str(row["sample_id"]),
                str(row["left_candidate"]),
                str(row["right_candidate"]),
            )
        ].append(row)
    ordinary_correct = 0
    ordinary_total = 0
    near_correct = 0
    near_total = 0
    for rows in pair_modes.values():
        ordered = sorted(rows, key=lambda item: int(item["mode_index"]))
        rank4_gap = sum(
            float(row["oracle_gap_contribution"])
            for row in ordered[:4]
        )
        truth_gap = float(ordered[0]["truth_1344_gap"])
        tolerance = float(ordered[0]["truth_tolerance"])
        full_label = _label(truth_gap, tolerance)
        rank4_label = _label(rank4_gap, tolerance)
        if bool(ordered[0]["near_tie"]):
            near_total += 1
            near_correct += int(rank4_label == full_label)
        else:
            ordinary_total += 1
            ordinary_correct += int(rank4_label == full_label)
    ordinary_accuracy = ordinary_correct / max(ordinary_total, 1)
    near_accuracy = near_correct / max(near_total, 1)
    h4_supported = (
        ordinary_accuracy
        >= float(
            analysis["ordinary_margin_rank4_accuracy_threshold"]
        )
        and near_accuracy < ordinary_accuracy
        and int(modal_rank4["oracle_partial_label_mismatches"]) > 0
    )

    rank_active_96_192 = next(
        row
        for row in rank_active_aggregate
        if tuple(row["grid_pair"]) == (96, 192)
    )
    fragility_auc = rank_active_96_192["fragility_auroc"]
    directed_auc = rank_active_96_192["directed_fragility_auroc"]
    margin_auc = rank_active_96_192["margin_only_auroc"]
    drift_auc = rank_active_96_192["drift_norm_auroc"]
    predictor_pearson = rank_active_96_192[
        "predictor_correlation"
    ]["pearson"]
    h5_supported = (
        int(rank_active_96_192["flip_count"])
        >= int(analysis["descriptive_minimum_flip_count"])
        and fragility_auc is not None
        and directed_auc is not None
        and fragility_auc
        >= float(analysis["descriptive_auroc_support_threshold"])
        and directed_auc
        >= float(analysis["descriptive_auroc_support_threshold"])
        and (
            drift_auc is None
            or fragility_auc - drift_auc
            >= float(
                analysis["descriptive_auroc_advantage_threshold"]
            )
        )
        and predictor_pearson is not None
        and predictor_pearson >= 0.9
    )

    pair_restricted = [
        row for row in restricted_rows if row["record_type"] == "PAIR"
    ]
    mode_restricted = [
        row for row in restricted_rows if row["record_type"] == "MODE"
    ]
    bound_coverage = float(
        np.mean(
            [
                bool(row["proxy_envelope_covers_projected_gap"])
                for row in pair_restricted
            ]
        )
    )
    max_adjoint_residual = max(
        float(row["adjoint_relative_residual"]) for row in mode_restricted
    )
    restricted_correlation = correlation_summary(
        np.asarray(
            [
                float(row["kappa_times_matched_residual"])
                for row in pair_restricted
            ]
        ),
        np.asarray(
            [
                float(row["fixed_diagnostic_gap_error"])
                for row in pair_restricted
            ]
        ),
    )
    identity_errors = np.asarray(
        [
            abs(float(row["adjoint_identity_error"]))
            for row in pair_restricted
        ],
        dtype=np.float64,
    )
    envelope_ratios = np.asarray(
        [
            float(row["envelope_to_projected_gap_ratio"])
            for row in pair_restricted
        ],
        dtype=np.float64,
    )
    median_envelope_ratio = float(np.median(envelope_ratios))
    h6_numerically_valid = (
        max_adjoint_residual
        < float(analysis["restricted_identity_absolute_tolerance"])
        and float(np.max(identity_errors))
        < float(analysis["restricted_identity_absolute_tolerance"])
    )
    h6_supported = (
        h6_numerically_valid
        and h1_flips == 0
        and bound_coverage >= 0.95
        and median_envelope_ratio
        <= float(
            analysis["restricted_envelope_median_ratio_threshold"]
        )
        and restricted_correlation["spearman"] is not None
        and restricted_correlation["spearman"] >= 0.3
    )
    h6_status = (
        "SUPPORTED"
        if h6_supported
        else (
            "NOT_SUPPORTED"
            if h6_numerically_valid
            else "INCONCLUSIVE"
        )
    )

    adaptive = {
        str(row["variant"]): row for row in adaptive_aggregate
    }
    fallback = adaptive["TAIL_ADAPTIVE_FALLBACK"]
    full = adaptive["FULL_RANK7"]
    probe_reduction = (
        7.0 - float(fallback["mean_adjoint_probe_count"])
    ) / 3.0
    same_reliability = (
        np.isclose(
            float(fallback["top1_tolerant"]),
            float(full["top1_tolerant"]),
            rtol=0.0,
            atol=1.0e-12,
        )
        and np.isclose(
            float(fallback["pairwise_accuracy"]),
            float(full["pairwise_accuracy"]),
            rtol=0.0,
            atol=1.0e-12,
        )
    )
    h7_status = (
        "INCONCLUSIVE"
        if (
            same_reliability
            and probe_reduction
            >= float(analysis["adaptive_probe_reduction_threshold"])
        )
        else "NOT_SUPPORTED"
    )
    h7_evidence = (
        "Probe-count pilot is favorable but CSR-P still uses one primal solve "
        "for every variant; no measured wall-time reduction was implemented."
        if h7_status == "INCONCLUSIVE"
        else (
            "The actual-tail gate consumes all seven task probes before it "
            "can decide; no probe or primal-solve reduction was demonstrated."
        )
    )

    return [
        {
            "hypothesis": "1. fixed-candidate diagnostic 96→192 ranking convergence",
            "status": "SUPPORTED" if h1_flips == 0 else "NOT_SUPPORTED",
            "evidence": f"Exact fixed-candidate pair-label flips: {h1_flips}.",
        },
        {
            "hypothesis": "2. remaining flips are mainly truth-covariant candidate changes",
            "status": (
                "INCONCLUSIVE"
                if covariant_fraction is None
                else (
                    "SUPPORTED"
                    if covariant_fraction > 0.5
                    else "NOT_SUPPORTED"
                )
            ),
            "evidence": (
                "No diagnostic flips."
                if covariant_fraction is None
                else (
                    f"{len(covariant)}/{len(diagnostic_flips)} common-grid "
                    "diagnostic flips co-occur with a truth-label change."
                )
            ),
        },
        {
            "hypothesis": "3. candidate drift is mainly comparison-tangential",
            "status": "SUPPORTED" if h3_supported else "NOT_SUPPORTED",
            "evidence": (
                f"96→192 median tangential/normal ratios "
                f"{np.median(tangential):.4f}/{np.median(normal):.4f}; "
                f"angle Spearman normal/tangential scaled predictors "
                f"{_fmt(normal_angle)}/{_fmt(tangent_angle)}."
            ),
        },
        {
            "hypothesis": "4. modes 1–4 handle ordinary margins; 5–7 resolve near ties",
            "status": "SUPPORTED" if h4_supported else "INCONCLUSIVE",
            "evidence": (
                f"Rank-4 oracle label accuracy ordinary/near-tie "
                f"{ordinary_accuracy:.4f}/{near_accuracy:.4f}; "
                f"all-pair rank-4 mismatches "
                f"{modal_rank4['oracle_partial_label_mismatches']}."
            ),
        },
        {
            "hypothesis": "5. rank-active drift divided by margin predicts flips",
            "status": "SUPPORTED" if h5_supported else "INCONCLUSIVE",
            "evidence": (
                f"96→192 fragility/drift AUROC "
                f"{_fmt(fragility_auc)}/{_fmt(drift_auc)}; "
                f"directed/margin-only AUROC "
                f"{_fmt(directed_auc)}/{_fmt(margin_auc)}; "
                f"flip support {rank_active_96_192['flip_count']}; "
                f"predictor-vs-actual Pearson {_fmt(predictor_pearson)}."
            ),
        },
        {
            "hypothesis": "6. task-restricted physics stability explains fixed stability",
            "status": h6_status,
            "evidence": (
                f"Adjoint envelope coverage {bound_coverage:.4f}, median "
                f"envelope/gap ratio {_fmt(median_envelope_ratio)}; "
                f"maximum identity error {np.max(identity_errors):.3e}; "
                f"maximum adjoint residual {max_adjoint_residual:.3e}; "
                f"proxy/error Spearman "
                f"{_fmt(restricted_correlation['spearman'])}; "
                f"fixed flips {h1_flips}."
            ),
        },
        {
            "hypothesis": "7. margin-adaptive rank reduces cost without reliability loss",
            "status": h7_status,
            "evidence": h7_evidence,
        },
    ]


def _render_report(
    *,
    config: Mapping[str, Any],
    source_hashes: Mapping[str, str],
    git_state: Mapping[str, Any],
    sample_count: int,
    wall_seconds: float,
    max_score_replay_error: float,
    flip_rows: Sequence[Mapping[str, Any]],
    drift_rows: Sequence[Mapping[str, Any]],
    modal_aggregate: Sequence[Mapping[str, Any]],
    rank_active_aggregate: Sequence[Mapping[str, Any]],
    scaled_rows: Sequence[Mapping[str, Any]],
    restricted_rows: Sequence[Mapping[str, Any]],
    adaptive_aggregate: Sequence[Mapping[str, Any]],
    hypotheses: Sequence[Mapping[str, str]],
    sanity_only: bool,
) -> str:
    lines = [
        "# Candidate-bundle rank stability audit",
        "",
        "> 状态：**exploratory post-truth R036/FNO8 audit；not confirmatory**。",
        "> 本报告解释既有结果，不用于候选筛选、阈值调优或确认性算法收益。",
        (
            "> **SANITY PREFIX ONLY：本产物的假说状态均被强制设为 "
            "INCONCLUSIVE，不可作为科学结论引用。**"
            if sanity_only
            else ""
        ),
        "",
        "## 审计范围",
        "",
        f"- 样本：{sample_count} 个已揭盲 OOD inputs；候选：8 个 FNO checkpoints。",
        "- 所有候选轨迹先 Fourier lift 到冻结的 192 点共同空间。",
        "- primary truth-covariant audit 在共同 192 点 diagnostic 上比较 candidate bundles；",
        "  native-grid end-to-end labels 作为附加列保留。",
        "- `core=4` 只是一项可证伪 pilot，不被当作真实秩。",
        f"- 运行耗时：{wall_seconds:.2f} s；common-score replay 最大误差："
        f"{max_score_replay_error:.3e}。",
        "",
        "## 1. Truth-covariant flip audit",
        "",
    ]
    for pair in ((48, 96), (96, 192), (48, 192)):
        selected = [
            row
            for row in flip_rows
            if (int(row["coarse_grid"]), int(row["fine_grid"])) == pair
        ]
        counts = Counter(str(row["classification"]) for row in selected)
        common_flips = np.asarray(
            [bool(row["diagnostic_flip"]) for row in selected],
            dtype=np.bool_,
        )
        end_to_end_flips = np.asarray(
            [bool(row["end_to_end_diagnostic_flip"]) for row in selected],
            dtype=np.bool_,
        )
        interpretation_counts = Counter(
            str(row["flip_interpretation"])
            for row in selected
            if bool(row["diagnostic_flip"])
        )
        lines.append(
            f"- {pair[0]}→{pair[1]}："
            f"`NO_FLIP={counts['NO_FLIP']}`，"
            f"`DIAGNOSTIC_AND_TRUTH_FLIP={counts['DIAGNOSTIC_AND_TRUTH_FLIP']}`，"
            f"`DIAGNOSTIC_ONLY_FLIP={counts['DIAGNOSTIC_ONLY_FLIP']}`，"
            f"`TRUTH_ONLY_FLIP={counts['TRUTH_ONLY_FLIP']}`；"
            f"common/end-to-end flip={np.count_nonzero(common_flips)}/"
            f"{np.count_nonzero(end_to_end_flips)}，"
            f"end-to-end-only={np.count_nonzero(end_to_end_flips & ~common_flips)}；"
            f"common flip 判读：corrective="
            f"{interpretation_counts['CORRECTIVE_FLIP']}，degrading="
            f"{interpretation_counts['DEGRADING_FLIP']}，tracks-both="
            f"{interpretation_counts['TRACKS_TRUTH_AT_BOTH_ENDPOINTS']}，"
            f"wrong-both={interpretation_counts['WRONG_AT_BOTH_ENDPOINTS']}。"
        )
    lines.extend(
        [
            "",
            "这些计数使用带 tie 状态的三值标签；tie transition 也被视为 label change。",
            "因此只有 `DIAGNOSTIC_AND_TRUTH_FLIP` 能直接解释为同步追踪，不能把全部",
            "diagnostic flip 自动归因于真实候选变化。共同空间仍翻转表示",
            "candidate-realization 是 active mechanism；end-to-end-only 仅标为",
            "discretization-sensitive，不被强行解释成纯 selector error。",
            "",
            "## 2. Candidate drift 三分解",
            "",
            "| Grid pair | common median | tangential median | normal median | core 1–4 median | tail 5–7 median | angle median |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pair in ((48, 96), (96, 192), (48, 192)):
        selected = [
            row
            for row in drift_rows
            if (int(row["coarse_grid"]), int(row["fine_grid"])) == pair
        ]
        med = lambda key: float(
            np.median([float(row[key]) for row in selected])
        )
        lines.append(
            f"| {pair[0]}→{pair[1]} | {_fmt(med('common_drift_ratio'))} | "
            f"{_fmt(med('tangential_drift_ratio'))} | "
            f"{_fmt(med('normal_drift_ratio'))} | "
            f"{_fmt(med('core_1_4_drift_ratio'))} | "
            f"{_fmt(med('tail_5_7_drift_ratio'))} | "
            f"{_fmt(med('maximum_principal_angle_degrees'))}° |"
        )
    primary_drift_summary = [
        row
        for row in drift_rows
        if (
            int(row["coarse_grid"]),
            int(row["fine_grid"]),
        )
        == (96, 192)
    ]
    normal_corr = correlation_summary(
        np.asarray(
            [
                float(row["normal_over_sigma_min"])
                for row in primary_drift_summary
            ]
        ),
        np.asarray(
            [
                float(row["maximum_principal_angle_degrees"])
                for row in primary_drift_summary
            ]
        ),
    )
    tangent_corr = correlation_summary(
        np.asarray(
            [
                float(row["tangential_over_sigma_min"])
                for row in primary_drift_summary
            ]
        ),
        np.asarray(
            [
                float(row["maximum_principal_angle_degrees"])
                for row in primary_drift_summary
            ]
        ),
    )
    primary_flips = [
        row
        for row in flip_rows
        if (
            int(row["coarse_grid"]),
            int(row["fine_grid"]),
        )
        == (96, 192)
    ]
    primary_flip_labels = np.asarray(
        [bool(row["diagnostic_flip"]) for row in primary_flips],
        dtype=np.bool_,
    )

    def drift_enrichment(key: str) -> tuple[float | None, float | None, float | None]:
        values = np.asarray(
            [float(row[key]) for row in primary_flips],
            dtype=np.float64,
        )
        if not np.any(primary_flip_labels) or np.all(primary_flip_labels):
            return None, None, None
        return (
            float(np.median(values[primary_flip_labels])),
            float(np.median(values[~primary_flip_labels])),
            binary_auroc(primary_flip_labels, values),
        )

    tangent_enrichment = drift_enrichment("differential_tangential_norm")
    normal_enrichment = drift_enrichment("differential_normal_norm")
    core_enrichment = drift_enrichment("differential_core_1_4_norm")
    tail_enrichment = drift_enrichment("differential_tail_5_7_norm")
    lines.extend(
        [
            "",
            f"96→192 角度与 `normal/sigma_min`、`tangential/sigma_min` 的 Spearman "
            f"分别为 {_fmt(normal_corr['spearman'])} 和 "
            f"{_fmt(tangent_corr['spearman'])}。比例满足的是物理 metric 下的",
            "正交分解；small angle 不被当作 rank stability 的充分条件。",
            "",
            "96→192 flip/non-flip pair differential drift 的 median 与 flip-AUROC：",
            f"`tangent={_fmt(tangent_enrichment[0])}/"
            f"{_fmt(tangent_enrichment[1])}, AUC={_fmt(tangent_enrichment[2])}`；",
            f"`normal={_fmt(normal_enrichment[0])}/"
            f"{_fmt(normal_enrichment[1])}, AUC={_fmt(normal_enrichment[2])}`；",
            f"`core1–4={_fmt(core_enrichment[0])}/"
            f"{_fmt(core_enrichment[1])}, AUC={_fmt(core_enrichment[2])}`；",
            f"`tail5–7={_fmt(tail_enrichment[0])}/"
            f"{_fmt(tail_enrichment[1])}, AUC={_fmt(tail_enrichment[2])}`。",
            "",
            "## 3. Modal gap attribution",
            "",
            "| Grid | modes | oracle pair acc. | diagnostic pair acc. | oracle top-1 | diagnostic top-1 | oracle/diagnostic regret | oracle trunc. flips | diagnostic trunc. flips | oracle near/ordinary flip rate |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in modal_aggregate:
        lines.append(
            f"| {row['source_grid']} | {row['modal_rank']} | "
            f"{_fmt(row['oracle_pairwise_accuracy'])} | "
            f"{_fmt(row['diagnostic_pairwise_accuracy'])} | "
            f"{row['oracle_top1_tolerant']}/{row['sample_count']} | "
            f"{row['diagnostic_top1_tolerant']}/{row['sample_count']} | "
            f"{_fmt(row['oracle_regret_mean'])}/"
            f"{_fmt(row['diagnostic_regret_mean'])} | "
            f"{row['oracle_partial_label_mismatches']} | "
            f"{row['diagnostic_partial_label_mismatches']} | "
            f"{_fmt(row['oracle_near_tie_mismatch_rate'])}/"
            f"{_fmt(row['oracle_ordinary_mismatch_rate'])} |"
        )
    rank7_transfer_error = max(
        float(row["common_to_1344_gap_error_max"])
        for row in modal_aggregate
        if int(row["modal_rank"]) == 7
    )
    lines.extend(
        [
            "",
            "`r_alg=7` 始终保留。上表检验的是截断后的 decision fidelity，",
            "而不是用 95.5% energy 直接宣布 rank 4。`near-tie` 定义为每个",
            "input 内 28 个 1344-truth pair margins 的 bottom 10%，避免把",
            "split 或输入尺度差异误当成 tail-mode 机制。",
            f"common-192 oracle gap 与 1344 truth gap 最大差异为 "
            f"{_fmt(rank7_transfer_error)}，两者在 CSV 中分列。",
            "",
            "## 4. Rank-active drift",
            "",
            "| Grid pair | flips | predictor Pearson | |predictor|/margin AUROC | directed AUROC | margin-only AUROC | drift-norm AUROC | linearization error median |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rank_active_aggregate:
        lines.append(
            f"| {row['grid_pair'][0]}→{row['grid_pair'][1]} | "
            f"{row['flip_count']}/{row['pair_count']} | "
            f"{_fmt(row['predictor_correlation']['pearson'])} | "
            f"{_fmt(row['fragility_auroc'])} | "
            f"{_fmt(row['directed_fragility_auroc'])} | "
            f"{_fmt(row['margin_only_auroc'])} | "
            f"{_fmt(row['drift_norm_auroc'])} | "
            f"{_fmt(row['linearization_error']['median'])} |"
        )
    lines.extend(
        [
            "",
            "AUROC 以每个 pair 为描述性单位，不被当作独立统计重复；margin-bin",
            "flip rates 保存在 `rank_active_drift.csv`。",
            "",
            "## 5. Scaled-drift path",
            "",
        ]
    )
    path_actual = np.asarray(
        [float(row["diagnostic_gap"]) for row in scaled_rows]
    )
    path_prediction = np.asarray(
        [float(row["linear_prediction"]) for row in scaled_rows]
    )
    path_corr = correlation_summary(path_prediction, path_actual)
    path_error = _quantiles(
        abs(float(row["linear_error"])) for row in scaled_rows
    )
    crossings: dict[tuple[str, str, str], tuple[float | None, float | None]] = {}
    for row in scaled_rows:
        key = (
            str(row["sample_id"]),
            str(row["left_candidate"]),
            str(row["right_candidate"]),
        )
        crossings[key] = (
            (
                None
                if row["predicted_flip_location"] in ("", None)
                else float(row["predicted_flip_location"])
            ),
            (
                None
                if row["observed_flip_location"] in ("", None)
                else float(row["observed_flip_location"])
            ),
        )
    crossing_errors = [
        abs(predicted - observed)
        for predicted, observed in crossings.values()
        if predicted is not None
        and observed is not None
        and 0.0 <= predicted <= 2.0
    ]
    lines.extend(
        [
            f"- 0≤s≤2 全路径 gap 的 linear-prediction Pearson："
            f"{_fmt(path_corr['pearson'])}。",
            f"- 绝对线性误差 median/p95/max："
            f"{_fmt(path_error['median'])}/"
            f"{_fmt(path_error['p95'])}/"
            f"{_fmt(path_error['maximum'])}。",
            f"- 同时存在 [0,2] predicted/observed crossing 的 pair："
            f"{len(crossing_errors)}；位置 MAE："
            f"{_fmt(None if not crossing_errors else float(np.mean(crossing_errors)))}。",
            "",
            "## 6. Task-restricted physics stability",
            "",
        ]
    )
    mode_rows = [
        row for row in restricted_rows if row["record_type"] == "MODE"
    ]
    pair_rows = [
        row for row in restricted_rows if row["record_type"] == "PAIR"
    ]
    max_adjoint_residual = max(
        float(row["adjoint_relative_residual"]) for row in mode_rows
    )
    coverage = float(
        np.mean(
            [
                bool(row["proxy_envelope_covers_projected_gap"])
                for row in pair_rows
            ]
        )
    )
    physics_corr = correlation_summary(
        np.asarray(
            [
                float(row["kappa_times_matched_residual"])
                for row in pair_rows
            ]
        ),
        np.asarray(
            [float(row["fixed_diagnostic_gap_error"]) for row in pair_rows]
        ),
    )
    commutator_samples = [
        row
        for row in mode_rows
        if int(row["mode_index"]) == 1
    ]
    residual_commutator = _quantiles(
        float(row["r036_residual_mismatch"])
        for row in commutator_samples
    )
    jacobian_mismatch = _quantiles(
        float(row["r036_restricted_jacobian_mismatch"])
        for row in commutator_samples
    )
    correction_commutator = _quantiles(
        float(row["r036_correction_probe_commutator"])
        for row in commutator_samples
    )
    matched_residual_summary = _quantiles(
        float(row["matched_coarse_residual_norm"])
        for row in commutator_samples
    )
    adjoint_identity_error = _quantiles(
        abs(float(row["adjoint_identity_error"])) for row in pair_rows
    )
    coarse_replay_remainder = _quantiles(
        abs(float(row["coarse_score_replay_gap_remainder"]))
        for row in pair_rows
    )
    envelope_ratio = _quantiles(
        float(row["envelope_to_projected_gap_ratio"])
        for row in pair_rows
    )
    task_projection_remainder = _quantiles(
        abs(float(row["fine_task_projection_remainder"]))
        for row in pair_rows
    )
    lines.extend(
        [
            f"- mode adjoint 最大相对残差：{max_adjoint_residual:.3e}。",
            f"- fixed 96→192 residual mismatch / restricted epsilon_J / "
            f"correction-probe commutator 的 median："
            f"{_fmt(residual_commutator['median'])}/"
            f"{_fmt(jacobian_mismatch['median'])}/"
            f"{_fmt(correction_commutator['median'])}。",
            f"- operator-matched coarse residual norm median："
            f"{_fmt(matched_residual_summary['median'])}；adjoint identity "
            f"absolute error p95：{_fmt(adjoint_identity_error['p95'])}；"
            f"frozen-score replay remainder p95："
            f"{_fmt(coarse_replay_remainder['p95'])}。",
            f"- `kappa_pair × matched residual` 的离散 Cauchy envelope "
            f"覆盖 96-grid projected diagnostic gap change："
            f"{coverage:.2%}；envelope/gap median："
            f"{_fmt(envelope_ratio['median'])}；与 native gap error 的 "
            f"Spearman：{_fmt(physics_corr['spearman'])}。",
            f"- 192-native gap 与 96-projected gap change 的 remainder p95："
            f"{_fmt(task_projection_remainder['p95'])}；它不被算进上述离散 envelope。",
            "- `restricted_jacobian_condition_{coarse,fine}` 是状态方向上的 generalized gain ratio；",
            "  `kappa_mode/kappa_pair` 是 task adjoint dual norm。二者不是同一量，",
            "  已在 CSV 中分列。",
            "",
            "## 7. Margin-adaptive rank pilot",
            "",
            "| Variant | top-1 coverage | top-1 tolerant | pair coverage | pair acc. | mean regret | top-1 probes | pairwise probes | primal solves |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in adaptive_aggregate:
        lines.append(
            f"| {row['variant']} | {_fmt(row['top1_coverage'])} | "
            f"{_fmt(row['top1_tolerant'])} | "
            f"{_fmt(row['pairwise_coverage'])} | "
            f"{_fmt(row['pairwise_accuracy'])} | "
            f"{_fmt(row['mean_regret'])} | "
            f"{_fmt(row['mean_top1_adjoint_probe_count'])} | "
            f"{_fmt(row['mean_pairwise_adjoint_probe_count'])} | "
            f"{_fmt(row['mean_csr_primal_solve_count'])} |"
        )
    lines.extend(
        [
            "",
            "本 pilot 用实际 modes 5–7 tail 决定 fallback/abstain；在 CSR-A 中先看到",
            "该 tail 就已需要全部 7 probes，因此 adaptive variants 诚实计为 7，",
            "没有 probe saving。现有 CSR-P 对 core/full 也都要一次 shared primal solve。",
            "",
            "## 8. 假说裁决",
            "",
            "| Hypothesis | Verdict | Evidence |",
            "|---|---|---|",
        ]
    )
    for row in hypotheses:
        lines.append(
            f"| {row['hypothesis']} | **{row['status']}** | "
            f"{row['evidence']} |"
        )
    lines.extend(
        [
            "",
            "## 统计与主张边界",
            "",
            f"- pair-level AUROC/correlation 是机制描述，不把 "
            f"{sample_count * 28} pairs 当作独立重复。",
            "- 所有阈值和 core rank 在本轮运行前写入配置，但数据已经揭盲；结果仍是 exploratory。",
            "- 任何 adaptive-rank 收益必须在 fresh inputs 或 fresh ensembles 的冻结协议下复核。",
            "- adaptive tail gate 使用已观察的实际 tail，属于 empirical look-ahead，",
            "  不是 formal truth/continuum certificate。",
            "",
            "## Reproducibility",
            "",
            f"- Code commit at launch: `{git_state['commit']}`",
            f"- Dirty at launch: `{git_state['dirty']}`",
            f"- Config schema: `{config['schema']}`",
        ]
    )
    base_residual_max = max(
        max(
            float(row["diagnostic_linear_residual_h"]),
            float(row["diagnostic_linear_residual_H"]),
        )
        for row in drift_rows
    )
    base_iteration_max = max(
        max(
            int(row["diagnostic_linear_iterations_h"]),
            int(row["diagnostic_linear_iterations_H"]),
        )
        for row in drift_rows
    )
    scaled_residual_max = max(
        float(row["diagnostic_linear_residual"]) for row in scaled_rows
    )
    scaled_iteration_max = max(
        int(row["diagnostic_linear_iterations"]) for row in scaled_rows
    )
    fixed_residual_max = max(
        max(
            float(row["fixed_coarse_linear_residual"]),
            float(row["fixed_fine_linear_residual"]),
        )
        for row in restricted_rows
    )
    fixed_iteration_max = max(
        max(
            int(row["fixed_coarse_linear_iterations"]),
            int(row["fixed_fine_linear_iterations"]),
        )
        for row in restricted_rows
    )
    lines.extend(
        [
            f"- Linear relative residual max (base/scaled/fixed): "
            f"`{base_residual_max:.3e}/{scaled_residual_max:.3e}/"
            f"{fixed_residual_max:.3e}`",
            f"- Linear iterations max (base/scaled/fixed): "
            f"`{base_iteration_max}/{scaled_iteration_max}/"
            f"{fixed_iteration_max}`",
            "- Failed worker policy: fail the run; no failed sample is dropped.",
            "- Random seeds: none; this audit is deterministic conditional on "
            "the hash-bound R036 arrays.",
        ]
    )
    for name, digest in sorted(source_hashes.items()):
        lines.append(f"- `{name}`: `{digest}`")
    lines.append("")
    return "\n".join(lines)


def run_candidate_bundle_audit(
    *,
    config_path: Path,
    output_directory: Path,
    sample_limit: int | None = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run the complete post-truth candidate-bundle audit."""

    repository_root = Path(__file__).resolve().parents[2]
    config_path = (
        config_path
        if config_path.is_absolute()
        else repository_root / config_path
    ).resolve()
    config = load_candidate_bundle_config(config_path)
    git_state = _git_state(repository_root)
    if git_state["dirty"] and not allow_dirty:
        raise RuntimeError("formal exploratory run requires a clean git tree")
    output_directory = output_directory.resolve()
    if output_directory.exists():
        raise FileExistsError(output_directory)
    source_directory = Path(config["source"]["r036_directory"]).resolve()
    expected_hashes = config["source"]["expected_sha256"]
    source_paths = {
        name: source_directory / name for name in expected_hashes
    }
    observed_hashes = {}
    for name, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        observed_hashes[name] = _file_sha256(path)
        if observed_hashes[name] != expected_hashes[name]:
            raise RuntimeError(f"R036 source hash mismatch for {name}")
    multigrid_config_path = Path(config["source"]["multigrid_config"])
    if not multigrid_config_path.is_absolute():
        multigrid_config_path = repository_root / multigrid_config_path
    multigrid_config = load_multigrid_config(multigrid_config_path)
    frozen_protocol = json.loads(
        source_paths["LOSS_GRID_PROTOCOL_FROZEN.json"].read_text(
            encoding="utf-8"
        )
    )
    if frozen_protocol["resolved_config"] != multigrid_config:
        raise RuntimeError("current multigrid config differs from R036 freeze")

    with np.load(
        source_paths["PRETRUTH_AUDIT.npz"],
        allow_pickle=False,
    ) as archive:
        pretruth = {name: np.asarray(archive[name]) for name in archive.files}
    with np.load(
        source_paths["POSTTRUTH_AUDIT.npz"],
        allow_pickle=False,
    ) as archive:
        posttruth = {name: np.asarray(archive[name]) for name in archive.files}
    with np.load(
        source_paths["ORACLE_TERMINALS.npz"],
        allow_pickle=False,
    ) as archive:
        oracle = {name: np.asarray(archive[name]) for name in archive.files}
    sample_count = int(pretruth["sample_ids"].size)
    if sample_limit is not None:
        if not 1 <= int(sample_limit) <= sample_count:
            raise ValueError("sample_limit lies outside R036")
        sample_count = int(sample_limit)
    candidate_ids = tuple(str(v) for v in pretruth["candidate_ids"].tolist())
    grids = tuple(
        int(value) for value in pretruth["diagnostic_space_points"].tolist()
    )
    if grids != (48, 96, 192) or len(candidate_ids) != 8:
        raise RuntimeError("R036 candidate/grid contract changed")
    scenario_names = tuple(
        str(value) for value in pretruth["scenario_names"].tolist()
    )
    fixed_index = scenario_names.index("fixed_candidate")
    native_index = scenario_names.index("checkpoint_reevaluation")
    grid_index = {grid: index for index, grid in enumerate(grids)}
    grid_pairs = tuple(
        tuple(int(v) for v in pair)
        for pair in config["analysis"]["grid_pairs"]
    )
    pair_index = {
        tuple(int(v) for v in pair): index
        for index, pair in enumerate(pretruth["grid_pairs"].tolist())
    }

    common_count = int(config["analysis"]["common_space_points"])
    physical_length = float(pretruth["physical_length"].item())
    common_grid = PeriodicFourierGrid(common_count, physical_length)
    physical_times = np.asarray(pretruth["physical_times"], dtype=np.float64)
    time_grid = TimeGrid.from_physical(physical_times)
    source_bundle = library_module.load_truth_free_ood_bundle(
        Path(multigrid_config["source"]["prediction_bundle"])
    )
    materialized = library_module.materialize_pilot_ood_inputs(
        protocol_config_path=Path(
            multigrid_config["source"]["protocol_config"]
        ),
        grid=common_grid,
        time_grid=time_grid,
        split_counts=multigrid_config["source"]["split_counts"],
    )
    if (
        tuple(materialized.sample_ids[:sample_count])
        != tuple(str(v) for v in pretruth["sample_ids"][:sample_count])
        or tuple(source_bundle["sample_ids"][:sample_count].tolist())
        != tuple(str(v) for v in pretruth["sample_ids"][:sample_count])
    ):
        raise RuntimeError("materialized inputs do not match R036 samples")

    candidate_bundles = {
        grid: periodic_fourier_resample(
            np.asarray(
                pretruth[
                    f"checkpoint_reevaluation_trajectories_{grid}"
                ][:sample_count],
                dtype=np.float64,
            ),
            common_count,
        )
        for grid in grids
    }
    truth_common = periodic_fourier_resample(
        np.asarray(oracle["terminal_1344"][:sample_count], dtype=np.float64),
        common_count,
    )
    score_tolerance = float(
        multigrid_config["selector"]["selector_score_tie_tolerance"]
    )
    start = time.perf_counter()
    arguments = []
    for sample_index_value in range(sample_count):
        cross_metrics = {}
        for pair in grid_pairs:
            index = pair_index[pair]
            cross_metrics[pair] = {
                "principal_angle": float(
                    pretruth["principal_angle_max_degrees"][
                        native_index, index, sample_index_value
                    ]
                ),
                "residual_mismatch_absolute": float(
                    pretruth["residual_mismatch_absolute"][
                        fixed_index, index, sample_index_value
                    ]
                ),
                "correction_probe_absolute": float(
                    pretruth["correction_probe_jacobian_absolute"][
                        fixed_index, index, sample_index_value
                    ]
                ),
                "jacobian_epsilon_restricted_max": float(
                    pretruth["jacobian_epsilon_restricted_max"][
                        fixed_index, index, sample_index_value
                    ]
                ),
            }
        arguments.append(
            {
                "sample_index": sample_index_value,
                "sample_id": str(
                    pretruth["sample_ids"][sample_index_value]
                ),
                "split": str(
                    pretruth["sample_split_labels"][sample_index_value]
                ),
                "candidate_ids": candidate_ids,
                "grids": grids,
                "grid_pairs": grid_pairs,
                "common_space_points": common_count,
                "physical_length": physical_length,
                "physical_times": physical_times,
                "candidates": {
                    grid: candidate_bundles[grid][sample_index_value]
                    for grid in grids
                },
                "initial_state": materialized.initial_states[
                    sample_index_value
                ],
                "forcing": materialized.forcing_trajectories[
                    sample_index_value
                ],
                "viscosity": float(
                    materialized.viscosities[sample_index_value]
                ),
                "truth_terminal": truth_common[sample_index_value],
                "truth_losses": {
                    grid: posttruth["losses_1344"][
                        native_index,
                        grid_index[grid],
                        sample_index_value,
                    ]
                    for grid in grids
                },
                "truth_labels": {
                    grid: posttruth["truth_pair_labels_1344"][
                        native_index,
                        grid_index[grid],
                        sample_index_value,
                    ]
                    for grid in grids
                },
                "truth_tolerances": {
                    grid: float(
                        posttruth["truth_tolerance"][
                            native_index,
                            grid_index[grid],
                            sample_index_value,
                        ]
                    )
                    for grid in grids
                },
                "native_scores": {
                    grid: pretruth["scores"][
                        native_index,
                        grid_index[grid],
                        sample_index_value,
                    ]
                    for grid in grids
                },
                "expected_common_scores": {
                    grid: pretruth["native_on_common_scores"][
                        grid_index[grid],
                        sample_index_value,
                    ]
                    for grid in grids
                },
                "fixed_scores": {
                    grid: pretruth["scores"][
                        fixed_index,
                        grid_index[grid],
                        sample_index_value,
                    ]
                    for grid in grids
                },
                "cross_metrics": cross_metrics,
                "rank_relative_tolerance": float(
                    multigrid_config["selector"][
                        "comparison_rank_relative_tolerance"
                    ]
                ),
                "linear_relative_tolerance": float(
                    multigrid_config["selector"][
                        "linear_relative_tolerance"
                    ]
                ),
                "maximum_iterations": int(
                    multigrid_config["selector"]["maximum_iterations"]
                ),
                "score_tolerance": score_tolerance,
                "core_rank": int(
                    config["analysis"]["exploratory_core_rank"]
                ),
                "modal_ranks": tuple(
                    int(v) for v in config["analysis"]["modal_ranks"]
                ),
                "scaled_drift_pair": tuple(
                    int(v) for v in config["analysis"]["scaled_drift_pair"]
                ),
                "scaled_drift_values": tuple(
                    float(v)
                    for v in config["analysis"]["scaled_drift_values"]
                ),
                "adjoint_relative_tolerance": float(
                    config["analysis"]["adjoint_relative_tolerance"]
                ),
                "adjoint_maximum_iterations": int(
                    config["analysis"]["adjoint_maximum_iterations"]
                ),
            }
        )

    collected: dict[str, list[dict[str, Any]]] = {
        "drift_rows": [],
        "flip_rows": [],
        "modal_rows": [],
        "modal_summary_rows": [],
        "rank_active_rows": [],
        "scaled_rows": [],
        "restricted_rows": [],
        "adaptive_rows": [],
    }
    replay_errors = []
    workers = min(int(config["execution"]["workers"]), sample_count)
    context = multiprocessing.get_context(
        config["execution"]["multiprocessing_start_method"]
    )
    thread_limit = str(int(config["execution"]["worker_thread_limit"]))
    previous_thread_environment = {
        variable: os.environ.get(variable)
        for variable in _THREAD_LIMIT_VARIABLES
    }
    for variable in _THREAD_LIMIT_VARIABLES:
        os.environ[variable] = thread_limit
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(int(config["execution"]["worker_thread_limit"]),),
        ) as executor:
            futures = {
                executor.submit(_sample_worker, value): int(
                    value["sample_index"]
                )
                for value in arguments
            }
            completed = 0
            for future in as_completed(futures):
                result = future.result()
                replay_errors.append(
                    float(result["max_score_replay_error"])
                )
                for name in collected:
                    collected[name].extend(result[name])
                completed += 1
                if (
                    completed == 1
                    or completed % max(1, sample_count // 10) == 0
                ):
                    print(
                        f"[candidate-bundle] completed "
                        f"{completed}/{sample_count} with {workers} workers",
                        flush=True,
                    )
    finally:
        for variable, previous in previous_thread_environment.items():
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
    max_score_replay_error = max(replay_errors, default=0.0)
    if max_score_replay_error > float(
        config["analysis"]["score_replay_absolute_tolerance"]
    ):
        raise RuntimeError(
            "recomputed common scores differ from R036: "
            f"{max_score_replay_error}"
        )
    for rows in collected.values():
        rows.sort(
            key=lambda row: (
                str(row.get("sample_id", "")),
                int(row.get("coarse_grid", row.get("source_grid", 0))),
                int(row.get("fine_grid", 0)),
                str(row.get("left_candidate", "")),
                str(row.get("right_candidate", "")),
                int(row.get("mode_index", 0) or 0),
                float(row.get("scale", 0.0)),
                str(row.get("variant", "")),
                str(row.get("record_type", "")),
            )
        )
    _assign_margin_metadata(
        collected["rank_active_rows"],
        collected["modal_rows"],
        grid_pairs=grid_pairs,
        near_tie_quantile=float(config["analysis"]["near_tie_quantile"]),
        margin_bin_count=int(config["analysis"]["margin_bin_count"]),
    )
    modal_aggregate = _modal_aggregate(
        collected["modal_summary_rows"],
        collected["modal_rows"],
    )
    rank_active_aggregate = _rank_active_aggregate(
        collected["rank_active_rows"],
        grid_pairs=grid_pairs,
    )
    adaptive_aggregate = _adaptive_aggregate(collected["adaptive_rows"])
    hypotheses = _hypothesis_judgments(
        config=config,
        pretruth=pretruth,
        flip_rows=collected["flip_rows"],
        drift_rows=collected["drift_rows"],
        modal_rows=collected["modal_rows"],
        modal_aggregate=modal_aggregate,
        rank_active_aggregate=rank_active_aggregate,
        restricted_rows=collected["restricted_rows"],
        adaptive_aggregate=adaptive_aggregate,
    )
    sanity_only = sample_limit is not None
    if sanity_only:
        hypotheses = [
            {
                "hypothesis": row["hypothesis"],
                "status": "INCONCLUSIVE",
                "evidence": (
                    "SANITY_PREFIX_ONLY; the complete 90-input domain was "
                    "not evaluated."
                ),
            }
            for row in hypotheses
        ]
    wall_seconds = time.perf_counter() - start
    report = _render_report(
        config=config,
        source_hashes=observed_hashes,
        git_state=git_state,
        sample_count=sample_count,
        wall_seconds=wall_seconds,
        max_score_replay_error=max_score_replay_error,
        flip_rows=collected["flip_rows"],
        drift_rows=collected["drift_rows"],
        modal_aggregate=modal_aggregate,
        rank_active_aggregate=rank_active_aggregate,
        scaled_rows=collected["scaled_rows"],
        restricted_rows=collected["restricted_rows"],
        adaptive_aggregate=adaptive_aggregate,
        hypotheses=hypotheses,
        sanity_only=sanity_only,
    )
    fieldnames = {
        "drift_decomposition.csv": (
            "sample_id",
            "split",
            "coarse_grid",
            "fine_grid",
            "comparison_rank",
            "minimum_singular_value",
            "common_drift_ratio",
            "tangential_drift_ratio",
            "normal_drift_ratio",
            "core_1_4_drift_ratio",
            "tail_5_7_drift_ratio",
            "total_drift_norm",
            "centered_drift_norm",
            "common_drift_norm",
            "tangential_drift_norm",
            "normal_drift_norm",
            "core_1_4_drift_norm",
            "tail_5_7_drift_norm",
            "normal_over_sigma_min",
            "tangential_over_sigma_min",
            "maximum_principal_angle_degrees",
            "r036_maximum_principal_angle_degrees",
            "diagnostic_linear_residual_h",
            "diagnostic_linear_residual_H",
            "diagnostic_linear_iterations_h",
            "diagnostic_linear_iterations_H",
        ),
        "truth_covariant_flips.csv": (
            "sample_id",
            "split",
            "coarse_grid",
            "fine_grid",
            "left_candidate",
            "right_candidate",
            "diagnostic_context",
            "diagnostic_label_h",
            "diagnostic_label_H",
            "truth_label_h",
            "truth_label_H",
            "diagnostic_flip",
            "truth_flip",
            "classification",
            "diagnostic_correct_h",
            "diagnostic_correct_H",
            "flip_interpretation",
            "pair_gap_h",
            "pair_gap_H",
            "pair_margin_h",
            "pair_margin_H",
            "truth_gap_h",
            "truth_gap_H",
            "truth_tolerance_h",
            "truth_tolerance_H",
            "candidate_drift_norm",
            "candidate_differential_drift_norm",
            "differential_tangential_norm",
            "differential_normal_norm",
            "differential_core_1_4_norm",
            "differential_tail_5_7_norm",
            "end_to_end_diagnostic_label_h",
            "end_to_end_diagnostic_label_H",
            "end_to_end_diagnostic_flip",
        ),
        "modal_gap_attribution.csv": (
            "sample_id",
            "split",
            "source_grid",
            "left_candidate",
            "right_candidate",
            "mode_index",
            "singular_value",
            "mode_energy_fraction",
            "oracle_gap_contribution",
            "diagnostic_gap_contribution",
            "oracle_common_full_gap",
            "truth_1344_gap",
            "oracle_common_to_truth_1344_gap_error",
            "diagnostic_full_gap",
            "truth_tolerance",
            "diagnostic_tolerance",
            "truth_margin_quantile",
            "near_tie",
        ),
        "rank_active_drift.csv": (
            "sample_id",
            "split",
            "coarse_grid",
            "fine_grid",
            "left_candidate",
            "right_candidate",
            "pair_gap_h",
            "pair_gap_H",
            "actual_gap_change",
            "first_order_gap_change",
            "cross_term",
            "quadratic_candidate_term",
            "exact_reconstruction",
            "linearization_error",
            "fragility",
            "directed_fragility",
            "margin_only_score",
            "pair_margin_h",
            "candidate_drift_norm",
            "candidate_differential_drift_norm",
            "differential_tangential_norm",
            "differential_normal_norm",
            "differential_core_1_4_norm",
            "differential_tail_5_7_norm",
            "diagnostic_flip",
            "truth_flip",
            "classification",
            "margin_bin",
            "within_sample_margin_quantile",
            "near_tie",
        ),
        "scaled_drift_paths.csv": (
            "sample_id",
            "split",
            "coarse_grid",
            "fine_grid",
            "left_candidate",
            "right_candidate",
            "scale",
            "diagnostic_gap",
            "linear_prediction",
            "linear_error",
            "first_order_endpoint_predictor",
            "predicted_flip_location",
            "observed_flip_location",
            "flip_in_0_2",
            "diagnostic_linear_residual",
            "diagnostic_linear_iterations",
        ),
        "restricted_stability.csv": (
            "record_type",
            "sample_id",
            "split",
            "mode_index",
            "left_candidate",
            "right_candidate",
            "kappa_mode",
            "kappa_pair",
            "adjoint_relative_residual",
            "adjoint_iterations",
            "restricted_jacobian_condition_coarse",
            "restricted_jacobian_condition_fine",
            "restricted_jacobian_min_gain_coarse",
            "restricted_jacobian_min_gain_fine",
            "r036_residual_mismatch",
            "r036_restricted_jacobian_mismatch",
            "r036_correction_probe_commutator",
            "matched_coarse_residual_norm",
            "kappa_times_matched_residual",
            "fixed_diagnostic_gap_error",
            "fixed_native_gap_change",
            "fixed_projected_gap_change",
            "fixed_frozen_projected_gap_change",
            "coarse_score_replay_gap_remainder",
            "adjoint_predicted_projected_gap_change",
            "adjoint_identity_error",
            "fine_task_projection_remainder",
            "proxy_envelope_covers_projected_gap",
            "envelope_to_projected_gap_ratio",
            "reference_transfer_max_error",
            "fixed_coarse_linear_residual",
            "fixed_fine_linear_residual",
            "fixed_coarse_linear_iterations",
            "fixed_fine_linear_iterations",
        ),
        "adaptive_rank_results.csv": (
            "sample_id",
            "split",
            "source_grid",
            "variant",
            "status",
            "selected_candidate",
            "top1_covered",
            "top1_tolerant",
            "top1_strict",
            "absolute_regret",
            "pairwise_accuracy",
            "pairwise_credit",
            "pairwise_comparable",
            "pairwise_considered",
            "pairwise_coverage",
            "adjoint_probe_count",
            "top1_adjoint_probe_count",
            "pairwise_adjoint_probe_count",
            "csr_primal_solve_count",
            "tail_certified_pair_fraction",
            "robust_certified_pair_fraction",
            "tail_top1_covered",
            "robust_top1_covered",
        ),
    }
    output_directory.mkdir(parents=True, exist_ok=False)
    for file_name, row_key in (
        ("drift_decomposition.csv", "drift_rows"),
        ("truth_covariant_flips.csv", "flip_rows"),
        ("modal_gap_attribution.csv", "modal_rows"),
        ("rank_active_drift.csv", "rank_active_rows"),
        ("scaled_drift_paths.csv", "scaled_rows"),
        ("restricted_stability.csv", "restricted_rows"),
        ("adaptive_rank_results.csv", "adaptive_rows"),
    ):
        _write_csv(
            output_directory / file_name,
            collected[row_key],
            fieldnames[file_name],
        )
    _write_new_bytes(
        output_directory / "CANDIDATE_BUNDLE_AUDIT.md",
        report.encode("utf-8"),
    )
    output_hashes = {
        name: _file_sha256(output_directory / name)
        for name in OUTPUT_FILES
    }
    return {
        "status": "candidate_bundle_audit_complete",
        "mode": config["mode"],
        "confirmatory_eligible": False,
        "sample_count": sample_count,
        "candidate_count": len(candidate_ids),
        "wall_seconds": wall_seconds,
        "max_score_replay_absolute_error": max_score_replay_error,
        "output_directory": str(output_directory),
        "output_sha256": output_hashes,
        "hypotheses": hypotheses,
        "created_at_utc": _utc_now(),
    }


__all__ = [
    "CONFIG_SCHEMA",
    "OUTPUT_FILES",
    "load_candidate_bundle_config",
    "run_candidate_bundle_audit",
]
