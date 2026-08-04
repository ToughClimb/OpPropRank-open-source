"""Post-adjudication diagnostics for the fresh candidate-bundle study.

The frozen C1/C2 verdicts are never recomputed or replaced here.  This module
performs two explicitly exploratory follow-ups:

* quantify when checkpoint re-inference leaves the local first-order drift
  regime; and
* extend only the fixed-candidate reaction--diffusion diagnostic to a
  caller-declared finer transition.

No oracle truth solver is imported or called.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import pearsonr, spearmanr
import torch
import yaml

from opproprank.confirmatory_statistics import (
    clopper_pearson_one_sided_upper,
    mann_whitney_auroc,
)
from opproprank.fresh_pretruth_pipeline import (
    _canonical_sha256,
    _file_sha256,
    _git_state,
    _infer_cell,
    _linear_dirichlet_transfer,
    _load_prediction_payload,
    _reaction_fields,
    _reaction_estimate,
    _reaction_field_weights,
    _record_progress,
    _validate_thread_contract,
    _write_new_csv,
    _write_new_json,
    _write_new_npz,
    materialize_input_manifest,
)
from opproprank.fresh_protocol import (
    FROZEN_PROTOCOL_CANONICAL_SHA256,
    load_fresh_validation_protocol,
)
from opproprank.reaction_diffusion import DirichletGrid2D
from opproprank.reaction_diffusion_data import (
    ReactionDiffusionInputSpec,
    load_reaction_diffusion_protocol,
    semantic_descriptor_sha256,
)


FloatArray = NDArray[np.float64]
PIPELINE_SCHEMA = "fresh-validation-posthoc-followup-v1"
LOCALITY_FIELDS = (
    "cell_id",
    "pde",
    "architecture",
    "ensemble",
    "pair_count",
    "flip_count",
    "flip_rate",
    "fragility_auroc",
    "margin_auroc",
    "delta_auroc",
    "total_drift_auroc",
    "directed_crossing_auroc",
    "total_drift_median",
    "total_drift_p95",
    "candidate_spread_median",
    "relative_total_drift_median",
    "relative_total_drift_p95",
    "common_drift_ratio_median",
    "centered_drift_ratio_median",
    "tangential_drift_ratio_median",
    "normal_drift_ratio_median",
    "absolute_actual_gap_change_median",
    "absolute_first_order_gap_change_median",
    "absolute_remainder_median",
    "relative_remainder_median",
    "first_order_actual_pearson",
    "first_order_actual_spearman",
    "first_order_actual_sign_agreement",
)
GRID_SUMMARY_FIELDS = (
    "cell_id",
    "coarse_grid",
    "fine_grid",
    "input_count",
    "top1_flip_count",
    "non_tie_pair_count",
    "non_tie_pair_flip_count",
    "non_tie_pair_flip_rate",
    "input_event_count",
    "input_event_rate",
    "input_event_one_sided_95_upper",
    "gap_discrepancy_median",
    "gap_discrepancy_p95",
    "passes_top1_zero",
    "passes_pair_flip_rate_below_0_001",
    "passes_input_upper_below_0_05",
)
GRID_PAIR_FIELDS = (
    "input_id",
    "input_stratum",
    "cell_id",
    "coarse_grid",
    "fine_grid",
    "pair_id",
    "gap_h",
    "gap_H",
    "diagnostic_label_tolerance_hH",
    "diagnostic_label_h",
    "diagnostic_label_H",
    "either_endpoint_non_tie",
    "diagnostic_flip",
    "pair_margin_h",
    "normalized_gap_discrepancy",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strict_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def _write_new_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value)
        stream.flush()


def _cell_parts(cell_id: str) -> tuple[str, str, str]:
    values = cell_id.split(":")
    if len(values) != 3:
        raise ValueError(f"invalid cell ID {cell_id!r}")
    return values[0], values[1], values[2]


def _weighted_norm(values: FloatArray, weights: FloatArray) -> float:
    return float(
        np.sqrt(
            max(
                0.0,
                float(np.sum(weights * np.asarray(values) ** 2)),
            )
        )
    )


def _bundle_locality(
    candidates_h: FloatArray,
    candidates_H: FloatArray,
    weights: FloatArray,
) -> dict[str, float]:
    if (
        candidates_h.shape != candidates_H.shape
        or candidates_h.ndim != 2
        or weights.shape != (candidates_h.shape[1],)
    ):
        raise ValueError("locality arrays have incompatible shapes")
    square_root_weights = np.sqrt(weights)
    weighted_h = candidates_h * square_root_weights[None, :]
    weighted_drift = (
        candidates_H - candidates_h
    ) * square_root_weights[None, :]
    mean_drift = np.mean(weighted_drift, axis=0)
    centered_drift = weighted_drift - mean_drift[None, :]
    centered_candidates = weighted_h - np.mean(weighted_h, axis=0)[None, :]
    total = float(np.linalg.norm(weighted_drift))
    common = float(np.sqrt(candidates_h.shape[0]) * np.linalg.norm(mean_drift))
    centered = float(np.linalg.norm(centered_drift))
    spread = float(np.linalg.norm(centered_candidates))
    _, singular_values, right = np.linalg.svd(
        centered_candidates,
        full_matrices=False,
    )
    if singular_values.size == 0:
        rank = 0
    else:
        tolerance = (
            max(centered_candidates.shape)
            * np.finfo(np.float64).eps
            * float(singular_values[0])
        )
        rank = int(np.count_nonzero(singular_values > tolerance))
    if rank:
        basis = right[:rank]
        coordinates = centered_drift @ basis.T
        tangential_values = coordinates @ basis
    else:
        tangential_values = np.zeros_like(centered_drift)
    normal_values = centered_drift - tangential_values
    tangential = float(np.linalg.norm(tangential_values))
    normal = float(np.linalg.norm(normal_values))
    denominator = max(total, np.finfo(np.float64).tiny)
    return {
        "total": total,
        "spread": spread,
        "relative_total": total
        / max(spread, np.finfo(np.float64).tiny),
        "common_ratio": common / denominator,
        "centered_ratio": centered / denominator,
        "tangential_ratio": tangential / denominator,
        "normal_ratio": normal / denominator,
    }


def _load_locality_bundles(
    pretruth_directory: Path,
) -> dict[str, list[dict[str, float]]]:
    values: dict[str, list[dict[str, float]]] = defaultdict(list)
    for pde in ("burgers", "reaction_diffusion"):
        path = pretruth_directory / f"{pde}_diagnostic_transitions.npz"
        with np.load(path, allow_pickle=False) as archive:
            scenario = np.asarray(archive["scenario"])
            cell_ids = np.asarray(archive["cell_id"])
            candidates_h = np.asarray(
                archive["candidate_task_outputs_h"],
                dtype=np.float64,
            )
            candidates_H = np.asarray(
                archive["candidate_task_outputs_H"],
                dtype=np.float64,
            )
            weights = np.asarray(
                archive["quadrature_weights"],
                dtype=np.float64,
            )
        selected = np.flatnonzero(scenario == "checkpoint_reinference")
        for index in selected:
            values[str(cell_ids[index])].append(
                _bundle_locality(
                    candidates_h[index],
                    candidates_H[index],
                    weights[index],
                )
            )
    return values


def build_locality_audit(
    formal_directory: Path,
) -> list[dict[str, Any]]:
    """Summarize local-linear validity and predictor performance by cell."""

    rows_by_cell: dict[str, list[dict[str, str]]] = defaultdict(list)
    with (formal_directory / "reinference_drift.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as stream:
        for row in csv.DictReader(stream):
            rows_by_cell[str(row["cell_id"])].append(row)
    locality = _load_locality_bundles(formal_directory / "pretruth")
    results: list[dict[str, Any]] = []
    for cell_id in sorted(rows_by_cell):
        rows = rows_by_cell[cell_id]
        labels = np.asarray(
            [row["diagnostic_flip"] == "True" for row in rows],
            dtype=np.bool_,
        )
        fragility = np.asarray(
            [float(row["rank_active_fragility"]) for row in rows]
        )
        margin = np.asarray([float(row["inverse_margin"]) for row in rows])
        total_drift = np.asarray(
            [float(row["total_candidate_drift_norm"]) for row in rows]
        )
        directed = np.asarray(
            [float(row["directed_crossing_score"]) for row in rows]
        )
        actual = np.asarray(
            [float(row["actual_gap_change"]) for row in rows]
        )
        first_order = np.asarray(
            [float(row["first_order_gap_drift"]) for row in rows]
        )
        remainder = np.asarray(
            [float(row["linearization_remainder"]) for row in rows]
        )
        relative_remainder = np.abs(remainder) / np.maximum(
            np.abs(actual),
            1.0e-12,
        )
        nonzero = (
            (np.abs(actual) > 1.0e-12)
            & (np.abs(first_order) > 1.0e-12)
        )
        bundle_rows = locality[cell_id]
        if len(bundle_rows) != 240:
            raise RuntimeError(f"{cell_id} has an incomplete locality domain")
        _, architecture, ensemble = _cell_parts(cell_id)
        pde, _, _ = _cell_parts(cell_id)
        result = {
            "cell_id": cell_id,
            "pde": pde,
            "architecture": architecture,
            "ensemble": ensemble,
            "pair_count": len(rows),
            "flip_count": int(np.count_nonzero(labels)),
            "flip_rate": float(np.mean(labels)),
            "fragility_auroc": mann_whitney_auroc(labels, fragility),
            "margin_auroc": mann_whitney_auroc(labels, margin),
            "delta_auroc": (
                mann_whitney_auroc(labels, fragility)
                - mann_whitney_auroc(labels, margin)
            ),
            "total_drift_auroc": mann_whitney_auroc(labels, total_drift),
            "directed_crossing_auroc": mann_whitney_auroc(
                labels,
                directed,
            ),
            "total_drift_median": float(np.median(total_drift)),
            "total_drift_p95": float(np.quantile(total_drift, 0.95)),
            "candidate_spread_median": float(
                np.median([row["spread"] for row in bundle_rows])
            ),
            "relative_total_drift_median": float(
                np.median([row["relative_total"] for row in bundle_rows])
            ),
            "relative_total_drift_p95": float(
                np.quantile(
                    [row["relative_total"] for row in bundle_rows],
                    0.95,
                )
            ),
            "common_drift_ratio_median": float(
                np.median([row["common_ratio"] for row in bundle_rows])
            ),
            "centered_drift_ratio_median": float(
                np.median([row["centered_ratio"] for row in bundle_rows])
            ),
            "tangential_drift_ratio_median": float(
                np.median([row["tangential_ratio"] for row in bundle_rows])
            ),
            "normal_drift_ratio_median": float(
                np.median([row["normal_ratio"] for row in bundle_rows])
            ),
            "absolute_actual_gap_change_median": float(
                np.median(np.abs(actual))
            ),
            "absolute_first_order_gap_change_median": float(
                np.median(np.abs(first_order))
            ),
            "absolute_remainder_median": float(
                np.median(np.abs(remainder))
            ),
            "relative_remainder_median": float(
                np.median(relative_remainder)
            ),
            "first_order_actual_pearson": float(
                pearsonr(actual, first_order).statistic
            ),
            "first_order_actual_spearman": float(
                spearmanr(actual, first_order).statistic
            ),
            "first_order_actual_sign_agreement": float(
                np.mean(
                    np.sign(actual[nonzero])
                    == np.sign(first_order[nonzero])
                )
            ),
        }
        results.append(result)
    if len(results) != 8:
        raise RuntimeError("locality audit did not cover all eight cells")
    return results


def _diagnostic_label(gap: float, tolerance: float) -> int:
    if gap > tolerance:
        return 1
    if gap < -tolerance:
        return -1
    return 0


def _rd_extension_worker(arguments: Mapping[str, Any]) -> dict[str, Any]:
    sample = arguments["sample"]
    if not isinstance(sample, ReactionDiffusionInputSpec):
        raise TypeError("extension worker sample is invalid")
    native_grid = DirichletGrid2D(
        interior_points=32,
        physical_length=sample.physical_length,
    )
    coarse_count = int(arguments["coarse_grid"])
    fine_count = int(arguments["fine_grid"])
    if not 32 < coarse_count < fine_count:
        raise ValueError("extension grids must refine the native grid")
    coarse_grid = DirichletGrid2D(
        interior_points=coarse_count,
        physical_length=sample.physical_length,
    )
    fine_grid = DirichletGrid2D(
        interior_points=fine_count,
        physical_length=sample.physical_length,
    )
    native_candidates = np.asarray(
        arguments["native_candidates"],
        dtype=np.float64,
    )
    candidates_coarse = _linear_dirichlet_transfer(
        native_candidates,
        source_grid=native_grid,
        target_grid=coarse_grid,
    )
    candidates_fine = _linear_dirichlet_transfer(
        native_candidates,
        source_grid=native_grid,
        target_grid=fine_grid,
    )
    estimates: dict[int, FloatArray] = {}
    solve_records: list[dict[str, Any]] = []
    for grid, candidates in (
        (coarse_grid, candidates_coarse),
        (fine_grid, candidates_fine),
    ):
        coefficient = sample.coefficient(
            grid.physical_points,
            grid.physical_points,
        )
        forcing = sample.forcing(
            grid.physical_points,
            grid.physical_points,
        )
        estimate, diagnostics = _reaction_estimate(
            candidates,
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=sample.reaction_linear,
            reaction_cubic=sample.reaction_cubic,
            grid=grid,
            relative_tolerance=float(arguments["relative_tolerance"]),
            maximum_iterations=int(arguments["maximum_iterations"]),
        )
        estimates[grid.interior_points] = _linear_dirichlet_transfer(
            estimate,
            source_grid=grid,
            target_grid=fine_grid,
        )
        solve_records.append(
            {
                "grid": grid.interior_points,
                **diagnostics,
            }
        )
    weights = _reaction_field_weights(fine_grid)
    candidate_outputs = candidates_fine
    scores: dict[int, FloatArray] = {}
    for grid_count in (coarse_count, fine_count):
        residual = candidate_outputs - estimates[grid_count][None, ...]
        scores[grid_count] = np.einsum(
            "nij,ij,nij->n",
            residual,
            weights,
            residual,
            optimize=True,
        )
    score_tolerances = {
        grid_count: (
            1.0e-10
            + 1.0e-8
            * max(1.0, float(np.max(np.abs(scores[grid_count]))))
        )
        for grid_count in (coarse_count, fine_count)
    }
    winners = {
        grid_count: tuple(
            int(index)
            for index in np.flatnonzero(
                scores[grid_count]
                <= float(np.min(scores[grid_count]))
                + score_tolerances[grid_count]
            )
        )
        for grid_count in (coarse_count, fine_count)
    }
    candidate_ids = tuple(str(value) for value in arguments["candidate_ids"])
    pair_rows: list[dict[str, Any]] = []
    for left in range(8):
        for right in range(left + 1, 8):
            gap_h = float(
                scores[coarse_count][right] - scores[coarse_count][left]
            )
            gap_H = float(
                scores[fine_count][right] - scores[fine_count][left]
            )
            tolerance = (
                1.0e-10
                + 1.0e-8
                * max(1.0, abs(gap_h), abs(gap_H))
            )
            label_h = _diagnostic_label(gap_h, tolerance)
            label_H = _diagnostic_label(gap_H, tolerance)
            discrepancy = abs(gap_H - gap_h) / max(abs(gap_h), tolerance)
            pair_rows.append(
                {
                    "input_id": sample.sample_id,
                    "input_stratum": sample.split,
                    "cell_id": str(arguments["cell_id"]),
                    "coarse_grid": coarse_count,
                    "fine_grid": fine_count,
                    "pair_id": (
                        f"{candidate_ids[left]}__{candidate_ids[right]}"
                    ),
                    "gap_h": gap_h,
                    "gap_H": gap_H,
                    "diagnostic_label_tolerance_hH": tolerance,
                    "diagnostic_label_h": label_h,
                    "diagnostic_label_H": label_H,
                    "either_endpoint_non_tie": (
                        label_h != 0 or label_H != 0
                    ),
                    "diagnostic_flip": label_h != label_H,
                    "pair_margin_h": abs(gap_h),
                    "normalized_gap_discrepancy": discrepancy,
                }
            )
    return {
        "input_index": int(arguments["input_index"]),
        "top1_flip": not bool(
            set(winners[coarse_count]) & set(winners[fine_count])
        ),
        "pair_rows": pair_rows,
        "solve_records": solve_records,
        "score_replay_payload": {
            "scores_h": scores[coarse_count].tolist(),
            "scores_H": scores[fine_count].tolist(),
        },
    }


def _summarize_extension(
    cell_id: str,
    results: Sequence[Mapping[str, Any]],
    *,
    coarse_grid: int,
    fine_grid: int,
) -> dict[str, Any]:
    pair_rows = [
        row
        for result in results
        for row in result["pair_rows"]
    ]
    non_tie = [
        row for row in pair_rows if row["either_endpoint_non_tie"]
    ]
    flips = [row for row in non_tie if row["diagnostic_flip"]]
    event_inputs = {
        str(row["input_id"]) for row in flips
    }
    input_discrepancy: list[float] = []
    by_input: dict[str, list[float]] = defaultdict(list)
    for row in non_tie:
        by_input[str(row["input_id"])].append(
            float(row["normalized_gap_discrepancy"])
        )
    for identifier in sorted(by_input):
        input_discrepancy.append(float(np.median(by_input[identifier])))
    summary = {
        "cell_id": cell_id,
        "coarse_grid": coarse_grid,
        "fine_grid": fine_grid,
        "input_count": len(results),
        "top1_flip_count": int(
            sum(bool(result["top1_flip"]) for result in results)
        ),
        "non_tie_pair_count": len(non_tie),
        "non_tie_pair_flip_count": len(flips),
        "non_tie_pair_flip_rate": len(flips) / max(len(non_tie), 1),
        "input_event_count": len(event_inputs),
        "input_event_rate": len(event_inputs) / len(results),
        "input_event_one_sided_95_upper": (
            clopper_pearson_one_sided_upper(
                len(event_inputs),
                len(results),
                confidence=0.95,
            )
        ),
        "gap_discrepancy_median": float(
            np.median(input_discrepancy)
        ),
        "gap_discrepancy_p95": float(
            np.quantile(input_discrepancy, 0.95)
        ),
    }
    summary.update(
        {
            "passes_top1_zero": summary["top1_flip_count"] == 0,
            "passes_pair_flip_rate_below_0_001": (
                summary["non_tie_pair_flip_rate"] < 0.001
            ),
            "passes_input_upper_below_0_05": (
                summary["input_event_one_sided_95_upper"] < 0.05
            ),
        }
    )
    return summary


def _render_report(
    *,
    formal_result: Mapping[str, Any],
    locality_rows: Sequence[Mapping[str, Any]],
    grid_rows: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# Fresh candidate-bundle follow-up",
        "",
        "This is a post-adjudication exploratory analysis. It does not alter ",
        "the frozen C1/C2 verdicts.",
        "",
        "## Frozen verdicts",
        "",
        f"- C1: `{formal_result['c1_status']}`",
        f"- C2: `{formal_result['c2_status']}`",
        "",
        "## Local first-order validity",
        "",
        "| Cell | Flip rate | Relative drift | Relative remainder | "
        "Fragility AUROC | Margin AUROC | Delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in locality_rows:
        lines.append(
            f"| {row['cell_id']} | {row['flip_rate']:.4f} | "
            f"{row['relative_total_drift_median']:.4f} | "
            f"{row['relative_remainder_median']:.4f} | "
            f"{row['fragility_auroc']:.4f} | "
            f"{row['margin_auroc']:.4f} | {row['delta_auroc']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Reaction--diffusion fixed-candidate grid extension",
            "",
            "| Cell | Top-1 flips | Pair flips | Pair rate | "
            "Input upper 95% | Median discrepancy | p95 discrepancy |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in grid_rows:
        lines.append(
            f"| {row['cell_id']} | {row['top1_flip_count']} | "
            f"{row['non_tie_pair_flip_count']} | "
            f"{row['non_tie_pair_flip_rate']:.6f} | "
            f"{row['input_event_one_sided_95_upper']:.6f} | "
            f"{row['gap_discrepancy_median']:.6g} | "
            f"{row['gap_discrepancy_p95']:.6g} |"
        )
    lines.extend(
        [
            "",
            "The extension is diagnostic-only and uses the same revealed ",
            "fresh inputs, so it is evidence about mechanism and grid choice, ",
            "not a replacement confirmatory trial.",
            "",
        ]
    )
    return "\n".join(lines)


def run_fresh_followup(
    *,
    repository_root: Path,
    protocol_path: Path,
    formal_directory: Path,
    output_directory: Path,
    workers: int,
    extension_coarse_grid: int = 128,
    extension_fine_grid: int = 256,
) -> dict[str, Any]:
    """Run the post-adjudication locality and fixed-grid extension."""

    started = time.perf_counter()
    output = output_directory.resolve()
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    stage = "initialization"
    try:
        git_before = _git_state(repository_root)
        if git_before["dirty"]:
            raise RuntimeError("follow-up requires a clean git worktree")
        protocol = load_fresh_validation_protocol(protocol_path)
        if not 32 < extension_coarse_grid < extension_fine_grid:
            raise ValueError("invalid reaction--diffusion extension grids")
        formal_result = _strict_json(formal_directory / "pipeline_result.json")
        if formal_result.get("status") != "R064_PRETRUTH_ADJUDICATED":
            raise ValueError("formal R064 result is not complete")
        if (
            formal_result.get("protocol_canonical_sha256")
            != FROZEN_PROTOCOL_CANONICAL_SHA256
        ):
            raise ValueError("formal R064 protocol digest mismatch")
        original_input = _strict_json(formal_directory / "input_manifest.json")
        regenerated_input, samples_by_pde = materialize_input_manifest(
            repository_root,
            protocol,
        )
        if _canonical_sha256(regenerated_input) != _canonical_sha256(
            original_input
        ):
            raise RuntimeError("fresh input manifest cannot be reproduced")
        _record_progress(output, "followup_started", workers=workers)

        stage = "locality_audit"
        locality_rows = build_locality_audit(formal_directory)
        _write_new_csv(
            output / "locality_audit.csv",
            locality_rows,
            fieldnames=LOCALITY_FIELDS,
        )
        _record_progress(output, "locality_audit_completed", cell_count=8)

        stage = "rd_grid_extension"
        prediction_manifest = _strict_json(
            formal_directory / "prediction_manifest.json"
        )
        prediction_records = {
            str(record["cell_id"]): record
            for record in prediction_manifest["records"]
        }
        samples = tuple(samples_by_pde["reaction_diffusion"])
        if len(samples) != 240:
            raise RuntimeError("reaction--diffusion input count changed")
        cell_summaries: list[dict[str, Any]] = []
        pair_rows: list[dict[str, Any]] = []
        solve_records: list[dict[str, Any]] = []
        context = multiprocessing.get_context("spawn")
        for architecture in ("fno", "cno"):
            for ensemble in ("e1", "e2"):
                cell_id = f"reaction_diffusion:{architecture}:{ensemble}"
                record = prediction_records[cell_id]
                prediction_path = (
                    formal_directory
                    / "predictions"
                    / str(record["path"])
                )
                if _file_sha256(prediction_path) != record["sha256"]:
                    raise RuntimeError(f"{cell_id} prediction hash mismatch")
                loaded_cell, candidate_ids, predictions = (
                    _load_prediction_payload(prediction_path)
                )
                if loaded_cell != cell_id or set(predictions) != {32, 128}:
                    raise RuntimeError(f"{cell_id} prediction payload mismatch")
                arguments = [
                    {
                        "input_index": index,
                        "sample": sample,
                        "cell_id": cell_id,
                        "candidate_ids": candidate_ids,
                        "native_candidates": predictions[32][index],
                        "coarse_grid": extension_coarse_grid,
                        "fine_grid": extension_fine_grid,
                        "relative_tolerance": protocol["solvers"][
                            "reaction_diffusion_diagnostic"
                        ]["linear_relative_tolerance"],
                        "maximum_iterations": protocol["solvers"][
                            "reaction_diffusion_diagnostic"
                        ]["maximum_linear_iterations"],
                    }
                    for index, sample in enumerate(samples)
                ]
                with ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=context,
                ) as executor:
                    results = list(
                        executor.map(
                            _rd_extension_worker,
                            arguments,
                            chunksize=1,
                        )
                    )
                if [result["input_index"] for result in results] != list(
                    range(240)
                ):
                    raise RuntimeError(f"{cell_id} worker order changed")
                replay_arguments = arguments[0]
                replay = [
                    _rd_extension_worker(replay_arguments)
                    for _ in range(3)
                ]
                replay_arrays = [
                    np.asarray(
                        [
                            result["score_replay_payload"]["scores_h"],
                            result["score_replay_payload"]["scores_H"],
                        ],
                        dtype=np.float64,
                    )
                    for result in replay
                ]
                replay_error = max(
                    float(np.max(np.abs(value - replay_arrays[0])))
                    for value in replay_arrays[1:]
                )
                if replay_error > 1.0e-8:
                    raise RuntimeError(
                        f"{cell_id} deterministic replay exceeded tolerance"
                    )
                cell_summaries.append(
                    _summarize_extension(
                        cell_id,
                        results,
                        coarse_grid=extension_coarse_grid,
                        fine_grid=extension_fine_grid,
                    )
                )
                pair_rows.extend(
                    row
                    for result in results
                    for row in result["pair_rows"]
                )
                solve_records.extend(
                    {
                        "cell_id": cell_id,
                        "input_index": result["input_index"],
                        **solve_record,
                    }
                    for result in results
                    for solve_record in result["solve_records"]
                )
                _record_progress(
                    output,
                    "rd_extension_cell_completed",
                    cell_id=cell_id,
                    pair_count=240 * 28,
                    replay_max_abs=replay_error,
                )
        _write_new_csv(
            output / "rd_grid_extension_pairs.csv",
            pair_rows,
            fieldnames=GRID_PAIR_FIELDS,
        )
        _write_new_csv(
            output / "rd_grid_extension_cell_summary.csv",
            cell_summaries,
            fieldnames=GRID_SUMMARY_FIELDS,
        )
        _write_new_json(
            output / "rd_grid_extension_solver_diagnostics.json",
            {
                "schema": "fresh-rd-grid-extension-solver-diagnostics-v1",
                "records": solve_records,
            },
        )
        report = _render_report(
            formal_result=formal_result,
            locality_rows=locality_rows,
            grid_rows=cell_summaries,
        )
        _write_new_text(
            output / "FOLLOWUP_ANALYSIS.md",
            report,
        )
        generated = (
            "locality_audit.csv",
            "rd_grid_extension_pairs.csv",
            "rd_grid_extension_cell_summary.csv",
            "rd_grid_extension_solver_diagnostics.json",
            "FOLLOWUP_ANALYSIS.md",
            "progress.jsonl",
        )
        result = {
            "schema": PIPELINE_SCHEMA,
            "status": "FOLLOWUP_COMPLETE",
            "formal_artifact_directory": str(formal_directory),
            "formal_pipeline_result_sha256": _file_sha256(
                formal_directory / "pipeline_result.json"
            ),
            "formal_c1_status": formal_result["c1_status"],
            "formal_c2_status": formal_result["c2_status"],
            "exploratory_only": True,
            "fresh_truth_materialized": False,
            "fresh_truth_accessed": False,
            "locality_cell_count": len(locality_rows),
            "rd_extension_cell_count": len(cell_summaries),
            "rd_extension_pair_count": len(pair_rows),
            "rd_extension_transition": [
                extension_coarse_grid,
                extension_fine_grid,
            ],
            "elapsed_seconds": time.perf_counter() - started,
            "completed_utc": _utc_now(),
        }
        if _git_state(repository_root) != git_before:
            raise RuntimeError("git state changed during follow-up")
        _write_new_json(output / "pipeline_result.json", result)
        _record_progress(
            output,
            "followup_completed",
            elapsed_seconds=result["elapsed_seconds"],
        )
        files = [
            {
                "path": name,
                "bytes": (output / name).stat().st_size,
                "sha256": _file_sha256(output / name),
            }
            for name in (*generated, "pipeline_result.json")
        ]
        _write_new_json(
            output / "artifact_manifest.json",
            {
                "schema": "fresh-validation-posthoc-artifact-manifest-v1",
                "files": files,
                "aggregate_sha256": _canonical_sha256(files),
            },
        )
        return result
    except BaseException as error:
        failure = {
            "schema": PIPELINE_SCHEMA,
            "status": "failed",
            "stage": stage,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "fresh_truth_materialized": False,
            "fresh_truth_accessed": False,
            "elapsed_seconds": time.perf_counter() - started,
        }
        if not (output / "pipeline_failure.json").exists():
            _write_new_json(output / "pipeline_failure.json", failure)
        raise


def _verify_candidate_artifact(
    candidate_artifact_directory: Path,
    *,
    expected_aggregate_sha256: str,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    result = _strict_json(candidate_artifact_directory / "pipeline_result.json")
    if (
        result.get("status") != "R062_CANDIDATES_FROZEN"
        or result.get("candidate_count") != 64
        or result.get("fresh_ood_truth_accessed") is not False
    ):
        raise RuntimeError("candidate artifact is not a frozen R062 library")
    aggregate_path = (
        candidate_artifact_directory / "candidate_libraries_manifest.json"
    )
    if _file_sha256(aggregate_path) != expected_aggregate_sha256:
        raise RuntimeError("candidate aggregate SHA-256 mismatch")
    manifest = _strict_json(
        candidate_artifact_directory / "artifact_manifest.json"
    )
    records = manifest.get("files")
    if (
        manifest.get("schema")
        != "fresh-validation-candidate-production-artifact-manifest-v1"
        or not isinstance(records, list)
        or manifest.get("aggregate_sha256") != _canonical_sha256(records)
    ):
        raise RuntimeError("candidate artifact manifest is invalid")
    for record in records:
        path = candidate_artifact_directory / str(record["path"])
        if _file_sha256(path) != record["sha256"]:
            raise RuntimeError("candidate artifact payload digest mismatch")
    actual_paths = {
        path.relative_to(candidate_artifact_directory).as_posix()
        for path in candidate_artifact_directory.rglob("*")
        if path.is_file()
        and path != candidate_artifact_directory / "artifact_manifest.json"
    }
    if actual_paths != {str(record["path"]) for record in records}:
        raise RuntimeError("candidate artifact exact file set mismatch")
    return result, tuple(dict(record) for record in records)


def _load_replication_protocol(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("replication protocol must be a mapping")
    if (
        value.get("schema") != "rd-fixed-candidate-grid-replication-v1"
        or value.get("state") != "PROTOCOL_FROZEN"
        or value.get("claim")
        != (
            "reaction_diffusion_fixed_candidate_diagnostic_converges_"
            "at_256_to_512"
        )
        or value.get("evidence_role")
        != "prospective_replication_after_exploratory_grid_selection"
    ):
        raise ValueError("replication protocol identity is invalid")
    inputs = value.get("inputs")
    bundles = value.get("candidate_bundles")
    diagnostic = value.get("diagnostic")
    decision = value.get("decision")
    boundary = value.get("evidence_boundary")
    if (
        not isinstance(inputs, dict)
        or inputs.get("root_seed") != 73160003
        or inputs.get("samples_per_stratum") != 80
        or inputs.get("total_inputs") != 240
        or inputs.get(
            "require_zero_semantic_overlap_with_original_formal_inputs"
        )
        is not True
        or not isinstance(bundles, dict)
        or bundles.get("architectures") != ["fno", "cno"]
        or bundles.get("ensembles") != ["e1", "e2"]
        or bundles.get("candidates_per_cell") != 8
        or bundles.get("native_interior_grid") != 32
        or bundles.get("checkpoint_reinference_at_diagnostic_grids")
        is not False
        or not isinstance(diagnostic, dict)
        or diagnostic.get("coarse_interior_grid") != 256
        or diagnostic.get("fine_interior_grid") != 512
        or diagnostic.get("common_interior_grid") != 512
        or diagnostic.get("linear_relative_tolerance") != 1.0e-11
        or diagnostic.get("maximum_linear_iterations") != 4000
        or not isinstance(decision, dict)
        or decision.get("required_cells") != 4
        or decision.get("maximum_top1_flips_per_cell") != 0
        or decision.get("maximum_non_tie_pair_flip_rate_per_cell")
        != 0.001
        or not isinstance(boundary, dict)
        or boundary.get("fresh_truth_materialized") is not False
        or boundary.get("fresh_truth_accessed") is not False
        or boundary.get("zero_silent_drop") is not True
    ):
        raise ValueError("replication protocol contract changed")
    event = decision.get("input_event_upper_bound")
    if (
        not isinstance(event, dict)
        or event.get("method") != "clopper_pearson_one_sided"
        or event.get("confidence") != 0.95
        or event.get("maximum") != 0.05
        or event.get("denominator") != "all_240_inputs"
    ):
        raise ValueError("replication event criterion changed")
    return value


def _replication_samples(
    input_config_path: Path,
    *,
    original_input_manifest: Mapping[str, Any],
) -> tuple[tuple[ReactionDiffusionInputSpec, ...], dict[str, Any]]:
    protocol = load_reaction_diffusion_protocol(input_config_path)
    selected: list[ReactionDiffusionInputSpec] = []
    for stratum in (
        "fresh_ood_frequency",
        "fresh_ood_parameter",
        "fresh_ood_combined",
    ):
        values = tuple(protocol.split(stratum))
        if len(values) != 80:
            raise RuntimeError(f"{stratum} replication count changed")
        selected.extend(values)
    samples = tuple(selected)
    if len(samples) != 240 or len({sample.sample_id for sample in samples}) != 240:
        raise RuntimeError("replication input IDs are incomplete")
    records = [
        {
            "sample_id": sample.sample_id,
            "input_stratum": sample.split,
            "descriptor": sample.to_dict(),
            "semantic_sha256": semantic_descriptor_sha256(sample.to_dict()),
        }
        for sample in samples
    ]
    semantic_hashes = {str(record["semantic_sha256"]) for record in records}
    if len(semantic_hashes) != 240:
        raise RuntimeError("replication semantic descriptors are not unique")
    original_records = original_input_manifest.get("pdes", {}).get(
        "reaction_diffusion"
    )
    if not isinstance(original_records, list) or len(original_records) != 240:
        raise RuntimeError("original formal RD input manifest is invalid")
    original_hashes = {
        str(record["semantic_sha256"]) for record in original_records
    }
    overlap = semantic_hashes & original_hashes
    if overlap:
        raise RuntimeError(
            f"replication inputs overlap {len(overlap)} original semantics"
        )
    manifest = {
        "schema": "rd-fixed-grid-replication-input-manifest-v1",
        "root_seed": protocol.root_seed,
        "input_config_path": str(input_config_path),
        "input_config_sha256": _file_sha256(input_config_path),
        "records": records,
        "semantic_overlap_with_original": 0,
        "aggregate_sha256": _canonical_sha256(records),
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
    }
    return samples, manifest


def _replication_source_manifest(
    repository_root: Path,
    *,
    replication_protocol_path: Path,
    input_config_path: Path,
) -> dict[str, Any]:
    paths = (
        replication_protocol_path,
        input_config_path,
        repository_root / "scripts/run_rd_fixed_grid_replication.py",
        repository_root / "src/opproprank/fresh_followup.py",
        repository_root / "src/opproprank/fresh_pretruth_pipeline.py",
        repository_root / "src/opproprank/fresh_candidates.py",
        repository_root / "src/opproprank/reaction_diffusion.py",
        repository_root / "src/opproprank/reaction_diffusion_data.py",
        repository_root / "src/opproprank/stationary_models.py",
    )
    records = [
        {
            "path": path.relative_to(repository_root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
        for path in paths
    ]
    return {
        "schema": "rd-fixed-grid-replication-source-manifest-v1",
        "files": records,
        "aggregate_sha256": _canonical_sha256(records),
    }


def run_rd_fixed_grid_replication(
    *,
    repository_root: Path,
    replication_protocol_path: Path,
    output_directory: Path,
    workers: int,
) -> dict[str, Any]:
    """Run the prospective fresh-input RD 256-to-512 replication."""

    started = time.perf_counter()
    output = output_directory.resolve()
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    stage = "initialization"
    try:
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive integer")
        repository_root = repository_root.resolve(strict=True)
        git_before = _git_state(repository_root)
        if git_before["dirty"]:
            raise RuntimeError("replication requires a clean git worktree")
        _validate_thread_contract()
        workspace = os.environ.setdefault(
            "CUBLAS_WORKSPACE_CONFIG",
            ":4096:8",
        )
        if workspace != ":4096:8":
            raise RuntimeError("CUBLAS deterministic workspace changed")
        protocol = _load_replication_protocol(replication_protocol_path)
        upstream = protocol["upstream"]
        candidate_directory = Path(
            str(upstream["candidate_artifact_directory"])
        ).resolve(strict=True)
        _, candidate_records = _verify_candidate_artifact(
            candidate_directory,
            expected_aggregate_sha256=str(
                upstream["candidate_library_aggregate_sha256"]
            ),
        )
        formal_directory = Path(
            str(upstream["original_formal_artifact_directory"])
        ).resolve(strict=True)
        if (
            _file_sha256(formal_directory / "pipeline_result.json")
            != upstream["original_formal_pipeline_result_sha256"]
        ):
            raise RuntimeError("original formal result digest mismatch")
        exploratory_directory = Path(
            str(upstream["exploratory_256_512_artifact_directory"])
        ).resolve(strict=True)
        if (
            _file_sha256(exploratory_directory / "artifact_manifest.json")
            != upstream["exploratory_256_512_artifact_manifest_sha256"]
        ):
            raise RuntimeError("exploratory grid-selection artifact mismatch")
        input_config_path = (
            repository_root / str(protocol["inputs"]["config_path"])
        ).resolve(strict=True)
        if (
            load_reaction_diffusion_protocol(input_config_path).root_seed
            != protocol["inputs"]["root_seed"]
        ):
            raise RuntimeError("replication input seed mismatch")
        original_inputs = _strict_json(formal_directory / "input_manifest.json")
        samples, input_manifest = _replication_samples(
            input_config_path,
            original_input_manifest=original_inputs,
        )
        source_manifest = _replication_source_manifest(
            repository_root,
            replication_protocol_path=replication_protocol_path,
            input_config_path=input_config_path,
        )
        _write_new_json(output / "source_manifest.json", source_manifest)
        _write_new_json(output / "input_manifest.json", input_manifest)
        _write_new_json(
            output / "resolved_config.json",
            {
                "schema": "rd-fixed-grid-replication-resolved-v1",
                "replication_protocol_path": str(replication_protocol_path),
                "replication_protocol_sha256": _file_sha256(
                    replication_protocol_path
                ),
                "candidate_artifact_directory": str(candidate_directory),
                "workers": workers,
                "git": git_before,
                "fresh_truth_materialized": False,
                "fresh_truth_accessed": False,
            },
        )
        _record_progress(
            output,
            "replication_input_manifest_frozen",
            input_count=240,
            semantic_overlap=0,
            input_manifest_sha256=_file_sha256(
                output / "input_manifest.json"
            ),
        )

        stage = "native_checkpoint_inference"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("replication checkpoint inference requires CUDA")
        torch.use_deterministic_algorithms(True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        native_grid = DirichletGrid2D(interior_points=32)
        native_features = _reaction_fields(
            samples,
            grid=native_grid,
        )[0]
        predictions_directory = output / "predictions"
        predictions_directory.mkdir()
        predictions_by_cell: dict[str, tuple[tuple[str, ...], FloatArray]] = {}
        prediction_records: list[dict[str, Any]] = []
        inference_records: list[dict[str, Any]] = []
        for architecture in ("fno", "cno"):
            for ensemble in ("e1", "e2"):
                cell_id = f"reaction_diffusion:{architecture}:{ensemble}"
                candidate_ids, predictions, records = _infer_cell(
                    candidate_artifact_directory=candidate_directory,
                    pde="reaction_diffusion",
                    architecture=architecture,
                    ensemble=ensemble,
                    endpoint_features={32: native_features},
                    device=device,
                )
                values = np.asarray(predictions[32], dtype=np.float32)
                path = predictions_directory / (
                    f"reaction_diffusion_{architecture}_{ensemble}.npz"
                )
                _write_new_npz(
                    path,
                    {
                        "schema": np.asarray(
                            "rd-fixed-grid-replication-predictions-v1"
                        ),
                        "cell_id": np.asarray(cell_id),
                        "candidate_ids": np.asarray(candidate_ids),
                        "grid_32": values,
                    },
                )
                predictions_by_cell[cell_id] = (
                    candidate_ids,
                    np.asarray(values, dtype=np.float64),
                )
                prediction_records.append(
                    {
                        "cell_id": cell_id,
                        "path": path.relative_to(output).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": _file_sha256(path),
                    }
                )
                inference_records.extend(
                    {"cell_id": cell_id, **record} for record in records
                )
                _record_progress(
                    output,
                    "replication_inference_cell_completed",
                    cell_id=cell_id,
                )
        _write_new_json(
            output / "prediction_manifest.json",
            {
                "schema": "rd-fixed-grid-replication-prediction-manifest-v1",
                "records": prediction_records,
                "inference_records": inference_records,
                "aggregate_sha256": _canonical_sha256(prediction_records),
                "fresh_truth_materialized": False,
                "fresh_truth_accessed": False,
            },
        )

        stage = "fixed_candidate_diagnostics"
        diagnostic = protocol["diagnostic"]
        coarse_grid = int(diagnostic["coarse_interior_grid"])
        fine_grid = int(diagnostic["fine_interior_grid"])
        context = multiprocessing.get_context("spawn")
        cell_summaries: list[dict[str, Any]] = []
        pair_rows: list[dict[str, Any]] = []
        solve_records: list[dict[str, Any]] = []
        for architecture in ("fno", "cno"):
            for ensemble in ("e1", "e2"):
                cell_id = f"reaction_diffusion:{architecture}:{ensemble}"
                candidate_ids, predictions = predictions_by_cell[cell_id]
                arguments = [
                    {
                        "input_index": index,
                        "sample": sample,
                        "cell_id": cell_id,
                        "candidate_ids": candidate_ids,
                        "native_candidates": predictions[index],
                        "coarse_grid": coarse_grid,
                        "fine_grid": fine_grid,
                        "relative_tolerance": float(
                            diagnostic["linear_relative_tolerance"]
                        ),
                        "maximum_iterations": int(
                            diagnostic["maximum_linear_iterations"]
                        ),
                    }
                    for index, sample in enumerate(samples)
                ]
                with ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=context,
                ) as executor:
                    results = list(
                        executor.map(
                            _rd_extension_worker,
                            arguments,
                            chunksize=1,
                        )
                    )
                if [result["input_index"] for result in results] != list(
                    range(240)
                ):
                    raise RuntimeError(f"{cell_id} worker order changed")
                replay = [
                    _rd_extension_worker(arguments[0])
                    for _ in range(
                        int(diagnostic["deterministic_replay_repetitions"])
                    )
                ]
                replay_arrays = [
                    np.asarray(
                        [
                            result["score_replay_payload"]["scores_h"],
                            result["score_replay_payload"]["scores_H"],
                        ]
                    )
                    for result in replay
                ]
                replay_error = max(
                    float(np.max(np.abs(value - replay_arrays[0])))
                    for value in replay_arrays[1:]
                )
                if (
                    replay_error
                    > diagnostic[
                        "deterministic_replay_maximum_absolute_difference"
                    ]
                ):
                    raise RuntimeError(f"{cell_id} replay tolerance failed")
                cell_summaries.append(
                    _summarize_extension(
                        cell_id,
                        results,
                        coarse_grid=coarse_grid,
                        fine_grid=fine_grid,
                    )
                )
                pair_rows.extend(
                    row
                    for result in results
                    for row in result["pair_rows"]
                )
                solve_records.extend(
                    {
                        "cell_id": cell_id,
                        "input_index": result["input_index"],
                        **record,
                    }
                    for result in results
                    for record in result["solve_records"]
                )
                _record_progress(
                    output,
                    "replication_diagnostic_cell_completed",
                    cell_id=cell_id,
                    pair_count=240 * 28,
                    replay_max_abs=replay_error,
                )
        _write_new_csv(
            output / "rd_replication_pairs.csv",
            pair_rows,
            fieldnames=GRID_PAIR_FIELDS,
        )
        _write_new_csv(
            output / "rd_replication_cell_summary.csv",
            cell_summaries,
            fieldnames=GRID_SUMMARY_FIELDS,
        )
        _write_new_json(
            output / "solver_diagnostics.json",
            {
                "schema": "rd-fixed-grid-replication-solver-diagnostics-v1",
                "records": solve_records,
            },
        )
        all_pass = all(
            bool(row["passes_top1_zero"])
            and bool(row["passes_pair_flip_rate_below_0_001"])
            and bool(row["passes_input_upper_below_0_05"])
            for row in cell_summaries
        )
        verdict = "SUPPORTED" if all_pass else "NOT_SUPPORTED"
        criteria = {
            row["cell_id"]: {
                "top1_zero": row["passes_top1_zero"],
                "pair_flip_rate_below_0_001": (
                    row["passes_pair_flip_rate_below_0_001"]
                ),
                "input_upper_below_0_05": (
                    row["passes_input_upper_below_0_05"]
                ),
            }
            for row in cell_summaries
        }
        result = {
            "schema": "rd-fixed-grid-replication-result-v1",
            "status": "REPLICATION_COMPLETE",
            "claim": protocol["claim"],
            "verdict": verdict,
            "criteria": criteria,
            "cell_count": len(cell_summaries),
            "input_count": 240,
            "pair_count": len(pair_rows),
            "semantic_overlap_with_original": 0,
            "fresh_truth_materialized": False,
            "fresh_truth_accessed": False,
            "elapsed_seconds": time.perf_counter() - started,
            "completed_utc": _utc_now(),
        }
        if _git_state(repository_root) != git_before:
            raise RuntimeError("git state changed during replication")
        for record in candidate_records:
            if (
                _file_sha256(
                    candidate_directory / str(record["path"])
                )
                != record["sha256"]
            ):
                raise RuntimeError(
                    "candidate artifact changed during replication"
                )
        _write_new_json(output / "pipeline_result.json", result)
        _record_progress(
            output,
            "replication_completed",
            verdict=verdict,
            elapsed_seconds=result["elapsed_seconds"],
        )
        names = (
            "source_manifest.json",
            "input_manifest.json",
            "resolved_config.json",
            "prediction_manifest.json",
            "rd_replication_pairs.csv",
            "rd_replication_cell_summary.csv",
            "solver_diagnostics.json",
            "pipeline_result.json",
            "progress.jsonl",
            *(record["path"] for record in prediction_records),
        )
        files = [
            {
                "path": name,
                "bytes": (output / name).stat().st_size,
                "sha256": _file_sha256(output / name),
            }
            for name in names
        ]
        _write_new_json(
            output / "artifact_manifest.json",
            {
                "schema": "rd-fixed-grid-replication-artifact-manifest-v1",
                "files": files,
                "aggregate_sha256": _canonical_sha256(files),
            },
        )
        return result
    except BaseException as error:
        failure = {
            "schema": "rd-fixed-grid-replication-result-v1",
            "status": "failed",
            "stage": stage,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "fresh_truth_materialized": False,
            "fresh_truth_accessed": False,
            "elapsed_seconds": time.perf_counter() - started,
        }
        if not (output / "pipeline_failure.json").exists():
            _write_new_json(output / "pipeline_failure.json", failure)
        raise


__all__ = [
    "build_locality_audit",
    "run_fresh_followup",
    "run_rd_fixed_grid_replication",
]
