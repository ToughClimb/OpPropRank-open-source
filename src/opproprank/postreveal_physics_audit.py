"""Physics-recomputation controls and cost telemetry for the R083 audit."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import resource
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from .burgers import PeriodicFourierGrid, TimeGrid
from .fresh_pretruth_pipeline import (
    _burgers_estimate,
    _reaction_estimate,
    _reaction_field_weights,
)
from .fresh_truth_reveal import (
    _load_frozen_specs,
    _load_prediction_payloads,
    load_fresh_truth_reveal_protocol,
)
from .postreveal_audit import _bootstrap_ratio, _load_protocol, _read_csv, _sha256, _sign, _write_csv
from .reaction_diffusion import DirichletGrid2D


THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def _initialize_worker() -> None:
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"


def _timed_solve(
    pde: str,
    candidates: np.ndarray,
    spec: Any,
    diagnostic_config: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    if pde == "burgers":
        grid_config = diagnostic_config["grids"]["burgers"]
        solver = diagnostic_config["solvers"]["burgers_diagnostic"]
        count = int(grid_config["common_space"])
        grid = PeriodicFourierGrid(
            num_points=count,
            physical_length=float(grid_config["physical_length"]),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(grid_config["physical_start_time"]),
            physical_final_time=float(grid_config["physical_final_time"]),
            num_physical_steps=int(grid_config["physical_output_steps"]),
        )
        estimate, diagnostics = _burgers_estimate(
            np.asarray(candidates, dtype=np.float64),
            initial_state=spec.initial_state(grid.physical_points),
            viscosity=float(spec.viscosity),
            forcing=spec.forcing(
                time_grid.physical,
                grid.physical_points,
                physical_final_time=float(time_grid.physical[-1]),
            ),
            grid=grid,
            time_grid=time_grid,
            maximum_internal_step=float(solver["maximum_internal_step"]),
            cfl_safety=float(solver["cfl_safety"]),
            method=str(solver.get("method", "tangent_spectral_rk4")),
        )
    elif pde == "reaction_diffusion":
        grid_config = diagnostic_config["grids"]["reaction_diffusion"]
        solver = diagnostic_config["solvers"]["reaction_diffusion_diagnostic"]
        count = int(grid_config["common_interior"])
        grid = DirichletGrid2D(
            interior_points=count,
            physical_length=float(grid_config["physical_length"]),
        )
        estimate, diagnostics = _reaction_estimate(
            np.asarray(candidates, dtype=np.float64),
            coefficient=spec.coefficient(grid.physical_points, grid.physical_points),
            forcing=spec.forcing(grid.physical_points, grid.physical_points),
            reaction_linear=float(spec.reaction_linear),
            reaction_cubic=float(spec.reaction_cubic),
            grid=grid,
            relative_tolerance=float(solver["linear_relative_tolerance"]),
            maximum_iterations=int(solver["maximum_linear_iterations"]),
        )
    else:
        raise ValueError(pde)
    telemetry = {
        **diagnostics,
        "wall_seconds": time.perf_counter() - wall_started,
        "cpu_seconds": time.process_time() - cpu_started,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    return np.asarray(estimate, dtype=np.float64), telemetry


def _task_output(pde: str, candidate: np.ndarray) -> np.ndarray:
    return np.asarray(candidate[-1] if pde == "burgers" else candidate, dtype=np.float64)


def _weights(pde: str, diagnostic_config: Mapping[str, Any]) -> np.ndarray:
    if pde == "burgers":
        config = diagnostic_config["grids"]["burgers"]
        count = int(config["common_space"])
        return np.full(count, float(config["physical_length"]) / count, dtype=np.float64)
    config = diagnostic_config["grids"]["reaction_diffusion"]
    grid = DirichletGrid2D(
        interior_points=int(config["common_interior"]),
        physical_length=float(config["physical_length"]),
    )
    return _reaction_field_weights(grid)


def _score(points: np.ndarray, reference: np.ndarray, weights: np.ndarray) -> np.ndarray:
    axes = tuple(range(1, points.ndim))
    return np.sum(weights[None, ...] * (points - reference[None, ...]) ** 2, axis=axes)


def _bundle_worker(arguments: Mapping[str, Any]) -> dict[str, Any]:
    pde = str(arguments["pde"])
    candidates = np.asarray(arguments["candidates"], dtype=np.float64)
    spec = arguments["spec"]
    config = arguments["diagnostic_config"]
    weights = _weights(pde, config)
    task_outputs = np.stack([_task_output(pde, candidate) for candidate in candidates])
    q, shared_telemetry = _timed_solve(pde, candidates, spec, config)
    shared_scores = _score(task_outputs, q, weights)
    result: dict[str, Any] = {
        "cell_id": str(arguments["cell_id"]),
        "input_id": str(arguments["input_id"]),
        "input_index": int(arguments["input_index"]),
        "input_stratum": str(arguments["input_stratum"]),
        "pde": pde,
        "candidate_ids": tuple(arguments["candidate_ids"]),
        "q": q,
        "shared_scores": shared_scores,
        "shared_telemetry": shared_telemetry,
        "candidate_specific_scores": None,
        "candidate_specific_telemetry": [],
        "leave_pair_out": [],
        "cost_scaling": [],
    }
    if bool(arguments["heavy"]):
        candidate_specific_scores = np.zeros(candidates.shape[0], dtype=np.float64)
        for index in range(candidates.shape[0]):
            estimate, telemetry = _timed_solve(
                pde, candidates[index : index + 1], spec, config
            )
            candidate_specific_scores[index] = float(
                _score(task_outputs[index : index + 1], estimate, weights)[0]
            )
            result["candidate_specific_telemetry"].append({"candidate_index": index, **telemetry})
        result["candidate_specific_scores"] = candidate_specific_scores
        for left in range(candidates.shape[0]):
            for right in range(left + 1, candidates.shape[0]):
                keep = [index for index in range(candidates.shape[0]) if index not in (left, right)]
                estimate, telemetry = _timed_solve(pde, candidates[keep], spec, config)
                heldout_scores = _score(task_outputs[[left, right]], estimate, weights)
                result["leave_pair_out"].append({
                    "left_index": left,
                    "right_index": right,
                    "score_left": float(heldout_scores[0]),
                    "score_right": float(heldout_scores[1]),
                    **telemetry,
                })
    if bool(arguments["cost_representative"]):
        warmups = int(arguments["warmups"])
        repeats = int(arguments["timed_repeats"])
        for count in tuple(int(value) for value in arguments["candidate_counts"]):
            subset = candidates[:count]
            for _ in range(warmups):
                _timed_solve(pde, subset, spec, config)
            for repeat in range(repeats):
                _, telemetry = _timed_solve(pde, subset, spec, config)
                result["cost_scaling"].append({
                    "method": "shared_physics_diagnostic",
                    "candidate_count": count,
                    "repeat": repeat,
                    **telemetry,
                })
            for _ in range(warmups):
                for candidate in subset:
                    _timed_solve(pde, candidate[None, ...], spec, config)
            for repeat in range(repeats):
                wall_started = time.perf_counter()
                cpu_started = time.process_time()
                iterations = 0
                steps = 0
                peak = 0.0
                for candidate in subset:
                    _, telemetry = _timed_solve(pde, candidate[None, ...], spec, config)
                    iterations += int(telemetry.get("linear_iterations", 0))
                    steps += int(telemetry.get("internal_rk4_steps", 0))
                    peak = max(peak, float(telemetry["process_peak_rss_mib"]))
                result["cost_scaling"].append({
                    "method": "candidate_specific_diagnostic",
                    "candidate_count": count,
                    "repeat": repeat,
                    "wall_seconds": time.perf_counter() - wall_started,
                    "cpu_seconds": time.process_time() - cpu_started,
                    "process_peak_rss_mib": peak,
                    "linear_iterations": iterations,
                    "internal_rk4_steps": steps,
                })
    return result


def _truth_maps(protocol: Mapping[str, Any]) -> tuple[dict[tuple[str, str, str], float], dict[str, dict[str, np.ndarray]]]:
    losses: dict[tuple[str, str, str], float] = {}
    for row in _read_csv(Path(protocol["frozen_sources"]["candidate_truth_losses"]["path"])):
        if row["scenario"] == "checkpoint_reinference" and row["endpoint"] == "H":
            losses[(row["cell_id"], row["input_id"], row["candidate_id"])] = float(row["fine_oracle_loss"])
    truths: dict[str, dict[str, np.ndarray]] = {"burgers": {}, "reaction_diffusion": {}}
    with np.load(Path(protocol["frozen_sources"]["truth_arrays"]["path"]), allow_pickle=False) as archive:
        for pde in truths:
            ids = archive[f"{pde}_input_id"]
            arrays = archive[f"{pde}_fine_common"]
            truths[pde] = {str(input_id): np.asarray(value, dtype=np.float64) for input_id, value in zip(ids, arrays, strict=True)}
    return losses, truths


def _heavy_input_ids(specs: Mapping[str, Sequence[Any]], strata: Mapping[str, Sequence[str]]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        grouped: dict[str, list[str]] = defaultdict(list)
        for spec, stratum in zip(specs[pde], strata[pde], strict=True):
            grouped[str(stratum)].append(str(spec.sample_id))
        selected: set[str] = set()
        for values in grouped.values():
            selected.update(sorted(values)[:8])
        if len(selected) != 24:
            raise RuntimeError("heavy subset changed")
        result[pde] = selected
    return result


def _cost_input_ids(specs: Mapping[str, Sequence[Any]], strata: Mapping[str, Sequence[str]]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        grouped: dict[str, list[str]] = defaultdict(list)
        for spec, stratum in zip(specs[pde], strata[pde], strict=True):
            grouped[str(stratum)].append(str(spec.sample_id))
        result[pde] = {sorted(values)[0] for values in grouped.values()}
    return result


def _evaluate_scores(
    records: Sequence[Mapping[str, Any]],
    losses: Mapping[tuple[str, str, str], float],
    protocol: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    truth_tie = float(protocol["metric"]["truth_pair_tie"])
    score_tie = float(protocol["metric"]["baseline_score_tie"])
    pairs: list[dict[str, Any]] = []
    tops: list[dict[str, Any]] = []
    for record in records:
        candidate_ids = tuple(record["candidate_ids"])
        scores = np.asarray(record["scores"], dtype=np.float64)
        truth = np.asarray([losses[(record["cell_id"], record["input_id"], candidate)] for candidate in candidate_ids])
        selected = sorted(range(len(candidate_ids)), key=lambda index: (float(scores[index]), candidate_ids[index]))[0]
        best = float(np.min(truth))
        tops.append({
            "pde": record["pde"], "cell_id": record["cell_id"], "input_id": record["input_id"],
            "input_stratum": record["input_stratum"], "method": record["method"],
            "selected_candidate": candidate_ids[selected], "top1_correct": int(truth[selected] <= best + truth_tie),
            "top1_denominator": 1, "regret": float(truth[selected] - best),
        })
        for left in range(len(candidate_ids)):
            for right in range(left + 1, len(candidate_ids)):
                truth_gap = float(truth[right] - truth[left])
                truth_label = _sign(truth_gap, truth_tie)
                gap = float(scores[right] - scores[left])
                label = _sign(gap, score_tie)
                pairs.append({
                    "pde": record["pde"], "cell_id": record["cell_id"], "input_id": record["input_id"],
                    "input_stratum": record["input_stratum"], "method": record["method"],
                    "candidate_i": candidate_ids[left], "candidate_j": candidate_ids[right],
                    "truth_gap": truth_gap, "truth_label": truth_label, "score_gap": gap,
                    "predicted_label": label,
                    "pair_correct_credit": 0.0 if truth_label == 0 else (0.5 if label == 0 else float(label == _sign(truth_gap, 0.0))),
                    "pair_denominator": int(truth_label != 0),
                    "tolerant_correct": int(label == truth_label), "tolerant_denominator": 1,
                })
    return pairs, tops


def _summarize(
    pair_rows: Sequence[Mapping[str, Any]],
    top_rows: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    methods = sorted({str(row["method"]) for row in pair_rows})
    cells = sorted({str(row["cell_id"]) for row in pair_rows})
    replicates = int(protocol["statistics"]["bootstrap"]["replicates"])
    seed = int(protocol["statistics"]["bootstrap"]["seed"]) + 900000
    out: list[dict[str, Any]] = []
    for method_index, method in enumerate(methods):
        for cell_id in cells + ["pooled"]:
            pairs = [row for row in pair_rows if row["method"] == method and (cell_id == "pooled" or row["cell_id"] == cell_id)]
            tops = [row for row in top_rows if row["method"] == method and (cell_id == "pooled" or row["cell_id"] == cell_id)]
            numerator = sum(float(row["pair_correct_credit"]) for row in pairs)
            denominator = sum(int(row["pair_denominator"]) for row in pairs)
            ci = _bootstrap_ratio(pairs, numerator="pair_correct_credit", denominator="pair_denominator", replicates=replicates, seed=seed + method_index * 1000 + len(out))
            regrets = np.asarray([float(row["regret"]) for row in tops]) if tops else np.asarray([])
            out.append({
                "cell_id": cell_id, "method": method,
                "pair_correct": numerator, "pair_total": denominator, "pair_accuracy": numerator / denominator,
                "pair_ci_low": ci[0], "pair_ci_high": ci[1],
                "tolerant_pair_accuracy": sum(int(row["tolerant_correct"]) for row in pairs) / len(pairs),
                "top1_correct": sum(int(row["top1_correct"]) for row in tops), "top1_total": len(tops),
                "top1_accuracy": "" if not tops else sum(int(row["top1_correct"]) for row in tops) / len(tops),
                "regret_mean": "" if not tops else float(np.mean(regrets)),
                "regret_p95": "" if not tops else float(np.quantile(regrets, 0.95)),
                "regret_max": "" if not tops else float(np.max(regrets)),
                "evidence_class": "POSTREVEAL_EXPLORATORY_AUDIT",
            })
    return out


def _write_manifest(output: Path, protocol_path: Path) -> None:
    records = [
        {"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "artifact_manifest.json"
    ]
    payload = {
        "schema": "r083-postreveal-physics-audit-manifest-v1",
        "protocol_sha256": _sha256(protocol_path),
        "files": records,
        "aggregate_sha256": hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    (output / "artifact_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_postreveal_physics_audit(
    *, protocol_path: Path, output_directory: Path, workers: int,
) -> dict[str, Any]:
    if output_directory.exists():
        raise FileExistsError(output_directory)
    protocol = _load_protocol(protocol_path)
    reveal_protocol = load_fresh_truth_reveal_protocol(Path("configs/prospective_truth_reveal_protocol.yaml"))
    specs, strata = _load_frozen_specs(reveal_protocol)
    predictions = _load_prediction_payloads(reveal_protocol)
    diagnostic_config = yaml.safe_load(Path("configs/fresh_validation_protocol.yaml").read_text(encoding="utf-8"))
    losses, truths = _truth_maps(protocol)
    heavy_ids = _heavy_input_ids(specs, strata)
    cost_ids = _cost_input_ids(specs, strata)
    output_directory.mkdir(parents=True)
    tasks: list[dict[str, Any]] = []
    for cell_id, payload in sorted(predictions.items()):
        pde = str(payload["pde"].item())
        grid_key = "grid_384" if pde == "burgers" else "grid_128"
        for index, spec in enumerate(specs[pde]):
            tasks.append({
                "pde": pde, "cell_id": cell_id, "input_id": spec.sample_id,
                "input_index": index, "input_stratum": strata[pde][index],
                "candidate_ids": tuple(str(value) for value in payload["candidate_ids"]),
                "candidates": np.asarray(payload[grid_key][index], dtype=np.float32),
                "spec": spec, "diagnostic_config": diagnostic_config,
                "heavy": spec.sample_id in heavy_ids[pde],
                "cost_representative": spec.sample_id in cost_ids[pde],
                "warmups": int(protocol["cost_audit"]["warmups"]),
                "timed_repeats": int(protocol["cost_audit"]["timed_repeats"]),
                "candidate_counts": tuple(protocol["cost_audit"]["candidate_counts"]),
            })
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker) as executor:
        futures = [executor.submit(_bundle_worker, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if completed % 96 == 0:
                print(json.dumps({"completed": completed, "total": len(futures), "elapsed_seconds": time.perf_counter() - started}), flush=True)
    elapsed = time.perf_counter() - started
    results.sort(key=lambda row: (row["cell_id"], row["input_id"]))

    expected_scores: dict[tuple[str, str], np.ndarray] = {}
    for source_key in ("burgers_task_coordinates", "reaction_diffusion_task_coordinates"):
        with np.load(Path(protocol["frozen_sources"][source_key]["path"]), allow_pickle=False) as archive:
            for index in range(archive["scenario"].shape[0]):
                if str(archive["scenario"][index]) != "checkpoint_reinference":
                    continue
                y = np.asarray(archive["candidate_task_outputs_H"][index], dtype=np.float64)
                q = np.asarray(archive["diagnostic_task_estimate_H"][index], dtype=np.float64)
                w = np.asarray(archive["quadrature_weights"][index], dtype=np.float64)
                expected_scores[(str(archive["cell_id"][index]), str(archive["input_id"][index]))] = np.sum(w[None, :] * (y - q[None, :]) ** 2, axis=1)

    q_map: dict[tuple[str, str], np.ndarray] = {}
    score_records: list[dict[str, Any]] = []
    q_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    maximum_score_difference = 0.0
    for result in results:
        key = (result["cell_id"], result["input_id"])
        q_map[key] = np.asarray(result["q"], dtype=np.float64)
        expected = expected_scores[key]
        observed = np.asarray(result["shared_scores"], dtype=np.float64)
        maximum_score_difference = max(maximum_score_difference, float(np.max(np.abs(expected - observed))))
        candidate_truth = np.asarray([losses[(result["cell_id"], result["input_id"], candidate)] for candidate in result["candidate_ids"]])
        q_truth_loss = float(np.sum(_weights(result["pde"], diagnostic_config) * (np.asarray(result["q"]) - truths[result["pde"]][result["input_id"]]) ** 2))
        selected = int(np.argmin(observed))
        q_rows.append({
            "pde": result["pde"], "cell_id": result["cell_id"], "input_id": result["input_id"],
            "input_stratum": result["input_stratum"], "q_truth_loss": q_truth_loss,
            "best_candidate_truth_loss": float(np.min(candidate_truth)),
            "propagated_selected_truth_loss": float(candidate_truth[selected]),
            "q_better_than_best_candidate": int(q_truth_loss <= float(np.min(candidate_truth)) + float(protocol["metric"]["truth_pair_tie"])),
            "q_better_than_selected_candidate": int(q_truth_loss <= float(candidate_truth[selected]) + float(protocol["metric"]["truth_pair_tie"])),
            "shared_solve_wall_seconds": result["shared_telemetry"]["wall_seconds"],
            "shared_solve_cpu_seconds": result["shared_telemetry"]["cpu_seconds"],
            "shared_solve_peak_rss_mib": result["shared_telemetry"]["process_peak_rss_mib"],
        })
        if result["candidate_specific_scores"] is not None:
            score_records.append({**result, "method": "candidate_specific_correction", "scores": result["candidate_specific_scores"]})
        for row in result["cost_scaling"]:
            cost_rows.append({
                "pde": result["pde"], "cell_id": result["cell_id"], "input_id": result["input_id"],
                "input_stratum": result["input_stratum"], "execution_mode": f"process_pool_{workers}",
                "gpu_used": False, "gpu_peak_memory_mib": 0.0, **row,
            })

    # Full-population wrong-input q control.
    by_cell_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_cell_stratum[(result["cell_id"], result["input_stratum"])].append(result)
    for group in by_cell_stratum.values():
        group.sort(key=lambda row: row["input_id"])
        for index, result in enumerate(group):
            shuffled_q = q_map[(group[(index + 1) % len(group)]["cell_id"], group[(index + 1) % len(group)]["input_id"])]
            payload = predictions[result["cell_id"]]
            grid_key = "grid_384" if result["pde"] == "burgers" else "grid_128"
            candidates = np.asarray(payload[grid_key][result["input_index"]], dtype=np.float64)
            task_outputs = np.stack([_task_output(result["pde"], candidate) for candidate in candidates])
            scores = _score(task_outputs, shuffled_q, _weights(result["pde"], diagnostic_config))
            score_records.append({**result, "method": "stratum_cyclic_shuffled_q", "scores": scores})

    pair_rows, top_rows = _evaluate_scores(score_records, losses, protocol)
    # Pair-specific cross-fit physics baseline.
    for result in results:
        if not result["leave_pair_out"]:
            continue
        candidate_ids = tuple(result["candidate_ids"])
        truth = np.asarray([losses[(result["cell_id"], result["input_id"], candidate)] for candidate in candidate_ids])
        for row in result["leave_pair_out"]:
            left, right = int(row["left_index"]), int(row["right_index"])
            truth_gap = float(truth[right] - truth[left])
            truth_label = _sign(truth_gap, float(protocol["metric"]["truth_pair_tie"]))
            gap = float(row["score_right"] - row["score_left"])
            label = _sign(gap, float(protocol["metric"]["baseline_score_tie"]))
            pair_rows.append({
                "pde": result["pde"], "cell_id": result["cell_id"], "input_id": result["input_id"],
                "input_stratum": result["input_stratum"], "method": "leave_pair_out_propagated",
                "candidate_i": candidate_ids[left], "candidate_j": candidate_ids[right],
                "truth_gap": truth_gap, "truth_label": truth_label, "score_gap": gap,
                "predicted_label": label,
                "pair_correct_credit": 0.0 if truth_label == 0 else (0.5 if label == 0 else float(label == _sign(truth_gap, 0.0))),
                "pair_denominator": int(truth_label != 0),
                "tolerant_correct": int(label == truth_label), "tolerant_denominator": 1,
            })
    summaries = _summarize(pair_rows, top_rows, protocol)
    _write_csv(output_directory / "shared_q_truth_metrics.csv", q_rows, list(q_rows[0]))
    _write_csv(output_directory / "physics_baseline_pairwise.csv", pair_rows, list(pair_rows[0]))
    _write_csv(output_directory / "physics_baseline_top1.csv", top_rows, list(top_rows[0]))
    _write_csv(output_directory / "physics_baseline_summary.csv", summaries, list(summaries[0]))
    _write_csv(output_directory / "cost_scaling_calls.csv", cost_rows, list(cost_rows[0]))
    telemetry_rows = []
    for result in results:
        telemetry_rows.append({
            "pde": result["pde"], "cell_id": result["cell_id"], "input_id": result["input_id"],
            "input_stratum": result["input_stratum"], "method": "shared_physics_diagnostic",
            **result["shared_telemetry"],
        })
        for row in result["candidate_specific_telemetry"]:
            telemetry_rows.append({
                "pde": result["pde"], "cell_id": result["cell_id"], "input_id": result["input_id"],
                "input_stratum": result["input_stratum"], "method": "candidate_specific_diagnostic",
                **row,
            })
        for row in result["leave_pair_out"]:
            telemetry_rows.append({
                "pde": result["pde"], "cell_id": result["cell_id"], "input_id": result["input_id"],
                "input_stratum": result["input_stratum"], "method": "leave_pair_out_propagated",
                **row,
            })
    _write_csv(output_directory / "solve_telemetry.csv", telemetry_rows, sorted({key for row in telemetry_rows for key in row}))
    pooled = {row["method"]: row for row in summaries if row["cell_id"] == "pooled"}
    q_losses = np.asarray([row["q_truth_loss"] for row in q_rows])
    selected_losses = np.asarray([row["propagated_selected_truth_loss"] for row in q_rows])
    summary = {
        "schema": "r083-postreveal-physics-audit-summary-v1",
        "status": "COMPLETE_POSTREVEAL_EXPLORATORY_AUDIT",
        "protocol_sha256": _sha256(protocol_path), "workers": workers,
        "elapsed_seconds": elapsed, "bundle_count": len(results), "heavy_bundle_count": sum(bool(task["heavy"]) for task in tasks),
        "maximum_recomputed_shared_score_difference": maximum_score_difference,
        "shared_q_predictor": {
            "mean_truth_loss": float(np.mean(q_losses)), "median_truth_loss": float(np.median(q_losses)),
            "mean_selected_candidate_truth_loss": float(np.mean(selected_losses)),
            "q_better_than_best_candidate_rate": float(np.mean([row["q_better_than_best_candidate"] for row in q_rows])),
            "q_better_than_selected_candidate_rate": float(np.mean([row["q_better_than_selected_candidate"] for row in q_rows])),
        },
        "pooled_baselines": pooled,
        "gpu_used": False,
        "gpu_note": "Frozen physics diagnostics are NumPy/SciPy CPU solvers; model inference is excluded from this audit.",
    }
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_manifest(output_directory, protocol_path)
    return summary


__all__ = ["run_postreveal_physics_audit"]
