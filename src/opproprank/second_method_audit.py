"""Targeted, post-reveal second-method numerical-reference checks."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from pyamg import ruge_stuben_solver
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg

from .fresh_pretruth_pipeline import _linear_dirichlet_transfer
from .fresh_truth_reveal import _load_frozen_specs, _load_prediction_payloads, load_fresh_truth_reveal_protocol
from .postreveal_audit import _read_csv, _sha256, _sign, _write_csv
from .reaction_diffusion import DirichletGrid2D


THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def _initialize_worker() -> None:
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"


def _load_protocol(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("schema") != "r083-targeted-second-method-audit-v1"
        or value.get("status") != "FROZEN_BEFORE_SECOND_METHOD_EXECUTION"
    ):
        raise ValueError("targeted second-method protocol changed")
    return value


def _burgers_fd_truth(spec: Any, config: Mapping[str, Any], points: int) -> tuple[np.ndarray, dict[str, Any]]:
    length = 2.0 * math.pi
    final_time = 0.2
    dx = length / points
    x = np.arange(points, dtype=np.float64) * dx
    state = np.asarray(spec.initial_state(x), dtype=np.float64)
    current_time = 0.0
    steps = 0
    started = time.perf_counter()

    def rhs(value: np.ndarray, at_time: float) -> np.ndarray:
        flux = 0.5 * value * value
        flux_derivative = (np.roll(flux, -1) - np.roll(flux, 1)) / (2.0 * dx)
        laplacian = (np.roll(value, -1) - 2.0 * value + np.roll(value, 1)) / dx**2
        forcing = np.asarray(
            spec.forcing(np.asarray([at_time]), x, physical_final_time=final_time)[0],
            dtype=np.float64,
        )
        return float(spec.viscosity) * laplacian - flux_derivative + forcing

    while current_time < final_time:
        max_speed = max(float(np.max(np.abs(state))), np.finfo(float).tiny)
        advective = float(config["advective_cfl"]) * dx / max_speed
        diffusive = float(config["diffusive_cfl"]) * dx**2 / float(spec.viscosity)
        step = min(
            final_time - current_time,
            float(config["maximum_internal_step"]),
            advective,
            diffusive,
        )
        half = 0.5 * step
        k1 = rhs(state, current_time)
        k2 = rhs(state + half * k1, current_time + half)
        k3 = rhs(state + half * k2, current_time + half)
        k4 = rhs(state + step * k3, current_time + step)
        state = state + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(state)):
            raise FloatingPointError("finite-difference Burgers method became nonfinite")
        current_time += step
        if final_time - current_time <= 64.0 * np.finfo(float).eps:
            current_time = final_time
        steps += 1
    return state, {
        "wall_seconds": time.perf_counter() - started,
        "internal_steps": steps,
        "maximum_abs_state": float(np.max(np.abs(state))),
    }


def _arithmetic_diffusion_matrix(
    coefficient: np.ndarray,
    *, grid: DirichletGrid2D,
    reaction_linear: float,
) -> Any:
    n = grid.interior_points
    h2 = grid.physical_spacing**2
    center = coefficient[1:-1, 1:-1]
    east = 0.5 * (center + coefficient[2:, 1:-1])
    west = 0.5 * (center + coefficient[:-2, 1:-1])
    north = 0.5 * (center + coefficient[1:-1, 2:])
    south = 0.5 * (center + coefficient[1:-1, :-2])
    indices = np.arange(n * n, dtype=np.int64).reshape(n, n)
    rows: list[np.ndarray] = [indices.ravel()]
    cols: list[np.ndarray] = [indices.ravel()]
    data: list[np.ndarray] = [((east + west + north + south) / h2 + reaction_linear).ravel()]
    row_x = indices[:-1, :].ravel()
    col_x = indices[1:, :].ravel()
    face_x = (-east[:-1, :] / h2).ravel()
    rows.extend([row_x, col_x]); cols.extend([col_x, row_x]); data.extend([face_x, face_x])
    row_y = indices[:, :-1].ravel()
    col_y = indices[:, 1:].ravel()
    face_y = (-north[:, :-1] / h2).ravel()
    rows.extend([row_y, col_y]); cols.extend([col_y, row_y]); data.extend([face_y, face_y])
    return coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n * n, n * n),
    ).tocsr()


def _rd_arithmetic_truth(spec: Any, config: Mapping[str, Any], points: int) -> tuple[np.ndarray, dict[str, Any]]:
    grid = DirichletGrid2D(interior_points=points, physical_length=float(spec.physical_length))
    coefficient = np.asarray(spec.coefficient(grid.physical_points, grid.physical_points), dtype=np.float64)
    forcing = np.asarray(spec.forcing(grid.physical_points, grid.physical_points), dtype=np.float64)
    operator = _arithmetic_diffusion_matrix(
        coefficient, grid=grid, reaction_linear=float(spec.reaction_linear)
    )
    hierarchy = ruge_stuben_solver(operator, max_coarse=100)
    preconditioner = hierarchy.aspreconditioner(cycle="V")
    state = np.zeros(points * points, dtype=np.float64)
    rhs = forcing[1:-1, 1:-1].ravel()
    gamma = float(spec.reaction_cubic)
    initial = float(np.linalg.norm(rhs))
    threshold = 1.0e-13 + float(config["nonlinear_relative_tolerance"]) * initial
    total_linear_iterations = 0
    started = time.perf_counter()
    final_residual = math.inf
    for iteration in range(int(config["maximum_newton_iterations"]) + 1):
        residual = operator @ state + gamma * state**3 - rhs
        final_residual = float(np.linalg.norm(residual))
        if final_residual <= threshold:
            break
        if iteration == int(config["maximum_newton_iterations"]):
            raise RuntimeError("arithmetic-face Newton did not converge")
        jacobian = operator + diags(3.0 * gamma * state**2, format="csr")
        count = 0

        def callback(_: np.ndarray) -> None:
            nonlocal count
            count += 1

        correction, info = cg(
            jacobian, -residual, M=preconditioner,
            rtol=float(config["linear_relative_tolerance"]), atol=0.0,
            maxiter=int(config["maximum_linear_iterations"]), callback=callback,
        )
        total_linear_iterations += count
        if info != 0:
            raise RuntimeError(f"arithmetic-face CG failed with info={info}")
        step = 1.0
        current_norm = final_residual
        while step >= 2.0**-20:
            trial = state + step * correction
            trial_residual = operator @ trial + gamma * trial**3 - rhs
            if float(np.linalg.norm(trial_residual)) < current_norm:
                state = trial
                break
            step *= 0.5
        else:
            raise RuntimeError("arithmetic-face Newton line search failed")
    full = np.zeros((points + 2, points + 2), dtype=np.float64)
    full[1:-1, 1:-1] = state.reshape(points, points)
    return full, {
        "wall_seconds": time.perf_counter() - started,
        "newton_iterations": iteration,
        "total_linear_iterations": total_linear_iterations,
        "interior_euclidean_residual": final_residual,
        "relative_interior_residual": final_residual / max(initial, np.finfo(float).tiny),
    }


def _worker(arguments: Mapping[str, Any]) -> dict[str, Any]:
    pde = str(arguments["pde"])
    config = arguments["config"]
    spec = arguments["spec"]
    points = tuple(int(value) for value in config["interior_periodic_points" if pde == "burgers" else "interior_points"])
    states: dict[int, np.ndarray] = {}
    telemetry: dict[int, dict[str, Any]] = {}
    for count in points:
        if pde == "burgers":
            state, trace = _burgers_fd_truth(spec, config, count)
            common = state[:: count // int(config["common_points"])]
        else:
            state, trace = _rd_arithmetic_truth(spec, config, count)
            common_grid = DirichletGrid2D(
                interior_points=int(config["common_interior_points"]),
                physical_length=float(spec.physical_length),
            )
            common = _linear_dirichlet_transfer(
                state,
                source_grid=DirichletGrid2D(interior_points=count, physical_length=float(spec.physical_length)),
                target_grid=common_grid,
            )
        states[count] = np.asarray(common, dtype=np.float64)
        telemetry[count] = trace
    return {
        "pde": pde, "input_id": spec.sample_id,
        "coarse_points": points[0], "fine_points": points[1],
        "coarse_common": states[points[0]], "fine_common": states[points[1]],
        "coarse_telemetry": telemetry[points[0]], "fine_telemetry": telemetry[points[1]],
    }


def _physical_weights(pde: str, shape: Sequence[int]) -> np.ndarray:
    if pde == "burgers":
        return np.full(shape[0], 2.0 * math.pi / shape[0], dtype=np.float64)
    total = shape[0]
    spacing = 1.0 / (total - 1)
    one = np.full(total, spacing, dtype=np.float64)
    one[[0, -1]] *= 0.5
    return np.outer(one, one)


def _norm_squared(value: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * value * value))


def _manifest(output: Path, protocol_path: Path) -> None:
    records = [
        {"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "artifact_manifest.json"
    ]
    payload = {
        "schema": "r083-targeted-second-method-artifact-manifest-v1",
        "protocol_sha256": _sha256(protocol_path), "files": records,
        "aggregate_sha256": hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    (output / "artifact_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_targeted_second_method_audit(
    *, protocol_path: Path, output_directory: Path, workers: int,
) -> dict[str, Any]:
    if output_directory.exists():
        raise FileExistsError(output_directory)
    protocol = _load_protocol(protocol_path)
    artifact_root = Path(
        os.environ.get("OPPROPRANK_ARTIFACT_ROOT", "artifacts")
    ).expanduser()
    reveal_root = (
        artifact_root
        / "fresh_validation"
        / "r081_truth_reveal_20260731T211554Z_3e62d0497f2b"
    )
    truth_path = reveal_root / "truth_arrays.npz"
    loss_path = reveal_root / "candidate_truth_losses.csv"
    if _sha256(truth_path) != protocol["canonical_truth_sha256"] or _sha256(loss_path) != protocol["candidate_truth_losses_sha256"]:
        raise RuntimeError("canonical truth source hash mismatch")
    reveal_protocol = load_fresh_truth_reveal_protocol(Path("configs/prospective_truth_reveal_protocol.yaml"))
    specs, strata = _load_frozen_specs(reveal_protocol)
    predictions = _load_prediction_payloads(reveal_protocol)
    spec_maps = {pde: {spec.sample_id: spec for spec in specs[pde]} for pde in specs}
    selected_reasons = {
        pde: {row["input_id"]: row["reason"] for row in protocol[pde]["selected_inputs"]}
        for pde in ("burgers", "reaction_diffusion")
    }
    tasks = [
        {"pde": pde, "spec": spec_maps[pde][input_id], "config": protocol[pde]}
        for pde in ("burgers", "reaction_diffusion")
        for input_id in selected_reasons[pde]
    ]
    output_directory.mkdir(parents=True)
    results = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker) as executor:
        futures = [executor.submit(_worker, task) for task in tasks]
        for future in as_completed(futures):
            results.append(future.result())
    elapsed = time.perf_counter() - started
    results.sort(key=lambda row: (row["pde"], row["input_id"]))

    canonical: dict[str, dict[str, np.ndarray]] = {"burgers": {}, "reaction_diffusion": {}}
    with np.load(truth_path, allow_pickle=False) as archive:
        for pde in canonical:
            canonical[pde] = {
                str(input_id): np.asarray(state, dtype=np.float64)
                for input_id, state in zip(archive[f"{pde}_input_id"], archive[f"{pde}_fine_common"], strict=True)
            }
    canonical_losses = {
        (row["cell_id"], row["input_id"], row["candidate_id"]): float(row["fine_oracle_loss"])
        for row in _read_csv(loss_path)
        if row["scenario"] == "checkpoint_reinference" and row["endpoint"] == "H"
    }
    q_selected: dict[tuple[str, str], str] = {}
    coordinate_root = (
        artifact_root
        / "fresh_validation"
        / "r081_pretruth_20260731T205039Z_73acc79e4ca6"
        / "pretruth"
    )
    for path in (coordinate_root / "burgers_diagnostic_transitions.npz", coordinate_root / "reaction_diffusion_diagnostic_transitions.npz"):
        with np.load(path, allow_pickle=False) as archive:
            for index in range(archive["scenario"].shape[0]):
                if str(archive["scenario"][index]) != "checkpoint_reinference":
                    continue
                ids = [str(value) for value in archive["candidate_ids"][index]]
                y = np.asarray(archive["candidate_task_outputs_H"][index], dtype=np.float64)
                q = np.asarray(archive["diagnostic_task_estimate_H"][index], dtype=np.float64)
                w = np.asarray(archive["quadrature_weights"][index], dtype=np.float64)
                scores = np.sum(w[None, :] * (y - q[None, :]) ** 2, axis=1)
                selected = sorted(range(8), key=lambda idx: (float(scores[idx]), ids[idx]))[0]
                q_selected[(str(archive["cell_id"][index]), str(archive["input_id"][index]))] = ids[selected]

    state_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []
    tolerance = float(protocol["truth_pair_tolerance"])
    for result in results:
        pde, input_id = result["pde"], result["input_id"]
        weights = _physical_weights(pde, result["fine_common"].shape)
        own_difference = np.asarray(result["fine_common"]) - np.asarray(result["coarse_common"])
        canonical_difference = np.asarray(result["fine_common"]) - canonical[pde][input_id]
        canonical_norm = math.sqrt(_norm_squared(canonical[pde][input_id], weights))
        state_rows.append({
            "pde": pde, "input_id": input_id, "selection_reason": selected_reasons[pde][input_id],
            "coarse_points": result["coarse_points"], "fine_points": result["fine_points"],
            "own_refinement_l2": math.sqrt(_norm_squared(own_difference, weights)),
            "canonical_vs_alternative_l2": math.sqrt(_norm_squared(canonical_difference, weights)),
            "canonical_vs_alternative_relative_l2": math.sqrt(_norm_squared(canonical_difference, weights)) / max(canonical_norm, np.finfo(float).tiny),
            "coarse_wall_seconds": result["coarse_telemetry"]["wall_seconds"],
            "fine_wall_seconds": result["fine_telemetry"]["wall_seconds"],
            "coarse_solver_telemetry": json.dumps(result["coarse_telemetry"], sort_keys=True),
            "fine_solver_telemetry": json.dumps(result["fine_telemetry"], sort_keys=True),
        })
        for cell_id, payload in sorted(predictions.items()):
            if str(payload["pde"].item()) != pde:
                continue
            input_index = next(index for index, spec in enumerate(specs[pde]) if spec.sample_id == input_id)
            key = "grid_384" if pde == "burgers" else "grid_128"
            candidates = np.asarray(payload[key][input_index], dtype=np.float64)
            task_outputs = candidates[:, -1] if pde == "burgers" else candidates
            candidate_ids = [str(value) for value in payload["candidate_ids"]]
            alt_losses = np.asarray([
                _norm_squared(task_output - result["fine_common"], weights)
                for task_output in task_outputs
            ])
            can_losses = np.asarray([canonical_losses[(cell_id, input_id, candidate)] for candidate in candidate_ids])
            for index, candidate in enumerate(candidate_ids):
                loss_rows.append({
                    "pde": pde, "cell_id": cell_id, "input_id": input_id,
                    "candidate_id": candidate, "canonical_loss": can_losses[index],
                    "alternative_loss": alt_losses[index],
                    "signed_difference": alt_losses[index] - can_losses[index],
                    "absolute_difference": abs(alt_losses[index] - can_losses[index]),
                })
            for left in range(8):
                for right in range(left + 1, 8):
                    canonical_gap = float(can_losses[right] - can_losses[left])
                    alternative_gap = float(alt_losses[right] - alt_losses[left])
                    pair_rows.append({
                        "pde": pde, "cell_id": cell_id, "input_id": input_id,
                        "candidate_i": candidate_ids[left], "candidate_j": candidate_ids[right],
                        "canonical_gap": canonical_gap, "alternative_gap": alternative_gap,
                        "canonical_strict_label": _sign(canonical_gap, 0.0),
                        "alternative_strict_label": _sign(alternative_gap, 0.0),
                        "canonical_tolerance_label": _sign(canonical_gap, tolerance),
                        "alternative_tolerance_label": _sign(alternative_gap, tolerance),
                        "strict_label_changed": int(_sign(canonical_gap, 0.0) != _sign(alternative_gap, 0.0)),
                        "tolerance_label_changed": int(_sign(canonical_gap, tolerance) != _sign(alternative_gap, tolerance)),
                    })
            canonical_best = int(np.argmin(can_losses))
            alternative_best = int(np.argmin(alt_losses))
            selected_candidate = q_selected[(cell_id, input_id)]
            selected_index = candidate_ids.index(selected_candidate)
            top_rows.append({
                "pde": pde, "cell_id": cell_id, "input_id": input_id,
                "canonical_best_candidate": candidate_ids[canonical_best],
                "alternative_best_candidate": candidate_ids[alternative_best],
                "best_candidate_changed": int(canonical_best != alternative_best),
                "propagated_selected_candidate": selected_candidate,
                "canonical_propagated_top1_correct": int(can_losses[selected_index] <= can_losses[canonical_best] + tolerance),
                "alternative_propagated_top1_correct": int(alt_losses[selected_index] <= alt_losses[alternative_best] + tolerance),
                "canonical_propagated_regret": float(can_losses[selected_index] - can_losses[canonical_best]),
                "alternative_propagated_regret": float(alt_losses[selected_index] - alt_losses[alternative_best]),
            })
    _write_csv(output_directory / "state_method_comparison.csv", state_rows, list(state_rows[0]))
    _write_csv(output_directory / "candidate_loss_comparison.csv", loss_rows, list(loss_rows[0]))
    _write_csv(output_directory / "pair_label_comparison.csv", pair_rows, list(pair_rows[0]))
    _write_csv(output_directory / "top1_comparison.csv", top_rows, list(top_rows[0]))
    summary = {
        "schema": "r083-targeted-second-method-summary-v1",
        "status": "COMPLETE_POSTREVEAL_TARGETED_AUDIT",
        "protocol_sha256": _sha256(protocol_path), "elapsed_seconds": elapsed,
        "selected_inputs": {pde: len(selected_reasons[pde]) for pde in selected_reasons},
        "maximum_own_refinement_l2": max(float(row["own_refinement_l2"]) for row in state_rows),
        "maximum_canonical_vs_alternative_l2": max(float(row["canonical_vs_alternative_l2"]) for row in state_rows),
        "maximum_candidate_loss_difference": max(float(row["absolute_difference"]) for row in loss_rows),
        "strict_pair_label_changes": sum(int(row["strict_label_changed"]) for row in pair_rows),
        "tolerance_pair_label_changes": sum(int(row["tolerance_label_changed"]) for row in pair_rows),
        "pair_count": len(pair_rows),
        "best_candidate_changes": sum(int(row["best_candidate_changed"]) for row in top_rows),
        "top1_case_count": len(top_rows),
        "canonical_propagated_top1_correct": sum(int(row["canonical_propagated_top1_correct"]) for row in top_rows),
        "alternative_propagated_top1_correct": sum(int(row["alternative_propagated_top1_correct"]) for row in top_rows),
        "claim_boundary": protocol["reporting"]["claim_boundary"],
    }
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = f"""# R083 targeted second-method numerical-reference audit

This is a post-reveal, difficulty-targeted audit, not a random or confirmatory sample.  Burgers uses an independently implemented conservative centered finite-difference RK4 method; reaction–diffusion changes harmonic face coefficients to arithmetic face coefficients and uses a separately implemented Newton–AMG–CG solver.

- Selected inputs: {summary['selected_inputs']}
- Pair labels changed: strict {summary['strict_pair_label_changes']}/{summary['pair_count']}; tolerant {summary['tolerance_pair_label_changes']}/{summary['pair_count']}.
- Candidate top-1 identities changed: {summary['best_candidate_changes']}/{summary['top1_case_count']} input-cell cases.
- Propagated selector correctness: canonical {summary['canonical_propagated_top1_correct']}/{summary['top1_case_count']}; alternative {summary['alternative_propagated_top1_correct']}/{summary['top1_case_count']}.
- Maximum alternative-method own-refinement L2 difference: {summary['maximum_own_refinement_l2']:.8g}.
- Maximum canonical-versus-alternative candidate-loss difference: {summary['maximum_candidate_loss_difference']:.8g}.

The check probes difficult cases and common-mode implementation risk.  It does not prove global solver independence or continuum convergence.
"""
    (output_directory / "REPORT.md").write_text(report, encoding="utf-8")
    _manifest(output_directory, protocol_path)
    return summary


__all__ = ["run_targeted_second_method_audit"]
