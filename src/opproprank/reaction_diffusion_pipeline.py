"""Dev-only numerical contract audit for 2D cubic reaction--diffusion."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping

_THREAD_LIMIT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_THREAD_BOOTSTRAP_VARIABLE = "OPPROPRANK_R060_THREAD_BOOTSTRAPPED"
_PRE_NUMERICAL_IMPORT_THREAD_ENVIRONMENT = {
    name: os.environ.get(name)
    for name in _THREAD_LIMIT_VARIABLES
}
_THREAD_BOOTSTRAP_SENTINEL_AT_IMPORT = os.environ.get(
    _THREAD_BOOTSTRAP_VARIABLE
)
_PREEXISTING_NUMERICAL_MODULES = tuple(
    name
    for name in ("numpy", "scipy")
    if name in sys.modules
)

import numpy as np
from numpy.typing import NDArray
import scipy
import yaml

from opproprank.reaction_diffusion import (
    DirichletGrid2D,
    grid_l2_inner,
    grid_l2_norm,
    jacobian_finite_difference_relative_error,
    manufactured_asymmetric_reaction_diffusion_case,
    manufactured_reaction_diffusion_case,
    reaction_diffusion_jacobian_action,
    reaction_diffusion_jacobian_matrix,
    reaction_diffusion_jacobian_transpose_action,
    reaction_diffusion_weighted_jacobian_transpose_action,
    reaction_diffusion_residual,
    resample_rectangular_field,
    residual_product_inner,
    residual_product_norm,
    solve_linearized_reaction_diffusion,
    solve_reaction_diffusion_truth,
)


FloatArray = NDArray[np.float64]
CONFIG_SCHEMA = "reaction-diffusion-contract-audit-v1"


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


def _positive_integer(value: Any, *, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_number(value: Any, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError(f"{name} must be a finite number")
    resolved = float(value)
    if not np.isfinite(resolved):
        raise ValueError(f"{name} must be a finite number")
    return resolved


def load_reaction_diffusion_contract_config(
    path: Path,
) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = _require_exact_keys(
        raw,
        {
            "schema",
            "run",
            "problem",
            "audit",
            "solver",
            "thresholds",
            "execution",
        },
        name="reaction-diffusion contract config",
    )
    if config["schema"] != CONFIG_SCHEMA:
        raise ValueError("reaction-diffusion contract schema mismatch")
    run = _require_exact_keys(
        config["run"],
        {"name", "data_scope", "confirmatory_eligible", "reason"},
        name="run config",
    )
    if (
        run["name"] != "r060_reaction_diffusion_numerical_contracts"
        or run["data_scope"] != "dev_only_manufactured"
        or run["confirmatory_eligible"] is not False
        or run["reason"]
        != "numerical_contract_before_fresh_protocol_freeze"
    ):
        raise ValueError("R060 must remain a dev-only non-confirmatory audit")
    problem = _require_exact_keys(
        config["problem"],
        {
            "physical_length",
            "reaction_linear",
            "reaction_cubic",
            "solution_amplitude",
            "coefficient_amplitude",
        },
        name="problem config",
    )
    physical_length = _finite_number(
        problem["physical_length"],
        name="problem.physical_length",
    )
    reaction_linear = _finite_number(
        problem["reaction_linear"],
        name="problem.reaction_linear",
    )
    reaction_cubic = _finite_number(
        problem["reaction_cubic"],
        name="problem.reaction_cubic",
    )
    solution_amplitude = _finite_number(
        problem["solution_amplitude"],
        name="problem.solution_amplitude",
    )
    coefficient_amplitude = _finite_number(
        problem["coefficient_amplitude"],
        name="problem.coefficient_amplitude",
    )
    if (
        physical_length <= 0.0
        or reaction_linear <= 0.0
        or reaction_cubic <= 0.0
        or solution_amplitude == 0.0
        or abs(coefficient_amplitude) >= 1.0
    ):
        raise ValueError(
            "problem parameters violate the monotone manufactured-case "
            "contract"
        )
    audit = _require_exact_keys(
        config["audit"],
        {
            "refinement_interior_points",
            "planned_interior_points",
            "algebra_interior_points",
            "random_seed",
            "finite_difference_step",
            "correction_noise_scale",
            "boundary_corruption_amplitude",
        },
        name="audit config",
    )
    refinement = audit["refinement_interior_points"]
    if not isinstance(refinement, list) or len(refinement) < 3:
        raise ValueError("refinement_interior_points must contain >=3 grids")
    resolved_refinement = [
        _positive_integer(
            value,
            name=f"audit.refinement_interior_points[{index}]",
        )
        for index, value in enumerate(refinement)
    ]
    if any(value < 2 for value in resolved_refinement):
        raise ValueError("refinement grids require at least two interior nodes")
    spacings = [
        physical_length / (value + 1)
        for value in resolved_refinement
    ]
    if any(
        not np.isclose(
            spacings[index] / spacings[index + 1],
            2.0,
            rtol=0.0,
            atol=64.0 * np.finfo(np.float64).eps,
        )
        for index in range(len(spacings) - 1)
    ):
        raise ValueError("refinement grid spacings must halve exactly")
    planned = audit["planned_interior_points"]
    if not isinstance(planned, list) or len(planned) < 3:
        raise ValueError("planned_interior_points must contain >=3 grids")
    resolved_planned = [
        _positive_integer(
            value,
            name=f"audit.planned_interior_points[{index}]",
        )
        for index, value in enumerate(planned)
    ]
    if any(
        fine <= coarse
        for coarse, fine in zip(
            resolved_planned[:-1],
            resolved_planned[1:],
            strict=True,
        )
    ):
        raise ValueError("planned_interior_points must increase strictly")
    algebra_interior_points = _positive_integer(
        audit["algebra_interior_points"],
        name="audit.algebra_interior_points",
    )
    if algebra_interior_points < 2:
        raise ValueError("algebra grid requires at least two interior nodes")
    _positive_integer(audit["random_seed"], name="audit.random_seed")
    finite_difference_step = _finite_number(
        audit["finite_difference_step"],
        name="audit.finite_difference_step",
    )
    correction_noise_scale = _finite_number(
        audit["correction_noise_scale"],
        name="audit.correction_noise_scale",
    )
    boundary_corruption_amplitude = _finite_number(
        audit["boundary_corruption_amplitude"],
        name="audit.boundary_corruption_amplitude",
    )
    if finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be positive")
    if correction_noise_scale <= 0.0:
        raise ValueError("correction_noise_scale must be positive")
    if boundary_corruption_amplitude <= 0.0:
        raise ValueError("boundary_corruption_amplitude must be positive")
    solver = _require_exact_keys(
        config["solver"],
        {
            "nonlinear_relative_tolerance",
            "nonlinear_absolute_tolerance",
            "maximum_newton_iterations",
            "linear_relative_tolerance",
            "maximum_linear_iterations",
        },
        name="solver config",
    )
    nonlinear_relative_tolerance = _finite_number(
        solver["nonlinear_relative_tolerance"],
        name="solver.nonlinear_relative_tolerance",
    )
    nonlinear_absolute_tolerance = _finite_number(
        solver["nonlinear_absolute_tolerance"],
        name="solver.nonlinear_absolute_tolerance",
    )
    linear_relative_tolerance = _finite_number(
        solver["linear_relative_tolerance"],
        name="solver.linear_relative_tolerance",
    )
    _positive_integer(
        solver["maximum_newton_iterations"],
        name="solver.maximum_newton_iterations",
    )
    _positive_integer(
        solver["maximum_linear_iterations"],
        name="solver.maximum_linear_iterations",
    )
    if (
        not 0.0 < nonlinear_relative_tolerance < 1.0
        or nonlinear_absolute_tolerance <= 0.0
        or not 0.0 < linear_relative_tolerance < 1.0
    ):
        raise ValueError("solver tolerances or iteration limits are invalid")
    thresholds = _require_exact_keys(
        config["thresholds"],
        {
            "minimum_manufactured_residual_order",
            "minimum_truth_solution_order",
            "maximum_jvp_relative_error",
            "maximum_transpose_relative_error",
            "maximum_weighted_adjoint_relative_error",
            "maximum_sparse_action_relative_error",
            "maximum_correction_relative_residual",
            "maximum_truth_relative_residual",
            "maximum_transfer_relative_error",
            "maximum_transfer_roundtrip_relative_error",
            "maximum_transfer_metric_relative_error",
            "maximum_transfer_linearity_relative_error",
            "maximum_interior_only_negative_control_norm",
            "minimum_complete_negative_control_norm",
        },
        name="threshold config",
    )
    for name, value in thresholds.items():
        if _finite_number(value, name=f"thresholds.{name}") <= 0.0:
            raise ValueError("all thresholds must be finite and positive")
    execution = _require_exact_keys(
        config["execution"],
        {"thread_limit"},
        name="execution config",
    )
    _positive_integer(
        execution["thread_limit"],
        name="execution.thread_limit",
    )
    return config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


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


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = -1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _observed_order(
    previous_error: float,
    current_error: float,
    previous_spacing: float,
    current_spacing: float,
) -> float:
    return float(
        np.log(previous_error / current_error)
        / np.log(previous_spacing / current_spacing)
    )


def _case(
    *,
    interior_points: int,
    problem: Mapping[str, Any],
    case_name: str,
) -> tuple[DirichletGrid2D, FloatArray, FloatArray, FloatArray]:
    grid = DirichletGrid2D(
        interior_points,
        physical_length=float(problem["physical_length"]),
    )
    if case_name == "symmetric":
        solution, coefficient, forcing = manufactured_reaction_diffusion_case(
            grid=grid,
            reaction_linear=float(problem["reaction_linear"]),
            reaction_cubic=float(problem["reaction_cubic"]),
            solution_amplitude=float(problem["solution_amplitude"]),
            coefficient_amplitude=float(problem["coefficient_amplitude"]),
        )
    elif case_name == "asymmetric":
        solution, coefficient, forcing = (
            manufactured_asymmetric_reaction_diffusion_case(
                grid=grid,
                reaction_linear=float(problem["reaction_linear"]),
                reaction_cubic=float(problem["reaction_cubic"]),
                coefficient_amplitude=min(
                    0.18,
                    abs(float(problem["coefficient_amplitude"])),
                ),
            )
        )
    else:
        raise ValueError(f"unknown manufactured case: {case_name}")
    return grid, solution, coefficient, forcing


def _thread_environment(
    *,
    requested_limit: int,
    strict: bool,
) -> dict[str, Any]:
    requested = str(requested_limit)
    observed = {
        name: os.environ.get(name)
        for name in _THREAD_LIMIT_VARIABLES
    }
    current_mismatches = {
        name: value
        for name, value in observed.items()
        if value != requested
    }
    import_mismatches = {
        name: value
        for name, value in _PRE_NUMERICAL_IMPORT_THREAD_ENVIRONMENT.items()
        if value != requested
    }
    sentinel_valid = _THREAD_BOOTSTRAP_SENTINEL_AT_IMPORT == "1"
    if strict and (
        current_mismatches
        or import_mismatches
        or not sentinel_valid
        or _PREEXISTING_NUMERICAL_MODULES
    ):
        current_rendered = ", ".join(
            f"{name}={value!r}"
            for name, value in sorted(current_mismatches.items())
        )
        import_rendered = ", ".join(
            f"{name}={value!r}"
            for name, value in sorted(import_mismatches.items())
        )
        raise RuntimeError(
            "formal R060 audit requires the fresh-process thread bootstrap "
            "before numerical imports; "
            f"expected={requested!r}, current=[{current_rendered}], "
            f"pre_import=[{import_rendered}], "
            f"sentinel_at_import={_THREAD_BOOTSTRAP_SENTINEL_AT_IMPORT!r}, "
            "preexisting_numerical_modules="
            f"{_PREEXISTING_NUMERICAL_MODULES!r}"
        )
    return {
        "requested": requested_limit,
        "observed": observed,
        "pre_numerical_import_observed": (
            _PRE_NUMERICAL_IMPORT_THREAD_ENVIRONMENT
        ),
        "bootstrap_sentinel_at_import": (
            _THREAD_BOOTSTRAP_SENTINEL_AT_IMPORT
        ),
        "preexisting_numerical_modules": (
            _PREEXISTING_NUMERICAL_MODULES
        ),
        "compliant": (
            not current_mismatches
            and not import_mismatches
            and sentinel_valid
            and not _PREEXISTING_NUMERICAL_MODULES
        ),
        "strict": strict,
    }


def _runtime_thread_pool_audit(
    *,
    requested_limit: int,
    strict: bool,
) -> dict[str, Any]:
    try:
        from threadpoolctl import threadpool_info
    except ModuleNotFoundError:
        return {
            "available": False,
            "compliant": None,
            "reason": "threadpoolctl_not_installed",
            "pools": [],
        }
    pools = [
        {
            "user_api": item.get("user_api"),
            "internal_api": item.get("internal_api"),
            "prefix": item.get("prefix"),
            "num_threads": item.get("num_threads"),
            "version": item.get("version"),
        }
        for item in threadpool_info()
    ]
    invalid = [
        item
        for item in pools
        if not isinstance(item["num_threads"], int)
        or item["num_threads"] > requested_limit
    ]
    if strict and invalid:
        raise RuntimeError(
            "formal R060 runtime thread-pool audit exceeded the declared "
            f"limit {requested_limit}: {invalid}"
        )
    return {
        "available": True,
        "compliant": not invalid,
        "reason": None,
        "pools": pools,
    }


def _csv_payload(
    rows: list[dict[str, Any]],
    fieldnames: tuple[str, ...],
) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=fieldnames,
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: "" if row.get(key) is None else row.get(key)
                for key in fieldnames
            }
        )
    return stream.getvalue().encode("utf-8")


def _analytic_transfer_probe(
    grid: DirichletGrid2D,
    *,
    variant: str,
) -> FloatArray:
    points = grid.physical_points
    x, y = np.meshgrid(points, points, indexing="ij")
    base = np.pi / grid.physical_length
    if variant == "primary":
        values = (
            0.35 * np.sin(base * x) * np.sin(2.0 * base * y)
            + 0.20 * np.sin(3.0 * base * x) * np.sin(base * y)
            + 0.10 * np.sin(5.0 * base * x) * np.sin(4.0 * base * y)
        )
    elif variant == "secondary":
        values = (
            0.23 * np.sin(2.0 * base * x) * np.sin(3.0 * base * y)
            - 0.14 * np.sin(4.0 * base * x) * np.sin(base * y)
        )
    else:
        raise ValueError(f"unknown transfer probe: {variant}")
    values[grid.boundary_mask] = 0.0
    return np.asarray(values, dtype=np.float64)


def _analytic_coefficient_probe(grid: DirichletGrid2D) -> FloatArray:
    points = grid.physical_points
    x, y = np.meshgrid(points, points, indexing="ij")
    base = np.pi / grid.physical_length
    return np.asarray(
        1.1
        + 0.16 * np.sin(2.0 * base * x) * np.cos(base * y)
        + 0.07 * np.cos(3.0 * base * x) * np.sin(2.0 * base * y),
        dtype=np.float64,
    )


def _write_source_manifest(
    *,
    output_directory: Path,
    repository_root: Path,
    config_path: Path,
    git_state: Mapping[str, Any],
) -> Path:
    relative_paths = (
        "pyproject.toml",
        "uv.lock",
        "scripts/run_reaction_diffusion_contract_audit.py",
        "src/opproprank/reaction_diffusion.py",
        "src/opproprank/reaction_diffusion_pipeline.py",
        "tests/test_reaction_diffusion.py",
        "refine-logs/EXPERIMENT_PLAN.md",
        "refine-logs/EXPERIMENT_TRACKER.md",
    )
    try:
        config_label = str(
            config_path.resolve().relative_to(repository_root.resolve())
        )
    except ValueError:
        config_label = str(config_path.resolve())
    files = [
        {
            "path": config_label,
            "role": "runtime_config",
            "sha256": _sha256(config_path),
            "bytes": config_path.stat().st_size,
        }
    ]
    for relative_path in relative_paths:
        path = repository_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(
                f"R060 source manifest input is missing: {relative_path}"
            )
        files.append(
            {
                "path": relative_path,
                "role": "source",
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    manifest = {
        "schema": "reaction-diffusion-source-manifest-v1",
        "git_commit": git_state["commit"],
        "git_dirty": git_state["dirty"],
        "files": files,
    }
    path = output_directory / "source_manifest.json"
    _write_new(
        path,
        (
            json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8"),
    )
    return path


def _execute_reaction_diffusion_contract_audit(
    *,
    config_path: Path,
    output_directory: Path,
    repository_root: Path,
    allow_dirty: bool,
    progress: dict[str, str],
) -> dict[str, Any]:
    progress["stage"] = "load_config"
    config = load_reaction_diffusion_contract_config(config_path)
    progress["stage"] = "git_and_environment_preflight"
    git_state = _git_state(repository_root)
    if git_state["dirty"] and not allow_dirty:
        raise RuntimeError(
            "formal R060 audit requires a clean worktree; "
            "use allow_dirty only for a sanity prefix"
        )
    thread_environment = _thread_environment(
        requested_limit=_positive_integer(
            config["execution"]["thread_limit"],
            name="execution.thread_limit",
        ),
        strict=not allow_dirty,
    )
    runtime_thread_pools = _runtime_thread_pool_audit(
        requested_limit=_positive_integer(
            config["execution"]["thread_limit"],
            name="execution.thread_limit",
        ),
        strict=not allow_dirty,
    )
    progress["stage"] = "write_frozen_inputs"
    frozen_config_path = output_directory / "config_frozen.yaml"
    _write_new(frozen_config_path, config_path.read_bytes())
    source_manifest_path = _write_source_manifest(
        output_directory=output_directory,
        repository_root=repository_root,
        config_path=config_path,
        git_state=git_state,
    )

    start = time.perf_counter()
    problem = config["problem"]
    audit = config["audit"]
    solver = config["solver"]
    thresholds = config["thresholds"]
    refinement_rows: list[dict[str, Any]] = []
    newton_trace_rows: list[dict[str, Any]] = []
    maximum_truth_relative_residual = 0.0
    maximum_truth_newton_iterations = 0
    maximum_truth_linear_iterations = 0

    progress["stage"] = "manufactured_refinement"
    for case_name in ("symmetric", "asymmetric"):
        previous_residual_error: float | None = None
        previous_truth_error: float | None = None
        previous_spacing: float | None = None
        for interior_points_value in audit["refinement_interior_points"]:
            interior_points = _positive_integer(
                interior_points_value,
                name="audit.refinement_interior_points",
            )
            grid, exact, coefficient, forcing = _case(
                interior_points=interior_points,
                problem=problem,
                case_name=case_name,
            )
            manufactured_residual = reaction_diffusion_residual(
                exact,
                coefficient=coefficient,
                forcing=forcing,
                reaction_linear=float(problem["reaction_linear"]),
                reaction_cubic=float(problem["reaction_cubic"]),
                grid=grid,
            )
            manufactured_residual_error = residual_product_norm(
                manufactured_residual,
                grid=grid,
            )
            try:
                truth = solve_reaction_diffusion_truth(
                    coefficient=coefficient,
                    forcing=forcing,
                    reaction_linear=float(problem["reaction_linear"]),
                    reaction_cubic=float(problem["reaction_cubic"]),
                    grid=grid,
                    nonlinear_relative_tolerance=float(
                        solver["nonlinear_relative_tolerance"]
                    ),
                    nonlinear_absolute_tolerance=float(
                        solver["nonlinear_absolute_tolerance"]
                    ),
                    maximum_newton_iterations=_positive_integer(
                        solver["maximum_newton_iterations"],
                        name="solver.maximum_newton_iterations",
                    ),
                    linear_relative_tolerance=float(
                        solver["linear_relative_tolerance"]
                    ),
                    maximum_linear_iterations=_positive_integer(
                        solver["maximum_linear_iterations"],
                        name="solver.maximum_linear_iterations",
                    ),
                )
            except Exception as error:
                diagnostics = getattr(error, "diagnostics", None)
                if isinstance(diagnostics, dict):
                    diagnostics.update(
                        {
                            "pipeline_case_name": case_name,
                            "pipeline_interior_points": interior_points,
                            "pipeline_total_points": grid.total_points,
                            "pipeline_physical_spacing": (
                                grid.physical_spacing
                            ),
                        }
                    )
                raise
            truth_error = (
                grid_l2_norm(truth.state - exact, grid=grid)
                / max(
                    grid_l2_norm(exact, grid=grid),
                    np.finfo(np.float64).tiny,
                )
            )
            residual_order = (
                None
                if previous_residual_error is None
                or previous_spacing is None
                else _observed_order(
                    previous_residual_error,
                    manufactured_residual_error,
                    previous_spacing,
                    grid.physical_spacing,
                )
            )
            truth_order = (
                None
                if previous_truth_error is None or previous_spacing is None
                else _observed_order(
                    previous_truth_error,
                    truth_error,
                    previous_spacing,
                    grid.physical_spacing,
                )
            )
            refinement_rows.append(
                {
                    "case_name": case_name,
                    "interior_points": interior_points,
                    "total_points": grid.total_points,
                    "physical_spacing": grid.physical_spacing,
                    "manufactured_residual_norm": (
                        manufactured_residual_error
                    ),
                    "manufactured_residual_order": residual_order,
                    "truth_relative_l2_error": truth_error,
                    "truth_solution_order": truth_order,
                    "truth_residual_norm": truth.residual_norm,
                    "truth_relative_nonlinear_residual": (
                        truth.relative_nonlinear_residual
                    ),
                    "truth_newton_iterations": truth.newton_iterations,
                    "truth_total_linear_iterations": (
                        truth.total_linear_iterations
                    ),
                    "truth_line_search_reductions": (
                        truth.line_search_reductions
                    ),
                }
            )
            for step in truth.iteration_trace:
                newton_trace_rows.append(
                    {
                        "case_name": case_name,
                        "interior_points": interior_points,
                        "total_points": grid.total_points,
                        "newton_iteration": step.iteration,
                        "residual_norm_before": step.residual_norm_before,
                        "linear_iterations": step.linear_iterations,
                        "linear_rhs_euclidean_norm": (
                            step.linear_right_hand_side_euclidean_norm
                        ),
                        "linear_interior_absolute_residual": (
                            step.linear_interior_absolute_residual
                        ),
                        "linear_interior_relative_residual": (
                            step.linear_interior_relative_residual
                        ),
                        "linear_absolute_residual": (
                            step.linear_absolute_residual
                        ),
                        "linear_relative_residual": (
                            step.relative_linear_residual
                        ),
                        "requested_linear_relative_tolerance": (
                            step.requested_linear_relative_tolerance
                        ),
                        "allowed_complete_relative_residual": (
                            step.allowed_complete_relative_residual
                        ),
                        "linear_build_wall_seconds": (
                            step.linear_build_wall_seconds
                        ),
                        "linear_solve_wall_seconds": (
                            step.linear_solve_wall_seconds
                        ),
                        "linear_process_peak_rss_kib_before": (
                            step.linear_process_peak_rss_kib_before
                        ),
                        "linear_process_peak_rss_kib_after": (
                            step.linear_process_peak_rss_kib_after
                        ),
                        "accepted_step": step.accepted_step,
                        "line_search_reductions": (
                            step.line_search_reductions
                        ),
                        "residual_norm_after": step.residual_norm_after,
                    }
                )
            previous_residual_error = manufactured_residual_error
            previous_truth_error = truth_error
            previous_spacing = grid.physical_spacing
            maximum_truth_relative_residual = max(
                maximum_truth_relative_residual,
                truth.relative_nonlinear_residual,
            )
            maximum_truth_newton_iterations = max(
                maximum_truth_newton_iterations,
                truth.newton_iterations,
            )
            maximum_truth_linear_iterations = max(
                maximum_truth_linear_iterations,
                truth.total_linear_iterations,
            )

    progress["stage"] = "jacobian_and_correction_algebra"
    random = np.random.default_rng(
        _positive_integer(
            audit["random_seed"],
            name="audit.random_seed",
        )
    )
    algebra_grid, exact, coefficient, forcing = _case(
        interior_points=_positive_integer(
            audit["algebra_interior_points"],
            name="audit.algebra_interior_points",
        ),
        problem=problem,
        case_name="asymmetric",
    )
    reference = exact + float(audit["correction_noise_scale"]) * random.normal(
        size=exact.shape
    )
    direction = random.normal(size=exact.shape)
    dual = random.normal(size=exact.shape)
    jvp_error = jacobian_finite_difference_relative_error(
        reference,
        direction,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=float(problem["reaction_linear"]),
        reaction_cubic=float(problem["reaction_cubic"]),
        grid=algebra_grid,
        finite_difference_step=float(audit["finite_difference_step"]),
    )
    action = reaction_diffusion_jacobian_action(
        reference,
        direction,
        coefficient=coefficient,
        reaction_linear=float(problem["reaction_linear"]),
        reaction_cubic=float(problem["reaction_cubic"]),
        grid=algebra_grid,
    )
    transpose = reaction_diffusion_jacobian_transpose_action(
        reference,
        dual,
        coefficient=coefficient,
        reaction_linear=float(problem["reaction_linear"]),
        reaction_cubic=float(problem["reaction_cubic"]),
        grid=algebra_grid,
    )
    left_dot = float(np.dot(action.reshape(-1), dual.reshape(-1)))
    right_dot = float(np.dot(direction.reshape(-1), transpose.reshape(-1)))
    transpose_error = abs(left_dot - right_dot) / max(
        abs(left_dot),
        abs(right_dot),
        1.0,
    )
    weighted_transpose = (
        reaction_diffusion_weighted_jacobian_transpose_action(
            reference,
            dual,
            coefficient=coefficient,
            reaction_linear=float(problem["reaction_linear"]),
            reaction_cubic=float(problem["reaction_cubic"]),
            grid=algebra_grid,
        )
    )
    weighted_left = residual_product_inner(
        action,
        dual,
        grid=algebra_grid,
    )
    weighted_right = grid_l2_inner(
        direction,
        weighted_transpose,
        grid=algebra_grid,
    )
    weighted_adjoint_error = abs(weighted_left - weighted_right) / max(
        abs(weighted_left),
        abs(weighted_right),
        1.0,
    )
    sparse_matrix = reaction_diffusion_jacobian_matrix(
        reference,
        coefficient=coefficient,
        reaction_linear=float(problem["reaction_linear"]),
        reaction_cubic=float(problem["reaction_cubic"]),
        grid=algebra_grid,
    )
    sparse_action = np.asarray(
        sparse_matrix @ direction.reshape(-1),
        dtype=np.float64,
    ).reshape(direction.shape)
    sparse_action_error = float(
        np.linalg.norm(sparse_action - action)
        / max(np.linalg.norm(action), np.finfo(np.float64).tiny)
    )
    correction = solve_linearized_reaction_diffusion(
        reference,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=float(problem["reaction_linear"]),
        reaction_cubic=float(problem["reaction_cubic"]),
        grid=algebra_grid,
        relative_tolerance=float(solver["linear_relative_tolerance"]),
        maximum_iterations=_positive_integer(
            solver["maximum_linear_iterations"],
            name="solver.maximum_linear_iterations",
        ),
    )

    progress["stage"] = "planned_grid_transfer_audit"
    planned_points = [
        _positive_integer(
            value,
            name="audit.planned_interior_points",
        )
        for value in audit["planned_interior_points"]
    ]
    transfer_pairs = list(
        zip(planned_points[:-1], planned_points[1:], strict=True)
    )
    endpoint_pair = (planned_points[0], planned_points[-1])
    if endpoint_pair not in transfer_pairs:
        transfer_pairs.append(endpoint_pair)
    transfer_rows: list[dict[str, Any]] = []
    for source_points, target_points in transfer_pairs:
        source_grid = DirichletGrid2D(
            source_points,
            physical_length=float(problem["physical_length"]),
        )
        target_grid = DirichletGrid2D(
            target_points,
            physical_length=float(problem["physical_length"]),
        )
        source_primary = _analytic_transfer_probe(
            source_grid,
            variant="primary",
        )
        source_secondary = _analytic_transfer_probe(
            source_grid,
            variant="secondary",
        )
        target_primary = _analytic_transfer_probe(
            target_grid,
            variant="primary",
        )
        target_secondary = _analytic_transfer_probe(
            target_grid,
            variant="secondary",
        )
        forward = resample_rectangular_field(
            source_primary,
            source_grid=source_grid,
            target_grid=target_grid,
            enforce_zero_boundary=True,
        )
        reverse = resample_rectangular_field(
            target_primary,
            source_grid=target_grid,
            target_grid=source_grid,
            enforce_zero_boundary=True,
        )
        roundtrip = resample_rectangular_field(
            forward,
            source_grid=target_grid,
            target_grid=source_grid,
            enforce_zero_boundary=True,
        )
        forward_relative_error = (
            grid_l2_norm(forward - target_primary, grid=target_grid)
            / max(
                grid_l2_norm(target_primary, grid=target_grid),
                np.finfo(np.float64).tiny,
            )
        )
        reverse_relative_error = (
            grid_l2_norm(reverse - source_primary, grid=source_grid)
            / max(
                grid_l2_norm(source_primary, grid=source_grid),
                np.finfo(np.float64).tiny,
            )
        )
        roundtrip_relative_error = (
            grid_l2_norm(roundtrip - source_primary, grid=source_grid)
            / max(
                grid_l2_norm(source_primary, grid=source_grid),
                np.finfo(np.float64).tiny,
            )
        )
        source_metric = grid_l2_inner(
            source_primary,
            source_primary,
            grid=source_grid,
        )
        transferred_metric = grid_l2_inner(
            forward,
            forward,
            grid=target_grid,
        )
        metric_relative_error = abs(
            transferred_metric - source_metric
        ) / max(abs(source_metric), np.finfo(np.float64).tiny)
        transferred_sum = resample_rectangular_field(
            source_primary + source_secondary,
            source_grid=source_grid,
            target_grid=target_grid,
            enforce_zero_boundary=True,
        )
        transferred_secondary = resample_rectangular_field(
            source_secondary,
            source_grid=source_grid,
            target_grid=target_grid,
            enforce_zero_boundary=True,
        )
        linearity_relative_error = (
            grid_l2_norm(
                transferred_sum - forward - transferred_secondary,
                grid=target_grid,
            )
            / max(
                grid_l2_norm(
                    target_primary + target_secondary,
                    grid=target_grid,
                ),
                np.finfo(np.float64).tiny,
            )
        )
        corrupted_source = source_primary.copy()
        corrupted_source[source_grid.boundary_mask] = 1.0
        hardened = resample_rectangular_field(
            corrupted_source,
            source_grid=source_grid,
            target_grid=target_grid,
            enforce_zero_boundary=True,
        )
        boundary_maximum = float(
            np.max(np.abs(hardened[target_grid.boundary_mask]))
        )
        coefficient_transfer = resample_rectangular_field(
            _analytic_coefficient_probe(source_grid),
            source_grid=source_grid,
            target_grid=target_grid,
            enforce_zero_boundary=False,
        )
        transfer_rows.append(
            {
                "source_interior_points": source_points,
                "source_total_points": source_grid.total_points,
                "target_interior_points": target_points,
                "target_total_points": target_grid.total_points,
                "forward_relative_l2_error": forward_relative_error,
                "reverse_relative_l2_error": reverse_relative_error,
                "roundtrip_relative_l2_error": (
                    roundtrip_relative_error
                ),
                "metric_relative_error": metric_relative_error,
                "linearity_relative_error": linearity_relative_error,
                "boundary_maximum": boundary_maximum,
                "minimum_transferred_coefficient": float(
                    np.min(coefficient_transfer)
                ),
            }
        )

    progress["stage"] = "complete_residual_negative_control"
    corrupted = exact.copy()
    corrupted[0, :] = float(audit["boundary_corruption_amplitude"])
    zero_forcing = np.zeros_like(forcing)
    operator_value = reaction_diffusion_residual(
        corrupted,
        coefficient=coefficient,
        forcing=zero_forcing,
        reaction_linear=float(problem["reaction_linear"]),
        reaction_cubic=float(problem["reaction_cubic"]),
        grid=algebra_grid,
    )
    matched_forcing = zero_forcing.copy()
    matched_forcing[1:-1, 1:-1] = operator_value[1:-1, 1:-1]
    negative_control = reaction_diffusion_residual(
        corrupted,
        coefficient=coefficient,
        forcing=matched_forcing,
        reaction_linear=float(problem["reaction_linear"]),
        reaction_cubic=float(problem["reaction_cubic"]),
        grid=algebra_grid,
    )
    interior_only_negative_control_norm = float(
        np.linalg.norm(negative_control[1:-1, 1:-1])
    )
    complete_negative_control_norm = residual_product_norm(
        negative_control,
        grid=algebra_grid,
    )

    residual_orders = [
        float(row["manufactured_residual_order"])
        for row in refinement_rows
        if row["manufactured_residual_order"] is not None
    ]
    truth_orders = [
        float(row["truth_solution_order"])
        for row in refinement_rows
        if row["truth_solution_order"] is not None
    ]
    maximum_transfer_error = max(
        max(
            float(row["forward_relative_l2_error"]),
            float(row["reverse_relative_l2_error"]),
        )
        for row in transfer_rows
    )
    maximum_transfer_roundtrip_error = max(
        float(row["roundtrip_relative_l2_error"])
        for row in transfer_rows
    )
    maximum_transfer_metric_error = max(
        float(row["metric_relative_error"])
        for row in transfer_rows
    )
    maximum_transfer_linearity_error = max(
        float(row["linearity_relative_error"])
        for row in transfer_rows
    )
    maximum_transfer_boundary = max(
        float(row["boundary_maximum"])
        for row in transfer_rows
    )
    minimum_transferred_coefficient = min(
        float(row["minimum_transferred_coefficient"])
        for row in transfer_rows
    )
    checks = {
        "manufactured_residual_order": (
            min(residual_orders)
            >= float(thresholds["minimum_manufactured_residual_order"])
        ),
        "truth_solution_order": (
            min(truth_orders)
            >= float(thresholds["minimum_truth_solution_order"])
        ),
        "jvp": (
            jvp_error
            <= float(thresholds["maximum_jvp_relative_error"])
        ),
        "transpose": (
            transpose_error
            <= float(thresholds["maximum_transpose_relative_error"])
        ),
        "weighted_adjoint": (
            weighted_adjoint_error
            <= float(
                thresholds["maximum_weighted_adjoint_relative_error"]
            )
        ),
        "sparse_action": (
            sparse_action_error
            <= float(thresholds["maximum_sparse_action_relative_error"])
        ),
        "correction": (
            correction.relative_linear_residual
            <= float(
                thresholds["maximum_correction_relative_residual"]
            )
        ),
        "truth_residual": (
            maximum_truth_relative_residual
            <= float(thresholds["maximum_truth_relative_residual"])
        ),
        "transfer_accuracy": (
            maximum_transfer_error
            <= float(thresholds["maximum_transfer_relative_error"])
        ),
        "transfer_roundtrip": (
            maximum_transfer_roundtrip_error
            <= float(
                thresholds[
                    "maximum_transfer_roundtrip_relative_error"
                ]
            )
        ),
        "transfer_metric": (
            maximum_transfer_metric_error
            <= float(
                thresholds["maximum_transfer_metric_relative_error"]
            )
        ),
        "transfer_linearity": (
            maximum_transfer_linearity_error
            <= float(
                thresholds[
                    "maximum_transfer_linearity_relative_error"
                ]
            )
        ),
        "transfer_boundary_and_coefficient": (
            maximum_transfer_boundary == 0.0
            and minimum_transferred_coefficient > 0.0
        ),
        "boundary_negative_control": (
            interior_only_negative_control_norm
            <= float(
                thresholds[
                    "maximum_interior_only_negative_control_norm"
                ]
            )
            and complete_negative_control_norm
            >= float(
                thresholds["minimum_complete_negative_control_norm"]
            )
        ),
    }
    progress["stage"] = "write_numerical_tables"
    refinement_fieldnames = (
        "case_name",
        "interior_points",
        "total_points",
        "physical_spacing",
        "manufactured_residual_norm",
        "manufactured_residual_order",
        "truth_relative_l2_error",
        "truth_solution_order",
        "truth_residual_norm",
        "truth_relative_nonlinear_residual",
        "truth_newton_iterations",
        "truth_total_linear_iterations",
        "truth_line_search_reductions",
    )
    refinement_path = output_directory / "grid_refinement.csv"
    _write_new(
        refinement_path,
        _csv_payload(refinement_rows, refinement_fieldnames),
    )
    newton_trace_path = output_directory / "newton_trace.csv"
    _write_new(
        newton_trace_path,
        _csv_payload(
            newton_trace_rows,
            (
                "case_name",
                "interior_points",
                "total_points",
                "newton_iteration",
                "residual_norm_before",
                "linear_iterations",
                "linear_rhs_euclidean_norm",
                "linear_interior_absolute_residual",
                "linear_interior_relative_residual",
                "linear_absolute_residual",
                "linear_relative_residual",
                "requested_linear_relative_tolerance",
                "allowed_complete_relative_residual",
                "linear_build_wall_seconds",
                "linear_solve_wall_seconds",
                "linear_process_peak_rss_kib_before",
                "linear_process_peak_rss_kib_after",
                "accepted_step",
                "line_search_reductions",
                "residual_norm_after",
            ),
        ),
    )
    transfer_audit_path = output_directory / "transfer_audit.csv"
    _write_new(
        transfer_audit_path,
        _csv_payload(
            transfer_rows,
            (
                "source_interior_points",
                "source_total_points",
                "target_interior_points",
                "target_total_points",
                "forward_relative_l2_error",
                "reverse_relative_l2_error",
                "roundtrip_relative_l2_error",
                "metric_relative_error",
                "linearity_relative_error",
                "boundary_maximum",
                "minimum_transferred_coefficient",
            ),
        ),
    )
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise RuntimeError(f"R060 numerical contract failed: {failed}")

    wall_seconds = time.perf_counter() - start
    status = (
        "R060_SANITY_PREFIX_PASSED"
        if allow_dirty
        else "R060_FORMAL_CLEAN_PASSED"
    )
    summary = {
        "schema": CONFIG_SCHEMA,
        "run_name": config["run"]["name"],
        "status": status,
        "sanity_prefix_only": allow_dirty,
        "confirmatory_eligible": False,
        "data_scope": "dev_only_manufactured",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "git": git_state,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "thread_environment": thread_environment,
            "runtime_thread_pools": runtime_thread_pools,
        },
        "grid_convention": {
            "planned_values_are_interior_points": True,
            "planned_interior_points": planned_points,
            "planned_total_points": [
                value + 2 for value in planned_points
            ],
            "refinement_interior_points": [
                int(value)
                for value in audit["refinement_interior_points"]
            ],
        },
        "metrics": {
            "minimum_manufactured_residual_order": min(residual_orders),
            "minimum_truth_solution_order": min(truth_orders),
            "jvp_relative_error": jvp_error,
            "transpose_relative_error": transpose_error,
            "weighted_adjoint_relative_error": weighted_adjoint_error,
            "sparse_action_relative_error": sparse_action_error,
            "correction_relative_linear_residual": (
                correction.relative_linear_residual
            ),
            "correction_absolute_linear_residual": (
                correction.absolute_linear_residual
            ),
            "correction_interior_absolute_linear_residual": (
                correction.interior_absolute_linear_residual
            ),
            "correction_interior_relative_linear_residual": (
                correction.interior_relative_linear_residual
            ),
            "correction_rhs_euclidean_norm": (
                correction.right_hand_side_euclidean_norm
            ),
            "correction_requested_relative_tolerance": (
                correction.requested_relative_tolerance
            ),
            "correction_allowed_complete_relative_residual": (
                correction.allowed_complete_relative_residual
            ),
            "correction_linear_iterations": correction.iterations,
            "correction_build_wall_seconds": (
                correction.build_wall_seconds
            ),
            "correction_solve_wall_seconds": (
                correction.solve_wall_seconds
            ),
            "correction_process_peak_rss_kib_before": (
                correction.process_peak_rss_kib_before
            ),
            "correction_process_peak_rss_kib_after": (
                correction.process_peak_rss_kib_after
            ),
            "maximum_truth_relative_nonlinear_residual": (
                maximum_truth_relative_residual
            ),
            "maximum_truth_newton_iterations": (
                maximum_truth_newton_iterations
            ),
            "maximum_truth_total_linear_iterations": (
                maximum_truth_linear_iterations
            ),
            "maximum_transfer_relative_error": maximum_transfer_error,
            "maximum_transfer_roundtrip_relative_error": (
                maximum_transfer_roundtrip_error
            ),
            "maximum_transfer_metric_relative_error": (
                maximum_transfer_metric_error
            ),
            "maximum_transfer_linearity_relative_error": (
                maximum_transfer_linearity_error
            ),
            "maximum_transfer_boundary": maximum_transfer_boundary,
            "minimum_transferred_coefficient": (
                minimum_transferred_coefficient
            ),
            "interior_only_negative_control_norm": (
                interior_only_negative_control_norm
            ),
            "complete_negative_control_norm": (
                complete_negative_control_norm
            ),
        },
        "checks": checks,
        "refinement_rows": refinement_rows,
        "transfer_rows": transfer_rows,
        "wall_seconds": wall_seconds,
        "peak_rss_kib": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ),
        "output_sha256": {
            "config_frozen.yaml": _sha256(frozen_config_path),
            "source_manifest.json": _sha256(source_manifest_path),
            "grid_refinement.csv": _sha256(refinement_path),
            "newton_trace.csv": _sha256(newton_trace_path),
            "transfer_audit.csv": _sha256(transfer_audit_path),
        },
    }
    progress["stage"] = "write_summary_and_manifest"
    summary_path = output_directory / "contract_audit.json"
    _write_new(
        summary_path,
        (
            json.dumps(
                summary,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8"),
    )
    artifact_paths = (
        frozen_config_path,
        source_manifest_path,
        refinement_path,
        newton_trace_path,
        transfer_audit_path,
        summary_path,
    )
    artifact_manifest = {
        "schema": "reaction-diffusion-artifact-manifest-v1",
        "files": [
            {
                "path": path.name,
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in artifact_paths
        ],
    }
    _write_new(
        output_directory / "artifact_manifest.json",
        (
            json.dumps(
                artifact_manifest,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8"),
    )
    progress["stage"] = "complete"
    return summary


def run_reaction_diffusion_contract_audit(
    *,
    config_path: Path,
    output_directory: Path,
    repository_root: Path,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run R060 with immutable outputs and a fail-closed failure record."""

    if output_directory.exists():
        raise FileExistsError(
            f"output directory already exists: {output_directory}"
        )
    output_directory.mkdir(parents=True, exist_ok=False)
    progress = {"stage": "initialize"}
    try:
        if type(allow_dirty) is not bool:
            raise TypeError("allow_dirty must be an exact Boolean")
        return _execute_reaction_diffusion_contract_audit(
            config_path=config_path,
            output_directory=output_directory,
            repository_root=repository_root,
            allow_dirty=allow_dirty,
            progress=progress,
        )
    except Exception as error:
        failure = {
            "schema": CONFIG_SCHEMA,
            "status": "R060_FAILED",
            "sanity_prefix_only": (
                allow_dirty if type(allow_dirty) is bool else None
            ),
            "received_allow_dirty": repr(allow_dirty),
            "confirmatory_eligible": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage": progress["stage"],
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "traceback": traceback.format_exc(),
            "config_path": str(config_path.resolve()),
            "config_sha256": (
                _sha256(config_path)
                if config_path.is_file()
                else None
            ),
            "thread_environment": {
                name: os.environ.get(name)
                for name in _THREAD_LIMIT_VARIABLES
            },
            "pre_numerical_import_thread_environment": (
                _PRE_NUMERICAL_IMPORT_THREAD_ENVIRONMENT
            ),
            "thread_bootstrap_sentinel_at_import": (
                _THREAD_BOOTSTRAP_SENTINEL_AT_IMPORT
            ),
            "preexisting_numerical_modules": (
                _PREEXISTING_NUMERICAL_MODULES
            ),
        }
        solver_diagnostics = getattr(error, "diagnostics", None)
        if isinstance(solver_diagnostics, dict):
            failure["solver_diagnostics"] = solver_diagnostics
        try:
            failure["git"] = _git_state(repository_root)
        except Exception as git_error:
            failure["git_error"] = (
                f"{type(git_error).__name__}: {git_error}"
            )
        failure_path = output_directory / "failure.json"
        if not failure_path.exists():
            try:
                _write_new(
                    failure_path,
                    (
                        json.dumps(
                            failure,
                            indent=2,
                            sort_keys=True,
                            allow_nan=False,
                        )
                        + "\n"
                    ).encode("utf-8"),
                )
            except OSError:
                pass
        raise


__all__ = [
    "CONFIG_SCHEMA",
    "load_reaction_diffusion_contract_config",
    "run_reaction_diffusion_contract_audit",
]
