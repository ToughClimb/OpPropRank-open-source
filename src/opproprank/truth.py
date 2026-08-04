"""Authorized, hash-bound Burgers OOD truth reveal and refinement audit."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import io
import json
import multiprocessing
from numbers import Real
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    solve_burgers_truth,
)
from opproprank.data import BurgersInputSpec, load_burgers_protocol
from opproprank.frozen import (
    DEVELOPMENT_MODE,
    DEVELOPMENT_TRUTH_BUNDLE_SCHEMA,
    FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND,
    PRODUCTION_MODE,
    PRODUCTION_SAMPLE_COUNT,
    PRODUCTION_SPACE_COUNT,
    PRODUCTION_SPLITS,
    PRODUCTION_SPLIT_COUNTS,
    PRODUCTION_TIME_COUNT,
    TRUTH_BUNDLE_SCHEMA,
    FileSnapshot,
    _absolute_path,
    _array_payload_record,
    _assert_no_symlink_components,
    _code_provenance,
    _load_json_bytes,
    _load_yaml_bytes,
    _read_regular_file,
    _repository_root,
    _require_sha256,
    _safe_atomic_write_pair,
    _validate_nonnegative_runtime,
    _verify_frozen_selection_pretruth,
    canonical_sha256,
)


TRUTH_CONFIG_SCHEMA = "burgers-ood-truth-config-v2-hires"
DEVELOPMENT_TRUTH_CONFIG_SCHEMA = (
    "burgers-ood-development-truth-config-v1"
)
TRUTH_PAYLOAD_NAMES = (
    "sample_ids",
    "split_labels",
    "input_descriptors_json",
    "input_descriptor_sha256",
    "oracle_projected_truth_trajectories",
    "coarse_projected_truth_trajectories",
    "physical_times",
    "physical_length",
    "initial_states",
    "viscosities",
    "forcing_trajectories",
)
TRUTH_BUNDLE_KEYS = frozenset({"metadata_json", *TRUTH_PAYLOAD_NAMES})
TRUTH_METADATA_FIELDS = frozenset(
    {
        "schema",
        "mode",
        "phase",
        "created_at_utc",
        "production_evidence_eligible",
        "sample_count",
        "sample_split_counts",
        "trajectory_shape",
        "axis_order",
        "truth_config",
        "protocol",
        "code",
        "solver_contract",
        "solver_contract_sha256",
        "prediction_bundle",
        "frozen_selection",
        "reveal_authorization",
        "input_descriptor_sha256",
        "input_set_sha256",
        "refinement",
        "runtime",
        "payload_sha256",
    }
)
_DESCRIPTOR_FIELDS = frozenset(
    {
        "sample_id",
        "split",
        "viscosity",
        "initial_sine",
        "initial_cosine",
        "forcing_sine",
        "forcing_cosine",
        "forcing_temporal_modulation",
        "forcing_temporal_cycles",
        "forcing_temporal_phase",
    }
)
_FROZEN_PROTOCOL_CONFIG_SHA256 = (
    "dea241254c2cba16dc247233d6d469ee7a61ec10b00251d4df172f7087899f2e"
)

TruthSolver = Callable[..., NDArray[np.float64]]

_THREAD_LIMIT_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _initialize_truth_worker(thread_limit: int) -> None:
    rendered = str(thread_limit)
    for name in _THREAD_LIMIT_ENVIRONMENT_VARIABLES:
        os.environ[name] = rendered


@contextmanager
def _worker_thread_environment(thread_limit: int) -> Iterator[None]:
    previous = {
        name: os.environ.get(name)
        for name in _THREAD_LIMIT_ENVIRONMENT_VARIABLES
    }
    _initialize_truth_worker(thread_limit)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _solve_truth_pair(
    spec: BurgersInputSpec,
    physical_times: NDArray[np.float64],
    physical_length: float,
    coarse_config: Mapping[str, Any],
    oracle_config: Mapping[str, Any],
    coarse_stride: int,
    oracle_stride: int,
    solver: TruthSolver,
) -> tuple[
    str,
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
]:
    output_times = TimeGrid.from_physical(
        np.asarray(physical_times, dtype=np.float64)
    )
    coarse_grid = PeriodicFourierGrid(
        num_points=int(coarse_config["num_space_points"]),
        physical_length=physical_length,
    )
    oracle_grid = PeriodicFourierGrid(
        num_points=int(oracle_config["num_space_points"]),
        physical_length=physical_length,
    )
    forcing = _forcing_callable(
        spec,
        physical_final_time=float(output_times.physical[-1]),
    )
    coarse_initial = spec.initial_state(coarse_grid.physical_points)
    oracle_initial = spec.initial_state(oracle_grid.physical_points)
    started = time.perf_counter()
    coarse_full = solver(
        coarse_initial,
        viscosity=spec.viscosity,
        time_grid=output_times,
        grid=coarse_grid,
        forcing=forcing,
        max_internal_physical_step=float(
            coarse_config["max_internal_physical_step"]
        ),
        cfl_safety=float(coarse_config["cfl_safety"]),
    )
    coarse_seconds = time.perf_counter() - started
    started = time.perf_counter()
    oracle_full = solver(
        oracle_initial,
        viscosity=spec.viscosity,
        time_grid=output_times,
        grid=oracle_grid,
        forcing=forcing,
        max_internal_physical_step=float(
            oracle_config["max_internal_physical_step"]
        ),
        cfl_safety=float(oracle_config["cfl_safety"]),
    )
    oracle_seconds = time.perf_counter() - started
    _validate_nonnegative_runtime(
        coarse_seconds,
        label=f"{spec.sample_id} coarse solver runtime",
    )
    _validate_nonnegative_runtime(
        oracle_seconds,
        label=f"{spec.sample_id} oracle solver runtime",
    )
    coarse_full = np.asarray(coarse_full, dtype=np.float64)
    oracle_full = np.asarray(oracle_full, dtype=np.float64)
    expected_coarse_shape = (
        output_times.physical.size,
        coarse_grid.num_points,
    )
    expected_oracle_shape = (
        output_times.physical.size,
        oracle_grid.num_points,
    )
    if (
        coarse_full.shape != expected_coarse_shape
        or oracle_full.shape != expected_oracle_shape
        or not np.all(np.isfinite(coarse_full))
        or not np.all(np.isfinite(oracle_full))
    ):
        raise ValueError(f"{spec.sample_id} truth solver returned invalid arrays")
    if (
        not np.array_equal(coarse_full[0], coarse_initial)
        or not np.array_equal(oracle_full[0], oracle_initial)
    ):
        raise ValueError(
            f"{spec.sample_id} truth solver did not preserve its initial state"
        )
    coarse_projection = np.ascontiguousarray(coarse_full[:, ::coarse_stride])
    oracle_projection = np.ascontiguousarray(oracle_full[:, ::oracle_stride])
    if coarse_projection.shape != oracle_projection.shape:
        raise ValueError(f"{spec.sample_id} truth projections disagree in shape")
    output_space_count = coarse_grid.num_points // coarse_stride
    if (
        coarse_grid.num_points != output_space_count * coarse_stride
        or oracle_grid.num_points != output_space_count * oracle_stride
    ):
        raise ValueError(f"{spec.sample_id} truth projection strides are invalid")
    output_grid = PeriodicFourierGrid(
        num_points=output_space_count,
        physical_length=physical_length,
    )
    canonical_initial = spec.initial_state(output_grid.physical_points)
    initial_scale = max(
        1.0,
        float(np.max(np.abs(canonical_initial))),
        float(np.max(np.abs(coarse_projection[0]))),
        float(np.max(np.abs(oracle_projection[0]))),
    )
    initial_tolerance = (
        128.0 * np.finfo(np.float64).eps * initial_scale
    )
    if (
        np.max(np.abs(coarse_projection[0] - canonical_initial))
        > initial_tolerance
        or np.max(np.abs(oracle_projection[0] - canonical_initial))
        > initial_tolerance
    ):
        raise ValueError(
            f"{spec.sample_id} projected initial state exceeds roundoff tolerance"
        )
    # Aligned grids represent the same physical points, but evaluating a
    # Fourier series as 2*pi*(stride*j)/n and 2*pi*j/(n/stride) can differ by a
    # few ulps. Canonicalize the public output frame after verifying that this
    # discrepancy is roundoff-sized. Generation and independent recomputation
    # then retain an exact-array comparison contract.
    coarse_projection[0] = canonical_initial
    oracle_projection[0] = canonical_initial
    return (
        spec.sample_id,
        coarse_projection,
        oracle_projection,
        coarse_seconds,
        oracle_seconds,
    )


def _solve_truth_pair_worker(
    arguments: tuple[
        BurgersInputSpec,
        NDArray[np.float64],
        float,
        Mapping[str, Any],
        Mapping[str, Any],
        int,
        int,
    ],
) -> tuple[
    str,
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
]:
    return _solve_truth_pair(
        *arguments,
        solver=solve_burgers_truth,
    )


def _run_truth_solve_batch(
    *,
    specs: Sequence[BurgersInputSpec],
    physical_times: NDArray[np.float64],
    physical_length: float,
    coarse_config: Mapping[str, Any],
    oracle_config: Mapping[str, Any],
    coarse_stride: int,
    oracle_stride: int,
    solver: TruthSolver,
    max_workers: int,
    worker_thread_limit: int,
    start_method: str,
    progress_label: str,
) -> tuple[
    tuple[
        str,
        NDArray[np.float64],
        NDArray[np.float64],
        float,
        float,
    ],
    ...,
]:
    if not specs:
        raise ValueError("truth solve batch must contain at least one sample")
    effective_workers = min(max_workers, len(specs))
    if effective_workers > 1 and solver is not solve_burgers_truth:
        raise ValueError(
            "parallel truth execution does not accept a solver override"
        )
    arguments = tuple(
        (
            spec,
            np.asarray(physical_times, dtype=np.float64),
            physical_length,
            dict(coarse_config),
            dict(oracle_config),
            coarse_stride,
            oracle_stride,
        )
        for spec in specs
    )
    if effective_workers == 1:
        return tuple(
            _solve_truth_pair(*item, solver=solver)
            for item in arguments
        )

    results: list[
        tuple[
            str,
            NDArray[np.float64],
            NDArray[np.float64],
            float,
            float,
        ]
        | None
    ] = [None] * len(arguments)
    context = multiprocessing.get_context(start_method)
    report_every = max(1, len(arguments) // 10)
    with _worker_thread_environment(worker_thread_limit):
        with ProcessPoolExecutor(
            max_workers=effective_workers,
            mp_context=context,
            initializer=_initialize_truth_worker,
            initargs=(worker_thread_limit,),
        ) as executor:
            future_indices = {
                executor.submit(_solve_truth_pair_worker, item): index
                for index, item in enumerate(arguments)
            }
            completed = 0
            for future in as_completed(future_indices):
                index = future_indices[future]
                results[index] = future.result()
                completed += 1
                if (
                    completed == 1
                    or completed % report_every == 0
                    or completed == len(arguments)
                ):
                    print(
                        f"[{progress_label}] completed "
                        f"{completed}/{len(arguments)} samples "
                        f"with {effective_workers} workers",
                        file=sys.stderr,
                        flush=True,
                    )
    if any(result is None for result in results):
        raise RuntimeError("parallel truth solve batch returned missing results")
    return tuple(result for result in results if result is not None)


def _strict_positive_integer(value: Any, *, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise ValueError(f"{label} must be an integer")
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{label} must be positive")
    return parsed


def _strict_finite_float(
    value: Any,
    *,
    label: str,
    positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    parsed = float(value)
    if not np.isfinite(parsed) or (positive and parsed <= 0.0):
        qualifier = "positive " if positive else ""
        raise ValueError(f"{label} must be a finite {qualifier}number")
    return parsed


def _require_exact_keys(
    value: Any,
    expected: set[str] | frozenset[str],
    *,
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    if set(value) != set(expected):
        missing = sorted(set(expected) - set(value))
        extra = sorted(set(value) - set(expected))
        raise ValueError(
            f"{label} key mismatch; missing={missing}, extra={extra}"
        )
    return value


def _load_truth_config_snapshot(
    path: Path,
) -> tuple[dict[str, Any], FileSnapshot]:
    snapshot = _read_regular_file(path, label="OOD truth config")
    config = _load_yaml_bytes(snapshot.data, label="OOD truth config")
    _require_exact_keys(
        config,
        {
            "schema",
            "mode",
            "run",
            "data",
            "output_grid",
            "coarse_audit_solver",
            "oracle_solver",
            "projection",
            "evaluation_contract",
            "execution",
        },
        label="OOD truth config",
    )
    mode = config.get("mode")
    expected_schema = {
        PRODUCTION_MODE: TRUTH_CONFIG_SCHEMA,
        DEVELOPMENT_MODE: DEVELOPMENT_TRUTH_CONFIG_SCHEMA,
    }.get(mode)
    if expected_schema is None or config.get("schema") != expected_schema:
        raise ValueError(
            "truth config must use an explicit matching production or "
            "development mode/schema"
        )
    run = _require_exact_keys(
        config["run"],
        {"name", "exploratory_only"},
        label="truth run",
    )
    if not isinstance(run["name"], str) or not run["name"]:
        raise ValueError("truth run name must be nonempty")
    expected_exploratory = mode == DEVELOPMENT_MODE
    if run["exploratory_only"] is not expected_exploratory:
        raise ValueError("truth run exploratory flag does not match its mode")

    data = _require_exact_keys(
        config["data"],
        {"protocol_config", "splits"},
        label="truth data",
    )
    if not isinstance(data["protocol_config"], str) or not data["protocol_config"]:
        raise ValueError("truth data.protocol_config must be nonempty")
    if not isinstance(data["splits"], dict) or not data["splits"]:
        raise ValueError("truth data.splits must be a nonempty mapping")
    split_counts = {
        str(split): _strict_positive_integer(count, label=f"split {split}")
        for split, count in data["splits"].items()
    }

    output_grid = _require_exact_keys(
        config["output_grid"],
        {
            "num_space_points",
            "physical_length",
            "physical_start_time",
            "physical_final_time",
            "num_physical_steps",
        },
        label="truth output_grid",
    )
    output_space = _strict_positive_integer(
        output_grid["num_space_points"],
        label="output_grid.num_space_points",
    )
    output_steps = _strict_positive_integer(
        output_grid["num_physical_steps"],
        label="output_grid.num_physical_steps",
    )
    physical_length = _strict_finite_float(
        output_grid["physical_length"],
        label="output_grid.physical_length",
        positive=True,
    )
    physical_start = _strict_finite_float(
        output_grid["physical_start_time"],
        label="output_grid.physical_start_time",
    )
    physical_final = _strict_finite_float(
        output_grid["physical_final_time"],
        label="output_grid.physical_final_time",
    )
    if physical_final <= physical_start:
        raise ValueError("truth output time interval must be increasing")

    solver_values: dict[str, dict[str, Any]] = {}
    for name in ("coarse_audit_solver", "oracle_solver"):
        solver_config = _require_exact_keys(
            config[name],
            {
                "method",
                "dtype",
                "num_space_points",
                "max_internal_physical_step",
                "cfl_safety",
            },
            label=name,
        )
        if solver_config["method"] != "RK4" or solver_config["dtype"] != "float64":
            raise ValueError(f"{name} must use float64 RK4")
        solver_space = _strict_positive_integer(
            solver_config["num_space_points"],
            label=f"{name}.num_space_points",
        )
        max_step = _strict_finite_float(
            solver_config["max_internal_physical_step"],
            label=f"{name}.max_internal_physical_step",
            positive=True,
        )
        cfl = _strict_finite_float(
            solver_config["cfl_safety"],
            label=f"{name}.cfl_safety",
            positive=True,
        )
        if cfl > 1.0:
            raise ValueError(f"{name}.cfl_safety must not exceed 1")
        solver_values[name] = {
            "num_space_points": solver_space,
            "max_internal_physical_step": max_step,
            "cfl_safety": cfl,
        }

    projection = _require_exact_keys(
        config["projection"],
        {
            "method",
            "coarse_to_output_stride",
            "oracle_to_output_stride",
        },
        label="truth projection",
    )
    if projection["method"] != "aligned_periodic_subsampling":
        raise ValueError("truth projection method must remain aligned subsampling")
    coarse_stride = _strict_positive_integer(
        projection["coarse_to_output_stride"],
        label="projection.coarse_to_output_stride",
    )
    oracle_stride = _strict_positive_integer(
        projection["oracle_to_output_stride"],
        label="projection.oracle_to_output_stride",
    )
    if (
        solver_values["coarse_audit_solver"]["num_space_points"]
        != output_space * coarse_stride
        or solver_values["oracle_solver"]["num_space_points"]
        != output_space * oracle_stride
    ):
        raise ValueError("truth solver grids do not align with output projection")

    evaluation = _require_exact_keys(
        config["evaluation_contract"],
        {"loss", "maximum_truth_solver_loss_error_bound", "refinement_bound"},
        label="truth evaluation_contract",
    )
    if evaluation["loss"] != "terminal_dx_l2_squared":
        raise ValueError("truth evaluation loss contract mismatch")
    maximum_bound = _strict_finite_float(
        evaluation["maximum_truth_solver_loss_error_bound"],
        label="maximum truth solver loss-error bound",
    )
    if maximum_bound != FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND:
        raise ValueError("truth maximum loss-error bound must remain exactly 1e-6")
    refinement = _require_exact_keys(
        evaluation["refinement_bound"],
        {"formula", "aggregation"},
        label="truth refinement_bound",
    )
    if refinement != {
        "formula": (
            "2*candidate_error_norm*truth_difference_norm+"
            "truth_difference_norm_squared"
        ),
        "aggregation": "maximum_over_candidates_and_samples",
    }:
        raise ValueError("truth refinement-bound formula contract mismatch")
    execution = _require_exact_keys(
        config["execution"],
        {
            "artifacts_root",
            "max_workers",
            "worker_thread_limit",
            "start_method",
        },
        label="truth execution",
    )
    if (
        not isinstance(execution["artifacts_root"], str)
        or not execution["artifacts_root"]
    ):
        raise ValueError("truth execution.artifacts_root must be nonempty")
    max_workers = _strict_positive_integer(
        execution["max_workers"],
        label="truth execution.max_workers",
    )
    worker_thread_limit = _strict_positive_integer(
        execution["worker_thread_limit"],
        label="truth execution.worker_thread_limit",
    )
    if execution["start_method"] not in multiprocessing.get_all_start_methods():
        raise ValueError("truth execution.start_method is unavailable")

    if mode == PRODUCTION_MODE:
        if (
            data["protocol_config"] != "configs/burgers_data.yaml"
            or split_counts != PRODUCTION_SPLIT_COUNTS
            or output_space != PRODUCTION_SPACE_COUNT
            or output_steps != PRODUCTION_TIME_COUNT - 1
            or physical_length != 2.0 * np.pi
            or physical_start != 0.0
            or physical_final != 0.2
            or solver_values["coarse_audit_solver"]
            != {
                "num_space_points": 672,
                "max_internal_physical_step": 0.00028571428571428574,
                "cfl_safety": 0.25,
            }
            or solver_values["oracle_solver"]
            != {
                "num_space_points": 1344,
                "max_internal_physical_step": 0.00014285714285714287,
                "cfl_safety": 0.25,
            }
            or coarse_stride != 14
            or oracle_stride != 28
            or max_workers != 20
            or worker_thread_limit != 1
            or execution["start_method"] != "spawn"
        ):
            raise ValueError("production truth config drifted from the frozen contract")
    return config, snapshot


def load_truth_config(path: Path) -> dict[str, Any]:
    """Load and validate the frozen truth-reveal configuration."""

    return _load_truth_config_snapshot(path)[0]


def _protocol_path(config: Mapping[str, Any], config_path: Path) -> Path:
    configured = Path(str(config["data"]["protocol_config"]))
    if configured.is_absolute():
        return _absolute_path(configured)
    repository_candidate = _repository_root() / configured
    if repository_candidate.exists():
        return _absolute_path(repository_candidate)
    return _absolute_path(config_path.parent / configured)


def _load_protocol_snapshot(
    path: Path,
) -> tuple[Any, FileSnapshot]:
    before = _read_regular_file(path, label="Burgers protocol config")
    protocol = load_burgers_protocol(before.path)
    after = _read_regular_file(path, label="Burgers protocol config")
    if (
        before.sha256 != after.sha256
        or before.device != after.device
        or before.inode != after.inode
    ):
        raise RuntimeError("Burgers protocol changed while it was parsed")
    return protocol, before


def _selected_specs(
    protocol: Any,
    split_counts: Mapping[str, Any],
) -> tuple[BurgersInputSpec, ...]:
    selected: list[BurgersInputSpec] = []
    for split, raw_count in split_counts.items():
        count = _strict_positive_integer(raw_count, label=f"split {split}")
        available = protocol.split(str(split))
        if len(available) < count:
            raise ValueError(f"protocol split {split} has fewer than {count} samples")
        selected.extend(available[:count])
    return tuple(selected)


def _canonical_descriptor(spec: BurgersInputSpec) -> dict[str, Any]:
    return json.loads(
        json.dumps(
            spec.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


def _forcing_callable(
    spec: BurgersInputSpec,
    *,
    physical_final_time: float,
) -> Callable[[float, NDArray[np.float64]], NDArray[np.float64]]:
    def evaluate(
        physical_time: float,
        spatial_points: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return spec.forcing(
            np.asarray([physical_time], dtype=np.float64),
            spatial_points,
            physical_final_time=physical_final_time,
        )[0]

    return evaluate


def _dx_l2_norm(values: NDArray[np.float64], *, dx: float) -> float:
    return float(
        np.sqrt(dx * np.sum(np.asarray(values, dtype=np.float64) ** 2))
    )


def recompute_refinement_bounds(
    *,
    candidates: NDArray[Any],
    oracle_projected: NDArray[Any],
    coarse_projected: NDArray[Any],
    physical_length: float,
) -> tuple[NDArray[np.float64], float]:
    """Recompute every sample×candidate terminal loss-error upper bound."""

    candidate_values = np.asarray(candidates, dtype=np.float64)
    oracle = np.asarray(oracle_projected, dtype=np.float64)
    coarse = np.asarray(coarse_projected, dtype=np.float64)
    if (
        candidate_values.ndim != 4
        or oracle.ndim != 3
        or coarse.shape != oracle.shape
        or candidate_values.shape[0] != oracle.shape[0]
        or candidate_values.shape[2:] != oracle.shape[1:]
        or not np.all(np.isfinite(candidate_values))
        or not np.all(np.isfinite(oracle))
        or not np.all(np.isfinite(coarse))
    ):
        raise ValueError("refinement-bound arrays have incompatible finite shapes")
    if not np.isfinite(physical_length) or physical_length <= 0.0:
        raise ValueError("refinement physical length must be finite and positive")
    dx = physical_length / oracle.shape[-1]
    terminal_difference = coarse[:, -1] - oracle[:, -1]
    difference_norm = np.asarray(
        [_dx_l2_norm(row, dx=dx) for row in terminal_difference],
        dtype=np.float64,
    )
    bounds = np.empty(candidate_values.shape[:2], dtype=np.float64)
    for sample_index in range(candidate_values.shape[0]):
        for candidate_index in range(candidate_values.shape[1]):
            candidate_error = _dx_l2_norm(
                candidate_values[sample_index, candidate_index, -1]
                - oracle[sample_index, -1],
                dx=dx,
            )
            delta = difference_norm[sample_index]
            bounds[sample_index, candidate_index] = (
                2.0 * candidate_error * delta + delta**2
            )
    if not np.all(np.isfinite(bounds)) or np.any(bounds < 0.0):
        raise ValueError("recomputed refinement bounds are invalid")
    return bounds, float(np.max(bounds))


def _verify_truth_arrays_by_independent_recomputation(
    truth: Mapping[str, Any],
    *,
    solver: TruthSolver | None = None,
) -> dict[str, Any]:
    """Re-solve every descriptor and exactly match both stored projections.

    The production evaluator always calls this without a solver override.
    The optional argument exists only for small development-unit fixtures; it
    is categorically forbidden for production evidence.
    """

    metadata = truth.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("truth recomputation requires validated metadata")
    mode = metadata.get("mode")
    if mode not in {PRODUCTION_MODE, DEVELOPMENT_MODE}:
        raise ValueError("truth recomputation mode is invalid")
    if mode == PRODUCTION_MODE and solver is not None:
        raise ValueError("production truth recomputation forbids solver override")
    resolved_solver = solve_burgers_truth if solver is None else solver

    code_before = _code_provenance(_repository_root())
    if metadata.get("code") != code_before:
        raise ValueError(
            "truth metadata is not bound to current pre-recomputation code"
        )
    truth_config_record = _require_exact_keys(
        metadata.get("truth_config"),
        {"path", "file_sha256", "canonical_sha256", "value"},
        label="truth recomputation config provenance",
    )
    config, config_snapshot = _load_truth_config_snapshot(
        Path(str(truth_config_record["path"]))
    )
    if (
        config_snapshot.sha256 != truth_config_record["file_sha256"]
        or canonical_sha256(config)
        != truth_config_record["canonical_sha256"]
        or truth_config_record["value"] != config
        or config["mode"] != mode
    ):
        raise ValueError("truth recomputation config provenance mismatch")

    descriptors = truth.get("input_descriptors")
    if not isinstance(descriptors, tuple) or not descriptors:
        raise ValueError("truth recomputation descriptors are invalid")
    specs = tuple(
        BurgersInputSpec(**dict(descriptor)) for descriptor in descriptors
    )
    sample_ids = truth.get("sample_ids")
    if tuple(spec.sample_id for spec in specs) != sample_ids:
        raise ValueError("truth recomputation descriptor order mismatch")

    times = np.asarray(truth.get("physical_times"))
    initial_states = np.asarray(truth.get("initial_states"))
    if (
        times.dtype != np.float64
        or times.ndim != 1
        or initial_states.dtype != np.float64
        or initial_states.ndim != 2
        or initial_states.shape[0] != len(specs)
    ):
        raise ValueError("truth recomputation output-grid arrays are invalid")
    physical_length = float(truth.get("physical_length"))
    output_grid = PeriodicFourierGrid(
        num_points=initial_states.shape[1],
        physical_length=physical_length,
    )
    output_times = TimeGrid.from_physical(times)
    coarse_config = config["coarse_audit_solver"]
    oracle_config = config["oracle_solver"]
    coarse_grid = PeriodicFourierGrid(
        num_points=int(coarse_config["num_space_points"]),
        physical_length=physical_length,
    )
    oracle_grid = PeriodicFourierGrid(
        num_points=int(oracle_config["num_space_points"]),
        physical_length=physical_length,
    )
    coarse_stride = int(config["projection"]["coarse_to_output_stride"])
    oracle_stride = int(config["projection"]["oracle_to_output_stride"])

    execution = config["execution"]
    started = time.perf_counter()
    solve_results = _run_truth_solve_batch(
        specs=specs,
        physical_times=output_times.physical,
        physical_length=physical_length,
        coarse_config=coarse_config,
        oracle_config=oracle_config,
        coarse_stride=coarse_stride,
        oracle_stride=oracle_stride,
        solver=resolved_solver,
        max_workers=int(execution["max_workers"]),
        worker_thread_limit=int(execution["worker_thread_limit"]),
        start_method=str(execution["start_method"]),
        progress_label="truth-recompute",
    )
    runtime_seconds = time.perf_counter() - started
    _validate_nonnegative_runtime(
        runtime_seconds,
        label="independent truth recomputation runtime",
    )
    code_after = _code_provenance(_repository_root())
    if code_after != code_before:
        raise RuntimeError(
            "truth solver/evaluator code changed during independent recomputation"
        )

    if tuple(result[0] for result in solve_results) != tuple(
        spec.sample_id for spec in specs
    ):
        raise RuntimeError("independent truth recomputation changed sample order")
    coarse_array = np.stack([result[1] for result in solve_results], axis=0)
    oracle_array = np.stack([result[2] for result in solve_results], axis=0)
    stored_coarse = np.asarray(
        truth.get("coarse_projected_truth_trajectories")
    )
    stored_oracle = np.asarray(
        truth.get("oracle_projected_truth_trajectories")
    )
    if not np.array_equal(coarse_array, stored_coarse):
        raise ValueError(
            "stored coarse truth differs from independent RK4 recomputation"
        )
    if not np.array_equal(oracle_array, stored_oracle):
        raise ValueError(
            "stored oracle truth differs from independent RK4 recomputation"
        )
    return {
        "required_for_production": mode == PRODUCTION_MODE,
        "performed": True,
        "passed": True,
        "comparison": "exact_array_equal",
        "sample_count": len(specs),
        "coarse_grid_points": coarse_grid.num_points,
        "oracle_grid_points": oracle_grid.num_points,
        "projected_shape": list(oracle_array.shape),
        "code_aggregate_sha256": code_before["aggregate_sha256"],
        "runtime_seconds": runtime_seconds,
    }


def _truth_payload_records(
    payloads: Mapping[str, NDArray[Any]],
) -> dict[str, dict[str, Any]]:
    if set(payloads) != set(TRUTH_PAYLOAD_NAMES):
        raise ValueError("truth payload names do not match the exact schema")
    return {
        name: _array_payload_record(name, payloads[name])
        for name in TRUTH_PAYLOAD_NAMES
    }


def generate_burgers_ood_truth(
    *,
    config_path: Path,
    frozen_selection_path: Path,
    output_path: Path,
    expected_selection_sha256: str,
    authorize_frozen_selection: bool,
    solver: TruthSolver = solve_burgers_truth,
) -> dict[str, Any]:
    """Generate coarse/oracle truth only after explicit frozen-selection authorization."""

    if authorize_frozen_selection is not True:
        raise PermissionError(
            "truth reveal requires explicit frozen-selection authorization"
        )
    expected_digest = _require_sha256(
        expected_selection_sha256,
        label="expected frozen selection SHA-256",
    )
    config_path = _absolute_path(config_path)
    frozen_selection_path = _absolute_path(frozen_selection_path)
    output_path = _absolute_path(output_path)
    sidecar_path = output_path.with_suffix(".json")
    if os.path.lexists(output_path) or os.path.lexists(sidecar_path):
        raise FileExistsError(
            f"refusing to overwrite truth artifact or sidecar: "
            f"{output_path}, {sidecar_path}"
        )
    _assert_no_symlink_components(output_path.parent)

    config, config_snapshot = _load_truth_config_snapshot(config_path)
    (
        selection,
        _selection_manifest,
        selection_sha256,
        prediction_bundle,
        _records,
    ) = _verify_frozen_selection_pretruth(
        frozen_selection_path,
        expected_selection_sha256=expected_digest,
    )
    if config["mode"] != selection["mode"]:
        raise ValueError("truth config mode must match frozen selection mode")

    # These three digests are fixed and validated before the first solver call.
    authorization = {
        "authorized": True,
        "expected_selection_sha256": expected_digest,
        "validated_selection_sha256": selection_sha256,
        "prediction_bundle_sha256": selection["input_prediction_bundle"][
            "sha256"
        ],
        "truth_config_file_sha256": config_snapshot.sha256,
        "truth_config_canonical_sha256": canonical_sha256(config),
    }

    protocol, protocol_snapshot = _load_protocol_snapshot(
        _protocol_path(config, config_path)
    )
    if (
        config["mode"] == PRODUCTION_MODE
        and protocol.config_sha256 != _FROZEN_PROTOCOL_CONFIG_SHA256
    ):
        raise ValueError("production truth protocol is not the frozen protocol")
    specs = _selected_specs(protocol, config["data"]["splits"])
    descriptors = tuple(_canonical_descriptor(spec) for spec in specs)
    sample_ids = tuple(spec.sample_id for spec in specs)
    split_labels = tuple(spec.split for spec in specs)
    if sample_ids != prediction_bundle.sample_ids:
        raise ValueError("truth protocol sample IDs/order differ from Phase 1")
    if descriptors != tuple(
        dict(descriptor) for descriptor in prediction_bundle.input_descriptors
    ):
        raise ValueError("truth protocol descriptors differ from Phase 1")

    output_config = config["output_grid"]
    output_grid = PeriodicFourierGrid(
        num_points=int(output_config["num_space_points"]),
        physical_length=float(output_config["physical_length"]),
    )
    output_times = TimeGrid.uniform(
        physical_start_time=float(output_config["physical_start_time"]),
        physical_final_time=float(output_config["physical_final_time"]),
        num_physical_steps=int(output_config["num_physical_steps"]),
    )
    if (
        not np.array_equal(output_times.physical, prediction_bundle.physical_times)
        or output_grid.physical_length != prediction_bundle.physical_length
        or output_grid.num_points
        != prediction_bundle.candidate_trajectories.shape[-1]
    ):
        raise ValueError("truth output grid differs from frozen prediction grid")

    coarse_config = config["coarse_audit_solver"]
    oracle_config = config["oracle_solver"]
    coarse_stride = int(config["projection"]["coarse_to_output_stride"])
    oracle_stride = int(config["projection"]["oracle_to_output_stride"])

    # Bind the generated truth to the exact solver/evaluator source snapshot
    # present before the first numerical solve, then prove that snapshot stayed
    # unchanged through the last solve.
    code_before = _code_provenance(_repository_root())
    generation_started = time.perf_counter()
    execution = config["execution"]
    solve_results = _run_truth_solve_batch(
        specs=specs,
        physical_times=output_times.physical,
        physical_length=output_grid.physical_length,
        coarse_config=coarse_config,
        oracle_config=oracle_config,
        coarse_stride=coarse_stride,
        oracle_stride=oracle_stride,
        solver=solver,
        max_workers=int(execution["max_workers"]),
        worker_thread_limit=int(execution["worker_thread_limit"]),
        start_method=str(execution["start_method"]),
        progress_label="truth-generation",
    )
    total_seconds = time.perf_counter() - generation_started
    if tuple(result[0] for result in solve_results) != sample_ids:
        raise RuntimeError("truth generation changed the frozen sample order")
    coarse_total = float(sum(result[3] for result in solve_results))
    oracle_total = float(sum(result[4] for result in solve_results))
    per_sample_runtime = [
        {
            "sample_id": result[0],
            "coarse_solver_seconds": result[3],
            "oracle_solver_seconds": result[4],
        }
        for result in solve_results
    ]
    for label, value in (
        ("total truth runtime", total_seconds),
        ("coarse truth runtime", coarse_total),
        ("oracle truth runtime", oracle_total),
    ):
        _validate_nonnegative_runtime(value, label=label)
    code_after = _code_provenance(_repository_root())
    if code_after != code_before:
        raise RuntimeError("truth solver/evaluator code changed during generation")

    coarse_array = np.stack([result[1] for result in solve_results], axis=0)
    oracle_array = np.stack([result[2] for result in solve_results], axis=0)
    output_initial = np.stack(
        [spec.initial_state(output_grid.physical_points) for spec in specs],
        axis=0,
    )
    output_viscosities = np.asarray(
        [spec.viscosity for spec in specs],
        dtype=np.float64,
    )
    output_forcing = np.stack(
        [
            spec.forcing(
                output_times.physical,
                output_grid.physical_points,
                physical_final_time=float(output_times.physical[-1]),
            )
            for spec in specs
        ],
        axis=0,
    )
    comparison_dtype = (
        np.float32 if config["mode"] == PRODUCTION_MODE else np.float64
    )
    if (
        not np.array_equal(
            np.asarray(output_initial, dtype=comparison_dtype),
            np.asarray(prediction_bundle.initial_states, dtype=comparison_dtype),
        )
        or not np.array_equal(
            np.asarray(output_viscosities, dtype=comparison_dtype),
            np.asarray(prediction_bundle.viscosities, dtype=comparison_dtype),
        )
        or not np.array_equal(
            np.asarray(output_forcing, dtype=comparison_dtype),
            np.asarray(
                prediction_bundle.forcing_trajectories,
                dtype=comparison_dtype,
            ),
        )
    ):
        raise ValueError("truth u0/viscosity/forcing differ from Phase 1 inputs")
    descriptor_hashes = tuple(
        canonical_sha256(descriptor) for descriptor in descriptors
    )
    bounds, maximum_bound = recompute_refinement_bounds(
        candidates=prediction_bundle.candidate_trajectories,
        oracle_projected=oracle_array,
        coarse_projected=coarse_array,
        physical_length=output_grid.physical_length,
    )
    if maximum_bound > FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND:
        raise ValueError(
            "Gate B recomputed refinement bound exceeds the frozen 1e-6: "
            f"{maximum_bound}"
        )

    payloads: dict[str, NDArray[Any]] = {
        "sample_ids": np.asarray(sample_ids, dtype=np.str_),
        "split_labels": np.asarray(split_labels, dtype=np.str_),
        "input_descriptors_json": np.asarray(
            [
                json.dumps(
                    descriptor,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                for descriptor in descriptors
            ],
            dtype=np.str_,
        ),
        "input_descriptor_sha256": np.asarray(
            descriptor_hashes,
            dtype=np.str_,
        ),
        "oracle_projected_truth_trajectories": oracle_array,
        "coarse_projected_truth_trajectories": coarse_array,
        "physical_times": np.asarray(output_times.physical, dtype=np.float64),
        "physical_length": np.asarray(
            output_grid.physical_length,
            dtype=np.float64,
        ),
        "initial_states": np.asarray(output_initial, dtype=np.float64),
        "viscosities": output_viscosities,
        "forcing_trajectories": np.asarray(output_forcing, dtype=np.float64),
    }
    solver_contract = {
        "output_grid": dict(output_config),
        "coarse_audit_solver": dict(coarse_config),
        "oracle_solver": dict(oracle_config),
        "projection": dict(config["projection"]),
        "evaluation_contract": dict(config["evaluation_contract"]),
    }
    input_set_contract = {
        "protocol_config_sha256": protocol.config_sha256,
        "sample_ids": list(sample_ids),
        "split_labels": list(split_labels),
        "input_descriptor_sha256": list(descriptor_hashes),
        "initial_states": _array_payload_record(
            "initial_states",
            payloads["initial_states"],
        ),
        "viscosities": _array_payload_record(
            "viscosities",
            payloads["viscosities"],
        ),
        "forcing_trajectories": _array_payload_record(
            "forcing_trajectories",
            payloads["forcing_trajectories"],
        ),
    }
    mode = str(config["mode"])
    metadata: dict[str, Any] = {
        "schema": (
            TRUTH_BUNDLE_SCHEMA
            if mode == PRODUCTION_MODE
            else DEVELOPMENT_TRUTH_BUNDLE_SCHEMA
        ),
        "mode": mode,
        "phase": "truth_reveal_after_frozen_selection",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_evidence_eligible": mode == PRODUCTION_MODE,
        "sample_count": len(specs),
        "sample_split_counts": {
            str(split): int(count)
            for split, count in config["data"]["splits"].items()
        },
        "trajectory_shape": [
            output_times.physical.size,
            output_grid.num_points,
        ],
        "axis_order": ["sample", "time", "space"],
        "truth_config": {
            "path": str(config_snapshot.path),
            "file_sha256": config_snapshot.sha256,
            "canonical_sha256": canonical_sha256(config),
            "value": config,
        },
        "protocol": {
            "path": str(protocol_snapshot.path),
            "file_sha256": protocol_snapshot.sha256,
            "config_sha256": protocol.config_sha256,
            "version": protocol.protocol_version,
        },
        "code": code_before,
        "solver_contract": solver_contract,
        "solver_contract_sha256": canonical_sha256(solver_contract),
        "prediction_bundle": {
            "path": selection["input_prediction_bundle"]["path"],
            "sha256": selection["input_prediction_bundle"]["sha256"],
        },
        "frozen_selection": {
            "path": str(frozen_selection_path),
            "sha256": selection_sha256,
            "selection_fingerprint_sha256": selection[
                "selection_fingerprint_sha256"
            ],
        },
        "reveal_authorization": authorization,
        "input_descriptor_sha256": list(descriptor_hashes),
        "input_set_sha256": canonical_sha256(input_set_contract),
        "refinement": {
            "formula": config["evaluation_contract"]["refinement_bound"][
                "formula"
            ],
            "aggregation": config["evaluation_contract"]["refinement_bound"][
                "aggregation"
            ],
            "generation_recomputed_max": maximum_bound,
            "generation_bound_shape": list(bounds.shape),
            "frozen_maximum": FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND,
        },
        "runtime": {
            "total_seconds": total_seconds,
            "coarse_solver_seconds": coarse_total,
            "oracle_solver_seconds": oracle_total,
            "per_sample": per_sample_runtime,
        },
        "payload_sha256": _truth_payload_records(payloads),
    }
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        metadata_json=np.asarray(
            json.dumps(
                metadata,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        ),
        **payloads,
    )
    sidecar_bytes = (
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    _safe_atomic_write_pair(
        output_path,
        buffer.getvalue(),
        sidecar_path,
        sidecar_bytes,
    )
    truth_snapshot = _read_regular_file(output_path, label="written truth bundle")
    return {
        "status": "completed",
        "bundle_path": output_path,
        "bundle_sha256": truth_snapshot.sha256,
        "sidecar_path": sidecar_path,
        "selection_sha256": selection_sha256,
        "prediction_sha256": selection["input_prediction_bundle"]["sha256"],
        "config_sha256": config_snapshot.sha256,
        "recomputed_maximum_bound": maximum_bound,
        "sample_count": len(specs),
        "production_evidence_eligible": mode == PRODUCTION_MODE,
    }


def _decode_truth_npz(
    snapshot: FileSnapshot,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    try:
        with np.load(io.BytesIO(snapshot.data), allow_pickle=False) as archive:
            names = list(archive.files)
            if len(names) != len(set(names)):
                raise ValueError("truth bundle contains duplicate NPZ member names")
            if set(names) != TRUTH_BUNDLE_KEYS:
                missing = sorted(TRUTH_BUNDLE_KEYS - set(names))
                extra = sorted(set(names) - TRUTH_BUNDLE_KEYS)
                raise ValueError(
                    f"truth bundle key mismatch; missing={missing}, extra={extra}"
                )
            metadata_array = np.asarray(archive["metadata_json"])
            if (
                metadata_array.shape != ()
                or metadata_array.dtype.kind != "U"
                or metadata_array.dtype.hasobject
            ):
                raise ValueError(
                    "truth metadata_json must be one scalar Unicode array"
                )
            metadata = json.loads(
                str(metadata_array.item()),
                object_pairs_hook=lambda pairs: _unique_json_pairs(pairs),
                parse_constant=lambda value: _reject_nonfinite_json(value),
            )
            payloads = {
                name: np.asarray(archive[name]).copy()
                for name in TRUTH_PAYLOAD_NAMES
            }
    except (OSError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot parse truth bundle: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("truth metadata must be a mapping")
    if any(values.dtype.hasobject for values in payloads.values()):
        raise ValueError("truth bundle object arrays are forbidden")
    return metadata, payloads


def _unique_json_pairs(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"JSON contains non-finite constant {value}")


def _string_vector(
    values: NDArray[Any],
    *,
    count: int,
    label: str,
    unique: bool,
) -> tuple[str, ...]:
    array = np.asarray(values)
    if array.dtype.kind != "U" or array.shape != (count,):
        raise ValueError(f"{label} must be a Unicode vector of shape ({count},)")
    result = tuple(str(value) for value in array.tolist())
    if not all(result) or (unique and len(set(result)) != len(result)):
        raise ValueError(f"{label} must contain valid nonempty strings")
    return result


def _validated_split_counts(
    *,
    split_labels: tuple[str, ...],
    raw_split_counts: Any,
    mode: str,
    sample_count: int,
) -> dict[str, int]:
    if not isinstance(raw_split_counts, dict) or not raw_split_counts:
        raise ValueError("truth sample_split_counts must be a nonempty mapping")
    split_counts: dict[str, int] = {}
    for split, count in raw_split_counts.items():
        if not isinstance(split, str) or not split:
            raise ValueError("truth split-count keys must be nonempty strings")
        split_counts[split] = _strict_positive_integer(
            count,
            label=f"truth split count {split}",
        )
    if sum(split_counts.values()) != sample_count:
        raise ValueError("truth split counts do not sum to sample_count")
    observed_split_counts = {split: 0 for split in split_counts}
    for split in split_labels:
        if split not in observed_split_counts:
            raise ValueError("truth split labels contain an unknown split")
        observed_split_counts[split] += 1
    if observed_split_counts != split_counts:
        raise ValueError("truth split labels/counts mismatch metadata")
    if mode == PRODUCTION_MODE:
        expected_labels = tuple(
            split
            for split in PRODUCTION_SPLITS
            for _ in range(PRODUCTION_SPLIT_COUNTS[split])
        )
        if split_labels != expected_labels:
            raise ValueError("production truth split labels/order mismatch")
    return split_counts


def _finite_float64(
    values: NDArray[Any],
    *,
    shape: tuple[int, ...],
    label: str,
) -> NDArray[np.float64]:
    array = np.asarray(values)
    if (
        array.dtype != np.float64
        or array.shape != shape
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(f"{label} must be finite float64 with shape {shape}")
    return array


def load_truth_bundle(path: Path) -> dict[str, Any]:
    """Load the exact truth-only schema from one regular-file byte snapshot."""

    snapshot = _read_regular_file(path, label="truth bundle")
    metadata, payloads = _decode_truth_npz(snapshot)
    if set(metadata) != TRUTH_METADATA_FIELDS:
        missing = sorted(TRUTH_METADATA_FIELDS - set(metadata))
        extra = sorted(set(metadata) - TRUTH_METADATA_FIELDS)
        raise ValueError(
            f"truth metadata key mismatch; missing={missing}, extra={extra}"
        )
    mode = metadata.get("mode")
    expected_schema = {
        PRODUCTION_MODE: TRUTH_BUNDLE_SCHEMA,
        DEVELOPMENT_MODE: DEVELOPMENT_TRUTH_BUNDLE_SCHEMA,
    }.get(mode)
    if expected_schema is None or metadata.get("schema") != expected_schema:
        raise ValueError("truth bundle mode/schema mismatch")
    if (
        metadata.get("phase") != "truth_reveal_after_frozen_selection"
        or metadata.get("production_evidence_eligible")
        is not (mode == PRODUCTION_MODE)
    ):
        raise ValueError("truth bundle phase/evidence mode mismatch")
    sidecar_snapshot = _read_regular_file(
        snapshot.path.with_suffix(".json"),
        label="truth metadata sidecar",
    )
    if _load_json_bytes(
        sidecar_snapshot.data,
        label="truth metadata sidecar",
    ) != metadata:
        raise ValueError("truth metadata sidecar mismatch")
    if metadata.get("payload_sha256") != _truth_payload_records(payloads):
        raise ValueError("truth payload hash mismatch")

    sample_count = _strict_positive_integer(
        metadata.get("sample_count"),
        label="truth sample_count",
    )
    trajectory_shape = metadata.get("trajectory_shape")
    if (
        not isinstance(trajectory_shape, list)
        or len(trajectory_shape) != 2
    ):
        raise ValueError("truth trajectory_shape metadata is invalid")
    time_count = _strict_positive_integer(
        trajectory_shape[0],
        label="truth time_count",
    )
    space_count = _strict_positive_integer(
        trajectory_shape[1],
        label="truth space_count",
    )
    if metadata.get("axis_order") != ["sample", "time", "space"]:
        raise ValueError("truth axis order mismatch")
    if mode == PRODUCTION_MODE and (
        sample_count != PRODUCTION_SAMPLE_COUNT
        or time_count != PRODUCTION_TIME_COUNT
        or space_count != PRODUCTION_SPACE_COUNT
        or metadata.get("sample_split_counts") != PRODUCTION_SPLIT_COUNTS
    ):
        raise ValueError("production truth dimensions/splits are not frozen")
    sample_ids = _string_vector(
        payloads["sample_ids"],
        count=sample_count,
        label="truth sample_ids",
        unique=True,
    )
    split_labels = _string_vector(
        payloads["split_labels"],
        count=sample_count,
        label="truth split_labels",
        unique=False,
    )
    _validated_split_counts(
        split_labels=split_labels,
        raw_split_counts=metadata.get("sample_split_counts"),
        mode=str(mode),
        sample_count=sample_count,
    )
    descriptor_json = _string_vector(
        payloads["input_descriptors_json"],
        count=sample_count,
        label="truth input_descriptors_json",
        unique=False,
    )
    descriptor_hashes = _string_vector(
        payloads["input_descriptor_sha256"],
        count=sample_count,
        label="truth input_descriptor_sha256",
        unique=True,
    )
    descriptors: list[dict[str, Any]] = []
    for index, (rendered, expected_hash) in enumerate(
        zip(descriptor_json, descriptor_hashes, strict=True)
    ):
        descriptor = json.loads(
            rendered,
            object_pairs_hook=lambda pairs: _unique_json_pairs(pairs),
            parse_constant=lambda value: _reject_nonfinite_json(value),
        )
        if not isinstance(descriptor, dict) or set(descriptor) != _DESCRIPTOR_FIELDS:
            raise ValueError(f"truth descriptor {index} schema mismatch")
        if descriptor.get("sample_id") != sample_ids[index]:
            raise ValueError(f"truth descriptor {index} sample ID mismatch")
        if descriptor.get("split") != split_labels[index]:
            raise ValueError(f"truth descriptor {index} split mismatch")
        BurgersInputSpec(**descriptor)
        if canonical_sha256(descriptor) != expected_hash:
            raise ValueError(f"truth descriptor {index} SHA-256 mismatch")
        descriptors.append(descriptor)
    if metadata.get("input_descriptor_sha256") != list(descriptor_hashes):
        raise ValueError("truth descriptor hashes differ from metadata")

    oracle = _finite_float64(
        payloads["oracle_projected_truth_trajectories"],
        shape=(sample_count, time_count, space_count),
        label="oracle projected truth",
    )
    coarse = _finite_float64(
        payloads["coarse_projected_truth_trajectories"],
        shape=(sample_count, time_count, space_count),
        label="coarse projected truth",
    )
    times = _finite_float64(
        payloads["physical_times"],
        shape=(time_count,),
        label="truth physical_times",
    )
    if time_count < 2 or np.any(np.diff(times) <= 0.0):
        raise ValueError("truth physical_times must be strictly increasing")
    length_array = _finite_float64(
        payloads["physical_length"],
        shape=(),
        label="truth physical_length",
    )
    physical_length = float(length_array)
    if physical_length <= 0.0:
        raise ValueError("truth physical_length must be positive")
    initial_states = _finite_float64(
        payloads["initial_states"],
        shape=(sample_count, space_count),
        label="truth initial_states",
    )
    viscosities = _finite_float64(
        payloads["viscosities"],
        shape=(sample_count,),
        label="truth viscosities",
    )
    if np.any(viscosities <= 0.0):
        raise ValueError("truth viscosities must be strictly positive")
    forcing = _finite_float64(
        payloads["forcing_trajectories"],
        shape=(sample_count, time_count, space_count),
        label="truth forcing_trajectories",
    )
    if (
        not np.array_equal(oracle[:, 0], initial_states)
        or not np.array_equal(coarse[:, 0], initial_states)
    ):
        raise ValueError("truth trajectories must start from the bound initial state")

    truth_config_record = _require_exact_keys(
        metadata["truth_config"],
        {"path", "file_sha256", "canonical_sha256", "value"},
        label="truth config provenance",
    )
    truth_config, truth_config_snapshot = _load_truth_config_snapshot(
        Path(str(truth_config_record["path"]))
    )
    if (
        truth_config_snapshot.sha256 != truth_config_record["file_sha256"]
        or canonical_sha256(truth_config)
        != truth_config_record["canonical_sha256"]
        or truth_config_record["value"] != truth_config
        or truth_config["mode"] != mode
    ):
        raise ValueError("truth config provenance mismatch")
    protocol_record = _require_exact_keys(
        metadata["protocol"],
        {"path", "file_sha256", "config_sha256", "version"},
        label="truth protocol provenance",
    )
    protocol, protocol_snapshot = _load_protocol_snapshot(
        Path(str(protocol_record["path"]))
    )
    if (
        protocol_snapshot.sha256 != protocol_record["file_sha256"]
        or protocol.config_sha256 != protocol_record["config_sha256"]
        or protocol.protocol_version != protocol_record["version"]
    ):
        raise ValueError("truth protocol provenance mismatch")
    specs = _selected_specs(protocol, truth_config["data"]["splits"])
    if tuple(_canonical_descriptor(spec) for spec in specs) != tuple(descriptors):
        raise ValueError("truth descriptors do not match protocol provenance")
    output_grid = PeriodicFourierGrid(
        num_points=space_count,
        physical_length=physical_length,
    )
    expected_initial = np.stack(
        [spec.initial_state(output_grid.physical_points) for spec in specs],
        axis=0,
    )
    expected_viscosities = np.asarray(
        [spec.viscosity for spec in specs],
        dtype=np.float64,
    )
    expected_forcing = np.stack(
        [
            spec.forcing(
                times,
                output_grid.physical_points,
                physical_final_time=float(times[-1]),
            )
            for spec in specs
        ],
        axis=0,
    )
    if (
        not np.array_equal(initial_states, expected_initial)
        or not np.array_equal(viscosities, expected_viscosities)
        or not np.array_equal(forcing, expected_forcing)
    ):
        raise ValueError("truth u0/viscosity/forcing do not match descriptors")
    input_set_contract = {
        "protocol_config_sha256": protocol.config_sha256,
        "sample_ids": list(sample_ids),
        "split_labels": list(split_labels),
        "input_descriptor_sha256": list(descriptor_hashes),
        "initial_states": _array_payload_record("initial_states", initial_states),
        "viscosities": _array_payload_record("viscosities", viscosities),
        "forcing_trajectories": _array_payload_record(
            "forcing_trajectories",
            forcing,
        ),
    }
    if metadata.get("input_set_sha256") != canonical_sha256(input_set_contract):
        raise ValueError("truth input-set SHA-256 mismatch")

    for record_name in (
        "prediction_bundle",
        "frozen_selection",
        "reveal_authorization",
    ):
        if not isinstance(metadata.get(record_name), dict):
            raise ValueError(f"truth {record_name} provenance must be a mapping")
    prediction_record = _require_exact_keys(
        metadata["prediction_bundle"],
        {"path", "sha256"},
        label="truth prediction provenance",
    )
    selection_record = _require_exact_keys(
        metadata["frozen_selection"],
        {"path", "sha256", "selection_fingerprint_sha256"},
        label="truth selection provenance",
    )
    authorization = _require_exact_keys(
        metadata["reveal_authorization"],
        {
            "authorized",
            "expected_selection_sha256",
            "validated_selection_sha256",
            "prediction_bundle_sha256",
            "truth_config_file_sha256",
            "truth_config_canonical_sha256",
        },
        label="truth reveal authorization",
    )
    if authorization["authorized"] is not True:
        raise ValueError("truth reveal was not explicitly authorized")
    for label, value in (
        ("prediction bundle SHA-256", prediction_record["sha256"]),
        ("selection SHA-256", selection_record["sha256"]),
        (
            "selection fingerprint SHA-256",
            selection_record["selection_fingerprint_sha256"],
        ),
        (
            "authorization expected selection SHA-256",
            authorization["expected_selection_sha256"],
        ),
        (
            "authorization validated selection SHA-256",
            authorization["validated_selection_sha256"],
        ),
        (
            "authorization prediction SHA-256",
            authorization["prediction_bundle_sha256"],
        ),
        (
            "authorization config SHA-256",
            authorization["truth_config_file_sha256"],
        ),
        (
            "authorization canonical config SHA-256",
            authorization["truth_config_canonical_sha256"],
        ),
    ):
        _require_sha256(value, label=label)
    if (
        authorization["expected_selection_sha256"] != selection_record["sha256"]
        or authorization["validated_selection_sha256"]
        != selection_record["sha256"]
        or authorization["prediction_bundle_sha256"]
        != prediction_record["sha256"]
        or authorization["truth_config_file_sha256"]
        != truth_config_snapshot.sha256
        or authorization["truth_config_canonical_sha256"]
        != canonical_sha256(truth_config)
    ):
        raise ValueError("truth reveal authorization digest mismatch")
    solver_contract = _require_exact_keys(
        metadata["solver_contract"],
        {
            "output_grid",
            "coarse_audit_solver",
            "oracle_solver",
            "projection",
            "evaluation_contract",
        },
        label="truth solver contract",
    )
    expected_solver_contract = {
        "output_grid": dict(truth_config["output_grid"]),
        "coarse_audit_solver": dict(truth_config["coarse_audit_solver"]),
        "oracle_solver": dict(truth_config["oracle_solver"]),
        "projection": dict(truth_config["projection"]),
        "evaluation_contract": dict(truth_config["evaluation_contract"]),
    }
    if (
        solver_contract != expected_solver_contract
        or metadata.get("solver_contract_sha256")
        != canonical_sha256(solver_contract)
    ):
        raise ValueError("truth solver contract provenance mismatch")
    code = metadata.get("code")
    if not isinstance(code, dict) or code != _code_provenance(_repository_root()):
        raise ValueError("truth code provenance mismatch")
    refinement = _require_exact_keys(
        metadata["refinement"],
        {
            "formula",
            "aggregation",
            "generation_recomputed_max",
            "generation_bound_shape",
            "frozen_maximum",
        },
        label="truth refinement metadata",
    )
    _validate_nonnegative_runtime(
        refinement["generation_recomputed_max"],
        label="generation recomputed refinement bound",
    )
    if (
        refinement["formula"]
        != truth_config["evaluation_contract"]["refinement_bound"]["formula"]
        or refinement["aggregation"]
        != truth_config["evaluation_contract"]["refinement_bound"]["aggregation"]
        or refinement["frozen_maximum"]
        != FROZEN_TRUTH_SOLVER_LOSS_ERROR_BOUND
    ):
        raise ValueError("truth refinement metadata contract mismatch")
    runtime = _require_exact_keys(
        metadata["runtime"],
        {
            "total_seconds",
            "coarse_solver_seconds",
            "oracle_solver_seconds",
            "per_sample",
        },
        label="truth runtime",
    )
    for name in (
        "total_seconds",
        "coarse_solver_seconds",
        "oracle_solver_seconds",
    ):
        _validate_nonnegative_runtime(runtime[name], label=f"truth runtime {name}")
    per_sample = runtime["per_sample"]
    if not isinstance(per_sample, list) or len(per_sample) != sample_count:
        raise ValueError("truth per-sample runtime count mismatch")
    for sample_id, record in zip(sample_ids, per_sample, strict=True):
        record = _require_exact_keys(
            record,
            {
                "sample_id",
                "coarse_solver_seconds",
                "oracle_solver_seconds",
            },
            label="truth per-sample runtime",
        )
        if record["sample_id"] != sample_id:
            raise ValueError("truth per-sample runtime ID mismatch")
        _validate_nonnegative_runtime(
            record["coarse_solver_seconds"],
            label=f"{sample_id} coarse runtime",
        )
        _validate_nonnegative_runtime(
            record["oracle_solver_seconds"],
            label=f"{sample_id} oracle runtime",
        )
    return {
        "path": snapshot.path,
        "sha256": snapshot.sha256,
        "metadata": metadata,
        "sample_ids": sample_ids,
        "split_labels": split_labels,
        "input_descriptors": tuple(descriptors),
        "input_descriptor_sha256": descriptor_hashes,
        "oracle_projected_truth_trajectories": oracle,
        "coarse_projected_truth_trajectories": coarse,
        "physical_times": times,
        "physical_length": physical_length,
        "initial_states": initial_states,
        "viscosities": viscosities,
        "forcing_trajectories": forcing,
    }


__all__ = [
    "DEVELOPMENT_TRUTH_CONFIG_SCHEMA",
    "TRUTH_CONFIG_SCHEMA",
    "TRUTH_PAYLOAD_NAMES",
    "generate_burgers_ood_truth",
    "load_truth_bundle",
    "load_truth_config",
    "recompute_refinement_bounds",
]
