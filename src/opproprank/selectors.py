"""Truth-free candidate-trajectory selectors for the Burgers smoke pipeline.

The public bundle contract is intentionally small and NumPy-only. Candidate
predictions have shape ``(sample, candidate, time, space)`` after loading.
Selection never accepts a bundle containing truth trajectories; truth is
handled only by :func:`evaluate_selection_records` after selections are
frozen.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    dealiased_product,
    fourier_derivative,
    solve_linearized_correction,
)
from opproprank.geometry import ComparisonSubspace, comparison_subspace


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

SELECTOR_METHODS = ("full_residual", "csp_full", "csp_proj", "csr_p")
DISCRETE_RESIDUAL_CONTRACT = (
    "initial_condition_plus_all_backward_euler_pde_blocks"
)
FULL_RESIDUAL_PRODUCT_NORM = "dx_l2_ic_plus_dt_dx_l2_pde"
NORMALIZED_REGRET_EPSILON = 1.0e-12
NORMALIZED_REGRET_DENOMINATOR_POLICY = (
    "median_candidate_loss_minus_oracle_loss_plus_frozen_epsilon"
)
TRUTH_LOSS_TIE_TOLERANCE_POLICY = (
    "max(10*truth_solver_loss_error_bound,"
    "1e-3*median_candidate_loss)"
)
SELECTOR_SCORE_TIE_TOLERANCE = 1.0e-12
PAIRWISE_ACCURACY_TIE_POLICY = (
    "exclude_truth_loss_ties;selector_score_ties_receive_half_credit;"
    "null_when_no_truth_strict_pairs"
)


class TruthLeakageError(RuntimeError):
    """Raised when truth is exposed to a truth-free selection entry point."""


def _as_finite_array(value: ArrayLike, *, name: str, ndim: int) -> FloatArray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real-valued")
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _canonical_sha256(value: Any) -> str:
    rendered = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _array_sha256(value: ArrayLike) -> str:
    """Hash an array's dtype, shape, and contiguous payload bytes."""

    array = np.asarray(value)
    if array.dtype.hasobject:
        raise ValueError("object arrays cannot be hashed as selector payloads")
    contiguous = np.ascontiguousarray(array)
    header = json.dumps(
        {
            "dtype": contiguous.dtype.str,
            "shape": list(contiguous.shape),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(b"\0")
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class PredictionBundle:
    """Validated prediction bundle shared by synthetic and model smoke runs."""

    sample_ids: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    candidate_trajectories: FloatArray
    physical_times: FloatArray
    physical_length: float
    initial_states: FloatArray
    viscosities: FloatArray
    input_descriptors: tuple[Mapping[str, Any], ...]
    forcing_trajectories: FloatArray | None = None
    truth_trajectories: FloatArray | None = None
    physical_times_source: str = "in_memory_explicit"
    physical_length_source: str = "in_memory_explicit"

    def __post_init__(self) -> None:
        candidates = _as_finite_array(
            self.candidate_trajectories,
            name="candidate_trajectories",
            ndim=4,
        )
        sample_count, candidate_count, time_count, space_count = candidates.shape
        if min(sample_count, candidate_count, time_count, space_count) < 1:
            raise ValueError("candidate_trajectories dimensions must be nonempty")
        if len(self.sample_ids) != sample_count or not all(self.sample_ids):
            raise ValueError("sample_ids must match the sample dimension")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("sample_ids must be unique")
        if len(self.candidate_ids) != candidate_count or not all(self.candidate_ids):
            raise ValueError("candidate_ids must match the candidate dimension")
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("candidate_ids must be unique")

        physical_times = _as_finite_array(
            self.physical_times,
            name="physical_times",
            ndim=1,
        )
        if physical_times.shape != (time_count,):
            raise ValueError("physical_times must match the trajectory time dimension")
        if time_count < 2 or np.any(np.diff(physical_times) <= 0.0):
            raise ValueError("physical_times must be strictly increasing")
        if not np.isfinite(self.physical_length) or self.physical_length <= 0.0:
            raise ValueError("physical_length must be finite and positive")
        if not self.physical_times_source or not self.physical_length_source:
            raise ValueError("physical contract sources must be nonempty")

        initial_states = _as_finite_array(
            self.initial_states,
            name="initial_states",
            ndim=2,
        )
        if initial_states.shape != (sample_count, space_count):
            raise ValueError("initial_states must have shape (sample, space)")
        viscosities = _as_finite_array(
            self.viscosities,
            name="viscosities",
            ndim=1,
        )
        if viscosities.shape != (sample_count,) or np.any(viscosities < 0.0):
            raise ValueError(
                "viscosities must be nonnegative with one entry per sample"
            )
        if len(self.input_descriptors) != sample_count or not all(
            isinstance(descriptor, Mapping) for descriptor in self.input_descriptors
        ):
            raise ValueError(
                "input_descriptors must contain one mapping per sample"
            )

        forcing = None
        if self.forcing_trajectories is not None:
            forcing = _as_finite_array(
                self.forcing_trajectories,
                name="forcing_trajectories",
                ndim=3,
            )
            if forcing.shape != (sample_count, time_count, space_count):
                raise ValueError(
                    "forcing_trajectories must have shape (sample, time, space)"
                )
        truth = None
        if self.truth_trajectories is not None:
            truth = _as_finite_array(
                self.truth_trajectories,
                name="truth_trajectories",
                ndim=3,
            )
            if truth.shape != (sample_count, time_count, space_count):
                raise ValueError(
                    "truth_trajectories must have shape (sample, time, space)"
                )

        object.__setattr__(self, "candidate_trajectories", candidates.copy())
        object.__setattr__(self, "physical_times", physical_times.copy())
        object.__setattr__(self, "initial_states", initial_states.copy())
        object.__setattr__(self, "viscosities", viscosities.copy())
        object.__setattr__(
            self,
            "input_descriptors",
            tuple(dict(descriptor) for descriptor in self.input_descriptors),
        )
        object.__setattr__(
            self,
            "forcing_trajectories",
            None if forcing is None else forcing.copy(),
        )
        object.__setattr__(
            self,
            "truth_trajectories",
            None if truth is None else truth.copy(),
        )

    @property
    def sample_count(self) -> int:
        return self.candidate_trajectories.shape[0]

    @property
    def candidate_count(self) -> int:
        return self.candidate_trajectories.shape[1]

    def selection_view(self) -> "PredictionBundle":
        """Return a bundle that cannot expose truth to a selector."""

        return replace(self, truth_trajectories=None)

    def first_samples(self, count: int) -> "PredictionBundle":
        """Return a deterministic prefix for an explicitly labeled smoke subset."""

        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or not 1 <= count <= self.sample_count
        ):
            raise ValueError(f"count must lie in [1, {self.sample_count}]")
        stop = int(count)
        return PredictionBundle(
            sample_ids=self.sample_ids[:stop],
            candidate_ids=self.candidate_ids,
            candidate_trajectories=self.candidate_trajectories[:stop],
            physical_times=self.physical_times,
            physical_length=self.physical_length,
            initial_states=self.initial_states[:stop],
            viscosities=self.viscosities[:stop],
            input_descriptors=self.input_descriptors[:stop],
            forcing_trajectories=(
                None
                if self.forcing_trajectories is None
                else self.forcing_trajectories[:stop]
            ),
            truth_trajectories=(
                None
                if self.truth_trajectories is None
                else self.truth_trajectories[:stop]
            ),
            physical_times_source=self.physical_times_source,
            physical_length_source=self.physical_length_source,
        )


@dataclass(frozen=True)
class SelectionRecord:
    """One auditable selector result for one deployment input."""

    sample_id: str
    method: str
    selected_index: int
    selected_candidate_id: str
    scores: FloatArray
    ordering: IntArray
    runtime_seconds: float
    linearized_correction_solves: int
    time_step_linear_solves: int
    linear_iterations: int
    reference_policy: str
    comparison_rank: int | None
    residual_includes_initial_condition: bool
    discrete_residual_contract: str
    residual_norm_contract: str | None
    maximum_relative_linear_residual: float | None
    post_correction_nonlinear_defect_scores: FloatArray | None
    post_correction_nonlinear_defect_scope: str | None
    post_correction_nonlinear_defect_norm_contract: str | None
    post_correction_nonlinear_defect_runtime_seconds: float | None
    sample_id_sha256: str
    input_descriptor_sha256: str
    candidate_pool_sha256: str
    physical_contract_sha256: str
    sample_input_sha256: str
    selection_problem_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "method": self.method,
            "selected_index": self.selected_index,
            "selected_candidate_id": self.selected_candidate_id,
            "scores": self.scores.tolist(),
            "ordering": self.ordering.tolist(),
            "runtime_seconds": self.runtime_seconds,
            "linearized_correction_solves": self.linearized_correction_solves,
            "time_step_linear_solves": self.time_step_linear_solves,
            "linear_iterations": self.linear_iterations,
            "reference_policy": self.reference_policy,
            "comparison_rank": self.comparison_rank,
            "residual_includes_initial_condition": (
                self.residual_includes_initial_condition
            ),
            "discrete_residual_contract": self.discrete_residual_contract,
            "residual_norm_contract": self.residual_norm_contract,
            "maximum_relative_linear_residual": (
                self.maximum_relative_linear_residual
            ),
            "post_correction_nonlinear_defect_scores": (
                None
                if self.post_correction_nonlinear_defect_scores is None
                else self.post_correction_nonlinear_defect_scores.tolist()
            ),
            "post_correction_nonlinear_defect_scope": (
                self.post_correction_nonlinear_defect_scope
            ),
            "post_correction_nonlinear_defect_norm_contract": (
                self.post_correction_nonlinear_defect_norm_contract
            ),
            "post_correction_nonlinear_defect_runtime_seconds": (
                self.post_correction_nonlinear_defect_runtime_seconds
            ),
            "sample_id_sha256": self.sample_id_sha256,
            "input_descriptor_sha256": self.input_descriptor_sha256,
            "candidate_pool_sha256": self.candidate_pool_sha256,
            "physical_contract_sha256": self.physical_contract_sha256,
            "sample_input_sha256": self.sample_input_sha256,
            "selection_problem_sha256": self.selection_problem_sha256,
        }


@dataclass(frozen=True)
class _SampleProblem:
    sample_id: str
    candidate_ids: tuple[str, ...]
    trajectories: FloatArray
    initial_state: FloatArray
    viscosity: float
    forcing: FloatArray | None
    time_grid: TimeGrid
    grid: PeriodicFourierGrid
    descriptor_sha256: str


def _string_tuple(array: NDArray[Any], *, name: str) -> tuple[str, ...]:
    values = np.asarray(array)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return tuple(str(value) for value in values.tolist())


def _pick_npz_array(
    archive: Mapping[str, NDArray[Any]],
    names: Sequence[str],
    *,
    required: bool,
) -> NDArray[Any] | None:
    present = [name for name in names if name in archive]
    if len(present) > 1:
        raise ValueError(f"bundle contains multiple aliases for {names[0]}")
    if not present:
        if required:
            raise ValueError(f"bundle is missing required array {names[0]}")
        return None
    return np.asarray(archive[present[0]])


def _load_prediction_bundle_impl(
    path: Path,
    *,
    truth_mode: str,
    physical_length: float | None = None,
    physical_start_time: float = 0.0,
    physical_final_time: float | None = None,
) -> PredictionBundle:
    if truth_mode not in {"reject", "exclude", "include"}:
        raise ValueError(f"unknown truth loading mode {truth_mode!r}")

    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        truth_keys = sorted(key for key in keys if "truth" in key.lower())
        if truth_keys and truth_mode == "reject":
            raise TruthLeakageError(
                "truth arrays are forbidden during selection; load with "
                "allow_truth_for_evaluation=True only for final evaluation"
            )
        sample_ids_raw = _pick_npz_array(
            archive, ("sample_ids",), required=True
        )
        trajectories_raw = _pick_npz_array(
            archive,
            (
                "candidate_trajectories",
                "predictions",
                "predicted_trajectories",
            ),
            required=True,
        )
        times_raw = _pick_npz_array(
            archive, ("physical_times", "t_normalized"), required=True
        )
        initial_raw = _pick_npz_array(
            archive,
            ("initial_states", "initial_state", "input_initial_state"),
            required=True,
        )
        viscosities_raw = _pick_npz_array(
            archive,
            ("viscosities", "viscosity", "input_viscosity"),
            required=True,
        )
        descriptors_raw = _pick_npz_array(
            archive, ("input_descriptors_json",), required=True
        )
        physical_length_raw = _pick_npz_array(
            archive, ("physical_length",), required=False
        )
        candidate_ids_raw = _pick_npz_array(
            archive, ("candidate_ids",), required=False
        )
        checkpoint_epochs_raw = _pick_npz_array(
            archive, ("checkpoint_epochs",), required=False
        )
        forcing_raw = _pick_npz_array(
            archive,
            ("forcing_trajectories", "forcing", "input_forcing"),
            required=False,
        )
        truth_raw = (
            _pick_npz_array(
                archive,
                (
                    "truth_trajectories",
                    "truth",
                    "id_truth_trajectory",
                ),
                required=False,
            )
            if truth_mode == "include"
            else None
        )

        trajectories = np.asarray(trajectories_raw, dtype=np.float64)
        r010_layout = "predicted_trajectories" in keys
        sample_ids_array = np.asarray(sample_ids_raw).reshape(-1)
        if r010_layout:
            if (
                trajectories.ndim != 4
                or trajectories.shape[1] != sample_ids_array.size
            ):
                raise ValueError(
                    "R010 predicted_trajectories must have shape "
                    "(candidate,sample,time,space)"
                )
            trajectories = np.transpose(trajectories, (1, 0, 2, 3))
        if trajectories.ndim == 3:
            trajectories = trajectories[None, ...]
        if trajectories.ndim != 4:
            raise ValueError(
                "candidate_trajectories must have shape (N,T,X) or (S,N,T,X)"
            )
        sample_count, candidate_count, _, _ = trajectories.shape
        initial_states = np.asarray(initial_raw, dtype=np.float64)
        if initial_states.ndim == 1:
            initial_states = initial_states[None, :]
        viscosities = np.asarray(viscosities_raw, dtype=np.float64)
        if viscosities.ndim == 0:
            viscosities = viscosities.reshape(1)
        forcing = None if forcing_raw is None else np.asarray(forcing_raw)
        if forcing is not None and forcing.ndim == 2:
            forcing = forcing[None, ...]
        truth = None if truth_raw is None else np.asarray(truth_raw)
        if truth is not None and truth.ndim == 2:
            truth = truth[None, ...]

        descriptors: list[Mapping[str, Any]] = []
        descriptors_values = np.asarray(descriptors_raw)
        if descriptors_values.ndim == 0:
            parsed_payload = json.loads(str(descriptors_values.item()))
            if isinstance(parsed_payload, list):
                descriptor_payloads = parsed_payload
            else:
                descriptor_payloads = [parsed_payload]
        else:
            descriptor_payloads = [
                json.loads(str(value))
                for value in descriptors_values.reshape(-1).tolist()
            ]
        if len(descriptor_payloads) != sample_count or not all(
            isinstance(parsed, dict) for parsed in descriptor_payloads
        ):
            raise ValueError(
                "input_descriptors_json must decode to one mapping per sample"
            )
        descriptors.extend(descriptor_payloads)

        sample_ids = _string_tuple(
            sample_ids_array,
            name="sample_ids",
        )
        if candidate_ids_raw is None:
            if checkpoint_epochs_raw is None:
                candidate_ids = tuple(
                    f"candidate-{index:05d}" for index in range(candidate_count)
                )
            else:
                epochs = np.asarray(checkpoint_epochs_raw)
                if epochs.shape != (candidate_count,):
                    raise ValueError(
                        "checkpoint_epochs must match the candidate dimension"
                    )
                candidate_ids = tuple(
                    f"checkpoint-epoch-{int(epoch):06d}" for epoch in epochs
                )
        else:
            candidate_ids = _string_tuple(
                np.asarray(candidate_ids_raw).reshape(-1),
                name="candidate_ids",
            )
        if physical_length_raw is None:
            if physical_length is None:
                raise ValueError(
                    "normalized-grid bundle requires physical_length from "
                    "the frozen runtime contract"
                )
            resolved_physical_length = float(physical_length)
            physical_length_source = "configured_fallback"
        else:
            physical_length_array = np.asarray(
                physical_length_raw, dtype=np.float64
            )
            if physical_length_array.size != 1:
                raise ValueError("physical_length must be scalar")
            resolved_physical_length = float(
                physical_length_array.reshape(-1)[0]
            )
            physical_length_source = "bundle_physical_length"

        raw_times = np.asarray(times_raw, dtype=np.float64)
        if "t_normalized" in keys:
            if physical_final_time is None:
                raise ValueError(
                    "normalized-grid bundle requires physical_final_time from "
                    "the frozen runtime contract"
                )
            if (
                raw_times.ndim != 1
                or raw_times.size != trajectories.shape[2]
                or not np.all(np.isfinite(raw_times))
                or not np.isclose(raw_times[0], 0.0, atol=1e-6)
                or not np.isclose(raw_times[-1], 1.0, atol=1e-6)
            ):
                raise ValueError("t_normalized must be a finite grid from 0 to 1")
            resolved_times = float(physical_start_time) + raw_times * (
                float(physical_final_time) - float(physical_start_time)
            )
            physical_times_source = "configured_fallback_from_normalized_time"
        else:
            resolved_times = raw_times
            physical_times_source = "bundle_physical_times"
        if "x_normalized" in keys:
            normalized_x = np.asarray(archive["x_normalized"], dtype=np.float64)
            expected_x = np.arange(trajectories.shape[3]) / trajectories.shape[3]
            if normalized_x.shape != expected_x.shape or not np.allclose(
                normalized_x,
                expected_x,
                rtol=0.0,
                atol=2e-6,
            ):
                raise ValueError(
                    "x_normalized must be the periodic endpoint-free unit grid"
                )

    return PredictionBundle(
        sample_ids=sample_ids,
        candidate_ids=candidate_ids,
        candidate_trajectories=trajectories,
        physical_times=resolved_times,
        physical_length=resolved_physical_length,
        initial_states=initial_states,
        viscosities=viscosities,
        input_descriptors=tuple(descriptors),
        forcing_trajectories=forcing,
        truth_trajectories=truth,
        physical_times_source=physical_times_source,
        physical_length_source=physical_length_source,
    )


def load_prediction_bundle(
    path: Path,
    *,
    allow_truth_for_evaluation: bool = False,
    physical_length: float | None = None,
    physical_start_time: float = 0.0,
    physical_final_time: float | None = None,
) -> PredictionBundle:
    """Load a non-pickle NPZ prediction bundle.

    In addition to the native schema, this directly accepts the R010 schema:
    ``predicted_trajectories`` in ``(candidate,sample,time,space)`` order,
    ``checkpoint_epochs``, scalar JSON-list descriptors, ``input_*`` arrays,
    normalized grids, and ``id_truth_trajectory``. R010 normalized grids
    require an explicit physical length and final time from the frozen runtime
    contract. Truth-like arrays are rejected by default.
    """

    return _load_prediction_bundle_impl(
        path,
        truth_mode="include" if allow_truth_for_evaluation else "reject",
        physical_length=physical_length,
        physical_start_time=physical_start_time,
        physical_final_time=physical_final_time,
    )


def load_selection_bundle(
    path: Path,
    *,
    physical_length: float | None = None,
    physical_start_time: float = 0.0,
    physical_final_time: float | None = None,
) -> PredictionBundle:
    """Load selector inputs without reading a truth-array payload.

    Truth keys may coexist in a self-contained evaluation NPZ. This entry
    point deliberately never indexes those keys, so selection input is loaded
    and fingerprinted before a separate evaluation-phase truth read.
    """

    bundle = _load_prediction_bundle_impl(
        path,
        truth_mode="exclude",
        physical_length=physical_length,
        physical_start_time=physical_start_time,
        physical_final_time=physical_final_time,
    )
    if bundle.truth_trajectories is not None:
        raise RuntimeError("selection-only loader unexpectedly materialized truth")
    return bundle


def save_prediction_bundle(bundle: PredictionBundle, path: Path) -> None:
    """Write the portable, non-pickle NPZ representation used by the smoke CLI."""

    payload: dict[str, NDArray[Any]] = {
        "sample_ids": np.asarray(bundle.sample_ids, dtype=np.str_),
        "candidate_ids": np.asarray(bundle.candidate_ids, dtype=np.str_),
        "candidate_trajectories": bundle.candidate_trajectories,
        "physical_times": bundle.physical_times,
        "physical_length": np.asarray(bundle.physical_length, dtype=np.float64),
        "initial_states": bundle.initial_states,
        "viscosities": bundle.viscosities,
        "input_descriptors_json": np.asarray(
            [
                json.dumps(descriptor, sort_keys=True, separators=(",", ":"))
                for descriptor in bundle.input_descriptors
            ],
            dtype=np.str_,
        ),
    }
    if bundle.forcing_trajectories is not None:
        payload["forcing_trajectories"] = bundle.forcing_trajectories
    if bundle.truth_trajectories is not None:
        payload["truth_trajectories"] = bundle.truth_trajectories
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def _sample_problem(bundle: PredictionBundle, sample_index: int) -> _SampleProblem:
    trajectories = bundle.candidate_trajectories[sample_index]
    grid = PeriodicFourierGrid(
        num_points=trajectories.shape[-1],
        physical_length=bundle.physical_length,
    )
    time_grid = TimeGrid.from_physical(bundle.physical_times)
    forcing = (
        None
        if bundle.forcing_trajectories is None
        else bundle.forcing_trajectories[sample_index]
    )
    return _SampleProblem(
        sample_id=bundle.sample_ids[sample_index],
        candidate_ids=bundle.candidate_ids,
        trajectories=trajectories,
        initial_state=bundle.initial_states[sample_index],
        viscosity=float(bundle.viscosities[sample_index]),
        forcing=forcing,
        time_grid=time_grid,
        grid=grid,
        descriptor_sha256=_canonical_sha256(
            bundle.input_descriptors[sample_index]
        ),
    )


def _selection_problem_hashes(problem: _SampleProblem) -> dict[str, str]:
    sample_id_sha256 = _canonical_sha256(problem.sample_id)
    candidate_pool_sha256 = _canonical_sha256(
        {
            "candidate_ids_in_axis_order": list(problem.candidate_ids),
            "candidate_trajectories_sha256": _array_sha256(
                problem.trajectories
            ),
        }
    )
    physical_contract_sha256 = _canonical_sha256(
        {
            "physical_times_sha256": _array_sha256(
                problem.time_grid.physical
            ),
            "physical_length": problem.grid.physical_length,
        }
    )
    sample_input_sha256 = _canonical_sha256(
        {
            "sample_id": problem.sample_id,
            "input_descriptor_sha256": problem.descriptor_sha256,
            "initial_state_sha256": _array_sha256(problem.initial_state),
            "viscosity_sha256": _array_sha256(
                np.asarray([problem.viscosity], dtype=np.float64)
            ),
            "forcing": (
                {"present": False, "sha256": None}
                if problem.forcing is None
                else {
                    "present": True,
                    "sha256": _array_sha256(problem.forcing),
                }
            ),
        }
    )
    return {
        "sample_id_sha256": sample_id_sha256,
        "candidate_pool_sha256": candidate_pool_sha256,
        "physical_contract_sha256": physical_contract_sha256,
        "sample_input_sha256": sample_input_sha256,
        "selection_problem_sha256": _canonical_sha256(
            {
                "sample_id": problem.sample_id,
                "sample_id_sha256": sample_id_sha256,
                "candidate_pool_sha256": candidate_pool_sha256,
                "physical_contract_sha256": physical_contract_sha256,
                "sample_input_sha256": sample_input_sha256,
            }
        ),
    }


def _score_order(
    scores: ArrayLike,
    candidate_ids: Sequence[str],
) -> IntArray:
    score_array = _as_finite_array(scores, name="scores", ndim=1)
    if score_array.shape != (len(candidate_ids),):
        raise ValueError("scores must contain one value per candidate")
    return np.asarray(
        sorted(
            range(score_array.size),
            key=lambda index: (
                float(score_array[index]),
                str(candidate_ids[index]),
            ),
        ),
        dtype=np.int64,
    )


def terminal_metric(grid: PeriodicFourierGrid) -> FloatArray:
    """Return the exact ``dx``-weighted terminal-field metric matrix."""

    return grid.physical_spacing * np.eye(grid.num_points, dtype=np.float64)


def terminal_comparison_subspace(
    candidate_trajectories: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
) -> ComparisonSubspace:
    """Build exact comparison geometry from candidate terminal fields."""

    trajectories = _as_finite_array(
        candidate_trajectories,
        name="candidate_trajectories",
        ndim=3,
    )
    if trajectories.shape[-1] != grid.num_points:
        raise ValueError("candidate trajectory space dimension does not match grid")
    return comparison_subspace(trajectories[:, -1, :], terminal_metric(grid))


def _anchor_relative_scores(
    centered_coordinates: FloatArray,
    terminal_candidates: FloatArray,
    geometry: ComparisonSubspace,
) -> FloatArray:
    anchor = terminal_candidates[0]
    differences = terminal_candidates - anchor[None, :]
    difference_norms = np.einsum(
        "ni,ij,nj->n",
        differences,
        geometry.metric,
        differences,
        optimize=True,
    )
    difference_coordinates = differences @ geometry.metric @ geometry.basis
    return difference_norms - 2.0 * (
        difference_coordinates @ centered_coordinates
    )


def full_residual_scores(
    candidate_trajectories: ArrayLike,
    *,
    initial_state: ArrayLike,
    viscosity: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    forcing: ArrayLike | None = None,
    include_initial_condition: bool = True,
) -> FloatArray:
    """Return the frozen full-defect product norm.

    The score is

    ``dx * ||r_IC||_2^2 + dx * sum_n dt_n * ||r_PDE,n||_2^2``.

    Time weighting prevents the relative IC/PDE weight from changing merely
    because the same physical interval is represented at a finer output-time
    resolution.

    Production selector calls always retain the initial-condition block. The
    option exists only to make the missing-IC negative control explicit.
    """

    trajectories = _as_finite_array(
        candidate_trajectories,
        name="candidate_trajectories",
        ndim=3,
    )
    expected_trajectory_shape = (time_grid.physical.size, grid.num_points)
    if trajectories.shape[1:] != expected_trajectory_shape:
        raise ValueError(
            "candidate_trajectories must have trailing shape "
            f"{expected_trajectory_shape}"
        )
    initial = np.asarray(initial_state, dtype=np.float64)
    expected_initial = (grid.num_points,)
    if initial.shape != expected_initial:
        raise ValueError(f"initial_state must have shape {expected_initial}")
    if not np.all(np.isfinite(initial)):
        raise ValueError("initial_state must contain only finite values")
    if viscosity < 0.0:
        raise ValueError("viscosity must be nonnegative")
    if forcing is None:
        forcing_values = np.zeros(
            (time_grid.physical.size, grid.num_points), dtype=np.float64
        )
    else:
        forcing_values = np.asarray(forcing, dtype=np.float64)
        expected_forcing = (time_grid.physical.size, grid.num_points)
        if forcing_values.shape != expected_forcing:
            raise ValueError(f"forcing must have shape {expected_forcing}")
        if not np.all(np.isfinite(forcing_values)):
            raise ValueError("forcing must contain only finite values")

    # All Fourier helpers already operate over arbitrary leading dimensions.
    # Evaluating the candidate axis as one batch removes thousands of Python
    # calls while preserving the frozen defect formula and summation order.
    physical_steps = time_grid.physical_steps[None, :, None]
    time_derivative = np.diff(trajectories, axis=1) / physical_steps
    diffusion = viscosity * fourier_derivative(
        trajectories[:, 1:, :], grid, order=2
    )
    convection = 0.5 * fourier_derivative(
        dealiased_product(
            trajectories[:, 1:, :],
            trajectories[:, 1:, :],
            grid,
        ),
        grid,
        order=1,
    )
    interior = (
        time_derivative
        - diffusion
        + convection
        - forcing_values[None, 1:, :]
    )
    initial_defect = trajectories[:, 0, :] - initial[None, :]
    if include_initial_condition:
        initial_scores = np.sum(initial_defect * initial_defect, axis=1)
    else:
        initial_scores = np.zeros(trajectories.shape[0], dtype=np.float64)
    interior_scores = np.sum(
        physical_steps * interior * interior,
        axis=(1, 2),
    )
    return np.asarray(
        grid.physical_spacing * (initial_scores + interior_scores),
        dtype=np.float64,
    )


def _record(
    problem: _SampleProblem,
    *,
    method: str,
    scores: FloatArray,
    ordering: IntArray,
    runtime_seconds: float,
    correction_solves: int,
    linear_iterations: int,
    reference_policy: str,
    comparison_rank: int | None,
    residual_includes_initial_condition: bool,
    residual_norm_contract: str | None,
    maximum_relative_linear_residual: float | None,
    post_correction_nonlinear_defect_scores: FloatArray | None = None,
    post_correction_nonlinear_defect_scope: str | None = None,
    post_correction_nonlinear_defect_runtime_seconds: float | None = None,
) -> SelectionRecord:
    ordering = np.asarray(ordering, dtype=np.int64)
    selected = int(ordering[0])
    problem_hashes = _selection_problem_hashes(problem)
    return SelectionRecord(
        sample_id=problem.sample_id,
        method=method,
        selected_index=selected,
        selected_candidate_id=problem.candidate_ids[selected],
        scores=np.asarray(scores, dtype=np.float64),
        ordering=ordering,
        runtime_seconds=float(runtime_seconds),
        linearized_correction_solves=correction_solves,
        time_step_linear_solves=correction_solves
        * (problem.time_grid.physical.size - 1),
        linear_iterations=linear_iterations,
        reference_policy=reference_policy,
        comparison_rank=comparison_rank,
        residual_includes_initial_condition=residual_includes_initial_condition,
        discrete_residual_contract=DISCRETE_RESIDUAL_CONTRACT,
        residual_norm_contract=residual_norm_contract,
        maximum_relative_linear_residual=maximum_relative_linear_residual,
        post_correction_nonlinear_defect_scores=(
            None
            if post_correction_nonlinear_defect_scores is None
            else np.asarray(
                post_correction_nonlinear_defect_scores,
                dtype=np.float64,
            )
        ),
        post_correction_nonlinear_defect_scope=(
            post_correction_nonlinear_defect_scope
        ),
        post_correction_nonlinear_defect_norm_contract=(
            None
            if post_correction_nonlinear_defect_scores is None
            else FULL_RESIDUAL_PRODUCT_NORM
        ),
        post_correction_nonlinear_defect_runtime_seconds=(
            post_correction_nonlinear_defect_runtime_seconds
        ),
        sample_id_sha256=problem_hashes["sample_id_sha256"],
        input_descriptor_sha256=problem.descriptor_sha256,
        candidate_pool_sha256=problem_hashes["candidate_pool_sha256"],
        physical_contract_sha256=problem_hashes["physical_contract_sha256"],
        sample_input_sha256=problem_hashes["sample_input_sha256"],
        selection_problem_sha256=problem_hashes[
            "selection_problem_sha256"
        ],
    )


def _select_full_residual(problem: _SampleProblem) -> SelectionRecord:
    start = time.perf_counter()
    scores = full_residual_scores(
        problem.trajectories,
        initial_state=problem.initial_state,
        viscosity=problem.viscosity,
        time_grid=problem.time_grid,
        grid=problem.grid,
        forcing=problem.forcing,
        include_initial_condition=True,
    )
    ordering = _score_order(scores, problem.candidate_ids)
    runtime = time.perf_counter() - start
    return _record(
        problem,
        method="full_residual",
        scores=scores,
        ordering=ordering,
        runtime_seconds=runtime,
        correction_solves=0,
        linear_iterations=0,
        reference_policy="candidate_specific_full_defect",
        comparison_rank=None,
        residual_includes_initial_condition=True,
        residual_norm_contract=FULL_RESIDUAL_PRODUCT_NORM,
        maximum_relative_linear_residual=None,
    )


def _candidate_specific_corrections(
    problem: _SampleProblem,
    *,
    relative_tolerance: float,
    maximum_iterations: int,
) -> tuple[list[FloatArray], int, float]:
    corrections: list[FloatArray] = []
    iterations = 0
    maximum_relative_residual = 0.0
    for candidate in problem.trajectories:
        correction = solve_linearized_correction(
            candidate,
            initial_state=problem.initial_state,
            viscosity=problem.viscosity,
            time_grid=problem.time_grid,
            grid=problem.grid,
            forcing=problem.forcing,
            relative_tolerance=relative_tolerance,
            maximum_iterations=maximum_iterations,
        )
        corrections.append(correction.trajectory)
        iterations += int(sum(correction.iterations_per_step))
        maximum_relative_residual = max(
            maximum_relative_residual,
            correction.relative_linear_residual,
        )
    return corrections, iterations, maximum_relative_residual


def _select_csp(
    problem: _SampleProblem,
    *,
    projected: bool,
    relative_tolerance: float,
    maximum_iterations: int,
) -> SelectionRecord:
    start = time.perf_counter()
    geometry = terminal_comparison_subspace(
        problem.trajectories,
        grid=problem.grid,
    )
    corrections, iterations, maximum_relative_residual = (
        _candidate_specific_corrections(
            problem,
            relative_tolerance=relative_tolerance,
            maximum_iterations=maximum_iterations,
        )
    )
    if projected:
        scores = np.asarray(
            [
                float(
                    np.sum(
                        (
                            geometry.basis.T
                            @ geometry.metric
                            @ correction[-1]
                        )
                        ** 2
                    )
                )
                for correction in corrections
            ],
            dtype=np.float64,
        )
        method = "csp_proj"
        rank: int | None = geometry.rank
    else:
        scores = np.asarray(
            [
                problem.grid.physical_spacing
                * float(correction[-1] @ correction[-1])
                for correction in corrections
            ],
            dtype=np.float64,
        )
        method = "csp_full"
        rank = None
    ordering = _score_order(scores, problem.candidate_ids)
    selector_runtime = time.perf_counter() - start
    nonlinear_defect_start = time.perf_counter()
    corrected_candidates = np.stack(
        [
            candidate + correction
            for candidate, correction in zip(
                problem.trajectories,
                corrections,
                strict=True,
            )
        ],
        axis=0,
    )
    post_correction_nonlinear_defect_scores = full_residual_scores(
        corrected_candidates,
        initial_state=problem.initial_state,
        viscosity=problem.viscosity,
        time_grid=problem.time_grid,
        grid=problem.grid,
        forcing=problem.forcing,
        include_initial_condition=True,
    )
    nonlinear_defect_runtime = time.perf_counter() - nonlinear_defect_start
    return _record(
        problem,
        method=method,
        scores=scores,
        ordering=ordering,
        runtime_seconds=selector_runtime,
        correction_solves=problem.trajectories.shape[0],
        linear_iterations=iterations,
        reference_policy="candidate_specific",
        comparison_rank=rank,
        residual_includes_initial_condition=True,
        residual_norm_contract=None,
        maximum_relative_linear_residual=maximum_relative_residual,
        post_correction_nonlinear_defect_scores=(
            post_correction_nonlinear_defect_scores
        ),
        post_correction_nonlinear_defect_scope=(
            "per_candidate_candidate_plus_correction"
        ),
        post_correction_nonlinear_defect_runtime_seconds=(
            nonlinear_defect_runtime
        ),
    )


def _select_csr_p(
    problem: _SampleProblem,
    *,
    reference_policy: str,
    relative_tolerance: float,
    maximum_iterations: int,
) -> SelectionRecord:
    if reference_policy != "candidate_mean":
        raise ValueError("CSR-P smoke supports only truth-free candidate_mean")
    start = time.perf_counter()
    reference = np.mean(problem.trajectories, axis=0)
    geometry = terminal_comparison_subspace(
        problem.trajectories,
        grid=problem.grid,
    )
    correction = solve_linearized_correction(
        reference,
        initial_state=problem.initial_state,
        viscosity=problem.viscosity,
        time_grid=problem.time_grid,
        grid=problem.grid,
        forcing=problem.forcing,
        relative_tolerance=relative_tolerance,
        maximum_iterations=maximum_iterations,
    )
    estimated_terminal_truth = reference[-1] + correction.trajectory[-1]
    anchor = problem.trajectories[0, -1]
    centered_coordinates = (
        geometry.basis.T
        @ geometry.metric
        @ (estimated_terminal_truth - anchor)
    )
    scores = _anchor_relative_scores(
        centered_coordinates,
        problem.trajectories[:, -1],
        geometry,
    )
    ordering = _score_order(scores, problem.candidate_ids)
    selector_runtime = time.perf_counter() - start
    nonlinear_defect_start = time.perf_counter()
    post_correction_nonlinear_defect_scores = full_residual_scores(
        (reference + correction.trajectory)[None, ...],
        initial_state=problem.initial_state,
        viscosity=problem.viscosity,
        time_grid=problem.time_grid,
        grid=problem.grid,
        forcing=problem.forcing,
        include_initial_condition=True,
    )
    nonlinear_defect_runtime = time.perf_counter() - nonlinear_defect_start
    return _record(
        problem,
        method="csr_p",
        scores=scores,
        ordering=ordering,
        runtime_seconds=selector_runtime,
        correction_solves=1,
        linear_iterations=int(sum(correction.iterations_per_step)),
        reference_policy=reference_policy,
        comparison_rank=geometry.rank,
        residual_includes_initial_condition=True,
        residual_norm_contract=None,
        maximum_relative_linear_residual=correction.relative_linear_residual,
        post_correction_nonlinear_defect_scores=(
            post_correction_nonlinear_defect_scores
        ),
        post_correction_nonlinear_defect_scope=(
            "candidate_mean_reference_plus_correction"
        ),
        post_correction_nonlinear_defect_runtime_seconds=(
            nonlinear_defect_runtime
        ),
    )


def run_bundle_selectors(
    bundle: PredictionBundle,
    *,
    methods: Sequence[str] = SELECTOR_METHODS,
    reference_policy: str = "candidate_mean",
    relative_tolerance: float = 1.0e-10,
    maximum_iterations: int = 200,
) -> tuple[SelectionRecord, ...]:
    """Run truth-free selectors for every sample in a validated bundle."""

    if bundle.truth_trajectories is not None:
        raise TruthLeakageError(
            "selection bundle contains truth; call selection_view() before selection"
        )
    requested = tuple(str(method) for method in methods)
    unknown = sorted(set(requested) - set(SELECTOR_METHODS))
    if unknown:
        raise ValueError(f"unknown selector methods: {unknown}")
    if len(set(requested)) != len(requested):
        raise ValueError("selector methods must not contain duplicates")
    if not 0.0 < relative_tolerance < 1.0:
        raise ValueError("relative_tolerance must lie in (0, 1)")
    if (
        isinstance(maximum_iterations, bool)
        or not isinstance(maximum_iterations, (int, np.integer))
        or maximum_iterations < 1
    ):
        raise ValueError("maximum_iterations must be a positive integer")

    records: list[SelectionRecord] = []
    for sample_index in range(bundle.sample_count):
        problem = _sample_problem(bundle, sample_index)
        for method in requested:
            if method == "full_residual":
                records.append(_select_full_residual(problem))
            elif method == "csp_full":
                records.append(
                    _select_csp(
                        problem,
                        projected=False,
                        relative_tolerance=relative_tolerance,
                        maximum_iterations=int(maximum_iterations),
                    )
                )
            elif method == "csp_proj":
                records.append(
                    _select_csp(
                        problem,
                        projected=True,
                        relative_tolerance=relative_tolerance,
                        maximum_iterations=int(maximum_iterations),
                    )
                )
            else:
                records.append(
                    _select_csr_p(
                        problem,
                        reference_policy=reference_policy,
                        relative_tolerance=relative_tolerance,
                        maximum_iterations=int(maximum_iterations),
                    )
                )
    return tuple(records)


def _validate_record_for_evaluation(
    record: SelectionRecord,
    problem: _SampleProblem,
) -> tuple[FloatArray, int]:
    candidate_count = problem.trajectories.shape[0]
    if record.sample_id != problem.sample_id:
        raise ValueError("selection record sample ID does not match problem")
    if record.method not in SELECTOR_METHODS:
        raise ValueError(f"unknown selection record method {record.method!r}")

    if np.iscomplexobj(record.scores):
        raise ValueError("selection record scores must be real-valued")
    scores = np.asarray(record.scores, dtype=np.float64)
    if scores.shape != (candidate_count,) or not np.all(np.isfinite(scores)):
        raise ValueError(
            "selection record scores must be finite with one value per candidate"
        )
    ordering_raw = np.asarray(record.ordering)
    if (
        ordering_raw.shape != (candidate_count,)
        or not np.issubdtype(ordering_raw.dtype, np.integer)
    ):
        raise ValueError(
            "selection record ordering must be an integer candidate permutation"
        )
    ordering = ordering_raw.astype(np.int64, copy=False)
    if not np.array_equal(
        np.sort(ordering),
        np.arange(candidate_count, dtype=np.int64),
    ):
        raise ValueError("selection record ordering is not a valid permutation")
    expected_ordering = _score_order(scores, problem.candidate_ids)
    if not np.array_equal(ordering, expected_ordering):
        raise ValueError(
            "selection record ordering does not match scores and candidate-ID "
            "tie breaking"
        )

    if isinstance(record.selected_index, (bool, np.bool_)) or not isinstance(
        record.selected_index,
        (int, np.integer),
    ):
        raise ValueError("selection record selected_index must be an integer")
    selected_index = int(record.selected_index)
    if not 0 <= selected_index < candidate_count:
        raise ValueError("selection record selected_index is out of bounds")
    if selected_index != int(expected_ordering[0]):
        raise ValueError(
            "selection record selected_index does not match its score ordering"
        )
    if record.selected_candidate_id != problem.candidate_ids[selected_index]:
        raise ValueError(
            "selection record selected candidate ID/index mapping is invalid"
        )

    problem_hashes = _selection_problem_hashes(problem)
    recorded_hashes = {
        "sample_id_sha256": record.sample_id_sha256,
        "candidate_pool_sha256": record.candidate_pool_sha256,
        "physical_contract_sha256": record.physical_contract_sha256,
        "sample_input_sha256": record.sample_input_sha256,
        "selection_problem_sha256": record.selection_problem_sha256,
    }
    if recorded_hashes != problem_hashes:
        mismatches = sorted(
            name
            for name, expected in problem_hashes.items()
            if recorded_hashes[name] != expected
        )
        raise ValueError(
            "evaluation bundle does not match the frozen selection problem: "
            + ", ".join(mismatches)
        )
    if record.input_descriptor_sha256 != problem.descriptor_sha256:
        raise ValueError(
            "evaluation input descriptor does not match the selection record"
        )
    return scores, selected_index


def evaluate_selection_records(
    bundle: PredictionBundle,
    records: Sequence[SelectionRecord],
    *,
    truth_solver_loss_error_bound: float,
    selector_score_tie_tolerance: float = SELECTOR_SCORE_TIE_TOLERANCE,
) -> tuple[dict[str, Any], ...]:
    """Evaluate already-frozen selections using terminal truth.

    This function never reruns or tunes a selector. It is the only public
    routine in this module that reads ``truth_trajectories``.
    """

    if bundle.truth_trajectories is None:
        raise ValueError("truth_trajectories are required for final evaluation")
    truth_error_bound = float(truth_solver_loss_error_bound)
    score_tie_tolerance = float(selector_score_tie_tolerance)
    if not np.isfinite(truth_error_bound) or truth_error_bound < 0.0:
        raise ValueError(
            "truth_solver_loss_error_bound must be finite and nonnegative"
        )
    if (
        not np.isfinite(score_tie_tolerance)
        or score_tie_tolerance < 0.0
    ):
        raise ValueError(
            "selector_score_tie_tolerance must be finite and nonnegative"
        )
    sample_lookup = {
        sample_id: index for index, sample_id in enumerate(bundle.sample_ids)
    }
    evaluations: list[dict[str, Any]] = []
    dx = bundle.physical_length / bundle.candidate_trajectories.shape[-1]

    for record in records:
        if record.sample_id not in sample_lookup:
            raise ValueError(f"unknown sample_id in selection: {record.sample_id}")
        sample_index = sample_lookup[record.sample_id]
        problem = _sample_problem(bundle, sample_index)
        scores, selected_index = _validate_record_for_evaluation(
            record,
            problem,
        )
        terminal_candidates = bundle.candidate_trajectories[
            sample_index, :, -1, :
        ]
        terminal_truth = bundle.truth_trajectories[sample_index, -1, :]
        residuals = terminal_candidates - terminal_truth[None, :]
        losses = dx * np.einsum(
            "ni,ni->n", residuals, residuals, optimize=True
        )
        optimum = float(np.min(losses))
        median_loss = float(np.median(losses))
        selected_loss = float(losses[selected_index])
        absolute_regret = selected_loss - optimum
        normalized_regret_denominator = (
            median_loss - optimum + NORMALIZED_REGRET_EPSILON
        )
        truth_loss_tie_tolerance = max(
            10.0 * truth_error_bound,
            1.0e-3 * median_loss,
        )
        comparable_pairs = 0
        concordant_pairs = 0
        predicted_tie_pairs = 0
        pairwise_credit = 0.0
        for left_index in range(losses.size):
            for right_index in range(left_index + 1, losses.size):
                left_loss = float(losses[left_index])
                right_loss = float(losses[right_index])
                if (
                    abs(left_loss - right_loss)
                    <= truth_loss_tie_tolerance
                ):
                    continue
                comparable_pairs += 1
                left_score = float(scores[left_index])
                right_score = float(scores[right_index])
                if (
                    abs(left_score - right_score)
                    <= score_tie_tolerance
                ):
                    predicted_tie_pairs += 1
                    pairwise_credit += 0.5
                elif (left_score < right_score) == (left_loss < right_loss):
                    concordant_pairs += 1
                    pairwise_credit += 1.0
        pairwise_accuracy = (
            None
            if comparable_pairs == 0
            else pairwise_credit / comparable_pairs
        )
        oracle_tie_indices = tuple(
            index
            for index, loss in enumerate(losses)
            if float(loss) - optimum <= truth_loss_tie_tolerance
        )
        evaluations.append(
            {
                "sample_id": record.sample_id,
                "method": record.method,
                "selected_candidate_id": record.selected_candidate_id,
                "selected_loss": selected_loss,
                "oracle_loss": optimum,
                "oracle_tie_candidate_ids": [
                    bundle.candidate_ids[index]
                    for index in oracle_tie_indices
                ],
                "top1_correct": selected_index in oracle_tie_indices,
                "absolute_regret": absolute_regret,
                "normalized_regret": (
                    absolute_regret / normalized_regret_denominator
                ),
                "normalized_regret_denominator": (
                    normalized_regret_denominator
                ),
                "normalized_regret_epsilon": NORMALIZED_REGRET_EPSILON,
                "normalized_regret_denominator_policy": (
                    NORMALIZED_REGRET_DENOMINATOR_POLICY
                ),
                "pairwise_accuracy": pairwise_accuracy,
                "pairwise_comparable_pairs": comparable_pairs,
                "pairwise_concordant_pairs": concordant_pairs,
                "pairwise_predicted_tie_pairs": predicted_tie_pairs,
                "pairwise_accuracy_tie_policy": (
                    PAIRWISE_ACCURACY_TIE_POLICY
                ),
                "median_candidate_loss": median_loss,
                "truth_solver_loss_error_bound": truth_error_bound,
                "truth_loss_tie_tolerance": truth_loss_tie_tolerance,
                "truth_loss_tie_tolerance_policy": (
                    TRUTH_LOSS_TIE_TOLERANCE_POLICY
                ),
                "selector_score_tie_tolerance": score_tie_tolerance,
                "selector_score_tie_tolerance_policy": (
                    "absolute_score_difference_at_most_configured_tolerance"
                ),
                "candidate_losses": losses.tolist(),
            }
        )
    return tuple(evaluations)


__all__ = [
    "DISCRETE_RESIDUAL_CONTRACT",
    "FULL_RESIDUAL_PRODUCT_NORM",
    "NORMALIZED_REGRET_EPSILON",
    "NORMALIZED_REGRET_DENOMINATOR_POLICY",
    "PAIRWISE_ACCURACY_TIE_POLICY",
    "SELECTOR_SCORE_TIE_TOLERANCE",
    "TRUTH_LOSS_TIE_TOLERANCE_POLICY",
    "PredictionBundle",
    "SELECTOR_METHODS",
    "SelectionRecord",
    "TruthLeakageError",
    "evaluate_selection_records",
    "full_residual_scores",
    "load_prediction_bundle",
    "load_selection_bundle",
    "run_bundle_selectors",
    "save_prediction_bundle",
    "terminal_comparison_subspace",
    "terminal_metric",
]
