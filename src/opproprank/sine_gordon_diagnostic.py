"""Batched shared-reference physics diagnostics for sine--Gordon candidates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from opproprank.burgers import PeriodicFourierGrid, TimeGrid
from opproprank.multigrid import periodic_fourier_resample
from opproprank.sine_gordon import solve_sine_gordon_linearized_correction_batched


FloatArray = NDArray[np.float64]


def _finite_float64(values: ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _time_weights(time_grid: TimeGrid) -> FloatArray:
    steps = time_grid.physical_steps
    weights = np.zeros(time_grid.physical.size, dtype=np.float64)
    weights[0] = 0.5 * steps[0]
    weights[-1] = 0.5 * steps[-1]
    if weights.size > 2:
        weights[1:-1] = 0.5 * (steps[:-1] + steps[1:])
    return weights


def full_state_geometric_medoid_indices(
    candidate_trajectories: ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    velocity_weight: float = 1.0,
) -> NDArray[np.int64]:
    """Return the actual candidate minimizing summed full-state distances."""

    candidates = _finite_float64(candidate_trajectories, name="candidate_trajectories")
    expected_tail = (time_grid.physical.size, grid.num_points, 2)
    if candidates.ndim != 5 or candidates.shape[2:] != expected_tail:
        raise ValueError(
            "candidate_trajectories must have shape "
            f"(input, candidate, {expected_tail[0]}, {expected_tail[1]}, 2)"
        )
    if candidates.shape[1] < 1:
        raise ValueError("at least one candidate is required")
    if velocity_weight <= 0.0 or not np.isfinite(velocity_weight):
        raise ValueError("velocity_weight must be finite and positive")
    time_weights = _time_weights(time_grid)[None, :, None]
    totals = np.zeros(candidates.shape[:2], dtype=np.float64)
    for left in range(candidates.shape[1]):
        for right in range(left + 1, candidates.shape[1]):
            difference = candidates[:, left] - candidates[:, right]
            squared_distance = grid.physical_spacing * np.sum(
                time_weights
                * (
                    difference[..., 0] ** 2
                    + velocity_weight * difference[..., 1] ** 2
                ),
                axis=(1, 2),
            )
            distance = np.sqrt(np.maximum(0.0, squared_distance))
            totals[:, left] += distance
            totals[:, right] += distance
    return np.argmin(totals, axis=1).astype(np.int64, copy=False)


def _reference_trajectories(
    candidates: FloatArray,
    *,
    policy: str,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    velocity_weight: float,
) -> tuple[FloatArray, NDArray[np.int64]]:
    if policy == "arithmetic_mean":
        return np.mean(candidates, axis=1), np.full(candidates.shape[0], -1, dtype=np.int64)
    if policy == "geometric_medoid":
        indices = full_state_geometric_medoid_indices(
            candidates,
            time_grid=time_grid,
            grid=grid,
            velocity_weight=velocity_weight,
        )
        return candidates[np.arange(candidates.shape[0]), indices], indices
    raise ValueError("reference policy must be arithmetic_mean or geometric_medoid")


def _terminal_squared_distances(
    reference: FloatArray,
    candidates: FloatArray,
    *,
    grid: PeriodicFourierGrid,
    velocity_weight: float,
) -> FloatArray:
    difference = reference[:, None, -1] - candidates[:, :, -1]
    return grid.physical_spacing * np.sum(
        difference[..., 0] ** 2 + velocity_weight * difference[..., 1] ** 2,
        axis=2,
    )


def lift_sine_gordon_terminal_states(
    terminal_states: ArrayLike,
    *,
    target_points: int,
) -> FloatArray:
    """Fourier-lift terminal phase states to the frozen common grid."""

    values = _finite_float64(terminal_states, name="terminal_states")
    if values.ndim < 2 or values.shape[-1] != 2:
        raise ValueError("terminal_states must end in (space,2)")
    if target_points < 2:
        raise ValueError("target_points must be at least two")
    phase_first = np.moveaxis(values, -1, -2)
    lifted = periodic_fourier_resample(phase_first, target_points)
    return np.moveaxis(lifted, -2, -1)


def _raw_residual_scores(
    candidates: FloatArray,
    *,
    initial_displacements: FloatArray,
    initial_velocities: FloatArray,
    wave_speeds: FloatArray,
    forcing_trajectories: FloatArray,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> FloatArray:
    input_count, candidate_count, time_count, space_count, _ = candidates.shape
    flattened = candidates.reshape(input_count * candidate_count, time_count, space_count, 2)
    speeds = np.repeat(wave_speeds, candidate_count)
    initial_u = np.repeat(initial_displacements, candidate_count, axis=0)
    initial_v = np.repeat(initial_velocities, candidate_count, axis=0)
    forcing = np.repeat(forcing_trajectories, candidate_count, axis=0)
    displacement = flattened[..., 0]
    velocity = flattened[..., 1]
    squared_wavenumbers = grid.angular_wavenumbers**2
    second_derivative = np.fft.ifft(
        -squared_wavenumbers[None, None, :]
        * np.fft.fft(displacement, axis=-1),
        axis=-1,
    ).real
    acceleration = (
        speeds[:, None, None] ** 2 * second_derivative
        - np.sin(displacement)
        + forcing
    )
    steps = time_grid.physical_steps[None, :, None]
    residual_u = (
        displacement[:, 1:]
        - displacement[:, :-1]
        - steps * velocity[:, :-1]
        - 0.5 * steps**2 * acceleration[:, :-1]
    )
    residual_v = (
        velocity[:, 1:]
        - velocity[:, :-1]
        - 0.5 * steps * (acceleration[:, :-1] + acceleration[:, 1:])
    )
    initial_residual_u = displacement[:, 0] - initial_u
    initial_residual_v = velocity[:, 0] - initial_v
    score = grid.physical_spacing * (
        np.sum(initial_residual_u**2, axis=1)
        + np.sum(initial_residual_v**2, axis=1)
        + np.sum(residual_u**2, axis=(1, 2))
        + np.sum(residual_v**2, axis=(1, 2))
    )
    return score.reshape(input_count, candidate_count)


@dataclass(frozen=True)
class SineGordonDiagnosticBatch:
    reference_policy: str
    reference_candidate_indices: NDArray[np.int64]
    propagated_state: FloatArray
    propagated_scores: FloatArray
    raw_residual_scores: FloatArray
    correction_residual_norms: FloatArray

    def __post_init__(self) -> None:
        propagated_state = _finite_float64(self.propagated_state, name="propagated_state")
        propagated_scores = _finite_float64(self.propagated_scores, name="propagated_scores")
        raw_scores = _finite_float64(self.raw_residual_scores, name="raw_residual_scores")
        residual_norms = _finite_float64(
            self.correction_residual_norms,
            name="correction_residual_norms",
        )
        indices = np.asarray(self.reference_candidate_indices, dtype=np.int64)
        if propagated_state.ndim != 4 or propagated_state.shape[-1] != 2:
            raise ValueError("propagated_state must have shape (input,time,space,2)")
        if propagated_scores.ndim != 2:
            raise ValueError("propagated_scores must be a matrix")
        expected_scores = (propagated_state.shape[0], propagated_scores.shape[1])
        if propagated_scores.shape != expected_scores or raw_scores.shape != expected_scores:
            raise ValueError("diagnostic score matrices must have matching shapes")
        if indices.shape != (propagated_state.shape[0],):
            raise ValueError("reference_candidate_indices has the wrong shape")
        if residual_norms.shape != (propagated_state.shape[0],):
            raise ValueError("correction_residual_norms has the wrong shape")
        object.__setattr__(self, "propagated_state", propagated_state.copy())
        object.__setattr__(self, "propagated_scores", propagated_scores.copy())
        object.__setattr__(self, "raw_residual_scores", raw_scores.copy())
        object.__setattr__(self, "reference_candidate_indices", indices.copy())
        object.__setattr__(self, "correction_residual_norms", residual_norms.copy())


def compute_sine_gordon_diagnostics(
    candidate_trajectories: ArrayLike,
    *,
    initial_displacements: ArrayLike,
    initial_velocities: ArrayLike,
    wave_speeds: ArrayLike,
    forcing_trajectories: ArrayLike,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    reference_policy: str = "geometric_medoid",
    velocity_weight: float = 1.0,
) -> SineGordonDiagnosticBatch:
    """Compute one shared correction and both propagated/raw scores per input."""

    candidates = _finite_float64(candidate_trajectories, name="candidate_trajectories")
    expected_tail = (time_grid.physical.size, grid.num_points, 2)
    if candidates.ndim != 5 or candidates.shape[2:] != expected_tail:
        raise ValueError("candidate_trajectories has the wrong time-space-phase shape")
    input_count = candidates.shape[0]
    initial_u = _finite_float64(initial_displacements, name="initial_displacements")
    initial_v = _finite_float64(initial_velocities, name="initial_velocities")
    speeds = _finite_float64(wave_speeds, name="wave_speeds")
    forcing = _finite_float64(forcing_trajectories, name="forcing_trajectories")
    if initial_u.shape != (input_count, grid.num_points) or initial_v.shape != initial_u.shape:
        raise ValueError("initial phase arrays have the wrong shape")
    if speeds.shape != (input_count,):
        raise ValueError("wave_speeds has the wrong shape")
    if forcing.shape != (input_count, *expected_tail[:2]):
        raise ValueError("forcing_trajectories has the wrong shape")

    reference, reference_indices = _reference_trajectories(
        candidates,
        policy=reference_policy,
        time_grid=time_grid,
        grid=grid,
        velocity_weight=velocity_weight,
    )
    correction = solve_sine_gordon_linearized_correction_batched(
        reference,
        initial_displacements=initial_u,
        initial_velocities=initial_v,
        wave_speeds=speeds,
        forcing_trajectories=forcing,
        time_grid=time_grid,
        grid=grid,
    )
    propagated_state = reference + correction.trajectory
    propagated_scores = _terminal_squared_distances(
        propagated_state,
        candidates,
        grid=grid,
        velocity_weight=velocity_weight,
    )
    raw_scores = _raw_residual_scores(
        candidates,
        initial_displacements=initial_u,
        initial_velocities=initial_v,
        wave_speeds=speeds,
        forcing_trajectories=forcing,
        time_grid=time_grid,
        grid=grid,
    )
    return SineGordonDiagnosticBatch(
        reference_policy=reference_policy,
        reference_candidate_indices=reference_indices,
        propagated_state=propagated_state,
        propagated_scores=propagated_scores,
        raw_residual_scores=raw_scores,
        correction_residual_norms=correction.residual_norms,
    )


def sine_gordon_truth_losses(
    candidate_trajectories: ArrayLike,
    truth_trajectories: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
    velocity_weight: float = 1.0,
) -> FloatArray:
    """Terminal phase-space squared losses used only after truth reveal."""

    candidates = _finite_float64(candidate_trajectories, name="candidate_trajectories")
    truth = _finite_float64(truth_trajectories, name="truth_trajectories")
    if candidates.ndim != 5 or candidates.shape[-1] != 2:
        raise ValueError("candidate_trajectories must have five dimensions")
    if truth.shape != (candidates.shape[0], *candidates.shape[2:]):
        raise ValueError("truth_trajectories must match the candidate input/state grid")
    return sine_gordon_terminal_truth_losses(
        candidates[:, :, -1],
        truth[:, -1],
        grid=grid,
        velocity_weight=velocity_weight,
    )


def sine_gordon_terminal_truth_losses(
    candidate_terminal_states: ArrayLike,
    truth_terminal_states: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
    velocity_weight: float = 1.0,
) -> FloatArray:
    """Squared phase-space losses from terminal states on a common grid."""

    candidates = _finite_float64(
        candidate_terminal_states,
        name="candidate_terminal_states",
    )
    truth = _finite_float64(truth_terminal_states, name="truth_terminal_states")
    if candidates.ndim != 4 or candidates.shape[-2:] != (grid.num_points, 2):
        raise ValueError(
            "candidate_terminal_states must have shape (input,candidate,space,2)"
        )
    if truth.shape != (candidates.shape[0], grid.num_points, 2):
        raise ValueError("truth_terminal_states must match the candidate input grid")
    if velocity_weight <= 0.0 or not np.isfinite(velocity_weight):
        raise ValueError("velocity_weight must be finite and positive")
    difference = truth[:, None] - candidates
    return grid.physical_spacing * np.sum(
        difference[..., 0] ** 2 + velocity_weight * difference[..., 1] ** 2,
        axis=2,
    )


__all__ = [
    "SineGordonDiagnosticBatch",
    "compute_sine_gordon_diagnostics",
    "full_state_geometric_medoid_indices",
    "lift_sine_gordon_terminal_states",
    "sine_gordon_terminal_truth_losses",
    "sine_gordon_truth_losses",
]
