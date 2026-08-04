"""Physics diagnostics for the PDEBench two-field diffusion--reaction system.

The PDEBench trajectories are cell-centred and satisfy homogeneous Neumann
boundary conditions.  This module defines a complete trapezoidal-map defect
from the last observed history frame onward and solves its exact linearization
by forward substitution in time.  Hidden future states are not inputs to any
diagnostic function in this module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import LinearOperator, gmres, splu


FloatArray = NDArray[np.float64]


def _finite_float64(values: ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass(frozen=True)
class PDEBenchDiffusionReactionParameters:
    """Physical coefficients used by the public PDEBench data generator."""

    diffusion_u: float = 1.0e-3
    diffusion_v: float = 5.0e-3
    reaction_offset: float = 5.0e-3

    def __post_init__(self) -> None:
        if self.diffusion_u <= 0.0 or not np.isfinite(self.diffusion_u):
            raise ValueError("diffusion_u must be finite and positive")
        if self.diffusion_v <= 0.0 or not np.isfinite(self.diffusion_v):
            raise ValueError("diffusion_v must be finite and positive")
        if not np.isfinite(self.reaction_offset):
            raise ValueError("reaction_offset must be finite")


@dataclass(frozen=True)
class DiffusionReactionDefect:
    """Initial and time-step rows of the complete discrete constraint."""

    initial: FloatArray
    steps: FloatArray

    def __post_init__(self) -> None:
        initial = _finite_float64(self.initial, name="initial defect")
        steps = _finite_float64(self.steps, name="step defects")
        if initial.ndim != 3 or initial.shape[-1] != 2:
            raise ValueError("initial defect must have shape (y,x,2)")
        if steps.ndim != 4 or steps.shape[1:] != initial.shape:
            raise ValueError("step defects must have shape (time-1,y,x,2)")
        object.__setattr__(self, "initial", initial.copy())
        object.__setattr__(self, "steps", steps.copy())

    def as_vector(self) -> FloatArray:
        return np.concatenate((self.initial.ravel(), self.steps.ravel()))

    def euclidean_norm(self) -> float:
        return float(np.linalg.norm(self.as_vector()))


def cell_centered_neumann_laplacian(
    values: ArrayLike,
    *,
    spacing_y: float,
    spacing_x: float,
) -> FloatArray:
    """Apply the PDEBench finite-volume Neumann Laplacian.

    Spatial axes are the final two dimensions in ``(y,x)`` order.  Boundary
    rows use one neighbour, matching ``sim_diff_react.py`` in PDEBench.
    """

    array = _finite_float64(values, name="values")
    if array.ndim < 2 or array.shape[-2] < 2 or array.shape[-1] < 2:
        raise ValueError("values must end in at least a 2-by-2 (y,x) grid")
    if spacing_y <= 0.0 or not np.isfinite(spacing_y):
        raise ValueError("spacing_y must be finite and positive")
    if spacing_x <= 0.0 or not np.isfinite(spacing_x):
        raise ValueError("spacing_x must be finite and positive")

    result = np.zeros_like(array)
    inv_x2 = 1.0 / spacing_x**2
    inv_y2 = 1.0 / spacing_y**2
    result[..., :, 1:-1] += inv_x2 * (
        array[..., :, :-2]
        - 2.0 * array[..., :, 1:-1]
        + array[..., :, 2:]
    )
    result[..., :, 0] += inv_x2 * (array[..., :, 1] - array[..., :, 0])
    result[..., :, -1] += inv_x2 * (array[..., :, -2] - array[..., :, -1])
    result[..., 1:-1, :] += inv_y2 * (
        array[..., :-2, :]
        - 2.0 * array[..., 1:-1, :]
        + array[..., 2:, :]
    )
    result[..., 0, :] += inv_y2 * (array[..., 1, :] - array[..., 0, :])
    result[..., -1, :] += inv_y2 * (array[..., -2, :] - array[..., -1, :])
    return result


def cell_centered_neumann_laplacian_matrix(
    *,
    points_y: int,
    points_x: int,
    spacing_y: float,
    spacing_x: float,
) -> csr_matrix:
    """Return the sparse matrix matching :func:`cell_centered_neumann_laplacian`."""

    if points_y < 2 or points_x < 2:
        raise ValueError("each spatial dimension must contain at least two points")
    if spacing_y <= 0.0 or spacing_x <= 0.0:
        raise ValueError("spatial spacings must be positive")

    diagonal_x = -2.0 * np.ones(points_x, dtype=np.float64)
    diagonal_x[[0, -1]] = -1.0
    laplacian_x = diags(
        (np.ones(points_x - 1), diagonal_x, np.ones(points_x - 1)),
        offsets=(-1, 0, 1),
        format="csr",
    ) / spacing_x**2
    diagonal_y = -2.0 * np.ones(points_y, dtype=np.float64)
    diagonal_y[[0, -1]] = -1.0
    laplacian_y = diags(
        (np.ones(points_y - 1), diagonal_y, np.ones(points_y - 1)),
        offsets=(-1, 0, 1),
        format="csr",
    ) / spacing_y**2
    return (
        kron(eye(points_y, format="csr"), laplacian_x, format="csr")
        + kron(laplacian_y, eye(points_x, format="csr"), format="csr")
    ).tocsr()


def diffusion_reaction_rhs(
    states: ArrayLike,
    *,
    spacing_y: float,
    spacing_x: float,
    parameters: PDEBenchDiffusionReactionParameters = (
        PDEBenchDiffusionReactionParameters()
    ),
) -> FloatArray:
    """Evaluate the two-field semi-discrete PDE right-hand side."""

    state = _finite_float64(states, name="states")
    if state.ndim < 3 or state.shape[-1] != 2:
        raise ValueError("states must end in (y,x,2)")
    u = state[..., 0]
    v = state[..., 1]
    laplacian_u = cell_centered_neumann_laplacian(
        u,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
    )
    laplacian_v = cell_centered_neumann_laplacian(
        v,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
    )
    result = np.empty_like(state)
    result[..., 0] = (
        u
        - u**3
        - parameters.reaction_offset
        - v
        + parameters.diffusion_u * laplacian_u
    )
    result[..., 1] = u - v + parameters.diffusion_v * laplacian_v
    return result


def diffusion_reaction_rhs_jacobian_action(
    states: ArrayLike,
    perturbations: ArrayLike,
    *,
    spacing_y: float,
    spacing_x: float,
    parameters: PDEBenchDiffusionReactionParameters = (
        PDEBenchDiffusionReactionParameters()
    ),
) -> FloatArray:
    """Apply the exact Jacobian of :func:`diffusion_reaction_rhs`."""

    state = _finite_float64(states, name="states")
    perturbation = _finite_float64(perturbations, name="perturbations")
    if state.shape != perturbation.shape or state.ndim < 3 or state.shape[-1] != 2:
        raise ValueError("states and perturbations must share a (...,y,x,2) shape")
    u = state[..., 0]
    perturbation_u = perturbation[..., 0]
    perturbation_v = perturbation[..., 1]
    result = np.empty_like(perturbation)
    result[..., 0] = (
        (1.0 - 3.0 * u**2) * perturbation_u
        - perturbation_v
        + parameters.diffusion_u
        * cell_centered_neumann_laplacian(
            perturbation_u,
            spacing_y=spacing_y,
            spacing_x=spacing_x,
        )
    )
    result[..., 1] = (
        perturbation_u
        - perturbation_v
        + parameters.diffusion_v
        * cell_centered_neumann_laplacian(
            perturbation_v,
            spacing_y=spacing_y,
            spacing_x=spacing_x,
        )
    )
    return result


def _validate_time(time_values: ArrayLike, *, expected_count: int) -> FloatArray:
    time = _finite_float64(time_values, name="time_values")
    if time.shape != (expected_count,):
        raise ValueError(f"time_values must have shape ({expected_count},)")
    if expected_count < 2 or np.any(np.diff(time) <= 0.0):
        raise ValueError("time_values must be strictly increasing")
    return time


def trapezoidal_diffusion_reaction_defect(
    trajectory: ArrayLike,
    *,
    initial_state: ArrayLike,
    time_values: ArrayLike,
    spacing_y: float,
    spacing_x: float,
    parameters: PDEBenchDiffusionReactionParameters = (
        PDEBenchDiffusionReactionParameters()
    ),
) -> DiffusionReactionDefect:
    """Evaluate initial and trapezoidal-map defects for one trajectory."""

    values = _finite_float64(trajectory, name="trajectory")
    if values.ndim != 4 or values.shape[-1] != 2:
        raise ValueError("trajectory must have shape (time,y,x,2)")
    initial = _finite_float64(initial_state, name="initial_state")
    if initial.shape != values.shape[1:]:
        raise ValueError("initial_state must match one trajectory state")
    time = _validate_time(time_values, expected_count=values.shape[0])
    rhs = diffusion_reaction_rhs(
        values,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
    )
    steps = np.diff(time)[:, None, None, None]
    step_defect = values[1:] - values[:-1] - 0.5 * steps * (rhs[:-1] + rhs[1:])
    return DiffusionReactionDefect(values[0] - initial, step_defect)


def trapezoidal_diffusion_reaction_jacobian_action(
    reference_trajectory: ArrayLike,
    perturbation_trajectory: ArrayLike,
    *,
    time_values: ArrayLike,
    spacing_y: float,
    spacing_x: float,
    parameters: PDEBenchDiffusionReactionParameters = (
        PDEBenchDiffusionReactionParameters()
    ),
) -> DiffusionReactionDefect:
    """Apply the exact Jacobian of the complete trapezoidal constraint."""

    reference = _finite_float64(reference_trajectory, name="reference_trajectory")
    perturbation = _finite_float64(
        perturbation_trajectory,
        name="perturbation_trajectory",
    )
    if reference.shape != perturbation.shape or reference.ndim != 4:
        raise ValueError("reference and perturbation trajectories must match")
    time = _validate_time(time_values, expected_count=reference.shape[0])
    action = diffusion_reaction_rhs_jacobian_action(
        reference,
        perturbation,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
    )
    steps = np.diff(time)[:, None, None, None]
    step_action = (
        perturbation[1:]
        - perturbation[:-1]
        - 0.5 * steps * (action[:-1] + action[1:])
    )
    return DiffusionReactionDefect(perturbation[0], step_action)


def trapezoidal_jacobian_finite_difference_relative_error(
    reference_trajectory: ArrayLike,
    perturbation_trajectory: ArrayLike,
    *,
    initial_state: ArrayLike,
    time_values: ArrayLike,
    spacing_y: float,
    spacing_x: float,
    finite_difference_step: float,
    parameters: PDEBenchDiffusionReactionParameters = (
        PDEBenchDiffusionReactionParameters()
    ),
) -> float:
    """Compare the analytic complete-constraint Jacobian with central differences."""

    if finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be positive")
    reference = _finite_float64(reference_trajectory, name="reference_trajectory")
    perturbation = _finite_float64(
        perturbation_trajectory,
        name="perturbation_trajectory",
    )
    plus = trapezoidal_diffusion_reaction_defect(
        reference + finite_difference_step * perturbation,
        initial_state=initial_state,
        time_values=time_values,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
    ).as_vector()
    minus = trapezoidal_diffusion_reaction_defect(
        reference - finite_difference_step * perturbation,
        initial_state=initial_state,
        time_values=time_values,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
    ).as_vector()
    observed = (plus - minus) / (2.0 * finite_difference_step)
    expected = trapezoidal_diffusion_reaction_jacobian_action(
        reference,
        perturbation,
        time_values=time_values,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
    ).as_vector()
    scale = max(float(np.linalg.norm(expected)), np.finfo(float).tiny)
    return float(np.linalg.norm(observed - expected) / scale)


@dataclass(frozen=True)
class DiffusionReactionCorrection:
    """Forward-solved correction and numerical closure diagnostics."""

    trajectory: FloatArray
    relative_closure_norm: float
    maximum_step_relative_residual: float
    gmres_iterations: tuple[int, ...]

    def __post_init__(self) -> None:
        trajectory = _finite_float64(self.trajectory, name="correction trajectory")
        if trajectory.ndim != 4 or trajectory.shape[-1] != 2:
            raise ValueError("correction trajectory must have shape (time,y,x,2)")
        if self.relative_closure_norm < 0.0 or not np.isfinite(
            self.relative_closure_norm
        ):
            raise ValueError("relative_closure_norm must be finite and nonnegative")
        if self.maximum_step_relative_residual < 0.0 or not np.isfinite(
            self.maximum_step_relative_residual
        ):
            raise ValueError(
                "maximum_step_relative_residual must be finite and nonnegative"
            )
        if len(self.gmres_iterations) != trajectory.shape[0] - 1:
            raise ValueError("gmres_iterations must contain one count per time step")
        object.__setattr__(self, "trajectory", trajectory.copy())


def solve_trapezoidal_linearized_correction(
    reference_trajectory: ArrayLike,
    *,
    initial_state: ArrayLike,
    time_values: ArrayLike,
    spacing_y: float,
    spacing_x: float,
    parameters: PDEBenchDiffusionReactionParameters = (
        PDEBenchDiffusionReactionParameters()
    ),
    relative_tolerance: float = 1.0e-10,
    absolute_tolerance: float = 1.0e-12,
    maximum_iterations: int = 100,
    progress_callback: Callable[[int, int, int, float], None] | None = None,
) -> DiffusionReactionCorrection:
    """Solve ``D A(reference) correction = -A(reference)`` once.

    Each trapezoidal row is solved with GMRES and an exact block-diagonal LU
    preconditioner.  The preconditioner retains the state-dependent cubic
    diagonal and both diffusion blocks; only the small reaction coupling is
    left to GMRES.
    """

    reference = _finite_float64(reference_trajectory, name="reference_trajectory")
    if reference.ndim != 4 or reference.shape[-1] != 2:
        raise ValueError("reference_trajectory must have shape (time,y,x,2)")
    initial = _finite_float64(initial_state, name="initial_state")
    if initial.shape != reference.shape[1:]:
        raise ValueError("initial_state must match one reference state")
    time = _validate_time(time_values, expected_count=reference.shape[0])
    if relative_tolerance <= 0.0 or not np.isfinite(relative_tolerance):
        raise ValueError("relative_tolerance must be finite and positive")
    if absolute_tolerance < 0.0 or not np.isfinite(absolute_tolerance):
        raise ValueError("absolute_tolerance must be finite and nonnegative")
    if maximum_iterations < 1:
        raise ValueError("maximum_iterations must be positive")

    defect = trapezoidal_diffusion_reaction_defect(
        reference,
        initial_state=initial,
        time_values=time,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
    )
    points_y, points_x = reference.shape[1:3]
    point_count = points_y * points_x
    laplacian = cell_centered_neumann_laplacian_matrix(
        points_y=points_y,
        points_x=points_x,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
    )
    identity = eye(point_count, format="csr")
    correction = np.empty_like(reference)
    correction[0] = -defect.initial
    step_residuals: list[float] = []
    iteration_counts: list[int] = []
    cached_v_factors: dict[float, object] = {}

    for index, step_value in enumerate(np.diff(time)):
        step = float(step_value)
        state_now = reference[index]
        state_next = reference[index + 1]
        correction_now = correction[index]
        jacobian_now = diffusion_reaction_rhs_jacobian_action(
            state_now,
            correction_now,
            spacing_y=spacing_y,
            spacing_x=spacing_x,
            parameters=parameters,
        )
        right_hand_side = (
            correction_now + 0.5 * step * jacobian_now - defect.steps[index]
        )
        right_vector = np.concatenate(
            (right_hand_side[..., 0].ravel(), right_hand_side[..., 1].ravel())
        )

        u_next = state_next[..., 0].ravel()
        matrix_u = (
            identity
            - 0.5
            * step
            * (
                diags(1.0 - 3.0 * u_next**2, format="csr")
                + parameters.diffusion_u * laplacian
            )
        ).tocsc()
        factor_u = splu(matrix_u)
        cache_key = float(np.round(step, decimals=15))
        factor_v = cached_v_factors.get(cache_key)
        if factor_v is None:
            matrix_v = (
                (1.0 + 0.5 * step) * identity
                - 0.5 * step * parameters.diffusion_v * laplacian
            ).tocsc()
            factor_v = splu(matrix_v)
            cached_v_factors[cache_key] = factor_v

        def apply_matrix(vector: NDArray[np.float64]) -> NDArray[np.float64]:
            perturbation = np.empty((points_y, points_x, 2), dtype=np.float64)
            perturbation[..., 0] = vector[:point_count].reshape(points_y, points_x)
            perturbation[..., 1] = vector[point_count:].reshape(points_y, points_x)
            jacobian_next = diffusion_reaction_rhs_jacobian_action(
                state_next,
                perturbation,
                spacing_y=spacing_y,
                spacing_x=spacing_x,
                parameters=parameters,
            )
            result = perturbation - 0.5 * step * jacobian_next
            return np.concatenate((result[..., 0].ravel(), result[..., 1].ravel()))

        def apply_preconditioner(
            vector: NDArray[np.float64],
        ) -> NDArray[np.float64]:
            return np.concatenate(
                (
                    factor_u.solve(vector[:point_count]),
                    factor_v.solve(vector[point_count:]),
                )
            )

        matrix = LinearOperator(
            (2 * point_count, 2 * point_count),
            matvec=apply_matrix,
            dtype=np.float64,
        )
        preconditioner = LinearOperator(
            matrix.shape,
            matvec=apply_preconditioner,
            dtype=np.float64,
        )
        residual_history: list[float] = []
        solution, info = gmres(
            matrix,
            right_vector,
            M=preconditioner,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
            restart=min(20, maximum_iterations),
            maxiter=maximum_iterations,
            callback=lambda value: residual_history.append(float(value)),
            callback_type="pr_norm",
        )
        if info != 0:
            raise RuntimeError(
                f"GMRES failed at step {index} with info={info} after "
                f"{len(residual_history)} iterations"
            )
        residual = matrix @ solution - right_vector
        residual_scale = max(float(np.linalg.norm(right_vector)), np.finfo(float).tiny)
        step_residuals.append(float(np.linalg.norm(residual) / residual_scale))
        iteration_counts.append(len(residual_history))
        correction[index + 1, ..., 0] = solution[:point_count].reshape(
            points_y,
            points_x,
        )
        correction[index + 1, ..., 1] = solution[point_count:].reshape(
            points_y,
            points_x,
        )
        if progress_callback is not None:
            progress_callback(
                index + 1,
                reference.shape[0] - 1,
                iteration_counts[-1],
                step_residuals[-1],
            )

    closure = trapezoidal_diffusion_reaction_jacobian_action(
        reference,
        correction,
        time_values=time,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
    ).as_vector() + defect.as_vector()
    closure_scale = max(defect.euclidean_norm(), np.finfo(float).tiny)
    return DiffusionReactionCorrection(
        trajectory=correction,
        relative_closure_norm=float(np.linalg.norm(closure) / closure_scale),
        maximum_step_relative_residual=max(step_residuals, default=0.0),
        gmres_iterations=tuple(iteration_counts),
    )


def full_trajectory_geometric_medoid_index(
    candidate_trajectories: ArrayLike,
    *,
    time_values: ArrayLike,
    spacing_y: float,
    spacing_x: float,
) -> int:
    """Return the candidate minimizing summed physical trajectory distances."""

    candidates = _finite_float64(
        candidate_trajectories,
        name="candidate_trajectories",
    )
    if candidates.ndim != 5 or candidates.shape[-1] != 2:
        raise ValueError(
            "candidate_trajectories must have shape (candidate,time,y,x,2)"
        )
    if candidates.shape[0] < 1:
        raise ValueError("at least one candidate is required")
    time = _validate_time(time_values, expected_count=candidates.shape[1])
    time_weights = np.empty_like(time)
    steps = np.diff(time)
    time_weights[0] = 0.5 * steps[0]
    time_weights[-1] = 0.5 * steps[-1]
    if time.size > 2:
        time_weights[1:-1] = 0.5 * (steps[:-1] + steps[1:])
    totals = np.zeros(candidates.shape[0], dtype=np.float64)
    cell_area = spacing_y * spacing_x
    for left in range(candidates.shape[0]):
        for right in range(left + 1, candidates.shape[0]):
            difference = candidates[left] - candidates[right]
            squared = cell_area * np.sum(
                time_weights[:, None, None, None] * difference**2
            )
            distance = np.sqrt(max(float(squared), 0.0))
            totals[left] += distance
            totals[right] += distance
    return int(np.argmin(totals))


@dataclass(frozen=True)
class PDEBenchDiffusionReactionDiagnostics:
    """Truth-free scores produced by one shared propagated correction."""

    reference_candidate_index: int
    propagated_terminal_state: FloatArray
    propagated_scores: FloatArray
    raw_residual_scores: FloatArray
    correction_relative_closure_norm: float
    correction_maximum_step_relative_residual: float
    correction_gmres_iterations: tuple[int, ...]

    def __post_init__(self) -> None:
        state = _finite_float64(
            self.propagated_terminal_state,
            name="propagated_terminal_state",
        )
        propagated = _finite_float64(self.propagated_scores, name="propagated_scores")
        raw = _finite_float64(self.raw_residual_scores, name="raw_residual_scores")
        if state.ndim != 3 or state.shape[-1] != 2:
            raise ValueError("propagated_terminal_state must have shape (y,x,2)")
        if propagated.ndim != 1 or raw.shape != propagated.shape:
            raise ValueError("diagnostic scores must be matching vectors")
        if not 0 <= self.reference_candidate_index < propagated.size:
            raise ValueError("reference_candidate_index is out of range")
        object.__setattr__(self, "propagated_terminal_state", state.copy())
        object.__setattr__(self, "propagated_scores", propagated.copy())
        object.__setattr__(self, "raw_residual_scores", raw.copy())


def compute_pdebench_diffusion_reaction_diagnostics(
    candidate_trajectories: ArrayLike,
    *,
    initial_state: ArrayLike,
    time_values: ArrayLike,
    spacing_y: float,
    spacing_x: float,
    parameters: PDEBenchDiffusionReactionParameters = (
        PDEBenchDiffusionReactionParameters()
    ),
    relative_tolerance: float = 1.0e-10,
    absolute_tolerance: float = 1.0e-12,
    maximum_iterations: int = 100,
    progress_callback: Callable[[int, int, int, float], None] | None = None,
) -> PDEBenchDiffusionReactionDiagnostics:
    """Compute medoid, shared correction, propagated scores, and raw baseline."""

    candidates = _finite_float64(
        candidate_trajectories,
        name="candidate_trajectories",
    )
    if candidates.ndim != 5 or candidates.shape[-1] != 2:
        raise ValueError(
            "candidate_trajectories must have shape (candidate,time,y,x,2)"
        )
    time = _validate_time(time_values, expected_count=candidates.shape[1])
    initial = _finite_float64(initial_state, name="initial_state")
    if initial.shape != candidates.shape[2:]:
        raise ValueError("initial_state must match one candidate state")
    reference_index = full_trajectory_geometric_medoid_index(
        candidates,
        time_values=time,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
    )
    reference = candidates[reference_index]
    correction = solve_trapezoidal_linearized_correction(
        reference,
        initial_state=initial,
        time_values=time,
        spacing_y=spacing_y,
        spacing_x=spacing_x,
        parameters=parameters,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
        maximum_iterations=maximum_iterations,
        progress_callback=progress_callback,
    )
    propagated_terminal = reference[-1] + correction.trajectory[-1]
    cell_area = spacing_y * spacing_x
    propagated_scores = cell_area * np.sum(
        (candidates[:, -1] - propagated_terminal[None, ...]) ** 2,
        axis=(1, 2, 3),
    )
    raw_scores = np.empty(candidates.shape[0], dtype=np.float64)
    for index, candidate in enumerate(candidates):
        defect = trapezoidal_diffusion_reaction_defect(
            candidate,
            initial_state=initial,
            time_values=time,
            spacing_y=spacing_y,
            spacing_x=spacing_x,
            parameters=parameters,
        )
        raw_scores[index] = cell_area * (
            np.sum(defect.initial**2) + np.sum(defect.steps**2)
        )
    return PDEBenchDiffusionReactionDiagnostics(
        reference_candidate_index=reference_index,
        propagated_terminal_state=propagated_terminal,
        propagated_scores=propagated_scores,
        raw_residual_scores=raw_scores,
        correction_relative_closure_norm=correction.relative_closure_norm,
        correction_maximum_step_relative_residual=(
            correction.maximum_step_relative_residual
        ),
        correction_gmres_iterations=correction.gmres_iterations,
    )


def terminal_truth_losses(
    candidate_terminal_states: ArrayLike,
    truth_terminal_state: ArrayLike,
    *,
    spacing_y: float,
    spacing_x: float,
) -> FloatArray:
    """Return post-reveal physical squared terminal-state losses."""

    candidates = _finite_float64(
        candidate_terminal_states,
        name="candidate_terminal_states",
    )
    truth = _finite_float64(truth_terminal_state, name="truth_terminal_state")
    if candidates.ndim != 4 or candidates.shape[-1] != 2:
        raise ValueError("candidate_terminal_states must have shape (candidate,y,x,2)")
    if truth.shape != candidates.shape[1:]:
        raise ValueError("truth_terminal_state must match one candidate state")
    return spacing_y * spacing_x * np.sum(
        (candidates - truth[None, ...]) ** 2,
        axis=(1, 2, 3),
    )


__all__ = [
    "DiffusionReactionCorrection",
    "DiffusionReactionDefect",
    "PDEBenchDiffusionReactionParameters",
    "PDEBenchDiffusionReactionDiagnostics",
    "cell_centered_neumann_laplacian",
    "cell_centered_neumann_laplacian_matrix",
    "compute_pdebench_diffusion_reaction_diagnostics",
    "diffusion_reaction_rhs",
    "diffusion_reaction_rhs_jacobian_action",
    "full_trajectory_geometric_medoid_index",
    "solve_trapezoidal_linearized_correction",
    "terminal_truth_losses",
    "trapezoidal_diffusion_reaction_defect",
    "trapezoidal_diffusion_reaction_jacobian_action",
    "trapezoidal_jacobian_finite_difference_relative_error",
]
