"""Cross-grid diagnostics for finite-candidate Burgers ranking.

The routines in this module deliberately separate two questions:

``fixed_candidate``
    A trajectory frozen on a native grid is reconstructed by periodic
    band-limited interpolation.  Only the residual/Jacobian/metric grid
    changes.

``checkpoint_reevaluation``
    The same neural-operator checkpoint is queried on another grid, so the
    candidate itself may change.

All norms use physical quadrature weights.  The residual product norm is the
same ``IC + dt-weighted PDE`` norm used by :mod:`opproprank.selectors`.
The restricted stability diagnostics are empirical, task-relative quantities
on the trajectory directions induced by terminal candidate differences; they
are not advertised as full operator-norm certificates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg
from scipy.signal import resample

from opproprank.burgers import (
    BurgersDefect,
    PeriodicFourierGrid,
    TimeGrid,
    burgers_defect,
    burgers_jacobian_action,
    solve_linearized_correction,
)


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _finite_array(
    value: ArrayLike,
    *,
    name: str,
    ndim: int | None = None,
) -> FloatArray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real-valued")
    array = np.asarray(value, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def periodic_fourier_resample(
    values: ArrayLike,
    output_size: int,
) -> FloatArray:
    """Band-limited periodic interpolation along the final axis.

    SciPy's Fourier resampler handles the even-grid Nyquist split/join needed
    for exact real-valued periodic interpolation.  The output is explicitly
    coerced to float64 after checking that the input is finite and real.
    """

    array = _finite_array(values, name="values")
    if (
        isinstance(output_size, (bool, np.bool_))
        or not isinstance(output_size, (int, np.integer))
        or int(output_size) < 1
    ):
        raise ValueError("output_size must be a positive integer")
    resolved_size = int(output_size)
    if array.shape[-1] == resolved_size:
        return array.copy()
    interpolated = resample(array, resolved_size, axis=-1)
    interpolated = np.real_if_close(interpolated, tol=1000)
    if np.iscomplexobj(interpolated):
        raise FloatingPointError("periodic resampling produced complex output")
    result = np.asarray(interpolated, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("periodic resampling produced non-finite output")
    return result


def _validate_grid_pair(
    coarse_grid: PeriodicFourierGrid,
    fine_grid: PeriodicFourierGrid,
) -> None:
    scale = max(
        abs(coarse_grid.physical_length),
        abs(fine_grid.physical_length),
        1.0,
    )
    if not np.isclose(
        coarse_grid.physical_length,
        fine_grid.physical_length,
        rtol=0.0,
        atol=64.0 * np.finfo(np.float64).eps * scale,
    ):
        raise ValueError("coarse and fine grids have different physical lengths")
    if fine_grid.num_points < coarse_grid.num_points:
        raise ValueError("fine grid must not be smaller than coarse grid")


def defect_blocks(defect: BurgersDefect) -> FloatArray:
    """Return the full defect as ``(IC, PDE_1, ..., PDE_T)`` blocks."""

    return np.concatenate((defect.initial[None, :], defect.interior), axis=0)


def residual_product_inner(
    left: ArrayLike,
    right: ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> float:
    """IC plus ``dt dx`` PDE product inner product."""

    lhs = _finite_array(left, name="left residual", ndim=2)
    rhs = _finite_array(right, name="right residual", ndim=2)
    expected = (time_grid.physical.size, grid.num_points)
    if lhs.shape != expected or rhs.shape != expected:
        raise ValueError(f"residual blocks must have shape {expected}")
    weights = np.concatenate(
        (
            np.ones(1, dtype=np.float64),
            time_grid.physical_steps,
        )
    )
    return float(
        grid.physical_spacing
        * np.einsum("tn,t,tn->", lhs, weights, rhs, optimize=True)
    )


def residual_product_norm(
    values: ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> float:
    """Norm induced by :func:`residual_product_inner`."""

    squared = residual_product_inner(
        values,
        values,
        time_grid=time_grid,
        grid=grid,
    )
    return float(np.sqrt(max(0.0, squared)))


def trajectory_l2_inner(
    left: ArrayLike,
    right: ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> float:
    """Trapezoidal ``dt dx`` inner product for full trajectories."""

    lhs = _finite_array(left, name="left trajectory", ndim=2)
    rhs = _finite_array(right, name="right trajectory", ndim=2)
    expected = (time_grid.physical.size, grid.num_points)
    if lhs.shape != expected or rhs.shape != expected:
        raise ValueError(f"trajectories must have shape {expected}")
    time_weights = np.empty(time_grid.physical.size, dtype=np.float64)
    time_weights[0] = 0.5 * time_grid.physical_steps[0]
    time_weights[-1] = 0.5 * time_grid.physical_steps[-1]
    if time_weights.size > 2:
        time_weights[1:-1] = 0.5 * (
            time_grid.physical_steps[:-1]
            + time_grid.physical_steps[1:]
        )
    return float(
        grid.physical_spacing
        * np.einsum("tn,t,tn->", lhs, time_weights, rhs, optimize=True)
    )


def trajectory_l2_norm(
    values: ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> float:
    """Norm induced by :func:`trajectory_l2_inner`."""

    squared = trajectory_l2_inner(
        values,
        values,
        time_grid=time_grid,
        grid=grid,
    )
    return float(np.sqrt(max(0.0, squared)))


@dataclass(frozen=True)
class ComparisonSVD:
    """Metric SVD of terminal differences relative to candidate zero."""

    singular_values: FloatArray
    centered_singular_values: FloatArray
    rank: int
    absolute_tolerance: float
    basis: FloatArray
    normalized_coefficients: FloatArray


def terminal_comparison_svd(
    terminal_candidates: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
    relative_tolerance: float,
) -> ComparisonSVD:
    """Resolve the terminal comparison space in the physical ``L2`` metric.

    ``normalized_coefficients`` has shape ``(N-1, rank)``.  Applying these
    coefficients to candidate-minus-anchor differences gives terminal modes
    with unit, mutually orthogonal ``dx``-weighted norm.
    """

    candidates = _finite_array(
        terminal_candidates,
        name="terminal_candidates",
        ndim=2,
    )
    if candidates.shape[1] != grid.num_points or candidates.shape[0] < 1:
        raise ValueError("terminal candidate shape does not match the grid")
    if not np.isfinite(relative_tolerance) or not 0.0 <= relative_tolerance < 1.0:
        raise ValueError("relative_tolerance must lie in [0, 1)")
    differences = (candidates[1:] - candidates[0]).T
    if differences.shape[1] == 0:
        return ComparisonSVD(
            singular_values=np.empty(0, dtype=np.float64),
            centered_singular_values=np.empty(0, dtype=np.float64),
            rank=0,
            absolute_tolerance=0.0,
            basis=np.empty((grid.num_points, 0), dtype=np.float64),
            normalized_coefficients=np.empty((0, 0), dtype=np.float64),
        )
    whitened = np.sqrt(grid.physical_spacing) * differences
    centered = (candidates - np.mean(candidates, axis=0, keepdims=True)).T
    centered_singular_values = np.linalg.svd(
        np.sqrt(grid.physical_spacing) * centered,
        compute_uv=False,
    )[: differences.shape[1]]
    left, singular_values, right_transpose = np.linalg.svd(
        whitened,
        full_matrices=False,
    )
    largest = float(singular_values[0]) if singular_values.size else 0.0
    machine_tolerance = (
        largest * max(whitened.shape) * np.finfo(np.float64).eps
    )
    tolerance = max(machine_tolerance, relative_tolerance * largest)
    rank = int(np.count_nonzero(singular_values > tolerance))
    basis = left[:, :rank] / np.sqrt(grid.physical_spacing)
    if rank:
        coefficients = (
            right_transpose[:rank].T / singular_values[:rank][None, :]
        )
    else:
        coefficients = np.empty((differences.shape[1], 0), dtype=np.float64)
    return ComparisonSVD(
        singular_values=np.asarray(singular_values, dtype=np.float64),
        centered_singular_values=np.asarray(
            centered_singular_values,
            dtype=np.float64,
        ),
        rank=rank,
        absolute_tolerance=float(tolerance),
        basis=np.asarray(basis, dtype=np.float64),
        normalized_coefficients=np.asarray(coefficients, dtype=np.float64),
    )


def comparison_principal_angles(
    coarse_basis: ArrayLike,
    fine_basis: ArrayLike,
    *,
    coarse_grid: PeriodicFourierGrid,
    fine_grid: PeriodicFourierGrid,
) -> dict[str, Any]:
    """Compare two terminal spaces after lifting into the fine grid."""

    coarse = _finite_array(coarse_basis, name="coarse_basis", ndim=2)
    fine = _finite_array(fine_basis, name="fine_basis", ndim=2)
    if coarse.shape[0] != coarse_grid.num_points:
        raise ValueError("coarse basis does not match coarse grid")
    if fine.shape[0] != fine_grid.num_points:
        raise ValueError("fine basis does not match fine grid")
    _validate_grid_pair(coarse_grid, fine_grid)
    coarse_lift = periodic_fourier_resample(
        coarse.T,
        fine_grid.num_points,
    ).T
    coarse_whitened = np.sqrt(fine_grid.physical_spacing) * coarse_lift
    fine_whitened = np.sqrt(fine_grid.physical_spacing) * fine

    def orthonormal_columns(matrix: FloatArray) -> FloatArray:
        if matrix.shape[1] == 0:
            return np.empty((matrix.shape[0], 0), dtype=np.float64)
        left, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
        threshold = (
            float(singular_values[0])
            * max(matrix.shape)
            * np.finfo(np.float64).eps
            if singular_values.size
            else 0.0
        )
        rank = int(np.count_nonzero(singular_values > threshold))
        return left[:, :rank]

    coarse_q = orthonormal_columns(coarse_whitened)
    fine_q = orthonormal_columns(fine_whitened)
    shared = min(coarse_q.shape[1], fine_q.shape[1])
    if shared:
        cosines = np.linalg.svd(
            coarse_q.T @ fine_q,
            compute_uv=False,
        )
        cosines = np.clip(cosines[:shared], 0.0, 1.0)
        cosines[np.isclose(
            cosines,
            1.0,
            rtol=0.0,
            atol=256.0 * np.finfo(np.float64).eps,
        )] = 1.0
        angles = np.arccos(cosines)
    else:
        angles = np.empty(0, dtype=np.float64)
    if coarse_q.shape[1] != fine_q.shape[1]:
        angles = np.concatenate(
            (
                angles,
                np.full(
                    abs(coarse_q.shape[1] - fine_q.shape[1]),
                    0.5 * np.pi,
                    dtype=np.float64,
                ),
            )
        )
    max_angle = float(np.max(angles)) if angles.size else 0.0
    return {
        "coarse_rank_after_lift": int(coarse_q.shape[1]),
        "fine_rank": int(fine_q.shape[1]),
        "principal_angles_radians": angles.tolist(),
        "principal_angles_degrees": np.rad2deg(angles).tolist(),
        "maximum_angle_degrees": float(np.rad2deg(max_angle)),
        "projector_distance_2": float(np.sin(max_angle)),
    }


def _gram(
    vectors: FloatArray,
    *,
    inner_product: Any,
) -> FloatArray:
    count = vectors.shape[0]
    result = np.empty((count, count), dtype=np.float64)
    for left in range(count):
        for right in range(left, count):
            value = float(inner_product(vectors[left], vectors[right]))
            result[left, right] = value
            result[right, left] = value
    return 0.5 * (result + result.T)


@dataclass(frozen=True)
class CSRGridAudit:
    """Truth-free CSR-P and restricted-stability state for one sample/grid."""

    scores: FloatArray
    ordering: IntArray
    score_gap: float
    comparison: ComparisonSVD
    reference_trajectory: FloatArray
    reference_defect_blocks: FloatArray
    correction_trajectory: FloatArray
    estimated_terminal_truth: FloatArray
    comparison_modes: FloatArray
    jacobian_mode_actions: FloatArray
    restricted: dict[str, Any]
    relative_linear_residual: float
    linear_iterations: int


def csr_grid_audit(
    candidate_trajectories: ArrayLike,
    *,
    initial_state: ArrayLike,
    viscosity: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    forcing: ArrayLike | None,
    rank_relative_tolerance: float,
    linear_relative_tolerance: float,
    maximum_iterations: int,
) -> CSRGridAudit:
    """Run one shared correction and task-restricted stability audit."""

    candidates = _finite_array(
        candidate_trajectories,
        name="candidate_trajectories",
        ndim=3,
    )
    expected = (time_grid.physical.size, grid.num_points)
    if candidates.shape[0] < 2 or candidates.shape[1:] != expected:
        raise ValueError(
            "candidate trajectories must contain at least two candidates "
            f"with shape {expected}"
        )
    initial = _finite_array(initial_state, name="initial_state", ndim=1)
    if initial.shape != (grid.num_points,):
        raise ValueError("initial state does not match the grid")
    forcing_array = (
        None
        if forcing is None
        else _finite_array(forcing, name="forcing", ndim=2)
    )
    if forcing_array is not None and forcing_array.shape != expected:
        raise ValueError("forcing does not match the requested grid")

    reference = np.mean(candidates, axis=0)
    defect = burgers_defect(
        reference,
        initial_state=initial,
        viscosity=float(viscosity),
        time_grid=time_grid,
        grid=grid,
        forcing=forcing_array,
    )
    correction = solve_linearized_correction(
        reference,
        initial_state=initial,
        viscosity=float(viscosity),
        time_grid=time_grid,
        grid=grid,
        forcing=forcing_array,
        relative_tolerance=linear_relative_tolerance,
        maximum_iterations=maximum_iterations,
    )
    estimated_truth = reference[-1] + correction.trajectory[-1]
    comparison = terminal_comparison_svd(
        candidates[:, -1],
        grid=grid,
        relative_tolerance=rank_relative_tolerance,
    )
    anchor = candidates[0, -1]
    terminal_differences = candidates[:, -1] - anchor[None, :]
    terminal_norms = (
        grid.physical_spacing
        * np.einsum(
            "ni,ni->n",
            terminal_differences,
            terminal_differences,
            optimize=True,
        )
    )
    linear_terms = (
        grid.physical_spacing
        * terminal_differences
        @ (estimated_truth - anchor)
    )
    scores = np.asarray(terminal_norms - 2.0 * linear_terms, dtype=np.float64)
    ordering = np.argsort(scores, kind="stable").astype(np.int64)
    score_gap = float(scores[ordering[1]] - scores[ordering[0]])

    full_differences = candidates[1:] - candidates[0]
    if comparison.rank:
        modes = np.einsum(
            "mtn,mr->rtn",
            full_differences,
            comparison.normalized_coefficients,
            optimize=True,
        )
        jacobian_actions = np.stack(
            [
                defect_blocks(
                    burgers_jacobian_action(
                        reference,
                        mode,
                        viscosity=float(viscosity),
                        time_grid=time_grid,
                        grid=grid,
                    )
                )
                for mode in modes
            ],
            axis=0,
        )
        state_gram = _gram(
            modes,
            inner_product=lambda left, right: trajectory_l2_inner(
                left,
                right,
                time_grid=time_grid,
                grid=grid,
            ),
        )
        residual_gram = _gram(
            jacobian_actions,
            inner_product=lambda left, right: residual_product_inner(
                left,
                right,
                time_grid=time_grid,
                grid=grid,
            ),
        )
        state_eigenvalues = np.linalg.eigvalsh(state_gram)
        residual_eigenvalues = np.linalg.eigvalsh(residual_gram)
        scale_state = max(float(np.max(state_eigenvalues)), 1.0)
        scale_residual = max(float(np.max(residual_eigenvalues)), 1.0)
        state_floor = (
            1024.0 * np.finfo(np.float64).eps * scale_state
        )
        residual_floor = (
            1024.0 * np.finfo(np.float64).eps * scale_residual
        )
        if (
            float(np.min(state_eigenvalues)) <= state_floor
            or float(np.min(residual_eigenvalues)) <= residual_floor
        ):
            generalized = np.full(
                comparison.rank,
                np.nan,
                dtype=np.float64,
            )
            residual_singular = np.sqrt(
                np.maximum(residual_eigenvalues, 0.0)
            )
            decoder_gain = None
            restricted_condition = None
            status = "RANK_DEFICIENT_RESTRICTED_GRAM"
        else:
            generalized = np.sqrt(
                np.maximum(
                    linalg.eigvalsh(residual_gram, state_gram),
                    0.0,
                )
            )
            residual_singular = np.sqrt(residual_eigenvalues)
            decoder_gain = float(1.0 / np.min(residual_singular))
            restricted_condition = float(
                np.max(generalized) / np.min(generalized)
            )
            status = "OK"
        restricted = {
            "status": status,
            "definition": (
                "retained terminal-comparison-induced trajectory span; "
                "terminal modes are dx-L2 orthonormal and terminal-null "
                "candidate directions are excluded"
            ),
            "rank": comparison.rank,
            "state_gram_eigenvalues": state_eigenvalues.tolist(),
            "residual_gram_eigenvalues": residual_eigenvalues.tolist(),
            "task_normalized_residual_singular_values": (
                residual_singular.tolist()
            ),
            "restricted_jacobian_singular_values": generalized.tolist(),
            "restricted_jacobian_min_gain": (
                None
                if np.any(~np.isfinite(generalized))
                else float(np.min(generalized))
            ),
            "restricted_jacobian_max_gain": (
                None
                if np.any(~np.isfinite(generalized))
                else float(np.max(generalized))
            ),
            "restricted_jacobian_condition": restricted_condition,
            "restricted_task_decoder_gain": decoder_gain,
        }
    else:
        modes = np.empty(
            (0, time_grid.physical.size, grid.num_points),
            dtype=np.float64,
        )
        jacobian_actions = modes.copy()
        restricted = {
            "status": "EMPTY_COMPARISON_SPACE",
            "definition": (
                "retained terminal-comparison-induced trajectory span; "
                "terminal modes are dx-L2 orthonormal and terminal-null "
                "candidate directions are excluded"
            ),
            "rank": 0,
            "state_gram_eigenvalues": [],
            "residual_gram_eigenvalues": [],
            "task_normalized_residual_singular_values": [],
            "restricted_jacobian_singular_values": [],
            "restricted_jacobian_min_gain": None,
            "restricted_jacobian_max_gain": None,
            "restricted_jacobian_condition": None,
            "restricted_task_decoder_gain": None,
        }

    return CSRGridAudit(
        scores=scores,
        ordering=ordering,
        score_gap=score_gap,
        comparison=comparison,
        reference_trajectory=np.asarray(reference, dtype=np.float64),
        reference_defect_blocks=defect_blocks(defect),
        correction_trajectory=np.asarray(
            correction.trajectory,
            dtype=np.float64,
        ),
        estimated_terminal_truth=np.asarray(
            estimated_truth,
            dtype=np.float64,
        ),
        comparison_modes=np.asarray(modes, dtype=np.float64),
        jacobian_mode_actions=np.asarray(
            jacobian_actions,
            dtype=np.float64,
        ),
        restricted=restricted,
        relative_linear_residual=float(
            correction.relative_linear_residual
        ),
        linear_iterations=int(sum(correction.iterations_per_step)),
    )


def residual_mismatch(
    coarse_blocks: ArrayLike,
    fine_blocks: ArrayLike,
    *,
    time_grid: TimeGrid,
    coarse_grid: PeriodicFourierGrid,
    fine_grid: PeriodicFourierGrid,
) -> dict[str, float]:
    """Compare residuals after lifting the coarse residual to the fine grid."""

    coarse = _finite_array(coarse_blocks, name="coarse_blocks", ndim=2)
    fine = _finite_array(fine_blocks, name="fine_blocks", ndim=2)
    _validate_grid_pair(coarse_grid, fine_grid)
    expected_time = time_grid.physical.size
    if coarse.shape != (expected_time, coarse_grid.num_points):
        raise ValueError("coarse residual blocks do not match the coarse grid")
    if fine.shape != (expected_time, fine_grid.num_points):
        raise ValueError("fine residual blocks do not match the fine grid")
    coarse_lift = periodic_fourier_resample(coarse, fine_grid.num_points)
    difference = coarse_lift - fine
    absolute = residual_product_norm(
        difference,
        time_grid=time_grid,
        grid=fine_grid,
    )
    reference = residual_product_norm(
        fine,
        time_grid=time_grid,
        grid=fine_grid,
    )
    return {
        "absolute": absolute,
        "relative_to_fine": float(
            absolute / max(reference, np.finfo(np.float64).tiny)
        ),
        "fine_residual_norm": reference,
    }


def jacobian_mode_mismatch(
    coarse_actions: ArrayLike,
    fine_actions: ArrayLike,
    fine_modes: ArrayLike,
    *,
    time_grid: TimeGrid,
    coarse_grid: PeriodicFourierGrid,
    fine_grid: PeriodicFourierGrid,
) -> dict[str, Any]:
    """Restricted Jacobian mismatch on aligned comparison-induced modes.

    The reported ``epsilon_J_restricted_max`` is the operator norm on the
    entire retained span, computed from generalized Gram eigenvalues.  It is
    therefore invariant to rotations of the supplied mode basis; the
    per-mode ratios are retained only as descriptive probes.
    """

    coarse = _finite_array(
        coarse_actions,
        name="coarse_actions",
        ndim=3,
    )
    fine = _finite_array(fine_actions, name="fine_actions", ndim=3)
    modes = _finite_array(fine_modes, name="fine_modes", ndim=3)
    if coarse.shape[0] != fine.shape[0] or fine.shape[0] != modes.shape[0]:
        raise ValueError("comparison mode counts do not agree")
    expected_time = time_grid.physical.size
    if coarse.shape[1:] != (expected_time, coarse_grid.num_points):
        raise ValueError("coarse actions do not match coarse grid")
    if fine.shape[1:] != (expected_time, fine_grid.num_points):
        raise ValueError("fine actions do not match fine grid")
    if modes.shape[1:] != (expected_time, fine_grid.num_points):
        raise ValueError("fine modes do not match fine grid")
    _validate_grid_pair(coarse_grid, fine_grid)
    coarse_lift = periodic_fourier_resample(
        coarse,
        fine_grid.num_points,
    )
    differences = coarse_lift - fine
    absolute: list[float] = []
    relative_action: list[float] = []
    normalized_operator: list[float] = []
    for index in range(fine.shape[0]):
        difference = differences[index]
        difference_norm = residual_product_norm(
            difference,
            time_grid=time_grid,
            grid=fine_grid,
        )
        action_norm = residual_product_norm(
            fine[index],
            time_grid=time_grid,
            grid=fine_grid,
        )
        mode_norm = trajectory_l2_norm(
            modes[index],
            time_grid=time_grid,
            grid=fine_grid,
        )
        absolute.append(difference_norm)
        relative_action.append(
            difference_norm / max(action_norm, np.finfo(float).tiny)
        )
        normalized_operator.append(
            difference_norm / max(mode_norm, np.finfo(float).tiny)
        )
    if fine.shape[0]:
        difference_gram = _gram(
            differences,
            inner_product=lambda left, right: residual_product_inner(
                left,
                right,
                time_grid=time_grid,
                grid=fine_grid,
            ),
        )
        mode_gram = _gram(
            modes,
            inner_product=lambda left, right: trajectory_l2_inner(
                left,
                right,
                time_grid=time_grid,
                grid=fine_grid,
            ),
        )
        action_gram = _gram(
            fine,
            inner_product=lambda left, right: residual_product_inner(
                left,
                right,
                time_grid=time_grid,
                grid=fine_grid,
            ),
        )

        def generalized_maximum(
            numerator: FloatArray,
            denominator: FloatArray,
            *,
            label: str,
            allow_rank_deficient: bool = False,
        ) -> float | None:
            denominator_eigenvalues = np.linalg.eigvalsh(denominator)
            floor = (
                2048.0
                * np.finfo(np.float64).eps
                * max(float(np.max(denominator_eigenvalues)), 1.0)
            )
            if float(np.min(denominator_eigenvalues)) <= floor:
                if allow_rank_deficient:
                    return None
                raise FloatingPointError(
                    f"{label} Gram matrix is numerically rank deficient"
                )
            eigenvalues = linalg.eigvalsh(numerator, denominator)
            return float(np.sqrt(max(float(np.max(eigenvalues)), 0.0)))

        restricted_norm = generalized_maximum(
            difference_gram,
            mode_gram,
            label="comparison-mode",
        )
        relative_action_supremum = generalized_maximum(
            difference_gram,
            action_gram,
            label="fine-action",
            allow_rank_deficient=True,
        )
        relative_action_status = (
            "OK"
            if relative_action_supremum is not None
            else "UNDEFINED_RANK_DEFICIENT_FINE_ACTION_GRAM"
        )
    else:
        restricted_norm = 0.0
        relative_action_supremum = 0.0
        relative_action_status = "EMPTY_COMPARISON_SPACE"
    return {
        "mode_count": int(fine.shape[0]),
        "absolute_by_mode": absolute,
        "relative_to_fine_action_by_mode": relative_action,
        "operator_normalized_by_mode": normalized_operator,
        "epsilon_J_probe_max": (
            0.0 if not normalized_operator else float(max(normalized_operator))
        ),
        "relative_action_probe_max": (
            0.0 if not relative_action else float(max(relative_action))
        ),
        "epsilon_J_restricted_max": restricted_norm,
        "relative_action_max": relative_action_supremum,
        "relative_action_status": relative_action_status,
    }


def comparison_mode_jacobian_actions(
    candidate_trajectories: ArrayLike,
    reference_trajectory: ArrayLike,
    normalized_coefficients: ArrayLike,
    *,
    viscosity: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> tuple[FloatArray, FloatArray]:
    """Apply a Jacobian to candidate-difference modes with fixed coefficients.

    Passing the *same* coefficient matrix at two grids avoids comparing SVD
    bases that differ only by sign or by a rotation inside a clustered
    singular subspace.
    """

    candidates = _finite_array(
        candidate_trajectories,
        name="candidate_trajectories",
        ndim=3,
    )
    reference = _finite_array(
        reference_trajectory,
        name="reference_trajectory",
        ndim=2,
    )
    coefficients = _finite_array(
        normalized_coefficients,
        name="normalized_coefficients",
        ndim=2,
    )
    expected = (time_grid.physical.size, grid.num_points)
    if (
        candidates.shape[0] < 2
        or candidates.shape[1:] != expected
        or reference.shape != expected
        or coefficients.shape[0] != candidates.shape[0] - 1
    ):
        raise ValueError("candidate/reference/coefficient shapes do not agree")
    differences = candidates[1:] - candidates[0]
    modes = np.einsum(
        "mtn,mr->rtn",
        differences,
        coefficients,
        optimize=True,
    )
    actions = np.stack(
        [
            defect_blocks(
                burgers_jacobian_action(
                    reference,
                    mode,
                    viscosity=float(viscosity),
                    time_grid=time_grid,
                    grid=grid,
                )
            )
            for mode in modes
        ],
        axis=0,
    ) if modes.shape[0] else np.empty_like(modes)
    return (
        np.asarray(modes, dtype=np.float64),
        np.asarray(actions, dtype=np.float64),
    )


def correction_probe_jacobian_mismatch(
    *,
    coarse_reference: ArrayLike,
    fine_reference: ArrayLike,
    fine_correction: ArrayLike,
    viscosity: float,
    time_grid: TimeGrid,
    coarse_grid: PeriodicFourierGrid,
    fine_grid: PeriodicFourierGrid,
) -> dict[str, float]:
    """Jacobian commutator on the fine shared-correction direction."""

    coarse_ref = _finite_array(
        coarse_reference,
        name="coarse_reference",
        ndim=2,
    )
    fine_ref = _finite_array(
        fine_reference,
        name="fine_reference",
        ndim=2,
    )
    fine_delta = _finite_array(
        fine_correction,
        name="fine_correction",
        ndim=2,
    )
    _validate_grid_pair(coarse_grid, fine_grid)
    coarse_delta = periodic_fourier_resample(
        fine_delta,
        coarse_grid.num_points,
    )
    coarse_action = defect_blocks(
        burgers_jacobian_action(
            coarse_ref,
            coarse_delta,
            viscosity=float(viscosity),
            time_grid=time_grid,
            grid=coarse_grid,
        )
    )
    fine_action = defect_blocks(
        burgers_jacobian_action(
            fine_ref,
            fine_delta,
            viscosity=float(viscosity),
            time_grid=time_grid,
            grid=fine_grid,
        )
    )
    coarse_lift = periodic_fourier_resample(
        coarse_action,
        fine_grid.num_points,
    )
    difference_norm = residual_product_norm(
        coarse_lift - fine_action,
        time_grid=time_grid,
        grid=fine_grid,
    )
    action_norm = residual_product_norm(
        fine_action,
        time_grid=time_grid,
        grid=fine_grid,
    )
    direction_norm = trajectory_l2_norm(
        fine_delta,
        time_grid=time_grid,
        grid=fine_grid,
    )
    return {
        "absolute": difference_norm,
        "relative_to_fine_action": float(
            difference_norm / max(action_norm, np.finfo(float).tiny)
        ),
        "operator_normalized": float(
            difference_norm / max(direction_norm, np.finfo(float).tiny)
        ),
    }


def candidate_change_metrics(
    native_candidates: ArrayLike,
    fixed_candidates: ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> dict[str, FloatArray]:
    """Measure same-checkpoint changes relative to lifted native-grid output."""

    native = _finite_array(
        native_candidates,
        name="native_candidates",
        ndim=3,
    )
    fixed = _finite_array(
        fixed_candidates,
        name="fixed_candidates",
        ndim=3,
    )
    if native.shape != fixed.shape:
        raise ValueError("native and fixed candidate arrays must match")
    candidate_count = native.shape[0]
    terminal_absolute = np.empty(candidate_count, dtype=np.float64)
    terminal_relative = np.empty(candidate_count, dtype=np.float64)
    trajectory_absolute = np.empty(candidate_count, dtype=np.float64)
    trajectory_relative = np.empty(candidate_count, dtype=np.float64)
    for index in range(candidate_count):
        terminal_difference = native[index, -1] - fixed[index, -1]
        terminal_absolute[index] = np.sqrt(
            grid.physical_spacing
            * float(terminal_difference @ terminal_difference)
        )
        fixed_terminal_norm = np.sqrt(
            grid.physical_spacing
            * float(fixed[index, -1] @ fixed[index, -1])
        )
        terminal_relative[index] = terminal_absolute[index] / max(
            fixed_terminal_norm,
            np.finfo(float).tiny,
        )
        trajectory_difference = native[index] - fixed[index]
        trajectory_absolute[index] = trajectory_l2_norm(
            trajectory_difference,
            time_grid=time_grid,
            grid=grid,
        )
        fixed_trajectory_norm = trajectory_l2_norm(
            fixed[index],
            time_grid=time_grid,
            grid=grid,
        )
        trajectory_relative[index] = trajectory_absolute[index] / max(
            fixed_trajectory_norm,
            np.finfo(float).tiny,
        )
    return {
        "terminal_absolute": terminal_absolute,
        "terminal_relative": terminal_relative,
        "trajectory_absolute": trajectory_absolute,
        "trajectory_relative": trajectory_relative,
    }


def terminal_squared_losses(
    terminal_truth: ArrayLike,
    terminal_candidates: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
) -> FloatArray:
    """Physical ``dx``-weighted terminal squared losses."""

    truth = _finite_array(terminal_truth, name="terminal_truth", ndim=1)
    candidates = _finite_array(
        terminal_candidates,
        name="terminal_candidates",
        ndim=2,
    )
    if truth.shape != (grid.num_points,) or candidates.shape[1] != grid.num_points:
        raise ValueError("terminal truth/candidates do not match the grid")
    errors = candidates - truth[None, :]
    return np.asarray(
        grid.physical_spacing
        * np.einsum("ni,ni->n", errors, errors, optimize=True),
        dtype=np.float64,
    )


def pair_gap_matrix(losses: ArrayLike) -> FloatArray:
    """Return ``gap[i,j] = loss[j] - loss[i]``."""

    values = _finite_array(losses, name="losses", ndim=1)
    return values[None, :] - values[:, None]


__all__ = [
    "CSRGridAudit",
    "ComparisonSVD",
    "candidate_change_metrics",
    "comparison_mode_jacobian_actions",
    "comparison_principal_angles",
    "correction_probe_jacobian_mismatch",
    "csr_grid_audit",
    "defect_blocks",
    "jacobian_mode_mismatch",
    "pair_gap_matrix",
    "periodic_fourier_resample",
    "residual_mismatch",
    "residual_product_inner",
    "residual_product_norm",
    "terminal_comparison_svd",
    "terminal_squared_losses",
    "trajectory_l2_inner",
    "trajectory_l2_norm",
]
