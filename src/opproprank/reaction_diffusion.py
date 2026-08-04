r"""Auditable finite-difference contracts for a 2D cubic reaction--diffusion PDE.

The continuous problem on ``(0, L)^2`` is

.. math::

    -\nabla\cdot(a\nabla u) + \lambda u + \gamma u^3 = f,
    \qquad u|_{\partial\Omega}=0.

States include boundary nodes.  The complete residual has the same array
shape: boundary entries are the Dirichlet defect and interior entries are the
conservative variable-coefficient finite-difference PDE defect.  This makes a
missing-boundary residual impossible to hide behind an interior-only API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import resource
import time

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RectBivariateSpline
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


FloatArray = NDArray[np.float64]


def _allowed_complete_linear_residual(
    relative_tolerance: float,
    preconditioner_kind: str,
    *,
    allowance_factor: float | None = None,
) -> float:
    # Sparse CSR matvec (used by CG) and the independent stencil action (used
    # by the complete residual audit) accumulate the same large diffusion
    # terms in a different order.  At 511^2 points their float64 disagreement
    # can sit just above 10*rtol even after solving CG to 0.1*rtol.  This is an
    # audit allowance only: it neither changes CG's requested/actual target
    # nor the returned correction.
    factor = (
        float(allowance_factor)
        if allowance_factor is not None
        else (32.0 if preconditioner_kind.startswith("pyamg_") else 10.0)
    )
    return max(factor * relative_tolerance, 4096.0 * np.finfo(np.float64).eps)


def _restore_reaction_diffusion_error(
    error_type: type[RuntimeError],
    message: str,
    diagnostics: dict[str, object],
) -> RuntimeError:
    return error_type(message, diagnostics=diagnostics)


def _process_peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class ReactionDiffusionLinearSolveError(RuntimeError):
    """Linear-solve failure carrying JSON-serializable diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        diagnostics: dict[str, object],
    ) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (
            _restore_reaction_diffusion_error,
            (type(self), str(self), self.diagnostics),
        )


class ReactionDiffusionNonlinearSolveError(RuntimeError):
    """Newton failure carrying the completed trajectory and failure state."""

    def __init__(
        self,
        message: str,
        *,
        diagnostics: dict[str, object],
    ) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (
            _restore_reaction_diffusion_error,
            (type(self), str(self), self.diagnostics),
        )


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


@dataclass(frozen=True)
class DirichletGrid2D:
    """Uniform square grid with explicit boundary nodes."""

    interior_points: int
    physical_length: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.interior_points, (bool, np.bool_))
            or not isinstance(self.interior_points, (int, np.integer))
            or int(self.interior_points) < 2
        ):
            raise ValueError("interior_points must be an integer at least two")
        if not np.isfinite(self.physical_length) or self.physical_length <= 0.0:
            raise ValueError("physical_length must be finite and positive")

    @property
    def total_points(self) -> int:
        return int(self.interior_points) + 2

    @property
    def physical_spacing(self) -> float:
        return float(self.physical_length / (int(self.interior_points) + 1))

    @property
    def physical_points(self) -> FloatArray:
        return np.linspace(
            0.0,
            self.physical_length,
            self.total_points,
            dtype=np.float64,
        )

    @property
    def boundary_mask(self) -> NDArray[np.bool_]:
        mask = np.zeros(
            (self.total_points, self.total_points),
            dtype=np.bool_,
        )
        mask[0, :] = True
        mask[-1, :] = True
        mask[:, 0] = True
        mask[:, -1] = True
        return mask

    @property
    def interior_mask(self) -> NDArray[np.bool_]:
        return ~self.boundary_mask

    @property
    def quadrature_weights(self) -> FloatArray:
        """Tensor-product trapezoidal weights for output-space ``L2``."""

        one_dimensional = np.ones(self.total_points, dtype=np.float64)
        one_dimensional[[0, -1]] = 0.5
        return (
            self.physical_spacing**2
            * np.outer(one_dimensional, one_dimensional)
        )

    @property
    def residual_weights(self) -> FloatArray:
        """Boundary ``ds`` plus interior ``dx`` product weights."""

        weights = np.full(
            (self.total_points, self.total_points),
            self.physical_spacing**2,
            dtype=np.float64,
        )
        weights[self.boundary_mask] = self.physical_spacing
        return weights


def _validate_field(
    values: ArrayLike,
    grid: DirichletGrid2D,
    *,
    name: str,
) -> FloatArray:
    field = _finite_array(values, name=name, ndim=2)
    expected = (grid.total_points, grid.total_points)
    if field.shape != expected:
        raise ValueError(f"{name} must have shape {expected}")
    return field


def _validate_parameters(
    *,
    reaction_linear: float,
    reaction_cubic: float,
) -> None:
    if not np.isfinite(reaction_linear) or reaction_linear <= 0.0:
        raise ValueError("reaction_linear must be finite and positive")
    if not np.isfinite(reaction_cubic) or reaction_cubic <= 0.0:
        raise ValueError("reaction_cubic must be finite and positive")


def _harmonic_mean(left: FloatArray, right: FloatArray) -> FloatArray:
    denominator = left + right
    if np.any(denominator <= 0.0):
        raise ValueError("coefficient face denominator must be positive")
    return 2.0 * left * right / denominator


def _face_coefficients(
    coefficient: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    center = coefficient[1:-1, 1:-1]
    east = _harmonic_mean(center, coefficient[2:, 1:-1])
    west = _harmonic_mean(center, coefficient[:-2, 1:-1])
    north = _harmonic_mean(center, coefficient[1:-1, 2:])
    south = _harmonic_mean(center, coefficient[1:-1, :-2])
    return east, west, north, south


def _negative_divergence(
    state: FloatArray,
    coefficient: FloatArray,
    *,
    grid: DirichletGrid2D,
) -> FloatArray:
    center = state[1:-1, 1:-1]
    east, west, north, south = _face_coefficients(coefficient)
    divergence = (
        east * (state[2:, 1:-1] - center)
        - west * (center - state[:-2, 1:-1])
        + north * (state[1:-1, 2:] - center)
        - south * (center - state[1:-1, :-2])
    ) / grid.physical_spacing**2
    return np.asarray(-divergence, dtype=np.float64)


def reaction_diffusion_residual(
    state: ArrayLike,
    *,
    coefficient: ArrayLike,
    forcing: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
) -> FloatArray:
    """Evaluate the complete boundary-plus-interior nonlinear defect."""

    values = _validate_field(state, grid, name="state")
    diffusivity = _validate_field(coefficient, grid, name="coefficient")
    right_hand_side = _validate_field(forcing, grid, name="forcing")
    if np.any(diffusivity <= 0.0):
        raise ValueError("coefficient must be strictly positive")
    _validate_parameters(
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
    )

    residual = np.zeros_like(values)
    residual[grid.boundary_mask] = values[grid.boundary_mask]
    interior = values[1:-1, 1:-1]
    residual[1:-1, 1:-1] = (
        _negative_divergence(values, diffusivity, grid=grid)
        + reaction_linear * interior
        + reaction_cubic * interior**3
        - right_hand_side[1:-1, 1:-1]
    )
    return residual


def _truth_reaction_diffusion_residual(
    state: ArrayLike,
    *,
    coefficient: ArrayLike,
    forcing: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
) -> FloatArray:
    """Evaluate the frozen discrete residual with extended accumulation.

    The returned field remains float64.  Only the cancellation-prone stencil
    arithmetic is accumulated in ``longdouble`` so late Newton iterates can be
    judged against the existing nonlinear tolerance instead of a float64
    evaluation floor.  Candidate diagnostics continue to use the frozen
    public float64 residual path above.
    """

    if np.iscomplexobj(state):
        raise ValueError("state must be real-valued")
    raw_state = np.asarray(state)
    expected = (grid.total_points, grid.total_points)
    if raw_state.shape != expected:
        raise ValueError(f"state must have shape {expected}")
    if not np.all(np.isfinite(raw_state)):
        raise ValueError("state must contain only finite values")
    diffusivity = _validate_field(coefficient, grid, name="coefficient")
    right_hand_side = _validate_field(forcing, grid, name="forcing")
    if np.any(diffusivity <= 0.0):
        raise ValueError("coefficient must be strictly positive")
    _validate_parameters(
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
    )
    extended = np.longdouble
    state_ld = np.asarray(raw_state, dtype=extended)
    coefficient_ld = np.asarray(diffusivity, dtype=extended)
    forcing_ld = np.asarray(right_hand_side, dtype=extended)
    center = state_ld[1:-1, 1:-1]
    east, west, north, south = _face_coefficients(coefficient_ld)
    divergence = (
        east * (state_ld[2:, 1:-1] - center)
        - west * (center - state_ld[:-2, 1:-1])
        + north * (state_ld[1:-1, 2:] - center)
        - south * (center - state_ld[1:-1, :-2])
    ) / extended(grid.physical_spacing) ** 2
    residual = np.zeros_like(state_ld)
    residual[grid.boundary_mask] = state_ld[grid.boundary_mask]
    residual[1:-1, 1:-1] = (
        -divergence
        + extended(reaction_linear) * center
        + extended(reaction_cubic) * center**3
        - forcing_ld[1:-1, 1:-1]
    )
    return np.asarray(residual, dtype=np.float64)


def reaction_diffusion_residual_scores(
    states: ArrayLike,
    *,
    coefficient: ArrayLike,
    forcing: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
) -> FloatArray:
    """Return squared residual-product norms for a batch of states."""

    values = np.asarray(states, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("states must contain only finite float64 values")
    expected = (grid.interior_points + 2, grid.interior_points + 2)
    if values.ndim != 3 or values.shape[1:] != expected:
        raise ValueError(f"states must have shape (batch, {expected[0]}, {expected[1]})")
    diffusivity = _validate_field(coefficient, grid, name="coefficient")
    right_hand_side = _validate_field(forcing, grid, name="forcing")
    if np.any(diffusivity <= 0.0):
        raise ValueError("coefficient must be strictly positive")
    _validate_parameters(
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
    )

    center = values[:, 1:-1, 1:-1]
    east, west, north, south = _face_coefficients(diffusivity)
    negative_divergence = -(
        east[None, :, :] * (values[:, 2:, 1:-1] - center)
        - west[None, :, :] * (center - values[:, :-2, 1:-1])
        + north[None, :, :] * (values[:, 1:-1, 2:] - center)
        - south[None, :, :] * (center - values[:, 1:-1, :-2])
    ) / grid.physical_spacing**2
    residual = np.zeros_like(values)
    residual[:, :, 0] = values[:, :, 0]
    residual[:, :, -1] = values[:, :, -1]
    residual[:, 0, 1:-1] = values[:, 0, 1:-1]
    residual[:, -1, 1:-1] = values[:, -1, 1:-1]
    residual[:, 1:-1, 1:-1] = (
        negative_divergence
        + reaction_linear * center
        + reaction_cubic * center**3
        - right_hand_side[None, 1:-1, 1:-1]
    )
    return np.asarray(
        np.sum(grid.residual_weights[None, :, :] * residual * residual, axis=(1, 2)),
        dtype=np.float64,
    )


def reaction_diffusion_jacobian_action(
    reference_state: ArrayLike,
    direction: ArrayLike,
    *,
    coefficient: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
) -> FloatArray:
    """Apply the complete discrete Jacobian, including boundary rows."""

    reference = _validate_field(
        reference_state,
        grid,
        name="reference_state",
    )
    perturbation = _validate_field(direction, grid, name="direction")
    diffusivity = _validate_field(coefficient, grid, name="coefficient")
    if np.any(diffusivity <= 0.0):
        raise ValueError("coefficient must be strictly positive")
    _validate_parameters(
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
    )

    result = np.zeros_like(reference)
    result[grid.boundary_mask] = perturbation[grid.boundary_mask]
    result[1:-1, 1:-1] = (
        _negative_divergence(perturbation, diffusivity, grid=grid)
        + (
            reaction_linear
            + 3.0
            * reaction_cubic
            * reference[1:-1, 1:-1] ** 2
        )
        * perturbation[1:-1, 1:-1]
    )
    return result


def reaction_diffusion_jacobian_matrix(
    reference_state: ArrayLike,
    *,
    coefficient: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
) -> csr_matrix:
    """Assemble the full sparse Jacobian in row-major state ordering."""

    reference = _validate_field(
        reference_state,
        grid,
        name="reference_state",
    )
    diffusivity = _validate_field(coefficient, grid, name="coefficient")
    if np.any(diffusivity <= 0.0):
        raise ValueError("coefficient must be strictly positive")
    _validate_parameters(
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
    )

    total = grid.total_points
    node_indices = np.arange(total * total, dtype=np.int64).reshape(
        total,
        total,
    )
    boundary_indices = node_indices[grid.boundary_mask].reshape(-1)
    interior_rows = node_indices[1:-1, 1:-1].reshape(-1)
    east, west, north, south = _face_coefficients(diffusivity)
    inverse_spacing_squared = 1.0 / grid.physical_spacing**2
    diagonal = (
        (east + west + north + south) * inverse_spacing_squared
        + reaction_linear
        + 3.0
        * reaction_cubic
        * reference[1:-1, 1:-1] ** 2
    ).reshape(-1)

    rows = np.concatenate(
        (
            boundary_indices,
            interior_rows,
            interior_rows,
            interior_rows,
            interior_rows,
            interior_rows,
        )
    )
    columns = np.concatenate(
        (
            boundary_indices,
            interior_rows,
            node_indices[2:, 1:-1].reshape(-1),
            node_indices[:-2, 1:-1].reshape(-1),
            node_indices[1:-1, 2:].reshape(-1),
            node_indices[1:-1, :-2].reshape(-1),
        )
    )
    data = np.concatenate(
        (
            np.ones(boundary_indices.size, dtype=np.float64),
            diagonal,
            (-east * inverse_spacing_squared).reshape(-1),
            (-west * inverse_spacing_squared).reshape(-1),
            (-north * inverse_spacing_squared).reshape(-1),
            (-south * inverse_spacing_squared).reshape(-1),
        )
    )
    matrix = coo_matrix(
        (data, (rows, columns)),
        shape=(total * total, total * total),
        dtype=np.float64,
    )
    return matrix.tocsr()


def reaction_diffusion_jacobian_transpose_action(
    reference_state: ArrayLike,
    dual_residual: ArrayLike,
    *,
    coefficient: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
) -> FloatArray:
    """Apply the Euclidean transpose of the complete discrete Jacobian."""

    dual = _validate_field(dual_residual, grid, name="dual_residual")
    matrix = reaction_diffusion_jacobian_matrix(
        reference_state,
        coefficient=coefficient,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    result = matrix.T @ dual.reshape(-1)
    return np.asarray(result, dtype=np.float64).reshape(dual.shape)


def reaction_diffusion_weighted_jacobian_transpose_action(
    reference_state: ArrayLike,
    dual_residual: ArrayLike,
    *,
    coefficient: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
) -> FloatArray:
    """Apply the adjoint from the residual metric to the state ``L2`` metric.

    If ``M_Y`` contains :attr:`DirichletGrid2D.residual_weights` and ``M_X``
    contains :attr:`DirichletGrid2D.quadrature_weights`, this returns
    ``M_X^{-1} J.T M_Y z``.  Consequently,

    ``<J h, z>_Y = <h, J^dagger z>_X``.
    """

    dual = _validate_field(dual_residual, grid, name="dual_residual")
    euclidean_transpose = reaction_diffusion_jacobian_transpose_action(
        reference_state,
        grid.residual_weights * dual,
        coefficient=coefficient,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    return np.asarray(
        euclidean_transpose / grid.quadrature_weights,
        dtype=np.float64,
    )


def grid_l2_inner(
    left: ArrayLike,
    right: ArrayLike,
    *,
    grid: DirichletGrid2D,
) -> float:
    """Tensor-product trapezoidal ``L2`` inner product."""

    lhs = _validate_field(left, grid, name="left")
    rhs = _validate_field(right, grid, name="right")
    return float(np.sum(grid.quadrature_weights * lhs * rhs))


def grid_l2_norm(
    values: ArrayLike,
    *,
    grid: DirichletGrid2D,
) -> float:
    squared = grid_l2_inner(values, values, grid=grid)
    return float(np.sqrt(max(0.0, squared)))


def residual_product_inner(
    left: ArrayLike,
    right: ArrayLike,
    *,
    grid: DirichletGrid2D,
) -> float:
    """Boundary ``ds`` plus interior ``dx`` residual inner product."""

    lhs = _validate_field(left, grid, name="left residual")
    rhs = _validate_field(right, grid, name="right residual")
    return float(np.sum(grid.residual_weights * lhs * rhs))


def residual_product_norm(
    values: ArrayLike,
    *,
    grid: DirichletGrid2D,
) -> float:
    squared = residual_product_inner(values, values, grid=grid)
    return float(np.sqrt(max(0.0, squared)))


def jacobian_finite_difference_relative_error(
    reference_state: ArrayLike,
    direction: ArrayLike,
    *,
    coefficient: ArrayLike,
    forcing: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
    finite_difference_step: float = 1.0e-5,
) -> float:
    """Compare the analytic JVP with a centered finite difference."""

    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    reference = _validate_field(
        reference_state,
        grid,
        name="reference_state",
    )
    perturbation = _validate_field(direction, grid, name="direction")
    plus = reaction_diffusion_residual(
        reference + finite_difference_step * perturbation,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    minus = reaction_diffusion_residual(
        reference - finite_difference_step * perturbation,
        coefficient=coefficient,
        forcing=forcing,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    finite_difference = (
        plus - minus
    ) / (2.0 * finite_difference_step)
    analytic = reaction_diffusion_jacobian_action(
        reference,
        perturbation,
        coefficient=coefficient,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    scale = max(float(np.linalg.norm(analytic)), np.finfo(float).tiny)
    return float(np.linalg.norm(finite_difference - analytic) / scale)


@dataclass(frozen=True)
class LinearizedReactionDiffusionCorrection:
    """Correction plus auditable conjugate-gradient diagnostics."""

    state: FloatArray
    iterations: int
    right_hand_side_euclidean_norm: float
    interior_absolute_linear_residual: float
    interior_relative_linear_residual: float
    absolute_linear_residual: float
    relative_linear_residual: float
    requested_relative_tolerance: float
    allowed_complete_relative_residual: float
    build_wall_seconds: float
    solve_wall_seconds: float
    process_peak_rss_kib_before: int
    process_peak_rss_kib_after: int


def _interior_linear_solve(
    matrix: csr_matrix,
    right_hand_side: FloatArray,
    *,
    relative_tolerance: float,
    maximum_iterations: int,
    preconditioner_kind: str = "jacobi",
    complete_residual_allowance_factor: float | None = None,
    normalize_right_hand_side: bool = False,
) -> tuple[FloatArray, int, float, float, float]:
    solve_start = time.perf_counter()
    diagonal = np.asarray(matrix.diagonal(), dtype=np.float64)
    if np.any(diagonal <= 0.0):
        raise RuntimeError("interior Jacobian lost positive diagonal")
    if preconditioner_kind == "jacobi":
        inverse_diagonal = 1.0 / diagonal
        preconditioner = LinearOperator(
            matrix.shape,
            matvec=lambda vector: inverse_diagonal
            * np.asarray(vector, dtype=np.float64),
            dtype=np.float64,
        )
    elif preconditioner_kind == "pyamg_smoothed_aggregation_v1":
        from pyamg import smoothed_aggregation_solver

        hierarchy = smoothed_aggregation_solver(
            matrix,
            symmetry="symmetric",
            strength=("symmetric", {"theta": 0.0}),
            smooth=("energy", {"krylov": "cg"}),
            max_coarse=100,
        )
        preconditioner = hierarchy.aspreconditioner(cycle="V")
    elif preconditioner_kind == "pyamg_ruge_stuben_v1":
        from pyamg import ruge_stuben_solver

        hierarchy = ruge_stuben_solver(
            matrix,
            max_coarse=100,
        )
        preconditioner = hierarchy.aspreconditioner(cycle="V")
    else:
        raise ValueError(
            "preconditioner_kind must be 'jacobi', "
            "'pyamg_smoothed_aggregation_v1', or 'pyamg_ruge_stuben_v1'"
        )
    iterations = 0
    right_hand_side_norm = float(np.linalg.norm(right_hand_side))
    allowed_explicit_relative_residual = _allowed_complete_linear_residual(
        relative_tolerance,
        preconditioner_kind,
        allowance_factor=complete_residual_allowance_factor,
    )
    stopping_relative_residual = (
        relative_tolerance
        if preconditioner_kind == "jacobi"
        else allowed_explicit_relative_residual
    )
    # The complete weighted residual includes boundary elimination and may be
    # a modest factor larger than CG's interior Euclidean residual.  AMG makes
    # one extra digit inexpensive, and targeting it avoids borderline
    # post-solve failures such as 1.011e-11 against a 1e-11 complete contract.
    cg_relative_tolerance = (
        relative_tolerance
        if preconditioner_kind == "jacobi"
        else 0.1 * relative_tolerance
    )

    def count_iteration(_: FloatArray) -> None:
        nonlocal iterations
        iterations += 1

    peak_rss_before = _process_peak_rss_kib()
    # The frozen candidate-diagnostic route deliberately keeps the historical
    # unscaled CG system.  Only the truth solver opts into normalization: late
    # Newton corrections can have a tiny right-hand side even when the
    # Jacobian has diffusion-scale entries, so unit-norm scaling avoids a
    # relative-precision floor without changing the linear system or contract.
    if normalize_right_hand_side:
        solve_scale: float | None = max(
            right_hand_side_norm,
            np.finfo(np.float64).tiny,
        )
        cg_right_hand_side = right_hand_side / solve_scale
    else:
        solve_scale = None
        cg_right_hand_side = right_hand_side
    cg_solution = np.zeros_like(right_hand_side)
    info = 0
    previous_iterations = -1
    while True:
        remaining_iterations = maximum_iterations - iterations
        if remaining_iterations <= 0:
            info = maximum_iterations
            break
        cg_solution, info = cg(
            matrix,
            cg_right_hand_side,
            x0=cg_solution,
            M=preconditioner,
            rtol=cg_relative_tolerance,
            atol=0.0,
            maxiter=remaining_iterations,
            callback=count_iteration,
        )
        cg_solution = np.asarray(cg_solution, dtype=np.float64)
        solution = (
            cg_solution
            if solve_scale is None
            else solve_scale * cg_solution
        )
        explicit_residual = float(
            np.linalg.norm(matrix @ solution - right_hand_side)
        )
        if (
            info == 0
            and explicit_residual
            <= stopping_relative_residual * right_hand_side_norm
        ):
            break
        if info != 0 or iterations == previous_iterations:
            break
        # SciPy CG uses its recursively updated residual for stopping.  At
        # high condition numbers that recurrence can drift enough to report
        # ``info == 0`` while the independently recomputed residual still
        # misses the requested tolerance.  Restarting from the returned
        # iterate performs residual replacement without changing the linear
        # system, tolerance, preconditioner, or total iteration budget.
        previous_iterations = iterations
    solve_wall_seconds = time.perf_counter() - solve_start
    peak_rss_after = _process_peak_rss_kib()
    resolved_solution = np.asarray(
        cg_solution
        if solve_scale is None
        else solve_scale * cg_solution,
        dtype=np.float64,
    )
    absolute_residual = float(
        np.linalg.norm(matrix @ resolved_solution - right_hand_side)
    )
    relative_residual = absolute_residual / max(
        right_hand_side_norm,
        np.finfo(np.float64).tiny,
    )
    if info < 0 or (
        info > 0
        and relative_residual > allowed_explicit_relative_residual
    ):
        raise ReactionDiffusionLinearSolveError(
            "reaction-diffusion CG failed: "
            f"info={info}, iterations={iterations}, "
            f"maximum_iterations={maximum_iterations}, "
            f"relative_residual={relative_residual:.6e}",
            diagnostics={
                "cg_info": int(info),
                "iterations": iterations,
                "maximum_iterations": maximum_iterations,
                "right_hand_side_euclidean_norm": (
                    right_hand_side_norm
                ),
                "interior_absolute_linear_residual": (
                    absolute_residual
                ),
                "interior_relative_linear_residual": (
                    relative_residual
                ),
                "requested_relative_tolerance": relative_tolerance,
                "preconditioner_kind": preconditioner_kind,
                "solve_wall_seconds": solve_wall_seconds,
                "process_peak_rss_kib_before_solve": peak_rss_before,
                "process_peak_rss_kib_after_solve": peak_rss_after,
            },
        )
    return (
        resolved_solution,
        iterations,
        absolute_residual,
        relative_residual,
        solve_wall_seconds,
    )


def solve_linearized_reaction_diffusion(
    reference_state: ArrayLike,
    *,
    coefficient: ArrayLike,
    forcing: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
    relative_tolerance: float = 1.0e-11,
    maximum_iterations: int = 500,
    linear_preconditioner: str = "jacobi",
    linear_postcheck_roundoff_factor: float | None = None,
    _truth_solver_precision: bool = False,
) -> LinearizedReactionDiffusionCorrection:
    """Solve ``J_v delta = -A(v)`` with exact boundary elimination."""

    if not 0.0 < relative_tolerance < 1.0:
        raise ValueError("relative_tolerance must lie in (0, 1)")
    if (
        isinstance(maximum_iterations, (bool, np.bool_))
        or not isinstance(maximum_iterations, (int, np.integer))
        or int(maximum_iterations) < 1
    ):
        raise ValueError("maximum_iterations must be a positive integer")
    if linear_preconditioner not in (
        "jacobi",
        "pyamg_smoothed_aggregation_v1",
        "pyamg_ruge_stuben_v1",
    ):
        raise ValueError("unsupported linear_preconditioner")
    if linear_postcheck_roundoff_factor is not None and (
        not np.isfinite(linear_postcheck_roundoff_factor)
        or linear_postcheck_roundoff_factor < 1.0
    ):
        raise ValueError(
            "linear_postcheck_roundoff_factor must be finite and at least one"
        )
    process_peak_rss_kib_before = _process_peak_rss_kib()
    build_start = time.perf_counter()
    reference = _validate_field(
        reference_state,
        grid,
        name="reference_state",
    )
    if _truth_solver_precision:
        residual = _truth_reaction_diffusion_residual(
            reference_state,
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=reaction_linear,
            reaction_cubic=reaction_cubic,
            grid=grid,
        )
    else:
        residual = reaction_diffusion_residual(
            reference,
            coefficient=coefficient,
            forcing=forcing,
            reaction_linear=reaction_linear,
            reaction_cubic=reaction_cubic,
            grid=grid,
        )
    residual_norm = residual_product_norm(residual, grid=grid)
    if residual_norm <= np.finfo(np.float64).tiny:
        return LinearizedReactionDiffusionCorrection(
            state=np.zeros_like(reference),
            iterations=0,
            right_hand_side_euclidean_norm=0.0,
            interior_absolute_linear_residual=0.0,
            interior_relative_linear_residual=0.0,
            absolute_linear_residual=0.0,
            relative_linear_residual=0.0,
            requested_relative_tolerance=float(relative_tolerance),
            allowed_complete_relative_residual=_allowed_complete_linear_residual(
                relative_tolerance,
                linear_preconditioner,
                allowance_factor=linear_postcheck_roundoff_factor,
            ),
            build_wall_seconds=time.perf_counter() - build_start,
            solve_wall_seconds=0.0,
            process_peak_rss_kib_before=process_peak_rss_kib_before,
            process_peak_rss_kib_after=_process_peak_rss_kib(),
        )

    matrix = reaction_diffusion_jacobian_matrix(
        reference,
        coefficient=coefficient,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    flattened_indices = np.arange(
        grid.total_points**2,
        dtype=np.int64,
    ).reshape(grid.total_points, grid.total_points)
    interior_indices = flattened_indices[1:-1, 1:-1].reshape(-1)

    correction = np.zeros_like(reference)
    correction[grid.boundary_mask] = -residual[grid.boundary_mask]
    boundary_effect = reaction_diffusion_jacobian_action(
        reference,
        correction,
        coefficient=coefficient,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    right_hand_side = (
        -residual[1:-1, 1:-1]
        - boundary_effect[1:-1, 1:-1]
    ).reshape(-1)
    interior_matrix = matrix[interior_indices][:, interior_indices].tocsr()
    build_wall_seconds = time.perf_counter() - build_start
    try:
        (
            interior_solution,
            iterations,
            interior_absolute_residual,
            interior_relative_residual,
            solve_wall_seconds,
        ) = _interior_linear_solve(
            interior_matrix,
            right_hand_side,
            relative_tolerance=relative_tolerance,
            maximum_iterations=int(maximum_iterations),
            preconditioner_kind=linear_preconditioner,
            complete_residual_allowance_factor=(
                linear_postcheck_roundoff_factor
            ),
            normalize_right_hand_side=_truth_solver_precision,
        )
    except ReactionDiffusionLinearSolveError as error:
        error.diagnostics.update(
            {
                "build_wall_seconds": build_wall_seconds,
                "process_peak_rss_kib_before_correction": (
                    process_peak_rss_kib_before
                ),
                "process_peak_rss_kib_after_correction": (
                    _process_peak_rss_kib()
                ),
            }
        )
        raise
    correction[1:-1, 1:-1] = interior_solution.reshape(
        grid.interior_points,
        grid.interior_points,
    )
    linear_residual = reaction_diffusion_jacobian_action(
        reference,
        correction,
        coefficient=coefficient,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    ) + residual
    relative_residual = (
        residual_product_norm(linear_residual, grid=grid)
        / max(residual_norm, np.finfo(np.float64).tiny)
    )
    absolute_residual = residual_product_norm(linear_residual, grid=grid)
    accepted_relative_residual = _allowed_complete_linear_residual(
        relative_tolerance,
        linear_preconditioner,
        allowance_factor=linear_postcheck_roundoff_factor,
    )
    if relative_residual > accepted_relative_residual:
        raise ReactionDiffusionLinearSolveError(
            "reaction-diffusion correction missed its recomputed residual "
            f"contract: achieved={relative_residual:.6e}, "
            f"allowed={accepted_relative_residual:.6e}",
            diagnostics={
                "cg_info": 0,
                "iterations": iterations,
                "maximum_iterations": int(maximum_iterations),
                "right_hand_side_euclidean_norm": float(
                    np.linalg.norm(right_hand_side)
                ),
                "interior_absolute_linear_residual": (
                    interior_absolute_residual
                ),
                "interior_relative_linear_residual": (
                    interior_relative_residual
                ),
                "complete_absolute_linear_residual": absolute_residual,
                "complete_relative_linear_residual": relative_residual,
                "requested_relative_tolerance": relative_tolerance,
                "allowed_complete_relative_residual": (
                    accepted_relative_residual
                ),
                "build_wall_seconds": build_wall_seconds,
                "solve_wall_seconds": solve_wall_seconds,
                "process_peak_rss_kib_before_correction": (
                    process_peak_rss_kib_before
                ),
                "process_peak_rss_kib_after_correction": (
                    _process_peak_rss_kib()
                ),
            },
        )
    return LinearizedReactionDiffusionCorrection(
        state=correction,
        iterations=iterations,
        right_hand_side_euclidean_norm=float(
            np.linalg.norm(right_hand_side)
        ),
        interior_absolute_linear_residual=interior_absolute_residual,
        interior_relative_linear_residual=interior_relative_residual,
        absolute_linear_residual=absolute_residual,
        relative_linear_residual=float(relative_residual),
        requested_relative_tolerance=float(relative_tolerance),
        allowed_complete_relative_residual=accepted_relative_residual,
        build_wall_seconds=build_wall_seconds,
        solve_wall_seconds=solve_wall_seconds,
        process_peak_rss_kib_before=process_peak_rss_kib_before,
        process_peak_rss_kib_after=_process_peak_rss_kib(),
    )


@dataclass(frozen=True)
class ReactionDiffusionTruth:
    """Nonlinear solution and fail-closed Newton diagnostics."""

    state: FloatArray
    newton_iterations: int
    total_linear_iterations: int
    line_search_reductions: int
    residual_norm: float
    relative_nonlinear_residual: float
    returned_float64_residual_norm: float
    maximum_state_rounding_abs: float
    iteration_trace: tuple[ReactionDiffusionNewtonStep, ...]


@dataclass(frozen=True)
class ReactionDiffusionNewtonStep:
    """One accepted damped-Newton step with its full linear diagnostics."""

    iteration: int
    residual_norm_before: float
    linear_iterations: int
    linear_right_hand_side_euclidean_norm: float
    linear_interior_absolute_residual: float
    linear_interior_relative_residual: float
    linear_absolute_residual: float
    relative_linear_residual: float
    requested_linear_relative_tolerance: float
    allowed_complete_relative_residual: float
    linear_build_wall_seconds: float
    linear_solve_wall_seconds: float
    linear_process_peak_rss_kib_before: int
    linear_process_peak_rss_kib_after: int
    accepted_step: float
    line_search_reductions: int
    residual_norm_after: float


def _serialized_newton_trace(
    trace: list[ReactionDiffusionNewtonStep],
) -> list[dict[str, object]]:
    return [
        {
            key: value
            for key, value in asdict(step).items()
        }
        for step in trace
    ]


def _correction_diagnostics(
    correction: LinearizedReactionDiffusionCorrection,
) -> dict[str, float | int]:
    return {
        "linear_iterations": correction.iterations,
        "linear_right_hand_side_euclidean_norm": (
            correction.right_hand_side_euclidean_norm
        ),
        "linear_interior_absolute_residual": (
            correction.interior_absolute_linear_residual
        ),
        "linear_interior_relative_residual": (
            correction.interior_relative_linear_residual
        ),
        "linear_complete_absolute_residual": (
            correction.absolute_linear_residual
        ),
        "linear_complete_relative_residual": (
            correction.relative_linear_residual
        ),
        "requested_linear_relative_tolerance": (
            correction.requested_relative_tolerance
        ),
        "allowed_complete_relative_residual": (
            correction.allowed_complete_relative_residual
        ),
        "linear_build_wall_seconds": correction.build_wall_seconds,
        "linear_solve_wall_seconds": correction.solve_wall_seconds,
        "linear_process_peak_rss_kib_before": (
            correction.process_peak_rss_kib_before
        ),
        "linear_process_peak_rss_kib_after": (
            correction.process_peak_rss_kib_after
        ),
    }


def solve_reaction_diffusion_truth(
    *,
    coefficient: ArrayLike,
    forcing: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
    initial_state: ArrayLike | None = None,
    convergence_reference_state: ArrayLike | None = None,
    nonlinear_relative_tolerance: float = 1.0e-11,
    nonlinear_absolute_tolerance: float = 1.0e-13,
    maximum_newton_iterations: int = 30,
    linear_relative_tolerance: float = 1.0e-12,
    maximum_linear_iterations: int = 1000,
    linear_preconditioner: str = "jacobi",
    linear_postcheck_roundoff_factor: float | None = None,
    minimum_line_search_step: float = 2.0**-20,
) -> ReactionDiffusionTruth:
    """Solve the strongly monotone discrete problem by damped Newton.

    ``convergence_reference_state`` decouples a warm start from the relative
    stopping scale.  When supplied, its residual defines the convergence
    threshold while Newton still starts from ``initial_state``.
    """

    if (
        not np.isfinite(nonlinear_relative_tolerance)
        or not 0.0 < nonlinear_relative_tolerance < 1.0
    ):
        raise ValueError("nonlinear_relative_tolerance must lie in (0, 1)")
    if (
        not np.isfinite(nonlinear_absolute_tolerance)
        or nonlinear_absolute_tolerance <= 0.0
    ):
        raise ValueError("nonlinear_absolute_tolerance must be positive")
    for value, name in (
        (maximum_newton_iterations, "maximum_newton_iterations"),
        (maximum_linear_iterations, "maximum_linear_iterations"),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or int(value) < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    if (
        not np.isfinite(linear_relative_tolerance)
        or not 0.0 < linear_relative_tolerance < 1.0
    ):
        raise ValueError("linear_relative_tolerance must lie in (0, 1)")
    if linear_preconditioner not in (
        "jacobi",
        "pyamg_smoothed_aggregation_v1",
        "pyamg_ruge_stuben_v1",
    ):
        raise ValueError("unsupported linear_preconditioner")
    if linear_postcheck_roundoff_factor is not None and (
        not np.isfinite(linear_postcheck_roundoff_factor)
        or linear_postcheck_roundoff_factor < 1.0
    ):
        raise ValueError(
            "linear_postcheck_roundoff_factor must be finite and at least one"
        )
    if (
        not np.isfinite(minimum_line_search_step)
        or not 0.0 < minimum_line_search_step < 1.0
    ):
        raise ValueError("minimum_line_search_step must lie in (0, 1)")

    diffusivity = _validate_field(coefficient, grid, name="coefficient")
    right_hand_side = _validate_field(forcing, grid, name="forcing")
    if initial_state is None:
        state = np.zeros_like(right_hand_side, dtype=np.longdouble)
    else:
        state = np.asarray(
            _validate_field(
                initial_state,
                grid,
                name="initial_state",
            ),
            dtype=np.longdouble,
        ).copy()
    state[grid.boundary_mask] = 0.0
    initial_residual = _truth_reaction_diffusion_residual(
        state,
        coefficient=diffusivity,
        forcing=right_hand_side,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    if convergence_reference_state is None:
        reference_residual = initial_residual
    else:
        reference_state = np.asarray(
            _validate_field(
                convergence_reference_state,
                grid,
                name="convergence_reference_state",
            ),
            dtype=np.longdouble,
        ).copy()
        reference_state[grid.boundary_mask] = 0.0
        reference_residual = _truth_reaction_diffusion_residual(
            reference_state,
            coefficient=diffusivity,
            forcing=right_hand_side,
            reaction_linear=reaction_linear,
            reaction_cubic=reaction_cubic,
            grid=grid,
        )
    initial_norm = residual_product_norm(reference_residual, grid=grid)
    convergence_threshold = (
        nonlinear_absolute_tolerance
        + nonlinear_relative_tolerance * initial_norm
    )
    total_linear_iterations = 0
    total_reductions = 0
    trace: list[ReactionDiffusionNewtonStep] = []

    for newton_iteration in range(maximum_newton_iterations + 1):
        residual = _truth_reaction_diffusion_residual(
            state,
            coefficient=diffusivity,
            forcing=right_hand_side,
            reaction_linear=reaction_linear,
            reaction_cubic=reaction_cubic,
            grid=grid,
        )
        current_norm = residual_product_norm(residual, grid=grid)
        if current_norm <= convergence_threshold:
            relative = current_norm / max(
                initial_norm,
                np.finfo(np.float64).tiny,
            )
            resolved_state = np.asarray(state, dtype=np.float64)
            returned_residual = _truth_reaction_diffusion_residual(
                resolved_state,
                coefficient=diffusivity,
                forcing=right_hand_side,
                reaction_linear=reaction_linear,
                reaction_cubic=reaction_cubic,
                grid=grid,
            )
            return ReactionDiffusionTruth(
                state=resolved_state,
                newton_iterations=newton_iteration,
                total_linear_iterations=total_linear_iterations,
                line_search_reductions=total_reductions,
                residual_norm=float(current_norm),
                relative_nonlinear_residual=float(relative),
                returned_float64_residual_norm=residual_product_norm(
                    returned_residual,
                    grid=grid,
                ),
                maximum_state_rounding_abs=float(
                    np.max(
                        np.abs(
                            state
                            - np.asarray(
                                resolved_state,
                                dtype=np.longdouble,
                            )
                        )
                    )
                ),
                iteration_trace=tuple(trace),
            )
        if newton_iteration == maximum_newton_iterations:
            break

        try:
            correction = solve_linearized_reaction_diffusion(
                state,
                coefficient=diffusivity,
                forcing=right_hand_side,
                reaction_linear=reaction_linear,
                reaction_cubic=reaction_cubic,
                grid=grid,
                relative_tolerance=linear_relative_tolerance,
                maximum_iterations=maximum_linear_iterations,
                linear_preconditioner=linear_preconditioner,
                linear_postcheck_roundoff_factor=(
                    linear_postcheck_roundoff_factor
                ),
                _truth_solver_precision=True,
            )
        except ReactionDiffusionLinearSolveError as error:
            error.diagnostics.update(
                {
                    "nonlinear_iteration": newton_iteration,
                    "nonlinear_initial_residual_norm": initial_norm,
                    "nonlinear_current_residual_norm": current_norm,
                    "nonlinear_convergence_threshold": (
                        convergence_threshold
                    ),
                    "completed_newton_trace": (
                        _serialized_newton_trace(trace)
                    ),
                    "total_completed_linear_iterations": (
                        total_linear_iterations
                    ),
                    "total_completed_line_search_reductions": (
                        total_reductions
                    ),
                }
            )
            raise
        total_linear_iterations += correction.iterations
        step = 1.0
        accepted = False
        reductions_this_step = 0
        accepted_trial_norm: float | None = None
        last_rejected_step: float | None = None
        while step >= minimum_line_search_step:
            trial = state + np.longdouble(step) * np.asarray(
                correction.state,
                dtype=np.longdouble,
            )
            trial[grid.boundary_mask] = 0.0
            trial_residual = _truth_reaction_diffusion_residual(
                trial,
                coefficient=diffusivity,
                forcing=right_hand_side,
                reaction_linear=reaction_linear,
                reaction_cubic=reaction_cubic,
                grid=grid,
            )
            trial_norm = residual_product_norm(
                trial_residual,
                grid=grid,
            )
            if trial_norm <= (1.0 - 1.0e-4 * step) * current_norm:
                state = trial
                accepted = True
                accepted_trial_norm = float(trial_norm)
                break
            last_rejected_step = step
            step *= 0.5
            total_reductions += 1
            reductions_this_step += 1
        if not accepted:
            raise ReactionDiffusionNonlinearSolveError(
                "reaction-diffusion Newton line search failed before "
                f"minimum step {minimum_line_search_step}",
                diagnostics={
                    "failure_kind": "line_search",
                    "nonlinear_iteration": newton_iteration,
                    "nonlinear_initial_residual_norm": initial_norm,
                    "nonlinear_current_residual_norm": current_norm,
                    "nonlinear_convergence_threshold": (
                        convergence_threshold
                    ),
                    "minimum_line_search_step": minimum_line_search_step,
                    "last_rejected_step": last_rejected_step,
                    "first_untried_step_below_minimum": step,
                    "reductions_this_step": reductions_this_step,
                    "total_completed_linear_iterations": (
                        total_linear_iterations
                    ),
                    "total_line_search_reductions": total_reductions,
                    "completed_newton_trace": (
                        _serialized_newton_trace(trace)
                    ),
                    "failed_step_linear_diagnostics": (
                        _correction_diagnostics(correction)
                    ),
                },
            )
        if accepted_trial_norm is None:
            raise RuntimeError("accepted Newton step lost its residual record")
        trace.append(
            ReactionDiffusionNewtonStep(
                iteration=newton_iteration,
                residual_norm_before=float(current_norm),
                linear_iterations=correction.iterations,
                linear_right_hand_side_euclidean_norm=(
                    correction.right_hand_side_euclidean_norm
                ),
                linear_interior_absolute_residual=(
                    correction.interior_absolute_linear_residual
                ),
                linear_interior_relative_residual=(
                    correction.interior_relative_linear_residual
                ),
                linear_absolute_residual=(
                    correction.absolute_linear_residual
                ),
                relative_linear_residual=(
                    correction.relative_linear_residual
                ),
                requested_linear_relative_tolerance=(
                    correction.requested_relative_tolerance
                ),
                allowed_complete_relative_residual=(
                    correction.allowed_complete_relative_residual
                ),
                linear_build_wall_seconds=(
                    correction.build_wall_seconds
                ),
                linear_solve_wall_seconds=(
                    correction.solve_wall_seconds
                ),
                linear_process_peak_rss_kib_before=(
                    correction.process_peak_rss_kib_before
                ),
                linear_process_peak_rss_kib_after=(
                    correction.process_peak_rss_kib_after
                ),
                accepted_step=float(step),
                line_search_reductions=reductions_this_step,
                residual_norm_after=accepted_trial_norm,
            )
        )

    raise ReactionDiffusionNonlinearSolveError(
        "reaction-diffusion Newton failed to converge after "
        f"{maximum_newton_iterations} iterations",
        diagnostics={
            "failure_kind": "maximum_iterations",
            "maximum_newton_iterations": maximum_newton_iterations,
            "nonlinear_iteration": maximum_newton_iterations,
            "nonlinear_initial_residual_norm": initial_norm,
            "nonlinear_current_residual_norm": current_norm,
            "nonlinear_convergence_threshold": convergence_threshold,
            "total_completed_linear_iterations": (
                total_linear_iterations
            ),
            "total_line_search_reductions": total_reductions,
            "completed_newton_trace": _serialized_newton_trace(trace),
        },
    )


def resample_rectangular_field(
    values: ArrayLike,
    *,
    source_grid: DirichletGrid2D,
    target_grid: DirichletGrid2D,
    enforce_zero_boundary: bool,
) -> FloatArray:
    """Deterministic tensor-product spline transfer between square grids."""

    source = _validate_field(values, source_grid, name="values")
    if not np.isclose(
        source_grid.physical_length,
        target_grid.physical_length,
        rtol=0.0,
        atol=64.0
        * np.finfo(np.float64).eps
        * max(1.0, source_grid.physical_length),
    ):
        raise ValueError("source and target physical lengths differ")
    if source_grid.total_points == target_grid.total_points:
        result = source.copy()
        if enforce_zero_boundary:
            result[target_grid.boundary_mask] = 0.0
        return result
    spline_degree = min(3, source_grid.total_points - 1)
    interpolator = RectBivariateSpline(
        source_grid.physical_points,
        source_grid.physical_points,
        source,
        kx=spline_degree,
        ky=spline_degree,
        s=0.0,
    )
    result = np.asarray(
        interpolator(
            target_grid.physical_points,
            target_grid.physical_points,
            grid=True,
        ),
        dtype=np.float64,
    )
    if enforce_zero_boundary:
        result[target_grid.boundary_mask] = 0.0
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("rectangular transfer produced non-finite values")
    return result


def manufactured_reaction_diffusion_case(
    *,
    grid: DirichletGrid2D,
    reaction_linear: float,
    reaction_cubic: float,
    solution_amplitude: float = 0.5,
    coefficient_amplitude: float = 0.2,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return a smooth exact solution, positive coefficient, and forcing."""

    _validate_parameters(
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
    )
    if not np.isfinite(solution_amplitude):
        raise ValueError("solution_amplitude must be finite")
    if (
        not np.isfinite(coefficient_amplitude)
        or abs(coefficient_amplitude) >= 1.0
    ):
        raise ValueError("coefficient_amplitude magnitude must be below one")
    points = grid.physical_points
    x, y = np.meshgrid(points, points, indexing="ij")
    base_wavenumber = np.pi / grid.physical_length
    solution = (
        solution_amplitude
        * np.sin(base_wavenumber * x)
        * np.sin(base_wavenumber * y)
    )
    coefficient = (
        1.0
        + coefficient_amplitude
        * np.sin(2.0 * base_wavenumber * x)
        * np.sin(2.0 * base_wavenumber * y)
    )
    solution_x = (
        solution_amplitude
        * base_wavenumber
        * np.cos(base_wavenumber * x)
        * np.sin(base_wavenumber * y)
    )
    solution_y = (
        solution_amplitude
        * base_wavenumber
        * np.sin(base_wavenumber * x)
        * np.cos(base_wavenumber * y)
    )
    coefficient_x = (
        2.0
        * base_wavenumber
        * coefficient_amplitude
        * np.cos(2.0 * base_wavenumber * x)
        * np.sin(2.0 * base_wavenumber * y)
    )
    coefficient_y = (
        2.0
        * base_wavenumber
        * coefficient_amplitude
        * np.sin(2.0 * base_wavenumber * x)
        * np.cos(2.0 * base_wavenumber * y)
    )
    laplacian_solution = -2.0 * base_wavenumber**2 * solution
    forcing = (
        -coefficient_x * solution_x
        - coefficient_y * solution_y
        - coefficient * laplacian_solution
        + reaction_linear * solution
        + reaction_cubic * solution**3
    )
    solution[grid.boundary_mask] = 0.0
    return (
        np.asarray(solution, dtype=np.float64),
        np.asarray(coefficient, dtype=np.float64),
        np.asarray(forcing, dtype=np.float64),
    )


def manufactured_asymmetric_reaction_diffusion_case(
    *,
    grid: DirichletGrid2D,
    reaction_linear: float,
    reaction_cubic: float,
    coefficient_amplitude: float = 0.18,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Independent asymmetric multimode manufactured solution.

    The unequal x/y wavenumbers and non-symmetric coefficient prevent a shared
    axis swap in the stencil and forcing from passing the convergence gate.
    """

    _validate_parameters(
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
    )
    if (
        not np.isfinite(coefficient_amplitude)
        or abs(coefficient_amplitude) >= 1.0
    ):
        raise ValueError("coefficient_amplitude magnitude must be below one")
    points = grid.physical_points
    x, y = np.meshgrid(points, points, indexing="ij")
    base = np.pi / grid.physical_length
    first = 0.37 * np.sin(base * x) * np.sin(2.0 * base * y)
    second = 0.19 * np.sin(3.0 * base * x) * np.sin(base * y)
    solution = first + second
    solution_x = (
        0.37 * base * np.cos(base * x) * np.sin(2.0 * base * y)
        + 0.57
        * base
        * np.cos(3.0 * base * x)
        * np.sin(base * y)
    )
    solution_y = (
        0.74
        * base
        * np.sin(base * x)
        * np.cos(2.0 * base * y)
        + 0.19
        * base
        * np.sin(3.0 * base * x)
        * np.cos(base * y)
    )
    laplacian = (
        -5.0 * base**2 * first
        - 10.0 * base**2 * second
    )
    coefficient = (
        1.0
        + coefficient_amplitude
        * np.sin(2.0 * base * x)
        * np.cos(base * y)
    )
    coefficient_x = (
        2.0
        * base
        * coefficient_amplitude
        * np.cos(2.0 * base * x)
        * np.cos(base * y)
    )
    coefficient_y = (
        -base
        * coefficient_amplitude
        * np.sin(2.0 * base * x)
        * np.sin(base * y)
    )
    forcing = (
        -coefficient_x * solution_x
        - coefficient_y * solution_y
        - coefficient * laplacian
        + reaction_linear * solution
        + reaction_cubic * solution**3
    )
    solution[grid.boundary_mask] = 0.0
    return (
        np.asarray(solution, dtype=np.float64),
        np.asarray(coefficient, dtype=np.float64),
        np.asarray(forcing, dtype=np.float64),
    )


__all__ = [
    "DirichletGrid2D",
    "LinearizedReactionDiffusionCorrection",
    "ReactionDiffusionLinearSolveError",
    "ReactionDiffusionNonlinearSolveError",
    "ReactionDiffusionNewtonStep",
    "ReactionDiffusionTruth",
    "grid_l2_inner",
    "grid_l2_norm",
    "jacobian_finite_difference_relative_error",
    "manufactured_asymmetric_reaction_diffusion_case",
    "manufactured_reaction_diffusion_case",
    "reaction_diffusion_jacobian_action",
    "reaction_diffusion_jacobian_matrix",
    "reaction_diffusion_jacobian_transpose_action",
    "reaction_diffusion_weighted_jacobian_transpose_action",
    "reaction_diffusion_residual",
    "resample_rectangular_field",
    "residual_product_inner",
    "residual_product_norm",
    "solve_linearized_reaction_diffusion",
    "solve_reaction_diffusion_truth",
]
