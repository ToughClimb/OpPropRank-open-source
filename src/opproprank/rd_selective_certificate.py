"""Operator-aligned selective certificates for static reaction--diffusion.

The theorem applies only after homogeneous Dirichlet values have been
eliminated.  All matrices and vectors in this module therefore live on the
interior degrees of freedom, with ``h**2`` times the Euclidean dot product.
Floating-point upper bounds include a solve-defect term derived from an
analytic coercivity lower bound.  They remain numerical audits rather than
outward-rounded interval certificates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

from .reaction_diffusion import (
    DirichletGrid2D,
    reaction_diffusion_jacobian_matrix,
    reaction_diffusion_residual,
)


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DualNormAudit:
    """One real-arithmetic dual-norm upper-bound computation."""

    approximate_energy_norm: float
    solve_defect_h_norm: float
    solve_defect_bound: float
    float_inflation: float
    upper_bound: float
    relative_euclidean_residual: float
    iterations: int


@dataclass(frozen=True)
class CertificateCase:
    """Truth-free certificate outputs for one frozen candidate library."""

    proxy: FloatArray
    common_state: FloatArray
    matrix: csr_matrix
    coercivity_lower_bound: float
    matrix_symmetry_max_abs: float
    matrix_minimum_diagonal: float
    residual_dual: DualNormAudit
    candidate_losses: FloatArray
    selected_index: int
    strict_top1_certified: bool
    tolerant_top1_certified: bool
    comparison_gram: FloatArray
    comparison_solutions: FloatArray
    comparison_audits: tuple[DualNormAudit, ...]
    pair_rows: tuple[dict[str, Any], ...]


def interior_vector(
    values: ArrayLike,
    *,
    grid: DirichletGrid2D,
    name: str,
    boundary_tolerance: float = 0.0,
) -> FloatArray:
    """Validate a zero-boundary field and return its interior vector."""

    field = np.asarray(values, dtype=np.float64)
    expected = (grid.total_points, grid.total_points)
    if field.shape != expected:
        raise ValueError(f"{name} must have shape {expected}")
    if not np.all(np.isfinite(field)):
        raise ValueError(f"{name} must be finite")
    if not np.isfinite(boundary_tolerance) or boundary_tolerance < 0.0:
        raise ValueError("boundary_tolerance must be finite and nonnegative")
    boundary_max = float(np.max(np.abs(field[grid.boundary_mask])))
    if boundary_max > boundary_tolerance:
        raise ValueError(
            f"{name} violates the zero-boundary contract: {boundary_max:.6e}"
        )
    return np.asarray(field[1:-1, 1:-1].reshape(-1), dtype=np.float64)


def interior_h_inner(left: ArrayLike, right: ArrayLike, *, spacing: float) -> float:
    """Interior discrete ``L2`` inner product."""

    lhs = np.asarray(left, dtype=np.float64).reshape(-1)
    rhs = np.asarray(right, dtype=np.float64).reshape(-1)
    if lhs.shape != rhs.shape or not np.all(np.isfinite(lhs)) or not np.all(
        np.isfinite(rhs)
    ):
        raise ValueError("interior vectors must be matching and finite")
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be finite and positive")
    return float(spacing**2 * np.dot(lhs, rhs))


def interior_h_norm(values: ArrayLike, *, spacing: float) -> float:
    """Interior discrete ``L2`` norm."""

    squared = interior_h_inner(values, values, spacing=spacing)
    return float(np.sqrt(max(0.0, squared)))


def analytic_coercivity_lower_bound(
    *,
    coefficient_minimum: float,
    reaction_linear: float,
    reaction_cubic: float,
    proxy_interior: ArrayLike,
    grid: DirichletGrid2D,
) -> float:
    """Return a closed-form lower bound for ``lambda_min(M_s)``."""

    values = np.asarray(proxy_interior, dtype=np.float64).reshape(-1)
    scalars = (coefficient_minimum, reaction_linear, reaction_cubic)
    if any(not np.isfinite(value) or value <= 0.0 for value in scalars):
        raise ValueError("coefficient and reaction parameters must be positive")
    if not np.all(np.isfinite(values)):
        raise ValueError("proxy_interior must be finite")
    m = int(grid.interior_points)
    h = float(grid.physical_spacing)
    laplacian_first = 8.0 * np.sin(np.pi / (2.0 * (m + 1))) ** 2 / h**2
    reaction_part = 0.75 * reaction_cubic * float(np.min(values * values))
    return float(
        reaction_linear + coefficient_minimum * laplacian_first + reaction_part
    )


def operator_aligned_matrix(
    proxy: ArrayLike,
    *,
    coefficient: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
    boundary_tolerance: float = 0.0,
) -> csr_matrix:
    """Assemble ``K_h + lambda I + 3 gamma diag(s^2) / 4`` on the interior."""

    state = np.asarray(proxy, dtype=np.float64)
    interior_vector(
        state,
        grid=grid,
        name="proxy",
        boundary_tolerance=boundary_tolerance,
    )
    # J(s/2) has the desired cubic diagonal:
    # 3*gamma*(s/2)^2 = 3*gamma*s^2/4.
    complete = reaction_diffusion_jacobian_matrix(
        0.5 * state,
        coefficient=coefficient,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    total = grid.total_points
    indices = np.arange(total * total, dtype=np.int64).reshape(total, total)
    interior = indices[1:-1, 1:-1].reshape(-1)
    return complete[interior][:, interior].tocsr()


class AuditedSPDInverse:
    """Reusable approximate inverse with residual-based norm inflation."""

    def __init__(
        self,
        matrix: csr_matrix,
        *,
        spacing: float,
        coercivity_lower_bound: float,
        relative_tolerance: float,
        maximum_iterations: int,
        preconditioner: str,
        float_inflation_epsilon_factor: float,
    ) -> None:
        self.matrix = matrix.tocsr()
        self.spacing = float(spacing)
        self.coercivity_lower_bound = float(coercivity_lower_bound)
        self.relative_tolerance = float(relative_tolerance)
        self.maximum_iterations = int(maximum_iterations)
        self.preconditioner_name = str(preconditioner)
        self.float_inflation_epsilon_factor = float(
            float_inflation_epsilon_factor
        )
        if self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError("matrix must be square")
        if self.coercivity_lower_bound <= 0.0:
            raise ValueError("coercivity_lower_bound must be positive")
        if not 0.0 < self.relative_tolerance < 1.0:
            raise ValueError("relative_tolerance must lie in (0, 1)")
        if self.maximum_iterations < 1:
            raise ValueError("maximum_iterations must be positive")
        if (
            not np.isfinite(self.float_inflation_epsilon_factor)
            or self.float_inflation_epsilon_factor < 0.0
        ):
            raise ValueError("float inflation factor must be nonnegative")
        diagonal = np.asarray(self.matrix.diagonal(), dtype=np.float64)
        if np.any(diagonal <= 0.0):
            raise ValueError("matrix diagonal must be positive")
        if self.preconditioner_name == "jacobi":
            self.preconditioner = LinearOperator(
                self.matrix.shape,
                matvec=lambda value: np.asarray(value, dtype=np.float64) / diagonal,
                dtype=np.float64,
            )
        elif self.preconditioner_name == "pyamg_ruge_stuben_v1":
            from pyamg import ruge_stuben_solver

            hierarchy = ruge_stuben_solver(self.matrix, max_coarse=100)
            self.preconditioner = hierarchy.aspreconditioner(cycle="V")
        else:
            raise ValueError("unsupported preconditioner")

    def audit_from_approximation(
        self,
        right_hand_side: ArrayLike,
        approximation: ArrayLike,
        *,
        iterations: int,
    ) -> DualNormAudit:
        rhs = np.asarray(right_hand_side, dtype=np.float64).reshape(-1)
        resolved = np.asarray(approximation, dtype=np.float64).reshape(-1)
        if rhs.shape != (self.matrix.shape[0],) or resolved.shape != rhs.shape:
            raise ValueError("linear vectors disagree with matrix")
        action = np.asarray(self.matrix @ resolved, dtype=np.float64)
        defect = rhs - action
        defect_h_norm = interior_h_norm(defect, spacing=self.spacing)
        solve_defect_bound = defect_h_norm / np.sqrt(
            self.coercivity_lower_bound
        )
        approximate_squared = interior_h_inner(
            resolved,
            action,
            spacing=self.spacing,
        )
        negative_allowance = (
            self.float_inflation_epsilon_factor
            * np.finfo(np.float64).eps
            * max(1.0, abs(approximate_squared))
        )
        if approximate_squared < -negative_allowance:
            raise FloatingPointError("computed matrix energy is negative")
        approximate_norm = float(np.sqrt(max(0.0, approximate_squared)))
        uninflated = approximate_norm + solve_defect_bound
        float_inflation = (
            self.float_inflation_epsilon_factor
            * np.finfo(np.float64).eps
            * max(1.0, approximate_norm, solve_defect_bound, uninflated)
        )
        upper = uninflated + float_inflation
        relative = float(
            np.linalg.norm(defect)
            / max(np.linalg.norm(rhs), np.finfo(np.float64).tiny)
        )
        return DualNormAudit(
            approximate_energy_norm=approximate_norm,
            solve_defect_h_norm=defect_h_norm,
            solve_defect_bound=float(solve_defect_bound),
            float_inflation=float(float_inflation),
            upper_bound=float(upper),
            relative_euclidean_residual=relative,
            iterations=int(iterations),
        )

    def solve(self, right_hand_side: ArrayLike) -> tuple[FloatArray, DualNormAudit]:
        rhs = np.asarray(right_hand_side, dtype=np.float64).reshape(-1)
        if rhs.shape != (self.matrix.shape[0],) or not np.all(np.isfinite(rhs)):
            raise ValueError("right_hand_side disagrees with matrix")
        if float(np.linalg.norm(rhs)) <= np.finfo(np.float64).tiny:
            zero = np.zeros_like(rhs)
            return zero, self.audit_from_approximation(rhs, zero, iterations=0)
        iterations = 0

        def count(_: FloatArray) -> None:
            nonlocal iterations
            iterations += 1

        solution, info = cg(
            self.matrix,
            rhs,
            M=self.preconditioner,
            rtol=self.relative_tolerance,
            atol=0.0,
            maxiter=self.maximum_iterations,
            callback=count,
        )
        if info != 0:
            raise RuntimeError(
                f"certificate inverse solve failed: info={info}, iterations={iterations}"
            )
        resolved = np.asarray(solution, dtype=np.float64)
        return resolved, self.audit_from_approximation(
            rhs,
            resolved,
            iterations=iterations,
        )


def _comparison_coefficients(count: int, left: int, right: int) -> FloatArray:
    coefficients = np.zeros(count - 1, dtype=np.float64)
    if left > 0:
        coefficients[left - 1] += 1.0
    if right > 0:
        coefficients[right - 1] -= 1.0
    return coefficients


def build_selective_certificate(
    candidates: ArrayLike,
    proxy: ArrayLike,
    common_state: ArrayLike,
    *,
    coefficient: ArrayLike,
    forcing: ArrayLike,
    reaction_linear: float,
    reaction_cubic: float,
    grid: DirichletGrid2D,
    truth_loss_tolerance: float,
    relative_tolerance: float,
    maximum_iterations: int,
    preconditioner: str,
    float_inflation_epsilon_factor: float,
    boundary_tolerance: float = 0.0,
) -> CertificateCase:
    """Build pairwise and top-1 certificates without accessing truth."""

    values = np.asarray(candidates, dtype=np.float64)
    expected = (grid.total_points, grid.total_points)
    if values.ndim != 3 or values.shape[1:] != expected or values.shape[0] < 2:
        raise ValueError("candidates have an invalid shape")
    candidate_interior = np.stack(
        [
            interior_vector(
                candidate,
                grid=grid,
                name=f"candidate[{index}]",
                boundary_tolerance=boundary_tolerance,
            )
            for index, candidate in enumerate(values)
        ]
    )
    proxy_field = np.asarray(proxy, dtype=np.float64)
    proxy_interior = interior_vector(
        proxy_field,
        grid=grid,
        name="proxy",
        boundary_tolerance=boundary_tolerance,
    )
    common_field = np.asarray(common_state, dtype=np.float64)
    interior_vector(
        common_field,
        grid=grid,
        name="common_state",
        boundary_tolerance=boundary_tolerance,
    )
    coefficient_field = np.asarray(coefficient, dtype=np.float64)
    matrix = operator_aligned_matrix(
        proxy_field,
        coefficient=coefficient_field,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
        boundary_tolerance=boundary_tolerance,
    )
    asymmetry = matrix - matrix.T
    symmetry_max = (
        0.0 if asymmetry.nnz == 0 else float(np.max(np.abs(asymmetry.data)))
    )
    coercivity = analytic_coercivity_lower_bound(
        coefficient_minimum=float(np.min(coefficient_field)),
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        proxy_interior=proxy_interior,
        grid=grid,
    )
    inverse = AuditedSPDInverse(
        matrix,
        spacing=grid.physical_spacing,
        coercivity_lower_bound=coercivity,
        relative_tolerance=relative_tolerance,
        maximum_iterations=maximum_iterations,
        preconditioner=preconditioner,
        float_inflation_epsilon_factor=float_inflation_epsilon_factor,
    )
    residual_field = reaction_diffusion_residual(
        proxy_field,
        coefficient=coefficient_field,
        forcing=forcing,
        reaction_linear=reaction_linear,
        reaction_cubic=reaction_cubic,
        grid=grid,
    )
    residual = interior_vector(
        residual_field,
        grid=grid,
        name="proxy residual",
        boundary_tolerance=boundary_tolerance,
    )
    _, residual_dual = inverse.solve(residual)

    # A canonical spanning family; it may be rank deficient when candidates
    # coincide or their differences are linearly dependent.
    comparison_directions = candidate_interior[1:] - candidate_interior[0]
    basis_solutions: list[FloatArray] = []
    basis_audits: list[DualNormAudit] = []
    for direction in comparison_directions:
        solution, audit = inverse.solve(direction)
        basis_solutions.append(solution)
        basis_audits.append(audit)
    solution_matrix = np.stack(basis_solutions, axis=1)
    gram = grid.physical_spacing**2 * (
        solution_matrix.T @ (matrix @ solution_matrix)
    )
    gram = np.asarray(0.5 * (gram + gram.T), dtype=np.float64)

    difference = candidate_interior - proxy_interior[None, :]
    losses = grid.physical_spacing**2 * np.einsum(
        "nd,nd->n", difference, difference, optimize=True
    )
    selected = int(np.argmin(losses))
    pair_rows: list[dict[str, Any]] = []
    pair_bounds: dict[tuple[int, int], float] = {}
    count = values.shape[0]
    for left in range(count):
        for right in range(left + 1, count):
            coefficients = _comparison_coefficients(count, left, right)
            approximate = solution_matrix @ coefficients
            direction = candidate_interior[left] - candidate_interior[right]
            direction_audit = inverse.audit_from_approximation(
                direction,
                approximate,
                iterations=sum(
                    basis_audits[index].iterations
                    for index, value in enumerate(coefficients)
                    if value != 0.0
                ),
            )
            bound = 2.0 * residual_dual.upper_bound * direction_audit.upper_bound
            bound += (
                float_inflation_epsilon_factor
                * np.finfo(np.float64).eps
                * max(1.0, abs(bound))
            )
            gap = float(losses[left] - losses[right])
            certified = abs(gap) > bound
            pair_bounds[(left, right)] = float(bound)
            pair_rows.append(
                {
                    "left_index": left,
                    "right_index": right,
                    "proxy_gap_left_minus_right": gap,
                    "proxy_abs_margin": abs(gap),
                    "direction_dual_upper": direction_audit.upper_bound,
                    "direction_solve_defect_bound": (
                        direction_audit.solve_defect_bound
                    ),
                    "pair_gap_error_bound": float(bound),
                    "bound_to_margin_ratio": (
                        float(bound / abs(gap)) if gap != 0.0 else float("inf")
                    ),
                    "pair_certified": certified,
                    "proxy_preference": (
                        left if gap < 0.0 else right if gap > 0.0 else -1
                    ),
                }
            )

    strict_top1 = True
    tolerant_top1 = True
    for competitor in range(count):
        if competitor == selected:
            continue
        key = (min(selected, competitor), max(selected, competitor))
        bound = pair_bounds[key]
        advantage = float(losses[competitor] - losses[selected])
        strict_top1 = strict_top1 and advantage > bound
        tolerant_top1 = tolerant_top1 and (-advantage + bound) <= float(
            truth_loss_tolerance
        )
    return CertificateCase(
        proxy=proxy_field,
        common_state=common_field,
        matrix=matrix,
        coercivity_lower_bound=coercivity,
        matrix_symmetry_max_abs=symmetry_max,
        matrix_minimum_diagonal=float(np.min(matrix.diagonal())),
        residual_dual=residual_dual,
        candidate_losses=np.asarray(losses, dtype=np.float64),
        selected_index=selected,
        strict_top1_certified=bool(strict_top1),
        tolerant_top1_certified=bool(tolerant_top1),
        comparison_gram=gram,
        comparison_solutions=solution_matrix,
        comparison_audits=tuple(basis_audits),
        pair_rows=tuple(pair_rows),
    )


def energy_norm(
    values: ArrayLike,
    matrix: csr_matrix,
    *,
    spacing: float,
) -> float:
    """Return ``sqrt(<v, M v>_h)`` for retrospective containment checks."""

    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.shape != (matrix.shape[0],):
        raise ValueError("values disagree with matrix")
    squared = interior_h_inner(vector, matrix @ vector, spacing=spacing)
    if squared < -256.0 * np.finfo(np.float64).eps * max(1.0, abs(squared)):
        raise FloatingPointError("energy norm became negative")
    return float(np.sqrt(max(0.0, squared)))


__all__ = [
    "AuditedSPDInverse",
    "CertificateCase",
    "DualNormAudit",
    "analytic_coercivity_lower_bound",
    "build_selective_certificate",
    "energy_norm",
    "interior_h_inner",
    "interior_h_norm",
    "interior_vector",
    "operator_aligned_matrix",
]
