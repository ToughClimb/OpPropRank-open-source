"""Comparison-subspace residual decoders.

The routines in this module implement the finite-dimensional algebra used by
the first implementation audit.  They deliberately accept assembled residuals
and Jacobians: PDE discretizations remain responsible for assembling the
*complete* constraint, including initial and boundary conditions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SolveAccounting:
    """Physics-oracle work performed for one deployment input."""

    residual_evaluations: int
    jacobian_builds: int
    linear_solves: int
    primal_solves: int = 0
    adjoint_solves: int = 0


@dataclass(frozen=True)
class ComparisonEstimate:
    """Estimated truth coordinates and the induced candidate ranking."""

    # Linear coordinates B.T M y, retained for the theoretical projection.
    coordinates: FloatArray
    # Numerically stable affine coordinates B.T M (y - y_anchor).
    centered_coordinates: FloatArray
    projected_truth: FloatArray
    # Scores are comparable across candidates for this input but can be
    # signed because a candidate-independent squared-loss constant is omitted.
    candidate_scores: FloatArray
    ordering: NDArray[np.int64]
    accounting: SolveAccounting


def _as_float_matrix(value: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 array, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _as_float_vector(value: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a rank-1 array, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _metric_matrix(metric: ArrayLike | None, dimension: int) -> FloatArray:
    if metric is None:
        return np.eye(dimension, dtype=np.float64)
    matrix = _as_float_matrix(metric, "metric")
    if matrix.shape != (dimension, dimension):
        raise ValueError(
            f"metric must have shape {(dimension, dimension)}, got {matrix.shape}"
        )
    if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
        raise ValueError("metric must be symmetric")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("metric must be positive definite") from exc
    return matrix


def _validate_basis(
    basis: ArrayLike,
    output_dimension: int,
    metric: FloatArray,
) -> FloatArray:
    matrix = _as_float_matrix(basis, "basis")
    if matrix.shape[0] != output_dimension:
        raise ValueError(
            "basis row count must equal the task-output dimension: "
            f"{matrix.shape[0]} != {output_dimension}"
        )
    gram = matrix.T @ metric @ matrix
    if not np.allclose(
        gram,
        np.eye(matrix.shape[1], dtype=np.float64),
        rtol=1e-9,
        atol=1e-10,
    ):
        raise ValueError("basis columns must be orthonormal in the supplied metric")
    return matrix


def _solve(operator: FloatArray, rhs: FloatArray) -> FloatArray:
    """Return a consistency-checked minimum-norm linear solution.

    Every shape uses the same SVD range check. A direct square solve is not a
    safe shortcut because a mathematically singular decimal matrix can have a
    tiny nonzero floating determinant and yield a huge, invalid pseudo-solve.
    """

    left, singular_values, right_transpose = np.linalg.svd(
        operator,
        full_matrices=False,
    )
    if singular_values.size == 0:
        rank = 0
    else:
        singular_tolerance = (
            singular_values[0]
            * max(operator.shape)
            * np.finfo(np.float64).eps
        )
        rank = int(np.count_nonzero(singular_values > singular_tolerance))
    range_basis = left[:, :rank]
    range_component = range_basis @ (range_basis.T @ rhs)
    outside_range = rhs - range_component
    consistency_relative_tolerance = max(
        1e-9,
        100.0 * np.finfo(np.float64).eps * max(operator.shape),
    )
    consistency_tolerance = consistency_relative_tolerance * (
        1.0 + np.linalg.norm(rhs)
    )
    if np.linalg.norm(outside_range) > consistency_tolerance:
        raise np.linalg.LinAlgError(
            "requested task direction does not factor through the constraint"
        )
    if rank == 0:
        return np.zeros(operator.shape[1], dtype=np.float64)
    coefficients = (range_basis.T @ rhs) / singular_values[:rank]
    solution = right_transpose[:rank].T @ coefficients
    return np.asarray(solution, dtype=np.float64)


def _scores_from_centered_coordinates(
    centered_coordinates: FloatArray,
    candidate_outputs: FloatArray,
    basis: FloatArray,
    metric: FloatArray,
) -> FloatArray:
    """Return stable affine comparison scores with candidate zero as anchor."""

    anchor = candidate_outputs[0]
    differences = candidate_outputs - anchor[None, :]
    difference_norms = np.einsum(
        "ni,ij,nj->n",
        differences,
        metric,
        differences,
        optimize=True,
    )
    difference_coordinates = differences @ metric @ basis
    return difference_norms - 2.0 * (
        difference_coordinates @ centered_coordinates
    )


def csr_primal(
    *,
    reference_state: ArrayLike,
    residual: ArrayLike,
    jacobian: ArrayLike,
    task_matrix: ArrayLike,
    candidate_outputs: ArrayLike,
    basis: ArrayLike,
    metric: ArrayLike | None = None,
) -> ComparisonEstimate:
    """Estimate all comparison coordinates with one shared primal solve.

    The correction obeys ``J delta = -A(w)``.  This minus sign is part of the
    public numerical contract and is covered by a sign-mutation test.
    """

    state = _as_float_vector(reference_state, "reference_state")
    defect = _as_float_vector(residual, "residual")
    jac = _as_float_matrix(jacobian, "jacobian")
    task = _as_float_matrix(task_matrix, "task_matrix")
    candidates = _as_float_matrix(candidate_outputs, "candidate_outputs")

    if jac.shape != (defect.size, state.size):
        raise ValueError(
            "jacobian shape must be (residual_dimension, state_dimension)"
        )
    if task.shape[1] != state.size:
        raise ValueError("task_matrix column count must equal state dimension")
    if candidates.shape[1] != task.shape[0]:
        raise ValueError(
            "candidate_outputs width must equal task output dimension"
        )

    metric_matrix = _metric_matrix(metric, task.shape[0])
    comparison_basis = _validate_basis(basis, task.shape[0], metric_matrix)

    correction = _solve(jac, -defect)
    estimated_truth = task @ (state + correction)
    anchor = candidates[0]
    centered_coordinates = (
        comparison_basis.T @ metric_matrix @ (estimated_truth - anchor)
    )
    anchor_coordinates = comparison_basis.T @ metric_matrix @ anchor
    coordinates = centered_coordinates + anchor_coordinates
    projected_truth = comparison_basis @ coordinates
    scores = _scores_from_centered_coordinates(
        centered_coordinates, candidates, comparison_basis, metric_matrix
    )
    return ComparisonEstimate(
        coordinates=coordinates,
        centered_coordinates=centered_coordinates,
        projected_truth=projected_truth,
        candidate_scores=scores,
        ordering=np.argsort(scores, kind="stable"),
        accounting=SolveAccounting(
            residual_evaluations=1,
            jacobian_builds=1,
            linear_solves=1,
            primal_solves=1,
        ),
    )


def csr_adjoint(
    *,
    reference_state: ArrayLike,
    residual: ArrayLike,
    jacobian: ArrayLike,
    task_matrix: ArrayLike,
    candidate_outputs: ArrayLike,
    basis: ArrayLike,
    metric: ArrayLike | None = None,
) -> ComparisonEstimate:
    """Estimate comparison coordinates using one adjoint per basis vector."""

    state = _as_float_vector(reference_state, "reference_state")
    defect = _as_float_vector(residual, "residual")
    jac = _as_float_matrix(jacobian, "jacobian")
    task = _as_float_matrix(task_matrix, "task_matrix")
    candidates = _as_float_matrix(candidate_outputs, "candidate_outputs")

    if jac.shape != (defect.size, state.size):
        raise ValueError(
            "jacobian shape must be (residual_dimension, state_dimension)"
        )
    if task.shape[1] != state.size:
        raise ValueError("task_matrix column count must equal state dimension")
    if candidates.shape[1] != task.shape[0]:
        raise ValueError(
            "candidate_outputs width must equal task output dimension"
        )

    metric_matrix = _metric_matrix(metric, task.shape[0])
    comparison_basis = _validate_basis(basis, task.shape[0], metric_matrix)
    reference_output = task @ state
    anchor = candidates[0]
    reference_centered_coordinates = (
        comparison_basis.T @ metric_matrix @ (reference_output - anchor)
    )

    centered_coordinates = reference_centered_coordinates.copy()
    for column in range(comparison_basis.shape[1]):
        task_gradient = task.T @ metric_matrix @ comparison_basis[:, column]
        adjoint = _solve(jac.T, task_gradient)
        centered_coordinates[column] -= adjoint @ defect

    anchor_coordinates = comparison_basis.T @ metric_matrix @ anchor
    coordinates = centered_coordinates + anchor_coordinates
    projected_truth = comparison_basis @ coordinates
    scores = _scores_from_centered_coordinates(
        centered_coordinates, candidates, comparison_basis, metric_matrix
    )
    rank = comparison_basis.shape[1]
    return ComparisonEstimate(
        coordinates=coordinates,
        centered_coordinates=centered_coordinates,
        projected_truth=projected_truth,
        candidate_scores=scores,
        ordering=np.argsort(scores, kind="stable"),
        accounting=SolveAccounting(
            residual_evaluations=1,
            jacobian_builds=1,
            linear_solves=rank,
            adjoint_solves=rank,
        ),
    )
