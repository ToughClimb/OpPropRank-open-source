"""Finite-candidate comparison geometry in a weighted Hilbert space.

Vectors are represented in :math:`R^d` and the Hilbert inner product is
``x.T @ metric @ y`` for a fixed symmetric positive-definite ``metric``.
Candidate arrays use shape ``(n_candidates, d)`` and bases use shape
``(d, rank)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]


def _as_float64_array(value: ArrayLike, *, name: str, ndim: int) -> FloatArray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real-valued")
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validate_metric(metric: ArrayLike, dimension: int) -> tuple[FloatArray, FloatArray]:
    matrix = _as_float64_array(metric, name="metric", ndim=2)
    if matrix.shape != (dimension, dimension):
        raise ValueError(
            f"metric must have shape ({dimension}, {dimension}), got {matrix.shape}"
        )
    if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-14):
        raise ValueError("metric must be symmetric")

    # Symmetrization removes harmless representation-level asymmetry after the
    # explicit check and gives Cholesky exactly the matrix used downstream.
    matrix = 0.5 * (matrix + matrix.T)
    try:
        cholesky = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("metric must be positive definite") from error
    return matrix, cholesky


def _validate_candidates(candidates: ArrayLike) -> FloatArray:
    array = _as_float64_array(candidates, name="candidates", ndim=2)
    if array.shape[0] == 0:
        raise ValueError("candidates must contain at least one candidate")
    if array.shape[1] == 0:
        raise ValueError("candidate dimension must be positive")
    return array


def _validate_vector(vector: ArrayLike, dimension: int, *, name: str) -> FloatArray:
    array = _as_float64_array(vector, name=name, ndim=1)
    if array.shape != (dimension,):
        raise ValueError(f"{name} must have shape ({dimension},), got {array.shape}")
    return array


def _validate_basis(
    basis: ArrayLike,
    metric: FloatArray,
    *,
    check_orthonormal: bool = True,
) -> FloatArray:
    array = _as_float64_array(basis, name="basis", ndim=2)
    dimension = metric.shape[0]
    if array.shape[0] != dimension:
        raise ValueError(
            f"basis must have shape ({dimension}, rank), got {array.shape}"
        )
    if array.shape[1] > dimension:
        raise ValueError("basis rank cannot exceed the ambient dimension")
    if check_orthonormal and array.shape[1]:
        gram = array.T @ metric @ array
        identity = np.eye(array.shape[1], dtype=np.float64)
        # Whitening followed by a triangular solve accumulates error
        # proportional to the metric condition number. A fixed threshold can
        # reject a basis produced by ``comparison_subspace`` itself.
        conditioning = float(np.linalg.cond(metric))
        tolerance = min(
            1e-4,
            max(
                1e-10,
                100.0 * np.finfo(np.float64).eps * conditioning,
            ),
        )
        if not np.allclose(gram, identity, rtol=tolerance, atol=tolerance):
            raise ValueError("basis columns must be metric-orthonormal")
    return array


@dataclass(frozen=True)
class ComparisonSubspace:
    """A numerically resolved finite-candidate comparison subspace.

    ``basis`` has metric-orthonormal columns. ``projector`` maps ambient
    vectors to the subspace and is generally not Euclidean-symmetric; it is
    self-adjoint in the supplied metric.
    """

    basis: FloatArray
    projector: FloatArray
    metric: FloatArray
    singular_values: FloatArray
    rank_tolerance: float
    anchor_index: int

    @property
    def rank(self) -> int:
        """Numerical dimension of the comparison subspace."""

        return self.basis.shape[1]

    def coordinates(self, vector: ArrayLike) -> FloatArray:
        """Return metric coordinates of ``vector`` in this basis."""

        value = _validate_vector(vector, self.metric.shape[0], name="vector")
        return self.basis.T @ self.metric @ value

    def project(self, vector: ArrayLike) -> FloatArray:
        """Return the metric-orthogonal projection of ``vector``."""

        value = _validate_vector(vector, self.metric.shape[0], name="vector")
        return self.projector @ value


def squared_hilbert_losses(
    truth: ArrayLike,
    candidates: ArrayLike,
    metric: ArrayLike,
) -> FloatArray:
    """Return squared losses to all candidates under a fixed SPD metric."""

    candidate_array = _validate_candidates(candidates)
    dimension = candidate_array.shape[1]
    truth_array = _validate_vector(truth, dimension, name="truth")
    metric_array, _ = _validate_metric(metric, dimension)
    residuals = candidate_array - truth_array[None, :]
    return np.einsum(
        "ni,ij,nj->n", residuals, metric_array, residuals, optimize=True
    )


def comparison_subspace(
    candidates: ArrayLike,
    metric: ArrayLike,
    *,
    anchor_index: int = 0,
    rank_tolerance: float | None = None,
) -> ComparisonSubspace:
    """Construct a stable metric-orthonormal comparison basis and projector.

    Candidate differences are transformed by the Cholesky factor of the
    metric and resolved with an SVD. When ``rank_tolerance`` is ``None``, the
    standard scale-aware threshold

    ``largest_singular_value * max(matrix.shape) * eps(float64)``

    is used. An explicit tolerance is absolute in the whitened coordinates.
    """

    candidate_array = _validate_candidates(candidates)
    candidate_count, dimension = candidate_array.shape
    if isinstance(anchor_index, (bool, np.bool_)) or not isinstance(
        anchor_index, (int, np.integer)
    ):
        raise TypeError("anchor_index must be an integer")
    anchor = int(anchor_index)
    if not 0 <= anchor < candidate_count:
        raise IndexError(
            f"anchor_index {anchor} is outside [0, {candidate_count})"
        )
    metric_array, cholesky = _validate_metric(metric, dimension)

    differences = (candidate_array - candidate_array[anchor]).T
    differences = np.delete(differences, anchor, axis=1)
    whitened = cholesky.T @ differences

    if whitened.shape[1] == 0:
        singular_values = np.empty(0, dtype=np.float64)
        whitened_basis = np.empty((dimension, 0), dtype=np.float64)
        tolerance = 0.0 if rank_tolerance is None else float(rank_tolerance)
    else:
        left_vectors, singular_values, _ = np.linalg.svd(
            whitened, full_matrices=False
        )
        if rank_tolerance is None:
            largest = float(singular_values[0]) if singular_values.size else 0.0
            tolerance = (
                largest
                * max(whitened.shape)
                * np.finfo(np.float64).eps
            )
        else:
            tolerance = float(rank_tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("rank_tolerance must be finite and non-negative")
        rank = int(np.count_nonzero(singular_values > tolerance))
        whitened_basis = left_vectors[:, :rank]

    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("rank_tolerance must be finite and non-negative")

    # M = L L.T and ||x||_M = ||L.T x||_2. Thus L.T B = U makes B
    # metric-orthonormal whenever U is Euclidean-orthonormal.
    basis = np.linalg.solve(cholesky.T, whitened_basis)
    projector = basis @ basis.T @ metric_array
    return ComparisonSubspace(
        basis=np.asarray(basis, dtype=np.float64),
        projector=np.asarray(projector, dtype=np.float64),
        metric=metric_array,
        singular_values=np.asarray(singular_values, dtype=np.float64),
        rank_tolerance=tolerance,
        anchor_index=anchor,
    )


def project_onto_subspace(
    vector: ArrayLike,
    basis: ArrayLike,
    metric: ArrayLike,
) -> FloatArray:
    """Project a vector using a supplied metric-orthonormal basis."""

    basis_array = _as_float64_array(basis, name="basis", ndim=2)
    dimension = basis_array.shape[0]
    if dimension == 0:
        raise ValueError("basis ambient dimension must be positive")
    metric_array, _ = _validate_metric(metric, dimension)
    basis_array = _validate_basis(basis_array, metric_array)
    vector_array = _validate_vector(vector, dimension, name="vector")
    return basis_array @ (basis_array.T @ metric_array @ vector_array)


def projected_ranking_scores(
    projected_truth: ArrayLike,
    candidates: ArrayLike,
    metric: ArrayLike,
) -> FloatArray:
    """Return candidate scores determined by the projected truth.

    The returned score for candidate ``i`` is
    ``||y_i||_M^2 - 2 <projected_truth, y_i>_M``. It differs from the full
    squared loss by one candidate-independent constant whenever
    ``projected_truth`` is the projection onto the candidate comparison
    subspace.
    """

    candidate_array = _validate_candidates(candidates)
    dimension = candidate_array.shape[1]
    projected = _validate_vector(
        projected_truth, dimension, name="projected_truth"
    )
    metric_array, _ = _validate_metric(metric, dimension)
    candidate_norms = np.einsum(
        "ni,ij,nj->n",
        candidate_array,
        metric_array,
        candidate_array,
        optimize=True,
    )
    linear_terms = candidate_array @ metric_array @ projected
    return candidate_norms - 2.0 * linear_terms


def pairwise_contrasts(
    projected_truth: ArrayLike,
    candidates: ArrayLike,
    metric: ArrayLike,
) -> FloatArray:
    """Recover all pairwise contrasts from the projected truth.

    The convention is fixed as ``contrast[i, j] = R_j - R_i``.
    """

    scores = projected_ranking_scores(projected_truth, candidates, metric)
    return scores[None, :] - scores[:, None]


def ranking_from_projected_truth(
    projected_truth: ArrayLike,
    candidates: ArrayLike,
    metric: ArrayLike,
) -> NDArray[np.int64]:
    """Return candidate indices in nondecreasing recovered-loss order."""

    scores = projected_ranking_scores(projected_truth, candidates, metric)
    return np.argsort(scores, kind="stable")


def random_same_rank_subspace(
    metric: ArrayLike,
    rank: int,
    *,
    rng: np.random.Generator | int | None = None,
) -> FloatArray:
    """Draw a random metric-orthonormal basis of a requested control rank."""

    metric_array = _as_float64_array(metric, name="metric", ndim=2)
    if metric_array.shape[0] == 0 or metric_array.shape[0] != metric_array.shape[1]:
        raise ValueError("metric must be a nonempty square matrix")
    dimension = metric_array.shape[0]
    metric_array, cholesky = _validate_metric(metric_array, dimension)
    if isinstance(rank, (bool, np.bool_)) or not isinstance(
        rank, (int, np.integer)
    ):
        raise TypeError("rank must be an integer")
    integer_rank = int(rank)
    if not 0 <= integer_rank <= dimension:
        raise ValueError(f"rank must be in [0, {dimension}]")
    if integer_rank == 0:
        return np.empty((dimension, 0), dtype=np.float64)

    generator = np.random.default_rng(rng)
    gaussian = generator.standard_normal((dimension, integer_rank), dtype=np.float64)
    whitened_basis, triangular = np.linalg.qr(gaussian, mode="reduced")
    if np.any(np.abs(np.diag(triangular)) <= np.finfo(np.float64).tiny):
        raise np.linalg.LinAlgError("failed to draw a full-rank random subspace")
    basis = np.linalg.solve(cholesky.T, whitened_basis)
    return np.asarray(basis, dtype=np.float64)


__all__ = [
    "ComparisonSubspace",
    "pairwise_contrasts",
    "comparison_subspace",
    "project_onto_subspace",
    "projected_ranking_scores",
    "random_same_rank_subspace",
    "ranking_from_projected_truth",
    "squared_hilbert_losses",
]
