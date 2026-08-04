"""Candidate-bundle geometry and task-restricted stability diagnostics.

This module contains deterministic numerical primitives used by the
post-truth R037 audit.  The audit is explicitly exploratory: it decomposes
already-observed cross-resolution changes, but it does not tune candidates or
promote any finding to confirmatory evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.stats import rankdata, spearmanr

from opproprank.burgers import (
    PeriodicFourierGrid,
    TimeGrid,
    burgers_jacobian_transpose_action,
    dealiased_product,
    fourier_derivative,
)


FloatArray = NDArray[np.float64]
Int8Array = NDArray[np.int8]


def _finite(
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


def terminal_inner(
    left: ArrayLike,
    right: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
) -> float:
    lhs = _finite(left, name="left terminal field", ndim=1)
    rhs = _finite(right, name="right terminal field", ndim=1)
    if lhs.shape != (grid.num_points,) or rhs.shape != lhs.shape:
        raise ValueError("terminal fields do not match the grid")
    return float(grid.physical_spacing * (lhs @ rhs))


def terminal_norm(
    value: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
) -> float:
    array = _finite(value, name="terminal field", ndim=1)
    return float(np.sqrt(max(0.0, terminal_inner(array, array, grid=grid))))


def terminal_frobenius_norm(
    values: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
) -> float:
    array = _finite(values, name="terminal field matrix", ndim=2)
    if array.shape[1] != grid.num_points:
        raise ValueError("terminal field matrix does not match the grid")
    return float(
        np.sqrt(
            max(
                0.0,
                grid.physical_spacing
                * float(np.einsum("ni,ni->", array, array, optimize=True)),
            )
        )
    )


@dataclass(frozen=True)
class CenteredComparison:
    """Centered physical-metric SVD of a finite candidate set."""

    mean: FloatArray
    basis: FloatArray
    coordinates: FloatArray
    singular_values: FloatArray
    rank: int
    tolerance: float


def centered_comparison_svd(
    terminal_candidates: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
    relative_tolerance: float,
) -> CenteredComparison:
    """Compute a permutation-invariant centered comparison SVD."""

    candidates = _finite(
        terminal_candidates,
        name="terminal candidates",
        ndim=2,
    )
    if candidates.shape[0] < 2 or candidates.shape[1] != grid.num_points:
        raise ValueError("terminal candidates do not match the grid")
    if not 0.0 <= relative_tolerance < 1.0:
        raise ValueError("relative_tolerance must lie in [0, 1)")
    mean = np.mean(candidates, axis=0)
    centered = candidates - mean[None, :]
    whitened = np.sqrt(grid.physical_spacing) * centered.T
    left, singular_values, _ = np.linalg.svd(whitened, full_matrices=False)
    largest = float(singular_values[0]) if singular_values.size else 0.0
    tolerance = max(
        relative_tolerance * largest,
        largest * max(whitened.shape) * np.finfo(np.float64).eps,
    )
    rank = int(np.count_nonzero(singular_values > tolerance))
    basis = left[:, :rank] / np.sqrt(grid.physical_spacing)
    coordinates = (
        grid.physical_spacing * centered @ basis
        if rank
        else np.empty((candidates.shape[0], 0), dtype=np.float64)
    )
    reconstruction = coordinates @ basis.T
    reconstruction_scale = max(
        terminal_frobenius_norm(centered, grid=grid),
        np.finfo(float).tiny,
    )
    reconstruction_error = terminal_frobenius_norm(
        reconstruction - centered,
        grid=grid,
    )
    if rank == candidates.shape[0] - 1 and (
        reconstruction_error / reconstruction_scale > 1.0e-10
    ):
        raise FloatingPointError("centered comparison reconstruction failed")
    return CenteredComparison(
        mean=np.asarray(mean, dtype=np.float64),
        basis=np.asarray(basis, dtype=np.float64),
        coordinates=np.asarray(coordinates, dtype=np.float64),
        singular_values=np.asarray(singular_values[:rank], dtype=np.float64),
        rank=rank,
        tolerance=float(tolerance),
    )


def project_terminal_fields(
    values: ArrayLike,
    basis: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
) -> FloatArray:
    fields = _finite(values, name="terminal fields")
    modes = _finite(basis, name="comparison basis", ndim=2)
    if fields.shape[-1] != grid.num_points:
        raise ValueError("terminal fields do not match the grid")
    if modes.shape[0] != grid.num_points:
        raise ValueError("comparison basis does not match the grid")
    return np.asarray(
        grid.physical_spacing * fields @ modes,
        dtype=np.float64,
    )


@dataclass(frozen=True)
class DriftDecomposition:
    """Common, tangential, normal, core, and tail candidate drift."""

    common: FloatArray
    centered: FloatArray
    tangential: FloatArray
    normal: FloatArray
    core: FloatArray
    tail: FloatArray
    common_ratio: float
    tangential_ratio: float
    normal_ratio: float
    core_ratio: float
    tail_ratio: float
    total_norm: float
    centered_norm: float
    common_norm: float
    tangential_norm: float
    normal_norm: float
    core_norm: float
    tail_norm: float
    comparison: CenteredComparison


def candidate_drift_decomposition(
    coarse_candidates: ArrayLike,
    fine_candidates: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
    relative_tolerance: float,
    core_rank: int,
) -> DriftDecomposition:
    """Decompose candidate drift in the coarse comparison geometry."""

    coarse = _finite(
        coarse_candidates,
        name="coarse candidates",
        ndim=2,
    )
    fine = _finite(fine_candidates, name="fine candidates", ndim=2)
    if coarse.shape != fine.shape or coarse.shape[1] != grid.num_points:
        raise ValueError("coarse and fine candidate matrices must match")
    if not 0 <= core_rank <= coarse.shape[0] - 1:
        raise ValueError("core_rank lies outside the comparison dimension")
    comparison = centered_comparison_svd(
        coarse,
        grid=grid,
        relative_tolerance=relative_tolerance,
    )
    if comparison.rank < core_rank:
        raise ValueError("core_rank exceeds the retained comparison rank")
    drift = fine - coarse
    common = np.mean(drift, axis=0)
    centered = drift - common[None, :]
    coefficients = project_terminal_fields(
        centered,
        comparison.basis,
        grid=grid,
    )
    tangential = coefficients @ comparison.basis.T
    normal = centered - tangential
    core = (
        coefficients[:, :core_rank]
        @ comparison.basis[:, :core_rank].T
    )
    tail = (
        coefficients[:, core_rank:]
        @ comparison.basis[:, core_rank:].T
    )
    total_norm = terminal_frobenius_norm(drift, grid=grid)
    centered_norm = terminal_frobenius_norm(centered, grid=grid)
    common_norm = float(np.sqrt(coarse.shape[0])) * terminal_norm(
        common,
        grid=grid,
    )
    tangential_norm = terminal_frobenius_norm(tangential, grid=grid)
    normal_norm = terminal_frobenius_norm(normal, grid=grid)
    core_norm = terminal_frobenius_norm(core, grid=grid)
    tail_norm = terminal_frobenius_norm(tail, grid=grid)
    total_denominator = max(total_norm, np.finfo(float).tiny)
    centered_denominator = max(centered_norm, np.finfo(float).tiny)
    return DriftDecomposition(
        common=np.asarray(common, dtype=np.float64),
        centered=np.asarray(centered, dtype=np.float64),
        tangential=np.asarray(tangential, dtype=np.float64),
        normal=np.asarray(normal, dtype=np.float64),
        core=np.asarray(core, dtype=np.float64),
        tail=np.asarray(tail, dtype=np.float64),
        common_ratio=float(common_norm / total_denominator),
        tangential_ratio=float(tangential_norm / centered_denominator),
        normal_ratio=float(normal_norm / centered_denominator),
        core_ratio=float(core_norm / centered_denominator),
        tail_ratio=float(tail_norm / centered_denominator),
        total_norm=total_norm,
        centered_norm=centered_norm,
        common_norm=common_norm,
        tangential_norm=tangential_norm,
        normal_norm=normal_norm,
        core_norm=core_norm,
        tail_norm=tail_norm,
        comparison=comparison,
    )


@dataclass(frozen=True)
class ModalGapAttribution:
    """Per-mode squared-loss gap contributions."""

    coordinates: FloatArray
    target_coordinates: FloatArray
    contributions: FloatArray
    partial_scores: FloatArray


def modal_gap_attribution(
    target: ArrayLike,
    terminal_candidates: ArrayLike,
    comparison: CenteredComparison,
    *,
    grid: PeriodicFourierGrid,
) -> ModalGapAttribution:
    """Compute exact retained-mode squared-loss contributions."""

    truth = _finite(target, name="target terminal field", ndim=1)
    candidates = _finite(
        terminal_candidates,
        name="terminal candidates",
        ndim=2,
    )
    if truth.shape != (grid.num_points,) or candidates.shape[1] != grid.num_points:
        raise ValueError("target/candidates do not match the grid")
    if candidates.shape[0] != comparison.coordinates.shape[0]:
        raise ValueError("comparison candidate count changed")
    target_coordinates = project_terminal_fields(
        truth - comparison.mean,
        comparison.basis,
        grid=grid,
    )
    coordinates = comparison.coordinates
    left = coordinates[:, None, :]
    right = coordinates[None, :, :]
    contributions = (
        2.0 * target_coordinates[None, None, :] * (left - right)
        + right**2
        - left**2
    )
    partial_scores = (coordinates - target_coordinates[None, :]) ** 2
    return ModalGapAttribution(
        coordinates=np.asarray(coordinates, dtype=np.float64),
        target_coordinates=np.asarray(target_coordinates, dtype=np.float64),
        contributions=np.asarray(contributions, dtype=np.float64),
        partial_scores=np.asarray(partial_scores, dtype=np.float64),
    )


def pair_gap_matrix(values: ArrayLike) -> FloatArray:
    scores = _finite(values, name="score vector", ndim=1)
    return np.asarray(scores[None, :] - scores[:, None], dtype=np.float64)


def labels_from_gaps(
    gaps: ArrayLike,
    *,
    tolerance: float,
) -> Int8Array:
    values = _finite(gaps, name="pair gaps")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and nonnegative")
    labels = np.zeros(values.shape, dtype=np.int8)
    labels[values > tolerance] = 1
    labels[values < -tolerance] = -1
    return labels


def classify_flip(
    diagnostic_label_h: int,
    diagnostic_label_fine: int,
    truth_label_h: int,
    truth_label_fine: int,
) -> str:
    diagnostic_flip = diagnostic_label_h != diagnostic_label_fine
    truth_flip = truth_label_h != truth_label_fine
    if diagnostic_flip and truth_flip:
        return "DIAGNOSTIC_AND_TRUTH_FLIP"
    if diagnostic_flip:
        return "DIAGNOSTIC_ONLY_FLIP"
    if truth_flip:
        return "TRUTH_ONLY_FLIP"
    return "NO_FLIP"


def interpret_diagnostic_flip(
    diagnostic_label_h: int,
    diagnostic_label_fine: int,
    truth_label_h: int,
    truth_label_fine: int,
) -> str:
    """Describe whether a diagnostic label change helps or hurts truth agreement."""

    if diagnostic_label_h == diagnostic_label_fine:
        return "NO_DIAGNOSTIC_FLIP"
    correct_h = diagnostic_label_h == truth_label_h
    correct_fine = diagnostic_label_fine == truth_label_fine
    if correct_h and correct_fine:
        return "TRACKS_TRUTH_AT_BOTH_ENDPOINTS"
    if not correct_h and correct_fine:
        return "CORRECTIVE_FLIP"
    if correct_h and not correct_fine:
        return "DEGRADING_FLIP"
    return "WRONG_AT_BOTH_ENDPOINTS"


@dataclass(frozen=True)
class RankActiveDrift:
    """First-order and exact pair-gap drift terms."""

    first_order: float
    cross_term: float
    quadratic_candidate_term: float
    exact_reconstruction: float
    actual_change: float


def rank_active_drift(
    q_coarse: ArrayLike,
    q_fine: ArrayLike,
    candidate_i_coarse: ArrayLike,
    candidate_j_coarse: ArrayLike,
    candidate_i_fine: ArrayLike,
    candidate_j_fine: ArrayLike,
    *,
    grid: PeriodicFourierGrid,
) -> RankActiveDrift:
    """Evaluate the exact pair-gap telescoping expansion."""

    q0 = _finite(q_coarse, name="coarse target", ndim=1)
    q1 = _finite(q_fine, name="fine target", ndim=1)
    yi0 = _finite(candidate_i_coarse, name="coarse candidate i", ndim=1)
    yj0 = _finite(candidate_j_coarse, name="coarse candidate j", ndim=1)
    yi1 = _finite(candidate_i_fine, name="fine candidate i", ndim=1)
    yj1 = _finite(candidate_j_fine, name="fine candidate j", ndim=1)
    arrays = (q0, q1, yi0, yj0, yi1, yj1)
    if any(value.shape != (grid.num_points,) for value in arrays):
        raise ValueError("rank-active fields do not match the grid")
    eta = q1 - q0
    xi_i = yi1 - yi0
    xi_j = yj1 - yj0
    first_order = (
        2.0 * terminal_inner(yi0 - yj0, eta, grid=grid)
        + 2.0 * terminal_inner(q0 - yi0, xi_i, grid=grid)
        - 2.0 * terminal_inner(q0 - yj0, xi_j, grid=grid)
    )
    cross = 2.0 * terminal_inner(eta, xi_i - xi_j, grid=grid)
    quadratic = (
        terminal_inner(xi_j, xi_j, grid=grid)
        - terminal_inner(xi_i, xi_i, grid=grid)
    )

    def gap(q: FloatArray, yi: FloatArray, yj: FloatArray) -> float:
        return (
            terminal_inner(q - yj, q - yj, grid=grid)
            - terminal_inner(q - yi, q - yi, grid=grid)
        )

    actual = gap(q1, yi1, yj1) - gap(q0, yi0, yj0)
    reconstructed = first_order + cross + quadratic
    scale = max(1.0, abs(actual), abs(reconstructed))
    if abs(actual - reconstructed) > 1.0e-10 * scale:
        raise FloatingPointError("rank-active drift identity failed")
    return RankActiveDrift(
        first_order=float(first_order),
        cross_term=float(cross),
        quadratic_candidate_term=float(quadratic),
        exact_reconstruction=float(reconstructed),
        actual_change=float(actual),
    )


def binary_auroc(labels: ArrayLike, scores: ArrayLike) -> float | None:
    """AUROC from average ranks, returning ``None`` for a single class."""

    truth = np.asarray(labels, dtype=np.bool_)
    values = _finite(scores, name="AUROC scores", ndim=1)
    if truth.shape != values.shape:
        raise ValueError("AUROC labels and scores must match")
    positives = int(np.count_nonzero(truth))
    negatives = int(truth.size - positives)
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(values, method="average")
    positive_rank_sum = float(np.sum(ranks[truth]))
    return float(
        (
            positive_rank_sum
            - positives * (positives + 1) / 2.0
        )
        / (positives * negatives)
    )


def correlation_summary(
    left: ArrayLike,
    right: ArrayLike,
) -> dict[str, float | None]:
    lhs = _finite(left, name="left correlation values", ndim=1)
    rhs = _finite(right, name="right correlation values", ndim=1)
    if lhs.shape != rhs.shape or lhs.size < 2:
        return {"pearson": None, "spearman": None}
    if np.std(lhs) == 0.0 or np.std(rhs) == 0.0:
        pearson = None
    else:
        pearson = float(np.corrcoef(lhs, rhs)[0, 1])
    spearman_value = spearmanr(lhs, rhs).statistic
    spearman = (
        None
        if not np.isfinite(spearman_value)
        else float(spearman_value)
    )
    return {"pearson": pearson, "spearman": spearman}


@dataclass(frozen=True)
class TerminalAdjointResult:
    """Euclidean residual duals and physical dual norms for terminal modes."""

    euclidean_duals: FloatArray
    physical_dual_norms: FloatArray
    relative_residuals: FloatArray
    iterations: NDArray[np.int64]


def _adjoint_step_operator(
    reference_now: FloatArray,
    *,
    physical_step: float,
    viscosity: float,
    grid: PeriodicFourierGrid,
) -> tuple[LinearOperator, LinearOperator]:
    reference = np.asarray(reference_now, dtype=np.float64).copy()
    reference.setflags(write=False)
    dt = float(physical_step)

    def matvec(vector: NDArray[np.float64]) -> FloatArray:
        dual = np.asarray(vector, dtype=np.float64)
        return np.asarray(
            dual / dt
            - viscosity * fourier_derivative(dual, grid, order=2)
            - dealiased_product(
                reference,
                fourier_derivative(dual, grid, order=1),
                grid,
            ),
            dtype=np.float64,
        )

    denominator = 1.0 / dt + viscosity * grid.angular_wavenumbers**2

    def precondition(vector: NDArray[np.float64]) -> FloatArray:
        transformed = np.fft.fft(np.asarray(vector, dtype=np.float64))
        return np.asarray(
            np.fft.ifft(transformed / denominator).real,
            dtype=np.float64,
        )

    return (
        LinearOperator(
            (grid.num_points, grid.num_points),
            matvec=matvec,
            dtype=np.float64,
        ),
        LinearOperator(
            (grid.num_points, grid.num_points),
            matvec=precondition,
            dtype=np.float64,
        ),
    )


def residual_dual_norm(
    euclidean_dual: ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> float:
    """Norm after converting an Euclidean dual to the residual Hilbert dual."""

    dual = _finite(
        euclidean_dual,
        name="Euclidean residual dual",
        ndim=2,
    )
    expected = (time_grid.physical.size, grid.num_points)
    if dual.shape != expected:
        raise ValueError("Euclidean residual dual shape mismatch")
    inverse_weighted = float(
        np.sum(dual[0] ** 2) / grid.physical_spacing
    )
    inverse_weighted += float(
        np.sum(
            dual[1:] ** 2
            / (
                time_grid.physical_steps[:, None]
                * grid.physical_spacing
            )
        )
    )
    return float(np.sqrt(max(0.0, inverse_weighted)))


def solve_terminal_mode_adjoints(
    reference_trajectory: ArrayLike,
    terminal_modes: ArrayLike,
    *,
    viscosity: float,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
    relative_tolerance: float,
    maximum_iterations: int,
) -> TerminalAdjointResult:
    """Solve ``J.T p = C.T M d_k`` by backward block substitution."""

    reference = _finite(
        reference_trajectory,
        name="reference trajectory",
        ndim=2,
    )
    modes = _finite(terminal_modes, name="terminal modes", ndim=2)
    expected = (time_grid.physical.size, grid.num_points)
    if reference.shape != expected or modes.shape[1] != grid.num_points:
        raise ValueError("reference/modes do not match the grid")
    if not 0.0 < relative_tolerance < 1.0:
        raise ValueError("relative_tolerance must lie in (0, 1)")
    if maximum_iterations < 1:
        raise ValueError("maximum_iterations must be positive")
    mode_count = modes.shape[0]
    time_count = time_grid.physical.size
    duals = np.zeros(
        (mode_count, time_count, grid.num_points),
        dtype=np.float64,
    )
    residuals = np.empty(mode_count, dtype=np.float64)
    iterations = np.zeros(mode_count, dtype=np.int64)
    task_gradients = np.zeros_like(duals)
    task_gradients[:, -1] = grid.physical_spacing * modes
    step_operators = [
        _adjoint_step_operator(
            reference[time_index],
            physical_step=float(
                time_grid.physical_steps[time_index - 1]
            ),
            viscosity=float(viscosity),
            grid=grid,
        )
        for time_index in range(1, time_count)
    ]
    for mode_index in range(mode_count):
        dual = duals[mode_index]
        gradient = task_gradients[mode_index]
        total_iterations = 0
        for time_index in range(time_count - 1, 0, -1):
            right_hand_side = gradient[time_index].copy()
            if time_index < time_count - 1:
                right_hand_side += (
                    dual[time_index + 1]
                    / float(time_grid.physical_steps[time_index])
                )
            operator, preconditioner = step_operators[time_index - 1]
            iteration_count = 0

            def count_iteration(_: float) -> None:
                nonlocal iteration_count
                iteration_count += 1

            solution, info = gmres(
                operator,
                right_hand_side,
                M=preconditioner,
                rtol=relative_tolerance,
                atol=0.0,
                restart=min(50, grid.num_points, int(maximum_iterations)),
                maxiter=int(maximum_iterations),
                callback=count_iteration,
                callback_type="legacy",
            )
            if info != 0:
                raise RuntimeError(
                    "terminal adjoint failed at mode/time "
                    f"{mode_index}/{time_index}: info={info}"
                )
            dual[time_index] = np.asarray(solution, dtype=np.float64)
            total_iterations += iteration_count
        dual[0] = (
            gradient[0]
            + dual[1] / float(time_grid.physical_steps[0])
        )
        observed_gradient = burgers_jacobian_transpose_action(
            reference,
            dual.reshape(-1),
            viscosity=float(viscosity),
            time_grid=time_grid,
            grid=grid,
        )
        residuals[mode_index] = float(
            np.linalg.norm(observed_gradient - gradient)
            / max(np.linalg.norm(gradient), np.finfo(float).tiny)
        )
        iterations[mode_index] = total_iterations
    norms = np.asarray(
        [
            residual_dual_norm(
                dual,
                time_grid=time_grid,
                grid=grid,
            )
            for dual in duals
        ],
        dtype=np.float64,
    )
    return TerminalAdjointResult(
        euclidean_duals=duals,
        physical_dual_norms=norms,
        relative_residuals=residuals,
        iterations=iterations,
    )


def combined_pair_adjoint_norm(
    mode_duals: ArrayLike,
    coordinate_difference: ArrayLike,
    *,
    time_grid: TimeGrid,
    grid: PeriodicFourierGrid,
) -> float:
    duals = _finite(mode_duals, name="mode duals", ndim=3)
    coefficients = _finite(
        coordinate_difference,
        name="coordinate difference",
        ndim=1,
    )
    if duals.shape[0] != coefficients.size:
        raise ValueError("mode dual count and coordinate difference mismatch")
    combined = 2.0 * np.einsum(
        "r,rtn->tn",
        coefficients,
        duals,
        optimize=True,
    )
    return residual_dual_norm(
        combined,
        time_grid=time_grid,
        grid=grid,
    )


def quantile_bin_indices(
    values: ArrayLike,
    *,
    bin_count: int,
) -> NDArray[np.int64]:
    array = _finite(values, name="margin values", ndim=1)
    if bin_count < 1:
        raise ValueError("bin_count must be positive")
    if array.size == 0:
        return np.empty(0, dtype=np.int64)
    ranks = rankdata(array, method="average")
    bins = np.floor((ranks - 1.0) * bin_count / array.size).astype(np.int64)
    return np.minimum(bins, bin_count - 1)


__all__ = [
    "CenteredComparison",
    "DriftDecomposition",
    "ModalGapAttribution",
    "RankActiveDrift",
    "TerminalAdjointResult",
    "binary_auroc",
    "candidate_drift_decomposition",
    "centered_comparison_svd",
    "classify_flip",
    "combined_pair_adjoint_norm",
    "correlation_summary",
    "interpret_diagnostic_flip",
    "labels_from_gaps",
    "modal_gap_attribution",
    "pair_gap_matrix",
    "project_terminal_fields",
    "quantile_bin_indices",
    "rank_active_drift",
    "residual_dual_norm",
    "solve_terminal_mode_adjoints",
    "terminal_frobenius_norm",
    "terminal_inner",
    "terminal_norm",
]
