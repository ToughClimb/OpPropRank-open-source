"""Selection metrics for finite candidate pools."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]


def _validate_losses(losses: ArrayLike) -> FloatArray:
    if np.iscomplexobj(losses):
        raise ValueError("losses must be real-valued")
    array = np.asarray(losses, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("losses must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError("losses must contain only finite values")
    return array


def _validate_selected(selected: int, candidate_count: int) -> int:
    if isinstance(selected, (bool, np.bool_)) or not isinstance(
        selected, (int, np.integer)
    ):
        raise TypeError("selected must be an integer candidate index")
    index = int(selected)
    if not 0 <= index < candidate_count:
        raise IndexError(f"selected index {index} is outside [0, {candidate_count})")
    return index


def _validate_tolerances(atol: float, rtol: float) -> tuple[float, float]:
    absolute = float(atol)
    relative = float(rtol)
    if (
        not np.isfinite(absolute)
        or not np.isfinite(relative)
        or absolute < 0.0
        or relative < 0.0
    ):
        raise ValueError("atol and rtol must be finite and non-negative")
    return absolute, relative


def absolute_regret(losses: ArrayLike, selected: int) -> float:
    """Return ``losses[selected] - min(losses)``."""

    loss_array = _validate_losses(losses)
    index = _validate_selected(selected, loss_array.size)
    return float(loss_array[index] - np.min(loss_array))


def normalized_regret(
    losses: ArrayLike,
    selected: int,
    *,
    epsilon: float = 1e-12,
) -> float:
    """Return median-normalized regret.

    The denominator is ``median(losses) - min(losses) + epsilon``.
    """

    loss_array = _validate_losses(losses)
    index = _validate_selected(selected, loss_array.size)
    stabilizer = float(epsilon)
    if not np.isfinite(stabilizer) or stabilizer <= 0.0:
        raise ValueError("epsilon must be finite and strictly positive")
    optimum = float(np.min(loss_array))
    denominator = float(np.median(loss_array)) - optimum + stabilizer
    return float((loss_array[index] - optimum) / denominator)


def top1_set(
    losses: ArrayLike,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> NDArray[np.int64]:
    """Return all candidate indices tied with the best loss.

    Ties follow ``numpy.isclose(loss, min_loss, atol=atol, rtol=rtol)``.
    This supports both an absolute truth-solver tolerance and a scale-relative
    tolerance without imposing either convention on callers.
    """

    loss_array = _validate_losses(losses)
    absolute, relative = _validate_tolerances(atol, rtol)
    optimum = float(np.min(loss_array))
    tied = np.isclose(loss_array, optimum, atol=absolute, rtol=relative)
    return np.flatnonzero(tied).astype(np.int64, copy=False)


def top1_set_accuracy(
    losses: ArrayLike,
    selected: int,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> bool:
    """Return whether ``selected`` belongs to the tie-aware top-one set."""

    loss_array = _validate_losses(losses)
    index = _validate_selected(selected, loss_array.size)
    optimal_indices = top1_set(loss_array, atol=atol, rtol=rtol)
    return bool(np.any(optimal_indices == index))


__all__ = [
    "absolute_regret",
    "normalized_regret",
    "top1_set",
    "top1_set_accuracy",
]
