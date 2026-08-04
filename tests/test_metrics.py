"""Tests for candidate-selection metrics."""

from __future__ import annotations

import numpy as np
import pytest

from opproprank.metrics import (
    absolute_regret,
    normalized_regret,
    top1_set,
    top1_set_accuracy,
)


def test_absolute_and_median_normalized_regret() -> None:
    losses = np.array([1.0, 2.0, 4.0])
    assert absolute_regret(losses, 2) == pytest.approx(3.0)
    assert normalized_regret(losses, 2, epsilon=0.5) == pytest.approx(2.0)
    assert absolute_regret(losses, 0) == 0.0


def test_normalized_regret_is_finite_for_an_all_tie_pool() -> None:
    losses = np.full(4, 7.0)
    assert normalized_regret(losses, 3) == 0.0


def test_top1_set_honors_absolute_and_relative_ties() -> None:
    small_scale = np.array([1.0, 1.0 + 5e-10, 1.2])
    np.testing.assert_array_equal(
        top1_set(small_scale, atol=1e-9), np.array([0, 1])
    )
    assert top1_set_accuracy(small_scale, 1, atol=1e-9)
    assert not top1_set_accuracy(small_scale, 2, atol=1e-9)

    large_scale = np.array([1e6, 1e6 + 0.5, 1e6 + 2.0])
    np.testing.assert_array_equal(
        top1_set(large_scale, rtol=1e-6), np.array([0, 1])
    )


@pytest.mark.parametrize(
    "losses",
    [
        np.array([]),
        np.ones((2, 2)),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
    ],
)
def test_metrics_reject_invalid_loss_arrays(losses: np.ndarray) -> None:
    with pytest.raises(ValueError):
        absolute_regret(losses, 0)


def test_metrics_reject_invalid_indices_and_tolerances() -> None:
    losses = np.array([1.0, 2.0])
    with pytest.raises(IndexError):
        absolute_regret(losses, 2)
    with pytest.raises(TypeError):
        absolute_regret(losses, True)
    with pytest.raises(ValueError, match="epsilon"):
        normalized_regret(losses, 0, epsilon=0.0)
    with pytest.raises(ValueError, match="atol and rtol"):
        top1_set(losses, atol=-1.0)
