from __future__ import annotations

import numpy as np

from scripts.run_r097_pdebench_external_confirmatory import (
    _bootstrap_metrics,
    _strict_pairwise,
)


def test_strict_pairwise_preserves_pair_order_and_counts_ties_as_wrong() -> None:
    truth = np.array(
        [
            [3.0, 1.0, 2.0],
            [1.0, 1.0, 2.0],
        ]
    )
    scores = np.array(
        [
            [4.0, 0.0, 2.0],
            [0.0, 0.0, 3.0],
        ]
    )
    correct, pairs = _strict_pairwise(scores, truth)
    assert pairs == [(0, 1), (0, 2), (1, 2)]
    np.testing.assert_array_equal(
        correct,
        np.array(
            [
                [True, True, True],
                [False, True, True],
            ]
        ),
    )


def test_input_cluster_bootstrap_is_deterministic_and_keeps_point_mean() -> None:
    values = {
        "method": np.array([0.0, 1.0, 1.0, 0.5]),
        "delta": np.array([-1.0, 0.0, 1.0, 2.0]),
    }
    first = _bootstrap_metrics(
        values,
        replicates=200,
        seed=97090001,
        confidence=0.95,
    )
    second = _bootstrap_metrics(
        values,
        replicates=200,
        seed=97090001,
        confidence=0.95,
    )
    assert first == second
    assert first["method"]["point"] == 0.625
    assert first["delta"]["point"] == 0.5
    assert first["method"]["interval"][0] <= 0.625
    assert first["method"]["interval"][1] >= 0.625
