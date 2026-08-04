from __future__ import annotations

import numpy as np

from opproprank.postreveal_audit import _method_scores, _squared_distances
from opproprank.reaction_diffusion import DirichletGrid2D
from opproprank.second_method_audit import _arithmetic_diffusion_matrix


def test_squared_medoid_and_mean_center_have_identical_pair_ordering() -> None:
    rng = np.random.default_rng(83001)
    y = rng.normal(size=(8, 11))
    weights = np.exp(rng.normal(size=11))
    bundle = {"y_H": y, "q_H": rng.normal(size=11), "weights": weights}
    scores = _method_scores(bundle)
    mean_scores = scores["ensemble_mean_centrality"]
    pair_d2 = np.sum(
        weights[None, None, :] * (y[:, None, :] - y[None, :, :]) ** 2,
        axis=2,
    )
    squared_medoid = np.mean(pair_d2, axis=1)
    for left in range(8):
        for right in range(left + 1, 8):
            np.testing.assert_allclose(
                squared_medoid[right] - squared_medoid[left],
                mean_scores[right] - mean_scores[left],
                rtol=1.0e-13,
                atol=1.0e-13,
            )


def test_leave_pair_out_center_preserves_full_mean_pair_sign() -> None:
    rng = np.random.default_rng(83002)
    y = rng.normal(size=(8, 9))
    weights = np.exp(rng.normal(size=9))
    mean_scores = _squared_distances(y, np.mean(y, axis=0), weights)
    for left in range(8):
        for right in range(left + 1, 8):
            keep = [index for index in range(8) if index not in (left, right)]
            leave_scores = _squared_distances(
                y[[left, right]], np.mean(y[keep], axis=0), weights
            )
            # For N candidates, full-mean gap is (N-2)/N of the
            # leave-two-out gap.  Hence self-inclusion cannot change ordering.
            np.testing.assert_allclose(
                mean_scores[right] - mean_scores[left],
                0.75 * (leave_scores[1] - leave_scores[0]),
                rtol=1.0e-13,
                atol=1.0e-13,
            )


def test_arithmetic_face_operator_is_symmetric_positive_definite() -> None:
    grid = DirichletGrid2D(interior_points=7, physical_length=1.0)
    x = grid.physical_points
    coefficient = 1.2 + 0.1 * np.outer(np.cos(np.pi * x), np.cos(np.pi * x))
    matrix = _arithmetic_diffusion_matrix(
        coefficient, grid=grid, reaction_linear=0.4
    )
    np.testing.assert_allclose(matrix.toarray(), matrix.toarray().T, atol=0.0)
    eigenvalues = np.linalg.eigvalsh(matrix.toarray())
    assert float(np.min(eigenvalues)) > 0.0
