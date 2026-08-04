"""Recover a finite-library ranking from one shared linearized correction."""

from __future__ import annotations

import numpy as np

from opproprank.csr import csr_primal
from opproprank.geometry import comparison_subspace, squared_hilbert_losses


def main() -> None:
    candidates = np.asarray(
        [
            [0.0, 0.2, 0.8],
            [0.2, 0.5, 0.4],
            [0.7, 0.1, 0.2],
            [0.4, 0.8, 0.1],
        ],
        dtype=np.float64,
    )
    hidden_truth = np.asarray([0.62, 0.14, 0.18], dtype=np.float64)
    common_state = np.mean(candidates, axis=0)
    metric = np.diag([1.0, 2.0, 0.5])
    comparison = comparison_subspace(candidates, metric)

    # For this linear smoke problem A(w) = w - t and J = I, so the shared
    # correction solves J delta = -A(w) and recovers the task estimate q=t.
    estimate = csr_primal(
        reference_state=common_state,
        residual=common_state - hidden_truth,
        jacobian=np.eye(3),
        task_matrix=np.eye(3),
        candidate_outputs=candidates,
        basis=comparison.basis,
        metric=metric,
    )
    oracle = np.argsort(
        squared_hilbert_losses(hidden_truth, candidates, metric),
        kind="stable",
    )
    if not np.array_equal(estimate.ordering, oracle):
        raise RuntimeError("the shared correction did not recover the oracle order")
    print("recovered ordering:", estimate.ordering.tolist())
    print("physics solves:", estimate.accounting.linear_solves)


if __name__ == "__main__":
    main()
