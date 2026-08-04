from __future__ import annotations

import numpy as np

from opproprank.locality_regime_analysis import (
    _locality_record,
    bootstrap_metric_intervals,
    grouped_oof_combination,
    reconstruct_centered_scores,
)


def test_relative_locality_has_exact_centered_common_decomposition() -> None:
    candidates_h = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]],
        dtype=np.float64,
    )
    candidates_H = candidates_h + np.asarray(
        [[0.4, 0.2], [0.6, 0.3], [0.5, 0.1]],
        dtype=np.float64,
    )
    record = _locality_record(
        pde="test",
        input_id="input",
        input_stratum="stratum",
        cell_id="test:fno:ensemble1",
        diagnostic_h=np.asarray([0.1, -0.2]),
        diagnostic_H=np.asarray([0.45, 0.05]),
        candidates_h=candidates_h,
        candidates_H=candidates_H,
        weights=np.asarray([1.0, 4.0]),
    )
    np.testing.assert_allclose(
        record["relative_candidate_diagnostic_drift"] ** 2,
        record["centered_drift"] ** 2
        + record["common_diagnostic_mismatch"] ** 2,
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        record["rho_relative"] ** 2,
        record["rho_centered"] ** 2
        + record["rho_common_diagnostic_mismatch"] ** 2,
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        record["rho_error_vector"],
        record["relative_error_vector_drift"]
        / record["baseline_diagnostic_candidate_scale"],
        rtol=1.0e-14,
        atol=1.0e-14,
    )


def test_reconstruct_centered_scores_recovers_pair_bundle() -> None:
    scores = np.asarray([0.2, -0.7, 1.1, 0.5, -0.2, 0.9, 0.0, -0.4])
    identifiers = [f"candidate-{index}" for index in range(8)]
    rows = []
    for left in range(8):
        for right in range(left + 1, 8):
            rows.append(
                {
                    "pair_id": (
                        f"{identifiers[left]}__{identifiers[right]}"
                    ),
                    "gap": scores[right] - scores[left],
                }
            )
    recovered = reconstruct_centered_scores(rows, gap_key="gap")
    np.testing.assert_allclose(recovered, scores - np.mean(scores), atol=1e-13)


def test_oof_combination_is_finite_and_group_complete() -> None:
    clusters = np.repeat([f"input-{index:02d}" for index in range(30)], 4)
    strata = np.repeat(
        ["a"] * 10 + ["b"] * 10 + ["c"] * 10,
        4,
    )
    margin = np.linspace(0.1, 4.0, clusters.size)
    fragility = margin * np.tile([0.5, 1.0, 2.0, 4.0], 30)
    labels = (fragility + 0.2 * margin > np.median(fragility)).astype(bool)
    predictions, records = grouped_oof_combination(
        labels=labels,
        fragility=fragility,
        inverse_margin=margin,
        clusters=clusters,
        strata=strata,
    )
    assert predictions.shape == labels.shape
    assert np.all(np.isfinite(predictions))
    assert np.all((predictions > 0.0) & (predictions < 1.0))
    assert len(records) == 5
    assert all(record["test_clusters"] == 6 for record in records)


def test_cluster_bootstrap_returns_ordered_intervals() -> None:
    clusters = np.repeat([f"input-{index:02d}" for index in range(24)], 3)
    strata = np.repeat(["a"] * 8 + ["b"] * 8 + ["c"] * 8, 3)
    latent = np.linspace(-2.0, 2.0, clusters.size)
    labels = latent > 0.0
    result = bootstrap_metric_intervals(
        labels=labels,
        scores={
            "margin": latent,
            "fragility": latent + 0.01 * np.sin(latent),
            "combination": latent + 0.02 * np.cos(latent),
        },
        clusters=clusters,
        strata=strata,
        repetitions=200,
        seed=1234,
    )
    for name in ("margin", "fragility", "combination"):
        assert result[name]["auroc_lower"] <= result[name]["auroc"]
        assert result[name]["auroc"] <= result[name]["auroc_upper"]
        assert result[name]["auprc_lower"] <= result[name]["auprc"]
        assert result[name]["auprc"] <= result[name]["auprc_upper"]
