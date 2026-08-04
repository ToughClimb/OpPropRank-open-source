import json
from pathlib import Path

import numpy as np
import pytest

from opproprank.r092_prospective import (
    canonical_sha256,
    clustered_bootstrap_means,
    file_sha256,
    historical_stratum_counts,
    load_protocol,
    publish_artifact_manifest,
    strict_pair_accuracy,
    top1_correct,
    verify_artifact,
)


def _protocol(tmp_path: Path) -> dict:
    libraries = []
    for architecture in ("fno", "cno"):
        for replicate in range(1, 5):
            libraries.append(
                {
                    "library_id": f"sine_gordon:{architecture}:r{replicate}",
                    "architecture": architecture,
                }
            )
    evidence = []
    for role in (
        "gpu_sweep_manifest",
        "gpu_sweep_result",
        "fno_40_epoch_stability",
        "cno_40_epoch_stability",
        "numerical_sanity_manifest",
        "oracle_calibration_seed_1_manifest",
        "oracle_calibration_seed_2_manifest",
        "independent_oracle_manifest",
    ):
        path = tmp_path / role
        path.write_text(role, encoding="utf-8")
        evidence.append({"role": role, "path": str(path), "sha256": file_sha256(path)})
    return {
        "schema": "r092-sine-gordon-prospective-protocol-v1",
        "status": "PROTOCOL_FROZEN",
        "run": {},
        "candidate_generation": {"libraries": libraries},
        "fresh_inputs": {"truth_allowed_before_reveal": False},
        "diagnostic": {},
        "truth": {},
        "metrics": {},
        "hypotheses": {},
        "bootstrap": {"replicates": 10_000},
        "compute": {},
        "development_evidence": evidence,
    }


def test_protocol_requires_complete_frozen_library_universe(tmp_path: Path) -> None:
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(_protocol(tmp_path)), encoding="utf-8")
    observed = load_protocol(path)
    assert observed["status"] == "PROTOCOL_FROZEN"
    broken = _protocol(tmp_path)
    broken["candidate_generation"]["libraries"].pop()
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="eight"):
        load_protocol(path)


def test_artifact_manifest_detects_payload_change(tmp_path: Path) -> None:
    root = tmp_path / "artifact"
    root.mkdir()
    payload = root / "payload.txt"
    payload.write_text("frozen\n", encoding="utf-8")
    manifest = publish_artifact_manifest(root, schema="test-r092-v1")
    verified = verify_artifact(
        root,
        manifest["manifest_sha256"],
        schema="test-r092-v1",
    )
    assert verified["aggregate_sha256"] == canonical_sha256(verified["files"])
    payload.write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed"):
        verify_artifact(
            root,
            manifest["manifest_sha256"],
            schema="test-r092-v1",
        )


def test_pairwise_sign_and_top1_conventions() -> None:
    truth = np.asarray([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
    perfect = truth.copy()
    reversed_scores = -truth
    assert np.all(strict_pair_accuracy(perfect, truth))
    assert not np.any(strict_pair_accuracy(reversed_scores, truth))
    assert np.array_equal(top1_correct(perfect, truth), [True, True])
    assert np.array_equal(top1_correct(reversed_scores, truth), [False, False])


def test_clustered_bootstrap_keeps_pair_values_in_one_input_cluster() -> None:
    values = np.asarray(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 1.0], [1.0, 1.0]],
        ]
    )
    samples = clustered_bootstrap_means(values, replicates=100, seed=19)
    # If cell/pair entries were independently resampled, quarter increments
    # would occur. Input-cluster resampling permits only 0, 0.5, or 1.
    assert set(np.unique(samples)).issubset({0.0, 0.5, 1.0})


def test_file_sha256_changes_with_bytes(tmp_path: Path) -> None:
    path = tmp_path / "value"
    path.write_bytes(b"a")
    first = file_sha256(path)
    path.write_bytes(b"b")
    assert file_sha256(path) != first


def test_historical_strata_can_match_an_ood_only_frozen_population() -> None:
    assert historical_stratum_counts({"inputs_per_stratum": 80}) == {
        "id": 80,
        "frequency": 80,
        "parameter": 80,
        "combined": 80,
    }
    assert historical_stratum_counts(
        {
            "inputs_per_stratum": 80,
            "strata": ["frequency", "parameter", "combined"],
        }
    ) == {
        "id": 0,
        "frequency": 80,
        "parameter": 80,
        "combined": 80,
    }


def test_historical_strata_reject_duplicates() -> None:
    with pytest.raises(ValueError, match="invalid or duplicated"):
        historical_stratum_counts(
            {"inputs_per_stratum": 2, "strata": ["frequency", "frequency"]}
        )
