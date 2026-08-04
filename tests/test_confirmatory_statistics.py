from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

import opproprank.confirmatory_statistics as statistics_module
from opproprank.confirmatory_statistics import (
    ConditionalCoefficientBootstrap,
    ConstructedDiagnosticTable,
    DeltaAurocBootstrap,
    DiagnosticTransitionBundle,
    FROZEN_C1_TRANSITIONS,
    FROZEN_C2_TRANSITIONS,
    FROZEN_CELLS_BY_PDE,
    FROZEN_INPUT_STRATA,
    PretruthProvenance,
    adjudicate_c1,
    adjudicate_c2,
    build_stratified_input_clusters,
    c1_cell_gap_discrepancy,
    clopper_pearson_one_sided_upper,
    clustered_conditional_active_coefficient,
    clustered_delta_auroc,
    construct_diagnostic_pair_table,
    fit_margin_conditioned_active_logistic,
    grouped_average_precision,
    mann_whitney_auroc,
    stratified_cluster_bootstrap_indices,
    within_group_average_tie_percentile,
    within_group_margin_decile,
    write_confirmatory_adjudications,
    write_pretruth_diagnostic_artifact,
)
from opproprank.fresh_protocol import FROZEN_PROTOCOL_CANONICAL_SHA256


def test_auroc_and_average_precision_have_frozen_tie_semantics() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.0, 0.5, 0.5, 1.0])

    assert mann_whitney_auroc(labels, scores) == 0.875
    assert np.isclose(grouped_average_precision(labels, scores), 5.0 / 6.0)
    assert np.isnan(mann_whitney_auroc(np.zeros(4, dtype=int), scores))
    assert np.isnan(grouped_average_precision(np.zeros(4, dtype=int), scores))


def test_clopper_pearson_zero_event_bound_supports_240_inputs() -> None:
    upper = clopper_pearson_one_sided_upper(0, 240, confidence=0.95)

    assert np.isclose(upper, 1.0 - 0.05 ** (1.0 / 240.0))
    assert upper < 0.05


def test_c1_discrepancy_aggregates_pairs_within_input_first() -> None:
    result = c1_cell_gap_discrepancy(
        cell_id="burgers:fno:e1",
        input_ids=["a", "a", "a", "b", "b", "c"],
        gap_h=[1.0, 2.0, 4.0, 1.0, 1.0, 0.0],
        gap_H=[2.0, 2.0, 8.0, 1.5, 2.5, 0.0],
        diagnostic_label_tolerance_hH=[0.1] * 6,
        either_endpoint_non_tie=np.array(
            [True, True, True, True, True, False]
        ),
    )

    # input a discrepancies are [1,0,1] -> median 1;
    # input b discrepancies are [.5,1.5] -> median 1.
    assert np.array_equal(result.per_input_medians, [1.0, 1.0])
    assert result.valid_input_count == 2
    assert result.excluded_all_tie_input_count == 1
    assert result.median == 1.0
    assert result.p95 == 1.0


def test_percentiles_and_margin_deciles_are_within_cell() -> None:
    groups = ["a"] * 4 + ["b"] * 4
    values = [1.0, 2.0, 2.0, 4.0, 100.0, 200.0, 200.0, 400.0]
    percentiles = within_group_average_tie_percentile(values, groups)
    deciles = within_group_margin_decile(values, groups)

    assert np.allclose(
        percentiles[:4],
        percentiles[4:],
    )
    assert np.array_equal(deciles[:4], deciles[4:])


def test_cluster_bootstrap_keeps_every_row_of_sampled_input_together() -> None:
    pdes = ["b"] * 8
    input_ids = ["i0"] * 2 + ["i1"] * 2 + ["i2"] * 2 + ["i3"] * 2
    strata = ["s0"] * 4 + ["s1"] * 4
    table = build_stratified_input_clusters(
        pdes=pdes,
        input_ids=input_ids,
        input_strata=strata,
        expected_clusters_per_stratum=2,
        expected_rows_per_cluster=2,
        expected_strata=(("b", "s0"), ("b", "s1")),
    )
    indices = next(
        stratified_cluster_bootstrap_indices(
            table,
            replicates=1,
            seed=123,
        )
    )

    assert indices.size == 8
    for first, second in ((0, 1), (2, 3), (4, 5), (6, 7)):
        assert np.sum(indices == first) == np.sum(indices == second)


def test_margin_conditioned_active_logistic_recovers_positive_increment() -> None:
    rng = np.random.default_rng(9)
    count = 800
    cells = np.where(np.arange(count) % 2 == 0, "a", "b")
    margin = rng.uniform(0.0, 1.0, size=count)
    active = rng.uniform(0.0, 1.0, size=count)
    probability = 1.0 / (
        1.0
        + np.exp(
            -(
                -3.0
                + 2.8 * active
                - 0.8 * margin
                + 0.25 * (cells == "b")
            )
        )
    )
    labels = rng.binomial(1, probability)
    result = fit_margin_conditioned_active_logistic(
        labels=labels,
        absolute_gap_drift=active,
        absolute_margin=margin,
        cell_ids=cells.tolist(),
    )

    assert result.converged
    assert result.coefficient > 0.0
    assert result.iterations <= 100


def test_clustered_delta_auroc_uses_input_clusters_and_linear_quantile() -> None:
    rng = np.random.default_rng(13)
    cluster_count = 30
    rows_per_cluster = 4
    cluster_labels = np.array([0, 1] * (cluster_count // 2))
    labels = np.repeat(cluster_labels, rows_per_cluster)
    primary = labels + rng.normal(scale=0.05, size=labels.size)
    baseline = rng.normal(size=labels.size)
    input_ids = [
        f"i{index:03d}"
        for index in range(cluster_count)
        for _ in range(rows_per_cluster)
    ]
    cell_ids = np.tile(["a", "a", "b", "b"], cluster_count)
    pair_ids = np.tile(["p0", "p1", "p0", "p1"], cluster_count)
    result = clustered_delta_auroc(
        labels=labels,
        primary_scores=primary,
        baseline_scores=baseline,
        pdes=["burgers"] * labels.size,
        input_ids=input_ids,
        input_strata=["s"] * labels.size,
        cell_ids=cell_ids.tolist(),
        pair_ids=pair_ids.tolist(),
        replicates=200,
        seed=73190001,
        minimum_valid_replicates=180,
        expected_clusters_per_stratum=cluster_count,
        expected_cells_per_pde=2,
        expected_pairs_per_cell=2,
        expected_strata=(("burgers", "s"),),
        expected_cells_by_pde={"burgers": ("a", "b")},
    )

    assert result.valid_replicates >= 180
    assert result.point_delta > 0.3
    assert result.lower_bound > 0.0


def test_clustered_conditional_coefficient_resamples_whole_inputs() -> None:
    rng = np.random.default_rng(23)
    cluster_count = 40
    rows_per_cluster = 8
    count = cluster_count * rows_per_cluster
    input_ids = [
        f"i{index:03d}"
        for index in range(cluster_count)
        for _ in range(rows_per_cluster)
    ]
    cells = np.tile(["a"] * 4 + ["b"] * 4, cluster_count)
    pair_ids = np.tile(
        ["p0", "p1", "p2", "p3", "p0", "p1", "p2", "p3"],
        cluster_count,
    )
    active = rng.uniform(size=count)
    margin = rng.uniform(size=count)
    probability = 1.0 / (
        1.0 + np.exp(-(-3.0 + 3.5 * active - 0.5 * margin))
    )
    labels = rng.binomial(1, probability)
    result = clustered_conditional_active_coefficient(
        labels=labels,
        absolute_gap_drift=active,
        absolute_margin=margin,
        cell_ids=cells.tolist(),
        pdes=["burgers"] * count,
        input_ids=input_ids,
        input_strata=["s"] * count,
        pair_ids=pair_ids.tolist(),
        replicates=40,
        seed=73190001,
        minimum_valid_replicates=30,
        expected_clusters_per_stratum=cluster_count,
        expected_cells_per_pde=2,
        expected_pairs_per_cell=4,
        expected_strata=(("burgers", "s"),),
        expected_cells_by_pde={"burgers": ("a", "b")},
    )

    assert result.valid_replicates >= 30
    assert result.point_coefficient > 0.0
    assert np.isfinite(result.lower_bound)


def _write_pretruth(
    tmp_path,
    bundles: list[DiagnosticTransitionBundle],
    *,
    name: str,
):
    return write_pretruth_diagnostic_artifact(
        output_directory=tmp_path / name,
        bundles=bundles,
        protocol_canonical_sha256=FROZEN_PROTOCOL_CANONICAL_SHA256,
        git_commit="1" * 40,
        source_manifest_sha256="2" * 64,
        input_manifest_sha256="3" * 64,
        candidate_library_aggregate_sha256="4" * 64,
    )


def _construct_from_artifact(
    tmp_path,
    bundles: list[DiagnosticTransitionBundle],
    *,
    scenario: str,
    name: str,
) -> ConstructedDiagnosticTable:
    artifact = _write_pretruth(tmp_path, bundles, name=name)
    return construct_diagnostic_pair_table(
        artifact,
        scenario=scenario,
        expected_pretruth_artifact_sha256=hashlib.sha256(
            (artifact / "artifact_manifest.json").read_bytes()
        ).hexdigest(),
    )


def test_predictors_are_constructed_from_truth_free_task_fields(
    tmp_path,
) -> None:
    candidate_h = np.arange(8, dtype=np.float64)[:, None]
    candidate_H = candidate_h + 0.1 * np.arange(8)[:, None]
    bundle = DiagnosticTransitionBundle(
        pde="burgers",
        input_id="fresh-0",
        input_stratum="fresh_ood_frequency",
        cell_id="burgers:fno:e1",
        scenario="checkpoint_reinference",
        coarse_grid=48,
        fine_grid=384,
        candidate_ids=tuple(f"c{index}" for index in range(8)),
        diagnostic_task_estimate_h=[0.0],
        diagnostic_task_estimate_H=[1.0],
        candidate_task_outputs_h=candidate_h,
        candidate_task_outputs_H=candidate_H,
        quadrature_weights=[2.0],
    )
    artifact = _write_pretruth(
        tmp_path,
        [bundle],
        name="pretruth-construction",
    )
    table = construct_diagnostic_pair_table(
        artifact,
        scenario="checkpoint_reinference",
        expected_pretruth_artifact_sha256=hashlib.sha256(
            (artifact / "artifact_manifest.json").read_bytes()
        ).hexdigest(),
    )
    first = table.pair_records[0]

    assert len(table.pair_records) == 28
    assert np.isclose(first["gap_h"], 2.0)
    assert np.isclose(first["gap_H"], -1.98)
    assert np.isclose(first["first_order_gap_drift"], -3.6)
    assert first["diagnostic_flip"] is True
    assert "truth" not in " ".join(first)
    assert table.bundle_records[0]["top1_flip"] is True
    assert table.provenance_sha256 == hashlib.sha256(
        (artifact / "artifact_manifest.json").read_bytes()
    ).hexdigest()


def test_predictor_construction_rejects_non_pretruth_provenance() -> None:
    with pytest.raises(TypeError, match="verified"):
        PretruthProvenance(
            artifact_schema="fresh-validation-pretruth-diagnostic-v1",
            state="PRETRUTH_FROZEN",
            artifact_sha256="b" * 64,
            artifact_directory="/tmp/forged",
            protocol_canonical_sha256=FROZEN_PROTOCOL_CANONICAL_SHA256,
            git_commit="1" * 40,
            source_manifest_sha256="2" * 64,
            input_manifest_sha256="3" * 64,
            candidate_library_aggregate_sha256="4" * 64,
            fresh_truth_materialized=True,
            fresh_truth_accessed=True,
            truth_payload_keys_present=True,
            _seal=object(),
        )


def _one_bundle(
    *,
    scenario: str = "checkpoint_reinference",
) -> DiagnosticTransitionBundle:
    return DiagnosticTransitionBundle(
        pde="burgers",
        input_id="artifact-integrity-input",
        input_stratum="fresh_ood_frequency",
        cell_id="burgers:fno:e1",
        scenario=scenario,
        coarse_grid=48,
        fine_grid=384 if scenario == "checkpoint_reinference" else 96,
        candidate_ids=tuple(f"c{index}" for index in range(8)),
        diagnostic_task_estimate_h=[0.0],
        diagnostic_task_estimate_H=[0.0],
        candidate_task_outputs_h=np.arange(8)[:, None],
        candidate_task_outputs_H=np.arange(8)[:, None],
        quadrature_weights=[1.0],
    )


def test_pretruth_npz_payload_mutation_is_rejected(tmp_path) -> None:
    artifact = _write_pretruth(
        tmp_path,
        [_one_bundle()],
        name="mutated-npz",
    )
    payload = artifact / "burgers_diagnostic_transitions.npz"
    payload.write_bytes(payload.read_bytes() + b"mutation")

    with pytest.raises(ValueError, match="payload digest mismatch"):
        construct_diagnostic_pair_table(
            artifact,
            scenario="checkpoint_reinference",
            expected_pretruth_artifact_sha256=hashlib.sha256(
                (artifact / "artifact_manifest.json").read_bytes()
            ).hexdigest(),
        )


def test_pretruth_forged_manifest_hash_is_rejected(tmp_path) -> None:
    artifact = _write_pretruth(
        tmp_path,
        [_one_bundle()],
        name="forged-manifest",
    )
    path = artifact / "artifact_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][1]["sha256"] = "d" * 64
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="payload digest mismatch"):
        construct_diagnostic_pair_table(
            artifact,
            scenario="checkpoint_reinference",
            expected_pretruth_artifact_sha256=hashlib.sha256(
                (artifact / "artifact_manifest.json").read_bytes()
            ).hexdigest(),
        )


def test_pretruth_symlink_path_is_rejected(tmp_path) -> None:
    artifact = _write_pretruth(
        tmp_path,
        [_one_bundle()],
        name="real-pretruth",
    )
    link = tmp_path / "pretruth-link"
    link.symlink_to(artifact, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        construct_diagnostic_pair_table(
            link,
            scenario="checkpoint_reinference",
            expected_pretruth_artifact_sha256=hashlib.sha256(
                (artifact / "artifact_manifest.json").read_bytes()
            ).hexdigest(),
        )


def test_unapproved_pretruth_manifest_digest_is_rejected(tmp_path) -> None:
    artifact = _write_pretruth(
        tmp_path,
        [_one_bundle()],
        name="unapproved-pretruth",
    )

    with pytest.raises(ValueError, match="pre-authorized"):
        construct_diagnostic_pair_table(
            artifact,
            scenario="checkpoint_reinference",
            expected_pretruth_artifact_sha256="f" * 64,
        )


def _complete_synthetic_table(
    tmp_path,
    scenario: str,
    *,
    all_tie: bool = False,
) -> ConstructedDiagnosticTable:
    bundles: list[DiagnosticTransitionBundle] = []
    for pde in ("burgers", "reaction_diffusion"):
        transitions = (
            FROZEN_C1_TRANSITIONS[pde]
            if scenario == "fixed_candidate"
            else (FROZEN_C2_TRANSITIONS[pde],)
        )
        for stratum in FROZEN_INPUT_STRATA:
            for input_index in range(80):
                input_id = f"{pde}:{stratum}:{input_index:03d}"
                for cell_id in FROZEN_CELLS_BY_PDE[pde]:
                    candidates = tuple(
                        f"{cell_id}:c{index}" for index in range(8)
                    )
                    for transition_index, (coarse, fine) in enumerate(
                        transitions
                    ):
                        if scenario == "fixed_candidate":
                            if all_tie:
                                candidate_h = np.zeros((8, 1))
                                candidate_H = np.zeros((8, 1))
                            else:
                                score_scale = 1.0 + 0.4 / (
                                    2**transition_index
                                )
                                candidate_h = np.sqrt(
                                    np.arange(1.0, 9.0)
                                )[:, None]
                                candidate_H = np.sqrt(
                                    score_scale * np.arange(1.0, 9.0)
                                )[:, None]
                        else:
                            candidate_h = np.asarray(
                                [
                                    1.0,
                                    10.0,
                                    10.01,
                                    10.02,
                                    10.03,
                                    10.04,
                                    10.05,
                                    2.0,
                                ],
                                dtype=np.float64,
                            )[:, None]
                            candidate_H = candidate_h.copy()
                            if input_index < 5:
                                candidate_H[[0, 7]] = candidate_H[[7, 0]]
                        bundles.append(
                            DiagnosticTransitionBundle(
                                pde=pde,
                                input_id=input_id,
                                input_stratum=stratum,
                                cell_id=cell_id,
                                scenario=scenario,
                                coarse_grid=coarse,
                                fine_grid=fine,
                                candidate_ids=candidates,
                                diagnostic_task_estimate_h=[0.0],
                                diagnostic_task_estimate_H=[0.0],
                                candidate_task_outputs_h=candidate_h,
                                candidate_task_outputs_H=candidate_H,
                                quadrature_weights=[1.0],
                            )
                        )
    return _construct_from_artifact(
        tmp_path,
        bundles,
        scenario=scenario,
        name=f"complete-{scenario}-{'tie' if all_tie else 'regular'}",
    )


def test_complete_c1_adjudicator_executes_registered_refinement(
    tmp_path,
) -> None:
    result = adjudicate_c1(
        _complete_synthetic_table(tmp_path, "fixed_candidate")
    )

    assert result["domain_complete"] is True
    assert result["status"] == "SUPPORTED"
    assert all(result["criteria"].values())
    assert len(result["cell_results"]) == 20


def test_complete_all_tie_c1_is_publishable_negative_result(
    tmp_path,
) -> None:
    result = adjudicate_c1(
        _complete_synthetic_table(
            tmp_path,
            "fixed_candidate",
            all_tie=True,
        )
    )

    assert result["domain_complete"] is True
    assert result["status"] == "NOT_SUPPORTED"
    assert result["reason"] == "sufficient_precision_failure"
    statistics_module.validate_confirmatory_adjudication(
        result,
        claim="C1_fixed_candidate_diagnostic_convergence",
    )


def test_complete_c2_adjudicator_executes_all_gates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        statistics_module,
        "clustered_delta_auroc",
        lambda **kwargs: DeltaAurocBootstrap(
            point_delta=0.5,
            lower_bound=0.4,
            valid_replicates=10000,
            requested_replicates=10000,
            replicate_values=np.empty(0),
        ),
    )
    monkeypatch.setattr(
        statistics_module,
        "clustered_conditional_active_coefficient",
        lambda **kwargs: ConditionalCoefficientBootstrap(
            point_coefficient=2.0,
            lower_bound=1.0,
            valid_replicates=10000,
            requested_replicates=10000,
            replicate_values=np.empty(0),
        ),
    )
    result = adjudicate_c2(
        _complete_synthetic_table(
            tmp_path,
            "checkpoint_reinference",
        )
    )

    assert result["domain_complete"] is True
    assert result["status"] == "SUPPORTED"
    assert all(result["event_support"][key] for key in (
        "minimum_pooled_flips_pass",
        "minimum_distinct_flip_inputs_pass",
        "minimum_supported_cells_pass",
    ))
    assert all(result["criteria"].values())


def test_incomplete_domain_cannot_be_misreported_or_bootstrapped(
    tmp_path,
) -> None:
    candidate_h = np.arange(8, dtype=np.float64)[:, None]
    bundle = DiagnosticTransitionBundle(
        pde="burgers",
        input_id="only-one-input",
        input_stratum="fresh_ood_frequency",
        cell_id="burgers:fno:e1",
        scenario="checkpoint_reinference",
        coarse_grid=48,
        fine_grid=384,
        candidate_ids=tuple(f"c{index}" for index in range(8)),
        diagnostic_task_estimate_h=[0.0],
        diagnostic_task_estimate_H=[0.0],
        candidate_task_outputs_h=candidate_h,
        candidate_task_outputs_H=candidate_h,
        quadrature_weights=[1.0],
    )
    table = _construct_from_artifact(
        tmp_path,
        [bundle],
        scenario="checkpoint_reinference",
        name="incomplete",
    )
    result = adjudicate_c2(table)

    assert result["domain_complete"] is False
    assert result["status"] == "INCONCLUSIVE"
    assert result["reason"] == "registered_domain_incomplete"


def test_low_level_bootstrap_rejects_observed_only_single_pde_domain() -> None:
    cells = FROZEN_CELLS_BY_PDE["burgers"]
    cell_ids = [
        cell_id for cell_id in cells for _ in range(28)
    ]
    pair_ids = [
        f"p{pair_index:02d}"
        for _ in cells
        for pair_index in range(28)
    ]
    labels = np.asarray([0, 1] * 56)

    with pytest.raises(ValueError, match="two-PDE domain"):
        clustered_delta_auroc(
            labels=labels,
            primary_scores=np.arange(112),
            baseline_scores=np.arange(112)[::-1],
            pdes=["burgers"] * 112,
            input_ids=["i0"] * 112,
            input_strata=["fresh_ood_frequency"] * 112,
            cell_ids=cell_ids,
            pair_ids=pair_ids,
            replicates=1,
            minimum_valid_replicates=1,
        )


def test_adjudication_writer_validates_and_publishes_required_json(
    tmp_path,
) -> None:
    bundles = [
        DiagnosticTransitionBundle(
            pde="burgers",
            input_id="i",
            input_stratum="fresh_ood_frequency",
            cell_id="burgers:fno:e1",
            scenario="fixed_candidate",
            coarse_grid=48,
            fine_grid=96,
            candidate_ids=tuple(f"c{index}" for index in range(8)),
            diagnostic_task_estimate_h=[0.0],
            diagnostic_task_estimate_H=[0.0],
            candidate_task_outputs_h=np.arange(8)[:, None],
            candidate_task_outputs_H=np.arange(8)[:, None],
            quadrature_weights=[1.0],
        ),
        DiagnosticTransitionBundle(
            pde="burgers",
            input_id="i",
            input_stratum="fresh_ood_frequency",
            cell_id="burgers:fno:e1",
            scenario="checkpoint_reinference",
            coarse_grid=48,
            fine_grid=384,
            candidate_ids=tuple(f"c{index}" for index in range(8)),
            diagnostic_task_estimate_h=[0.0],
            diagnostic_task_estimate_H=[0.0],
            candidate_task_outputs_h=np.arange(8)[:, None],
            candidate_task_outputs_H=np.arange(8)[:, None],
            quadrature_weights=[1.0],
        ),
    ]
    pretruth = _write_pretruth(
        tmp_path,
        bundles,
        name="writer-pretruth",
    )
    incomplete = construct_diagnostic_pair_table(
        pretruth,
        scenario="fixed_candidate",
        expected_pretruth_artifact_sha256=hashlib.sha256(
            (pretruth / "artifact_manifest.json").read_bytes()
        ).hexdigest(),
    )
    c2_table = construct_diagnostic_pair_table(
        pretruth,
        scenario="checkpoint_reinference",
        expected_pretruth_artifact_sha256=hashlib.sha256(
            (pretruth / "artifact_manifest.json").read_bytes()
        ).hexdigest(),
    )
    first, second, manifest = write_confirmatory_adjudications(
        output_directory=tmp_path / "adjudication",
        c1_table=incomplete,
        c2_table=c2_table,
    )

    assert first.name == "c1_adjudication.json"
    assert second.name == "c2_adjudication.json"
    assert manifest.name == "artifact_manifest.json"
    assert first.exists() and second.exists() and manifest.exists()
    manifest_value = json.loads(manifest.read_text())
    assert manifest_value["schema"] == (
        "fresh-validation-adjudication-artifact-manifest-v1"
    )


def test_adjudication_bundle_failure_leaves_no_partial_target(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opproprank import frozen

    pretruth = _write_pretruth(
        tmp_path,
        [
            _one_bundle(scenario="fixed_candidate"),
            _one_bundle(scenario="checkpoint_reinference"),
        ],
        name="atomic-writer-pretruth",
    )
    c1_table = construct_diagnostic_pair_table(
        pretruth,
        scenario="fixed_candidate",
        expected_pretruth_artifact_sha256=hashlib.sha256(
            (pretruth / "artifact_manifest.json").read_bytes()
        ).hexdigest(),
    )
    c2_table = construct_diagnostic_pair_table(
        pretruth,
        scenario="checkpoint_reinference",
        expected_pretruth_artifact_sha256=hashlib.sha256(
            (pretruth / "artifact_manifest.json").read_bytes()
        ).hexdigest(),
    )
    original = frozen._safe_atomic_write_bytes
    calls = 0

    def fail_on_second(path, data):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected second-payload failure")
        return original(path, data)

    monkeypatch.setattr(
        frozen,
        "_safe_atomic_write_bytes",
        fail_on_second,
    )
    target = tmp_path / "failed-adjudication"
    with pytest.raises(RuntimeError, match="second-payload"):
        write_confirmatory_adjudications(
            output_directory=target,
            c1_table=c1_table,
            c2_table=c2_table,
        )

    assert not target.exists()
    assert not list(tmp_path.glob(".failed-adjudication.staging-*"))


def test_constructed_table_cannot_be_forged_with_arbitrary_scores() -> None:
    with pytest.raises(TypeError, match="construct_diagnostic_pair_table"):
        ConstructedDiagnosticTable(
            provenance_sha256="a" * 64,
            pair_records=(),
            bundle_records=(),
            construction_contract="construct_diagnostic_pair_table_v1",
            content_sha256="b" * 64,
            _seal=object(),
        )


def test_constructed_table_hash_detects_record_mutation(tmp_path) -> None:
    bundle = DiagnosticTransitionBundle(
        pde="burgers",
        input_id="i",
        input_stratum="fresh_ood_frequency",
        cell_id="burgers:fno:e1",
        scenario="fixed_candidate",
        coarse_grid=48,
        fine_grid=96,
        candidate_ids=tuple(f"c{index}" for index in range(8)),
        diagnostic_task_estimate_h=[0.0],
        diagnostic_task_estimate_H=[0.0],
        candidate_task_outputs_h=np.arange(8)[:, None],
        candidate_task_outputs_H=np.arange(8)[:, None],
        quadrature_weights=[1.0],
    )
    table = _construct_from_artifact(
        tmp_path,
        [bundle],
        scenario="fixed_candidate",
        name="record-mutation",
    )
    table.pair_records[0]["rank_active_fragility"] = 1.0e99

    with pytest.raises(ValueError, match="content hash mismatch"):
        adjudicate_c1(table)
