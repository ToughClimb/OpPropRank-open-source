#!/usr/bin/env python3
"""Recount manuscript headline facts from frozen CSV/JSON artifacts.

This script is read-only.  It intentionally keeps the registered estimators for
R081, R093, R095, and the descriptive R097 public-library recount separate and
raises on every expected frozen value.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]
COMPACT = Path(
    os.environ.get(
        "OPPROPRANK_COMPACT_EVIDENCE",
        REPO / "reproducibility" / "figure_data",
    )
).expanduser()
RUNS = Path(os.environ.get("OPPROPRANK_ARTIFACT_ROOT", "artifacts")).expanduser()
R084_RUN = (
    RUNS
    / "fresh_validation"
    / "r084_library_selection_reveal_amended_20260801T040000Z_b2f4f82748e3"
)
R095_RESULT = (
    RUNS / "r092" / "r095_reveal_20260802T071050Z" / "result.json"
)
R097_RESULT = (
    RUNS
    / "r097_pdebench_external"
    / "confirmatory_0901_0999"
    / "confirmatory_20260804a"
    / "confirmatory_reveal.json"
)
R097_DEVELOPMENT_RESULT = (
    RUNS
    / "r097_pdebench_external"
    / "feasibility_sample_0900"
    / "pilot_20260804a"
    / "development_reveal.json"
)
R082_HANDOFF = Path(
    os.environ.get("OPPROPRANK_R082_HANDOFF", "artifacts/r082_handoff")
).expanduser()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def one(rows: list[dict[str, str]], **filters: str) -> dict[str, str]:
    matches = [
        row for row in rows
        if all(row.get(key) == value for key, value in filters.items())
    ]
    if len(matches) != 1:
        raise AssertionError(f"expected one row for {filters}, found {len(matches)}")
    return matches[0]


def isum(rows: list[dict[str, str]], field: str) -> int:
    return sum(frozen_int(row[field], f"{field} row {index}") for index, row in enumerate(rows))


def frozen_int(value: str | int | float, label: str = "value") -> int:
    """Parse an integer-valued frozen field without silently truncating it."""
    parsed = float(value)
    if not math.isfinite(parsed) or not parsed.is_integer():
        raise AssertionError(f"{label}: expected a finite integer, found {value!r}")
    return int(parsed)


def expect_equal(actual: Any, expected: Any, label: str = "value") -> None:
    """Raise explicitly on mismatch, including when Python runs with ``-O``."""
    if actual != expected:
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def close(
    actual: float,
    expected: float,
    tol: float = 5e-12,
    label: str = "value",
) -> None:
    """Compare finite floats; NaN and infinities always fail closed."""
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise AssertionError(f"{label}: non-finite comparison {actual!r}, {expected!r}")
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def expect_tree(actual: Any, expected: Any, label: str = "value") -> None:
    """Recursively validate a normalized result tree with finite float checks."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise AssertionError(f"{label}: expected mapping, found {type(actual).__name__}")
        expect_equal(set(actual), set(expected), f"{label} keys")
        for key in expected:
            expect_tree(actual[key], expected[key], f"{label}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise AssertionError(f"{label}: expected list, found {type(actual).__name__}")
        expect_equal(len(actual), len(expected), f"{label} length")
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            expect_tree(actual_item, expected_item, f"{label}[{index}]")
        return
    if isinstance(expected, float):
        close(float(actual), expected, label=label)
        return
    expect_equal(actual, expected, label)


def main() -> None:
    out: dict[str, Any] = {}

    # C1--C2: R081 prospective reveal and identical-population raw baseline.
    r081_cells = csv_rows(COMPACT / "R081_CELL_RESULTS.csv")
    r081 = one(r081_cells, cell_id="pooled")
    r081_pair_correct = frozen_int(r081["propagated_pair_correct"], "R081 propagated pair numerator")
    r081_pair_total = frozen_int(r081["propagated_pair_total"], "R081 propagated pair denominator")
    r081_top_correct = frozen_int(r081["propagated_top1_correct"], "R081 propagated top-1 numerator")
    r081_top_total = frozen_int(r081["propagated_top1_total"], "R081 propagated top-1 denominator")
    expect_equal((r081_pair_correct, r081_pair_total), (49122, 49323), "R081 propagated pair")
    expect_equal((r081_top_correct, r081_top_total), (1901, 1920), "R081 propagated top-1")
    expect_equal(
        (frozen_int(r081["raw_pair_correct"]), frozen_int(r081["raw_pair_total"])),
        (33457, 49323),
        "R081 raw pair",
    )
    expect_equal(
        (frozen_int(r081["raw_top1_correct"]), frozen_int(r081["raw_top1_total"])),
        (819, 1920),
        "R081 raw top-1",
    )
    top1_rows = csv_rows(
        RUNS
        / "fresh_validation"
        / "r081_truth_reveal_20260731T211554Z_3e62d0497f2b"
        / "selector_top1_metrics.csv"
    )
    r081_top = one(
        top1_rows,
        scope="pooled",
        group="all",
        scenario="checkpoint_reinference",
        method="propagated_physics",
    )
    r081_raw_top = one(
        top1_rows,
        scope="pooled",
        group="all",
        scenario="checkpoint_reinference",
        method="raw_residual",
    )
    pair_rows = csv_rows(
        RUNS
        / "fresh_validation"
        / "r081_truth_reveal_20260731T211554Z_3e62d0497f2b"
        / "selector_pairwise_metrics.csv"
    )
    r081_pair = one(
        pair_rows,
        scope="pooled",
        group="all",
        scenario="checkpoint_reinference",
        method="propagated_physics",
    )
    r081_raw_pair = one(
        pair_rows,
        scope="pooled",
        group="all",
        scenario="checkpoint_reinference",
        method="raw_residual",
    )
    r081_intervals = {
        "propagated_pair": [
            float(r081_pair["pairwise_truth_accuracy_ci_low"]),
            float(r081_pair["pairwise_truth_accuracy_ci_high"]),
        ],
        "raw_pair": [
            float(r081_raw_pair["pairwise_truth_accuracy_ci_low"]),
            float(r081_raw_pair["pairwise_truth_accuracy_ci_high"]),
        ],
        "propagated_top1": [
            float(r081_top["top1_truth_accuracy_ci_low"]),
            float(r081_top["top1_truth_accuracy_ci_high"]),
        ],
        "raw_top1": [
            float(r081_raw_top["top1_truth_accuracy_ci_low"]),
            float(r081_raw_top["top1_truth_accuracy_ci_high"]),
        ],
    }
    expect_equal(frozen_int(r081_top["exact_top1_accuracy_numerator"]), 1899, "R081 exact top-1 numerator")
    expect_equal(frozen_int(r081_pair["three_way_tolerant_accuracy_numerator"]), 49176, "R081 all-pair numerator")
    expect_equal(frozen_int(r081_pair["three_way_tolerant_accuracy_denominator"]), 53760, "R081 all-pair denominator")
    strict_sensitivity = {
        "propagated_registered": frozen_int(r081_pair["pairwise_truth_accuracy_numerator"]),
        "propagated_strict": frozen_int(r081_pair["strict_pairwise_concordance_numerator"]),
        "raw_registered": frozen_int(r081_raw_pair["pairwise_truth_accuracy_numerator"]),
        "raw_strict": frozen_int(r081_raw_pair["strict_pairwise_concordance_numerator"]),
        "denominator": frozen_int(r081_pair["pairwise_truth_accuracy_denominator"]),
    }
    expect_tree(
        strict_sensitivity,
        {
            "propagated_registered": 49122,
            "propagated_strict": 49122,
            "raw_registered": 33457,
            "raw_strict": 33457,
            "denominator": 49323,
        },
        "R081 half-credit sensitivity",
    )
    truth_ties = 53760 - r081_pair_total
    expect_equal(truth_ties, 4437, "R081 truth ties")
    r081_summary = {
        "propagated_non_tie_pair": [r081_pair_correct, r081_pair_total],
        "propagated_non_tie_pair_accuracy": r081_pair_correct / r081_pair_total,
        "propagated_tolerant_top1": [r081_top_correct, r081_top_total],
        "propagated_tolerant_top1_accuracy": r081_top_correct / r081_top_total,
        "propagated_exact_top1": [1899, 1920],
        "all_pair_three_way": [49176, 53760],
        "truth_ties": [truth_ties, 53760],
        "raw_non_tie_pair": [33457, 49323],
        "raw_tolerant_top1": [819, 1920],
        "clustered_intervals": r081_intervals,
        "registered_vs_strict_pair_numerators": strict_sensitivity,
        "propagated_regret_mean": float(r081["propagated_regret_mean"]),
        "raw_regret_mean": float(r081["raw_regret_mean"]),
        "worst_cell_pair_accuracy": min(
            float(row["propagated_pair_accuracy"])
            for row in r081_cells
            if row["cell_id"] != "pooled"
        ),
        "worst_cell_top1_accuracy": min(
            float(row["propagated_top1_accuracy"])
            for row in r081_cells
            if row["cell_id"] != "pooled"
        ),
    }
    expect_tree(
        r081_summary,
        {
            "propagated_non_tie_pair": [49122, 49323],
            "propagated_non_tie_pair_accuracy": 0.9959248220911137,
            "propagated_tolerant_top1": [1901, 1920],
            "propagated_tolerant_top1_accuracy": 0.9901041666666667,
            "propagated_exact_top1": [1899, 1920],
            "all_pair_three_way": [49176, 53760],
            "truth_ties": [4437, 53760],
            "raw_non_tie_pair": [33457, 49323],
            "raw_tolerant_top1": [819, 1920],
            "clustered_intervals": {
                "propagated_pair": [
                    0.9953549607815998,
                    0.9964818873497181,
                ],
                "raw_pair": [
                    0.6718857029827195,
                    0.6847274871583388,
                ],
                "propagated_top1": [0.9859375, 0.9942708333333333],
                "raw_top1": [0.4078125, 0.44479166666666664],
            },
            "registered_vs_strict_pair_numerators": {
                "propagated_registered": 49122,
                "propagated_strict": 49122,
                "raw_registered": 33457,
                "raw_strict": 33457,
                "denominator": 49323,
            },
            "propagated_regret_mean": 1.5206290155946082e-06,
            "raw_regret_mean": 0.0007703249491883925,
            "worst_cell_pair_accuracy": 0.9879284649776453,
            "worst_cell_top1_accuracy": 0.9666666666666667,
        },
        "R081 summary",
    )
    out["C1_C2_R081"] = r081_summary

    # Post-reveal controls are supporting mechanism audits, never promoted to
    # the prospective evidence tier.
    r081_baselines = csv_rows(COMPACT / "R081_BASELINE_SUMMARY.csv")
    r081_physics_controls = csv_rows(COMPACT / "R081_PHYSICS_CONTROL_SUMMARY.csv")
    candidate_specific = one(
        r081_physics_controls,
        cell_id="pooled",
        method="candidate_specific_correction",
    )
    leave_pair_out_subset = one(
        r081_physics_controls,
        cell_id="pooled",
        method="leave_pair_out_propagated",
    )
    postreveal_pair_rows = csv_rows(
        R082_HANDOFF / "raw" / "postreveal_physics_baseline_pairwise.csv"
    )
    heavy_input_ids = {
        (row["pde"], row["input_stratum"], row["input_id"])
        for row in postreveal_pair_rows
        if row["method"] == "candidate_specific_correction"
    }
    expect_equal(len(heavy_input_ids), 48, "candidate-specific subset input count")
    truth_pair_rows = csv_rows(R082_HANDOFF / "raw" / "r082_truth_pairwise.csv")
    shared_pair_rows = [
        row
        for row in truth_pair_rows
        if (row["pde"], row["input_stratum"], row["input_id"])
        in heavy_input_ids
        and row["truth_tolerance_label"] != "0"
    ]
    truth_top1_rows = csv_rows(R082_HANDOFF / "r082_truth_top1.csv")
    shared_top1_rows = [
        row
        for row in truth_top1_rows
        if (row["pde"], row["input_stratum"], row["input_id"])
        in heavy_input_ids
    ]
    registered_shared_subset = {
        "unique_inputs": len(heavy_input_ids),
        "input_library_cases": len(shared_top1_rows),
        "pair": [
            isum(shared_pair_rows, "propagated_accuracy_credit"),
            len(shared_pair_rows),
        ],
        "top1": [
            sum(row["propagated_top1_correct"] == "True" for row in shared_top1_rows),
            len(shared_top1_rows),
        ],
    }
    control_values = {
        "id_validation": float(
            one(r081_baselines, cell_id="pooled", method="id_validation")[
                "pair_accuracy"
            ]
        ),
        "id_validation_top1": float(
            one(r081_baselines, cell_id="pooled", method="id_validation")[
                "top1_accuracy"
            ]
        ),
        "mean_centrality": float(
            one(
                r081_baselines,
                cell_id="pooled",
                method="ensemble_mean_centrality",
            )["pair_accuracy"]
        ),
        "mean_centrality_top1": float(
            one(
                r081_baselines,
                cell_id="pooled",
                method="ensemble_mean_centrality",
            )["top1_accuracy"]
        ),
        "geometric_medoid": float(
            one(
                r081_baselines,
                cell_id="pooled",
                method="geometric_medoid_l2",
            )["pair_accuracy"]
        ),
        "geometric_medoid_top1": float(
            one(
                r081_baselines,
                cell_id="pooled",
                method="geometric_medoid_l2",
            )["top1_accuracy"]
        ),
        "wrong_input": float(
            one(
                r081_physics_controls,
                cell_id="pooled",
                method="stratum_cyclic_shuffled_q",
            )["pair_accuracy"]
        ),
        "wrong_input_top1": float(
            one(
                r081_physics_controls,
                cell_id="pooled",
                method="stratum_cyclic_shuffled_q",
            )["top1_accuracy"]
        ),
        "reversed_physics": float(
            one(
                r081_baselines,
                cell_id="pooled",
                method="reversed_physics_correction",
            )["pair_accuracy"]
        ),
        "reversed_physics_top1": float(
            one(
                r081_baselines,
                cell_id="pooled",
                method="reversed_physics_correction",
            )["top1_accuracy"]
        ),
        "candidate_specific_subset": {
            "input_library_cases": frozen_int(candidate_specific["top1_total"]),
            "pair": [
                frozen_int(candidate_specific["pair_correct"]),
                frozen_int(candidate_specific["pair_total"]),
            ],
            "pair_ci": [
                float(candidate_specific["pair_ci_low"]),
                float(candidate_specific["pair_ci_high"]),
            ],
            "top1": [
                frozen_int(candidate_specific["top1_correct"]),
                frozen_int(candidate_specific["top1_total"]),
            ],
            "evidence_class": candidate_specific["evidence_class"],
        },
        "registered_shared_subset": registered_shared_subset,
        "leave_pair_out_subset": {
            "pair": [
                frozen_int(leave_pair_out_subset["pair_correct"]),
                frozen_int(leave_pair_out_subset["pair_total"]),
            ],
            "pair_ci": [
                float(leave_pair_out_subset["pair_ci_low"]),
                float(leave_pair_out_subset["pair_ci_high"]),
            ],
            "evidence_class": leave_pair_out_subset["evidence_class"],
        },
    }
    expected_controls = {
        "id_validation": 0.5030918638363441,
        "id_validation_top1": 0.21875,
        "mean_centrality": 0.5704032601423271,
        "mean_centrality_top1": 0.17135416666666667,
        "geometric_medoid": 0.5613811000952902,
        "geometric_medoid_top1": 0.17447916666666666,
        "wrong_input": 0.687002007177179,
        "wrong_input_top1": 0.46041666666666664,
        "reversed_physics": 0.10299454615493786,
        "reversed_physics_top1": 0.030729166666666665,
        "candidate_specific_subset": {
            "input_library_cases": 192,
            "pair": [5010, 5031],
            "pair_ci": [0.9939927913496196, 0.9976157361414664],
            "top1": [190, 192],
            "evidence_class": "POSTREVEAL_EXPLORATORY_AUDIT",
        },
        "registered_shared_subset": {
            "unique_inputs": 48,
            "input_library_cases": 192,
            "pair": [5007, 5031],
            "top1": [190, 192],
        },
        "leave_pair_out_subset": {
            "pair": [5007, 5031],
            "pair_ci": [0.9928584889478809, 0.9974206477125664],
            "evidence_class": "POSTREVEAL_EXPLORATORY_AUDIT",
        },
    }
    expect_tree(control_values, expected_controls, "R081 post-reveal controls")
    out["C2_POSTREVEAL_CONTROLS"] = control_values

    # C3: R093 official clustered estimator and direct recount are distinct.
    r093_rows = csv_rows(COMPACT / "R093_C1_CELL_RESULTS.csv")
    r093_prop = one(r093_rows, scope="pooled", method="propagated_physics")
    r093_raw = one(r093_rows, scope="pooled", method="raw_residual")
    r093_boot = csv_rows(
        RUNS / "r093" / "r093_reveal_20260802T054348Z_final" / "c1_bootstrap.csv"
    )
    def pooled_boot(method: str, metric: str) -> dict[str, str]:
        return one(r093_boot, scope="pooled", group="pooled", method=method, metric=metric)

    official_prop_pair = pooled_boot("propagated_physics", "pair")
    official_prop_top = pooled_boot("propagated_physics", "top1")
    official_raw_pair = pooled_boot("raw_residual", "pair")
    official_raw_top = pooled_boot("raw_residual", "top1")
    official_difference_pair = pooled_boot("propagated_minus_raw", "pair")
    official_difference_top = pooled_boot("propagated_minus_raw", "top1")
    def bootstrap_summary(row: dict[str, str]) -> dict[str, Any]:
        return {
            "mean": float(row["bootstrap_mean"]),
            "ci": [float(row["ci_low"]), float(row["ci_high"])],
            "replicates": frozen_int(row["bootstrap_replicates"]),
            "seed": frozen_int(row["bootstrap_seed"]),
            "cluster_unit": row["cluster_unit"],
        }

    r093_summary = {
        "official_clustered_propagated_pair": bootstrap_summary(official_prop_pair),
        "official_clustered_propagated_top1": bootstrap_summary(official_prop_top),
        "official_clustered_raw_pair": bootstrap_summary(official_raw_pair),
        "official_clustered_raw_top1": bootstrap_summary(official_raw_top),
        "official_clustered_difference_pair": bootstrap_summary(
            official_difference_pair
        ),
        "official_clustered_difference_top1": bootstrap_summary(
            official_difference_top
        ),
        "direct_propagated_pair": [107205, 107520],
        "direct_propagated_top1": [3800, 3840],
        "direct_raw_pair": [75733, 107520],
        "direct_raw_top1": [1671, 3840],
    }
    cluster_unit = (
        "paired_replicate_within_pde + input_within_pde_stratum; "
        "shared input draw across architectures"
    )
    expect_tree(
        r093_summary,
        {
            "official_clustered_propagated_pair": {
                "mean": 0.9970632524181546,
                "ci": [0.9961867559523809, 0.9978701636904762],
                "replicates": 10000,
                "seed": 93090001,
                "cluster_unit": cluster_unit,
            },
            "official_clustered_propagated_top1": {
                "mean": 0.9895488020833334,
                "ci": [0.9833333333333334, 0.9947916666666666],
                "replicates": 10000,
                "seed": 93090001,
                "cluster_unit": cluster_unit,
            },
            "official_clustered_raw_pair": {
                "mean": 0.7043520628720238,
                "ci": [0.6958793712797618, 0.712890625],
                "replicates": 10000,
                "seed": 93090001,
                "cluster_unit": cluster_unit,
            },
            "official_clustered_raw_top1": {
                "mean": 0.43481632812499993,
                "ci": [0.38906250000000003, 0.4802148437499999],
                "replicates": 10000,
                "seed": 93090001,
                "cluster_unit": cluster_unit,
            },
            "official_clustered_difference_pair": {
                "mean": 0.29271118954613096,
                "ci": [0.2846726190476191, 0.300791015625],
                "replicates": 10000,
                "seed": 93090001,
                "cluster_unit": "paired_hierarchical_difference",
            },
            "official_clustered_difference_top1": {
                "mean": 0.5547324739583334,
                "ci": [0.5104101562499999, 0.59921875],
                "replicates": 10000,
                "seed": 93090001,
                "cluster_unit": "paired_hierarchical_difference",
            },
            "direct_propagated_pair": [107205, 107520],
            "direct_propagated_top1": [3800, 3840],
            "direct_raw_pair": [75733, 107520],
            "direct_raw_top1": [1671, 3840],
        },
        "R093 summary",
    )
    expect_equal(
        [
            frozen_int(r093_prop["strict_pair_correct"]),
            frozen_int(r093_prop["strict_pair_total"]),
        ],
        r093_summary["direct_propagated_pair"],
        "R093 propagated pair direct recount",
    )
    expect_equal(
        [
            frozen_int(r093_prop["strict_top1_correct"]),
            frozen_int(r093_prop["strict_top1_total"]),
        ],
        r093_summary["direct_propagated_top1"],
        "R093 propagated top-1 direct recount",
    )
    expect_equal(
        [
            frozen_int(r093_raw["strict_pair_correct"]),
            frozen_int(r093_raw["strict_pair_total"]),
        ],
        r093_summary["direct_raw_pair"],
        "R093 raw pair direct recount",
    )
    expect_equal(
        [
            frozen_int(r093_raw["strict_top1_correct"]),
            frozen_int(r093_raw["strict_top1_total"]),
        ],
        r093_summary["direct_raw_top1"],
        "R093 raw top-1 direct recount",
    )
    out["C3_R093"] = r093_summary

    # C4: R095 conservative indeterminate-as-error metric.
    r095_rows = csv_rows(COMPACT / "R095_CELL_RESULTS.csv")
    r095 = {
        "propagated_pair": [
            isum(r095_rows, "propagated_pair_correct"),
            isum(r095_rows, "propagated_pair_total"),
        ],
        "propagated_top1": [
            isum(r095_rows, "propagated_top1_correct"),
            isum(r095_rows, "propagated_top1_total"),
        ],
        "raw_pair": [
            isum(r095_rows, "raw_pair_correct"),
            isum(r095_rows, "propagated_pair_total"),
        ],
        "raw_top1": [
            isum(r095_rows, "raw_top1_correct"),
            isum(r095_rows, "propagated_top1_total"),
        ],
        "pair_indeterminate": isum(r095_rows, "pair_indeterminate"),
        "top1_indeterminate": isum(r095_rows, "top1_indeterminate"),
    }
    expect_tree(
        r095,
        {
            "propagated_pair": [52942, 53760],
            "propagated_top1": [1835, 1920],
            "raw_pair": [27837, 53760],
            "raw_top1": [250, 1920],
            "pair_indeterminate": 10,
            "top1_indeterminate": 3,
        },
        "R095 direct recount",
    )
    with R095_RESULT.open(encoding="utf-8") as handle:
        r095_result = json.load(handle)
    r095_pooled = r095_result["pooled"]
    pair_difference = r095_pooled["conservative_propagated_minus_raw_pair"]
    top1_difference = r095_pooled["conservative_propagated_minus_raw_top1"]
    r095_intervals = {
        "propagated_pair": [
            float(r095_pooled["conservative_propagated_pair"]["ci_low"]),
            float(r095_pooled["conservative_propagated_pair"]["ci_high"]),
        ],
        "raw_pair": [
            float(r095_pooled["conservative_raw_pair"]["ci_low"]),
            float(r095_pooled["conservative_raw_pair"]["ci_high"]),
        ],
        "propagated_top1": [
            float(r095_pooled["conservative_propagated_top1"]["ci_low"]),
            float(r095_pooled["conservative_propagated_top1"]["ci_high"]),
        ],
        "raw_top1": [
            float(r095_pooled["conservative_raw_top1"]["ci_low"]),
            float(r095_pooled["conservative_raw_top1"]["ci_high"]),
        ],
    }
    expect_tree(
        r095_intervals,
        {
            "propagated_pair": [0.9820126488095238, 0.9873325892857142],
            "raw_pair": [0.5066215587797619, 0.5290178571428572],
            "propagated_top1": [0.9447916666666667, 0.965625],
            "raw_top1": [0.11458333333333333, 0.146875],
        },
        "R095 conservative intervals",
    )
    close(float(pair_difference["difference"]), 0.4669828869047619)
    close(float(pair_difference["ci_low"]), 0.456640625)
    close(float(pair_difference["ci_high"]), 0.47758556547619047)
    close(float(top1_difference["difference"]), 0.8255208333333334)
    close(float(top1_difference["ci_low"]), 0.8072916666666666)
    close(float(top1_difference["ci_high"]), 0.8432291666666667)
    expect_equal(frozen_int(r095_result["bootstrap_replicates"]), 10000, "R095 bootstrap replicates")
    expect_equal(frozen_int(r095_result["bootstrap_seed"]), 95090001, "R095 bootstrap seed")
    out["C4_R095"] = {
        **r095,
        "clustered_intervals": r095_intervals,
        "conservative_pair_difference": pair_difference,
        "conservative_top1_difference": top1_difference,
        "bootstrap_replicates": frozen_int(r095_result["bootstrap_replicates"]),
        "bootstrap_seed": frozen_int(r095_result["bootstrap_seed"]),
    }

    # C4b: one fixed public PDEBench library.  Counts are descriptive because
    # every input has the same candidate ordering and correctness vector.
    with R097_RESULT.open(encoding="utf-8") as handle:
        r097_result = json.load(handle)
    with R097_DEVELOPMENT_RESULT.open(encoding="utf-8") as handle:
        r097_development = json.load(handle)
    r097_rows = r097_result["sample_rows"]
    r097_best_losses = [
        min(float(value) for value in row["truth_losses"])
        for row in r097_rows
    ]
    r097_best_runnerup_gaps = [
        sorted(float(value) for value in row["truth_losses"])[1]
        - sorted(float(value) for value in row["truth_losses"])[0]
        for row in r097_rows
    ]
    development_ordering = [
        candidate_id
        for _, candidate_id in sorted(
            zip(
                r097_development["terminal_truth_losses"],
                r097_development["candidate_ids"],
                strict=True,
            )
        )
    ]
    r097_summary = {
        "sample_count": frozen_int(r097_result["sample_count"]),
        "candidate_count": len(r097_result["candidate_ids"]),
        "propagated_pair": [
            frozen_int(r097_result["strict_pairwise"]["propagated"]["correct"]),
            frozen_int(r097_result["strict_pairwise"]["propagated"]["total"]),
        ],
        "propagated_top1": [
            frozen_int(r097_result["top1"]["propagated"]["correct"]),
            frozen_int(r097_result["top1"]["propagated"]["total"]),
        ],
        "raw_pair": [
            frozen_int(r097_result["strict_pairwise"]["raw_residual"]["correct"]),
            frozen_int(r097_result["strict_pairwise"]["raw_residual"]["total"]),
        ],
        "raw_top1": [
            frozen_int(r097_result["top1"]["raw_residual"]["correct"]),
            frozen_int(r097_result["top1"]["raw_residual"]["total"]),
        ],
        "medoid_pair": [
            frozen_int(r097_result["strict_pairwise"]["medoid_centrality"]["correct"]),
            frozen_int(r097_result["strict_pairwise"]["medoid_centrality"]["total"]),
        ],
        "medoid_top1": [
            frozen_int(r097_result["top1"]["medoid_centrality"]["correct"]),
            frozen_int(r097_result["top1"]["medoid_centrality"]["total"]),
        ],
        "truth_best_counts": r097_result["truth_best_counts"],
        "uniform_truth_ordering": all(
            row["truth_losses"][1] < row["truth_losses"][2] < row["truth_losses"][0]
            for row in r097_rows
        ),
        "minimum_best_runnerup_gap": min(r097_best_runnerup_gaps),
        "development_truth_ordering": development_ordering,
        "propagated_q_better_count": frozen_int(
            r097_result["propagated_task_estimate"][
                "better_than_or_equal_to_oracle_checkpoint_count"
            ]
        ),
        "propagated_q_mean_loss": float(
            r097_result["propagated_task_estimate"]["mean_terminal_truth_loss"]
        ),
        "oracle_checkpoint_mean_loss": sum(r097_best_losses) / len(r097_best_losses),
    }
    expect_tree(
        r097_summary,
        {
            "sample_count": 99,
            "candidate_count": 3,
            "propagated_pair": [297, 297],
            "propagated_top1": [99, 99],
            "raw_pair": [0, 297],
            "raw_top1": [0, 99],
            "medoid_pair": [198, 297],
            "medoid_top1": [0, 99],
            "truth_best_counts": {
                "unet_1_step": 0,
                "unet_ar": 99,
                "unet_pf20": 0,
            },
            "uniform_truth_ordering": True,
            "minimum_best_runnerup_gap": 0.1085953797532271,
            "development_truth_ordering": [
                "unet_ar",
                "unet_pf20",
                "unet_1_step",
            ],
            "propagated_q_better_count": 99,
            "propagated_q_mean_loss": 0.004332140157227131,
            "oracle_checkpoint_mean_loss": 0.010511213675916524,
        },
        "R097 public-library recount",
    )
    out["C4B_R097_PUBLIC_LIBRARY"] = r097_summary

    # C5: two registered audit-once settings; no causal budget comparison.
    r084_rows = csv_rows(COMPACT / "R084_SELECTOR_BUDGET_RESULTS.csv")
    r084_prop = one(r084_rows, audit_budget="24", selector="propagated_physics")
    r084_raw = one(r084_rows, audit_budget="24", selector="raw_residual")
    r093_c2_rows = csv_rows(COMPACT / "R093_C2_PRIMARY_BUDGET_RESULTS.csv")
    r093_c2_prop = one(
        r093_c2_rows,
        scope="pooled",
        audit_budget="144",
        selector="propagated_physics",
    )
    r093_c2_raw = one(
        r093_c2_rows,
        scope="pooled",
        audit_budget="144",
        selector="raw_residual",
    )
    r084_boot = csv_rows(R084_RUN / "hierarchical_bootstrap_summary.csv")
    r084_nregret_boot = one(
        r084_boot,
        scope="pooled",
        group="pooled",
        audit_budget="24",
        selector="propagated_physics",
        metric="normalized_regret",
    )
    close(float(r084_nregret_boot["bootstrap_mean"]), 0.04126041308816811)
    close(float(r084_nregret_boot["ci_low"]), 0.02039309444437174)
    close(float(r084_nregret_boot["ci_high"]), 0.06999931277708268)
    def route_summary(row: dict[str, str], normalized_field: str) -> dict[str, Any]:
        return {
            "n_routes": frozen_int(row["n_routes"]),
            "exact": frozen_int(row["exact_oracle_best"]),
            "tolerant": frozen_int(row["tolerant_oracle_best"]),
            "top2": frozen_int(row["oracle_top2"]),
            "mean_absolute_regret": float(row["mean_absolute_regret"]),
            "mean_normalized_regret": float(row[normalized_field]),
        }

    library_summary = {
        "R084_B24_propagated": route_summary(r084_prop, "mean_normalized_regret"),
        "R084_B24_raw": route_summary(r084_raw, "mean_normalized_regret"),
        "R084_B24_hierarchical_normalized_regret": {
            "mean": float(r084_nregret_boot["bootstrap_mean"]),
            "ci": [float(r084_nregret_boot["ci_low"]), float(r084_nregret_boot["ci_high"])],
            "replicates": frozen_int(r084_nregret_boot["bootstrap_replicates"]),
            "seed": frozen_int(r084_nregret_boot["bootstrap_seed"]),
            "cluster_unit": r084_nregret_boot["cluster_unit"],
        },
        "R093_B144_propagated": route_summary(
            r093_c2_prop, "mean_span_normalized_regret"
        ),
        "R093_B144_raw": route_summary(r093_c2_raw, "mean_span_normalized_regret"),
    }
    expect_tree(
        library_summary,
        {
            "R084_B24_propagated": {
                "n_routes": 64,
                "exact": 49,
                "tolerant": 52,
                "top2": 55,
                "mean_absolute_regret": 9.026598033404793e-05,
                "mean_normalized_regret": 0.03505998162091978,
            },
            "R084_B24_raw": {
                "n_routes": 64,
                "exact": 31,
                "tolerant": 37,
                "top2": 39,
                "mean_absolute_regret": 0.0004358494848215689,
                "mean_normalized_regret": 0.1865973070135633,
            },
            "R084_B24_hierarchical_normalized_regret": {
                "mean": 0.04126041308816811,
                "ci": [0.02039309444437174, 0.06999931277708268],
                "replicates": 10000,
                "seed": 84100001,
                "cluster_unit": (
                    "audit_panel_within_pde + deployment_input_within_pde_stratum; "
                    "shared input draw across architecture/ensemble cells"
                ),
            },
            "R093_B144_propagated": {
                "n_routes": 128,
                "exact": 116,
                "tolerant": 122,
                "top2": 128,
                "mean_absolute_regret": 6.044164376992609e-06,
                "mean_normalized_regret": 0.00405879934464003,
            },
            "R093_B144_raw": {
                "n_routes": 128,
                "exact": 58,
                "tolerant": 63,
                "top2": 88,
                "mean_absolute_regret": 0.0003771701768468393,
                "mean_normalized_regret": 0.22583347608303753,
            },
        },
        "library-selection summary",
    )
    out["C5_LIBRARY_SELECTION"] = library_summary

    # C7: exact diagnostic identity and certificate populations.
    cert_rows = csv_rows(COMPACT / "EXACT_CERTIFICATE_POPULATIONS.csv")
    cert_all = [row for row in cert_rows if row["group"] == "ALL"]
    expect_equal(len(cert_all), 2, "certificate pooled row count")
    expect_equal(
        [frozen_int(row["n_pairs"]) for row in cert_all],
        [53760, 53760],
        "certificate pooled pair counts",
    )
    expect_equal(
        [frozen_int(row["pair_certified_errors"]) for row in cert_rows],
        [0] * len(cert_rows),
        "certificate pair errors",
    )
    expect_equal(
        [frozen_int(row["top1_certified_errors"]) for row in cert_rows],
        [0] * len(cert_rows),
        "certificate top-1 errors",
    )
    old_bound = {
        row["evidence_population"]: frozen_int(row["old_invalid_bound_violations"])
        for row in cert_all
    }
    expect_tree(
        old_bound,
        {
            "R064_EXACT_IDENTITY_AUDIT": 5729,
            "R081_PROSPECTIVE_CHECKPOINT_REINFERENCE": 5819,
        },
        "invalid-bound counterexamples",
    )
    cert_summary = {
        f"{row['evidence_population']}:{row['group']}": {
            "n_pairs": frozen_int(row["n_pairs"]),
            "pair_coverage": float(row["pair_certificate_coverage"]),
            "top1_coverage": float(row["top1_certificate_coverage"]),
            "pair_errors": frozen_int(row["pair_certified_errors"]),
            "top1_errors": frozen_int(row["top1_certified_errors"]),
            "max_closure_error": float(row["max_identity_closure_error"]),
        }
        for row in cert_rows
    }
    expect_tree(
        cert_summary,
        {
            "R064_EXACT_IDENTITY_AUDIT:FNO": {
                "n_pairs": 26880,
                "pair_coverage": 0.981733630952381,
                "top1_coverage": 0.9385416666666667,
                "pair_errors": 0,
                "top1_errors": 0,
                "max_closure_error": 4.718447854656915e-16,
            },
            "R064_EXACT_IDENTITY_AUDIT:CNO": {
                "n_pairs": 26880,
                "pair_coverage": 0.32719494047619047,
                "top1_coverage": 0.06041666666666667,
                "pair_errors": 0,
                "top1_errors": 0,
                "max_closure_error": 9.159339953157541e-16,
            },
            "R064_EXACT_IDENTITY_AUDIT:ALL": {
                "n_pairs": 53760,
                "pair_coverage": 0.6544642857142857,
                "top1_coverage": 0.49947916666666664,
                "pair_errors": 0,
                "top1_errors": 0,
                "max_closure_error": 9.159339953157541e-16,
            },
            "R081_PROSPECTIVE_CHECKPOINT_REINFERENCE:FNO": {
                "n_pairs": 26880,
                "pair_coverage": 0.9803943452380952,
                "top1_coverage": 0.934375,
                "pair_errors": 0,
                "top1_errors": 0,
                "max_closure_error": 9.020562075079397e-16,
            },
            "R081_PROSPECTIVE_CHECKPOINT_REINFERENCE:CNO": {
                "n_pairs": 26880,
                "pair_coverage": 0.32120535714285714,
                "top1_coverage": 0.05625,
                "pair_errors": 0,
                "top1_errors": 0,
                "max_closure_error": 9.020562075079397e-16,
            },
            "R081_PROSPECTIVE_CHECKPOINT_REINFERENCE:ALL": {
                "n_pairs": 53760,
                "pair_coverage": 0.6507998511904762,
                "top1_coverage": 0.4953125,
                "pair_errors": 0,
                "top1_errors": 0,
                "max_closure_error": 9.020562075079397e-16,
            },
        },
        "certificate summary",
    )
    exact_certificate = {
        "population_rows": cert_summary,
        "old_invalid_bound_violations": old_bound,
        "maximum_closure_error": max(
            float(row["max_identity_closure_error"]) for row in cert_rows
        ),
    }
    close(
        exact_certificate["maximum_closure_error"],
        9.159339953157541e-16,
        label="maximum identity closure error",
    )
    out["C7_EXACT_CERTIFICATE"] = exact_certificate

    # C8: named finite-grid transitions, including the frozen coarse negative.
    grid_rows = csv_rows(COMPACT / "FIXED_CANDIDATE_CONVERGENCE.csv")
    def transition(pde: str, low: str, high: str, tier: str, input_set: str) -> dict[str, Any]:
        rows = [
            row for row in grid_rows
            if row["pde"] == pde
            and row["resolution_low"] == low
            and row["resolution_high"] == high
            and row["evidence_tier"] == tier
            and row["input_set"] == input_set
        ]
        return {
            "cells": len(rows),
            "inputs_per_cell": sorted({frozen_int(row["n_inputs"]) for row in rows}),
            "comparable_pairs": isum(rows, "n_pairs"),
            "strict_flips": isum(rows, "strict_pair_sign_flips"),
            "tolerance_transitions": isum(rows, "tolerance_label_transitions"),
            "top1_flips": isum(rows, "top1_flips"),
            "observed_orders": [
                float(row["observed_order"])
                for row in rows
                if row["observed_order"]
            ],
        }

    fixed_grid = {
        "burgers_192_384": transition(
            "burgers", "192", "384", "FORMAL_FROZEN", "original_burgers_240"
        ),
        "rd_64_128_negative": transition(
            "reaction_diffusion",
            "64",
            "128",
            "FORMAL_FROZEN",
            "original_rd_240",
        ),
        "rd_256_512_fresh": transition(
            "reaction_diffusion",
            "256",
            "512",
            "PROSPECTIVE_FRESH_REPLICATION",
            "replication_rd_240",
        ),
    }
    expect_tree(
        fixed_grid,
        {
            "burgers_192_384": {
                "cells": 4,
                "inputs_per_cell": [240],
                "comparable_pairs": 26874,
                "strict_flips": 0,
                "tolerance_transitions": 0,
                "top1_flips": 0,
                "observed_orders": [],
            },
            "rd_64_128_negative": {
                "cells": 4,
                "inputs_per_cell": [240],
                "comparable_pairs": 26835,
                "strict_flips": 10,
                "tolerance_transitions": 63,
                "top1_flips": 2,
                "observed_orders": [
                    1.654024556743755,
                    1.5443875738344377,
                    1.4390256014264198,
                    1.4982144902610097,
                ],
            },
            "rd_256_512_fresh": {
                "cells": 4,
                "inputs_per_cell": [240],
                "comparable_pairs": 26793,
                "strict_flips": 0,
                "tolerance_transitions": 6,
                "top1_flips": 0,
                "observed_orders": [
                    1.9908706686820257,
                    1.9927136341262288,
                    1.992081655126108,
                    1.9916298391400524,
                ],
            },
        },
        "fixed-grid summary",
    )
    out["C8_FIXED_GRID"] = fixed_grid

    # C9: post-reveal q-as-output boundary audit.
    q_rows = csv_rows(COMPACT / "R081_Q_AS_OUTPUT_SUMMARY.csv")
    q_all = one(q_rows, pde="all")
    expect_equal(frozen_int(q_all["n_input_cell_cases"]), 1920, "q audit pooled cases")
    close(float(q_all["q_better_than_best_candidate_rate"]), 1.0)
    q_summary = {
        row["pde"]: {
            "n_input_cell_cases": frozen_int(row["n_input_cell_cases"]),
            "q_truth_loss_mean": float(row["q_truth_loss_mean"]),
            "best_candidate_truth_loss_mean": float(row["best_candidate_truth_loss_mean"]),
            "q_better_than_best_candidate_rate": float(
                row["q_better_than_best_candidate_rate"]
            ),
        }
        for row in q_rows
    }
    expect_tree(
        q_summary,
        {
            "burgers": {
                "n_input_cell_cases": 960,
                "q_truth_loss_mean": 0.0016426530686158422,
                "best_candidate_truth_loss_mean": 0.14441185082321908,
                "q_better_than_best_candidate_rate": 1.0,
            },
            "reaction_diffusion": {
                "n_input_cell_cases": 960,
                "q_truth_loss_mean": 7.127836670795535e-09,
                "best_candidate_truth_loss_mean": 0.002171226262122733,
                "q_better_than_best_candidate_rate": 1.0,
            },
            "all": {
                "n_input_cell_cases": 1920,
                "q_truth_loss_mean": 0.0008213300982262566,
                "best_candidate_truth_loss_mean": 0.0732915385426709,
                "q_better_than_best_candidate_rate": 1.0,
            },
        },
        "q-as-output summary",
    )
    out["C9_Q_AS_OUTPUT"] = q_summary

    # C10: component-level cost accounting is a boundary audit, not an
    # end-to-end acceleration result.
    cost_rows = [
        row
        for row in csv_rows(R084_RUN / "cost_break_even.csv")
        if row["audit_budget"] == "24"
        and row["selector"] == "propagated_physics"
    ]
    cost_ranges: dict[str, list[float]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        values = [
            float(row["break_even_deployment_inputs"])
            for row in cost_rows
            if row["cell_id"].split(":", 1)[0] == pde
        ]
        cost_ranges[pde] = [min(values), max(values)]
    close(cost_ranges["burgers"][0], 24.149992523055076)
    close(cost_ranges["burgers"][1], 24.178195337099673)
    close(cost_ranges["reaction_diffusion"][0], 27.020538685652035)
    close(cost_ranges["reaction_diffusion"][1], 29.703733897707746)
    expect_equal(
        [row["acceleration_claim_allowed"] for row in cost_rows],
        ["False"] * len(cost_rows),
        "cost acceleration boundary",
    )
    cost_summary = {
        "component_accounting_break_even_ranges": cost_ranges,
        "acceleration_claim_allowed": False,
        "scope": sorted({row["cost_scope"] for row in cost_rows}),
    }
    expect_tree(
        cost_summary,
        {
            "component_accounting_break_even_ranges": {
                "burgers": [24.149992523055076, 24.178195337099673],
                "reaction_diffusion": [27.020538685652035, 29.703733897707746],
            },
            "acceleration_claim_allowed": False,
            "scope": [
                "component-measured batched GPU inference plus CPU diagnostic wall time; "
                "not an end-to-end selector benchmark; excludes truth reveal and "
                "post-reveal oracle evaluation"
            ],
        },
        "cost boundary summary",
    )
    out["C10_COST_BOUNDARY"] = cost_summary

    # Additional main-text empirical decomposition.
    flips = csv_rows(
        RUNS
        / "fresh_validation"
        / "r081_truth_reveal_20260731T211554Z_3e62d0497f2b"
        / "truth_covariant_flip_summary.csv"
    )
    strict_flips = [
        row for row in flips
        if row["scope"] == "pooled"
        and row["scenario"] == "checkpoint_reinference"
        and row["label_policy"] == "strict_sign"
    ]
    flip_counts = {
        row["classification"]: frozen_int(row["classification_count"])
        for row in strict_flips
    }
    expect_tree(
        flip_counts,
        {
            "DIAGNOSTIC_AND_TRUTH_FLIP": 15534,
            "DIAGNOSTIC_ONLY_FLIP": 256,
            "NO_FLIP": 37782,
            "TRUTH_ONLY_FLIP": 188,
        },
        "truth-covariant flip counts",
    )
    flip_summary = {
        "counts": flip_counts,
        "diagnostic_flip_total": 15534 + 256,
        "truth_covariant_fraction": 15534 / (15534 + 256),
    }
    expect_tree(
        flip_summary,
        {
            "counts": {
                "DIAGNOSTIC_AND_TRUTH_FLIP": 15534,
                "DIAGNOSTIC_ONLY_FLIP": 256,
                "NO_FLIP": 37782,
                "TRUTH_ONLY_FLIP": 188,
            },
            "diagnostic_flip_total": 15790,
            "truth_covariant_fraction": 0.9837872070930969,
        },
        "truth-covariant flip summary",
    )
    out["TRUTH_COVARIANT_FLIPS"] = flip_summary

    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
