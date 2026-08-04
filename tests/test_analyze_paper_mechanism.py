from scripts.analyze_paper_mechanism import (
    assign_within_group_deciles,
    candidate_loss_difficulty,
    linear_quantile,
    sign_label,
)


def test_sign_label_respects_absolute_tolerance() -> None:
    assert sign_label(-2.0e-6, 1.0e-6) == -1
    assert sign_label(-1.0e-6, 1.0e-6) == 0
    assert sign_label(0.0, 0.0) == 0
    assert sign_label(2.0e-6, 1.0e-6) == 1


def test_linear_quantile_matches_linear_interpolation() -> None:
    assert linear_quantile([0.0, 10.0], 0.25) == 2.5
    assert linear_quantile([3.0], 0.9) == 3.0


def test_assign_within_group_deciles_is_group_local_and_complete() -> None:
    rows = [
        {"cell": "a", "margin": float(value)} for value in range(20)
    ] + [
        {"cell": "b", "margin": float(value)} for value in reversed(range(20))
    ]
    deciles = assign_within_group_deciles(
        rows,
        group_key="cell",
        value_key="margin",
    )
    assert sorted(deciles[:20]) == [value for value in range(1, 11) for _ in range(2)]
    assert sorted(deciles[20:]) == [value for value in range(1, 11) for _ in range(2)]


def test_candidate_loss_difficulty_reconstructs_case_separation() -> None:
    rows = []
    for pde, cell in (("burgers", "b"), ("reaction_diffusion", "r")):
        for input_id in ("0", "1"):
            for i in range(8):
                for j in range(i + 1, 8):
                    rows.append(
                        {
                            "cell_id": cell,
                            "input_id": input_id,
                            "pde": pde,
                            "candidate_i_index": str(i),
                            "candidate_j_index": str(j),
                            "truth_loss_i": str(float(i)),
                            "truth_loss_j": str(float(j)),
                        }
                    )
    # The production constant is intentionally bypassed for this unit-scale table.
    import scripts.analyze_paper_mechanism as analysis

    original_cases = analysis.EXPECTED_CASES
    try:
        analysis.EXPECTED_CASES = 4
        result = candidate_loss_difficulty(rows)
    finally:
        analysis.EXPECTED_CASES = original_cases
    pooled = next(row for row in result if row["pde"] == "all")
    assert pooled["n_cases"] == 4
    assert pooled["best_runner_up_gap_median"] == 1.0
    assert pooled["candidate_loss_span_median"] == 7.0
    assert pooled["span_normalized_gap_median"] == 1.0 / 7.0
