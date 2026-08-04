from scripts.analyze_reference_indeterminacy import summarize_indeterminacy


def test_sum_of_refinement_rule_counts_pair_and_top1_indeterminacy() -> None:
    rows = []
    fine_losses = (0.0, 0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    coarse_losses = (0.06, 0.04, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    for index, (coarse, fine) in enumerate(zip(coarse_losses, fine_losses)):
        rows.append(
            {
                "cell_id": "burgers:fno:r1",
                "input_id": "sample-0",
                "candidate_id": f"candidate-{index}",
                "coarse": str(coarse),
                "fine": str(fine),
                "keep": "yes",
            }
        )
    result = summarize_indeterminacy(
        rows,
        population="test",
        coarse_field="coarse",
        fine_field="fine",
        include=lambda row: row["keep"] == "yes",
        expected_cases=1,
    )
    pooled = next(row for row in result if row["pde"] == "all")
    assert pooled["n_pairs"] == 28
    assert pooled["pair_indeterminate"] == 1
    assert pooled["top1_indeterminate"] == 1
