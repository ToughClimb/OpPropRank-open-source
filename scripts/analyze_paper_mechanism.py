#!/usr/bin/env python3
"""Derive traceable prospective mechanism and metric-sensitivity summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


EXPECTED_PAIR_ROWS = 53_760
EXPECTED_CASES = 1_920
TRUTH_TOLERANCE = 1.0e-6
NORMALIZED_REGRET_FLOOR = 1.0e-8


def sign_label(value: float, tolerance: float = 0.0) -> int:
    """Return the deterministic three-way label under an absolute tolerance."""
    if abs(value) <= tolerance:
        return 0
    return 1 if value > 0.0 else -1


def linear_quantile(values: Sequence[float], probability: float) -> float:
    """Return the NumPy-linear quantile without requiring NumPy."""
    if not values:
        raise ValueError("quantile requires at least one value")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def assign_within_group_deciles(
    rows: Sequence[Mapping[str, object]],
    *,
    group_key: str,
    value_key: str,
) -> list[int]:
    """Assign deterministic rank deciles separately within each named group."""
    members: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for index, row in enumerate(rows):
        members[str(row[group_key])].append((float(row[value_key]), index))
    deciles = [-1] * len(rows)
    for group in members.values():
        ordered = sorted(group, key=lambda item: (item[0], item[1]))
        for rank, (_, index) in enumerate(ordered):
            deciles[index] = min(9, rank * 10 // len(ordered)) + 1
    if any(value < 1 for value in deciles):
        raise RuntimeError("decile assignment was incomplete")
    return deciles


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_pair_rows(rows: Sequence[Mapping[str, str]]) -> None:
    required = {
        "cell_id",
        "pde",
        "input_id",
        "candidate_i_index",
        "candidate_j_index",
        "truth_loss_i",
        "truth_loss_j",
        "truth_gap",
        "truth_tolerance_label",
        "propagated_gap",
        "propagated_tolerance_label",
        "raw_gap",
        "raw_tolerance_label",
        "truth_margin",
    }
    if len(rows) != EXPECTED_PAIR_ROWS:
        raise ValueError(f"expected {EXPECTED_PAIR_ROWS} pair rows, found {len(rows)}")
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"pair table is missing fields: {sorted(missing)}")
    case_pairs: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        case_pairs[(row["cell_id"], row["input_id"])] += 1
    if len(case_pairs) != EXPECTED_CASES:
        raise ValueError(f"expected {EXPECTED_CASES} cases, found {len(case_pairs)}")
    if any(count != 28 for count in case_pairs.values()):
        raise ValueError("every eight-candidate case must contain 28 pairs")


def metric_sensitivity(rows: Sequence[Mapping[str, str]]) -> list[dict[str, object]]:
    """Recount all-pair three-way accuracy under registered and matched rules."""
    out: list[dict[str, object]] = []
    conventions = (
        ("registered", None),
        ("strict_score", 0.0),
        ("matched_1e-6", TRUTH_TOLERANCE),
    )
    for method in ("propagated", "raw"):
        gap_key = f"{method}_gap"
        stored_key = f"{method}_tolerance_label"
        for convention, tolerance in conventions:
            correct = 0
            predicted_ties = 0
            reference_ties = 0
            reference_ties_correct = 0
            non_ties_correct = 0
            non_ties_total = 0
            for row in rows:
                truth = int(row["truth_tolerance_label"])
                predicted = (
                    int(row[stored_key])
                    if tolerance is None
                    else sign_label(float(row[gap_key]), tolerance)
                )
                is_correct = predicted == truth
                correct += int(is_correct)
                predicted_ties += int(predicted == 0)
                if truth == 0:
                    reference_ties += 1
                    reference_ties_correct += int(is_correct)
                else:
                    non_ties_total += 1
                    non_ties_correct += int(is_correct)
            out.append(
                {
                    "method": method,
                    "score_label_convention": convention,
                    "score_tolerance": "stored_per_protocol" if tolerance is None else tolerance,
                    "correct": correct,
                    "total": len(rows),
                    "all_pair_three_way_accuracy": correct / len(rows),
                    "reference_ties": reference_ties,
                    "predicted_ties": predicted_ties,
                    "reference_ties_correct": reference_ties_correct,
                    "reference_tie_recall": reference_ties_correct / reference_ties,
                    "non_ties_correct": non_ties_correct,
                    "non_ties_total": non_ties_total,
                    "non_tie_three_way_accuracy": non_ties_correct / non_ties_total,
                }
            )
    registered = {
        row["method"]: row for row in out if row["score_label_convention"] == "registered"
    }
    if registered["propagated"]["correct"] != 49_176:
        raise RuntimeError("registered propagated all-pair recount changed")
    return out


def margin_deciles(rows: Sequence[Mapping[str, str]]) -> list[dict[str, object]]:
    """Measure sign accuracy by absolute truth-margin rank within each cell."""
    non_ties = [row for row in rows if int(row["truth_tolerance_label"]) != 0]
    deciles = assign_within_group_deciles(
        non_ties,
        group_key="cell_id",
        value_key="truth_margin",
    )
    grouped: dict[tuple[int, str], list[tuple[float, bool]]] = defaultdict(list)
    for row, decile in zip(non_ties, deciles, strict=True):
        truth = sign_label(float(row["truth_gap"]))
        for method in ("propagated", "raw"):
            predicted = sign_label(float(row[f"{method}_gap"]))
            grouped[(decile, method)].append(
                (float(row["truth_margin"]), predicted == truth)
            )
    out: list[dict[str, object]] = []
    for decile in range(1, 11):
        for method in ("propagated", "raw"):
            values = grouped[(decile, method)]
            margins = [item[0] for item in values]
            correct = sum(int(item[1]) for item in values)
            out.append(
                {
                    "within_cell_truth_margin_decile": decile,
                    "method": method,
                    "n_pairs": len(values),
                    "correct": correct,
                    "accuracy": correct / len(values),
                    "truth_margin_min": min(margins),
                    "truth_margin_median": linear_quantile(margins, 0.5),
                    "truth_margin_max": max(margins),
                }
            )
    if sum(row["n_pairs"] for row in out if row["method"] == "propagated") != 49_323:
        raise RuntimeError("margin-decile denominator changed")
    return out


def gap_alignment(rows: Sequence[Mapping[str, str]]) -> list[dict[str, object]]:
    """Summarize propagated and raw gap error relative to hidden truth margins."""
    grouped: dict[tuple[str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        if int(row["truth_tolerance_label"]) == 0:
            continue
        for group in (row["pde"], "all"):
            grouped[(group, "propagated")].append(row)
            grouped[(group, "raw")].append(row)
    out: list[dict[str, object]] = []
    for group in ("burgers", "reaction_diffusion", "all"):
        for method in ("propagated", "raw"):
            selected = grouped[(group, method)]
            absolute_errors: list[float] = []
            relative_errors: list[float] = []
            correct = 0
            for row in selected:
                truth_gap = float(row["truth_gap"])
                score_gap = float(row[f"{method}_gap"])
                absolute_errors.append(abs(score_gap - truth_gap))
                relative_errors.append(abs(score_gap - truth_gap) / abs(truth_gap))
                correct += int(sign_label(score_gap) == sign_label(truth_gap))
            out.append(
                {
                    "task_class": "compressed_terminal" if group == "burgers" else (
                        "identity_state" if group == "reaction_diffusion" else "all"
                    ),
                    "pde": group,
                    "method": method,
                    "n_non_tie_pairs": len(selected),
                    "sign_accuracy": correct / len(selected),
                    "absolute_gap_error_median": linear_quantile(absolute_errors, 0.5),
                    "absolute_gap_error_p90": linear_quantile(absolute_errors, 0.9),
                    "relative_gap_error_median": linear_quantile(relative_errors, 0.5),
                    "relative_gap_error_p90": linear_quantile(relative_errors, 0.9),
                }
            )
    return out


def normalized_regret(rows: Sequence[Mapping[str, str]]) -> list[dict[str, object]]:
    """Reconstruct per-input selection and normalize regret by candidate loss span."""
    cases: dict[tuple[str, str], dict[str, object]] = {}
    for row in rows:
        key = (row["cell_id"], row["input_id"])
        case = cases.setdefault(
            key,
            {
                "pde": row["pde"],
                "truth": {},
                "propagated": {},
                "raw": {},
            },
        )
        for suffix in ("i", "j"):
            index = int(row[f"candidate_{suffix}_index"])
            truth = float(row[f"truth_loss_{suffix}"])
            propagated = float(row[f"propagated_score_{suffix}"])
            raw = float(row[f"raw_score_{suffix}"])
            for name, value in (("truth", truth), ("propagated", propagated), ("raw", raw)):
                stored = case[name]
                assert isinstance(stored, dict)
                if index in stored and not math.isclose(stored[index], value, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f"inconsistent {name} value in case {key}")
                stored[index] = value
    if len(cases) != EXPECTED_CASES:
        raise RuntimeError("normalized-regret case count changed")
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    exact: dict[tuple[str, str], int] = defaultdict(int)
    for case in cases.values():
        truth = case["truth"]
        assert isinstance(truth, dict)
        if sorted(truth) != list(range(8)):
            raise ValueError("candidate indices are not 0--7")
        best = min(truth, key=lambda index: (truth[index], index))
        best_loss = truth[best]
        span = max(truth.values()) - best_loss
        denominator = max(span, NORMALIZED_REGRET_FLOOR)
        pde = str(case["pde"])
        for method in ("propagated", "raw"):
            scores = case[method]
            assert isinstance(scores, dict)
            selected = min(scores, key=lambda index: (scores[index], index))
            regret = max(0.0, truth[selected] - best_loss) / denominator
            values[(pde, method)].append(regret)
            values[("all", method)].append(regret)
            exact[(pde, method)] += int(selected == best)
            exact[("all", method)] += int(selected == best)
    out: list[dict[str, object]] = []
    for pde in ("burgers", "reaction_diffusion", "all"):
        for method in ("propagated", "raw"):
            selected = values[(pde, method)]
            out.append(
                {
                    "pde": pde,
                    "method": method,
                    "n_cases": len(selected),
                    "exact_top1": exact[(pde, method)],
                    "exact_top1_accuracy": exact[(pde, method)] / len(selected),
                    "mean_span_normalized_regret": sum(selected) / len(selected),
                    "median_span_normalized_regret": linear_quantile(selected, 0.5),
                    "p90_span_normalized_regret": linear_quantile(selected, 0.9),
                    "maximum_span_normalized_regret": max(selected),
                }
            )
    if exact[("all", "propagated")] != 1_899 or exact[("all", "raw")] != 688:
        raise RuntimeError("exact top-1 reconstruction changed")
    return out


def candidate_loss_difficulty(
    rows: Sequence[Mapping[str, str]],
) -> list[dict[str, object]]:
    """Summarize hidden candidate-loss separation without changing selection."""
    cases: dict[tuple[str, str], dict[str, object]] = {}
    for row in rows:
        key = (row["cell_id"], row["input_id"])
        case = cases.setdefault(key, {"pde": row["pde"], "truth": {}})
        truth = case["truth"]
        assert isinstance(truth, dict)
        for suffix in ("i", "j"):
            index = int(row[f"candidate_{suffix}_index"])
            value = float(row[f"truth_loss_{suffix}"])
            if index in truth and not math.isclose(
                truth[index], value, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(f"inconsistent truth loss in case {key}")
            truth[index] = value
    if len(cases) != EXPECTED_CASES:
        raise RuntimeError("candidate-difficulty case count changed")

    grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for case in cases.values():
        truth = case["truth"]
        assert isinstance(truth, dict)
        losses = sorted(float(value) for value in truth.values())
        if len(losses) != 8:
            raise ValueError("candidate difficulty requires eight losses per case")
        best, runner_up, worst = losses[0], losses[1], losses[-1]
        gap = runner_up - best
        span = worst - best
        normalized_gap = gap / max(span, NORMALIZED_REGRET_FLOOR)
        for group in (str(case["pde"]), "all"):
            grouped[group]["best_loss"].append(best)
            grouped[group]["best_runner_up_gap"].append(gap)
            grouped[group]["candidate_loss_span"].append(span)
            grouped[group]["span_normalized_best_runner_up_gap"].append(
                normalized_gap
            )

    out: list[dict[str, object]] = []
    for group in ("burgers", "reaction_diffusion", "all"):
        values = grouped[group]
        gaps = values["best_runner_up_gap"]
        normalized = values["span_normalized_best_runner_up_gap"]
        out.append(
            {
                "pde": group,
                "n_cases": len(gaps),
                "top1_ties_within_1e-6": sum(
                    int(value <= TRUTH_TOLERANCE) for value in gaps
                ),
                "best_loss_median": linear_quantile(values["best_loss"], 0.5),
                "best_loss_p90": linear_quantile(values["best_loss"], 0.9),
                "best_runner_up_gap_p10": linear_quantile(gaps, 0.1),
                "best_runner_up_gap_median": linear_quantile(gaps, 0.5),
                "best_runner_up_gap_p90": linear_quantile(gaps, 0.9),
                "candidate_loss_span_median": linear_quantile(
                    values["candidate_loss_span"], 0.5
                ),
                "span_normalized_gap_p10": linear_quantile(normalized, 0.1),
                "span_normalized_gap_median": linear_quantile(normalized, 0.5),
                "span_normalized_gap_p90": linear_quantile(normalized, 0.9),
            }
        )
    return out


def summarize_markdown(
    metric_rows: Sequence[Mapping[str, object]],
    margin_rows: Sequence[Mapping[str, object]],
    gap_rows: Sequence[Mapping[str, object]],
    regret_rows: Sequence[Mapping[str, object]],
    difficulty_rows: Sequence[Mapping[str, object]],
) -> str:
    lookup_metric = {
        (str(row["method"]), str(row["score_label_convention"])): row
        for row in metric_rows
    }
    lookup_gap = {(str(row["pde"]), str(row["method"])): row for row in gap_rows}
    lookup_regret = {(str(row["pde"]), str(row["method"])): row for row in regret_rows}
    prop_deciles = [row for row in margin_rows if row["method"] == "propagated"]
    raw_deciles = [row for row in margin_rows if row["method"] == "raw"]
    min_prop = min(float(row["accuracy"]) for row in prop_deciles)
    max_raw = max(float(row["accuracy"]) for row in raw_deciles)
    prop_registered = lookup_metric[("propagated", "registered")]
    prop_matched = lookup_metric[("propagated", "matched_1e-6")]
    raw_registered = lookup_metric[("raw", "registered")]
    raw_matched = lookup_metric[("raw", "matched_1e-6")]
    burg_prop = lookup_gap[("burgers", "propagated")]
    rd_prop = lookup_gap[("reaction_diffusion", "propagated")]
    prop_regret = lookup_regret[("all", "propagated")]
    raw_regret = lookup_regret[("all", "raw")]
    difficulty = {str(row["pde"]): row for row in difficulty_rows}["all"]
    return f"""# Prospective mechanism and metric-sensitivity analysis

## Raw derived tables

- `prospective_metric_sensitivity.csv`
- `prospective_margin_deciles.csv`
- `prospective_gap_alignment.csv`
- `prospective_normalized_regret.csv`
- `prospective_candidate_difficulty.csv`

## Key findings

1. Under the registered three-way rules, propagated physics correctly labels
   {int(prop_registered['correct']):,}/{int(prop_registered['total']):,}
   ({100 * float(prop_registered['all_pair_three_way_accuracy']):.4f}%) pairs.
   Applying the same 1e-6 tolerance to the diagnostic score changes this to
   {int(prop_matched['correct']):,}/{int(prop_matched['total']):,}
   ({100 * float(prop_matched['all_pair_three_way_accuracy']):.4f}%). Raw residual
   changes from {100 * float(raw_registered['all_pair_three_way_accuracy']):.4f}%
   to {100 * float(raw_matched['all_pair_three_way_accuracy']):.4f}%.
2. Across ten within-cell absolute truth-margin deciles, propagated sign accuracy
   never falls below {100 * min_prop:.3f}%; raw residual never exceeds
   {100 * max_raw:.3f}%. This supports a margin-stratified statement that the
   advantage is not confined to the largest-margin comparisons.
3. Propagated sign accuracy is {100 * float(burg_prop['sign_accuracy']):.4f}% for
   the compressed-terminal Burgers task and {100 * float(rd_prop['sign_accuracy']):.4f}%
   for the identity-state reaction--diffusion task. The identity-task result shows
   that dynamics/stability-aware propagation is sufficient for the largest gain;
   these data do not isolate an additional causal benefit from task compression.
4. Mean span-normalized instance-wise regret is
   {float(prop_regret['mean_span_normalized_regret']):.6g} for propagated physics
   and {float(raw_regret['mean_span_normalized_regret']):.6g} for raw residual,
   reconstructed over all {int(prop_regret['n_cases']):,} input--library cases.
5. The hidden best--runner-up gap is at or below the prospective $10^{{-6}}$
   tolerance in {int(difficulty['top1_ties_within_1e-6']):,}/
   {int(difficulty['n_cases']):,} cases. Its span-normalized median is
   {float(difficulty['span_normalized_gap_median']):.6g}, with 10th--90th
   percentiles {float(difficulty['span_normalized_gap_p10']):.6g}--
   {float(difficulty['span_normalized_gap_p90']):.6g}.

## Interpretation and next step

The existing pair table supports dynamics-aware propagation, margin-stratified
robustness, and metric-transparency claims. It does not contain the full correction
trajectory needed for a task-free state-space ablation. Such an ablation must use
the archived prediction/correction arrays or a new small rerun; it must not be
inferred from the pair scores alone.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairwise", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-label",
        default="${OPPROPRANK_R081_PAIRWISE}",
        help="Portable source label recorded in the output manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_csv(args.pairwise)
    validate_pair_rows(rows)
    metric_rows = metric_sensitivity(rows)
    margin_rows = margin_deciles(rows)
    gap_rows = gap_alignment(rows)
    regret_rows = normalized_regret(rows)
    difficulty_rows = candidate_loss_difficulty(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "prospective_metric_sensitivity.csv": metric_rows,
        "prospective_margin_deciles.csv": margin_rows,
        "prospective_gap_alignment.csv": gap_rows,
        "prospective_normalized_regret.csv": regret_rows,
        "prospective_candidate_difficulty.csv": difficulty_rows,
    }
    for name, table in outputs.items():
        write_csv(args.output_dir / name, table)
    summary_path = args.output_dir / "prospective_mechanism_summary.md"
    summary_path.write_text(
        summarize_markdown(
            metric_rows,
            margin_rows,
            gap_rows,
            regret_rows,
            difficulty_rows,
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema": "opproprank-paper-mechanism-analysis-v2",
        "source": {
            "path": args.source_label,
            "bytes": args.pairwise.stat().st_size,
            "sha256": sha256_file(args.pairwise),
            "rows": len(rows),
        },
        "outputs": [],
    }
    for path in sorted(args.output_dir.iterdir()):
        if path.name == "manifest.json" or not path.is_file():
            continue
        manifest["outputs"].append(
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(summary_path)


if __name__ == "__main__":
    main()
