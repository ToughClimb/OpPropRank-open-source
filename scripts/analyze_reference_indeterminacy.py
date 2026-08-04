#!/usr/bin/env python3
"""Recount coarse-to-fine loss indeterminacy without rerunning PDE solvers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Mapping, Sequence


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one source or derived file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV as dictionaries."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize_indeterminacy(
    rows: Sequence[Mapping[str, str]],
    *,
    population: str,
    coarse_field: str,
    fine_field: str,
    include: Callable[[Mapping[str, str]], bool],
    expected_cases: int,
) -> list[dict[str, object]]:
    """Apply the frozen sum-of-loss-refinement rule to pair and top-1 gaps."""
    cases: dict[tuple[str, str], list[tuple[str, float, float]]] = defaultdict(list)
    for row in rows:
        if not include(row):
            continue
        coarse = float(row[coarse_field])
        fine = float(row[fine_field])
        cases[(row["cell_id"], row["input_id"])].append(
            (row["candidate_id"], coarse, fine)
        )
    if len(cases) != expected_cases:
        raise ValueError(
            f"{population}: expected {expected_cases} cases, found {len(cases)}"
        )

    counters: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "n_cases": 0,
            "n_pairs": 0,
            "pair_indeterminate": 0,
            "top1_indeterminate": 0,
        }
    )
    for (cell_id, _), candidates in cases.items():
        if len(candidates) != 8 or len({item[0] for item in candidates}) != 8:
            raise ValueError(f"{population}: {cell_id} case is not an eight-candidate library")
        pde = cell_id.split(":", 1)[0]
        for group in (pde, "all"):
            counters[group]["n_cases"] += 1
        candidates = sorted(candidates)
        for left in range(8):
            for right in range(left + 1, 8):
                fine_gap = abs(candidates[right][2] - candidates[left][2])
                radius = abs(candidates[left][2] - candidates[left][1]) + abs(
                    candidates[right][2] - candidates[right][1]
                )
                unresolved = int(fine_gap <= radius)
                for group in (pde, "all"):
                    counters[group]["n_pairs"] += 1
                    counters[group]["pair_indeterminate"] += unresolved
        ordered = sorted(candidates, key=lambda item: (item[2], item[0]))
        top_gap = ordered[1][2] - ordered[0][2]
        top_radius = abs(ordered[0][2] - ordered[0][1]) + abs(
            ordered[1][2] - ordered[1][1]
        )
        for group in (pde, "all"):
            counters[group]["top1_indeterminate"] += int(top_gap <= top_radius)

    output = []
    for pde in sorted(counters, key=lambda value: (value == "all", value)):
        values = counters[pde]
        output.append(
            {
                "population": population,
                "pde": pde,
                **values,
                "pair_indeterminate_rate": (
                    values["pair_indeterminate"] / values["n_pairs"]
                ),
                "top1_indeterminate_rate": (
                    values["top1_indeterminate"] / values["n_cases"]
                ),
            }
        )
    return output


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write one non-empty derived table."""
    if not rows:
        raise ValueError("refusing to write an empty indeterminacy table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prospective", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    prospective = arguments.prospective.resolve(strict=True)
    fresh = arguments.fresh.resolve(strict=True)
    target = arguments.output_directory.resolve()

    rows = summarize_indeterminacy(
        read_csv(prospective),
        population="prospective_two_pde",
        coarse_field="coarse_oracle_loss",
        fine_field="fine_oracle_loss",
        include=lambda row: row["scenario"] == "fixed_candidate"
        and row["endpoint"] == "H",
        expected_cases=1_920,
    )
    rows.extend(
        summarize_indeterminacy(
            read_csv(fresh),
            population="fresh_libraries",
            coarse_field="coarse_loss",
            fine_field="fine_loss",
            include=lambda row: row["population"] == "instancewise",
            expected_cases=3_840,
        )
    )
    output = target / "reference_indeterminacy.csv"
    write_csv(output, rows)
    manifest = {
        "schema": "opproprank-reference-indeterminacy-analysis-v1",
        "evidence_class": "post_reveal_descriptive_numerical_qc",
        "criterion": (
            "abs(fine_loss_j-fine_loss_i) <= abs(fine_loss_i-coarse_loss_i) "
            "+ abs(fine_loss_j-coarse_loss_j); top1 applies the same rule to "
            "the fine-grid best and runner-up"
        ),
        "sources": [
            {
                "path": "${OPPROPRANK_RUN_ARTIFACTS}/fresh_validation/"
                "r081_truth_reveal_20260731T211554Z_3e62d0497f2b/"
                "candidate_truth_losses.csv",
                "sha256": sha256_file(prospective),
            },
            {
                "path": "${OPPROPRANK_RUN_ARTIFACTS}/r093/"
                "r093_reveal_20260802T054348Z_final/candidate_truth_losses.csv",
                "sha256": sha256_file(fresh),
            },
        ],
        "outputs": [
            {"path": output.name, "sha256": sha256_file(output)},
        ],
    }
    manifest_path = target / "reference_indeterminacy_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": rows, "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
