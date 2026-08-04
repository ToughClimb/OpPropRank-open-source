#!/usr/bin/env python3
"""Create an immutable post-reveal audit of the failed R085 truth gate.

This entrypoint is deliberately separate from the authorized R085 reveal.  It
may read the truth material left by a fail-closed run, but every output is
labelled POSTREVEAL_EXPLORATORY and cannot retroactively satisfy the frozen
confirmatory protocol.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from opproprank.library_selection_deployment import specs_from_manifest
from opproprank.r085_physics_diagnostic import task_weights
from opproprank.r085_protocol import canonical_sha256, file_sha256, load_r085_protocol
from opproprank.r085_statistics import (
    _label,
    build_instancewise_results,
    build_library_selection_results,
    squared_hilbert_losses,
)
from opproprank.r085_truth_reveal import (
    _adjudicate_c1,
    _adjudicate_c2,
    _load_prediction_archive,
)


EVIDENCE_CLASS = "POSTREVEAL_EXPLORATORY"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON must be a mapping: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path.name}")
    fields = list(rows[0])
    if any(list(row) != fields for row in rows):
        raise ValueError(f"heterogeneous CSV schema: {path.name}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def _manifest(directory: Path, sources: Sequence[Path]) -> dict[str, Any]:
    files = [
        {
            "path": path.relative_to(directory).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    ]
    external = [
        {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sources
    ]
    value = {
        "schema": "r085-postfailure-exploratory-manifest-v1",
        "evidence_class": EVIDENCE_CLASS,
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "external_sources": external,
        "external_sources_aggregate_sha256": canonical_sha256(external),
        "publication_rule": "manifest_written_last",
    }
    _write_json(directory / "artifact_manifest.json", value)
    return value


def _truth_lookup(reveal: Path) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    output: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    with np.load(reveal / "truth_common_space.npz", allow_pickle=False) as archive:
        for pde in ("burgers", "reaction_diffusion"):
            ids = tuple(str(value) for value in archive[f"{pde}_input_ids"])
            coarse = np.asarray(archive[f"{pde}_coarse_common"], dtype=np.float64)
            fine = np.asarray(archive[f"{pde}_fine_common"], dtype=np.float64)
            output[pde] = {
                value: (coarse[index], fine[index])
                for index, value in enumerate(ids)
            }
    return output


def _best(losses: np.ndarray, ids: Sequence[str]) -> int:
    return min(
        range(len(ids)),
        key=lambda index: (float(losses[index]), str(ids[index])),
    )


def _decision_audit(
    *,
    population: str,
    cell_id: str,
    input_ids: Sequence[str],
    candidate_ids: Sequence[str],
    coarse: np.ndarray,
    fine: np.ndarray,
    tolerance: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    pair_total = 0
    strict_changes = 0
    tolerance_changes = 0
    certified = 0
    certified_errors = 0
    transition_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []
    for input_index, input_id in enumerate(input_ids):
        bounds = np.abs(fine[input_index] - coarse[input_index])
        for left in range(len(candidate_ids)):
            for right in range(left + 1, len(candidate_ids)):
                pair_total += 1
                coarse_gap = float(coarse[input_index, right] - coarse[input_index, left])
                fine_gap = float(fine[input_index, right] - fine[input_index, left])
                coarse_strict = _label(coarse_gap)
                fine_strict = _label(fine_gap)
                coarse_tolerant = _label(coarse_gap, tolerance)
                fine_tolerant = _label(fine_gap, tolerance)
                strict_changed = coarse_strict != fine_strict
                tolerant_changed = coarse_tolerant != fine_tolerant
                strict_changes += int(strict_changed)
                tolerance_changes += int(tolerant_changed)
                pair_bound = float(bounds[left] + bounds[right])
                certificate = abs(coarse_gap) > pair_bound
                certified += int(certificate)
                certified_errors += int(certificate and strict_changed)
                if strict_changed or tolerant_changed:
                    transition_rows.append(
                        {
                            "population": population,
                            "cell_id": cell_id,
                            "input_id": input_id,
                            "candidate_i": candidate_ids[left],
                            "candidate_j": candidate_ids[right],
                            "coarse_gap": coarse_gap,
                            "fine_gap": fine_gap,
                            "coarse_strict_label": coarse_strict,
                            "fine_strict_label": fine_strict,
                            "coarse_tolerance_label": coarse_tolerant,
                            "fine_tolerance_label": fine_tolerant,
                            "pair_refinement_bound": pair_bound,
                            "pair_certificate_pass": certificate,
                        }
                    )
        coarse_best = _best(coarse[input_index], candidate_ids)
        fine_best = _best(fine[input_index], candidate_ids)
        if coarse_best != fine_best:
            top_rows.append(
                {
                    "population": population,
                    "cell_id": cell_id,
                    "input_id": input_id,
                    "coarse_best_candidate": candidate_ids[coarse_best],
                    "fine_best_candidate": candidate_ids[fine_best],
                    "coarse_best_loss": float(coarse[input_index, coarse_best]),
                    "fine_best_loss": float(fine[input_index, fine_best]),
                }
            )
    return (
        {
            "population": population,
            "cell_id": cell_id,
            "pair_total": pair_total,
            "strict_pair_sign_changes": strict_changes,
            "tolerance_label_transitions": tolerance_changes,
            "pair_interval_certificate_coverage": certified / pair_total,
            "pair_interval_certified_errors": certified_errors,
            "input_top1_total": len(input_ids),
            "input_top1_changes": len(top_rows),
        },
        transition_rows,
        top_rows,
    )


def _robust_regret_rows(
    route_rows: Sequence[Mapping[str, Any]],
    risks: Mapping[str, np.ndarray],
    candidate_ids: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for route in route_rows:
        cell = str(route["cell_id"])
        ids = tuple(str(value) for value in candidate_ids[cell])
        risk = np.asarray(risks[cell], dtype=np.float64)
        selected = ids.index(str(route["selected_checkpoint"]))
        order = sorted(range(8), key=lambda index: (float(risk[index]), ids[index]))
        best = order[0]
        span = max(float(risk[order[-1]] - risk[best]), 1.0e-12)
        trimmed_span = max(float(risk[order[-2]] - risk[best]), 1.0e-12)
        median_span = max(float(np.median(risk) - risk[best]), 1.0e-12)
        regret = float(risk[selected] - risk[best])
        rows.append(
            {
                "cell_id": cell,
                "audit_panel": route["audit_panel"],
                "audit_budget": int(route["audit_budget"]),
                "selector": route["selector"],
                "selected_checkpoint": route["selected_checkpoint"],
                "oracle_rank": order.index(selected) + 1,
                "absolute_regret": regret,
                "span_normalized_regret": regret / span,
                "trimmed_span_normalized_regret": regret / trimmed_span,
                "median_span_normalized_regret": regret / median_span,
                "worst_to_second_worst_ratio": float(risk[order[-1]])
                / max(float(risk[order[-2]]), 1.0e-12),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--failed-reveal", type=Path, required=True)
    parser.add_argument("--pretruth", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    if args.output_directory.exists():
        raise FileExistsError(args.output_directory)
    required_failure = (
        args.failed_reveal / "REVEAL_FAILURE.json",
        args.failed_reveal / "failure.json",
        args.failed_reveal / "truth_common_space.npz",
        args.failed_reveal / "truth_solver_telemetry.csv",
    )
    if any(not path.is_file() for path in required_failure):
        raise RuntimeError("failed reveal is incomplete")
    if any(
        (args.failed_reveal / name).exists()
        for name in ("result.json", "c1_adjudication.json", "c2_adjudication.json")
    ):
        raise RuntimeError("source is not a fail-closed pre-metric reveal")
    protocol = load_r085_protocol(args.protocol, repository_root=Path.cwd())
    failure = _read_json(args.failed_reveal / "failure.json")
    if failure.get("status") != "FAILED_PREMETRIC_TRUTH_OR_REPLAY_GATE":
        raise RuntimeError("unexpected formal failure status")
    input_manifest = _read_json(args.pretruth / "input_manifest.json")
    diagnostic = _read_json(args.pretruth / "resolved_diagnostic_config.json")
    truth = _truth_lookup(args.failed_reveal)
    instance_specs = specs_from_manifest(input_manifest, population="instancewise")
    deployment_specs = specs_from_manifest(input_manifest, population="deployment")
    tolerance = 1.0e-6

    instance_cells: dict[str, dict[str, Any]] = {}
    deployment_losses: dict[str, np.ndarray] = {}
    deployment_ids: dict[str, tuple[str, ...]] = {}
    deployment_strata: dict[str, tuple[str, ...]] = {}
    candidate_ids: dict[str, tuple[str, ...]] = {}
    refinement_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    top1_change_rows: list[dict[str, Any]] = []

    for oracle_path in sorted((args.failed_reveal / "oracle_predictions").glob("*.npz")):
        oracle = _load_prediction_archive(oracle_path)
        cell = str(oracle["cell_id"])
        pde = cell.split(":")[0]
        safe = cell.replace(":", "_")
        instance = _load_prediction_archive(
            args.pretruth / "instance_predictions" / f"{safe}.npz"
        )
        with np.load(
            args.pretruth / "instance_score_arrays" / f"{safe}.npz",
            allow_pickle=False,
        ) as score_archive:
            score_ids = tuple(str(value) for value in score_archive["input_ids"])
            score_candidates = tuple(
                str(value) for value in score_archive["candidate_ids"]
            )
            methods = tuple(str(value) for value in score_archive["methods"])
            scores = np.asarray(score_archive["scores"], dtype=np.float64)
        ids = tuple(str(value) for value in oracle["candidate_ids"])
        if (
            instance["candidate_ids"] != ids
            or score_candidates != ids
            or instance["input_ids"] != score_ids
        ):
            raise RuntimeError(f"candidate/input alignment changed: {cell}")
        candidate_ids[cell] = ids
        weights = task_weights(pde, diagnostic)
        for population, prediction, specs in (
            ("instancewise", instance, instance_specs[pde]),
            ("deployment", oracle, deployment_specs[pde]),
        ):
            input_ids = tuple(str(value) for value in prediction["input_ids"])
            coarse_truth = np.stack([truth[pde][value][0] for value in input_ids])
            fine_truth = np.stack([truth[pde][value][1] for value in input_ids])
            coarse_loss = squared_hilbert_losses(
                prediction["task_predictions"], coarse_truth, weights
            )
            fine_loss = squared_hilbert_losses(
                prediction["task_predictions"], fine_truth, weights
            )
            strata = tuple(spec.split for spec in specs)
            if population == "instancewise":
                instance_cells[cell] = {
                    "input_ids": input_ids,
                    "input_strata": strata,
                    "candidate_ids": ids,
                    "truth_losses": fine_loss,
                    "scores": {
                        method: scores[index]
                        for index, method in enumerate(methods)
                    },
                }
            else:
                deployment_losses[cell] = fine_loss
                deployment_ids[cell] = input_ids
                deployment_strata[cell] = strata
            for input_index, input_id in enumerate(input_ids):
                for candidate_index, candidate_id in enumerate(ids):
                    left = float(coarse_loss[input_index, candidate_index])
                    right = float(fine_loss[input_index, candidate_index])
                    difference = abs(right - left)
                    scale = max(1.0, abs(left), abs(right))
                    refinement_rows.append(
                        {
                            "population": population,
                            "cell_id": cell,
                            "pde": pde,
                            "architecture": cell.split(":")[1],
                            "replicate": cell.split(":")[2],
                            "input_id": input_id,
                            "input_stratum": strata[input_index],
                            "candidate_index": candidate_index,
                            "candidate_id": candidate_id,
                            "coarse_loss": left,
                            "fine_loss": right,
                            "absolute_refinement_difference": difference,
                            "loss_scale": scale,
                            "scaled_refinement_difference": difference / scale,
                            "frozen_absolute_gate": 1.0e-6,
                            "frozen_absolute_gate_violated": difference > 1.0e-6,
                        }
                    )
            decision, transitions, top_changes = _decision_audit(
                population=population,
                cell_id=cell,
                input_ids=input_ids,
                candidate_ids=ids,
                coarse=coarse_loss,
                fine=fine_loss,
                tolerance=tolerance,
            )
            decision_rows.append(decision)
            transition_rows.extend(transitions)
            top1_change_rows.extend(top_changes)

    aggregate_rows: list[dict[str, Any]] = []
    for cell in sorted(deployment_losses):
        fine = np.mean(deployment_losses[cell], axis=0)
        coarse_records = [
            row
            for row in refinement_rows
            if row["population"] == "deployment" and row["cell_id"] == cell
        ]
        coarse = np.empty((960, 8), dtype=np.float64)
        for row in coarse_records:
            input_index = deployment_ids[cell].index(str(row["input_id"]))
            coarse[input_index, int(row["candidate_index"])] = float(
                row["coarse_loss"]
            )
        coarse_mean = np.mean(coarse, axis=0)
        coarse_best = _best(coarse_mean, candidate_ids[cell])
        fine_best = _best(fine, candidate_ids[cell])
        aggregate_rows.append(
            {
                "cell_id": cell,
                "candidate_count": 8,
                "coarse_best_candidate": candidate_ids[cell][coarse_best],
                "fine_best_candidate": candidate_ids[cell][fine_best],
                "top1_changed": coarse_best != fine_best,
                "maximum_mean_loss_refinement_difference": float(
                    np.max(np.abs(fine - coarse_mean))
                ),
            }
        )

    c1 = build_instancewise_results(
        cells=instance_cells,
        pair_tolerance=tolerance,
        bootstrap_replicates=int(protocol["statistics"]["bootstrap_replicates"]),
        bootstrap_seed=int(protocol["statistics"]["bootstrap_seed"]),
    )
    c2 = build_library_selection_results(
        protocol=protocol,
        losses=deployment_losses,
        input_ids=deployment_ids,
        input_strata=deployment_strata,
        candidate_ids=candidate_ids,
        selections=_read_csv(args.pretruth / "selected_checkpoint_manifest.csv"),
        selector_scores=_read_csv(args.pretruth / "selector_scores.csv"),
        input_manifest=input_manifest,
    )
    c1_adjudication = _adjudicate_c1(protocol, c1)
    c2_adjudication = _adjudicate_c2(
        protocol, c2, deployment_losses, input_manifest, candidate_ids
    )

    violations = [
        row for row in refinement_rows if row["frozen_absolute_gate_violated"]
    ]
    violation_counts = Counter(
        (str(row["population"]), str(row["pde"])) for row in violations
    )
    summary = {
        "schema": "r085-postfailure-exploratory-summary-v1",
        "status": "POSTREVEAL_EXPLORATORY_COMPLETE",
        "evidence_class": EVIDENCE_CLASS,
        "formal_r085_disposition": "R085_CONFIRMATORY_FAILED_PREMETRIC_REFINEMENT_GATE",
        "formal_c1_verdict": "NOT_EVALUATED_INCONCLUSIVE",
        "formal_c2_verdict": "NOT_EVALUATED_INCONCLUSIVE",
        "formal_failure": failure,
        "candidate_loss_refinement_rows": len(refinement_rows),
        "frozen_absolute_gate_violations": len(violations),
        "violations_by_population_and_pde": {
            f"{population}:{pde}": count
            for (population, pde), count in sorted(violation_counts.items())
        },
        "maximum_absolute_refinement_difference": max(
            float(row["absolute_refinement_difference"])
            for row in refinement_rows
        ),
        "maximum_scaled_refinement_difference": max(
            float(row["scaled_refinement_difference"])
            for row in refinement_rows
        ),
        "selected_replay_maximum_difference": float(
            failure["maximum_selected_replay_difference"]
        ),
        "decision_stability": {
            "pair_total": sum(int(row["pair_total"]) for row in decision_rows),
            "strict_pair_sign_changes": sum(
                int(row["strict_pair_sign_changes"]) for row in decision_rows
            ),
            "tolerance_label_transitions": sum(
                int(row["tolerance_label_transitions"]) for row in decision_rows
            ),
            "input_top1_total": sum(
                int(row["input_top1_total"]) for row in decision_rows
            ),
            "input_top1_changes": sum(
                int(row["input_top1_changes"]) for row in decision_rows
            ),
            "deployment_mean_library_top1_total": len(aggregate_rows),
            "deployment_mean_library_top1_changes": sum(
                int(row["top1_changed"]) for row in aggregate_rows
            ),
        },
        "exploratory_frozen_threshold_c1_adjudication": c1_adjudication,
        "exploratory_frozen_threshold_c2_adjudication": c2_adjudication,
        "selector_or_metric_changed": False,
        "candidate_excluded_after_truth": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    args.output_directory.mkdir(parents=True)
    _write_json(args.output_directory / "summary.json", summary)
    _write_csv(args.output_directory / "candidate_loss_refinement.csv", refinement_rows)
    _write_csv(args.output_directory / "decision_stability_by_cell.csv", decision_rows)
    _write_csv(args.output_directory / "decision_transitions.csv", transition_rows)
    if top1_change_rows:
        _write_csv(args.output_directory / "top1_changes.csv", top1_change_rows)
    _write_csv(args.output_directory / "deployment_mean_top1_stability.csv", aggregate_rows)
    _write_csv(args.output_directory / "c1_pairwise_results.csv", c1["pair_rows"])
    _write_csv(args.output_directory / "c1_top1_results.csv", c1["top1_rows"])
    _write_csv(args.output_directory / "c1_cell_summary.csv", c1["summary_rows"])
    _write_csv(args.output_directory / "c1_bootstrap.csv", c1["bootstrap_rows"])
    _write_csv(args.output_directory / "c2_route_results.csv", c2["route_rows"])
    _write_csv(args.output_directory / "c2_ranking_results.csv", c2["ranking_rows"])
    _write_csv(args.output_directory / "c2_bootstrap.csv", c2["bootstrap_rows"])
    _write_csv(
        args.output_directory / "c2_robust_regret_sensitivity.csv",
        _robust_regret_rows(c2["route_rows"], c2["risks"], candidate_ids),
    )
    _write_json(args.output_directory / "c1_exploratory_adjudication.json", c1_adjudication)
    _write_json(args.output_directory / "c2_exploratory_adjudication.json", c2_adjudication)
    arrays: dict[str, np.ndarray] = {}
    index: dict[str, str] = {}
    for prefix, values in (("c1", c1["bootstrap_arrays"]), ("c2", c2["bootstrap_arrays"])):
        for position, (key, value) in enumerate(sorted(values.items())):
            name = f"{prefix}_{position:03d}"
            arrays[name] = np.asarray(value, dtype=np.float64)
            index[name] = str(key)
    _write_npz(args.output_directory / "bootstrap_replicates.npz", arrays)
    _write_json(
        args.output_directory / "bootstrap_replicate_index.json",
        {
            "bootstrap_replicates": int(protocol["statistics"]["bootstrap_replicates"]),
            "bootstrap_seed": int(protocol["statistics"]["bootstrap_seed"]),
            "arrays": index,
        },
    )
    report = [
        "# R085 post-failure exploratory audit",
        "",
        "This artifact does not retroactively pass the frozen R085 protocol.",
        "Formal C1/C2 verdicts remain NOT_EVALUATED / INCONCLUSIVE.",
        "",
        f"- Loss-refinement rows: `{len(refinement_rows)}`.",
        f"- Frozen absolute-gate violations: `{len(violations)}`.",
        f"- Maximum absolute discrepancy: `{summary['maximum_absolute_refinement_difference']:.12e}`.",
        f"- Maximum scaled discrepancy: `{summary['maximum_scaled_refinement_difference']:.12e}`.",
        f"- Strict pair-sign changes: `{summary['decision_stability']['strict_pair_sign_changes']}` / `{summary['decision_stability']['pair_total']}`.",
        f"- Tolerance transitions: `{summary['decision_stability']['tolerance_label_transitions']}`.",
        f"- Input top-1 changes: `{summary['decision_stability']['input_top1_changes']}` / `{summary['decision_stability']['input_top1_total']}`.",
        f"- Deployment-mean top-1 changes: `{summary['decision_stability']['deployment_mean_library_top1_changes']}` / `16`.",
        "",
        "Exploratory selector metrics use the frozen selectors, metrics, tolerances,",
        "budgets, and bootstrap rules, but were computed after the formal gate",
        "failed and must never be described as prospective confirmation.",
    ]
    with (args.output_directory / "REPORT.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report) + "\n")
    manifest = _manifest(
        args.output_directory,
        (
            args.failed_reveal / "REVEAL_FAILURE.json",
            args.failed_reveal / "failure.json",
            args.failed_reveal / "truth_common_space.npz",
            args.failed_reveal / "truth_solver_telemetry.csv",
            args.pretruth / "artifact_manifest.json",
            args.protocol,
        ),
    )
    print(
        json.dumps(
            {
                **summary,
                "artifact_directory": str(args.output_directory.resolve()),
                "artifact_manifest_sha256": file_sha256(
                    args.output_directory / "artifact_manifest.json"
                ),
                "artifact_aggregate_sha256": manifest["aggregate_sha256"],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
