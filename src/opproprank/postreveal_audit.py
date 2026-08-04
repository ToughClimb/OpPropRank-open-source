"""Post-reveal fairness baselines for the frozen R081 candidate libraries.

This module never changes the prospective selector.  It evaluates definitions
that were frozen in ``configs/r083_postreveal_fairness_cost_protocol.yaml``
against already materialized task coordinates and numerical-reference losses.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False, default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _sign(value: float, tolerance: float) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _load_protocol(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema") != "r083-postreveal-fairness-cost-audit-v1"
        or value.get("status") != "FROZEN_BEFORE_NEW_BASELINE_EXECUTION"
    ):
        raise ValueError("R083 post-reveal audit protocol identity changed")
    for record in value["frozen_sources"].values():
        source = Path(str(record["path"]))
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(source)
        if _sha256(source) != str(record["sha256"]):
            raise RuntimeError(f"frozen source hash mismatch: {source}")
    return value


def _load_truth_and_auxiliary(
    protocol: Mapping[str, Any],
    id_scores_path: Path,
) -> tuple[
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], float],
    dict[tuple[str, str], float],
]:
    source = Path(protocol["frozen_sources"]["candidate_truth_losses"]["path"])
    truth: dict[tuple[str, str, str], float] = {}
    raw: dict[tuple[str, str, str], float] = {}
    for row in _read_csv(source):
        if row["scenario"] != "checkpoint_reinference" or row["endpoint"] != "H":
            continue
        key = (row["cell_id"], row["input_id"], row["candidate_id"])
        truth[key] = float(row["fine_oracle_loss"])
        raw[key] = float(row["raw_residual_score_H"])
    if len(truth) != 8 * 240 * 8 or len(raw) != len(truth):
        raise RuntimeError("candidate truth population changed")
    id_scores = {
        (row["cell_id"], row["candidate_id"]): float(row["id_validation_relative_l2"])
        for row in _read_csv(id_scores_path)
    }
    if len(id_scores) != 64:
        raise RuntimeError("ID score population changed")
    return truth, raw, id_scores


def _load_bundles(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for key in ("burgers_task_coordinates", "reaction_diffusion_task_coordinates"):
        path = Path(protocol["frozen_sources"][key]["path"])
        with np.load(path, allow_pickle=False) as archive:
            for index in range(archive["scenario"].shape[0]):
                if str(archive["scenario"][index]) != "checkpoint_reinference":
                    continue
                result.append({
                    "pde": str(archive["pde"][index]) if "pde" in archive else str(archive["cell_id"][index]).split(":")[0],
                    "cell_id": str(archive["cell_id"][index]),
                    "input_id": str(archive["input_id"][index]),
                    "input_stratum": str(archive["input_stratum"][index]),
                    "candidate_ids": tuple(str(value) for value in archive["candidate_ids"][index]),
                    "q_h": np.asarray(archive["diagnostic_task_estimate_h"][index], dtype=np.float64),
                    "q_H": np.asarray(archive["diagnostic_task_estimate_H"][index], dtype=np.float64),
                    "y_h": np.asarray(archive["candidate_task_outputs_h"][index], dtype=np.float64),
                    "y_H": np.asarray(archive["candidate_task_outputs_H"][index], dtype=np.float64),
                    "weights": np.asarray(archive["quadrature_weights"][index], dtype=np.float64),
                })
    result.sort(key=lambda row: (row["cell_id"], row["input_id"]))
    if len(result) != 8 * 240:
        raise RuntimeError(f"expected 1920 bundles, got {len(result)}")
    return result


def _squared_distances(points: np.ndarray, reference: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sum(weights[None, :] * (points - reference[None, :]) ** 2, axis=1)


def _method_scores(bundle: Mapping[str, Any]) -> dict[str, np.ndarray]:
    y = np.asarray(bundle["y_H"], dtype=np.float64)
    q = np.asarray(bundle["q_H"], dtype=np.float64)
    weights = np.asarray(bundle["weights"], dtype=np.float64)
    mean = np.mean(y, axis=0)
    pair_d2 = np.sum(
        weights[None, None, :] * (y[:, None, :] - y[None, :, :]) ** 2,
        axis=2,
    )
    return {
        "propagated_physics": _squared_distances(y, q, weights),
        "ensemble_mean_centrality": _squared_distances(y, mean, weights),
        "geometric_medoid_l2": np.mean(np.sqrt(np.maximum(pair_d2, 0.0)), axis=1),
        "squared_pairwise_medoid": np.mean(pair_d2, axis=1),
        "reversed_physics_correction": _squared_distances(y, 2.0 * mean - q, weights),
    }


def _bootstrap_ratio(
    records: Sequence[Mapping[str, Any]],
    *,
    numerator: str,
    denominator: str,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    clusters: dict[tuple[str, str], list[float | str]] = {}
    for row in records:
        key = (str(row["pde"]), str(row["input_id"]))
        if key not in clusters:
            clusters[key] = [0.0, 0.0, str(row["input_stratum"])]
        clusters[key][0] = float(clusters[key][0]) + float(row[numerator])
        clusters[key][1] = float(clusters[key][1]) + float(row[denominator])
    values = list(clusters.items())
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, ((pde, _), value) in enumerate(values):
        strata[(pde, str(value[2]))].append(index)
    numeric = np.asarray([[float(value[0]), float(value[1])] for _, value in values])
    rng = np.random.default_rng(seed)
    numerators = np.zeros(replicates, dtype=np.float64)
    denominators = np.zeros(replicates, dtype=np.float64)
    for indices in strata.values():
        block = numeric[np.asarray(indices, dtype=np.int64)]
        sampled = rng.integers(0, block.shape[0], size=(replicates, block.shape[0]))
        numerators += np.sum(block[sampled, 0], axis=1)
        denominators += np.sum(block[sampled, 1], axis=1)
    ratios = numerators / denominators
    return float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def _build_records(
    bundles: Sequence[Mapping[str, Any]],
    truth: Mapping[tuple[str, str, str], float],
    raw: Mapping[tuple[str, str, str], float],
    id_scores: Mapping[tuple[str, str], float],
    protocol: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    truth_tie = float(protocol["metric"]["truth_pair_tie"])
    baseline_tie = float(protocol["metric"]["baseline_score_tie"])
    pair_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    for bundle in bundles:
        cell_id = str(bundle["cell_id"])
        pde, architecture, ensemble = cell_id.split(":")
        input_id = str(bundle["input_id"])
        candidate_ids = tuple(bundle["candidate_ids"])
        truth_values = np.asarray([truth[(cell_id, input_id, candidate)] for candidate in candidate_ids])
        method_scores = _method_scores(bundle)
        method_scores["raw_residual"] = np.asarray([raw[(cell_id, input_id, candidate)] for candidate in candidate_ids])
        method_scores["id_validation"] = np.asarray([id_scores[(cell_id, candidate)] for candidate in candidate_ids])

        central = method_scores["ensemble_mean_centrality"]
        squared_medoid = method_scores.pop("squared_pairwise_medoid")
        centered = squared_medoid - central
        identity_rows.append({
            "cell_id": cell_id, "input_id": input_id,
            "constant_offset_range": float(np.max(centered) - np.min(centered)),
            "maximum_pair_gap_difference": float(np.max(np.abs((squared_medoid[:, None] - squared_medoid[None, :]) - (central[:, None] - central[None, :])))),
        })

        q_h = np.asarray(bundle["q_h"], dtype=np.float64)
        q_H = np.asarray(bundle["q_H"], dtype=np.float64)
        y_h = np.asarray(bundle["y_h"], dtype=np.float64)
        y_H = np.asarray(bundle["y_H"], dtype=np.float64)
        weights = np.asarray(bundle["weights"], dtype=np.float64)
        prop_h = _squared_distances(y_h, q_h, weights)
        prop_H = method_scores["propagated_physics"]

        for method, scores in method_scores.items():
            order = sorted(range(len(candidate_ids)), key=lambda index: (float(scores[index]), candidate_ids[index]))
            selected = order[0]
            best = float(np.min(truth_values))
            top_rows.append({
                "pde": pde, "architecture": architecture, "ensemble": ensemble,
                "cell_id": cell_id, "input_id": input_id,
                "input_stratum": bundle["input_stratum"], "method": method,
                "selected_candidate": candidate_ids[selected],
                "truth_best_candidate": candidate_ids[int(np.argmin(truth_values))],
                "top1_correct": int(float(truth_values[selected]) <= best + truth_tie),
                "top1_denominator": 1,
                "exact_top1_correct": int(selected == int(np.argmin(truth_values))),
                "regret": float(truth_values[selected] - best),
            })

        for left in range(len(candidate_ids)):
            for right in range(left + 1, len(candidate_ids)):
                truth_gap = float(truth_values[right] - truth_values[left])
                truth_label = _sign(truth_gap, truth_tie)
                pair_methods = dict(method_scores)
                remaining = [index for index in range(len(candidate_ids)) if index not in (left, right)]
                heldout_center = np.mean(np.asarray(bundle["y_H"])[remaining], axis=0)
                heldout_two = _squared_distances(
                    np.asarray(bundle["y_H"])[[left, right]], heldout_center,
                    np.asarray(bundle["weights"]),
                )
                pair_methods["leave_pair_out_center"] = np.asarray([heldout_two[0], heldout_two[1]])
                for method, scores in pair_methods.items():
                    if method == "leave_pair_out_center":
                        gap = float(scores[1] - scores[0])
                    else:
                        gap = float(scores[right] - scores[left])
                    if method == "propagated_physics":
                        gap_h = float(prop_h[right] - prop_h[left])
                        gap_H = float(prop_H[right] - prop_H[left])
                        predicted_tolerance = 1.0e-10 + 1.0e-8 * max(1.0, abs(gap_h), abs(gap_H))
                    else:
                        predicted_tolerance = baseline_tie
                    predicted_label = _sign(gap, predicted_tolerance)
                    if truth_label == 0:
                        credit = 0.0
                        denominator = 0
                    else:
                        credit = 0.5 if predicted_label == 0 else float(predicted_label == _sign(truth_gap, 0.0))
                        denominator = 1
                    pair_rows.append({
                        "pde": pde, "architecture": architecture, "ensemble": ensemble,
                        "cell_id": cell_id, "input_id": input_id,
                        "input_stratum": bundle["input_stratum"], "method": method,
                        "candidate_i": candidate_ids[left], "candidate_j": candidate_ids[right],
                        "truth_gap": truth_gap, "truth_label": truth_label,
                        "score_gap": gap, "predicted_label": predicted_label,
                        "predicted_tolerance": predicted_tolerance,
                        "pair_correct_credit": credit, "pair_denominator": denominator,
                        "tolerant_correct": int(predicted_label == truth_label), "tolerant_denominator": 1,
                    })
    return pair_rows, top_rows, identity_rows


def _summaries(
    pair_rows: Sequence[Mapping[str, Any]],
    top_rows: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    methods = sorted({str(row["method"]) for row in pair_rows})
    cell_ids = sorted({str(row["cell_id"]) for row in pair_rows})
    replicates = int(protocol["statistics"]["bootstrap"]["replicates"])
    base_seed = int(protocol["statistics"]["bootstrap"]["seed"])
    results: list[dict[str, Any]] = []
    for method_index, method in enumerate(methods):
        for cell_id in cell_ids + ["pooled"]:
            pairs = [row for row in pair_rows if row["method"] == method and (cell_id == "pooled" or row["cell_id"] == cell_id)]
            tops = [row for row in top_rows if row["method"] == method and (cell_id == "pooled" or row["cell_id"] == cell_id)]
            pair_num = sum(float(row["pair_correct_credit"]) for row in pairs)
            pair_den = sum(int(row["pair_denominator"]) for row in pairs)
            tolerant_num = sum(int(row["tolerant_correct"]) for row in pairs)
            pair_ci = _bootstrap_ratio(
                pairs, numerator="pair_correct_credit", denominator="pair_denominator",
                replicates=replicates, seed=base_seed + 1000 * method_index + len(results),
            )
            if tops:
                top_num = sum(int(row["top1_correct"]) for row in tops)
                top_den = len(tops)
                top_ci = _bootstrap_ratio(
                    tops, numerator="top1_correct", denominator="top1_denominator",
                    replicates=replicates, seed=base_seed + 50000 + 1000 * method_index + len(results),
                )
                regrets = np.asarray([float(row["regret"]) for row in tops], dtype=np.float64)
            else:
                top_num = top_den = 0
                top_ci = (math.nan, math.nan)
                regrets = np.asarray([], dtype=np.float64)
            if cell_id == "pooled":
                pde = architecture = ensemble = "all"
            else:
                pde, architecture, ensemble = cell_id.split(":")
            results.append({
                "cell_id": cell_id, "pde": pde, "architecture": architecture,
                "ensemble": ensemble, "method": method,
                "pair_correct": pair_num, "pair_total": pair_den,
                "pair_accuracy": pair_num / pair_den,
                "pair_ci_low": pair_ci[0], "pair_ci_high": pair_ci[1],
                "tolerant_pair_correct": tolerant_num, "all_pair_total": len(pairs),
                "tolerant_pair_accuracy": tolerant_num / len(pairs),
                "top1_correct": top_num, "top1_total": top_den,
                "top1_accuracy": "" if not tops else top_num / top_den,
                "top1_ci_low": "" if not tops else top_ci[0],
                "top1_ci_high": "" if not tops else top_ci[1],
                "regret_mean": "" if not tops else float(np.mean(regrets)),
                "regret_median": "" if not tops else float(np.median(regrets)),
                "regret_p95": "" if not tops else float(np.quantile(regrets, 0.95)),
                "regret_max": "" if not tops else float(np.max(regrets)),
                "evidence_class": "POSTREVEAL_EXPLORATORY_AUDIT",
            })
    return results


def _manifest(output: Path, protocol_path: Path, protocol: Mapping[str, Any]) -> None:
    records = []
    for path in sorted(value for value in output.iterdir() if value.is_file() and value.name != "artifact_manifest.json"):
        records.append({"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)})
    payload = {
        "schema": "r083-postreveal-baseline-artifact-manifest-v1",
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": _sha256(protocol_path),
        "protocol_canonical_sha256": _canonical_sha256(protocol),
        "files": records,
        "aggregate_sha256": _canonical_sha256(records),
    }
    (output / "artifact_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_postreveal_baselines(
    *,
    protocol_path: Path,
    output_directory: Path,
    id_scores_path: Path,
) -> dict[str, Any]:
    if output_directory.exists():
        raise FileExistsError(output_directory)
    protocol = _load_protocol(protocol_path)
    truth, raw, id_scores = _load_truth_and_auxiliary(protocol, id_scores_path)
    bundles = _load_bundles(protocol)
    output_directory.mkdir(parents=True)
    pair_rows, top_rows, identity_rows = _build_records(bundles, truth, raw, id_scores, protocol)
    summaries = _summaries(pair_rows, top_rows, protocol)
    _write_csv(output_directory / "baseline_pairwise.csv", pair_rows, list(pair_rows[0]))
    _write_csv(output_directory / "baseline_top1.csv", top_rows, list(top_rows[0]))
    _write_csv(output_directory / "baseline_summary.csv", summaries, list(summaries[0]))
    _write_csv(output_directory / "squared_medoid_identity.csv", identity_rows, list(identity_rows[0]))
    pooled = {row["method"]: row for row in summaries if row["cell_id"] == "pooled"}
    summary = {
        "schema": "r083-postreveal-baseline-summary-v1",
        "status": "COMPLETE_POSTREVEAL_EXPLORATORY_AUDIT",
        "protocol_sha256": _sha256(protocol_path),
        "bundle_count": len(bundles),
        "candidate_count": 64,
        "pair_record_count": len(pair_rows),
        "top1_record_count": len(top_rows),
        "maximum_squared_medoid_gap_identity_error": max(float(row["maximum_pair_gap_difference"]) for row in identity_rows),
        "pooled": pooled,
    }
    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_lines = [
        "# R083 post-reveal fair-baseline audit",
        "",
        "These baselines were frozen and executed after R081 truth reveal. They do not modify or strengthen the prospective protocol class.",
        "",
        "| method | pair accuracy | tolerant pair accuracy | top-1 | mean regret |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in sorted(pooled):
        row = pooled[method]
        top1_text = (
            "N/A"
            if row["top1_accuracy"] == ""
            else f"{100*float(row['top1_accuracy']):.4f}%"
        )
        regret_text = (
            "N/A"
            if row["regret_mean"] == ""
            else f"{float(row['regret_mean']):.8g}"
        )
        report_lines.append(
            f"| {method} | {100*float(row['pair_accuracy']):.4f}% | {100*float(row['tolerant_pair_accuracy']):.4f}% | "
            f"{top1_text} | {regret_text} |"
        )
    report_lines.extend([
        "",
        "The leave-pair-out center is pairwise-only. The squared pairwise-medoid score is algebraically the ensemble-mean centrality score plus a candidate-independent constant and is therefore not double-counted as a distinct baseline.",
        "",
    ])
    (output_directory / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    _manifest(output_directory, protocol_path, protocol)
    return summary


__all__ = ["run_postreveal_baselines"]
