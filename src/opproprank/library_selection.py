"""Prospective one-audit/many-deployments experiment (R084).

The module exposes deliberately separate phases:

``power``
    Post-reveal exploratory analysis of R081, used only to freeze R084 gates.
``pretruth``
    Materialize fresh audit/deployment descriptors, run physics only on audit
    inputs, and freeze all selector choices.
``deployment``
    Run only checkpoints named by the frozen route manifest; no physics or
    truth routine is reachable from the deployment-only module.
``freeze``
    Bind protocol, selections, and selected-only deployment artifacts.
``reveal``
    After a separately committed authorization, solve deployment truth,
    evaluate all candidates for oracle analysis, and adjudicate frozen gates.

The inferential population is the new input generator conditional on the eight
frozen R062 checkpoint libraries.  Audit panels and shared deployment inputs
are clustered explicitly; candidate pairs are never treated as independent.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kendalltau, spearmanr
import torch
import yaml

from .burgers import PeriodicFourierGrid, TimeGrid
from .data import BurgersInputSpec, load_burgers_protocol
from .fresh_pretruth_pipeline import _infer_cell
from .fresh_protocol import (
    EXPECTED_STRATA,
    _semantic_burgers_sha256,
)
from .fresh_truth_reveal import (
    _run_parallel_truth,
)
from .library_selection_deployment import (
    canonical_sha256,
    candidate_manifest,
    common_features,
    configure_deterministic_inference,
    file_sha256,
    infer_allowlisted_candidates,
    specs_from_manifest,
)
from .postreveal_audit import (
    _load_bundles as load_r081_bundles,
    _load_protocol as load_r083_protocol,
    _load_truth_and_auxiliary as load_r081_truth_and_auxiliary,
    _method_scores as r081_method_scores,
)
from .postreveal_physics_audit import (
    _score as physics_score,
    _task_output,
    _timed_solve,
    _weights as physics_weights,
)
from .reaction_diffusion import (
    DirichletGrid2D,
    reaction_diffusion_residual_scores,
)
from .reaction_diffusion_data import (
    load_reaction_diffusion_protocol,
    semantic_descriptor_sha256 as reaction_semantic_sha256,
)
from .selectors import full_residual_scores


FloatArray = NDArray[np.float64]
PROTOCOL_SCHEMA = "r084-library-selection-protocol-v1"
POWER_SCHEMA = "r084-r081-exploratory-power-v1"
INPUT_SCHEMA = "r084-library-selection-input-manifest-v1"
PRETRUTH_SCHEMA = "r084-library-selection-pretruth-v1"
DEPLOYMENT_SCHEMA = "r084-selected-only-deployment-v1"
FREEZE_SCHEMA = "r084-library-selection-final-freeze-v1"
AUTHORIZATION_SCHEMA = "r084-library-selection-reveal-authorization-v1"
REVEAL_SCHEMA = "r084-library-selection-reveal-v1"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_json(path: Path, value: Any) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if not rows and fieldnames is None:
        raise ValueError(f"empty CSV needs explicit fields: {path}")
    fields = list(fieldnames or rows[0].keys())
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _git_state(repository_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tracked = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {
        "commit": commit,
        "short_commit": commit[:12],
        "tracked_dirty": bool(tracked),
        "tracked_status": tracked,
        "untracked_artifacts_excluded_from_cleanliness_gate": True,
    }


def _verify_paths_committed_at_head(
    repository_root: Path, paths: Sequence[Path]
) -> None:
    """Verify that every experiment-defining file is tracked at exact HEAD bytes."""

    for path in paths:
        resolved = path.resolve(strict=True)
        try:
            relative = resolved.relative_to(repository_root).as_posix()
        except ValueError as error:
            raise RuntimeError(f"R084 source escapes repository: {resolved}") from error
        committed = subprocess.run(
            ["git", "show", f"HEAD:{relative}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if committed.returncode != 0 or committed.stdout != resolved.read_bytes():
            raise RuntimeError(
                f"R084 experiment-defining file is not committed at HEAD: {relative}"
            )


def _verify_committed_reveal_authorization(
    repository_root: Path,
    authorization_path: Path,
    freeze_git_commit: str,
) -> None:
    """Require one clean, authorization-only commit after the frozen code.

    Embedding the authorization commit's own SHA in the authorization file
    would be circular.  Instead, the file binds the pretruth freeze commit and
    this check verifies that (i) the file bytes are exactly those committed at
    ``HEAD`` and (ii) it is the only tracked path changed since that freeze.
    """

    relative = authorization_path.relative_to(repository_root).as_posix()
    committed = subprocess.run(
        ["git", "show", f"HEAD:{relative}"],
        cwd=repository_root,
        check=True,
        capture_output=True,
    ).stdout
    if committed != authorization_path.read_bytes():
        raise RuntimeError("R084 authorization bytes are not committed at HEAD")
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", freeze_git_commit, "HEAD"],
        cwd=repository_root,
        check=False,
    )
    if ancestry.returncode != 0:
        raise RuntimeError("R084 freeze commit is not an ancestor of authorization")
    changed = subprocess.run(
        ["git", "diff", "--name-only", f"{freeze_git_commit}..HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if changed != [relative]:
        raise RuntimeError(
            "R084 authorization commit must change only the authorization file"
        )


def _artifact_manifest(
    output: Path,
    *,
    schema: str,
    exclude: Sequence[str] = ("artifact_manifest.json",),
) -> dict[str, Any]:
    excluded = set(exclude)
    records = [
        {
            "path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.relative_to(output).as_posix() not in excluded
    ]
    value = {
        "schema": schema,
        "files": records,
        "aggregate_sha256": canonical_sha256(records),
    }
    _write_json(output / "artifact_manifest.json", value)
    return value


def _verify_artifact(directory: Path) -> dict[str, Any]:
    manifest_path = directory / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("files")
    if not isinstance(records, list):
        raise RuntimeError("artifact manifest records missing")
    if manifest.get("aggregate_sha256") != canonical_sha256(records):
        raise RuntimeError("artifact aggregate hash mismatch")
    declared = {str(record["path"]) for record in records}
    actual = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if actual != declared:
        raise RuntimeError("artifact file set changed")
    for record in records:
        path = directory / str(record["path"])
        if path.stat().st_size != int(record["bytes"]):
            raise RuntimeError(f"artifact byte count changed: {path}")
        if file_sha256(path) != str(record["sha256"]):
            raise RuntimeError(f"artifact digest changed: {path}")
    return manifest


def load_protocol(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("R084 protocol must be a mapping")
    if (
        value.get("schema") != PROTOCOL_SCHEMA
        or value.get("status") != "PRETRUTH_PROTOCOL_FROZEN"
        or value.get("run", {}).get("name") != "R084_LIBRARY_SELECTION"
    ):
        raise ValueError("R084 protocol identity changed")
    if list(value["audit"]["budgets"]) != [3, 6, 12, 24]:
        raise ValueError("R084 audit budgets changed")
    if int(value["audit"]["panels_per_pde"]) != 8:
        raise ValueError("R084 panel count changed")
    if int(value["deployment"]["inputs_per_stratum"]) != 80:
        raise ValueError("R084 deployment population changed")
    candidate_root = Path(str(value["sources"]["candidate_artifact_directory"]))
    candidate_manifest_path = candidate_root / "artifact_manifest.json"
    if (
        not candidate_manifest_path.is_file()
        or file_sha256(candidate_manifest_path)
        != str(value["sources"]["candidate_artifact_manifest_sha256"])
    ):
        raise RuntimeError("frozen candidate library binding changed")
    candidate_artifact = _verify_artifact(candidate_root.resolve(strict=True))
    if (
        candidate_artifact.get("aggregate_sha256")
        != str(value["sources"]["candidate_artifact_aggregate_sha256"])
        or len(candidate_artifact.get("files", ()))
        != int(value["sources"]["candidate_artifact_file_count"])
    ):
        raise RuntimeError("frozen candidate library payload changed")
    power_path = Path(str(value["power_analysis"]["artifact_path"]))
    if (
        not power_path.is_file()
        or file_sha256(power_path)
        != str(value["power_analysis"]["artifact_sha256"])
    ):
        raise RuntimeError("R081 exploratory power binding changed")
    return value


def run_r081_power_analysis(
    *,
    r083_protocol_path: Path,
    id_scores_path: Path,
    output_directory: Path,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    """Explore audit sample size on already revealed R081 only."""

    if output_directory.exists():
        raise FileExistsError(output_directory)
    output_directory.mkdir(parents=True)
    protocol = load_r083_protocol(r083_protocol_path)
    truth, raw, id_scores = load_r081_truth_and_auxiliary(
        protocol, id_scores_path
    )
    bundles = load_r081_bundles(protocol)
    by_cell: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for bundle in bundles:
        scores = r081_method_scores(bundle)
        ids = tuple(str(value) for value in bundle["candidate_ids"])
        cell_id = str(bundle["cell_id"])
        input_id = str(bundle["input_id"])
        scores["raw_residual"] = np.asarray(
            [raw[(cell_id, input_id, candidate)] for candidate in ids]
        )
        scores["id_validation"] = np.asarray(
            [id_scores[(cell_id, candidate)] for candidate in ids]
        )
        by_cell[cell_id][input_id] = {
            "stratum": str(bundle["input_stratum"]),
            "candidate_ids": ids,
            "scores": scores,
            "truth": np.asarray(
                [truth[(cell_id, input_id, candidate)] for candidate in ids],
                dtype=np.float64,
            ),
        }
    methods = (
        "propagated_physics",
        "raw_residual",
        "id_validation",
        "ensemble_mean_centrality",
        "geometric_medoid_l2",
        "reversed_physics_correction",
    )
    budgets = (3, 6, 12, 24)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for cell_id, records in sorted(by_cell.items()):
            grouped: dict[str, list[str]] = defaultdict(list)
            for input_id, record in records.items():
                grouped[str(record["stratum"])].append(input_id)
            orders = {
                stratum: rng.permutation(sorted(values)).tolist()
                for stratum, values in grouped.items()
            }
            for budget in budgets:
                per_stratum = budget // 3
                audit_ids = [
                    input_id
                    for stratum in sorted(orders)
                    for input_id in orders[stratum][:per_stratum]
                ]
                audit_set = set(audit_ids)
                deployment_ids = [
                    input_id for input_id in records if input_id not in audit_set
                ]
                candidate_ids = records[audit_ids[0]]["candidate_ids"]
                deployment_risk = np.mean(
                    np.stack(
                        [records[input_id]["truth"] for input_id in deployment_ids]
                    ),
                    axis=0,
                )
                best_index = int(np.argmin(deployment_risk))
                order = np.argsort(deployment_risk, kind="stable")
                best = float(deployment_risk[best_index])
                worst = float(np.max(deployment_risk))
                denominator = max(worst - best, 1.0e-15)
                for method in methods:
                    aggregate = np.mean(
                        np.stack(
                            [records[input_id]["scores"][method] for input_id in audit_ids]
                        ),
                        axis=0,
                    )
                    selected = min(
                        range(8),
                        key=lambda index: (
                            float(aggregate[index]),
                            candidate_ids[index],
                        ),
                    )
                    rows.append(
                        {
                            "repeat": repeat,
                            "budget": budget,
                            "cell_id": cell_id,
                            "method": method,
                            "normalized_regret": float(
                                (deployment_risk[selected] - best) / denominator
                            ),
                            "exact_oracle_best": int(selected == best_index),
                            "tolerant_oracle_best": int(
                                deployment_risk[selected] <= best + 1.0e-6
                            ),
                            "oracle_top2": int(selected in set(order[:2].tolist())),
                        }
                    )
    summaries: list[dict[str, Any]] = []
    for budget in budgets:
        for method in methods:
            selected = [
                row
                for row in rows
                if row["budget"] == budget and row["method"] == method
            ]
            nreg = np.asarray(
                [row["normalized_regret"] for row in selected], dtype=np.float64
            )
            summaries.append(
                {
                    "budget": budget,
                    "method": method,
                    "selection_count": len(selected),
                    "mean_normalized_regret": float(np.mean(nreg)),
                    "p95_normalized_regret": float(np.quantile(nreg, 0.95)),
                    "exact_oracle_best_rate": float(
                        np.mean([row["exact_oracle_best"] for row in selected])
                    ),
                    "tolerant_oracle_best_rate": float(
                        np.mean([row["tolerant_oracle_best"] for row in selected])
                    ),
                    "oracle_top2_rate": float(
                        np.mean([row["oracle_top2"] for row in selected])
                    ),
                }
            )
    _write_csv(output_directory / "power_trials.csv", rows)
    _write_csv(output_directory / "power_summary.csv", summaries)
    summary = {
        "schema": POWER_SCHEMA,
        "status": "POSTREVEAL_EXPLORATORY_ONLY",
        "created_at_utc": _utc_now(),
        "repeats": repeats,
        "seed": seed,
        "source_protocol_path": str(r083_protocol_path.resolve(strict=True)),
        "source_protocol_sha256": file_sha256(r083_protocol_path),
        "id_scores_path": str(id_scores_path.resolve(strict=True)),
        "id_scores_sha256": file_sha256(id_scores_path),
        "r084_truth_accessed": False,
        "result_rows": summaries,
        "gate_design_note": (
            "R081 truth informed the frozen R084 thresholds; it is not R084 "
            "confirmatory evidence."
        ),
    }
    _write_json(output_directory / "summary.json", summary)
    _artifact_manifest(
        output_directory,
        schema="r084-r081-exploratory-power-manifest-v1",
    )
    return summary


def _semantic_hash(pde: str, descriptor: Mapping[str, Any]) -> str:
    return (
        _semantic_burgers_sha256(descriptor)
        if pde == "burgers"
        else reaction_semantic_sha256(descriptor)
    )


def _load_population_specs(
    repository_root: Path,
    protocol: Mapping[str, Any],
    *,
    population: str,
) -> dict[str, tuple[Any, ...]]:
    result: dict[str, tuple[Any, ...]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        relative = str(protocol["inputs"][population][pde]["config_path"])
        path = (repository_root / relative).resolve(strict=True)
        declared_sha = str(protocol["inputs"][population][pde]["config_sha256"])
        if file_sha256(path) != declared_sha:
            raise RuntimeError(f"{population} {pde} config hash changed")
        manifest = (
            load_burgers_protocol(path)
            if pde == "burgers"
            else load_reaction_diffusion_protocol(path)
        )
        selected = tuple(
            sample
            for stratum in EXPECTED_STRATA
            for sample in manifest.split(stratum)
        )
        expected = (
            int(protocol["audit"]["inputs_per_stratum"])
            if population == "audit"
            else int(protocol["deployment"]["inputs_per_stratum"])
        )
        if len(selected) != 3 * expected:
            raise RuntimeError(f"{population} {pde} input count changed")
        if any(
            len(manifest.split(stratum)) != expected
            for stratum in EXPECTED_STRATA
        ):
            raise RuntimeError(f"{population} {pde} stratum balance changed")
        result[pde] = selected
    return result


def _prior_semantic_registry(
    repository_root: Path,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    registry = {"burgers": set(), "reaction_diffusion": set()}
    sources: list[dict[str, Any]] = []
    for pde in ("burgers", "reaction_diffusion"):
        path = (
            repository_root
            / str(protocol["sources"]["candidate_data_configs"][pde])
        ).resolve(strict=True)
        manifest = (
            load_burgers_protocol(path)
            if pde == "burgers"
            else load_reaction_diffusion_protocol(path)
        )
        hashes = {
            _semantic_hash(pde, sample.to_dict()) for sample in manifest.samples
        }
        registry[pde].update(hashes)
        sources.append(
            {
                "kind": "candidate_train_id_source_config",
                "pde": pde,
                "path": str(path),
                "sha256": file_sha256(path),
                "semantic_descriptor_count": len(hashes),
            }
        )
    roots = [
        repository_root,
        Path(str(protocol["sources"]["historical_artifact_root"])),
    ]
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("input_manifest.json")):
            resolved = path.resolve()
            if resolved in seen or path.is_symlink():
                continue
            seen.add(resolved)
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"historical input manifest is unreadable: {path}"
                ) from error
            found = {"burgers": set(), "reaction_diffusion": set()}
            populations = value.get("populations")
            if isinstance(populations, Mapping):
                payloads = [
                    population.get("pdes", {})
                    for population in populations.values()
                    if isinstance(population, Mapping)
                ]
            elif isinstance(value.get("pdes"), Mapping):
                payloads = [value.get("pdes", {})]
            elif isinstance(value.get("records"), Sequence):
                payloads = []
                for record in value["records"]:
                    if not isinstance(record, Mapping) or not isinstance(
                        record.get("descriptor"), Mapping
                    ):
                        raise RuntimeError(
                            f"historical record manifest is malformed: {path}"
                        )
                    descriptor = record["descriptor"]
                    if "viscosity" in descriptor:
                        pde = "burgers"
                    elif "coefficient_modes" in descriptor:
                        pde = "reaction_diffusion"
                    else:
                        raise RuntimeError(
                            f"historical descriptor PDE is unknown: {path}"
                        )
                    digest = str(
                        record.get("semantic_sha256")
                        or _semantic_hash(pde, descriptor)
                    )
                    if digest != _semantic_hash(pde, descriptor):
                        raise RuntimeError(
                            f"historical semantic digest changed: {path}"
                        )
                    found[pde].add(digest)
            else:
                raise RuntimeError(
                    f"historical input manifest schema is unsupported: {path}"
                )
            for payload in payloads:
                if not isinstance(payload, Mapping):
                    continue
                for pde in found:
                    records = payload.get(pde, ())
                    if not isinstance(records, Sequence):
                        continue
                    for record in records:
                        if not isinstance(record, Mapping):
                            continue
                        digest = record.get("semantic_sha256")
                        if digest is None and isinstance(
                            record.get("descriptor"), Mapping
                        ):
                            digest = _semantic_hash(pde, record["descriptor"])
                        if digest is not None:
                            found[pde].add(str(digest))
            if not any(found.values()):
                continue
            for pde in found:
                registry[pde].update(found[pde])
            sources.append(
                {
                    "kind": "historical_input_manifest",
                    "path": str(resolved),
                    "sha256": file_sha256(path),
                    "burgers_semantic_count": len(found["burgers"]),
                    "reaction_diffusion_semantic_count": len(
                        found["reaction_diffusion"]
                    ),
                    "parsed_fail_closed": True,
                }
            )
        # Candidate-production artifacts historically stored their supervised
        # train/ID descriptors as resolved YAML configs rather than as
        # ``input_manifest.json``.  Those descriptors are just as important to
        # a fresh-input boundary: ignoring them would allow a later replicate
        # to reuse R085 supervised samples while still reporting zero overlap.
        for path in sorted(root.rglob("resolved_input_configs/*.yaml")):
            resolved = path.resolve()
            if resolved in seen or path.is_symlink():
                continue
            seen.add(resolved)
            try:
                first = path.read_text(encoding="utf-8").splitlines()[0]
                if first in {
                    "protocol_version: burgers-input-v1",
                    "protocol_version: burgers-fresh-validation-input-v1",
                }:
                    pde = "burgers"
                    manifest = load_burgers_protocol(path)
                elif first == (
                    "protocol_version: reaction-diffusion-fresh-validation-input-v1"
                ):
                    pde = "reaction_diffusion"
                    manifest = load_reaction_diffusion_protocol(path)
                else:
                    continue
            except (OSError, IndexError, UnicodeDecodeError, ValueError) as error:
                raise RuntimeError(
                    f"historical resolved input config is unreadable: {path}"
                ) from error
            hashes = {
                _semantic_hash(pde, sample.to_dict()) for sample in manifest.samples
            }
            registry[pde].update(hashes)
            sources.append(
                {
                    "kind": "historical_train_id_resolved_config",
                    "pde": pde,
                    "path": str(resolved),
                    "sha256": file_sha256(path),
                    "semantic_descriptor_count": len(hashes),
                    "parsed_fail_closed": True,
                }
            )
    return registry, sources


def materialize_r084_input_manifest(
    repository_root: Path,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, tuple[Any, ...]]]]:
    populations = {
        name: _load_population_specs(repository_root, protocol, population=name)
        for name in ("audit", "deployment")
    }
    prior, prior_sources = _prior_semantic_registry(repository_root, protocol)
    output_populations: dict[str, Any] = {}
    all_new: dict[str, set[str]] = {
        "burgers": set(),
        "reaction_diffusion": set(),
    }
    for population, by_pde in populations.items():
        pde_payload: dict[str, Any] = {}
        for pde, specs in by_pde.items():
            records = []
            for spec in specs:
                descriptor = spec.to_dict()
                digest = _semantic_hash(pde, descriptor)
                if digest in prior[pde]:
                    raise RuntimeError(
                        f"fresh {population} {pde} overlaps historical data"
                    )
                if digest in all_new[pde]:
                    raise RuntimeError(
                        f"fresh {population} {pde} overlaps another R084 population"
                    )
                all_new[pde].add(digest)
                records.append(
                    {
                        "sample_id": spec.sample_id,
                        "input_stratum": spec.split,
                        "descriptor": descriptor,
                        "semantic_sha256": digest,
                    }
                )
            pde_payload[pde] = records
        output_populations[population] = {
            "pdes": pde_payload,
            "aggregate_sha256": canonical_sha256(pde_payload),
        }
    panels: dict[str, list[dict[str, Any]]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        grouped: dict[str, list[str]] = defaultdict(list)
        for record in output_populations["audit"]["pdes"][pde]:
            grouped[str(record["input_stratum"])].append(str(record["sample_id"]))
        rng = np.random.default_rng(
            int(protocol["audit"]["panel_order_seed"][pde])
        )
        orders = {
            stratum: rng.permutation(sorted(values)).tolist()
            for stratum, values in grouped.items()
        }
        pde_panels = []
        for panel_index in range(8):
            stratum_orders = {
                stratum: values[8 * panel_index : 8 * (panel_index + 1)]
                for stratum, values in orders.items()
            }
            budgets = {
                str(budget): [
                    input_id
                    for stratum in EXPECTED_STRATA
                    for input_id in stratum_orders[stratum][: budget // 3]
                ]
                for budget in (3, 6, 12, 24)
            }
            pde_panels.append(
                {
                    "panel_id": f"{pde}:panel-{panel_index:02d}",
                    "stratum_order": stratum_orders,
                    "budgets": budgets,
                }
            )
        flattened = [
            input_id
            for panel in pde_panels
            for input_id in panel["budgets"]["24"]
        ]
        if len(flattened) != 192 or len(set(flattened)) != 192:
            raise RuntimeError("audit panels are not balanced and disjoint")
        panels[pde] = pde_panels
    manifest = {
        "schema": INPUT_SCHEMA,
        "created_at_utc": _utc_now(),
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "populations": output_populations,
        "audit_panels": panels,
        "historical_semantic_registry": {
            "sources": prior_sources,
            "counts": {pde: len(values) for pde, values in prior.items()},
            "overlap_count": 0,
            "all_discovered_manifests_parsed_fail_closed": True,
        },
        "new_semantic_counts": {
            pde: len(values) for pde, values in all_new.items()
        },
        "aggregate_sha256": canonical_sha256(
            {"populations": output_populations, "audit_panels": panels}
        ),
    }
    return manifest, populations


def _worker_init() -> None:
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"


def _audit_worker(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Compute all frozen truth-free scores for one input/cell bundle."""

    pde = str(arguments["pde"])
    candidates = np.asarray(arguments["candidates"], dtype=np.float64)
    spec = arguments["spec"]
    config = arguments["diagnostic_config"]
    task_outputs = np.stack(
        [_task_output(pde, candidate) for candidate in candidates]
    )
    weights = physics_weights(pde, config)
    bundle_started = time.perf_counter()
    q, shared_telemetry = _timed_solve(pde, candidates, spec, config)
    propagated = physics_score(task_outputs, q, weights)
    mean = np.mean(task_outputs, axis=0)
    mean_centrality = physics_score(task_outputs, mean, weights)
    difference = task_outputs[:, None, ...] - task_outputs[None, :, ...]
    reduction_axes = tuple(range(2, difference.ndim))
    pair_d2 = np.sum(
        weights[None, None, ...] * difference * difference,
        axis=reduction_axes,
    )
    ensemble_disagreement = np.mean(pair_d2, axis=1)
    geometric_medoid = np.mean(
        np.sqrt(np.maximum(pair_d2, 0.0)), axis=1
    )
    reversed_q = 2.0 * mean - q
    reversed_scores = physics_score(task_outputs, reversed_q, weights)
    candidate_specific = np.zeros(candidates.shape[0], dtype=np.float64)
    candidate_specific_telemetry: list[dict[str, Any]] = []
    for index in range(candidates.shape[0]):
        estimate, telemetry = _timed_solve(
            pde, candidates[index : index + 1], spec, config
        )
        candidate_specific[index] = float(
            physics_score(
                task_outputs[index : index + 1], estimate, weights
            )[0]
        )
        candidate_specific_telemetry.append(
            {"candidate_index": index, **telemetry}
        )
    if pde == "burgers":
        grid_config = config["grids"]["burgers"]
        grid = PeriodicFourierGrid(
            num_points=int(grid_config["common_space"]),
            physical_length=float(grid_config["physical_length"]),
        )
        time_grid = TimeGrid.uniform(
            physical_start_time=float(grid_config["physical_start_time"]),
            physical_final_time=float(grid_config["physical_final_time"]),
            num_physical_steps=int(grid_config["physical_output_steps"]),
        )
        raw = full_residual_scores(
            candidates,
            initial_state=spec.initial_state(grid.physical_points),
            viscosity=float(spec.viscosity),
            time_grid=time_grid,
            grid=grid,
            forcing=spec.forcing(
                time_grid.physical,
                grid.physical_points,
                physical_final_time=float(grid_config["physical_final_time"]),
            ),
            include_initial_condition=True,
        )
    else:
        grid_config = config["grids"]["reaction_diffusion"]
        grid = DirichletGrid2D(
            interior_points=int(grid_config["common_interior"]),
            physical_length=float(grid_config["physical_length"]),
        )
        raw = reaction_diffusion_residual_scores(
            candidates,
            coefficient=spec.coefficient(
                grid.physical_points, grid.physical_points
            ),
            forcing=spec.forcing(grid.physical_points, grid.physical_points),
            reaction_linear=float(spec.reaction_linear),
            reaction_cubic=float(spec.reaction_cubic),
            grid=grid,
        )
    scores = {
        "propagated_physics": np.asarray(propagated, dtype=np.float64),
        "raw_residual": np.asarray(raw, dtype=np.float64),
        "mean_centrality": np.asarray(mean_centrality, dtype=np.float64),
        "geometric_medoid": np.asarray(geometric_medoid, dtype=np.float64),
        "ensemble_disagreement": np.asarray(
            ensemble_disagreement, dtype=np.float64
        ),
        "reversed_physics": np.asarray(reversed_scores, dtype=np.float64),
        "candidate_specific_correction": np.asarray(
            candidate_specific, dtype=np.float64
        ),
    }
    centrality_identity_error = float(
        np.ptp(ensemble_disagreement - mean_centrality)
    )
    bundle_wall_seconds = time.perf_counter() - bundle_started
    measured_solve_seconds = float(shared_telemetry["wall_seconds"]) + sum(
        float(row["wall_seconds"]) for row in candidate_specific_telemetry
    )
    return {
        "cell_id": str(arguments["cell_id"]),
        "pde": pde,
        "input_id": str(spec.sample_id),
        "input_stratum": str(spec.split),
        "candidate_ids": tuple(arguments["candidate_ids"]),
        "scores": scores,
        "shared_telemetry": shared_telemetry,
        "candidate_specific_telemetry": candidate_specific_telemetry,
        "score_wall_seconds": max(0.0, bundle_wall_seconds - measured_solve_seconds),
        "bundle_wall_seconds": bundle_wall_seconds,
        "q_sha256": hashlib.sha256(
            np.ascontiguousarray(q, dtype=np.float64).tobytes()
        ).hexdigest(),
        "mean_disagreement_ranking_identity_error": centrality_identity_error,
    }


def _r084_repository_source_paths(
    repository_root: Path,
    protocol_path: Path,
    protocol: Mapping[str, Any],
) -> list[Path]:
    return [
        protocol_path,
        repository_root / str(protocol["sources"]["diagnostic_config"]),
        *[
            repository_root
            / str(protocol["inputs"][population][pde]["config_path"])
            for population in ("audit", "deployment")
            for pde in ("burgers", "reaction_diffusion")
        ],
        repository_root / "src/opproprank/library_selection.py",
        repository_root / "src/opproprank/library_selection_deployment.py",
        repository_root / "src/opproprank/library_selection_deployment_phase.py",
        repository_root / "src/opproprank/fresh_pretruth_pipeline.py",
        repository_root / "src/opproprank/postreveal_physics_audit.py",
        repository_root / "scripts/run_r084_library_selection.py",
        repository_root / "tests/test_library_selection.py",
        repository_root / "refine-logs/R084_EXPERIMENT_CODE_REVIEW.md",
    ]


def _source_manifest(
    repository_root: Path,
    protocol_path: Path,
    protocol: Mapping[str, Any],
    candidate_root: Path,
) -> dict[str, Any]:
    source_paths = _r084_repository_source_paths(
        repository_root, protocol_path, protocol
    )
    records = [
        {
            "path": str(path.resolve(strict=True)),
            "sha256": file_sha256(path),
        }
        for path in source_paths
    ]
    candidate_records = [
        {
            "path": str(path.resolve(strict=True)),
            "sha256": file_sha256(path),
        }
        for path in (
            candidate_root / "artifact_manifest.json",
            candidate_root / "candidate_libraries_manifest.json",
        )
    ]
    candidate_artifact = _verify_artifact(candidate_root)
    return {
        "schema": "r084-library-selection-source-manifest-v1",
        "source_files": records,
        "candidate_files": candidate_records,
        "candidate_artifact_verification": {
            "artifact_manifest_sha256": file_sha256(
                candidate_root / "artifact_manifest.json"
            ),
            "artifact_aggregate_sha256": candidate_artifact[
                "aggregate_sha256"
            ],
            "verified_file_count": len(candidate_artifact["files"]),
            "all_declared_payloads_verified": True,
        },
        "aggregate_sha256": canonical_sha256(records + candidate_records),
    }


def _cell_parts(cell_id: str) -> tuple[str, str, str]:
    parts = tuple(cell_id.split(":"))
    if len(parts) != 3:
        raise ValueError(cell_id)
    return parts  # type: ignore[return-value]


def run_r084_pretruth(
    *,
    repository_root: Path,
    protocol_path: Path,
    output_directory: Path,
    workers: int,
) -> dict[str, Any]:
    """Run fresh audit inputs and freeze every checkpoint selection."""

    if output_directory.exists():
        raise FileExistsError(output_directory)
    repository_root = repository_root.resolve(strict=True)
    git = _git_state(repository_root)
    if git["tracked_dirty"]:
        raise RuntimeError("R084 pretruth requires a tracked-clean commit")
    for name in THREAD_VARIABLES:
        if os.environ.get(name) != "1":
            raise RuntimeError(f"{name}=1 is required")
    protocol_path = protocol_path.resolve(strict=True)
    protocol_snapshot = protocol_path.read_bytes()
    protocol = load_protocol(protocol_path)
    frozen_workers = int(protocol["execution"]["audit_workers"])
    if workers != frozen_workers:
        raise RuntimeError(
            f"R084 audit worker count changed: {workers} != {frozen_workers}"
        )
    repository_sources = _r084_repository_source_paths(
        repository_root, protocol_path, protocol
    )
    _verify_paths_committed_at_head(repository_root, repository_sources)
    candidate_root = Path(
        str(protocol["sources"]["candidate_artifact_directory"])
    ).resolve(strict=True)
    output_directory.mkdir(parents=True)
    started = time.perf_counter()
    source_manifest = _source_manifest(
        repository_root, protocol_path, protocol, candidate_root
    )
    _write_json(output_directory / "source_manifest.json", source_manifest)
    input_manifest, populations = materialize_r084_input_manifest(
        repository_root, protocol
    )
    _write_json(output_directory / "input_manifest.json", input_manifest)
    diagnostic_path = (
        repository_root / str(protocol["sources"]["diagnostic_config"])
    ).resolve(strict=True)
    if file_sha256(diagnostic_path) != str(
        protocol["sources"]["diagnostic_config_sha256"]
    ):
        raise RuntimeError("diagnostic config changed")
    diagnostic_config = yaml.safe_load(
        diagnostic_path.read_text(encoding="utf-8")
    )
    cells = tuple(str(value) for value in protocol["candidate_cells"])
    if len(cells) != 8:
        raise RuntimeError("R084 cell count changed")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R084 checkpoint inference requires CUDA")
    configure_deterministic_inference()
    features = {
        pde: common_features(
            pde, populations["audit"][pde], diagnostic_config
        )
        for pde in ("burgers", "reaction_diffusion")
    }
    score_rows: list[dict[str, Any]] = []
    solver_rows: list[dict[str, Any]] = []
    inference_rows: list[dict[str, Any]] = []
    inference_cell_rows: list[dict[str, Any]] = []
    q_rows: list[dict[str, Any]] = []
    lookup: dict[tuple[str, str, str], FloatArray] = {}
    candidate_ids_by_cell: dict[str, tuple[str, ...]] = {}
    context = multiprocessing.get_context("spawn")
    for cell_index, cell_id in enumerate(cells):
        pde, architecture, ensemble = _cell_parts(cell_id)
        grid = int(
            diagnostic_config["grids"][pde][
                "common_space" if pde == "burgers" else "common_interior"
            ]
        )
        inference_cell_started = time.perf_counter()
        candidate_ids, predictions, telemetry = _infer_cell(
            candidate_artifact_directory=candidate_root,
            pde=pde,
            architecture=architecture,
            ensemble=ensemble,
            endpoint_features={grid: features[pde]},
            device=device,
        )
        inference_cell_rows.append(
            {
                "cell_id": cell_id,
                "pde": pde,
                "architecture": architecture,
                "ensemble": ensemble,
                "input_count": len(populations["audit"][pde]),
                "all_candidate_feature_load_inference_wall_seconds": (
                    time.perf_counter() - inference_cell_started
                ),
            }
        )
        candidate_ids_by_cell[cell_id] = candidate_ids
        inference_rows.extend(
            {"cell_id": cell_id, **record} for record in telemetry
        )
        specs = populations["audit"][pde]
        tasks = [
            {
                "pde": pde,
                "cell_id": cell_id,
                "candidate_ids": candidate_ids,
                "candidates": predictions[grid][input_index],
                "spec": spec,
                "diagnostic_config": diagnostic_config,
            }
            for input_index, spec in enumerate(specs)
        ]
        results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=context,
            initializer=_worker_init,
        ) as executor:
            futures = [executor.submit(_audit_worker, task) for task in tasks]
            for completed, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                if completed % 24 == 0 or completed == len(futures):
                    print(
                        json.dumps(
                            {
                                "event": "r084_audit_progress",
                                "cell_id": cell_id,
                                "completed": completed,
                                "total": len(futures),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
        results.sort(key=lambda row: row["input_id"])
        manifest = candidate_manifest(
            candidate_root,
            pde=pde,
            architecture=architecture,
            ensemble=ensemble,
        )
        id_scores = {
            str(record["candidate_id"]): float(
                record["id_validation"]["relative_l2"]
            )
            for record in manifest["candidates"]
        }
        for result in results:
            result_scores = dict(result["scores"])
            result_scores["id_validation"] = np.asarray(
                [id_scores[candidate] for candidate in candidate_ids],
                dtype=np.float64,
            )
            for method, values in result_scores.items():
                lookup[(cell_id, str(result["input_id"]), method)] = np.asarray(
                    values, dtype=np.float64
                )
                for candidate_index, candidate_id in enumerate(candidate_ids):
                    score_rows.append(
                        {
                            "cell_id": cell_id,
                            "pde": pde,
                            "architecture": architecture,
                            "ensemble": ensemble,
                            "input_id": result["input_id"],
                            "input_stratum": result["input_stratum"],
                            "method": method,
                            "candidate_index": candidate_index,
                            "candidate_id": candidate_id,
                            "score": float(values[candidate_index]),
                        }
                    )
            shared = result["shared_telemetry"]
            solver_rows.append(
                {
                    "cell_id": cell_id,
                    "input_id": result["input_id"],
                    "input_stratum": result["input_stratum"],
                    "method": "shared_physics",
                    "candidate_index": "",
                    **shared,
                    "score_wall_seconds": result["score_wall_seconds"],
                    "bundle_wall_seconds": result["bundle_wall_seconds"],
                }
            )
            for telemetry_row in result["candidate_specific_telemetry"]:
                solver_rows.append(
                    {
                        "cell_id": cell_id,
                        "input_id": result["input_id"],
                        "input_stratum": result["input_stratum"],
                        "method": "candidate_specific_physics",
                        **telemetry_row,
                        "score_wall_seconds": "",
                        "bundle_wall_seconds": "",
                    }
                )
            q_rows.append(
                {
                    "cell_id": cell_id,
                    "input_id": result["input_id"],
                    "input_stratum": result["input_stratum"],
                    "q_sha256": result["q_sha256"],
                    "q_used_for_audit_only": True,
                    "mean_disagreement_ranking_identity_error": result[
                        "mean_disagreement_ranking_identity_error"
                    ],
                }
            )
        del predictions
        torch.cuda.empty_cache()
        print(
            json.dumps(
                {
                    "event": "r084_cell_audit_complete",
                    "cell_id": cell_id,
                    "cell_index": cell_index,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    methods = tuple(str(value) for value in protocol["selectors"])
    panels = input_manifest["audit_panels"]
    selector_score_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    for cell_id in cells:
        pde, architecture, ensemble = _cell_parts(cell_id)
        candidate_ids = candidate_ids_by_cell[cell_id]
        for panel in panels[pde]:
            panel_id = str(panel["panel_id"])
            for budget in (3, 6, 12, 24):
                input_ids = tuple(panel["budgets"][str(budget)])
                for method in methods:
                    if method == "random_frozen":
                        digest = hashlib.sha256(
                            (
                                f"{protocol['random_seed']}:{cell_id}:"
                                f"{panel_id}:{budget}"
                            ).encode("utf-8")
                        ).digest()
                        selected_index = int.from_bytes(
                            digest[:8], "big"
                        ) % len(candidate_ids)
                        aggregate = np.ones(len(candidate_ids), dtype=np.float64)
                        aggregate[selected_index] = 0.0
                    else:
                        aggregate = np.mean(
                            np.stack(
                                [lookup[(cell_id, input_id, method)] for input_id in input_ids]
                            ),
                            axis=0,
                        )
                        selected_index = min(
                            range(len(candidate_ids)),
                            key=lambda index: (
                                float(aggregate[index]), candidate_ids[index]
                            ),
                        )
                    ranking = sorted(
                        range(len(candidate_ids)),
                        key=lambda index: (
                            float(aggregate[index]), candidate_ids[index]
                        ),
                    )
                    rank_lookup = {
                        index: rank + 1 for rank, index in enumerate(ranking)
                    }
                    for candidate_index, candidate_id in enumerate(candidate_ids):
                        selector_score_rows.append(
                            {
                                "cell_id": cell_id,
                                "pde": pde,
                                "architecture": architecture,
                                "ensemble": ensemble,
                                "audit_panel": panel_id,
                                "audit_budget": budget,
                                "selector": method,
                                "candidate_index": candidate_index,
                                "candidate_id": candidate_id,
                                "aggregate_audit_score": float(
                                    aggregate[candidate_index]
                                ),
                                "audit_rank": rank_lookup[candidate_index],
                                "selected": candidate_index == selected_index,
                            }
                        )
                    selection_rows.append(
                        {
                            "cell_id": cell_id,
                            "pde": pde,
                            "architecture": architecture,
                            "ensemble": ensemble,
                            "audit_panel": panel_id,
                            "audit_budget": budget,
                            "selector": method,
                            "selected_checkpoint": candidate_ids[selected_index],
                            "selected_candidate_index": selected_index,
                            "selection_score": float(aggregate[selected_index]),
                            "tie_breaking_rule": "minimum_score_then_lexicographic_candidate_id",
                            "audit_input_ids_sha256": canonical_sha256(input_ids),
                            "fresh_truth_accessed": False,
                        }
                    )
    expected_selections = 8 * 8 * 4 * len(methods)
    if len(selection_rows) != expected_selections:
        raise RuntimeError("R084 selection population changed")
    _write_csv(output_directory / "audit_scores.csv", score_rows)
    _write_csv(output_directory / "audit_solver_telemetry.csv", solver_rows)
    _write_csv(output_directory / "audit_inference_telemetry.csv", inference_rows)
    _write_csv(
        output_directory / "audit_inference_cell_wall.csv",
        inference_cell_rows,
    )
    _write_csv(output_directory / "audit_q_hashes.csv", q_rows)
    _write_csv(output_directory / "selector_scores.csv", selector_score_rows)
    _write_csv(
        output_directory / "selected_checkpoint_manifest.csv", selection_rows
    )
    _write_json(
        output_directory / "primary_metrics.json",
        protocol["primary_metrics"],
    )
    _write_json(
        output_directory / "bootstrap_plan.json", protocol["statistics"]
    )
    (output_directory / "protocol_frozen.yaml").write_bytes(protocol_snapshot)
    summary = {
        "schema": PRETRUTH_SCHEMA,
        "status": "AUDIT_SELECTIONS_FROZEN_NO_DEPLOYMENT_TRUTH",
        "created_at_utc": _utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "git": git,
        "protocol_path": str(protocol_path),
        "protocol_sha256": file_sha256(protocol_path),
        "protocol_canonical_sha256": canonical_sha256(protocol),
        "source_manifest_sha256": file_sha256(
            output_directory / "source_manifest.json"
        ),
        "input_manifest_sha256": file_sha256(
            output_directory / "input_manifest.json"
        ),
        "audit_input_count": 384,
        "deployment_input_count": 480,
        "cell_count": len(cells),
        "audit_workers": workers,
        "selection_count": len(selection_rows),
        "audit_score_row_count": len(score_rows),
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "deployment_q_computed": False,
        "next_action": "run selected-only deployment before reveal freeze",
    }
    _write_json(output_directory / "summary.json", summary)
    manifest = _artifact_manifest(
        output_directory,
        schema="r084-library-selection-pretruth-manifest-v1",
    )
    summary["artifact_manifest_sha256"] = file_sha256(
        output_directory / "artifact_manifest.json"
    )
    summary["artifact_aggregate_sha256"] = manifest["aggregate_sha256"]
    if protocol_path.read_bytes() != protocol_snapshot:
        raise RuntimeError("R084 protocol changed during pretruth run")
    if _git_state(repository_root) != git:
        raise RuntimeError("git state changed during R084 pretruth run")
    return summary


def _write_npz(path: Path, **arrays: Any) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def run_r084_selected_deployment(
    *,
    repository_root: Path,
    protocol_path: Path,
    pretruth_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Run the union of checkpoints selected by frozen hypothetical routes.

    Each route contains exactly one selected checkpoint.  Multiple panels and
    baselines are evaluated in parallel scientific counterfactuals, so their
    union may contain more than one checkpoint per cell.  No unselected model
    is run for any individual route, and no physics diagnostic is imported by
    :mod:`library_selection_deployment`.
    """

    if output_directory.exists():
        raise FileExistsError(output_directory)
    repository_root = repository_root.resolve(strict=True)
    git = _git_state(repository_root)
    if git["tracked_dirty"]:
        raise RuntimeError("selected-only deployment requires tracked-clean git")
    protocol = load_protocol(protocol_path.resolve(strict=True))
    pretruth_directory = pretruth_directory.resolve(strict=True)
    pretruth_manifest = _verify_artifact(pretruth_directory)
    pretruth_summary = json.loads(
        (pretruth_directory / "summary.json").read_text(encoding="utf-8")
    )
    if (
        pretruth_summary.get("fresh_truth_accessed") is not False
        or pretruth_summary.get("deployment_q_computed") is not False
    ):
        raise RuntimeError("pretruth boundary already crossed")
    if pretruth_summary.get("protocol_sha256") != file_sha256(protocol_path):
        raise RuntimeError("pretruth protocol binding changed")
    input_manifest = json.loads(
        (pretruth_directory / "input_manifest.json").read_text(encoding="utf-8")
    )
    specs = specs_from_manifest(input_manifest, population="deployment")
    selections = _read_csv(
        pretruth_directory / "selected_checkpoint_manifest.csv"
    )
    expected = 8 * 8 * 4 * len(protocol["selectors"])
    if len(selections) != expected:
        raise RuntimeError("frozen selection route population changed")
    allowed_by_cell: dict[str, set[str]] = defaultdict(set)
    for row in selections:
        allowed_by_cell[str(row["cell_id"])].add(
            str(row["selected_checkpoint"])
        )
    candidate_root = Path(
        str(protocol["sources"]["candidate_artifact_directory"])
    ).resolve(strict=True)
    diagnostic_path = (
        repository_root / str(protocol["sources"]["diagnostic_config"])
    ).resolve(strict=True)
    diagnostic_config = yaml.safe_load(
        diagnostic_path.read_text(encoding="utf-8")
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("selected-only deployment requires CUDA")
    configure_deterministic_inference()
    output_directory.mkdir(parents=True)
    predictions_directory = output_directory / "predictions"
    predictions_directory.mkdir()
    prediction_records: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []
    route_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    features_by_pde = {
        pde: common_features(pde, specs[pde], diagnostic_config)
        for pde in ("burgers", "reaction_diffusion")
    }
    for cell_id in tuple(str(value) for value in protocol["candidate_cells"]):
        pde, architecture, ensemble = _cell_parts(cell_id)
        grid = int(
            diagnostic_config["grids"][pde][
                "common_space" if pde == "burgers" else "common_interior"
            ]
        )
        candidate_ids, task_outputs, telemetry = infer_allowlisted_candidates(
            candidate_artifact_directory=candidate_root,
            pde=pde,
            architecture=architecture,
            ensemble=ensemble,
            allowlisted_candidate_ids=sorted(allowed_by_cell[cell_id]),
            features=features_by_pde[pde],
            grid=grid,
            device=device,
        )
        path = predictions_directory / f"{pde}_{architecture}_{ensemble}.npz"
        _write_npz(
            path,
            schema=np.asarray(DEPLOYMENT_SCHEMA),
            cell_id=np.asarray(cell_id),
            pde=np.asarray(pde),
            input_id=np.asarray(
                [spec.sample_id for spec in specs[pde]], dtype=np.str_
            ),
            candidate_ids=np.asarray(candidate_ids, dtype=np.str_),
            task_outputs=np.asarray(task_outputs, dtype=np.float32),
        )
        prediction_records.append(
            {
                "cell_id": cell_id,
                "path": path.relative_to(output_directory).as_posix(),
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
                "allowlisted_candidate_count": len(candidate_ids),
                "route_count": sum(
                    str(row["cell_id"]) == cell_id for row in selections
                ),
            }
        )
        telemetry_rows.extend(
            {"cell_id": cell_id, "pde": pde, **record} for record in telemetry
        )
        for row in selections:
            if str(row["cell_id"]) != cell_id:
                continue
            selected = str(row["selected_checkpoint"])
            if selected not in candidate_ids:
                raise RuntimeError("frozen route checkpoint was not executed")
            route_rows.append(
                {
                    **row,
                    "deployment_prediction_file": path.relative_to(
                        output_directory
                    ).as_posix(),
                    "deployment_candidate_axis": candidate_ids.index(selected),
                    "q_computed_on_deployment": False,
                    "physics_diagnostic_computed_on_deployment": False,
                    "truth_accessed": False,
                }
            )
    _write_csv(output_directory / "selected_route_execution.csv", route_rows)
    _write_csv(output_directory / "inference_telemetry.csv", telemetry_rows)
    _write_json(
        output_directory / "prediction_manifest.json",
        {
            "schema": "r084-selected-only-prediction-manifest-v1",
            "records": prediction_records,
            "aggregate_sha256": canonical_sha256(prediction_records),
            "q_compute_count": 0,
            "physics_diagnostic_compute_count": 0,
            "truth_access_count": 0,
        },
    )
    summary = {
        "schema": DEPLOYMENT_SCHEMA,
        "status": "SELECTED_ONLY_DEPLOYMENT_COMPLETE_PRETRUTH",
        "created_at_utc": _utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "git": git,
        "protocol_sha256": file_sha256(protocol_path),
        "pretruth_artifact_manifest_sha256": file_sha256(
            pretruth_directory / "artifact_manifest.json"
        ),
        "pretruth_artifact_aggregate_sha256": pretruth_manifest[
            "aggregate_sha256"
        ],
        "route_count": len(route_rows),
        "input_count": 480,
        "q_compute_count": 0,
        "physics_diagnostic_compute_count": 0,
        "truth_access_count": 0,
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "deployment_module": "opproprank.library_selection_deployment",
        "deployment_module_sha256": file_sha256(
            repository_root
            / "src/opproprank/library_selection_deployment.py"
        ),
        "note": (
            "The union is an execution optimization across frozen hypothetical "
            "routes; every route names exactly one checkpoint."
        ),
    }
    _write_json(output_directory / "summary.json", summary)
    _artifact_manifest(
        output_directory,
        schema="r084-selected-only-deployment-manifest-v1",
    )
    return summary


def _route_key(row: Mapping[str, Any]) -> tuple[str, str, int, str]:
    return (
        str(row["cell_id"]),
        str(row["audit_panel"]),
        int(row["audit_budget"]),
        str(row["selector"]),
    )


def _verify_selected_deployment_coverage(
    *,
    protocol: Mapping[str, Any],
    pretruth_directory: Path,
    deployment_directory: Path,
) -> dict[str, Any]:
    """Independently prove that every frozen route was executed exactly once."""

    selections = _read_csv(
        pretruth_directory / "selected_checkpoint_manifest.csv"
    )
    executed = _read_csv(
        deployment_directory / "selected_route_execution.csv"
    )
    expected_count = (
        len(protocol["candidate_cells"])
        * int(protocol["audit"]["panels_per_pde"])
        * len(protocol["audit"]["budgets"])
        * len(protocol["selectors"])
    )
    if len(selections) != expected_count or len(executed) != expected_count:
        raise RuntimeError("R084 selected-route count or coverage changed")
    input_manifest = json.loads(
        (pretruth_directory / "input_manifest.json").read_text(encoding="utf-8")
    )
    active_pdes = {
        str(value).split(":")[0] for value in protocol["candidate_cells"]
    }
    panel_ids = {
        pde: tuple(
            str(panel["panel_id"])
            for panel in input_manifest["audit_panels"][pde]
        )
        for pde in active_pdes
    }
    if any(
        len(values) != int(protocol["audit"]["panels_per_pde"])
        or len(set(values)) != len(values)
        for values in panel_ids.values()
    ):
        raise RuntimeError("R084 protocol panel universe changed")
    expected_keys = {
        (cell_id, panel_id, int(budget), str(selector))
        for cell_id in (str(value) for value in protocol["candidate_cells"])
        for panel_id in panel_ids[cell_id.split(":")[0]]
        for budget in protocol["audit"]["budgets"]
        for selector in protocol["selectors"]
    }
    selection_map: dict[tuple[str, str, int, str], str] = {}
    execution_map: dict[tuple[str, str, int, str], Mapping[str, Any]] = {}
    for row in selections:
        key = _route_key(row)
        if key in selection_map:
            raise RuntimeError("duplicate R084 frozen selection route")
        selection_map[key] = str(row["selected_checkpoint"])
    for row in executed:
        key = _route_key(row)
        if key in execution_map:
            raise RuntimeError("duplicate R084 executed deployment route")
        execution_map[key] = row
    if set(selection_map) != expected_keys:
        raise RuntimeError("R084 frozen route keys differ from protocol universe")
    if set(execution_map) != expected_keys:
        raise RuntimeError("R084 frozen and executed route sets differ")
    expected_inputs = {
        pde: tuple(
            str(record["sample_id"])
            for record in input_manifest["populations"]["deployment"]["pdes"][pde]
        )
        for pde in ("burgers", "reaction_diffusion")
    }
    prediction_manifest = json.loads(
        (deployment_directory / "prediction_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    prediction_records = prediction_manifest.get("records")
    if (
        prediction_manifest.get("schema")
        != "r084-selected-only-prediction-manifest-v1"
        or not isinstance(prediction_records, list)
        or prediction_manifest.get("aggregate_sha256")
        != canonical_sha256(prediction_records)
    ):
        raise RuntimeError("R084 selected prediction manifest changed")
    records_by_cell = {
        str(record["cell_id"]): record for record in prediction_records
    }
    expected_cells = set(str(value) for value in protocol["candidate_cells"])
    if len(records_by_cell) != len(prediction_records) or set(records_by_cell) != expected_cells:
        raise RuntimeError("R084 selected prediction cell coverage changed")

    payloads: dict[str, dict[str, Any]] = {}
    for cell_id, record in records_by_cell.items():
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("R084 deployment prediction path is unsafe")
        path = deployment_directory / relative
        if (
            not path.is_file()
            or path.stat().st_size != int(record["bytes"])
            or file_sha256(path) != str(record["sha256"])
        ):
            raise RuntimeError("R084 selected prediction payload changed")
        with np.load(path, allow_pickle=False) as archive:
            pde = str(archive["pde"])
            payload = {
                "path": relative.as_posix(),
                "pde": pde,
                "input_ids": tuple(str(value) for value in archive["input_id"]),
                "candidate_ids": tuple(
                    str(value) for value in archive["candidate_ids"]
                ),
                "task_shape": tuple(int(value) for value in archive["task_outputs"].shape),
            }
        if payload["input_ids"] != expected_inputs[pde]:
            raise RuntimeError("R084 selected deployment input order changed")
        selected_set = {
            candidate
            for key, candidate in selection_map.items()
            if key[0] == cell_id
        }
        if set(payload["candidate_ids"]) != selected_set:
            raise RuntimeError("R084 deployment ran an omitted or unselected checkpoint")
        if payload["task_shape"][:2] != (
            len(expected_inputs[pde]),
            len(payload["candidate_ids"]),
        ):
            raise RuntimeError("R084 selected deployment tensor shape changed")
        payloads[cell_id] = payload

    for key, selected in selection_map.items():
        row = execution_map[key]
        cell_id = key[0]
        payload = payloads[cell_id]
        axis = int(row["deployment_candidate_axis"])
        if (
            str(row["selected_checkpoint"]) != selected
            or str(row["deployment_prediction_file"]) != payload["path"]
            or axis < 0
            or axis >= len(payload["candidate_ids"])
            or payload["candidate_ids"][axis] != selected
            or str(row["q_computed_on_deployment"]) != "False"
            or str(row["physics_diagnostic_computed_on_deployment"]) != "False"
            or str(row["truth_accessed"]) != "False"
        ):
            raise RuntimeError("R084 executed route does not match frozen selection")
    return {
        "expected_route_count": expected_count,
        "frozen_route_count": len(selections),
        "executed_route_count": len(executed),
        "cell_count": len(payloads),
        "deployment_input_count": sum(len(value) for value in expected_inputs.values()),
        "route_set_sha256": canonical_sha256(
            [
                {"key": key, "selected_checkpoint": selection_map[key]}
                for key in sorted(selection_map)
            ]
        ),
        "all_routes_exactly_once": True,
        "only_selected_union_executed_per_cell": True,
        "deployment_q_compute_count": 0,
        "deployment_truth_access_count": 0,
    }


def freeze_r084_reveal(
    *,
    repository_root: Path,
    protocol_path: Path,
    pretruth_directory: Path,
    deployment_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Bind all pretruth artifacts before a separate reveal authorization."""

    if output_directory.exists():
        raise FileExistsError(output_directory)
    git = _git_state(repository_root.resolve(strict=True))
    if git["tracked_dirty"]:
        raise RuntimeError("R084 reveal freeze requires tracked-clean git")
    protocol = load_protocol(protocol_path.resolve(strict=True))
    pretruth_directory = pretruth_directory.resolve(strict=True)
    deployment_directory = deployment_directory.resolve(strict=True)
    pretruth_manifest = _verify_artifact(pretruth_directory)
    deployment_manifest = _verify_artifact(deployment_directory)
    pretruth_summary = json.loads(
        (pretruth_directory / "summary.json").read_text(encoding="utf-8")
    )
    deployment_summary = json.loads(
        (deployment_directory / "summary.json").read_text(encoding="utf-8")
    )
    if (
        pretruth_summary.get("git", {}).get("commit") != git["commit"]
        or deployment_summary.get("git", {}).get("commit") != git["commit"]
        or deployment_summary.get("protocol_sha256") != file_sha256(protocol_path)
        or deployment_summary.get("pretruth_artifact_manifest_sha256")
        != file_sha256(pretruth_directory / "artifact_manifest.json")
        or deployment_summary.get("pretruth_artifact_aggregate_sha256")
        != pretruth_manifest["aggregate_sha256"]
    ):
        raise RuntimeError("R084 freeze source/artifact binding changed")
    if any(
        value is not False
        for value in (
            pretruth_summary.get("fresh_truth_accessed"),
            pretruth_summary.get("fresh_truth_materialized"),
            deployment_summary.get("fresh_truth_accessed"),
            deployment_summary.get("fresh_truth_materialized"),
        )
    ):
        raise RuntimeError("R084 freeze attempted after truth access")
    if (
        int(deployment_summary.get("q_compute_count", -1)) != 0
        or int(deployment_summary.get("physics_diagnostic_compute_count", -1))
        != 0
    ):
        raise RuntimeError("deployment physics prohibition failed")
    route_validation = _verify_selected_deployment_coverage(
        protocol=protocol,
        pretruth_directory=pretruth_directory,
        deployment_directory=deployment_directory,
    )
    output_directory.mkdir(parents=True)
    _write_json(output_directory / "route_validation.json", route_validation)
    bindings = {
        "protocol": {
            "path": str(protocol_path.resolve(strict=True)),
            "sha256": file_sha256(protocol_path),
            "canonical_sha256": canonical_sha256(protocol),
        },
        "pretruth": {
            "path": str(pretruth_directory),
            "artifact_manifest_sha256": file_sha256(
                pretruth_directory / "artifact_manifest.json"
            ),
            "artifact_aggregate_sha256": pretruth_manifest["aggregate_sha256"],
        },
        "selected_only_deployment": {
            "path": str(deployment_directory),
            "artifact_manifest_sha256": file_sha256(
                deployment_directory / "artifact_manifest.json"
            ),
            "artifact_aggregate_sha256": deployment_manifest[
                "aggregate_sha256"
            ],
        },
    }
    _write_json(output_directory / "bindings.json", bindings)
    freeze = {
        "schema": FREEZE_SCHEMA,
        "status": "PRETRUTH_FINAL_FROZEN",
        "created_at_utc": _utc_now(),
        "git": git,
        "bindings_sha256": file_sha256(output_directory / "bindings.json"),
        "route_validation_sha256": file_sha256(
            output_directory / "route_validation.json"
        ),
        "selection_count": int(pretruth_summary["selection_count"]),
        "deployment_route_count": int(deployment_summary["route_count"]),
        "deployment_q_compute_count": 0,
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "selector_metric_budget_gate_locked": True,
        "next_action": (
            "commit an authorization binding this artifact manifest, then "
            "run truth reveal exactly once"
        ),
    }
    _write_json(output_directory / "freeze.json", freeze)
    manifest = _artifact_manifest(
        output_directory,
        schema="r084-library-selection-freeze-manifest-v1",
    )
    return {
        **freeze,
        "output_directory": str(output_directory.resolve(strict=True)),
        "artifact_manifest_sha256": file_sha256(
            output_directory / "artifact_manifest.json"
        ),
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
    }


def _truth_config(protocol: Mapping[str, Any], pde: str) -> dict[str, Any]:
    truth = protocol["truth"]
    config = dict(truth[pde])
    if pde == "burgers":
        config["common_points"] = int(
            truth["common_space"]["burgers_points"]
        )
    else:
        config["common_interior_points"] = int(
            truth["common_space"]["reaction_diffusion_interior_points"]
        )
    return config


def _verify_independent_truth_absolute(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
    *,
    maximum_absolute_difference: float,
) -> dict[str, Any]:
    """Verify independently recomputed truth using the preregistered abs gate."""

    if len(first) != len(second):
        raise RuntimeError("independent truth population changed")
    maximum = 0.0
    worst: dict[str, Any] | None = None
    for left, right in zip(first, second, strict=True):
        if str(left["sample_id"]) != str(right["sample_id"]):
            raise RuntimeError("independent truth input order changed")
        for endpoint in ("coarse", "fine"):
            left_values = np.asarray(left[endpoint], dtype=np.float64)
            right_values = np.asarray(right[endpoint], dtype=np.float64)
            if left_values.shape != right_values.shape:
                raise RuntimeError("independent truth shape changed")
            difference = float(np.max(np.abs(left_values - right_values)))
            if difference > maximum:
                maximum = difference
                worst = {
                    "sample_id": str(left["sample_id"]),
                    "endpoint": endpoint,
                    "maximum_absolute_difference": difference,
                }
    if maximum > maximum_absolute_difference:
        raise RuntimeError(
            "independent truth absolute replay tolerance failed: "
            f"{maximum} > {maximum_absolute_difference}"
        )
    return {
        "comparison": "maximum_absolute_difference",
        "maximum_absolute_difference": maximum,
        "frozen_maximum_absolute_difference": maximum_absolute_difference,
        "worst_case": worst,
        "passed": True,
    }


def _load_selected_predictions(
    deployment_directory: Path,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    manifest = json.loads(
        (deployment_directory / "prediction_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    for record in manifest["records"]:
        path = deployment_directory / str(record["path"])
        if file_sha256(path) != str(record["sha256"]):
            raise RuntimeError("selected deployment prediction changed")
        with np.load(path, allow_pickle=False) as archive:
            cell_id = str(archive["cell_id"])
            result[cell_id] = {
                "pde": str(archive["pde"]),
                "input_id": tuple(str(value) for value in archive["input_id"]),
                "candidate_ids": tuple(
                    str(value) for value in archive["candidate_ids"]
                ),
                "task_outputs": np.asarray(
                    archive["task_outputs"], dtype=np.float32
                ),
            }
    return result


def _metric_weights(
    pde: str, protocol: Mapping[str, Any]
) -> FloatArray:
    if pde == "burgers":
        count = int(protocol["truth"]["common_space"]["burgers_points"])
        length = float(protocol["truth"]["burgers"]["physical_length"])
        return np.full(count, length / count, dtype=np.float64)
    grid = DirichletGrid2D(
        interior_points=int(
            protocol["truth"]["common_space"][
                "reaction_diffusion_interior_points"
            ]
        ),
        physical_length=float(
            protocol["truth"]["reaction_diffusion"]["physical_length"]
        ),
    )
    return np.asarray(grid.quadrature_weights, dtype=np.float64)


def _risk_tables(
    candidate_rows: Sequence[Mapping[str, Any]],
    candidate_ids_by_cell: Mapping[str, Sequence[str]],
) -> tuple[
    dict[str, FloatArray],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
]:
    grouped: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    strata: dict[tuple[str, str], str] = {}
    for row in candidate_rows:
        key = (str(row["cell_id"]), str(row["input_id"]))
        grouped[key][str(row["candidate_id"])] = float(row["fine_loss"])
        strata[key] = str(row["input_stratum"])
    losses: dict[str, FloatArray] = {}
    input_ids: dict[str, tuple[str, ...]] = {}
    input_strata: dict[str, tuple[str, ...]] = {}
    for cell_id, candidates in candidate_ids_by_cell.items():
        keys = sorted(key for key in grouped if key[0] == cell_id)
        ids = tuple(key[1] for key in keys)
        losses[cell_id] = np.asarray(
            [
                [grouped[key][candidate] for candidate in candidates]
                for key in keys
            ],
            dtype=np.float64,
        )
        input_ids[cell_id] = ids
        input_strata[cell_id] = tuple(strata[key] for key in keys)
    return losses, input_ids, input_strata


def _selection_lookup(
    rows: Sequence[Mapping[str, Any]],
    candidate_ids_by_cell: Mapping[str, Sequence[str]],
) -> dict[tuple[str, str, int, str], int]:
    result: dict[tuple[str, str, int, str], int] = {}
    for row in rows:
        cell_id = str(row["cell_id"])
        candidate = str(row["selected_checkpoint"])
        result[
            (
                cell_id,
                str(row["audit_panel"]),
                int(row["audit_budget"]),
                str(row["selector"]),
            )
        ] = tuple(candidate_ids_by_cell[cell_id]).index(candidate)
    return result


def _point_route_results(
    *,
    selections: Sequence[Mapping[str, Any]],
    deployment_risks: Mapping[str, FloatArray],
    candidate_ids_by_cell: Mapping[str, Sequence[str]],
    truth_tolerance: float,
    denominator_floor: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for selection in selections:
        cell_id = str(selection["cell_id"])
        candidates = tuple(candidate_ids_by_cell[cell_id])
        risks = np.asarray(deployment_risks[cell_id], dtype=np.float64)
        selected_candidate = str(selection["selected_checkpoint"])
        selected = candidates.index(selected_candidate)
        order = sorted(
            range(len(candidates)), key=lambda index: (risks[index], candidates[index])
        )
        best_index = order[0]
        worst_index = order[-1]
        best = float(risks[best_index])
        worst = float(risks[worst_index])
        span = worst - best
        denominator = max(span, denominator_floor)
        regret = float(risks[selected] - best)
        rows.append(
            {
                **selection,
                "oracle_best_checkpoint": candidates[best_index],
                "oracle_worst_checkpoint": candidates[worst_index],
                "selected_deployment_mean_loss": float(risks[selected]),
                "oracle_best_deployment_mean_loss": best,
                "oracle_worst_deployment_mean_loss": worst,
                "absolute_regret": regret,
                "normalized_regret": regret / denominator,
                "normalization_denominator": denominator,
                "denominator_floor_active": span < denominator_floor,
                "exact_oracle_best": selected == best_index,
                "tolerant_oracle_best": float(risks[selected])
                <= best + truth_tolerance,
                "oracle_top2": selected in set(order[:2]),
                "evaluation_is_postreveal_empirical": True,
            }
        )
    return rows


def _ranking_results(
    *,
    selector_score_rows: Sequence[Mapping[str, Any]],
    deployment_risks: Mapping[str, FloatArray],
    candidate_ids_by_cell: Mapping[str, Sequence[str]],
    truth_tolerance: float,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int, str], list[Mapping[str, Any]]] = (
        defaultdict(list)
    )
    for row in selector_score_rows:
        grouped[
            (
                str(row["cell_id"]),
                str(row["audit_panel"]),
                int(row["audit_budget"]),
                str(row["selector"]),
            )
        ].append(row)
    output: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        cell_id, panel, budget, selector = key
        candidates = tuple(candidate_ids_by_cell[cell_id])
        row_by_candidate = {
            str(row["candidate_id"]): row for row in rows
        }
        audit_scores = np.asarray(
            [
                float(row_by_candidate[candidate]["aggregate_audit_score"])
                for candidate in candidates
            ],
            dtype=np.float64,
        )
        truth_risks = np.asarray(deployment_risks[cell_id], dtype=np.float64)
        spearman = spearmanr(audit_scores, truth_risks).statistic
        kendall = kendalltau(audit_scores, truth_risks).statistic
        concordant = 0
        denominator = 0
        for left in range(len(candidates)):
            for right in range(left + 1, len(candidates)):
                truth_gap = float(truth_risks[right] - truth_risks[left])
                if abs(truth_gap) <= truth_tolerance:
                    continue
                score_gap = float(audit_scores[right] - audit_scores[left])
                denominator += 1
                concordant += int(np.sign(score_gap) == np.sign(truth_gap))
        output.append(
            {
                "cell_id": cell_id,
                "pde": cell_id.split(":")[0],
                "audit_panel": panel,
                "audit_budget": budget,
                "selector": selector,
                "spearman": float(spearman),
                "kendall": float(kendall),
                "pairwise_library_concordance": (
                    math.nan if denominator == 0 else concordant / denominator
                ),
                "pairwise_library_concordant": concordant,
                "pairwise_library_denominator": denominator,
            }
        )
    return output


def _hierarchical_bootstrap(
    *,
    protocol: Mapping[str, Any],
    losses: Mapping[str, FloatArray],
    input_strata: Mapping[str, Sequence[str]],
    selection_indices: Mapping[tuple[str, str, int, str], int],
    input_manifest: Mapping[str, Any],
    candidate_ids_by_cell: Mapping[str, Sequence[str]],
) -> tuple[list[dict[str, Any]], dict[str, FloatArray]]:
    replicates = int(protocol["statistics"]["bootstrap_replicates"])
    seed = int(protocol["statistics"]["bootstrap_seed"])
    denominator_floor = float(protocol["metrics"]["normalized_regret_floor"])
    truth_tolerance = float(protocol["metrics"]["tolerant_oracle_best"])
    budgets = tuple(int(value) for value in protocol["audit"]["budgets"])
    methods = tuple(str(value) for value in protocol["selectors"])
    cells = tuple(str(value) for value in protocol["candidate_cells"])
    panel_ids = {
        pde: tuple(
            str(panel["panel_id"])
            for panel in input_manifest["audit_panels"][pde]
        )
        for pde in ("burgers", "reaction_diffusion")
    }
    stratum_indices: dict[str, dict[str, NDArray[np.int64]]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        representative = next(cell for cell in cells if cell.startswith(pde + ":"))
        stratum_indices[pde] = {
            stratum: np.flatnonzero(
                np.asarray(input_strata[representative]) == stratum
            )
            for stratum in EXPECTED_STRATA
        }
    rng = np.random.default_rng(seed)
    scopes = cells + ("pooled",)
    metric_arrays: dict[tuple[str, int, str, str], FloatArray] = {
        (scope, budget, method, metric): np.empty(replicates, dtype=np.float64)
        for scope in scopes
        for budget in budgets
        for method in methods
        for metric in (
            "normalized_regret",
            "exact_oracle_best",
            "tolerant_oracle_best",
            "oracle_top2",
        )
    }
    for replicate in range(replicates):
        deployment_draws = {
            pde: np.concatenate(
                [
                    indices[
                        rng.integers(0, len(indices), size=len(indices))
                    ]
                    for indices in stratum_indices[pde].values()
                ]
            )
            for pde in ("burgers", "reaction_diffusion")
        }
        panel_draws = {
            pde: rng.integers(0, len(panel_ids[pde]), size=len(panel_ids[pde]))
            for pde in ("burgers", "reaction_diffusion")
        }
        pooled_accumulator: dict[tuple[int, str, str], list[float]] = (
            defaultdict(list)
        )
        for cell_id in cells:
            pde = cell_id.split(":")[0]
            risk = np.mean(losses[cell_id][deployment_draws[pde]], axis=0)
            order = np.argsort(risk, kind="stable")
            best = float(risk[order[0]])
            denominator = max(
                float(risk[order[-1]]) - best, denominator_floor
            )
            tolerant = set(
                np.flatnonzero(risk <= best + truth_tolerance).tolist()
            )
            top2 = set(order[:2].tolist())
            for budget in budgets:
                for method in methods:
                    values = {
                        "normalized_regret": [],
                        "exact_oracle_best": [],
                        "tolerant_oracle_best": [],
                        "oracle_top2": [],
                    }
                    for drawn in panel_draws[pde]:
                        panel = panel_ids[pde][int(drawn)]
                        selected = selection_indices[
                            (cell_id, panel, budget, method)
                        ]
                        values["normalized_regret"].append(
                            float(risk[selected] - best) / denominator
                        )
                        values["exact_oracle_best"].append(
                            float(selected == int(order[0]))
                        )
                        values["tolerant_oracle_best"].append(
                            float(selected in tolerant)
                        )
                        values["oracle_top2"].append(float(selected in top2))
                    for metric, metric_values in values.items():
                        point = float(np.mean(metric_values))
                        metric_arrays[(cell_id, budget, method, metric)][
                            replicate
                        ] = point
                        pooled_accumulator[(budget, method, metric)].extend(
                            metric_values
                        )
        for (budget, method, metric), values in pooled_accumulator.items():
            metric_arrays[("pooled", budget, method, metric)][replicate] = float(
                np.mean(values)
            )
    summary_rows: list[dict[str, Any]] = []
    exposed: dict[str, FloatArray] = {}
    for (scope, budget, method, metric), values in sorted(metric_arrays.items()):
        lower, upper = np.quantile(values, (0.025, 0.975), method="linear")
        summary_rows.append(
            {
                "scope": "pooled" if scope == "pooled" else "cell",
                "group": scope,
                "audit_budget": budget,
                "selector": method,
                "metric": metric,
                "bootstrap_mean": float(np.mean(values)),
                "ci_low": float(lower),
                "ci_high": float(upper),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "cluster_unit": (
                    "audit_panel_within_pde + deployment_input_within_pde_stratum; "
                    "shared input draw across architecture/ensemble cells"
                ),
            }
        )
        if scope == "pooled":
            exposed[f"{budget}:{method}:{metric}"] = values
    return summary_rows, exposed


def _cost_results(
    *,
    protocol: Mapping[str, Any],
    pretruth_directory: Path,
    deployment_directory: Path,
    route_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    inference = _read_csv(pretruth_directory / "audit_inference_cell_wall.csv")
    solvers = _read_csv(pretruth_directory / "audit_solver_telemetry.csv")
    deployment = _read_csv(deployment_directory / "inference_telemetry.csv")
    audit_count_per_cell = 192
    inference_per_input = {
        str(row["cell_id"]): float(
            row["all_candidate_feature_load_inference_wall_seconds"]
        )
        / audit_count_per_cell
        for row in inference
    }
    shared_per_input: dict[str, list[float]] = defaultdict(list)
    scoring_per_input: dict[str, list[float]] = defaultdict(list)
    candidate_specific_per_input: dict[str, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for row in solvers:
        cell = str(row["cell_id"])
        if row["method"] == "shared_physics":
            shared_per_input[cell].append(float(row["wall_seconds"]))
            scoring_per_input[cell].append(float(row["score_wall_seconds"]))
        else:
            candidate_specific_per_input[cell][str(row["input_id"])] += float(
                row["wall_seconds"]
            )
    deployment_per_input = {
        (str(row["cell_id"]), str(row["candidate_id"])): float(
            row.get(
                "candidate_total_seconds_per_sample",
                row["seconds_per_sample"],
            )
        )
        for row in deployment
    }
    output: list[dict[str, Any]] = []
    for route in route_rows:
        cell = str(route["cell_id"])
        selector = str(route["selector"])
        budget = int(route["audit_budget"])
        selected = str(route["selected_checkpoint"])
        candidate_inference = inference_per_input[cell]
        shared = float(np.mean(shared_per_input[cell]))
        scoring = float(np.mean(scoring_per_input[cell]))
        candidate_specific = float(
            np.mean(list(candidate_specific_per_input[cell].values()))
        )
        selected_inference = deployment_per_input[(cell, selected)]
        if selector == "propagated_physics":
            audit_per_input = candidate_inference + shared + scoring
        elif selector == "candidate_specific_correction":
            audit_per_input = candidate_inference + candidate_specific + scoring
        elif selector in {"raw_residual", "mean_centrality", "geometric_medoid", "ensemble_disagreement", "reversed_physics"}:
            audit_per_input = candidate_inference + scoring + (
                shared if selector == "reversed_physics" else 0.0
            )
        else:
            audit_per_input = 0.0
        direct_q_per_input = candidate_inference + shared
        audit_cost = budget * audit_per_input
        denominator = direct_q_per_input - selected_inference
        break_even = math.inf if denominator <= 0.0 else audit_cost / denominator
        output.append(
            {
                "cell_id": cell,
                "audit_panel": route["audit_panel"],
                "audit_budget": budget,
                "selector": selector,
                "selected_checkpoint": selected,
                "audit_all_candidate_inference_seconds_per_input": candidate_inference,
                "audit_shared_physics_seconds_per_input": shared,
                "audit_conservative_joint_scoring_seconds_per_input": scoring,
                "audit_candidate_specific_physics_seconds_per_input": candidate_specific,
                "audit_total_seconds_estimate": audit_cost,
                "selected_checkpoint_seconds_per_deployment_input": selected_inference,
                "direct_q_seconds_per_deployment_input": direct_q_per_input,
                "break_even_deployment_inputs": break_even,
                "break_even_exists": math.isfinite(break_even),
                "cost_scope": (
                    "component-measured batched GPU inference plus CPU diagnostic "
                    "wall time; not an end-to-end selector benchmark; excludes "
                    "truth reveal and post-reveal oracle evaluation"
                ),
                "acceleration_claim_allowed": False,
            }
        )
    return output


def run_r084_reveal(
    *,
    repository_root: Path,
    protocol_path: Path,
    authorization_path: Path,
    output_directory: Path,
    authorize_hidden_truth: bool,
) -> dict[str, Any]:
    """Reveal only the frozen deployment population and adjudicate R084."""

    if not authorize_hidden_truth:
        raise PermissionError("--authorize-hidden-truth is required")
    if output_directory.exists():
        raise FileExistsError(output_directory)
    repository_root = repository_root.resolve(strict=True)
    git = _git_state(repository_root)
    if git["tracked_dirty"]:
        raise RuntimeError("R084 reveal requires a tracked-clean authorization commit")
    protocol_path = protocol_path.resolve(strict=True)
    protocol = load_protocol(protocol_path)
    authorization_path = authorization_path.resolve(strict=True)
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    if (
        authorization.get("schema") != AUTHORIZATION_SCHEMA
        or authorization.get("status") != "AUTHORIZED_AFTER_PRETRUTH_FREEZE"
        or authorization.get("protocol_sha256") != file_sha256(protocol_path)
    ):
        raise RuntimeError("R084 reveal authorization identity changed")
    freeze_directory = Path(str(authorization["freeze_directory"])).resolve(
        strict=True
    )
    freeze_manifest = _verify_artifact(freeze_directory)
    if file_sha256(freeze_directory / "artifact_manifest.json") != str(
        authorization["freeze_artifact_manifest_sha256"]
    ):
        raise RuntimeError("R084 authorized freeze digest changed")
    freeze = json.loads(
        (freeze_directory / "freeze.json").read_text(encoding="utf-8")
    )
    if (
        freeze.get("status") != "PRETRUTH_FINAL_FROZEN"
        or freeze.get("fresh_truth_accessed") is not False
        or int(freeze.get("deployment_q_compute_count", -1)) != 0
    ):
        raise RuntimeError("authorized R084 artifact is not pretruth")
    freeze_git_commit = str(freeze.get("git", {}).get("commit", ""))
    if (
        not freeze_git_commit
        or authorization.get("freeze_git_commit") != freeze_git_commit
    ):
        raise RuntimeError("R084 authorization does not bind the freeze commit")
    _verify_committed_reveal_authorization(
        repository_root,
        authorization_path,
        freeze_git_commit,
    )
    bindings = json.loads(
        (freeze_directory / "bindings.json").read_text(encoding="utf-8")
    )
    if file_sha256(freeze_directory / "bindings.json") != str(
        freeze["bindings_sha256"]
    ):
        raise RuntimeError("R084 freeze bindings changed")
    if file_sha256(freeze_directory / "route_validation.json") != str(
        freeze["route_validation_sha256"]
    ):
        raise RuntimeError("R084 freeze route validation changed")
    pretruth_directory = Path(str(bindings["pretruth"]["path"])).resolve(
        strict=True
    )
    deployment_directory = Path(
        str(bindings["selected_only_deployment"]["path"])
    ).resolve(strict=True)
    for label, directory, binding in (
        ("pretruth", pretruth_directory, bindings["pretruth"]),
        (
            "selected_only_deployment",
            deployment_directory,
            bindings["selected_only_deployment"],
        ),
    ):
        manifest = _verify_artifact(directory)
        if (
            file_sha256(directory / "artifact_manifest.json")
            != str(binding["artifact_manifest_sha256"])
            or manifest["aggregate_sha256"]
            != str(binding["artifact_aggregate_sha256"])
        ):
            raise RuntimeError(f"{label} artifact binding changed")
    deployment_summary = json.loads(
        (deployment_directory / "summary.json").read_text(encoding="utf-8")
    )
    if (
        int(deployment_summary["q_compute_count"]) != 0
        or int(deployment_summary["physics_diagnostic_compute_count"]) != 0
        or int(deployment_summary["truth_access_count"]) != 0
    ):
        raise RuntimeError("selected-only deployment boundary failed")
    reveal_route_validation = _verify_selected_deployment_coverage(
        protocol=protocol,
        pretruth_directory=pretruth_directory,
        deployment_directory=deployment_directory,
    )
    frozen_route_validation = json.loads(
        (freeze_directory / "route_validation.json").read_text(encoding="utf-8")
    )
    if reveal_route_validation != frozen_route_validation:
        raise RuntimeError("R084 route validation differs from pretruth freeze")
    source_manifest = json.loads(
        (pretruth_directory / "source_manifest.json").read_text(encoding="utf-8")
    )
    manifest_records = source_manifest["source_files"] + source_manifest[
        "candidate_files"
    ]
    if source_manifest.get("aggregate_sha256") != canonical_sha256(
        manifest_records
    ):
        raise RuntimeError("R084 pretruth source manifest aggregate changed")
    candidate_verification = source_manifest.get(
        "candidate_artifact_verification", {}
    )
    if (
        candidate_verification.get("artifact_manifest_sha256")
        != str(protocol["sources"]["candidate_artifact_manifest_sha256"])
        or candidate_verification.get("artifact_aggregate_sha256")
        != str(protocol["sources"]["candidate_artifact_aggregate_sha256"])
        or int(candidate_verification.get("verified_file_count", -1))
        != int(protocol["sources"]["candidate_artifact_file_count"])
        or candidate_verification.get("all_declared_payloads_verified") is not True
    ):
        raise RuntimeError("R084 pretruth candidate verification changed")
    for record in manifest_records:
        path = Path(str(record["path"]))
        if file_sha256(path) != str(record["sha256"]):
            raise RuntimeError(f"pretruth source changed before reveal: {path}")
    output_directory.mkdir(parents=True)
    started = time.perf_counter()
    input_manifest = json.loads(
        (pretruth_directory / "input_manifest.json").read_text(encoding="utf-8")
    )
    specs = specs_from_manifest(input_manifest, population="deployment")
    truth_results: dict[str, list[dict[str, Any]]] = {}
    independent: dict[str, Any] = {}
    solver_rows: list[dict[str, Any]] = []
    for pde in ("burgers", "reaction_diffusion"):
        config = _truth_config(protocol, pde)
        workers = int(protocol["execution"]["truth_workers"][pde])
        first = _run_parallel_truth(
            pde=pde,
            specs=specs[pde],
            config=config,
            workers=workers,
            thread_limit=1,
            start_method=str(protocol["execution"]["multiprocessing_start_method"]),
        )
        second = _run_parallel_truth(
            pde=pde,
            specs=specs[pde],
            config=config,
            workers=workers,
            thread_limit=1,
            start_method=str(protocol["execution"]["multiprocessing_start_method"]),
        )
        independent[pde] = _verify_independent_truth_absolute(
            first,
            second,
            maximum_absolute_difference=float(
                protocol["truth"]["independent_recomputation_max_abs"]
            ),
        )
        truth_results[pde] = first
        strata = [spec.split for spec in specs[pde]]
        for row, stratum in zip(first, strata, strict=True):
            solver_rows.append(
                {
                    "pde": pde,
                    "input_id": row["sample_id"],
                    "input_stratum": stratum,
                    **{
                        key: value
                        for key, value in row.items()
                        if key not in {"sample_id", "coarse", "fine"}
                    },
                }
            )
    truth_payload: dict[str, Any] = {}
    for pde, rows in truth_results.items():
        truth_payload[f"{pde}_input_id"] = np.asarray(
            [row["sample_id"] for row in rows], dtype=np.str_
        )
        truth_payload[f"{pde}_coarse_common"] = np.stack(
            [np.asarray(row["coarse"], dtype=np.float64) for row in rows]
        )
        truth_payload[f"{pde}_fine_common"] = np.stack(
            [np.asarray(row["fine"], dtype=np.float64) for row in rows]
        )
    selected_predictions = _load_selected_predictions(deployment_directory)
    candidate_root = Path(
        str(protocol["sources"]["candidate_artifact_directory"])
    ).resolve(strict=True)
    diagnostic_config = yaml.safe_load(
        (
            repository_root / str(protocol["sources"]["diagnostic_config"])
        ).read_text(encoding="utf-8")
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("post-reveal oracle candidate evaluation requires CUDA")
    configure_deterministic_inference()
    features_by_pde = {
        pde: common_features(pde, specs[pde], diagnostic_config)
        for pde in ("burgers", "reaction_diffusion")
    }
    candidate_rows: list[dict[str, Any]] = []
    oracle_inference_rows: list[dict[str, Any]] = []
    candidate_ids_by_cell: dict[str, tuple[str, ...]] = {}
    maximum_selected_replay_difference = 0.0
    maximum_refinement_difference = 0.0
    maximum_refinement_record: dict[str, Any] | None = None
    for cell_id in tuple(str(value) for value in protocol["candidate_cells"]):
        pde, architecture, ensemble = _cell_parts(cell_id)
        manifest = candidate_manifest(
            candidate_root,
            pde=pde,
            architecture=architecture,
            ensemble=ensemble,
        )
        all_candidate_ids = tuple(
            str(record["candidate_id"]) for record in manifest["candidates"]
        )
        grid = int(
            diagnostic_config["grids"][pde][
                "common_space" if pde == "burgers" else "common_interior"
            ]
        )
        candidate_ids, task_outputs, telemetry = infer_allowlisted_candidates(
            candidate_artifact_directory=candidate_root,
            pde=pde,
            architecture=architecture,
            ensemble=ensemble,
            allowlisted_candidate_ids=all_candidate_ids,
            features=features_by_pde[pde],
            grid=grid,
            device=device,
        )
        candidate_ids_by_cell[cell_id] = candidate_ids
        oracle_inference_rows.extend(
            {"cell_id": cell_id, "pde": pde, **row} for row in telemetry
        )
        selected_payload = selected_predictions[cell_id]
        if selected_payload["input_id"] != tuple(
            spec.sample_id for spec in specs[pde]
        ):
            raise RuntimeError("selected deployment input order changed")
        for selected_axis, candidate in enumerate(
            selected_payload["candidate_ids"]
        ):
            oracle_axis = candidate_ids.index(candidate)
            maximum_selected_replay_difference = max(
                maximum_selected_replay_difference,
                float(
                    np.max(
                        np.abs(
                            np.asarray(
                                selected_payload["task_outputs"][:, selected_axis],
                                dtype=np.float64,
                            )
                            - np.asarray(task_outputs[:, oracle_axis], dtype=np.float64)
                        )
                    )
                ),
            )
        weights = _metric_weights(pde, protocol)
        truth_by_id = {
            str(row["sample_id"]): (
                np.asarray(row["coarse"], dtype=np.float64),
                np.asarray(row["fine"], dtype=np.float64),
            )
            for row in truth_results[pde]
        }
        reduction_axes = tuple(range(1, task_outputs[:, 0].ndim))
        for input_index, spec in enumerate(specs[pde]):
            coarse_truth, fine_truth = truth_by_id[spec.sample_id]
            values = np.asarray(task_outputs[input_index], dtype=np.float64)
            coarse_losses = np.sum(
                weights[None, ...] * (values - coarse_truth[None, ...]) ** 2,
                axis=reduction_axes,
            )
            fine_losses = np.sum(
                weights[None, ...] * (values - fine_truth[None, ...]) ** 2,
                axis=reduction_axes,
            )
            for index, candidate in enumerate(candidate_ids):
                difference = abs(float(fine_losses[index] - coarse_losses[index]))
                maximum_refinement_difference = max(
                    maximum_refinement_difference, difference
                )
                if difference >= maximum_refinement_difference:
                    maximum_refinement_record = {
                        "cell_id": cell_id,
                        "input_id": spec.sample_id,
                        "candidate_id": candidate,
                        "coarse_loss": float(coarse_losses[index]),
                        "fine_loss": float(fine_losses[index]),
                        "absolute_refinement_difference": difference,
                    }
                candidate_rows.append(
                    {
                        "cell_id": cell_id,
                        "pde": pde,
                        "architecture": architecture,
                        "ensemble": ensemble,
                        "input_id": spec.sample_id,
                        "input_stratum": spec.split,
                        "candidate_index": index,
                        "candidate_id": candidate,
                        "coarse_loss": float(coarse_losses[index]),
                        "fine_loss": float(fine_losses[index]),
                        "absolute_refinement_difference": difference,
                    }
                )
    refinement_gate = float(
        protocol["truth"]["maximum_candidate_loss_refinement_difference"]
    )
    if maximum_refinement_difference > refinement_gate:
        failure = {
            "schema": "r084-library-selection-reveal-failure-v1",
            "status": "FAILED_TRUTH_REFINEMENT_GATE",
            "maximum_candidate_loss_refinement_difference": maximum_refinement_difference,
            "worst_refinement_record": maximum_refinement_record,
            "frozen_gate": refinement_gate,
            "truth_accessed": True,
            "ranking_metrics_emitted": False,
        }
        _write_json(output_directory / "failure.json", failure)
        raise RuntimeError("R084 truth refinement gate failed")
    if maximum_selected_replay_difference > float(
        protocol["deployment"]["maximum_selected_replay_difference"]
    ):
        raise RuntimeError("selected-only deployment replay gate failed")
    losses, input_ids, input_strata = _risk_tables(
        candidate_rows, candidate_ids_by_cell
    )
    deployment_risks = {
        cell_id: np.mean(values, axis=0) for cell_id, values in losses.items()
    }
    risk_rows = [
        {
            "cell_id": cell_id,
            "pde": cell_id.split(":")[0],
            "candidate_index": index,
            "candidate_id": candidate,
            "deployment_mean_truth_loss": float(deployment_risks[cell_id][index]),
            "deployment_input_count": losses[cell_id].shape[0],
        }
        for cell_id, candidates in candidate_ids_by_cell.items()
        for index, candidate in enumerate(candidates)
    ]
    selections = _read_csv(
        pretruth_directory / "selected_checkpoint_manifest.csv"
    )
    route_rows = _point_route_results(
        selections=selections,
        deployment_risks=deployment_risks,
        candidate_ids_by_cell=candidate_ids_by_cell,
        truth_tolerance=float(protocol["metrics"]["tolerant_oracle_best"]),
        denominator_floor=float(protocol["metrics"]["normalized_regret_floor"]),
    )
    random_expectation_rows = []
    for cell_id, risks in deployment_risks.items():
        candidates = candidate_ids_by_cell[cell_id]
        best = float(np.min(risks))
        worst = float(np.max(risks))
        denominator = max(
            worst - best,
            float(protocol["metrics"]["normalized_regret_floor"]),
        )
        tolerant_count = int(
            np.count_nonzero(
                risks
                <= best + float(protocol["metrics"]["tolerant_oracle_best"])
            )
        )
        for panel in input_manifest["audit_panels"][cell_id.split(":")[0]]:
            for budget in protocol["audit"]["budgets"]:
                random_expectation_rows.append(
                    {
                        "cell_id": cell_id,
                        "pde": cell_id.split(":")[0],
                        "audit_panel": panel["panel_id"],
                        "audit_budget": budget,
                        "selector": "random_expectation",
                        "selected_deployment_mean_loss": float(np.mean(risks)),
                        "absolute_regret": float(np.mean(risks) - best),
                        "normalized_regret": float(
                            (np.mean(risks) - best) / denominator
                        ),
                        "exact_oracle_best": 1.0 / len(candidates),
                        "tolerant_oracle_best": tolerant_count / len(candidates),
                        "oracle_top2": min(2, len(candidates)) / len(candidates),
                        "analytic_expectation_not_a_frozen_route": True,
                    }
                )
    selector_score_rows = _read_csv(pretruth_directory / "selector_scores.csv")
    ranking_rows = _ranking_results(
        selector_score_rows=selector_score_rows,
        deployment_risks=deployment_risks,
        candidate_ids_by_cell=candidate_ids_by_cell,
        truth_tolerance=float(protocol["metrics"]["tolerant_oracle_best"]),
    )
    selection_indices = _selection_lookup(selections, candidate_ids_by_cell)
    bootstrap_rows, bootstrap_arrays = _hierarchical_bootstrap(
        protocol=protocol,
        losses=losses,
        input_strata=input_strata,
        selection_indices=selection_indices,
        input_manifest=input_manifest,
        candidate_ids_by_cell=candidate_ids_by_cell,
    )
    cost_rows = _cost_results(
        protocol=protocol,
        pretruth_directory=pretruth_directory,
        deployment_directory=deployment_directory,
        route_rows=route_rows,
    )
    hypotheses = protocol["hypotheses"]
    h1_results = []
    propagated = bootstrap_arrays["24:propagated_physics:normalized_regret"]
    for baseline in hypotheses["H1"]["baselines"]:
        baseline_values = bootstrap_arrays[
            f"24:{baseline}:normalized_regret"
        ]
        difference = propagated - baseline_values
        lower, upper = np.quantile(difference, (0.025, 0.975), method="linear")
        h1_results.append(
            {
                "baseline": baseline,
                "mean_normalized_regret_difference": float(np.mean(difference)),
                "ci_low": float(lower),
                "ci_high": float(upper),
                "required_ci_high_less_than": 0.0,
                "passed": float(upper) < 0.0,
            }
        )
    h1_passed = all(row["passed"] for row in h1_results)
    h2_upper = float(np.quantile(propagated, 0.975, method="linear"))
    h2_threshold = float(hypotheses["H2"]["pooled_nreg_ci_upper"])
    h2_passed = h2_upper < h2_threshold
    observed_by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in route_rows:
        if int(row["audit_budget"]) == 24:
            observed_by_cell[(str(row["cell_id"]), str(row["selector"]))].append(row)
    cell_noninferiority = []
    cell_top2 = []
    for cell_id in candidate_ids_by_cell:
        prop_rows = observed_by_cell[(cell_id, "propagated_physics")]
        raw_rows = observed_by_cell[(cell_id, "raw_residual")]
        prop_mean = float(np.mean([float(row["normalized_regret"]) for row in prop_rows]))
        raw_mean = float(np.mean([float(row["normalized_regret"]) for row in raw_rows]))
        noninferior = prop_mean <= raw_mean + float(
            hypotheses["H3"]["cell_noninferiority_margin_nreg"]
        )
        top2_count = sum(bool(row["oracle_top2"]) for row in prop_rows)
        cell_noninferiority.append(
            {
                "cell_id": cell_id,
                "propagated_mean_nreg": prop_mean,
                "raw_mean_nreg": raw_mean,
                "passed": noninferior,
            }
        )
        cell_top2.append(
            {
                "cell_id": cell_id,
                "top2_count": top2_count,
                "panel_count": len(prop_rows),
                "passed": top2_count
                >= int(hypotheses["H3"]["minimum_top2_panels_per_cell"]),
            }
        )
    group_results = []
    for pde in ("burgers", "reaction_diffusion"):
        for architecture in ("fno", "cno"):
            cells = [
                cell
                for cell in candidate_ids_by_cell
                if cell.startswith(f"{pde}:{architecture}:")
            ]
            prop_mean = float(
                np.mean(
                    [
                        float(row["normalized_regret"])
                        for cell in cells
                        for row in observed_by_cell[(cell, "propagated_physics")]
                    ]
                )
            )
            raw_mean = float(
                np.mean(
                    [
                        float(row["normalized_regret"])
                        for cell in cells
                        for row in observed_by_cell[(cell, "raw_residual")]
                    ]
                )
            )
            group_results.append(
                {
                    "pde": pde,
                    "architecture": architecture,
                    "propagated_mean_nreg": prop_mean,
                    "raw_mean_nreg": raw_mean,
                    "passed": prop_mean < raw_mean,
                }
            )
    top2_cells_passed = sum(row["passed"] for row in cell_top2)
    h3_passed = (
        all(row["passed"] for row in cell_noninferiority)
        and top2_cells_passed
        >= int(hypotheses["H3"]["minimum_cells_passing_top2"])
        and all(row["passed"] for row in group_results)
    )
    b12_prop = bootstrap_arrays["12:propagated_physics:normalized_regret"]
    b12_raw = bootstrap_arrays["12:raw_residual:normalized_regret"]
    budget_secondary = {
        "b12_nreg_ci_upper": float(
            np.quantile(b12_prop, 0.975, method="linear")
        ),
        "b12_nreg_threshold": float(
            hypotheses["budget_scope"]["b12_pooled_nreg_ci_upper"]
        ),
        "b12_vs_raw_difference_ci_high": float(
            np.quantile(b12_prop - b12_raw, 0.975, method="linear")
        ),
    }
    budget_secondary["passed"] = (
        budget_secondary["b12_nreg_ci_upper"]
        < budget_secondary["b12_nreg_threshold"]
        and budget_secondary["b12_vs_raw_difference_ci_high"] < 0.0
    )
    primary_passed = h1_passed and h2_passed and h3_passed
    if primary_passed and budget_secondary["passed"]:
        verdict = "LIBRARY_SELECTION_PROSPECTIVELY_SUPPORTED"
    elif primary_passed:
        verdict = "SUPPORTED_ONLY_AT_LARGE_AUDIT_BUDGET"
    elif bool(hypotheses["fallback"]["r081_instancewise_supported"]):
        verdict = "INSTANCEWISE_RANKING_ONLY"
    else:
        verdict = "NOT_SUPPORTED"
    adjudication = {
        "H1": {"passed": h1_passed, "comparisons": h1_results},
        "H2": {
            "passed": h2_passed,
            "observed_pooled_nreg_ci_upper": h2_upper,
            "required_less_than": h2_threshold,
        },
        "H3": {
            "passed": h3_passed,
            "cell_noninferiority": cell_noninferiority,
            "cell_top2": cell_top2,
            "group_replication": group_results,
        },
        "budget_scope": budget_secondary,
        "primary_passed": primary_passed,
        "verdict": verdict,
    }
    _write_npz(output_directory / "truth_arrays.npz", **truth_payload)
    _write_csv(output_directory / "truth_solver_telemetry.csv", solver_rows)
    _write_csv(output_directory / "candidate_truth_losses.csv", candidate_rows)
    _write_csv(output_directory / "deployment_candidate_risks.csv", risk_rows)
    _write_csv(output_directory / "frozen_route_results.csv", route_rows)
    _write_csv(output_directory / "random_expectation.csv", random_expectation_rows)
    _write_csv(output_directory / "library_ranking_correlations.csv", ranking_rows)
    _write_csv(output_directory / "hierarchical_bootstrap_summary.csv", bootstrap_rows)
    _write_csv(output_directory / "cost_break_even.csv", cost_rows)
    _write_csv(output_directory / "oracle_inference_telemetry.csv", oracle_inference_rows)
    _write_json(output_directory / "adjudication.json", adjudication)
    summary = {
        "schema": REVEAL_SCHEMA,
        "status": "COMPLETE",
        "completed_at_utc": _utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "git": git,
        "authorization_path": str(authorization_path),
        "authorization_sha256": file_sha256(authorization_path),
        "freeze_artifact_manifest_sha256": file_sha256(
            freeze_directory / "artifact_manifest.json"
        ),
        "freeze_artifact_aggregate_sha256": freeze_manifest["aggregate_sha256"],
        "deployment_truth_input_count": 480,
        "deployment_truth_inputs_per_pde": 240,
        "audit_truth_input_count": 0,
        "silent_drop_count": 0,
        "maximum_candidate_loss_refinement_difference": maximum_refinement_difference,
        "refinement_gate": refinement_gate,
        "maximum_selected_only_replay_difference": maximum_selected_replay_difference,
        "independent_recomputation": independent,
        "deployment_q_compute_count": 0,
        "postreveal_all_candidate_inference_for_oracle_only": True,
        "bootstrap_replicates": int(
            protocol["statistics"]["bootstrap_replicates"]
        ),
        "bootstrap_seed": int(protocol["statistics"]["bootstrap_seed"]),
        "adjudication": adjudication,
        "claim_scope": (
            "new generator-defined inputs conditional on the eight frozen R062 "
            "checkpoint libraries; not a population claim over arbitrary PDEs "
            "or trained libraries"
        ),
    }
    _write_json(output_directory / "summary.json", summary)
    report = [
        "# R084 prospective library-selection result",
        "",
        f"**Verdict:** `{verdict}`",
        "",
        "The checkpoint choices were frozen on disjoint audit inputs before any "
        "deployment truth was solved. The selected-only deployment phase logged "
        "zero q/physics calls; all-candidate inference occurred only after reveal "
        "to evaluate the oracle fixed checkpoint.",
        "",
        "## Primary gates",
        "",
        f"- H1 baseline superiority: `{h1_passed}`",
        f"- H2 pooled B=24 NRegret upper bound: `{h2_upper:.6g}` < `{h2_threshold}`: `{h2_passed}`",
        f"- H3 cell/group replication: `{h3_passed}`",
        f"- B=12 sample-efficiency secondary gate: `{budget_secondary['passed']}`",
        "",
        "## Scope",
        "",
        "Inference is conditional on the eight frozen candidate libraries. "
        "Audit panels are repeated input samples, not independent model libraries. "
        "The cost table uses measured batched inference and CPU diagnostic wall "
        "time and excludes truth/oracle evaluation.",
    ]
    (output_directory / "REPORT.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    _artifact_manifest(
        output_directory,
        schema="r084-library-selection-reveal-manifest-v1",
    )
    return summary


__all__ = [
    "freeze_r084_reveal",
    "load_protocol",
    "materialize_r084_input_manifest",
    "run_r081_power_analysis",
    "run_r084_pretruth",
    "run_r084_reveal",
]
