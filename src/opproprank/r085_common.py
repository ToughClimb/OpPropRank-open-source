"""Authenticated candidate and fresh-input primitives shared by R085 phases."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

import opproprank.library as library_module
from opproprank.data import load_burgers_protocol
from opproprank.fresh_candidates import load_fresh_checkpoint
from opproprank.fresh_pretruth_pipeline import _predict_model, _retarget_model
from opproprank.fresh_protocol import EXPECTED_STRATA, _semantic_burgers_sha256
from opproprank.library_selection_deployment import common_features
from opproprank.r085_protocol import canonical_sha256, file_sha256
from opproprank.reaction_diffusion_data import (
    load_reaction_diffusion_protocol,
    semantic_descriptor_sha256 as reaction_semantic_sha256,
)


R085_INPUT_MANIFEST_SCHEMA = "r085-fresh-input-manifest-v1"


def _strict_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"R085 JSON payload is not a mapping: {path}")
    return value


def verify_r085_candidate_artifact(
    candidate_root: Path,
    *,
    expected_manifest_sha256: str,
) -> dict[str, Any]:
    """Verify every byte and return all 16 terminal library manifests."""

    root = candidate_root.resolve(strict=True)
    manifest_path = root / "artifact_manifest.json"
    if file_sha256(manifest_path) != expected_manifest_sha256:
        raise RuntimeError("R085 candidate artifact authorization mismatch")
    manifest = _strict_json(manifest_path)
    records = manifest.get("files")
    if (
        manifest.get("schema") != "r085-candidate-production-manifest-v1"
        or not isinstance(records, list)
        or canonical_sha256(records) != manifest.get("aggregate_sha256")
    ):
        raise RuntimeError("R085 candidate artifact manifest changed")
    declared: set[str] = set()
    for record in records:
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("R085 candidate artifact contains unsafe path")
        path = root / relative
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != int(record["bytes"])
            or file_sha256(path) != str(record["sha256"])
        ):
            raise RuntimeError(f"R085 candidate payload changed: {relative}")
        declared.add(relative.as_posix())
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if actual != declared:
        raise RuntimeError("R085 candidate artifact file set changed")
    result = _strict_json(root / "result.json")
    if (
        result.get("status") != "R085_CANDIDATES_FROZEN"
        or result.get("library_count_completed") != 16
        or result.get("library_count_failed") != 0
        or result.get("fresh_ood_inputs_used_for_training") is not False
        or result.get("fresh_ood_truth_accessed") is not False
    ):
        raise RuntimeError("R085 candidate production is not scientifically complete")
    libraries: dict[str, dict[str, Any]] = {}
    for terminal in result["results"]:
        if terminal.get("status") != "completed":
            raise RuntimeError("R085 candidate library lacks completed terminal state")
        path = Path(str(terminal["manifest_path"])).resolve(strict=True)
        if root not in path.parents or file_sha256(path) != terminal["manifest_sha256"]:
            raise RuntimeError("R085 library terminal manifest changed")
        value = _strict_json(path)
        identifier = str(value["library_id"])
        if (
            value.get("status") != "frozen"
            or value.get("candidate_count") != 8
            or len(value.get("candidates", ())) != 8
            or identifier in libraries
        ):
            raise RuntimeError("R085 library manifest contract changed")
        libraries[identifier] = value
    if len(libraries) != 16:
        raise RuntimeError("R085 candidate library universe changed")
    return {
        "root": str(root),
        "artifact_manifest_sha256": expected_manifest_sha256,
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
        "verified_file_count": len(records),
        "result_sha256": file_sha256(root / "result.json"),
        "libraries": libraries,
    }


def _population_config(
    *,
    template_path: Path,
    root_seed: int,
    count_per_stratum: int,
    destination: Path,
) -> dict[str, Any]:
    with template_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("R085 input template is not a mapping")
    value["root_seed"] = int(root_seed)
    value["counts"]["train"] = 1
    value["counts"]["id_validation"] = 1
    for stratum in EXPECTED_STRATA:
        value["counts"][stratum] = int(count_per_stratum)
    rendered = yaml.safe_dump(value, sort_keys=False).encode("utf-8")
    library_module._publish_new_bytes(destination, rendered)
    return {
        "path": str(destination.resolve()),
        "sha256": file_sha256(destination),
        "root_seed": root_seed,
        "count_per_stratum": count_per_stratum,
    }


def _semantic_hash(pde: str, descriptor: Mapping[str, Any]) -> str:
    return (
        _semantic_burgers_sha256(descriptor)
        if pde == "burgers"
        else reaction_semantic_sha256(descriptor)
    )


def _prior_semantic_registry(
    repository_root: Path,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    """Load the historical input boundary without importing reveal code."""

    registry = {"burgers": set(), "reaction_diffusion": set()}
    sources: list[dict[str, Any]] = []
    source_contracts = protocol["source_contracts"]
    for pde in ("burgers", "reaction_diffusion"):
        key = (
            "burgers_data_template"
            if pde == "burgers"
            else "reaction_diffusion_data_template"
        )
        path = (repository_root / str(source_contracts[key])).resolve(strict=True)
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
        Path(str(source_contracts["historical_artifact_root"])),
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


def historical_registry_evidence(
    repository_root: Path,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Build a path-stable, hash-authenticated historical overlap boundary."""

    hashes, sources = _prior_semantic_registry(repository_root, protocol)
    historical_root = Path(
        str(protocol["source_contracts"]["historical_artifact_root"])
    ).resolve(strict=True)
    normalized: list[dict[str, Any]] = []
    for source in sources:
        if source["kind"] == "candidate_train_id_source_config":
            key = (
                "burgers_data_template"
                if source["pde"] == "burgers"
                else "reaction_diffusion_data_template"
            )
            normalized.append(
                {
                    "kind": source["kind"],
                    "pde": source["pde"],
                    "path": protocol["source_contracts"][key],
                    "sha256": source["sha256"],
                    "semantic_descriptor_count": source[
                        "semantic_descriptor_count"
                    ],
                }
            )
            continue
        path = Path(str(source["path"])).resolve(strict=True)
        if historical_root not in path.parents:
            raise RuntimeError("historical input manifest escapes its frozen root")
        normalized.append(
            {
                **{key: value for key, value in source.items() if key != "path"},
                "path": path.relative_to(historical_root).as_posix(),
            }
        )
    evidence = {
        "schema": "r085-historical-semantic-registry-evidence-v1",
        "semantic_counts": {key: len(value) for key, value in hashes.items()},
        "sources": normalized,
        "sources_aggregate_sha256": canonical_sha256(normalized),
    }
    return hashes, evidence


def materialize_r085_input_manifest(
    *,
    repository_root: Path,
    protocol: Mapping[str, Any],
    candidate_root: Path,
    output_directory: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, tuple[Any, ...]]]]:
    """Generate all fresh descriptors and prove cohort/candidate disjointness."""

    configs_root = output_directory / "resolved_input_configs"
    configs_root.mkdir(exist_ok=False)
    templates = {
        "burgers": repository_root
        / str(protocol["source_contracts"]["burgers_data_template"]),
        "reaction_diffusion": repository_root
        / str(protocol["source_contracts"]["reaction_diffusion_data_template"]),
    }
    counts = {"instancewise": 80, "audit": 384, "deployment": 320}
    resolved: dict[str, dict[str, dict[str, Any]]] = {}
    specs: dict[str, dict[str, tuple[Any, ...]]] = {}
    populations: dict[str, Any] = {}
    fresh_hashes = {"burgers": set(), "reaction_diffusion": set()}
    historical, historical_evidence = historical_registry_evidence(
        repository_root, protocol
    )
    candidate_hashes = {"burgers": set(), "reaction_diffusion": set()}
    for config_path in sorted((candidate_root / "resolved_input_configs").glob("*.yaml")):
        pde = "reaction_diffusion" if config_path.name.startswith("reaction_diffusion") else "burgers"
        manifest = (
            load_burgers_protocol(config_path)
            if pde == "burgers"
            else load_reaction_diffusion_protocol(config_path)
        )
        candidate_hashes[pde].update(
            _semantic_hash(pde, sample.to_dict())
            for sample in manifest.samples
            if sample.split in {"train", "id_validation"}
        )
    if any(len(candidate_hashes[pde]) != 4 * 2304 for pde in candidate_hashes):
        raise RuntimeError("R085 candidate supervised semantic population changed")

    for population in ("instancewise", "audit", "deployment"):
        resolved[population] = {}
        specs[population] = {}
        population_records: dict[str, list[dict[str, Any]]] = {}
        for pde in ("burgers", "reaction_diffusion"):
            config_path = configs_root / f"{population}_{pde}.yaml"
            root_seed = int(protocol["fresh_inputs"][population]["root_seed"][pde])
            resolved[population][pde] = _population_config(
                template_path=templates[pde],
                root_seed=root_seed,
                count_per_stratum=counts[population],
                destination=config_path,
            )
            manifest = (
                load_burgers_protocol(config_path)
                if pde == "burgers"
                else load_reaction_diffusion_protocol(config_path)
            )
            selected = tuple(
                sample for stratum in EXPECTED_STRATA for sample in manifest.split(stratum)
            )
            if len(selected) != 3 * counts[population]:
                raise RuntimeError("R085 fresh population count changed")
            records: list[dict[str, Any]] = []
            for sample in selected:
                descriptor = sample.to_dict()
                digest = _semantic_hash(pde, descriptor)
                if digest in historical[pde] or digest in candidate_hashes[pde]:
                    raise RuntimeError("R085 fresh input overlaps prior/candidate data")
                if digest in fresh_hashes[pde]:
                    raise RuntimeError("R085 fresh input cohorts overlap")
                fresh_hashes[pde].add(digest)
                records.append(
                    {
                        "sample_id": sample.sample_id,
                        "input_stratum": sample.split,
                        "descriptor": descriptor,
                        "semantic_sha256": digest,
                    }
                )
            specs[population][pde] = selected
            population_records[pde] = records
        populations[population] = {
            "pdes": population_records,
            "aggregate_sha256": canonical_sha256(population_records),
        }

    panels: dict[str, list[dict[str, Any]]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        grouped: dict[str, list[str]] = defaultdict(list)
        for record in populations["audit"]["pdes"][pde]:
            grouped[str(record["input_stratum"])].append(str(record["sample_id"]))
        rng = np.random.default_rng(
            int(protocol["fresh_inputs"]["audit"]["panel_order_seed"][pde])
        )
        orders = {
            stratum: rng.permutation(sorted(grouped[stratum])).tolist()
            for stratum in EXPECTED_STRATA
        }
        values = []
        for panel_index in range(8):
            per_stratum = {
                stratum: orders[stratum][48 * panel_index : 48 * (panel_index + 1)]
                for stratum in EXPECTED_STRATA
            }
            budgets = {
                str(budget): [
                    input_id
                    for stratum in EXPECTED_STRATA
                    for input_id in per_stratum[stratum][: budget // 3]
                ]
                for budget in (24, 48, 96, 144)
            }
            values.append(
                {
                    "panel_id": f"{pde}:panel-{panel_index:02d}",
                    "stratum_order": per_stratum,
                    "budgets": budgets,
                }
            )
        if len({item for panel in values for item in panel["budgets"]["144"]}) != 1152:
            raise RuntimeError("R085 audit panels are not disjoint")
        panels[pde] = values

    waves: dict[str, list[dict[str, Any]]] = {}
    for pde in ("burgers", "reaction_diffusion"):
        grouped = defaultdict(list)
        for record in populations["deployment"]["pdes"][pde]:
            grouped[str(record["input_stratum"])].append(str(record["sample_id"]))
        waves[pde] = [
            {
                "wave_id": f"{pde}:wave-{wave:02d}",
                "input_ids": [
                    item
                    for stratum in EXPECTED_STRATA
                    for item in sorted(grouped[stratum])[80 * wave : 80 * (wave + 1)]
                ],
            }
            for wave in range(4)
        ]
        if len({item for wave in waves[pde] for item in wave["input_ids"]}) != 960:
            raise RuntimeError("R085 deployment waves are not disjoint")

    manifest = {
        "schema": R085_INPUT_MANIFEST_SCHEMA,
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "resolved_configs": resolved,
        "populations": populations,
        "audit_panels": panels,
        "deployment_waves": waves,
        "historical_semantic_registry": historical_evidence,
        "candidate_supervised_semantic_counts": {
            key: len(value) for key, value in candidate_hashes.items()
        },
        "fresh_semantic_counts": {
            key: len(value) for key, value in fresh_hashes.items()
        },
        "overlap_count": 0,
    }
    manifest["aggregate_sha256"] = canonical_sha256(manifest)
    return manifest, specs


def infer_r085_library(
    *,
    candidate_root: Path,
    library_manifest: Mapping[str, Any],
    features: np.ndarray,
    grid: int,
    batch_size: int,
    device: torch.device,
) -> tuple[tuple[str, ...], np.ndarray, list[dict[str, Any]]]:
    """Run all eight authenticated candidates on one frozen common grid."""

    pde = str(library_manifest["pde"])
    architecture = str(library_manifest["architecture"])
    replicate = str(library_manifest["replicate"])
    outputs: list[np.ndarray] = []
    identifiers: list[str] = []
    telemetry: list[dict[str, Any]] = []
    root = candidate_root.resolve(strict=True)
    for record in library_manifest["candidates"]:
        checkpoint = Path(str(record["checkpoint_path"])).resolve(strict=True)
        if root not in checkpoint.parents:
            raise RuntimeError("R085 checkpoint escapes candidate artifact")
        model, payload = load_fresh_checkpoint(
            checkpoint,
            expected_sha256=str(record["checkpoint_sha256"]),
            expected_pde=pde,
            expected_architecture=architecture,
            expected_ensemble=replicate,
        )
        if int(payload["seed"]) != int(record["seed"]) or int(payload["epoch"]) != int(record["epoch"]):
            raise RuntimeError("R085 checkpoint identity changed")
        active = _retarget_model(model, pde=pde, architecture=architecture, grid=grid).to(device)
        values, seconds, replay = _predict_model(
            active,
            np.asarray(features, dtype=np.float32),
            batch_size=batch_size,
            device=device,
        )
        if values.shape != features.shape[:-1]:
            raise RuntimeError("R085 checkpoint output shape changed")
        if pde == "burgers":
            hard_error = float(np.max(np.abs(values[:, 0] - features[:, 0, :, 0])))
        else:
            hard_error = float(
                np.max(
                    np.abs(
                        np.concatenate(
                            (values[:, 0].ravel(), values[:, -1].ravel(), values[:, :, 0].ravel(), values[:, :, -1].ravel())
                        )
                    )
                )
            )
        if hard_error != 0.0 or replay > 1.0e-8:
            raise RuntimeError("R085 checkpoint replay/hard constraint failed")
        identifiers.append(str(record["candidate_id"]))
        outputs.append(np.asarray(values, dtype=np.float32))
        telemetry.append(
            {
                "candidate_id": record["candidate_id"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "seconds": seconds,
                "seconds_per_sample": seconds / len(features),
                "batch_size": batch_size,
                "first_batch_replay_max_abs": replay,
                "hard_constraint_max_abs": hard_error,
            }
        )
        if active is not model:
            del active
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(identifiers) != 8 or len(set(identifiers)) != 8:
        raise RuntimeError("R085 candidate identifiers changed")
    return tuple(identifiers), np.stack(outputs, axis=1), telemetry


__all__ = [
    "R085_INPUT_MANIFEST_SCHEMA",
    "common_features",
    "infer_r085_library",
    "materialize_r085_input_manifest",
    "verify_r085_candidate_artifact",
]
