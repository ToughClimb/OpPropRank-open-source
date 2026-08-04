"""Capability-isolated selected-checkpoint deployment for prospective R084.

This module deliberately imports neither the R084 analysis module nor any
truth, residual, tangent, or physics-correction implementation.  It validates
the frozen pretruth artifact and performs ordinary inference for the union of
checkpoints named by the already-frozen counterfactual routes.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

from .library_selection_deployment import (
    canonical_sha256,
    common_features,
    configure_deterministic_inference,
    file_sha256,
    infer_allowlisted_candidates,
    specs_from_manifest,
)


PROTOCOL_SCHEMA = "r084-library-selection-protocol-v1"
DEPLOYMENT_SCHEMA = "r084-selected-only-deployment-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if path.exists() or not rows:
        raise FileExistsError(path)
    fields = list(rows[0])
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_npz(path: Path, **arrays: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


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
    return {"commit": commit, "short_commit": commit[:12], "tracked_dirty": bool(tracked)}


def _verify_artifact(directory: Path) -> dict[str, Any]:
    manifest_path = directory / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("files")
    if not isinstance(records, list) or manifest.get(
        "aggregate_sha256"
    ) != canonical_sha256(records):
        raise RuntimeError("artifact manifest aggregate changed")
    declared = {str(record["path"]) for record in records}
    actual = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if declared != actual:
        raise RuntimeError("artifact file set changed")
    for record in records:
        path = directory / str(record["path"])
        if (
            path.stat().st_size != int(record["bytes"])
            or file_sha256(path) != str(record["sha256"])
        ):
            raise RuntimeError(f"artifact payload changed: {path}")
    return manifest


def _load_protocol(path: Path) -> dict[str, Any]:
    protocol = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        not isinstance(protocol, dict)
        or protocol.get("schema") != PROTOCOL_SCHEMA
        or protocol.get("status") != "PRETRUTH_PROTOCOL_FROZEN"
    ):
        raise RuntimeError("R084 deployment protocol identity changed")
    candidate_root = Path(
        str(protocol["sources"]["candidate_artifact_directory"])
    ).resolve(strict=True)
    manifest_path = candidate_root / "artifact_manifest.json"
    if file_sha256(manifest_path) != str(
        protocol["sources"]["candidate_artifact_manifest_sha256"]
    ):
        raise RuntimeError("R084 deployment candidate manifest changed")
    candidate_artifact = _verify_artifact(candidate_root)
    if (
        candidate_artifact["aggregate_sha256"]
        != str(protocol["sources"]["candidate_artifact_aggregate_sha256"])
        or len(candidate_artifact["files"])
        != int(protocol["sources"]["candidate_artifact_file_count"])
    ):
        raise RuntimeError("R084 deployment candidate payload changed")
    return protocol


def _artifact_manifest(output: Path) -> dict[str, Any]:
    records = [
        {
            "path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    ]
    value = {
        "schema": "r084-selected-only-deployment-manifest-v1",
        "files": records,
        "aggregate_sha256": canonical_sha256(records),
    }
    _write_json(output / "artifact_manifest.json", value)
    return value


def _cell_parts(cell_id: str) -> tuple[str, str, str]:
    parts = tuple(cell_id.split(":"))
    if len(parts) != 3:
        raise ValueError(cell_id)
    return parts  # type: ignore[return-value]


def run_selected_only_deployment(
    *,
    repository_root: Path,
    protocol_path: Path,
    pretruth_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    if output_directory.exists():
        raise FileExistsError(output_directory)
    repository_root = repository_root.resolve(strict=True)
    git = _git_state(repository_root)
    if git["tracked_dirty"]:
        raise RuntimeError("selected-only deployment requires tracked-clean git")
    protocol_path = protocol_path.resolve(strict=True)
    protocol = _load_protocol(protocol_path)
    pretruth_directory = pretruth_directory.resolve(strict=True)
    pretruth_manifest = _verify_artifact(pretruth_directory)
    pretruth_summary = json.loads(
        (pretruth_directory / "summary.json").read_text(encoding="utf-8")
    )
    if (
        pretruth_summary.get("git", {}).get("commit") != git["commit"]
        or pretruth_summary.get("fresh_truth_accessed") is not False
        or pretruth_summary.get("deployment_q_computed") is not False
        or pretruth_summary.get("protocol_sha256") != file_sha256(protocol_path)
    ):
        raise RuntimeError("selected-only deployment pretruth binding changed")
    source_manifest = json.loads(
        (pretruth_directory / "source_manifest.json").read_text(encoding="utf-8")
    )
    source_records = source_manifest["source_files"] + source_manifest["candidate_files"]
    if source_manifest.get("aggregate_sha256") != canonical_sha256(source_records):
        raise RuntimeError("selected-only deployment source aggregate changed")
    candidate_verification = source_manifest.get("candidate_artifact_verification", {})
    if (
        candidate_verification.get("artifact_manifest_sha256")
        != str(protocol["sources"]["candidate_artifact_manifest_sha256"])
        or candidate_verification.get("artifact_aggregate_sha256")
        != str(protocol["sources"]["candidate_artifact_aggregate_sha256"])
        or int(candidate_verification.get("verified_file_count", -1))
        != int(protocol["sources"]["candidate_artifact_file_count"])
        or candidate_verification.get("all_declared_payloads_verified") is not True
    ):
        raise RuntimeError("selected-only deployment candidate verification changed")
    for record in source_records:
        if file_sha256(Path(str(record["path"]))) != str(record["sha256"]):
            raise RuntimeError("selected-only deployment source changed")

    input_manifest = json.loads(
        (pretruth_directory / "input_manifest.json").read_text(encoding="utf-8")
    )
    specs = specs_from_manifest(input_manifest, population="deployment")
    selections = _read_csv(pretruth_directory / "selected_checkpoint_manifest.csv")
    expected_routes = (
        len(protocol["candidate_cells"])
        * int(protocol["audit"]["panels_per_pde"])
        * len(protocol["audit"]["budgets"])
        * len(protocol["selectors"])
    )
    if len(selections) != expected_routes:
        raise RuntimeError("selected-only deployment route population changed")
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
    expected_route_keys = {
        (cell_id, panel_id, int(budget), str(selector))
        for cell_id in (str(value) for value in protocol["candidate_cells"])
        for panel_id in panel_ids[cell_id.split(":")[0]]
        for budget in protocol["audit"]["budgets"]
        for selector in protocol["selectors"]
    }
    allowed_by_cell: dict[str, set[str]] = {
        str(cell): set() for cell in protocol["candidate_cells"]
    }
    route_keys: set[tuple[str, str, int, str]] = set()
    for row in selections:
        key = (
            str(row["cell_id"]),
            str(row["audit_panel"]),
            int(row["audit_budget"]),
            str(row["selector"]),
        )
        if key in route_keys or key[0] not in allowed_by_cell:
            raise RuntimeError("selected-only deployment route key changed")
        route_keys.add(key)
        allowed_by_cell[key[0]].add(str(row["selected_checkpoint"]))
    if route_keys != expected_route_keys:
        raise RuntimeError("selected-only routes differ from protocol universe")

    candidate_root = Path(
        str(protocol["sources"]["candidate_artifact_directory"])
    ).resolve(strict=True)
    diagnostic_path = (
        repository_root / str(protocol["sources"]["diagnostic_config"])
    ).resolve(strict=True)
    if file_sha256(diagnostic_path) != str(
        protocol["sources"]["diagnostic_config_sha256"]
    ):
        raise RuntimeError("selected-only deployment feature config changed")
    diagnostic_config = yaml.safe_load(diagnostic_path.read_text(encoding="utf-8"))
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
            input_id=np.asarray([spec.sample_id for spec in specs[pde]], dtype=np.str_),
            candidate_ids=np.asarray(candidate_ids, dtype=np.str_),
            task_outputs=np.asarray(task_outputs, dtype=np.float32),
        )
        cell_routes = [row for row in selections if str(row["cell_id"]) == cell_id]
        prediction_records.append(
            {
                "cell_id": cell_id,
                "path": path.relative_to(output_directory).as_posix(),
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
                "allowlisted_candidate_count": len(candidate_ids),
                "route_count": len(cell_routes),
            }
        )
        telemetry_rows.extend(
            {"cell_id": cell_id, "pde": pde, **record} for record in telemetry
        )
        for row in cell_routes:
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
        "pretruth_artifact_aggregate_sha256": pretruth_manifest["aggregate_sha256"],
        "route_count": len(route_rows),
        "input_count": 480,
        "q_compute_count": 0,
        "physics_diagnostic_compute_count": 0,
        "truth_access_count": 0,
        "fresh_truth_materialized": False,
        "fresh_truth_accessed": False,
        "deployment_module": "opproprank.library_selection_deployment_phase",
        "deployment_module_sha256": file_sha256(Path(__file__)),
        "note": (
            "The union is an execution optimization across frozen hypothetical "
            "routes; every route names exactly one checkpoint."
        ),
    }
    _write_json(output_directory / "summary.json", summary)
    manifest = _artifact_manifest(output_directory)
    return {
        **summary,
        "artifact_manifest_sha256": file_sha256(
            output_directory / "artifact_manifest.json"
        ),
        "artifact_aggregate_sha256": manifest["aggregate_sha256"],
    }


__all__ = ["run_selected_only_deployment"]
