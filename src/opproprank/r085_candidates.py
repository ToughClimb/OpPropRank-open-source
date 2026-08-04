"""ID-only production of the 16 fresh R085 candidate libraries.

The R062 implementation intentionally hard-codes its eight original cells.
This module reuses the audited model/training primitive while making the
library replicate an explicit experimental unit.  Reserve seeds are consumed
only after a deterministic train/ID failure; OOD descriptors and truth are not
accepted by this API.
"""

from __future__ import annotations

import json
from pathlib import Path
import traceback
from typing import Any, Mapping

import numpy as np
import torch

import opproprank.fresh_candidates as fresh
import opproprank.library as library_module
from opproprank.models import trainable_parameter_capacity
from opproprank.r085_protocol import library_id
from opproprank.training import canonical_sha256, file_sha256


R085_LIBRARY_SCHEMA = "r085-fresh-candidate-library-v1"
R085_LIBRARY_FAILURE_SCHEMA = "r085-fresh-candidate-library-failure-v1"


class R085ScientificTrainingFailure(RuntimeError):
    """Frozen primary/reserve seeds exhausted solely by ID-only failures."""


def _read_failure(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError("training failure payload must be a mapping")
    return value


def _validate_provenance(provenance: Mapping[str, Any], *, pde: str) -> None:
    if provenance.get("fresh_ood_truth_accessed") is not False:
        raise ValueError("R085 candidate production forbids OOD truth access")
    if provenance.get("fresh_ood_inputs_used_for_training") is not False:
        raise ValueError("R085 candidate production forbids OOD inputs")
    if provenance.get("allowed_supervised_splits") != [
        "train",
        "id_validation",
    ]:
        raise ValueError("R085 supervised split allowlist changed")
    records = provenance.get("supervised_data")
    if not isinstance(records, Mapping) or pde not in records:
        raise ValueError("R085 authenticated supervised-data record is missing")


def train_r085_candidate_library(
    *,
    candidate_contract: Mapping[str, Any],
    library_specification: Mapping[str, Any],
    train_dataset: fresh.SupervisedFieldDataset,
    id_dataset: fresh.SupervisedFieldDataset,
    device: torch.device,
    artifact_directory: Path,
    provenance: Mapping[str, Any],
) -> Path:
    """Train one frozen eight-candidate library with ID-only reserve use."""

    pde = str(library_specification["pde"])
    architecture = str(library_specification["architecture"])
    replicate = str(library_specification["replicate"])
    identifier = library_id(library_specification)
    primary_seeds = tuple(
        int(value) for value in library_specification["primary_seeds"]
    )
    reserve_seeds = tuple(
        int(value) for value in library_specification["reserve_seeds"]
    )
    if pde not in fresh.SUPPORTED_PDES or architecture not in fresh.SUPPORTED_ARCHITECTURES:
        raise ValueError("unsupported R085 candidate cell")
    if (
        replicate not in {"r1", "r2", "r3", "r4"}
        or len(primary_seeds) != 4
        or len(reserve_seeds) != 2
        or len(set(primary_seeds + reserve_seeds)) != 6
    ):
        raise ValueError("R085 library seed contract is invalid")
    _validate_provenance(provenance, pde=pde)
    expected_train = int(candidate_contract["candidates"]["train_sample_count"])
    expected_id = int(
        candidate_contract["candidates"]["id_validation_sample_count"]
    )
    expected_records = provenance["supervised_data"][pde]
    fresh._validate_dataset(
        train_dataset,
        split="train",
        pde=pde,
        expected_count=expected_train,
        expected_record=expected_records["train"],
    )
    fresh._validate_dataset(
        id_dataset,
        split="id_validation",
        pde=pde,
        expected_count=expected_id,
        expected_record=expected_records["id_validation"],
    )
    if set(train_dataset.sample_ids) & set(id_dataset.sample_ids):
        raise ValueError("R085 train and ID sample IDs overlap")
    if train_dataset.targets.shape[1:] != id_dataset.targets.shape[1:]:
        raise ValueError("R085 train and ID grids differ")

    model_config = fresh._model_config(
        candidate_contract,
        pde=pde,
        architecture=architecture,
    )
    training_config = fresh.FreshTrainingConfig.from_protocol(
        candidate_contract,
        pde=pde,
        architecture=architecture,
    )
    if tuple(training_config.checkpoint_epochs) != tuple(
        int(value)
        for value in candidate_contract["candidates"]["checkpoint_epochs"]
    ):
        raise RuntimeError("candidate checkpoint epochs do not match the contract")

    root = library_module._ensure_real_directory(artifact_directory, create=True)
    manifest_path = root / "candidate_library_manifest.json"
    failure_path = root / "candidate_library_failure.json"
    runs_directory = root / "runs"
    for path in (manifest_path, failure_path, runs_directory):
        if library_module._path_lexists(path):
            raise FileExistsError(path)
    runs_directory.mkdir(exist_ok=False)

    successful_runs: list[dict[str, Any]] = []
    attempted_runs: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    reserve_index = 0
    active_seed: int | None = None
    try:
        for slot, primary_seed in enumerate(primary_seeds):
            seed = primary_seed
            attempt = 0
            while True:
                active_seed = seed
                role = "primary" if attempt == 0 else "reserve"
                run_directory = (
                    runs_directory
                    / f"slot_{slot:02d}_attempt_{attempt:02d}_seed_{seed}"
                )
                run_provenance = {
                    **dict(provenance),
                    "r085_library_schema": R085_LIBRARY_SCHEMA,
                    "library_id": identifier,
                    "pde": pde,
                    "architecture": architecture,
                    "replicate": replicate,
                    "training_slot": slot,
                    "attempt_index": attempt,
                    "seed_role": role,
                    "primary_seed": primary_seed,
                    "active_seed": seed,
                    "frozen_primary_seeds": list(primary_seeds),
                    "frozen_reserve_seeds": list(reserve_seeds),
                    "fresh_ood_inputs_used_for_training": False,
                    "fresh_ood_truth_accessed": False,
                }
                try:
                    summary = fresh._train_one_run(
                        train_dataset=train_dataset,
                        id_dataset=id_dataset,
                        pde=pde,
                        architecture=architecture,
                        ensemble=replicate,
                        seed=seed,
                        model_config=model_config,
                        training_config=training_config,
                        device=device,
                        artifact_directory=run_directory,
                        provenance=run_provenance,
                    )
                except (
                    library_module.CandidateEligibilityError,
                    FloatingPointError,
                ) as error:
                    run_failure_path = run_directory / "failure.json"
                    failure = _read_failure(run_failure_path)
                    attempted_runs.append(
                        {
                            "training_slot": slot,
                            "attempt_index": attempt,
                            "seed": seed,
                            "seed_role": role,
                            "status": "id_only_failure",
                            "failure_path": str(run_failure_path.resolve()),
                            "failure_sha256": file_sha256(run_failure_path),
                            "failure": failure,
                        }
                    )
                    if reserve_index >= len(reserve_seeds):
                        raise R085ScientificTrainingFailure(
                            "R085 deterministic reserve seeds were exhausted"
                        ) from error
                    replacement_seed = reserve_seeds[reserve_index]
                    reserve_index += 1
                    replacements.append(
                        {
                            "training_slot": slot,
                            "failed_seed": seed,
                            "failed_seed_role": role,
                            "replacement_seed": replacement_seed,
                            "reason": type(error).__name__,
                            "reason_message": str(error),
                            "failure_sha256": file_sha256(run_failure_path),
                            "ood_inputs_consulted": False,
                            "ood_truth_consulted": False,
                        }
                    )
                    seed = replacement_seed
                    attempt += 1
                    continue

                if (
                    summary["status"] != "completed"
                    or summary["checkpoint_count"] != 2
                    or summary["all_checkpoints_eligible"] is not True
                ):
                    raise RuntimeError("R085 completed run violates its ID contract")
                attempted_runs.append(
                    {
                        "training_slot": slot,
                        "attempt_index": attempt,
                        "seed": seed,
                        "seed_role": role,
                        "status": "completed",
                        "metrics_path": summary["metrics_path"],
                        "metrics_sha256": file_sha256(Path(summary["metrics_path"])),
                    }
                )
                for checkpoint in summary["checkpoints"]:
                    epoch = int(checkpoint["epoch"])
                    checkpoint_path = Path(checkpoint["path"])
                    loaded, payload = fresh.load_fresh_checkpoint(
                        checkpoint_path,
                        expected_sha256=str(checkpoint["sha256"]),
                        expected_pde=pde,
                        expected_architecture=architecture,
                        expected_ensemble=replicate,
                    )
                    if (
                        payload["seed"] != seed
                        or payload["epoch"] != epoch
                        or payload["provenance"] != run_provenance
                        or trainable_parameter_capacity(loaded)
                        != summary["parameter_capacity"]
                    ):
                        raise RuntimeError("R085 checkpoint replay evidence mismatch")
                    candidates.append(
                        {
                            "candidate_id": fresh._candidate_id(
                                pde=pde,
                                architecture=architecture,
                                ensemble=replicate,
                                seed=seed,
                                epoch=epoch,
                            ),
                            "training_slot": slot,
                            "attempt_index": attempt,
                            "seed": seed,
                            "seed_role": role,
                            "epoch": epoch,
                            "checkpoint_path": str(checkpoint_path.resolve()),
                            "checkpoint_sha256": str(checkpoint["sha256"]),
                            "checkpoint_provenance_sha256": canonical_sha256(
                                run_provenance
                            ),
                            "id_validation": checkpoint["id_validation"],
                            "id_eligibility": checkpoint["id_eligibility"],
                        }
                    )
                successful_runs.append(
                    {
                        "training_slot": slot,
                        "attempt_index": attempt,
                        "seed": seed,
                        "seed_role": role,
                        "metrics_path": summary["metrics_path"],
                        "metrics_sha256": file_sha256(Path(summary["metrics_path"])),
                        "checkpoint_count": summary["checkpoint_count"],
                        "all_checkpoints_eligible": True,
                        "training_wall_seconds": summary["training_wall_seconds"],
                        "peak_cuda_memory_bytes": summary["peak_cuda_memory_bytes"],
                        "parameter_capacity": summary["parameter_capacity"],
                        "provenance": run_provenance,
                    }
                )
                break

        if (
            len(successful_runs) != 4
            or len(candidates) != 8
            or len({value["candidate_id"] for value in candidates}) != 8
        ):
            raise RuntimeError("R085 library did not produce four runs/eight candidates")
        expected_capacity = trainable_parameter_capacity(
            fresh._build_model(
                pde=pde,
                architecture=architecture,
                config=model_config,
            )
        )
        if any(
            value["parameter_capacity"] != expected_capacity
            for value in successful_runs
        ):
            raise RuntimeError("R085 training-run capacity changed")
        manifest = {
            "schema": R085_LIBRARY_SCHEMA,
            "status": "frozen",
            "library_id": identifier,
            "pde": pde,
            "architecture": architecture,
            "replicate": replicate,
            "candidate_count": 8,
            "candidate_axis_order": [
                "frozen training slot",
                "mid/final checkpoint order",
            ],
            "frozen_primary_seeds": list(primary_seeds),
            "frozen_reserve_seeds": list(reserve_seeds),
            "successful_seeds": [value["seed"] for value in successful_runs],
            "checkpoint_epochs": list(training_config.checkpoint_epochs),
            "model_config": model_config.to_dict(),
            "training_config": training_config.to_dict(),
            "parameter_capacity": expected_capacity,
            "train_sample_count": len(train_dataset),
            "id_validation_sample_count": len(id_dataset),
            "output_shape": list(id_dataset.targets.shape[-2:]),
            "eligibility_contract": {
                "data_splits": ["train", "id_validation"],
                "maximum_id_relative_l2": training_config.maximum_id_relative_l2,
                "hard_constraint_exact": True,
                "all_candidates_must_pass": True,
                "replacement_allowed": True,
                "replacement_trigger": "deterministic_train_or_ID_failure_only",
                "maximum_replacements": 2,
                "ood_inputs_or_truth_allowed": False,
            },
            "replacement_count": len(replacements),
            "replacements": replacements,
            "attempted_runs": attempted_runs,
            "successful_runs": successful_runs,
            "candidates": candidates,
            "provenance": dict(provenance),
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        library_module._exclusive_json_write(manifest_path, manifest)
        return manifest_path
    except BaseException as error:
        failure_status = (
            "TRAINING_FAILURE"
            if isinstance(error, R085ScientificTrainingFailure)
            else "INFRASTRUCTURE_FAILURE"
        )
        failure = {
            "schema": R085_LIBRARY_FAILURE_SCHEMA,
            "status": failure_status,
            "library_id": identifier,
            "pde": pde,
            "architecture": architecture,
            "replicate": replicate,
            "active_seed": active_seed,
            "frozen_primary_seeds": list(primary_seeds),
            "frozen_reserve_seeds": list(reserve_seeds),
            "replacements": replacements,
            "attempted_runs": attempted_runs,
            "successful_runs": successful_runs,
            "observed_candidates": candidates,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "fresh_ood_inputs_used_for_training": False,
            "fresh_ood_truth_accessed": False,
        }
        library_module._exclusive_json_write(failure_path, failure)
        raise


__all__ = [
    "R085_LIBRARY_FAILURE_SCHEMA",
    "R085_LIBRARY_SCHEMA",
    "R085ScientificTrainingFailure",
    "train_r085_candidate_library",
]
