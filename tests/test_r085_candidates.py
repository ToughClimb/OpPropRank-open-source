from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch
import pytest

import opproprank.fresh_candidates as fresh
import opproprank.library as library_module
import opproprank.r085_candidates as r085
from opproprank.fresh_candidates import FreshTrainingConfig
from opproprank.training import file_sha256


class _Dataset:
    def __init__(self, *, split: str, count: int) -> None:
        self.features = torch.zeros(count, 2, 2, 5)
        self.targets = torch.zeros(count, 2, 2)
        self.sample_ids = tuple(f"{split}-{index}" for index in range(count))
        authorization = {"test": True}
        self.cache_metadata = {
            "split": split,
            "input_set_sha256": f"{split}-hash",
            "generation_authorization": authorization,
            "input_descriptors": [
                {"sample_id": sample_id, "split": split}
                for sample_id in self.sample_ids
            ],
        }

    def __len__(self) -> int:
        return len(self.sample_ids)


@dataclass(frozen=True)
class _ModelConfig:
    def to_dict(self) -> dict[str, int]:
        return {"tiny": 1}


def test_r085_reserve_replaces_only_failed_seed_and_preserves_slot(
    tmp_path: Path,
    monkeypatch,
) -> None:
    train = _Dataset(split="train", count=2)
    validation = _Dataset(split="id_validation", count=1)
    training = FreshTrainingConfig(
        epochs=2,
        batch_size=1,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        checkpoint_epochs=(1, 2),
        scheduler="none",
        maximum_id_relative_l2=10.0,
    )
    contract = {
        "candidates": {
            "train_sample_count": 2,
            "id_validation_sample_count": 1,
            "checkpoint_epochs": [1, 2],
        }
    }
    specification = {
        "pde": "burgers",
        "architecture": "fno",
        "replicate": "r1",
        "primary_seeds": [101, 102, 103, 104],
        "reserve_seeds": [105, 106],
    }
    records = {
        split: {
            "count": len(dataset),
            "sample_ids": list(dataset.sample_ids),
            "input_set_sha256": dataset.cache_metadata["input_set_sha256"],
            "generation_authorization": {"test": True},
        }
        for split, dataset in (("train", train), ("id_validation", validation))
    }
    provenance = {
        "allowed_supervised_splits": ["train", "id_validation"],
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
        "supervised_data": {"burgers": records},
    }

    monkeypatch.setattr(fresh, "_model_config", lambda *args, **kwargs: _ModelConfig())
    monkeypatch.setattr(
        fresh.FreshTrainingConfig,
        "from_protocol",
        classmethod(lambda cls, *args, **kwargs: training),
    )
    monkeypatch.setattr(
        r085,
        "trainable_parameter_capacity",
        lambda model: {"real_scalar_dof": 1},
    )
    monkeypatch.setattr(fresh, "_build_model", lambda *args, **kwargs: torch.nn.Linear(1, 1))

    def fake_train_one_run(**kwargs):
        directory = Path(kwargs["artifact_directory"])
        directory.mkdir(parents=True)
        seed = int(kwargs["seed"])
        if seed == 101:
            failure = {
                "error_type": "CandidateEligibilityError",
                "error": "injected ID-only failure",
                "fresh_ood_truth_accessed": False,
            }
            (directory / "failure.json").write_text(
                json.dumps(failure), encoding="utf-8"
            )
            raise library_module.CandidateEligibilityError("injected ID-only failure")
        checkpoints = []
        for epoch in (1, 2):
            path = directory / f"checkpoint-{epoch}.pt"
            path.write_bytes(f"{seed}:{epoch}".encode("ascii"))
            checkpoints.append(
                {
                    "epoch": epoch,
                    "path": str(path.resolve()),
                    "sha256": file_sha256(path),
                    "id_validation": {"relative_l2": 0.1},
                    "id_eligibility": {"eligible": True},
                }
            )
        metrics = directory / "metrics.json"
        metrics.write_text("{}", encoding="utf-8")
        return {
            "status": "completed",
            "checkpoint_count": 2,
            "all_checkpoints_eligible": True,
            "checkpoints": checkpoints,
            "metrics_path": str(metrics.resolve()),
            "parameter_capacity": {"real_scalar_dof": 1},
            "training_wall_seconds": 0.01,
            "peak_cuda_memory_bytes": 0,
        }

    monkeypatch.setattr(fresh, "_train_one_run", fake_train_one_run)

    def fake_load(path, **kwargs):
        seed_text, epoch_text = path.read_text(encoding="ascii").split(":")
        return torch.nn.Linear(1, 1), {
            "seed": int(seed_text),
            "epoch": int(epoch_text),
            "provenance": kwargs.pop("_unused", None),
        }

    # The replay payload must echo the per-attempt provenance.  Recover it from
    # the successful call log rather than weakening the production check.
    successful_provenance: dict[tuple[int, int], dict] = {}
    original_fake = fake_train_one_run

    def logging_train(**kwargs):
        result = original_fake(**kwargs)
        successful_provenance[(int(kwargs["seed"]), 1)] = kwargs["provenance"]
        successful_provenance[(int(kwargs["seed"]), 2)] = kwargs["provenance"]
        return result

    monkeypatch.setattr(fresh, "_train_one_run", logging_train)

    def logging_load(path, **kwargs):
        seed_text, epoch_text = path.read_text(encoding="ascii").split(":")
        seed, epoch = int(seed_text), int(epoch_text)
        return torch.nn.Linear(1, 1), {
            "seed": seed,
            "epoch": epoch,
            "provenance": successful_provenance[(seed, epoch)],
        }

    monkeypatch.setattr(fresh, "load_fresh_checkpoint", logging_load)
    manifest_path = r085.train_r085_candidate_library(
        candidate_contract=contract,
        library_specification=specification,
        train_dataset=train,
        id_dataset=validation,
        device=torch.device("cpu"),
        artifact_directory=tmp_path / "library",
        provenance=provenance,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["replacement_count"] == 1
    assert manifest["replacements"][0]["failed_seed"] == 101
    assert manifest["replacements"][0]["replacement_seed"] == 105
    assert manifest["successful_seeds"] == [105, 102, 103, 104]
    assert manifest["candidate_count"] == 8
    assert manifest["fresh_ood_truth_accessed"] is False


def test_unexpected_execution_error_is_not_scientific_training_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    train = _Dataset(split="train", count=2)
    validation = _Dataset(split="id_validation", count=1)
    contract = {
        "candidates": {
            "train_sample_count": 2,
            "id_validation_sample_count": 1,
            "checkpoint_epochs": [1, 2],
        }
    }
    specification = {
        "pde": "burgers",
        "architecture": "fno",
        "replicate": "r1",
        "primary_seeds": [201, 202, 203, 204],
        "reserve_seeds": [205, 206],
    }
    records = {
        split: {
            "count": len(dataset),
            "sample_ids": list(dataset.sample_ids),
            "input_set_sha256": dataset.cache_metadata["input_set_sha256"],
            "generation_authorization": {"test": True},
        }
        for split, dataset in (("train", train), ("id_validation", validation))
    }
    provenance = {
        "allowed_supervised_splits": ["train", "id_validation"],
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
        "supervised_data": {"burgers": records},
    }
    training = FreshTrainingConfig(
        epochs=2,
        batch_size=1,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        checkpoint_epochs=(1, 2),
        scheduler="none",
        maximum_id_relative_l2=10.0,
    )
    monkeypatch.setattr(fresh, "_model_config", lambda *args, **kwargs: _ModelConfig())
    monkeypatch.setattr(
        fresh.FreshTrainingConfig,
        "from_protocol",
        classmethod(lambda cls, *args, **kwargs: training),
    )

    def fail_infrastructure(**kwargs):
        raise RuntimeError("injected filesystem failure")

    monkeypatch.setattr(fresh, "_train_one_run", fail_infrastructure)
    artifact = tmp_path / "infrastructure-failure"
    with pytest.raises(RuntimeError, match="filesystem failure"):
        r085.train_r085_candidate_library(
            candidate_contract=contract,
            library_specification=specification,
            train_dataset=train,
            id_dataset=validation,
            device=torch.device("cpu"),
            artifact_directory=artifact,
            provenance=provenance,
        )
    failure = json.loads(
        (artifact / "candidate_library_failure.json").read_text(
            encoding="utf-8"
        )
    )
    assert failure["status"] == "INFRASTRUCTURE_FAILURE"
    assert failure["replacements"] == []


def test_exhausted_id_only_reserves_are_scientific_training_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    train = _Dataset(split="train", count=2)
    validation = _Dataset(split="id_validation", count=1)
    contract = {
        "candidates": {
            "train_sample_count": 2,
            "id_validation_sample_count": 1,
            "checkpoint_epochs": [1, 2],
        }
    }
    specification = {
        "pde": "burgers",
        "architecture": "fno",
        "replicate": "r1",
        "primary_seeds": [301, 302, 303, 304],
        "reserve_seeds": [305, 306],
    }
    records = {
        split: {
            "count": len(dataset),
            "sample_ids": list(dataset.sample_ids),
            "input_set_sha256": dataset.cache_metadata["input_set_sha256"],
            "generation_authorization": {"test": True},
        }
        for split, dataset in (("train", train), ("id_validation", validation))
    }
    provenance = {
        "allowed_supervised_splits": ["train", "id_validation"],
        "fresh_ood_inputs_used_for_training": False,
        "fresh_ood_truth_accessed": False,
        "supervised_data": {"burgers": records},
    }
    training = FreshTrainingConfig(
        epochs=2,
        batch_size=1,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        checkpoint_epochs=(1, 2),
        scheduler="none",
        maximum_id_relative_l2=10.0,
    )
    monkeypatch.setattr(fresh, "_model_config", lambda *args, **kwargs: _ModelConfig())
    monkeypatch.setattr(
        fresh.FreshTrainingConfig,
        "from_protocol",
        classmethod(lambda cls, *args, **kwargs: training),
    )

    def fail_id_gate(**kwargs):
        directory = Path(kwargs["artifact_directory"])
        directory.mkdir(parents=True)
        (directory / "failure.json").write_text(
            json.dumps(
                {
                    "error_type": "CandidateEligibilityError",
                    "error": "injected ID failure",
                    "fresh_ood_truth_accessed": False,
                }
            ),
            encoding="utf-8",
        )
        raise library_module.CandidateEligibilityError("injected ID failure")

    monkeypatch.setattr(fresh, "_train_one_run", fail_id_gate)
    artifact = tmp_path / "scientific-failure"
    with pytest.raises(r085.R085ScientificTrainingFailure, match="exhausted"):
        r085.train_r085_candidate_library(
            candidate_contract=contract,
            library_specification=specification,
            train_dataset=train,
            id_dataset=validation,
            device=torch.device("cpu"),
            artifact_directory=artifact,
            provenance=provenance,
        )
    failure = json.loads(
        (artifact / "candidate_library_failure.json").read_text(encoding="utf-8")
    )
    assert failure["status"] == "TRAINING_FAILURE"
    assert [entry["replacement_seed"] for entry in failure["replacements"]] == [
        305,
        306,
    ]
    assert [entry["seed"] for entry in failure["attempted_runs"]] == [301, 305, 306]
