#!/usr/bin/env python3
"""Extract truth-blind inputs and separately sealed terminal truth for R097."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _extract(
    source: Path,
    inputs_output: Path,
    truth_output: Path,
    manifest_output: Path,
) -> None:
    for output in (inputs_output, truth_output, manifest_output):
        if output.exists() or output.with_suffix(output.suffix + ".part").exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

    sample_ids = [f"{index:04d}" for index in range(901, 1000)]
    temporary_inputs = inputs_output.with_suffix(inputs_output.suffix + ".part")
    temporary_truth = truth_output.with_suffix(truth_output.suffix + ".part")
    created_at = datetime.now(timezone.utc).isoformat()
    with (
        h5py.File(source, "r") as source_handle,
        h5py.File(temporary_inputs, "w") as inputs_handle,
        h5py.File(temporary_truth, "w") as truth_handle,
    ):
        expected_test_ids = [f"{index:04d}" for index in range(900, 1000)]
        if sorted(source_handle)[-100:] != expected_test_ids:
            raise RuntimeError("official final-100 test split does not match 0900--0999")

        first_group = source_handle[sample_ids[0]]
        expected_shape = (101, 128, 128, 2)
        if first_group["data"].shape != expected_shape:
            raise RuntimeError(
                f"unexpected PDEBench trajectory shape {first_group['data'].shape}"
            )
        grid_x = np.asarray(first_group["grid/x"], dtype=np.float64)
        grid_y = np.asarray(first_group["grid/y"], dtype=np.float64)
        time_values = np.asarray(first_group["grid/t"], dtype=np.float64)

        inputs_handle.attrs.update(
            {
                "schema": "r097-pdebench-confirmatory-inputs-v1",
                "evidence_class": "confirmatory_truth_blind_inputs",
                "created_at_utc": created_at,
                "official_split": "held_out_test_0900_to_0999",
                "development_exclusion": "0900",
                "future_truth_states_included": False,
                "initial_history_steps": 10,
            }
        )
        truth_handle.attrs.update(
            {
                "schema": "r097-pdebench-confirmatory-terminal-truth-v1",
                "evidence_class": "sealed_confirmatory_terminal_truth",
                "created_at_utc": created_at,
                "official_split": "held_out_test_0900_to_0999",
                "development_exclusion": "0900",
                "truth_time_index": 100,
            }
        )
        string_dtype = h5py.string_dtype(encoding="ascii", length=4)
        encoded_ids = np.asarray(sample_ids, dtype=string_dtype)
        inputs_handle.create_dataset("sample_ids", data=encoded_ids)
        truth_handle.create_dataset("sample_ids", data=encoded_ids)
        inputs_handle.create_dataset("grid_x", data=grid_x)
        inputs_handle.create_dataset("grid_y", data=grid_y)
        inputs_handle.create_dataset("time_values", data=time_values)
        initial_history = inputs_handle.create_dataset(
            "initial_history",
            shape=(len(sample_ids), 10, 128, 128, 2),
            dtype=np.float32,
            chunks=(1, 1, 128, 128, 2),
        )
        terminal_truth = truth_handle.create_dataset(
            "terminal_truth",
            shape=(len(sample_ids), 128, 128, 2),
            dtype=np.float32,
            chunks=(1, 128, 128, 2),
        )

        for index, sample_id in enumerate(sample_ids):
            group = source_handle[sample_id]
            if group["data"].shape != expected_shape:
                raise RuntimeError(f"unexpected shape for sample {sample_id}")
            np.testing.assert_array_equal(
                np.asarray(group["grid/x"], dtype=np.float64),
                grid_x,
            )
            np.testing.assert_array_equal(
                np.asarray(group["grid/y"], dtype=np.float64),
                grid_y,
            )
            np.testing.assert_array_equal(
                np.asarray(group["grid/t"], dtype=np.float64),
                time_values,
            )
            initial_history[index] = group["data"][:10]
            terminal_truth[index] = group["data"][-1]

        inputs_handle.flush()
        truth_handle.flush()

    temporary_inputs.replace(inputs_output)
    temporary_truth.replace(truth_output)
    manifest = {
        "schema": "r097-pdebench-extracted-slices-manifest-v1",
        "created_at_utc": created_at,
        "source": str(source),
        "sample_count": len(sample_ids),
        "sample_ids": sample_ids,
        "development_exclusion": "0900",
        "inputs": {
            "path": str(inputs_output),
            "sha256": _sha256(inputs_output),
            "size_bytes": inputs_output.stat().st_size,
            "future_truth_states_included": False,
        },
        "sealed_terminal_truth": {
            "path": str(truth_output),
            "sha256": _sha256(truth_output),
            "size_bytes": truth_output.stat().st_size,
        },
    }
    _atomic_json(manifest_output, manifest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inputs-output", type=Path, required=True)
    parser.add_argument("--truth-output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    arguments = parser.parse_args()
    _extract(
        arguments.source,
        arguments.inputs_output,
        arguments.truth_output,
        arguments.manifest_output,
    )


if __name__ == "__main__":
    main()
