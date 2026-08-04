#!/usr/bin/env python3
"""Compare R097 extracted slices exactly against the official source HDF5."""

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


def _decode_ids(values: np.ndarray) -> list[str]:
    return [
        value.decode("ascii") if isinstance(value, bytes) else str(value)
        for value in values.tolist()
    ]


def _audit(
    source_path: Path,
    inputs_path: Path,
    truth_path: Path,
) -> dict[str, object]:
    expected_ids = [f"{index:04d}" for index in range(901, 1000)]
    initial_mismatches = []
    terminal_mismatches = []
    grid_mismatches = []
    shape_mismatches = []
    with (
        h5py.File(source_path, "r") as source,
        h5py.File(inputs_path, "r") as inputs,
        h5py.File(truth_path, "r") as truth,
    ):
        input_ids = _decode_ids(np.asarray(inputs["sample_ids"]))
        truth_ids = _decode_ids(np.asarray(truth["sample_ids"]))
        source_test_ids = sorted(source)[-100:]
        for index, sample_id in enumerate(expected_ids):
            group = source[sample_id]
            if group["data"].shape != (101, 128, 128, 2):
                shape_mismatches.append(sample_id)
                continue
            if not np.array_equal(
                np.asarray(group["data"][:10], dtype=np.float32),
                np.asarray(inputs["initial_history"][index], dtype=np.float32),
            ):
                initial_mismatches.append(sample_id)
            if not np.array_equal(
                np.asarray(group["data"][-1], dtype=np.float32),
                np.asarray(truth["terminal_truth"][index], dtype=np.float32),
            ):
                terminal_mismatches.append(sample_id)
            for source_name, extracted_name in (
                ("grid/x", "grid_x"),
                ("grid/y", "grid_y"),
                ("grid/t", "time_values"),
            ):
                if not np.array_equal(
                    np.asarray(group[source_name], dtype=np.float64),
                    np.asarray(inputs[extracted_name], dtype=np.float64),
                ):
                    grid_mismatches.append(f"{sample_id}:{source_name}")
        return {
            "schema": "r097-pdebench-source-slice-audit-v2",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_path": str(source_path),
            "inputs_path": str(inputs_path),
            "truth_path": str(truth_path),
            "source_sha256": _sha256(source_path),
            "inputs_sha256": _sha256(inputs_path),
            "truth_sha256": _sha256(truth_path),
            "expected_sample_count": len(expected_ids),
            "source_final_100_ids_match_0900_to_0999": (
                source_test_ids == [f"{index:04d}" for index in range(900, 1000)]
            ),
            "input_ids_match_0901_to_0999": input_ids == expected_ids,
            "truth_ids_match_0901_to_0999": truth_ids == expected_ids,
            "development_id_0900_absent": (
                "0900" not in input_ids and "0900" not in truth_ids
            ),
            "initial_history_exact_match_count": (
                len(expected_ids) - len(initial_mismatches) - len(shape_mismatches)
            ),
            "terminal_truth_exact_match_count": (
                len(expected_ids) - len(terminal_mismatches) - len(shape_mismatches)
            ),
            "initial_history_mismatches": initial_mismatches,
            "terminal_truth_mismatches": terminal_mismatches,
            "grid_mismatches": grid_mismatches,
            "shape_mismatches": shape_mismatches,
            "all_checks_pass": not any(
                (
                    initial_mismatches,
                    terminal_mismatches,
                    grid_mismatches,
                    shape_mismatches,
                )
            )
            and source_test_ids
            == [f"{index:04d}" for index in range(900, 1000)]
            and input_ids == expected_ids
            and truth_ids == expected_ids,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    payload = _audit(arguments.source, arguments.inputs, arguments.truth)
    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite {arguments.output}")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = arguments.output.with_suffix(arguments.output.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(arguments.output)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
