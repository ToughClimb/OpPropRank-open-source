from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "paper" / "recount_frozen_claims.py"
SPEC = importlib.util.spec_from_file_location("recount_frozen_claims", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
RECOUNT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RECOUNT)


def test_frozen_int_accepts_integer_valued_csv_fields() -> None:
    assert RECOUNT.frozen_int("49122.0") == 49122
    assert RECOUNT.frozen_int(-3) == -3


@pytest.mark.parametrize("value", ["3.5", "nan", "inf", "-inf"])
def test_frozen_int_rejects_truncation_and_nonfinite_values(value: str) -> None:
    with pytest.raises(AssertionError):
        RECOUNT.frozen_int(value, "test count")


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_close_rejects_nonfinite_values(value: float) -> None:
    with pytest.raises(AssertionError):
        RECOUNT.close(value, 1.0, label="test metric")


def test_expect_tree_rejects_nested_mutation_and_extra_fields() -> None:
    expected = {"count": 4, "metric": [0.25, 0.75]}
    RECOUNT.expect_tree(expected, expected, "summary")

    with pytest.raises(AssertionError):
        RECOUNT.expect_tree({"count": 4, "metric": [0.25, 0.70]}, expected, "summary")

    with pytest.raises(AssertionError):
        RECOUNT.expect_tree(
            {"count": 4, "metric": [0.25, 0.75], "unchecked": 9},
            expected,
            "summary",
        )
