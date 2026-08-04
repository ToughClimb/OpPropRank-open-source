"""Frozen post-reveal statistics for the R085 fresh-library replication."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr

from opproprank.fresh_protocol import EXPECTED_STRATA


PDES = ("burgers", "reaction_diffusion")
ARCHITECTURES = ("fno", "cno")
REPLICATES = ("r1", "r2", "r3", "r4")


def _label(value: float, tolerance: float = 0.0) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _interval(values: np.ndarray) -> tuple[float, float]:
    lower, upper = np.quantile(values, (0.025, 0.975), method="linear")
    return float(lower), float(upper)


def squared_hilbert_losses(
    predictions: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Return [input,candidate] loss under the frozen physical quadrature."""

    values = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(truth, dtype=np.float64)
    if values.shape[0] != target.shape[0] or values.shape[2:] != target.shape[1:]:
        raise ValueError("R085 truth/prediction task shapes differ")
    axes = tuple(range(2, values.ndim))
    return np.sum(
        np.asarray(weights, dtype=np.float64)[None, None, ...]
        * (values - target[:, None, ...]) ** 2,
        axis=axes,
    )


def build_instancewise_results(
    *,
    cells: Mapping[str, Mapping[str, Any]],
    pair_tolerance: float,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    """Evaluate C1 and run a paired input/library hierarchical bootstrap."""

    pair_rows: list[dict[str, Any]] = []
    top1_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for cell_id, payload in sorted(cells.items()):
        candidate_ids = tuple(str(value) for value in payload["candidate_ids"])
        input_ids = tuple(str(value) for value in payload["input_ids"])
        strata = tuple(str(value) for value in payload["input_strata"])
        truth = np.asarray(payload["truth_losses"], dtype=np.float64)
        score_by_method = {
            str(key): np.asarray(value, dtype=np.float64)
            for key, value in payload["scores"].items()
        }
        if truth.shape != (240, 8) or any(
            value.shape != (240, 8) for value in score_by_method.values()
        ):
            raise RuntimeError("R085 C1 cell array shape changed")
        method_pair = {
            method: np.empty((240, 28), dtype=np.float64)
            for method in score_by_method
        }
        method_tolerant = {
            method: np.empty((240, 28), dtype=np.float64)
            for method in score_by_method
        }
        method_top = {
            method: np.empty(240, dtype=np.float64)
            for method in score_by_method
        }
        method_tolerant_top = {
            method: np.empty(240, dtype=np.float64)
            for method in score_by_method
        }
        method_regret = {
            method: np.empty(240, dtype=np.float64)
            for method in score_by_method
        }
        for input_index, (input_id, stratum) in enumerate(
            zip(input_ids, strata, strict=True)
        ):
            pair_index = 0
            for left in range(8):
                for right in range(left + 1, 8):
                    truth_gap = float(truth[input_index, right] - truth[input_index, left])
                    truth_strict = _label(truth_gap)
                    truth_tolerant = _label(truth_gap, pair_tolerance)
                    for method, score in score_by_method.items():
                        diagnostic_gap = float(
                            score[input_index, right] - score[input_index, left]
                        )
                        strict = _label(diagnostic_gap)
                        tolerant = _label(diagnostic_gap, pair_tolerance)
                        method_pair[method][input_index, pair_index] = float(
                            strict == truth_strict
                        )
                        method_tolerant[method][input_index, pair_index] = float(
                            tolerant == truth_tolerant
                        )
                        pair_rows.append(
                            {
                                "cell_id": cell_id,
                                "pde": cell_id.split(":")[0],
                                "architecture": cell_id.split(":")[1],
                                "replicate": cell_id.split(":")[2],
                                "input_id": input_id,
                                "input_stratum": stratum,
                                "candidate_i": candidate_ids[left],
                                "candidate_j": candidate_ids[right],
                                "method": method,
                                "truth_gap": truth_gap,
                                "score_gap": diagnostic_gap,
                                "truth_strict_label": truth_strict,
                                "score_strict_label": strict,
                                "strict_correct": strict == truth_strict,
                                "pair_tolerance": pair_tolerance,
                                "truth_tolerance_label": truth_tolerant,
                                "score_tolerance_label": tolerant,
                                "tolerant_correct": tolerant == truth_tolerant,
                            }
                        )
                    pair_index += 1
            truth_best = min(
                range(8),
                key=lambda index: (float(truth[input_index, index]), candidate_ids[index]),
            )
            truth_best_loss = float(truth[input_index, truth_best])
            for method, score in score_by_method.items():
                selected = min(
                    range(8),
                    key=lambda index: (
                        float(score[input_index, index]),
                        candidate_ids[index],
                    ),
                )
                selected_loss = float(truth[input_index, selected])
                method_top[method][input_index] = float(selected == truth_best)
                method_tolerant_top[method][input_index] = float(
                    selected_loss <= truth_best_loss + pair_tolerance
                )
                method_regret[method][input_index] = selected_loss - truth_best_loss
                top1_rows.append(
                    {
                        "cell_id": cell_id,
                        "pde": cell_id.split(":")[0],
                        "architecture": cell_id.split(":")[1],
                        "replicate": cell_id.split(":")[2],
                        "input_id": input_id,
                        "input_stratum": stratum,
                        "method": method,
                        "truth_best_candidate": candidate_ids[truth_best],
                        "selected_candidate": candidate_ids[selected],
                        "strict_top1_correct": selected == truth_best,
                        "tolerant_top1_correct": (
                            selected_loss <= truth_best_loss + pair_tolerance
                        ),
                        "truth_best_loss": truth_best_loss,
                        "selected_truth_loss": selected_loss,
                        "regret": selected_loss - truth_best_loss,
                    }
                )
        arrays[cell_id] = {
            "strata": np.asarray(strata),
            **{
                f"{method}:pair": np.mean(method_pair[method], axis=1)
                for method in method_pair
            },
            **{f"{method}:top1": value for method, value in method_top.items()},
        }
        for method in score_by_method:
            strict_pair_correct = int(np.sum(method_pair[method]))
            tolerant_pair_correct = int(np.sum(method_tolerant[method]))
            summaries.append(
                {
                    "scope": "cell",
                    "group": cell_id,
                    "pde": cell_id.split(":")[0],
                    "architecture": cell_id.split(":")[1],
                    "replicate": cell_id.split(":")[2],
                    "method": method,
                    "n_inputs": 240,
                    "strict_pair_correct": strict_pair_correct,
                    "strict_pair_total": 240 * 28,
                    "strict_pair_accuracy": strict_pair_correct / (240 * 28),
                    "tolerant_pair_correct": tolerant_pair_correct,
                    "tolerant_pair_total": 240 * 28,
                    "tolerant_pair_accuracy": tolerant_pair_correct / (240 * 28),
                    "strict_top1_correct": int(np.sum(method_top[method])),
                    "strict_top1_total": 240,
                    "strict_top1_accuracy": float(np.mean(method_top[method])),
                    "tolerant_top1_accuracy": float(
                        np.mean(method_tolerant_top[method])
                    ),
                    "regret_mean": float(np.mean(method_regret[method])),
                    "regret_median": float(np.median(method_regret[method])),
                    "regret_p90": float(
                        np.quantile(method_regret[method], 0.9, method="linear")
                    ),
                }
            )

    rng = np.random.default_rng(bootstrap_seed)
    for method in sorted({row["method"] for row in summaries}):
        cell_rows = [
            row
            for row in summaries
            if row["scope"] == "cell" and row["method"] == method
        ]
        method_top_rows = [row for row in top1_rows if row["method"] == method]
        strict_pair_correct = sum(int(row["strict_pair_correct"]) for row in cell_rows)
        strict_pair_total = sum(int(row["strict_pair_total"]) for row in cell_rows)
        tolerant_pair_correct = sum(
            int(row["tolerant_pair_correct"]) for row in cell_rows
        )
        tolerant_pair_total = sum(
            int(row["tolerant_pair_total"]) for row in cell_rows
        )
        regrets = np.asarray(
            [float(row["regret"]) for row in method_top_rows], dtype=np.float64
        )
        summaries.append(
            {
                "scope": "pooled",
                "group": "pooled",
                "pde": "pooled",
                "architecture": "pooled",
                "replicate": "pooled",
                "method": method,
                "n_inputs": sum(int(row["n_inputs"]) for row in cell_rows),
                "strict_pair_correct": strict_pair_correct,
                "strict_pair_total": strict_pair_total,
                "strict_pair_accuracy": strict_pair_correct / strict_pair_total,
                "tolerant_pair_correct": tolerant_pair_correct,
                "tolerant_pair_total": tolerant_pair_total,
                "tolerant_pair_accuracy": (
                    tolerant_pair_correct / tolerant_pair_total
                ),
                "strict_top1_correct": sum(
                    int(row["strict_top1_correct"]) for row in cell_rows
                ),
                "strict_top1_total": sum(
                    int(row["strict_top1_total"]) for row in cell_rows
                ),
                "strict_top1_accuracy": float(
                    np.mean(
                        [
                            float(row["strict_top1_correct"])
                            for row in method_top_rows
                        ]
                    )
                ),
                "tolerant_top1_accuracy": float(
                    np.mean(
                        [
                            float(row["tolerant_top1_correct"])
                            for row in method_top_rows
                        ]
                    )
                ),
                "regret_mean": float(np.mean(regrets)),
                "regret_median": float(np.median(regrets)),
                "regret_p90": float(
                    np.quantile(regrets, 0.9, method="linear")
                ),
            }
        )
    draw_by_pde: dict[str, np.ndarray] = {}
    for pde in PDES:
        representative = arrays[f"{pde}:fno:r1"]
        stratum = representative["strata"]
        parts = []
        for name in EXPECTED_STRATA:
            indices = np.flatnonzero(stratum == name)
            if indices.size != 80:
                raise RuntimeError("R085 C1 stratum size changed")
            parts.append(
                indices[
                    rng.integers(
                        0,
                        len(indices),
                        size=(bootstrap_replicates, len(indices)),
                    )
                ]
            )
        draw_by_pde[pde] = np.concatenate(parts, axis=1)
    cell_bootstrap: dict[tuple[str, str, str], np.ndarray] = {}
    bootstrap_rows: list[dict[str, Any]] = []
    for cell_id, values in arrays.items():
        pde = cell_id.split(":")[0]
        draw = draw_by_pde[pde]
        for method in ("propagated_physics", "raw_residual"):
            for metric in ("pair", "top1"):
                sampled = np.mean(values[f"{method}:{metric}"][draw], axis=1)
                cell_bootstrap[(cell_id, method, metric)] = sampled
                lower, upper = _interval(sampled)
                bootstrap_rows.append(
                    {
                        "scope": "cell",
                        "group": cell_id,
                        "method": method,
                        "metric": metric,
                        "bootstrap_mean": float(np.mean(sampled)),
                        "ci_low": lower,
                        "ci_high": upper,
                        "bootstrap_replicates": bootstrap_replicates,
                        "bootstrap_seed": bootstrap_seed,
                        "cluster_unit": "input_within_pde_stratum",
                    }
                )
    replicate_draw = {
        pde: rng.integers(0, 4, size=(bootstrap_replicates, 4)) for pde in PDES
    }
    exposed: dict[str, np.ndarray] = {}
    for method in ("propagated_physics", "raw_residual"):
        for metric in ("pair", "top1"):
            components = []
            for pde in PDES:
                for architecture in ARCHITECTURES:
                    stack = np.stack(
                        [
                            cell_bootstrap[
                                (f"{pde}:{architecture}:{replicate}", method, metric)
                            ]
                            for replicate in REPLICATES
                        ],
                        axis=1,
                    )
                    components.append(
                        np.take_along_axis(stack, replicate_draw[pde], axis=1)
                    )
            pooled = np.mean(np.concatenate(components, axis=1), axis=1)
            exposed[f"{method}:{metric}"] = pooled
            lower, upper = _interval(pooled)
            bootstrap_rows.append(
                {
                    "scope": "pooled",
                    "group": "pooled",
                    "method": method,
                    "metric": metric,
                    "bootstrap_mean": float(np.mean(pooled)),
                    "ci_low": lower,
                    "ci_high": upper,
                    "bootstrap_replicates": bootstrap_replicates,
                    "bootstrap_seed": bootstrap_seed,
                    "cluster_unit": (
                        "paired_replicate_within_pde + input_within_pde_stratum; "
                        "shared input draw across architectures"
                    ),
                }
            )
    for metric in ("pair", "top1"):
        difference = (
            exposed[f"propagated_physics:{metric}"]
            - exposed[f"raw_residual:{metric}"]
        )
        exposed[f"propagated_minus_raw:{metric}"] = difference
        lower, upper = _interval(difference)
        bootstrap_rows.append(
            {
                "scope": "pooled",
                "group": "pooled",
                "method": "propagated_minus_raw",
                "metric": metric,
                "bootstrap_mean": float(np.mean(difference)),
                "ci_low": lower,
                "ci_high": upper,
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": bootstrap_seed,
                "cluster_unit": "paired_hierarchical_difference",
            }
        )
    return {
        "pair_rows": pair_rows,
        "top1_rows": top1_rows,
        "summary_rows": summaries,
        "bootstrap_rows": bootstrap_rows,
        "bootstrap_arrays": exposed,
    }


def _r087_chunked_library_bootstrap(
    *,
    cells: Sequence[str],
    budgets: Sequence[int],
    methods: Sequence[str],
    metric_names: Sequence[str],
    losses: Mapping[str, np.ndarray],
    candidate_ids: Mapping[str, Sequence[str]],
    selection_lookup: Mapping[tuple[str, str, int, str], int],
    panel_ids: Mapping[str, Sequence[str]],
    wave_stratum_indices: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
    denominator_floor: float,
    truth_tolerance: float,
    replicates: int,
    seed: int,
    chunk_size: int,
) -> dict[tuple[str, int, str, str], np.ndarray]:
    """Vectorized R087 four-level bootstrap.

    R085 keeps its original scalar RNG/order for exact historical
    reproducibility.  R087 has no revealed result yet, so it can freeze this
    independently tested chunked implementation before truth access.  The
    hierarchy is unchanged; only batches of bootstrap replicates are evaluated
    together.
    """

    cells = tuple(cells)
    budgets = tuple(int(value) for value in budgets)
    methods = tuple(str(value) for value in methods)
    metric_names = tuple(str(value) for value in metric_names)
    if chunk_size < 1:
        raise ValueError("R087 bootstrap chunk size must be positive")
    metric_position = {value: index for index, value in enumerate(metric_names)}
    required_metrics = {
        "absolute_regret",
        "normalized_regret",
        "trimmed_span_normalized_regret",
        "median_span_normalized_regret",
        "exact_oracle_best",
        "tolerant_oracle_best",
        "oracle_top2",
    }
    if set(metric_names) != required_metrics:
        raise RuntimeError("R087 chunked bootstrap metric universe changed")

    # One contiguous backing allocation is substantially cheaper than 3,000+
    # independent arrays and keeps peak RSS predictable.
    cell_output = np.empty(
        (
            replicates,
            len(cells),
            len(budgets),
            len(methods),
            len(metric_names),
        ),
        dtype=np.float64,
    )
    pooled_output = np.empty(
        (replicates, len(budgets), len(methods), len(metric_names)),
        dtype=np.float64,
    )
    cell_position = {cell: index for index, cell in enumerate(cells)}
    selection_cubes: dict[str, np.ndarray] = {}
    for cell in cells:
        pde = cell.split(":")[0]
        cube = np.empty((8, len(budgets), len(methods)), dtype=np.int64)
        for panel_index, panel in enumerate(panel_ids[pde]):
            for budget_index, budget in enumerate(budgets):
                for method_index, method in enumerate(methods):
                    cube[panel_index, budget_index, method_index] = selection_lookup[
                        (cell, str(panel), int(budget), method)
                    ]
        selection_cubes[cell] = cube

    pde_architecture_positions: dict[tuple[str, str], np.ndarray] = {}
    for pde in PDES:
        for architecture in ARCHITECTURES:
            pde_architecture_positions[(pde, architecture)] = np.asarray(
                [
                    cell_position[f"{pde}:{architecture}:{replicate}"]
                    for replicate in REPLICATES
                ],
                dtype=np.int64,
            )

    rng = np.random.default_rng(seed)
    for start in range(0, replicates, chunk_size):
        stop = min(start + chunk_size, replicates)
        size = stop - start
        chunk = np.empty(
            (
                size,
                len(cells),
                len(budgets),
                len(methods),
                len(metric_names),
            ),
            dtype=np.float64,
        )
        replicate_draws: dict[str, np.ndarray] = {}
        for pde in PDES:
            bank = np.stack(
                [
                    np.stack(
                        [np.asarray(wave[stratum], dtype=np.int64) for stratum in EXPECTED_STRATA]
                    )
                    for wave in wave_stratum_indices[pde]
                ]
            )
            if bank.shape != (4, 3, 80):
                raise RuntimeError("R087 deployment wave/stratum bank changed")
            wave_draw = rng.integers(0, 4, size=(size, 4))
            chosen = bank[wave_draw]
            within = rng.integers(0, 80, size=chosen.shape)
            draw = np.take_along_axis(chosen, within, axis=-1).reshape(size, -1)
            drawn_panels = rng.integers(0, 8, size=(size, 8))
            replicate_draws[pde] = rng.integers(0, 4, size=(size, 4))

            for cell in cells:
                if not cell.startswith(pde + ":"):
                    continue
                values = np.asarray(losses[cell], dtype=np.float64)
                risk = np.mean(values[draw], axis=1)
                ids = tuple(str(value) for value in candidate_ids[cell])
                id_order = np.argsort(np.argsort(np.asarray(ids), kind="stable"))
                order = np.lexsort(
                    (np.broadcast_to(id_order, risk.shape), risk), axis=1
                )
                best = order[:, 0]
                best_loss = np.take_along_axis(risk, best[:, None], axis=1)[:, 0]
                span = np.take_along_axis(risk, order[:, -1, None], axis=1)[:, 0] - best_loss
                trimmed_span = (
                    np.take_along_axis(risk, order[:, -2, None], axis=1)[:, 0]
                    - best_loss
                )
                median_span = np.median(risk, axis=1) - best_loss
                span = np.maximum(span, denominator_floor)
                trimmed_span = np.maximum(trimmed_span, denominator_floor)
                median_span = np.maximum(median_span, denominator_floor)
                selected = selection_cubes[cell][drawn_panels]
                selected_loss = np.take_along_axis(
                    risk[:, None, None, None, :], selected[..., None], axis=4
                )[..., 0]
                regret = selected_loss - best_loss[:, None, None, None]
                averaged_regret = np.mean(regret, axis=1)
                destination = chunk[:, cell_position[cell]]
                destination[..., metric_position["absolute_regret"]] = averaged_regret
                destination[..., metric_position["normalized_regret"]] = (
                    np.mean(regret / span[:, None, None, None], axis=1)
                )
                destination[..., metric_position["trimmed_span_normalized_regret"]] = (
                    np.mean(regret / trimmed_span[:, None, None, None], axis=1)
                )
                destination[..., metric_position["median_span_normalized_regret"]] = (
                    np.mean(regret / median_span[:, None, None, None], axis=1)
                )
                destination[..., metric_position["exact_oracle_best"]] = np.mean(
                    selected == best[:, None, None, None], axis=1
                )
                tolerant = risk <= best_loss[:, None] + truth_tolerance
                selected_tolerant = np.take_along_axis(
                    tolerant[:, None, None, None, :], selected[..., None], axis=4
                )[..., 0]
                destination[..., metric_position["tolerant_oracle_best"]] = np.mean(
                    selected_tolerant, axis=1
                )
                destination[..., metric_position["oracle_top2"]] = np.mean(
                    (selected == order[:, 0, None, None, None])
                    | (selected == order[:, 1, None, None, None]),
                    axis=1,
                )

        sampled_cells = []
        row = np.arange(size)[:, None]
        for pde in PDES:
            draw = replicate_draws[pde]
            for architecture in ARCHITECTURES:
                positions = pde_architecture_positions[(pde, architecture)][draw]
                sampled_cells.append(chunk[row, positions])
        pooled = np.mean(np.concatenate(sampled_cells, axis=1), axis=1)
        cell_output[start:stop] = chunk
        pooled_output[start:stop] = pooled

    result: dict[tuple[str, int, str, str], np.ndarray] = {}
    for cell_index, cell in enumerate(cells):
        for budget_index, budget in enumerate(budgets):
            for method_index, method in enumerate(methods):
                for metric_index, metric in enumerate(metric_names):
                    result[(cell, budget, method, metric)] = cell_output[
                        :, cell_index, budget_index, method_index, metric_index
                    ]
    for budget_index, budget in enumerate(budgets):
        for method_index, method in enumerate(methods):
            for metric_index, metric in enumerate(metric_names):
                result[("pooled", budget, method, metric)] = pooled_output[
                    :, budget_index, method_index, metric_index
                ]
    return result


def build_library_selection_results(
    *,
    protocol: Mapping[str, Any],
    losses: Mapping[str, np.ndarray],
    input_ids: Mapping[str, Sequence[str]],
    input_strata: Mapping[str, Sequence[str]],
    candidate_ids: Mapping[str, Sequence[str]],
    selections: Sequence[Mapping[str, Any]],
    selector_scores: Sequence[Mapping[str, Any]],
    input_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate C2 and its frozen four-level hierarchical bootstrap."""

    budgets = (24, 48, 96, 144)
    selector_config = protocol.get("selectors")
    if isinstance(selector_config, Mapping):
        methods = tuple(
            dict.fromkeys(
                (
                    str(selector_config["primary"]),
                    *(str(value) for value in selector_config["baselines"]),
                    *(str(value) for value in selector_config["controls"]),
                )
            )
        )
    else:
        # Backward-compatible synthetic-test contract predating the explicit
        # selector section.  Every formal protocol has the explicit mapping.
        methods = (
            "propagated_physics",
            "raw_residual",
            "id_validation",
            "mean_centrality",
            "geometric_medoid",
            "random_frozen",
            "reversed_physics",
        )
    cells = tuple(sorted(losses))
    if len(cells) != 16:
        raise RuntimeError("R085 C2 cell universe changed")
    selection_lookup: dict[tuple[str, str, int, str], int] = {}
    selection_rows_by_key: dict[tuple[str, str, int, str], Mapping[str, Any]] = {}
    for row in selections:
        cell_id = str(row["cell_id"])
        key = (
            cell_id,
            str(row["audit_panel"]),
            int(row["audit_budget"]),
            str(row["selector"]),
        )
        selected = tuple(candidate_ids[cell_id]).index(
            str(row["selected_checkpoint"])
        )
        selection_lookup[key] = selected
        selection_rows_by_key[key] = row
    if (
        len(selection_lookup) != 16 * 8 * 4 * len(methods)
        or {key[3] for key in selection_lookup} != set(methods)
    ):
        raise RuntimeError("R085 C2 selection universe changed")
    truth_tolerance = float(protocol["metrics"]["tolerant_oracle_best_absolute"])
    denominator_floor = float(protocol["metrics"]["normalized_regret_floor"])
    risks = {cell: np.mean(np.asarray(value), axis=0) for cell, value in losses.items()}
    route_rows: list[dict[str, Any]] = []
    for key, selected in sorted(selection_lookup.items()):
        cell, panel, budget, method = key
        values = risks[cell]
        ids = tuple(candidate_ids[cell])
        order = sorted(range(8), key=lambda index: (float(values[index]), ids[index]))
        best, worst = order[0], order[-1]
        span = float(values[worst] - values[best])
        trimmed_span = float(values[order[-2]] - values[best])
        median_span = float(np.median(values) - values[best])
        denominator = max(span, denominator_floor)
        trimmed_denominator = max(trimmed_span, denominator_floor)
        median_denominator = max(median_span, denominator_floor)
        regret = float(values[selected] - values[best])
        route_rows.append(
            {
                **selection_rows_by_key[key],
                "oracle_best_checkpoint": ids[best],
                "oracle_worst_checkpoint": ids[worst],
                "selected_deployment_mean_loss": float(values[selected]),
                "oracle_best_deployment_mean_loss": float(values[best]),
                "oracle_worst_deployment_mean_loss": float(values[worst]),
                "absolute_regret": regret,
                "normalized_regret": regret / denominator,
                "span_normalized_regret": regret / denominator,
                "trimmed_span_normalized_regret": regret / trimmed_denominator,
                "median_span_normalized_regret": regret / median_denominator,
                "normalization_denominator": denominator,
                "trimmed_span_denominator": trimmed_denominator,
                "median_span_denominator": median_denominator,
                "denominator_floor_active": span < denominator_floor,
                "oracle_rank": order.index(selected) + 1,
                "exact_oracle_best": selected == best,
                "tolerant_oracle_best": (
                    float(values[selected]) <= float(values[best]) + truth_tolerance
                ),
                "oracle_top2": selected in set(order[:2]),
                "evaluation_is_postreveal_empirical": True,
            }
        )
    score_groups: dict[tuple[str, str, int, str], dict[str, float]] = defaultdict(dict)
    for row in selector_scores:
        score_groups[
            (
                str(row["cell_id"]),
                str(row["audit_panel"]),
                int(row["audit_budget"]),
                str(row["selector"]),
            )
        ][str(row["candidate_id"])] = float(row["aggregate_audit_score"])
    ranking_rows: list[dict[str, Any]] = []
    for key, scores in sorted(score_groups.items()):
        cell, panel, budget, method = key
        ids = tuple(candidate_ids[cell])
        audit = np.asarray([scores[candidate] for candidate in ids])
        truth = risks[cell]
        concordant = 0
        denominator = 0
        for left in range(8):
            for right in range(left + 1, 8):
                gap = float(truth[right] - truth[left])
                if abs(gap) <= truth_tolerance:
                    continue
                denominator += 1
                concordant += int(
                    np.sign(audit[right] - audit[left]) == np.sign(gap)
                )
        ranking_rows.append(
            {
                "cell_id": cell,
                "pde": cell.split(":")[0],
                "architecture": cell.split(":")[1],
                "replicate": cell.split(":")[2],
                "audit_panel": panel,
                "audit_budget": budget,
                "selector": method,
                "spearman": float(spearmanr(audit, truth).statistic),
                "kendall": float(kendalltau(audit, truth).statistic),
                "pairwise_library_concordance": (
                    math.nan if denominator == 0 else concordant / denominator
                ),
                "pairwise_library_concordant": concordant,
                "pairwise_library_denominator": denominator,
            }
        )

    panel_ids = {
        pde: tuple(
            str(panel["panel_id"]) for panel in input_manifest["audit_panels"][pde]
        )
        for pde in PDES
    }
    index_by_id = {
        cell: {value: index for index, value in enumerate(input_ids[cell])}
        for cell in cells
    }
    wave_stratum_indices: dict[str, list[dict[str, np.ndarray]]] = {}
    for pde in PDES:
        representative = f"{pde}:fno:r1"
        strata = np.asarray(input_strata[representative])
        waves = []
        for wave in input_manifest["deployment_waves"][pde]:
            base = np.asarray(
                [index_by_id[representative][value] for value in wave["input_ids"]],
                dtype=np.int64,
            )
            by_stratum = {
                name: base[strata[base] == name] for name in EXPECTED_STRATA
            }
            if any(len(value) != 80 for value in by_stratum.values()):
                raise RuntimeError("R085 deployment wave balance changed")
            waves.append(by_stratum)
        wave_stratum_indices[pde] = waves
    replicates = int(protocol["statistics"]["bootstrap_replicates"])
    seed = int(protocol["statistics"]["bootstrap_seed"])
    rng = np.random.default_rng(seed)
    scopes = cells + ("pooled",)
    metric_names = (
        "absolute_regret",
        "normalized_regret",
        "trimmed_span_normalized_regret",
        "median_span_normalized_regret",
        "exact_oracle_best",
        "tolerant_oracle_best",
        "oracle_top2",
    )
    metric_arrays = {
        (scope, budget, method, metric): np.empty(replicates, dtype=np.float64)
        for scope in scopes
        for budget in budgets
        for method in methods
        for metric in metric_names
    }
    cell_position = {cell: index for index, cell in enumerate(cells)}
    loss_stack = np.stack([np.asarray(losses[cell]) for cell in cells])
    use_chunked = protocol.get("run", {}).get("name") in {
        "R087_FRESH_LIBRARY_REPLICATION",
        "R088_FRESH_INPUT_CONFIRMATION",
        "R089_FRESH_INPUT_CONFIRMATION",
        "R090_FRESH_INPUT_CONFIRMATION",
        "R091_NEW_LIBRARY_REPLICATION",
        "R093_ROBUST_LIBRARY_REPLICATION",
    }
    if use_chunked:
        metric_arrays = _r087_chunked_library_bootstrap(
            cells=cells,
            budgets=budgets,
            methods=methods,
            metric_names=metric_names,
            losses=losses,
            candidate_ids=candidate_ids,
            selection_lookup=selection_lookup,
            panel_ids=panel_ids,
            wave_stratum_indices=wave_stratum_indices,
            denominator_floor=denominator_floor,
            truth_tolerance=truth_tolerance,
            replicates=replicates,
            seed=seed,
            chunk_size=int(protocol["statistics"].get("bootstrap_chunk_size", 256)),
        )
        bootstrap_indices: Sequence[int] = ()
    else:
        bootstrap_indices = range(replicates)
    for bootstrap_index in bootstrap_indices:
        risk_by_cell: dict[str, np.ndarray] = {}
        panel_draws: dict[str, np.ndarray] = {}
        replicate_draws: dict[str, np.ndarray] = {}
        for pde in PDES:
            drawn_waves = rng.integers(0, 4, size=4)
            selected_inputs = []
            for wave_index in drawn_waves:
                wave = wave_stratum_indices[pde][int(wave_index)]
                for stratum in EXPECTED_STRATA:
                    values = wave[stratum]
                    selected_inputs.append(
                        values[rng.integers(0, len(values), size=len(values))]
                    )
            draw = np.concatenate(selected_inputs)
            for cell in cells:
                if cell.startswith(pde + ":"):
                    risk_by_cell[cell] = np.mean(
                        loss_stack[cell_position[cell], draw], axis=0
                    )
            panel_draws[pde] = rng.integers(0, 8, size=8)
            replicate_draws[pde] = rng.integers(0, 4, size=4)
        pooled: dict[tuple[int, str, str], list[float]] = defaultdict(list)
        cell_values: dict[tuple[str, int, str, str], float] = {}
        for cell in cells:
            pde = cell.split(":")[0]
            risk = risk_by_cell[cell]
            ids = tuple(candidate_ids[cell])
            order = sorted(range(8), key=lambda i: (float(risk[i]), ids[i]))
            best, worst = order[0], order[-1]
            denominator = max(float(risk[worst] - risk[best]), denominator_floor)
            trimmed_denominator = max(
                float(risk[order[-2]] - risk[best]), denominator_floor
            )
            median_denominator = max(
                float(np.median(risk) - risk[best]), denominator_floor
            )
            tolerant = set(
                np.flatnonzero(risk <= risk[best] + truth_tolerance).tolist()
            )
            top2 = set(order[:2])
            for budget in budgets:
                for method in methods:
                    values = {metric: [] for metric in metric_names}
                    for drawn_panel in panel_draws[pde]:
                        panel = panel_ids[pde][int(drawn_panel)]
                        selected = selection_lookup[(cell, panel, budget, method)]
                        regret = float(risk[selected] - risk[best])
                        values["absolute_regret"].append(regret)
                        values["normalized_regret"].append(
                            regret / denominator
                        )
                        values["trimmed_span_normalized_regret"].append(
                            regret / trimmed_denominator
                        )
                        values["median_span_normalized_regret"].append(
                            regret / median_denominator
                        )
                        values["exact_oracle_best"].append(float(selected == best))
                        values["tolerant_oracle_best"].append(
                            float(selected in tolerant)
                        )
                        values["oracle_top2"].append(float(selected in top2))
                    for metric, items in values.items():
                        point = float(np.mean(items))
                        metric_arrays[(cell, budget, method, metric)][
                            bootstrap_index
                        ] = point
                        cell_values[(cell, budget, method, metric)] = point
        for pde in PDES:
            for drawn_replicate in replicate_draws[pde]:
                replicate_name = REPLICATES[int(drawn_replicate)]
                for architecture in ARCHITECTURES:
                    cell = f"{pde}:{architecture}:{replicate_name}"
                    for budget in budgets:
                        for method in methods:
                            for metric in metric_names:
                                pooled[(budget, method, metric)].append(
                                    cell_values[(cell, budget, method, metric)]
                                )
        for key, values in pooled.items():
            budget, method, metric = key
            metric_arrays[("pooled", budget, method, metric)][
                bootstrap_index
            ] = float(np.mean(values))
    bootstrap_rows: list[dict[str, Any]] = []
    exposed: dict[str, np.ndarray] = {}
    for (scope, budget, method, metric), values in sorted(metric_arrays.items()):
        lower, upper = _interval(values)
        bootstrap_rows.append(
            {
                "scope": "pooled" if scope == "pooled" else "cell",
                "group": scope,
                "audit_budget": budget,
                "selector": method,
                "metric": metric,
                "bootstrap_mean": float(np.mean(values)),
                "ci_low": lower,
                "ci_high": upper,
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "cluster_unit": (
                    "paired_replicate_within_pde + audit_panel_within_pde + "
                    "deployment_wave_within_pde + input_within_wave_and_stratum"
                ),
            }
        )
        if scope == "pooled":
            exposed[f"{budget}:{method}:{metric}"] = values
    regret_metrics = (
        "absolute_regret",
        "normalized_regret",
        "trimmed_span_normalized_regret",
        "median_span_normalized_regret",
    )
    for budget in budgets:
        comparison_baselines = [
            baseline
            for baseline in (
                "arithmetic_propagated_physics",
                "raw_residual",
                "id_validation",
                "mean_centrality",
                "geometric_medoid",
            )
            if baseline in methods
        ]
        for baseline in comparison_baselines:
            for metric in regret_metrics:
                difference = (
                    exposed[f"{budget}:propagated_physics:{metric}"]
                    - exposed[f"{budget}:{baseline}:{metric}"]
                )
                exposed[f"{budget}:propagated_minus_{baseline}:{metric}"] = difference
                lower, upper = _interval(difference)
                bootstrap_rows.append(
                    {
                        "scope": "pooled",
                        "group": "pooled",
                        "audit_budget": budget,
                        "selector": f"propagated_minus_{baseline}",
                        "metric": f"{metric}_difference",
                        "bootstrap_mean": float(np.mean(difference)),
                        "ci_low": lower,
                        "ci_high": upper,
                        "bootstrap_replicates": replicates,
                        "bootstrap_seed": seed,
                        "cluster_unit": "paired_four_level_hierarchical_difference",
                    }
                )
    random_expectation_rows = []
    for cell, risk in risks.items():
        order = np.argsort(np.asarray(risk), kind="stable")
        best = float(risk[order[0]])
        denominator = max(float(risk[order[-1]]) - best, denominator_floor)
        trimmed_denominator = max(
            float(risk[order[-2]]) - best, denominator_floor
        )
        median_denominator = max(float(np.median(risk)) - best, denominator_floor)
        expected_regret = float(np.mean(risk) - best)
        random_expectation_rows.append(
            {
                "cell_id": cell,
                "deployment_mean_loss_expectation": float(np.mean(risk)),
                "absolute_regret_expectation": expected_regret,
                "normalized_regret_expectation": float(
                    expected_regret / denominator
                ),
                "trimmed_span_normalized_regret_expectation": (
                    expected_regret / trimmed_denominator
                ),
                "median_span_normalized_regret_expectation": (
                    expected_regret / median_denominator
                ),
                "exact_oracle_best_probability": 1.0 / 8.0,
                "calculation": "analytic_uniform_over_eight_frozen_candidates",
            }
        )
    return {
        "route_rows": route_rows,
        "ranking_rows": ranking_rows,
        "bootstrap_rows": bootstrap_rows,
        "bootstrap_arrays": exposed,
        "random_expectation_rows": random_expectation_rows,
        "risks": risks,
    }


__all__ = [
    "build_instancewise_results",
    "build_library_selection_results",
    "squared_hilbert_losses",
]
