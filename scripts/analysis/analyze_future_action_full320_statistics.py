#!/usr/bin/env python3
"""Formal offline statistics for the phase-balanced Future--Action audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import pearsonr, rankdata, spearmanr  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPLAY_ROOT = (
    ROOT
    / "artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3"
)
ARMS = ("imagewam", "geoeffect")
PHASES = (
    "no_effect_approach",
    "contact_onset",
    "active_manipulation",
    "placement_late_effect",
)
PRIMARY_METRICS = (
    "e_visual_2d",
    "e_action_2d",
    "e_closure_2d",
    "e_visual_3d_l2_m",
    "e_action_3d_l2_m",
    "e_closure_3d_l2_m",
)


def _safe_number(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _task_key(row: dict) -> str:
    identity = row["record"]["identity"]
    return f"{identity['base_suite']}::task{int(identity['base_task_index']):02d}"


def _identity_id(row: dict) -> str:
    return str(row["record"]["identity"]["identity_id"])


def _metric(row: dict, key: str) -> float | None:
    if key in row.get("derived", {}):
        return _safe_number(row["derived"].get(key))
    return _safe_number(row["metrics"].get(key))


def _stitched_mask(mask: np.ndarray) -> np.ndarray:
    value = np.asarray(mask, dtype=bool)
    if value.ndim != 3:
        raise ValueError(f"Expected [views,height,width] mask, got {value.shape}.")
    return np.concatenate([value[index] for index in range(value.shape[0])], axis=1)


def _region_mae(reference: np.ndarray, prediction: np.ndarray, region: np.ndarray) -> float | None:
    if reference.shape != prediction.shape:
        raise ValueError(f"Image shape mismatch: {reference.shape} != {prediction.shape}.")
    if region.shape != reference.shape[:2]:
        raise ValueError(f"Mask/image shape mismatch: {region.shape} != {reference.shape[:2]}.")
    if not bool(region.any()):
        return None
    difference = np.abs(prediction.astype(np.float32) - reference.astype(np.float32))
    return float(difference[region].mean())


def _enrich_rows(summary: dict, replay_root: Path) -> list[dict]:
    rows = summary["rows"]
    for row in rows:
        record = row["record"]
        identity = record["identity"]
        run_dir = replay_root / "runs" / record["arm"] / identity["identity_id"]
        oracle = np.load(run_dir / "oracle_masks.npz")
        predicted = np.asarray(Image.open(run_dir / "predicted_future.png").convert("RGB"))
        demo = np.asarray(Image.open(run_dir / "demo_future.png").convert("RGB"))
        executed = np.asarray(Image.open(run_dir / "executed_endpoint.png").convert("RGB"))
        current_mask = _stitched_mask(oracle["current"])
        demo_mask = _stitched_mask(oracle["demo"])
        executed_mask = _stitched_mask(oracle["executed"])
        demo_region = current_mask | demo_mask
        executed_region = current_mask | executed_mask
        row["derived"] = {
            "pred_demo_full_mae": row["metrics"]["predicted_vs_demo"]["mae"],
            "pred_exec_full_mae": row["metrics"]["predicted_vs_executed"]["mae"],
            "pred_demo_target_mae": _region_mae(demo, predicted, demo_region),
            "pred_demo_background_mae": _region_mae(demo, predicted, ~demo_region),
            "pred_exec_target_mae": _region_mae(executed, predicted, executed_region),
            "pred_exec_background_mae": _region_mae(executed, predicted, ~executed_region),
            "demo_target_pixel_fraction": float(demo_region.mean()),
            "exec_target_pixel_fraction": float(executed_region.mean()),
        }
    return rows


def _percentile(values: Iterable[float], lower: float, upper: float) -> list[float]:
    array = np.asarray(list(values), dtype=np.float64)
    if not len(array):
        return [None, None]
    return [float(x) for x in np.quantile(array, [lower, upper])]


def _task_groups(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[_task_key(row)].append(row)
    return groups


def _cluster_bootstrap_mean(
    rows: list[dict], key: str, *, samples: int, seed: int
) -> list[float | None]:
    groups = _task_groups(rows)
    tasks = sorted(groups)
    if len(tasks) < 2:
        return [None, None]
    sums = np.asarray(
        [sum(_metric(row, key) for row in groups[task]) for task in tasks],
        dtype=np.float64,
    )
    counts = np.asarray([len(groups[task]) for task in tasks], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(tasks), size=(samples, len(tasks)))
    estimates = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return _percentile(estimates, 0.025, 0.975)


def _mean_summary(rows: list[dict], key: str, *, samples: int, seed: int) -> dict:
    valid = [row for row in rows if _metric(row, key) is not None]
    values = np.asarray([_metric(row, key) for row in valid], dtype=np.float64)
    if not len(values):
        return {"n": 0, "mean": None, "median": None, "q25": None, "q75": None, "task_cluster_bootstrap_95ci": [None, None]}
    return {
        "n": int(len(values)),
        "task_count": len(_task_groups(valid)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "task_cluster_bootstrap_95ci": _cluster_bootstrap_mean(
            valid, key, samples=samples, seed=seed
        ),
    }


def _paired_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        grouped[_identity_id(row)][row["record"]["arm"]] = row
    output = []
    for identity_id, arms in grouped.items():
        if set(ARMS).issubset(arms):
            output.append(
                {
                    "identity_id": identity_id,
                    "task": _task_key(arms["imagewam"]),
                    "suite": arms["imagewam"]["record"]["identity"]["base_suite"],
                    "phase": arms["imagewam"]["record"]["identity"]["phase"],
                    "imagewam": arms["imagewam"],
                    "geoeffect": arms["geoeffect"],
                }
            )
    return sorted(output, key=lambda item: item["identity_id"])


def _paired_cluster_bootstrap(
    pairs: list[dict], key: str, *, samples: int, seed: int
) -> list[float | None]:
    groups: dict[str, list[float]] = defaultdict(list)
    for pair in pairs:
        left = _metric(pair["imagewam"], key)
        right = _metric(pair["geoeffect"], key)
        if left is not None and right is not None:
            groups[pair["task"]].append(right - left)
    tasks = sorted(groups)
    if len(tasks) < 2:
        return [None, None]
    sums = np.asarray([sum(groups[task]) for task in tasks], dtype=np.float64)
    counts = np.asarray([len(groups[task]) for task in tasks], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(tasks), size=(samples, len(tasks)))
    estimates = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return _percentile(estimates, 0.025, 0.975)


def _task_sign_flip_p(pairs: list[dict], key: str, *, samples: int, seed: int) -> float | None:
    groups: dict[str, list[float]] = defaultdict(list)
    for pair in pairs:
        left = _metric(pair["imagewam"], key)
        right = _metric(pair["geoeffect"], key)
        if left is not None and right is not None:
            groups[pair["task"]].append(right - left)
    task_means = np.asarray([np.mean(value) for value in groups.values()], dtype=np.float64)
    if len(task_means) < 2:
        return None
    observed = abs(float(task_means.mean()))
    rng = np.random.default_rng(seed)
    exceed = 0
    remaining = samples
    while remaining:
        batch = min(10_000, remaining)
        signs = rng.choice((-1.0, 1.0), size=(batch, len(task_means)))
        permuted = np.abs(np.mean(signs * task_means[None, :], axis=1))
        exceed += int(np.sum(permuted >= observed - 1e-15))
        remaining -= batch
    return float((exceed + 1) / (samples + 1))


def _paired_summary(pairs: list[dict], key: str, *, samples: int, seed: int) -> dict:
    valid = []
    for pair in pairs:
        left = _metric(pair["imagewam"], key)
        right = _metric(pair["geoeffect"], key)
        if left is not None and right is not None:
            valid.append((pair, left, right))
    if not valid:
        return {"n": 0}
    filtered_pairs = [item[0] for item in valid]
    left = np.asarray([item[1] for item in valid], dtype=np.float64)
    right = np.asarray([item[2] for item in valid], dtype=np.float64)
    delta = right - left
    return {
        "n": int(len(delta)),
        "task_count": len({item[0]["task"] for item in valid}),
        "imagewam_mean": float(left.mean()),
        "geoeffect_mean": float(right.mean()),
        "geoeffect_minus_imagewam_mean": float(delta.mean()),
        "geoeffect_minus_imagewam_median": float(np.median(delta)),
        "geoeffect_lower_count": int(np.sum(delta < 0)),
        "imagewam_lower_count": int(np.sum(delta > 0)),
        "tie_count": int(np.sum(delta == 0)),
        "task_cluster_bootstrap_95ci": _paired_cluster_bootstrap(
            filtered_pairs, key, samples=samples, seed=seed
        ),
        "task_cluster_sign_flip_p": _task_sign_flip_p(
            filtered_pairs, key, samples=max(100_000, samples), seed=seed + 10_000
        ),
    }


def _within_task_ranks(rows: list[dict], key: str) -> dict[str, float]:
    groups = _task_groups([row for row in rows if _metric(row, key) is not None])
    output = {}
    for task_rows in groups.values():
        values = np.asarray([_metric(row, key) for row in task_rows], dtype=np.float64)
        ranks = (rankdata(values, method="average") - 0.5) / len(values)
        for row, value in zip(task_rows, ranks, strict=True):
            output[_identity_id(row)] = float(value)
    return output


def _correlation_summary(
    rows: list[dict], x_key: str, y_key: str, *, samples: int, seed: int
) -> dict:
    valid = [row for row in rows if _metric(row, x_key) is not None and _metric(row, y_key) is not None]
    if len(valid) < 3:
        return {"n": len(valid)}
    x = np.asarray([_metric(row, x_key) for row in valid], dtype=np.float64)
    y = np.asarray([_metric(row, y_key) for row in valid], dtype=np.float64)
    x_rank_map = _within_task_ranks(valid, x_key)
    y_rank_map = _within_task_ranks(valid, y_key)
    rank_rows = [row for row in valid if _identity_id(row) in x_rank_map and _identity_id(row) in y_rank_map]

    def within_pearson(sample: list[dict]) -> float:
        sx = np.asarray([x_rank_map[_identity_id(row)] for row in sample], dtype=np.float64)
        sy = np.asarray([y_rank_map[_identity_id(row)] for row in sample], dtype=np.float64)
        return float(pearsonr(sx, sy).statistic)

    rank_groups = _task_groups(rank_rows)
    rank_tasks = sorted(rank_groups)
    sufficient = []
    for task in rank_tasks:
        sx = np.asarray(
            [x_rank_map[_identity_id(row)] for row in rank_groups[task]], dtype=np.float64
        )
        sy = np.asarray(
            [y_rank_map[_identity_id(row)] for row in rank_groups[task]], dtype=np.float64
        )
        sufficient.append(
            (len(sx), sx.sum(), sy.sum(), np.square(sx).sum(), np.square(sy).sum(), (sx * sy).sum())
        )
    sufficient_array = np.asarray(sufficient, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(rank_tasks), size=(samples, len(rank_tasks)))
    totals = sufficient_array[indices].sum(axis=1)
    n, sum_x, sum_y, sum_x2, sum_y2, sum_xy = totals.T
    covariance = sum_xy - sum_x * sum_y / n
    variance_x = sum_x2 - np.square(sum_x) / n
    variance_y = sum_y2 - np.square(sum_y) / n
    denominator = np.sqrt(np.maximum(variance_x * variance_y, 0.0))
    bootstrap_correlations = np.divide(
        covariance,
        denominator,
        out=np.full_like(covariance, np.nan),
        where=denominator > 0,
    )

    return {
        "n": len(valid),
        "task_count": len(_task_groups(valid)),
        "raw_pearson_r": float(pearsonr(x, y).statistic),
        "raw_spearman_rho": float(spearmanr(x, y).statistic),
        "within_task_rank_pearson_r": within_pearson(rank_rows),
        "within_task_rank_spearman_rho": float(
            spearmanr(
                [x_rank_map[_identity_id(row)] for row in rank_rows],
                [y_rank_map[_identity_id(row)] for row in rank_rows],
            ).statistic
        ),
        "within_task_rank_pearson_task_bootstrap_95ci": _percentile(
            bootstrap_correlations[np.isfinite(bootstrap_correlations)], 0.025, 0.975
        ),
    }


def _quadrant_membership(rows: list[dict], threshold_source: list[dict] | None = None) -> dict[str, str]:
    source = rows if threshold_source is None else threshold_source
    thresholds = {}
    for task, task_rows in _task_groups(source).items():
        values = [
            (_metric(row, "e_visual_2d"), _metric(row, "e_action_2d"))
            for row in task_rows
        ]
        finite = [(visual, action) for visual, action in values if visual is not None and action is not None]
        if len(finite) >= 4:
            visual = np.asarray([item[0] for item in finite])
            action = np.asarray([item[1] for item in finite])
            thresholds[task] = (*np.quantile(visual, [0.25, 0.75]), *np.quantile(action, [0.25, 0.75]))
    output = {}
    for row in rows:
        visual = _metric(row, "e_visual_2d")
        action = _metric(row, "e_action_2d")
        if visual is None or action is None or _task_key(row) not in thresholds:
            continue
        v25, v75, a25, a75 = thresholds[_task_key(row)]
        label = "middle"
        if visual <= v25 and action <= a25:
            label = "Q1_visual_good_action_good"
        elif visual <= v25 and action >= a75:
            label = "Q2_visual_good_action_bad"
        elif visual >= v75 and action <= a25:
            label = "Q3_visual_bad_action_good"
        elif visual >= v75 and action >= a75:
            label = "Q4_visual_bad_action_bad"
        elif visual <= v25:
            label = "visual_good_action_middle"
        elif visual >= v75:
            label = "visual_bad_action_middle"
        output[_identity_id(row)] = label
    return output


def _quadrant_summary(rows: list[dict], threshold_source: list[dict] | None = None) -> dict:
    membership = _quadrant_membership(rows, threshold_source)
    counts = Counter(membership.values())
    corners = sum(counts[f"Q{index}_{suffix}"] for index, suffix in (
        (1, "visual_good_action_good"),
        (2, "visual_good_action_bad"),
        (3, "visual_bad_action_good"),
        (4, "visual_bad_action_bad"),
    ))
    mismatch = counts["Q2_visual_good_action_bad"] + counts["Q3_visual_bad_action_good"]
    visual_good = sum(value.startswith("Q1_") or value.startswith("Q2_") or value == "visual_good_action_middle" for value in membership.values())
    visual_bad = sum(value.startswith("Q3_") or value.startswith("Q4_") or value == "visual_bad_action_middle" for value in membership.values())
    return {
        "valid_n": len(membership),
        "counts": dict(counts),
        "corner_n": corners,
        "mismatch_corner_n": mismatch,
        "mismatch_rate_among_corners": mismatch / corners if corners else None,
        "p_action_bad_given_visual_good": counts["Q2_visual_good_action_bad"] / visual_good if visual_good else None,
        "p_action_good_given_visual_bad": counts["Q3_visual_bad_action_good"] / visual_bad if visual_bad else None,
        "membership": membership,
    }


def _quadrant_task_counts(rows: list[dict], membership: dict[str, str]) -> dict[str, np.ndarray]:

    output: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(6, dtype=np.float64))
    for row in rows:
        label = membership.get(_identity_id(row))
        if label is None:
            continue
        counts = output[_task_key(row)]
        if label.startswith(("Q1_", "Q2_", "Q3_", "Q4_")):
            counts[0] += 1
        if label.startswith(("Q2_", "Q3_")):
            counts[1] += 1
        if label.startswith(("Q1_", "Q2_")) or label == "visual_good_action_middle":
            counts[2] += 1
        if label.startswith("Q2_"):
            counts[3] += 1
        if label.startswith(("Q3_", "Q4_")) or label == "visual_bad_action_middle":
            counts[4] += 1
        if label.startswith("Q3_"):
            counts[5] += 1
    return output


def _quadrant_bootstrap(
    task_counts: dict[str, np.ndarray], *, samples: int, seed: int
) -> dict[str, list[float | None]]:
    tasks = sorted(task_counts)
    if len(tasks) < 2:
        return {}
    matrix = np.stack([task_counts[task] for task in tasks])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(tasks), size=(samples, len(tasks)))
    totals = matrix[indices].sum(axis=1)

    def ratio(numerator: int, denominator: int) -> list[float | None]:
        values = np.divide(
            totals[:, numerator],
            totals[:, denominator],
            out=np.full(samples, np.nan),
            where=totals[:, denominator] > 0,
        )
        return _percentile(values[np.isfinite(values)], 0.025, 0.975)

    return {
        "mismatch_rate_among_corners_95ci": ratio(1, 0),
        "p_action_bad_given_visual_good_95ci": ratio(3, 2),
        "p_action_good_given_visual_bad_95ci": ratio(5, 4),
    }


def _quadrant_delta_bootstrap(
    left: dict[str, np.ndarray],
    right: dict[str, np.ndarray],
    *,
    samples: int,
    seed: int,
) -> dict:
    tasks = sorted(set(left) | set(right))
    left_matrix = np.stack([left.get(task, np.zeros(6)) for task in tasks])
    right_matrix = np.stack([right.get(task, np.zeros(6)) for task in tasks])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(tasks), size=(samples, len(tasks)))
    left_totals = left_matrix[indices].sum(axis=1)
    right_totals = right_matrix[indices].sum(axis=1)
    left_rate = left_totals[:, 1] / np.maximum(left_totals[:, 0], 1)
    right_rate = right_totals[:, 1] / np.maximum(right_totals[:, 0], 1)
    delta = right_rate - left_rate
    return {
        "geoeffect_minus_imagewam_mismatch_rate": float(
            right_matrix[:, 1].sum() / max(right_matrix[:, 0].sum(), 1)
            - left_matrix[:, 1].sum() / max(left_matrix[:, 0].sum(), 1)
        ),
        "task_cluster_bootstrap_95ci": _percentile(delta, 0.025, 0.975),
    }


def _binary_paired_coverage(pairs: list[dict], key: str) -> dict:
    left_only = right_only = both = neither = 0
    for pair in pairs:
        left = bool(pair["imagewam"]["metrics"][key])
        right = bool(pair["geoeffect"]["metrics"][key])
        if left and right:
            both += 1
        elif left:
            left_only += 1
        elif right:
            right_only += 1
        else:
            neither += 1
    discordant = left_only + right_only
    if discordant:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(left_only, right_only), discordant, 0.5).pvalue)
    else:
        p_value = 1.0
    return {
        "both_valid": both,
        "imagewam_only_valid": left_only,
        "geoeffect_only_valid": right_only,
        "neither_valid": neither,
        "mcnemar_exact_p": p_value,
    }


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= 1e-8 or right_norm <= 1e-8:
        return None
    return float(np.dot(left, right) / (left_norm * right_norm))


def _translation_2d(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1, 3)
    return array[:, :2].reshape(-1)


def _diverse_top(candidates: list[dict], limit: int = 10) -> list[dict]:
    ordered = sorted(candidates, key=lambda item: item["score"], reverse=True)
    selected, used_tasks = [], set()
    for candidate in ordered:
        if candidate["task"] not in used_tasks:
            selected.append(candidate)
            used_tasks.add(candidate["task"])
            if len(selected) == limit:
                return selected
    for candidate in ordered:
        if candidate not in selected:
            selected.append(candidate)
            if len(selected) == limit:
                break
    return selected


def _case_record(row: dict, replay_root: Path, score: float, reason: str) -> dict:
    identity = row["record"]["identity"]
    return {
        "arm": row["record"]["arm"],
        "identity_id": identity["identity_id"],
        "task": _task_key(row),
        "task_name": identity["base_task_name"],
        "phase": identity["phase"],
        "score": float(score),
        "reason": reason,
        "e_visual_2d": _metric(row, "e_visual_2d"),
        "e_action_2d": _metric(row, "e_action_2d"),
        "e_closure_2d": _metric(row, "e_closure_2d"),
        "contact_sheet": str(
            replay_root / "contact_sheets" / f"{row['record']['arm']}__{identity['identity_id']}.png"
        ),
    }


def _qualitative_cases(rows: list[dict], pairs: list[dict], replay_root: Path) -> dict:
    output: dict[str, list[dict]] = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["record"]["arm"] == arm]
        visual_rank = _within_task_ranks(arm_rows, "e_visual_2d")
        action_rank = _within_task_ranks(arm_rows, "e_action_2d")
        case_a, case_b, case_c = [], [], []
        for row in arm_rows:
            identity = _identity_id(row)
            if identity not in visual_rank or identity not in action_rank:
                continue
            if visual_rank[identity] <= 0.25 and action_rank[identity] >= 0.75:
                case_a.append(_case_record(row, replay_root, action_rank[identity] - visual_rank[identity], "visual-good/action-bad task-local extreme"))
            if visual_rank[identity] >= 0.75 and action_rank[identity] <= 0.25:
                case_b.append(_case_record(row, replay_root, visual_rank[identity] - action_rank[identity], "visual-bad/action-good task-local extreme"))
            metrics = row["metrics"]
            visual = _translation_2d(metrics["g_visual_2d"])
            executed = _translation_2d(metrics["g_exec_2d"])
            demo = _translation_2d(metrics["g_demo_2d"])
            visual_demo = _cosine(visual, demo)
            exec_demo = _cosine(executed, demo)
            if visual_demo is not None and exec_demo is not None and visual_demo > 0.5 and exec_demo < 0.0:
                case_c.append(_case_record(row, replay_root, visual_demo - exec_demo, f"visual-demo cosine={visual_demo:.3f}, executed-demo cosine={exec_demo:.3f}"))
        output[f"A_{arm}_visual_good_action_bad"] = _diverse_top(case_a)
        output[f"B_{arm}_visual_bad_action_good"] = _diverse_top(case_b)
        output[f"C_{arm}_visual_direction_right_execution_wrong"] = _diverse_top(case_c)

    case_d = []
    for pair in pairs:
        left = _metric(pair["imagewam"], "e_closure_2d")
        right = _metric(pair["geoeffect"], "e_closure_2d")
        if left is None or right is None or right >= left:
            continue
        record = _case_record(pair["imagewam"], replay_root, left - right, "same-state GeoEffect closure improvement")
        record["geoeffect_e_closure_2d"] = right
        record["geoeffect_contact_sheet"] = str(
            replay_root / "contact_sheets" / f"geoeffect__{pair['identity_id']}.png"
        )
        case_d.append(record)
    output["D_imagewam_high_mismatch_geoeffect_lower"] = _diverse_top(case_d)
    return output


def _write_pair_csv(path: Path, pairs: list[dict]) -> None:
    fields = ["identity_id", "task", "suite", "phase"]
    for key in PRIMARY_METRICS:
        fields.extend((f"imagewam_{key}", f"geoeffect_{key}", f"delta_{key}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for pair in pairs:
            record = {key: pair[key] for key in ("identity_id", "task", "suite", "phase")}
            for metric in PRIMARY_METRICS:
                left, right = _metric(pair["imagewam"], metric), _metric(pair["geoeffect"], metric)
                record[f"imagewam_{metric}"] = left
                record[f"geoeffect_{metric}"] = right
                record[f"delta_{metric}"] = right - left if left is not None and right is not None else None
            writer.writerow(record)


def _plot_scatter(rows: list[dict], output: Path) -> None:
    colors = dict(zip(PHASES, ("#4C78A8", "#F58518", "#54A24B", "#E45756"), strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, arm in zip(axes, ARMS, strict=True):
        arm_rows = [row for row in rows if row["record"]["arm"] == arm]
        common_rows = [
            row
            for row in arm_rows
            if _metric(row, "e_visual_2d") is not None
            and _metric(row, "e_action_2d") is not None
        ]
        visual_rank = _within_task_ranks(common_rows, "e_visual_2d")
        action_rank = _within_task_ranks(common_rows, "e_action_2d")
        for phase in PHASES:
            selected = [row for row in arm_rows if row["record"]["identity"]["phase"] == phase and _identity_id(row) in visual_rank and _identity_id(row) in action_rank]
            axis.scatter(
                [visual_rank[_identity_id(row)] for row in selected],
                [action_rank[_identity_id(row)] for row in selected],
                s=22,
                alpha=0.72,
                color=colors[phase],
                label=phase.replace("_", " "),
                edgecolors="none",
            )
        values = [row for row in common_rows if _identity_id(row) in visual_rank and _identity_id(row) in action_rank]
        rho = pearsonr(
            [visual_rank[_identity_id(row)] for row in values],
            [action_rank[_identity_id(row)] for row in values],
        ).statistic
        axis.axvline(0.25, color="#777777", linestyle="--", linewidth=1)
        axis.axvline(0.75, color="#777777", linestyle="--", linewidth=1)
        axis.axhline(0.25, color="#777777", linestyle="--", linewidth=1)
        axis.axhline(0.75, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(f"{arm}  within-task r={rho:.3f}")
        axis.set_xlabel("Visual-to-demo effect error percentile")
        axis.grid(alpha=0.15)
    axes[0].set_ylabel("Executed-action-to-demo effect error percentile")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Future visual quality and executed action consequence are only partially coupled")
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_paired_deltas(statistics: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, keys, title, scale in (
        (axes[0], PRIMARY_METRICS[:3], "2D normalized effect errors", 1.0),
        (axes[1], PRIMARY_METRICS[3:], "3D translation errors (mm)", 1000.0),
    ):
        means, lows, highs = [], [], []
        for key in keys:
            item = statistics["paired"]["all"][key]
            mean = item["geoeffect_minus_imagewam_mean"] * scale
            low, high = item["task_cluster_bootstrap_95ci"]
            means.append(mean)
            lows.append(mean - low * scale)
            highs.append(high * scale - mean)
        positions = np.arange(len(keys))
        colors = ["#59A14F" if value < 0 else "#E15759" for value in means]
        axis.bar(positions, means, color=colors, alpha=0.88)
        axis.errorbar(positions, means, yerr=[lows, highs], fmt="none", ecolor="black", capsize=5)
        axis.axhline(0, color="black", linewidth=1)
        axis.set_xticks(positions, ("Visual", "Action", "Closure"))
        axis.set_title(title)
        axis.set_ylabel("GeoEffect - ImageWAM (lower is better)")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Paired consequence-error deltas with task-cluster bootstrap 95% CI")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_phase_deltas(statistics: dict, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 4.8))
    positions = np.arange(len(PHASES))
    means, lows, highs = [], [], []
    for phase in PHASES:
        item = statistics["paired"][f"phase:{phase}"]["e_closure_2d"]
        mean = item["geoeffect_minus_imagewam_mean"]
        low, high = item["task_cluster_bootstrap_95ci"]
        means.append(mean)
        lows.append(mean - low)
        highs.append(high - mean)
    colors = ["#59A14F" if value < 0 else "#E15759" for value in means]
    axis.bar(positions, means, color=colors)
    axis.errorbar(positions, means, yerr=[lows, highs], fmt="none", ecolor="black", capsize=5)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xticks(positions, [phase.replace("_", "\n") for phase in PHASES])
    axis.set_ylabel("GeoEffect - ImageWAM E_closure 2D")
    axis.set_title("Closure improvement is phase-dependent and uncertain")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_fidelity_correlations(statistics: dict, output: Path) -> None:
    labels = ("Full frame", "Target region", "Background")
    keys = (
        "pred_demo_full_mae_vs_e_action_2d",
        "pred_demo_target_mae_vs_e_action_2d",
        "pred_demo_background_mae_vs_e_action_2d",
    )
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(keys))
    width = 0.34
    for index, arm in enumerate(ARMS):
        values = [statistics["correlations"][arm][key]["within_task_rank_pearson_r"] for key in keys]
        axis.bar(x + (index - 0.5) * width, values, width, label=arm, color=("#4C78A8", "#F28E2B")[index])
    axis.set_xticks(x, labels)
    axis.set_ylabel("Within-task rank correlation with E_action 2D")
    axis.set_title("Pixel fidelity is an incomplete proxy for executed action consequence")
    axis.axhline(0, color="black", linewidth=1)
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_quadrants(statistics: dict, output: Path) -> None:
    labels = ("Q1\ngood/good", "Q2\nvisual good/action bad", "Q3\nvisual bad/action good", "Q4\nbad/bad")
    keys = (
        "Q1_visual_good_action_good",
        "Q2_visual_good_action_bad",
        "Q3_visual_bad_action_good",
        "Q4_visual_bad_action_bad",
    )
    fig, axis = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(keys))
    width = 0.34
    for index, arm in enumerate(ARMS):
        counts = statistics["quadrants"]["arm_local"][arm]["counts"]
        axis.bar(x + (index - 0.5) * width, [counts.get(key, 0) for key in keys], width, label=arm, color=("#4C78A8", "#F28E2B")[index])
    axis.set_xticks(x, labels)
    axis.set_ylabel("Number of task-local extreme samples")
    axis.set_title("Visual/action mismatch exists; GeoEffect does not reduce extreme counts")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _qualitative_montage(cases: list[dict], output: Path) -> None:
    selected = cases[:4]
    if not selected:
        return
    images = []
    for case in selected:
        image = Image.open(case["contact_sheet"]).convert("RGB")
        image.thumbnail((900, 900))
        images.append(image.copy())
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    canvas = Image.new("RGB", (width * 2, height * 2), "white")
    for index, image in enumerate(images):
        canvas.paste(image, ((index % 2) * width, (index // 2) * height))
    canvas.save(output)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-root", type=Path, default=DEFAULT_REPLAY_ROOT)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260902)
    args = parser.parse_args()
    summary_path = args.replay_root / "metrics_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("run_count") != 640 or summary.get("identity_count") != 320:
        raise RuntimeError("Formal full320 analysis requires exactly 640 paired runs / 320 identities.")
    rows = _enrich_rows(summary, args.replay_root)
    pairs = _paired_rows(rows)
    if len(pairs) != 320:
        raise RuntimeError(f"Expected 320 matched identities, got {len(pairs)}.")

    output_root = args.replay_root / "formal_analysis"
    figure_root = output_root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    all_metric_keys = PRIMARY_METRICS + (
        "pred_demo_full_mae",
        "pred_demo_target_mae",
        "pred_demo_background_mae",
        "pred_exec_full_mae",
        "pred_exec_target_mae",
        "pred_exec_background_mae",
    )

    statistics = {
        "schema_version": "future_action_full320_formal_statistics_v1",
        "source": str(summary_path),
        "protocol": {
            "runs": len(rows),
            "paired_identities": len(pairs),
            "tasks": len({_task_key(row) for row in rows}),
            "bootstrap_unit": "LIBERO task",
            "bootstrap_samples": args.bootstrap_samples,
            "seed": args.seed,
            "success_prediction_available": False,
            "success_prediction_reason": "Phase-balanced probes are open-loop diagnostic forks and contain no matched closed-loop success label.",
        },
        "coverage": {
            "effect_2d_valid": _binary_paired_coverage(pairs, "effect_2d_valid"),
            "effect_3d_teacher_valid": _binary_paired_coverage(pairs, "effect_3d_teacher_valid"),
            "effect_3d_high_confidence_valid": _binary_paired_coverage(pairs, "effect_3d_high_confidence_valid"),
        },
        "by_arm": {},
        "paired": {},
        "correlations": {},
        "quadrants": {},
    }
    for arm_index, arm in enumerate(ARMS):
        arm_rows = [row for row in rows if row["record"]["arm"] == arm]
        statistics["by_arm"][arm] = {
            key: _mean_summary(
                arm_rows,
                key,
                samples=args.bootstrap_samples,
                seed=args.seed + arm_index * 100 + index,
            )
            for index, key in enumerate(all_metric_keys)
        }

    subsets: dict[str, Callable[[dict], bool]] = {
        "all": lambda pair: True,
        "demo_effect_2d_nonzero": lambda pair: bool(pair["imagewam"]["metrics"]["demo_effect_2d_nonzero"]),
        "demo_effect_physical_nonzero": lambda pair: bool(pair["imagewam"]["metrics"]["demo_effect_3d_nonzero"]),
    }
    subsets.update({f"phase:{phase}": lambda pair, phase=phase: pair["phase"] == phase for phase in PHASES})
    suites = sorted({pair["suite"] for pair in pairs})
    subsets.update({f"suite:{suite}": lambda pair, suite=suite: pair["suite"] == suite for suite in suites})
    for subset_index, (name, predicate) in enumerate(subsets.items()):
        selected = [pair for pair in pairs if predicate(pair)]
        statistics["paired"][name] = {
            key: _paired_summary(
                selected,
                key,
                samples=args.bootstrap_samples,
                seed=args.seed + 1000 + subset_index * 100 + index,
            )
            for index, key in enumerate(all_metric_keys)
        }

    correlation_pairs = (
        ("e_visual_2d", "e_action_2d"),
        ("e_closure_2d", "e_action_2d"),
        ("pred_demo_full_mae", "e_action_2d"),
        ("pred_demo_target_mae", "e_action_2d"),
        ("pred_demo_background_mae", "e_action_2d"),
        ("pred_exec_full_mae", "e_closure_2d"),
        ("pred_exec_target_mae", "e_closure_2d"),
    )
    for arm_index, arm in enumerate(ARMS):
        arm_rows = [row for row in rows if row["record"]["arm"] == arm]
        statistics["correlations"][arm] = {}
        for index, (left, right) in enumerate(correlation_pairs):
            statistics["correlations"][arm][f"{left}_vs_{right}"] = _correlation_summary(
                arm_rows,
                left,
                right,
                samples=args.bootstrap_samples,
                seed=args.seed + 3000 + arm_index * 100 + index,
            )

    local_quadrants = {}
    local_task_counts = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["record"]["arm"] == arm]
        local_quadrants[arm] = _quadrant_summary(arm_rows)
        local_task_counts[arm] = _quadrant_task_counts(
            arm_rows, local_quadrants[arm]["membership"]
        )
        local_quadrants[arm].update(
            _quadrant_bootstrap(
                local_task_counts[arm],
                samples=args.bootstrap_samples,
                seed=args.seed + 5000 + ARMS.index(arm),
            )
        )
    baseline_rows = [row for row in rows if row["record"]["arm"] == "imagewam"]
    baseline_threshold_quadrants = {}
    baseline_task_counts = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["record"]["arm"] == arm]
        baseline_threshold_quadrants[arm] = _quadrant_summary(
            arm_rows, threshold_source=baseline_rows
        )
        baseline_task_counts[arm] = _quadrant_task_counts(
            arm_rows, baseline_threshold_quadrants[arm]["membership"]
        )
        baseline_threshold_quadrants[arm].update(
            _quadrant_bootstrap(
                baseline_task_counts[arm],
                samples=args.bootstrap_samples,
                seed=args.seed + 5100 + ARMS.index(arm),
            )
        )
    statistics["quadrants"] = {
        "arm_local": local_quadrants,
        "imagewam_threshold_sensitivity": baseline_threshold_quadrants,
        "arm_local_paired_task_delta": _quadrant_delta_bootstrap(
            local_task_counts["imagewam"],
            local_task_counts["geoeffect"],
            samples=args.bootstrap_samples,
            seed=args.seed + 5200,
        ),
        "imagewam_threshold_paired_task_delta": _quadrant_delta_bootstrap(
            baseline_task_counts["imagewam"],
            baseline_task_counts["geoeffect"],
            samples=args.bootstrap_samples,
            seed=args.seed + 5300,
        ),
    }

    cases = _qualitative_cases(rows, pairs, args.replay_root)
    statistics["qualitative_cases"] = cases
    _write_pair_csv(output_root / "paired_identity_metrics.csv", pairs)
    (output_root / "qualitative_cases.json").write_text(
        json.dumps(_json_safe(cases), indent=2) + "\n", encoding="utf-8"
    )
    _plot_scatter(rows, figure_root / "visual_action_scatter.png")
    _plot_paired_deltas(statistics, figure_root / "paired_effect_deltas.png")
    _plot_phase_deltas(statistics, figure_root / "phase_closure_deltas.png")
    _plot_fidelity_correlations(statistics, figure_root / "fidelity_correlations.png")
    _plot_quadrants(statistics, figure_root / "four_quadrants.png")
    _qualitative_montage(
        cases["D_imagewam_high_mismatch_geoeffect_lower"],
        figure_root / "qualitative_geoeffect_improvements.png",
    )
    output = _json_safe(statistics)
    (output_root / "formal_statistics.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in output.items() if key not in {"by_arm", "paired", "qualitative_cases"}}, indent=2))
    print(f"formal statistics: {output_root / 'formal_statistics.json'}")


if __name__ == "__main__":
    main()
