#!/usr/bin/env python3
"""Compute phase-balanced effect triplets and render mask-aware sheets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gae_wam.diagnostics.effect_consistency import (  # noqa: E402
    image_fidelity_metrics,
    triplet_effect_metrics,
    visual_effect_from_masks,
)


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if not len(xs):
        return None
    return float(xs.mean()), float(ys.mean())


def _overlay_stitched(
    image: Image.Image,
    masks: np.ndarray,
    *,
    current_masks: np.ndarray | None = None,
) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    views, height, width = masks.shape
    overlay = base.astype(np.float32)
    draw_image = Image.fromarray(base)
    draw = ImageDraw.Draw(draw_image)
    for view in range(views):
        left = view * width
        target = np.asarray(masks[view], dtype=bool)
        region = overlay[:, left : left + width]
        region[target] = 0.65 * region[target] + 0.35 * np.asarray([255, 40, 40])
        endpoint = _mask_centroid(target)
        start = (
            _mask_centroid(np.asarray(current_masks[view], dtype=bool))
            if current_masks is not None
            else endpoint
        )
        if start is not None:
            sx, sy = start[0] + left, start[1]
            draw.ellipse((sx - 4, sy - 4, sx + 4, sy + 4), fill=(0, 130, 255))
        if endpoint is not None:
            ex, ey = endpoint[0] + left, endpoint[1]
            draw.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill=(255, 30, 30))
            if start is not None and current_masks is not None:
                draw.line((sx, sy, ex, ey), fill=(255, 215, 0), width=3)
                angle = math.atan2(ey - sy, ex - sx)
                for offset in (-0.55, 0.55):
                    draw.line(
                        (
                            ex,
                            ey,
                            ex - 9 * math.cos(angle + offset),
                            ey - 9 * math.sin(angle + offset),
                        ),
                        fill=(255, 215, 0),
                        width=3,
                    )
    composited = Image.blend(Image.fromarray(overlay.astype(np.uint8)), draw_image, 0.55)
    return composited


def _compact(values) -> str:
    if values is None:
        return "NA"
    return np.array2string(np.asarray(values, dtype=np.float32), precision=3, suppress_small=True)


def _contact_sheet(run_dir: Path, record: dict, metrics: dict, output: Path) -> None:
    sam = np.load(run_dir / "sam3_masks.npz")
    oracle = np.load(run_dir / "oracle_masks.npz")
    panel_names = (
        "Current + target mask",
        "Predicted Future + implied effect",
        "Executed Future + action effect",
        "Demo Future + demo effect",
    )
    filenames = ("current.png", "predicted_future.png", "executed_endpoint.png", "demo_future.png")
    masks = (
        np.asarray(oracle["current"], dtype=bool),
        np.asarray(sam["predicted"], dtype=bool),
        np.asarray(oracle["executed"], dtype=bool),
        np.asarray(oracle["demo"], dtype=bool),
    )
    current_masks = masks[0]
    reference = Image.open(run_dir / "current.png").convert("RGB")
    images = []
    for index, filename in enumerate(filenames):
        path = run_dir / filename
        image = Image.open(path).convert("RGB") if path.exists() else Image.new("RGB", reference.size, (55, 55, 55))
        images.append(
            _overlay_stitched(
                image,
                masks[index],
                current_masks=None if index == 0 else current_masks,
            )
        )
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    label_height = 28
    text_height = 210
    canvas = Image.new("RGB", (width * 2, (height + label_height) * 2 + text_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (name, image) in enumerate(zip(panel_names, images, strict=True)):
        column, row = index % 2, index // 2
        x, y = column * width, row * (height + label_height)
        canvas.paste(image.resize((width, height)), (x, y + label_height))
        draw.rectangle((x, y, x + width, y + label_height), fill=(20, 20, 20))
        draw.text((x + 8, y + 7), name, fill="white")
    action = np.load(run_dir / "action_chunk.npy")
    summary_y = 2 * (height + label_height) + 5
    lines = [
        f"{record['arm']} | {record['identity']['identity_id']} | phase={record['identity'].get('phase')}",
        f"Instruction: {record['task_language']}",
        "Action mean xyz=" + _compact(action[:, :3].mean(0)) + " endpoint xyz=" + _compact(action[-1, :3]),
        "e_visual 2D=" + _compact(metrics.get("g_visual_2d")),
        "e_exec   2D=" + _compact(metrics.get("g_exec_2d")),
        "e_demo   2D=" + _compact(metrics.get("g_demo_2d")),
        "3D visual/exec/demo(m): "
        + _compact(metrics.get("g_visual_translation_m"))
        + " / "
        + _compact(metrics.get("g_exec_translation_m"))
        + " / "
        + _compact(metrics.get("g_demo_translation_m")),
        "E_visual/E_action/E_closure 2D: "
        f"{metrics.get('e_visual_2d')} / {metrics.get('e_action_2d')} / {metrics.get('e_closure_2d')}",
        "E_visual/E_action/E_closure 3D(m, high-conf only): "
        f"{metrics.get('e_visual_3d_l2_m')} / {metrics.get('e_action_3d_l2_m')} / {metrics.get('e_closure_3d_l2_m')}",
    ]
    for index, line in enumerate(lines):
        draw.text((8, summary_y + index * 21), line, fill=(0, 0, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def _mean(rows: list[dict], key: str) -> float | None:
    values = [row["metrics"].get(key) for row in rows]
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def _quadrants(rows: list[dict]) -> dict[str, int]:
    output = Counter()
    by_task: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_task[row["record"]["identity"]["base_task_name"]].append(row)
    for task_rows in by_task.values():
        visual = np.asarray([row["metrics"]["e_visual_2d"] for row in task_rows], dtype=np.float64)
        action = np.asarray([row["metrics"]["e_action_2d"] for row in task_rows], dtype=np.float64)
        finite = np.isfinite(visual) & np.isfinite(action)
        if finite.sum() < 4:
            continue
        v25, v75 = np.quantile(visual[finite], [0.25, 0.75])
        a25, a75 = np.quantile(action[finite], [0.25, 0.75])
        for v, a in zip(visual[finite], action[finite], strict=True):
            if v <= v25 and a <= a25:
                output["Q1_visual_good_action_good"] += 1
            elif v <= v25 and a >= a75:
                output["Q2_visual_good_action_bad"] += 1
            elif v >= v75 and a <= a25:
                output["Q3_visual_bad_action_good"] += 1
            elif v >= v75 and a >= a75:
                output["Q4_visual_bad_action_bad"] += 1
    return dict(output)


def _paired_trend(rows: list[dict]) -> dict:
    by_identity: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_identity[row["record"]["identity"]["identity_id"]][row["record"]["arm"]] = row
    pairs = [value for value in by_identity.values() if {"imagewam", "geoeffect"}.issubset(value)]
    output = {"paired_identity_count": len(pairs), "metrics": {}}
    for key in (
        "e_visual_2d",
        "e_action_2d",
        "e_closure_2d",
        "e_visual_3d_l2_m",
        "e_action_3d_l2_m",
        "e_closure_3d_l2_m",
    ):
        deltas = []
        for pair in pairs:
            left = pair["imagewam"]["metrics"].get(key)
            right = pair["geoeffect"]["metrics"].get(key)
            if left is not None and right is not None:
                deltas.append(float(right) - float(left))
        output["metrics"][key] = {
            "valid_pairs": len(deltas),
            "geoeffect_minus_imagewam_mean": float(np.mean(deltas)) if deltas else None,
            "geoeffect_minus_imagewam_median": float(np.median(deltas)) if deltas else None,
            "geoeffect_lower_error_count": sum(delta < 0 for delta in deltas),
            "tie_count": sum(delta == 0 for delta in deltas),
        }
    return output


def _group_summary(rows: list[dict]) -> dict:
    return {
        "runs": len(rows),
        "valid_2d": sum(bool(row["metrics"]["effect_2d_valid"]) for row in rows),
        "valid_3d_teacher": sum(
            bool(row["metrics"]["effect_3d_teacher_valid"]) for row in rows
        ),
        "valid_3d_high_confidence": sum(
            bool(row["metrics"]["effect_3d_high_confidence_valid"]) for row in rows
        ),
        "nonzero_demo_effect_physical": sum(
            bool(row["metrics"]["demo_effect_3d_nonzero"]) for row in rows
        ),
        "nonzero_demo_effect_2d_observable": sum(
            bool(row["metrics"]["demo_effect_2d_nonzero"]) for row in rows
        ),
        "mean_e_visual_2d": _mean(rows, "e_visual_2d"),
        "mean_e_action_2d": _mean(rows, "e_action_2d"),
        "mean_e_closure_2d": _mean(rows, "e_closure_2d"),
        "mean_e_visual_3d_l2_m": _mean(rows, "e_visual_3d_l2_m"),
        "mean_e_action_3d_l2_m": _mean(rows, "e_action_3d_l2_m"),
        "mean_e_closure_3d_l2_m": _mean(rows, "e_closure_3d_l2_m"),
    }


def _goal_task08_outlier_audit(rows: list[dict], replay_root: Path) -> dict | None:
    candidates = []
    for row in rows:
        identity = row["record"]["identity"]
        if identity["base_suite"] != "libero_goal" or int(identity["base_task_index"]) != 8:
            continue
        translation = row["metrics"].get("g_visual_translation_m")
        if translation is None:
            continue
        candidates.append((float(np.linalg.norm(np.asarray(translation))), row))
    if not candidates:
        return None
    magnitude, row = max(candidates, key=lambda item: item[0])
    record = row["record"]
    identity = record["identity"]
    run_dir = replay_root / "runs" / record["arm"] / identity["identity_id"]
    mask_diagnostics = json.loads(
        (run_dir / "mask_diagnostics.json").read_text(encoding="utf-8")
    )
    return {
        "arm": record["arm"],
        "identity_id": identity["identity_id"],
        "phase": identity["phase"],
        "predicted_visual_translation_norm_m": magnitude,
        "predicted_visual_translation_m": row["metrics"]["g_visual_translation_m"],
        "executed_translation_m": row["metrics"]["g_exec_translation_m"],
        "demo_translation_m": row["metrics"]["g_demo_translation_m"],
        "teacher_valid": row["metrics"]["effect_3d_teacher_valid"],
        "teacher_confidence": row["metrics"]["effect_3d_teacher_confidence"],
        "high_confidence_gate_passed": row["metrics"]["effect_3d_high_confidence_valid"],
        "predicted_mask_valid": mask_diagnostics["predicted_valid"],
        "predicted_mask_confidence": mask_diagnostics["predicted_confidence"],
        "current_oracle_iou_by_view": mask_diagnostics["current_oracle_iou_by_view"],
        "teacher_metrics": row["metrics"]["visual_teacher_metrics"],
        "contact_sheet": str(
            replay_root
            / "contact_sheets"
            / f"{record['arm']}__{identity['identity_id']}.png"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-root",
        type=Path,
        default=ROOT / "artifacts/future_action_targeted_replay/v2_phase_balanced/smoke",
    )
    parser.add_argument("--three-d-confidence-min", type=float, default=0.50)
    parser.add_argument(
        "--allow-full-primary",
        action="store_true",
        help="Authorize exactly 640 arm-runs (320 identities x two paired models).",
    )
    args = parser.parse_args()
    index = json.loads((args.replay_root / "replay_index.json").read_text(encoding="utf-8"))
    records = index["records"]
    valid_count = len(records) == 640 if args.allow_full_primary else 32 <= len(records) <= 128
    if not valid_count:
        expected = "exactly 640 authorized full-primary arm-runs" if args.allow_full_primary else "a 32--128 arm-run phase smoke"
        raise RuntimeError(f"Expected {expected}, got {len(records)}.")

    output_rows = []
    for record in records:
        identity = record["identity"]
        run_dir = args.replay_root / "runs" / record["arm"] / identity["identity_id"]
        sam = np.load(run_dir / "sam3_masks.npz")
        oracle = np.load(run_dir / "oracle_masks.npz")
        geometry = np.load(run_dir / "geometry.npz")
        if "demo" not in oracle:
            raise RuntimeError(f"Phase replay is missing demo masks: {run_dir}.")
        views = len(np.asarray(geometry["view_valid"]))
        visual = visual_effect_from_masks(
            current_masks=np.asarray(oracle["current"], dtype=np.float32),
            endpoint_masks=np.asarray(sam["predicted"], dtype=np.float32),
            current_valid=np.ones(views, dtype=bool),
            endpoint_valid=np.asarray(sam["predicted_valid"], dtype=bool),
            current_confidence=np.ones(views, dtype=np.float32),
            endpoint_confidence=np.asarray(sam["predicted_confidence"], dtype=np.float32),
            intrinsics=np.asarray(geometry["intrinsics"]),
            world_to_camera=np.asarray(geometry["world_to_camera"]),
            image_sizes=np.asarray(geometry["image_sizes"]),
            view_valid=np.asarray(geometry["view_valid"], dtype=bool),
        )
        common = dict(
            current_masks=np.asarray(oracle["current"], dtype=np.float32),
            current_valid=np.ones(views, dtype=bool),
            current_confidence=np.ones(views, dtype=np.float32),
            intrinsics=np.asarray(geometry["intrinsics"]),
            world_to_camera=np.asarray(geometry["world_to_camera"]),
            image_sizes=np.asarray(geometry["image_sizes"]),
            view_valid=np.asarray(geometry["view_valid"], dtype=bool),
        )
        executed = visual_effect_from_masks(
            endpoint_masks=np.asarray(oracle["executed"], dtype=np.float32),
            endpoint_valid=np.ones(views, dtype=bool),
            endpoint_confidence=np.ones(views, dtype=np.float32),
            **common,
        )
        demo = visual_effect_from_masks(
            endpoint_masks=np.asarray(oracle["demo"], dtype=np.float32),
            endpoint_valid=np.ones(views, dtype=bool),
            endpoint_confidence=np.ones(views, dtype=np.float32),
            **common,
        )
        metrics = triplet_effect_metrics(
            visual=visual,
            executed=executed,
            demo=demo,
            object_translation_exec_m=np.asarray(record["object_translation_m"]),
            object_translation_demo_m=np.asarray(record["demo_object_translation_m"]),
            three_d_confidence_min=args.three_d_confidence_min,
        )
        predicted = np.asarray(Image.open(run_dir / "predicted_future.png").convert("RGB"))
        executed_image = np.asarray(Image.open(run_dir / "executed_endpoint.png").convert("RGB"))
        demo_image = np.asarray(Image.open(run_dir / "demo_future.png").convert("RGB"))
        metrics["predicted_vs_executed"] = image_fidelity_metrics(executed_image, predicted)
        metrics["predicted_vs_demo"] = image_fidelity_metrics(demo_image, predicted)
        metrics["visual_teacher_metrics"] = visual.metrics
        safe_metrics = _json_safe(metrics)
        (run_dir / "metrics.json").write_text(
            json.dumps(safe_metrics, indent=2) + "\n", encoding="utf-8"
        )
        row = {"record": record, "metrics": safe_metrics}
        output_rows.append(row)
        _contact_sheet(
            run_dir,
            record,
            safe_metrics,
            args.replay_root
            / "contact_sheets"
            / f"{record['arm']}__{identity['identity_id']}.png",
        )

    by_arm = {}
    for arm in sorted({row["record"]["arm"] for row in output_rows}):
        rows = [row for row in output_rows if row["record"]["arm"] == arm]
        by_arm[arm] = {
            **_group_summary(rows),
            "phase_distribution": dict(Counter(row["record"]["identity"]["phase"] for row in rows)),
            "four_quadrants": _quadrants(rows),
        }
    by_phase = {}
    for phase in sorted({row["record"]["identity"]["phase"] for row in output_rows}):
        rows = [row for row in output_rows if row["record"]["identity"]["phase"] == phase]
        by_phase[phase] = _group_summary(rows)
    summary = {
        "schema_version": "future_action_phase_balanced_smoke_metrics_v2",
        "run_count": len(output_rows),
        "identity_count": len({row["record"]["identity"]["identity_id"] for row in output_rows}),
        "task_count": len({row["record"]["identity"]["base_task_name"] for row in output_rows}),
        "identity_phase_distribution": dict(
            Counter(
                row["record"]["identity"]["phase"]
                for row in output_rows
                if row["record"]["arm"] == "imagewam"
            )
        ),
        "arm_run_phase_distribution": dict(Counter(row["record"]["identity"]["phase"] for row in output_rows)),
        "nonzero_demo_effect_physical_count": sum(
            bool(row["metrics"]["demo_effect_3d_nonzero"]) for row in output_rows
        ),
        "nonzero_demo_effect_2d_observable_count": sum(
            bool(row["metrics"]["demo_effect_2d_nonzero"]) for row in output_rows
        ),
        "valid_2d_count": sum(bool(row["metrics"]["effect_2d_valid"]) for row in output_rows),
        "valid_3d_teacher_count": sum(
            bool(row["metrics"]["effect_3d_teacher_valid"]) for row in output_rows
        ),
        "valid_3d_high_confidence_count": sum(
            bool(row["metrics"]["effect_3d_high_confidence_valid"]) for row in output_rows
        ),
        "contact_sheet_count": len(output_rows),
        "by_arm": by_arm,
        "by_phase": by_phase,
        "paired_preliminary_trend": _paired_trend(output_rows),
        "goal_task08_predicted_visual_3d_outlier_audit": _goal_task08_outlier_audit(
            output_rows, args.replay_root
        ),
        "rows": output_rows,
    }
    (args.replay_root / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
