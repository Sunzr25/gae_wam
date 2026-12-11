#!/usr/bin/env python3
"""Audit and visualize the six informative V5 LIBERO episodes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np


MODES = ("baseline", "off", "routed")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_one(pattern: str, *, root: Path, label: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one {label}, found {len(matches)}: {pattern}")
    return matches[0].resolve()


def _trial_trace(result: Mapping[str, Any], key: str, trial: int) -> list[dict[str, Any]]:
    values = result.get(key, [])
    if not isinstance(values, list):
        return []
    for value in values:
        if int(value.get("trial", -1)) == int(trial):
            records = value.get("records", [])
            return list(records) if isinstance(records, list) else []
    return []


def _first_action_metrics(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> dict[str, float | None]:
    if not left or not right:
        return {
            "l2": None,
            "relative_l2": None,
            "motion_relative_l2": None,
            "executed_prefix_relative_l2": None,
            "executed_prefix_motion_relative_l2": None,
            "first_action_relative_l2": None,
            "gripper_abs": None,
        }
    a = np.asarray(left[0].get("action_chunk", []), dtype=np.float64)
    b = np.asarray(right[0].get("action_chunk", []), dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.size == 0:
        return {
            "l2": None,
            "relative_l2": None,
            "motion_relative_l2": None,
            "executed_prefix_relative_l2": None,
            "executed_prefix_motion_relative_l2": None,
            "first_action_relative_l2": None,
            "gripper_abs": None,
        }
    delta = a - b
    l2 = float(np.linalg.norm(delta))
    executed = min(12, len(a))
    executed_delta = delta[:executed]
    first_delta = delta[0]
    return {
        "l2": l2,
        "relative_l2": float(l2 / max(np.linalg.norm(a), 1.0e-8)),
        "motion_relative_l2": float(
            np.linalg.norm(delta[:, :-1]) / max(np.linalg.norm(a[:, :-1]), 1.0e-8)
        ),
        "executed_prefix_relative_l2": float(
            np.linalg.norm(executed_delta)
            / max(np.linalg.norm(a[:executed]), 1.0e-8)
        ),
        "executed_prefix_motion_relative_l2": float(
            np.linalg.norm(executed_delta[:, :-1])
            / max(np.linalg.norm(a[:executed, :-1]), 1.0e-8)
        ),
        "first_action_relative_l2": float(
            np.linalg.norm(first_delta) / max(np.linalg.norm(a[0]), 1.0e-8)
        ),
        "gripper_abs": float(np.mean(np.abs(delta[:, -1]))),
    }


def _first_routed_intervention_metrics(
    off: list[dict[str, Any]],
    routed: list[dict[str, Any]],
    target_trace: list[dict[str, Any]],
) -> dict[str, float | int | None]:
    """Compare actions at the first nonzero route while observations still match."""

    off_by_replan = {int(item.get("replan_index", -1)): item for item in off}
    routed_by_replan = {int(item.get("replan_index", -1)): item for item in routed}
    empty: dict[str, float | int | None] = {
        "replan_index": None,
        "environment_step": None,
        "gain": None,
        "executed_prefix_motion_relative_l2": None,
        "first_action_motion_relative_l2": None,
    }
    for target in target_trace:
        gain = float(
            target.get("diagnostics", {}).get("target_reliability_gain_mean", 0.0)
        )
        if gain <= 1.0e-6:
            continue
        replan = int(target.get("replan_index", -1))
        if replan not in off_by_replan or replan not in routed_by_replan:
            continue
        a = np.asarray(off_by_replan[replan].get("action_chunk", []), dtype=np.float64)
        b = np.asarray(routed_by_replan[replan].get("action_chunk", []), dtype=np.float64)
        if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.size == 0:
            continue
        executed = min(12, len(a))
        motion_a = a[:executed, :-1]
        motion_b = b[:executed, :-1]
        first_a = a[0, :-1]
        first_b = b[0, :-1]
        return {
            "replan_index": replan,
            "environment_step": int(target.get("environment_step", replan)),
            "gain": gain,
            "executed_prefix_motion_relative_l2": float(
                np.linalg.norm(motion_a - motion_b)
                / max(np.linalg.norm(motion_a), 1.0e-8)
            ),
            "first_action_motion_relative_l2": float(
                np.linalg.norm(first_a - first_b)
                / max(np.linalg.norm(first_a), 1.0e-8)
            ),
        }
    return empty


def _mean_pairwise_distance(points: Any) -> float | None:
    value = np.asarray(points, dtype=np.float64)
    if value.ndim != 2 or value.shape[-1] != 3 or len(value) < 2:
        return None
    distances = np.linalg.norm(value[:, None, :] - value[None, :, :], axis=-1)
    upper = distances[np.triu_indices(len(value), k=1)]
    return float(upper.mean()) if upper.size else None


def _in_frame_fraction(record: Mapping[str, Any], reference_key: str) -> float | None:
    points = np.asarray(record.get(reference_key, []), dtype=np.float64)
    intrinsics = np.asarray(record.get("camera_intrinsics_cv", []), dtype=np.float64)
    extrinsics = np.asarray(record.get("world_to_camera_cv", []), dtype=np.float64)
    sizes = np.asarray(record.get("camera_image_size", []), dtype=np.float64)
    valid_views = np.asarray(record.get("view_valid", []), dtype=bool)
    if (
        points.ndim != 2
        or points.shape[-1] != 3
        or intrinsics.ndim != 3
        or extrinsics.ndim != 3
        or sizes.shape != (len(intrinsics), 2)
    ):
        return None
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=-1)
    inside = 0
    total = 0
    for view, (matrix, pose, size) in enumerate(zip(intrinsics, extrinsics, sizes)):
        if view >= len(valid_views) or not bool(valid_views[view]):
            continue
        camera = (pose @ homogeneous.T).T
        projection = (matrix @ camera[:, :3].T).T
        z = camera[:, 2]
        uv = projection[:, :2] / np.maximum(projection[:, 2:3], 1.0e-8)
        height, width = size
        keep = (
            np.isfinite(uv).all(axis=-1)
            & (z > 1.0e-5)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
        )
        inside += int(keep.sum())
        total += len(points)
    return None if total == 0 else inside / total


def _trace_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "target_reliability_score_mean",
        "target_reliability_gain_mean",
        "target_reliability_suppressed_fraction",
        "current_triangulation_valid_fraction",
        "triangulation_fallback_fraction",
        "temporal_drift_m_mean",
        "reprojection_error_mean",
        "future_displacement_m_mean",
        "future_visibility_mean",
        "future_uncertainty_mean",
        "target_kv_rms_after_reliability_mean",
    )
    output: dict[str, Any] = {"replans": len(records)}
    for key in keys:
        values = [
            float(record["diagnostics"][key])
            for record in records
            if key in record.get("diagnostics", {})
        ]
        if values:
            output[key] = {
                "mean": float(np.mean(values)),
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
            }
    gains = np.asarray(
        [
            float(record["diagnostics"]["target_reliability_gain_mean"])
            for record in records
            if "target_reliability_gain_mean" in record.get("diagnostics", {})
        ],
        dtype=np.float64,
    )
    if gains.size:
        active = np.flatnonzero(gains > 1.0e-6)
        output["routing_active_fraction"] = float(np.mean(gains > 1.0e-6))
        output["routing_full_gain_fraction"] = float(np.mean(gains >= 1.0 - 1.0e-6))
        output["routing_first_five_gain_mean"] = float(np.mean(gains[:5]))
        output["routing_last_five_gain_mean"] = float(np.mean(gains[-5:]))
        output["routing_last_active_replan"] = None if not active.size else int(active[-1])
    for reference_key in ("current_reference", "future_reference"):
        spreads = [
            value
            for value in (_mean_pairwise_distance(record.get(reference_key)) for record in records)
            if value is not None
        ]
        supports = [
            value
            for value in (_in_frame_fraction(record, reference_key) for record in records)
            if value is not None
        ]
        if spreads:
            output[f"{reference_key}_pairwise_spread_m"] = {
                "mean": float(np.mean(spreads)),
                "p50": float(np.percentile(spreads, 50)),
                "p95": float(np.percentile(spreads, 95)),
            }
            output[f"{reference_key}_collapsed_le_1mm_fraction"] = float(
                np.mean(np.asarray(spreads) <= 0.001)
            )
        if supports:
            output[f"{reference_key}_in_frame_fraction_mean"] = float(np.mean(supports))
        centroids = []
        for record in records:
            points = np.asarray(record.get(reference_key, []), dtype=np.float64)
            if points.ndim == 2 and points.shape[-1] == 3 and len(points):
                centroids.append(points.mean(axis=0))
        if len(centroids) >= 2:
            jumps = np.linalg.norm(np.diff(np.stack(centroids), axis=0), axis=-1)
            output[f"{reference_key}_centroid_jump_m"] = {
                "mean": float(np.mean(jumps)),
                "p95": float(np.percentile(jumps, 95)),
                "max": float(np.max(jumps)),
            }
    return output


def _expected_outcomes(relation: str) -> dict[str, bool]:
    table = {
        "target3d_rescue": {"baseline": True, "off": False, "routed": True},
        "target3d_harm": {"baseline": True, "off": True, "routed": False},
        "v5_common_failure": {"baseline": True, "off": False, "routed": False},
    }
    if relation not in table:
        raise ValueError(f"Unknown observed_relation: {relation}")
    return table[relation]


def _write_projection_video(frames: list[Path], output: Path) -> Path | None:
    if not frames:
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(output, fps=4) as writer:
        for frame in frames:
            writer.append_data(imageio.imread(frame))
    return output.resolve()


def _plot_episode(
    episode: Mapping[str, Any], output: Path, *, title: str
) -> None:
    routed = episode["modes"]["routed"]
    target_trace = routed["target_trace"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.4), constrained_layout=True)
    steps = [int(item.get("environment_step", index)) for index, item in enumerate(target_trace)]
    metric_specs = (
        ("target_reliability_score_mean", "Reliability score"),
        ("target_reliability_gain_mean", "Applied gain"),
        ("current_triangulation_valid_fraction", "Triangulation valid"),
        ("temporal_drift_m_mean", "Temporal drift (m)"),
    )
    for key, label in metric_specs:
        values = [float(item.get("diagnostics", {}).get(key, np.nan)) for item in target_trace]
        axes[0, 0].plot(steps, values, marker="o", ms=2.5, lw=1.4, label=label)
    axes[0, 0].set_title("Target3D reliability and geometry")
    axes[0, 0].set_xlabel("environment step")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)

    for mode, color in zip(MODES, ("#333333", "#e68600", "#2676b8")):
        trace = episode["modes"][mode]["action_trace"]
        x = [int(item.get("environment_step", index)) for index, item in enumerate(trace)]
        translation = []
        gripper = []
        for item in trace:
            actions = np.asarray(item.get("action_chunk", []), dtype=np.float64)
            if actions.ndim != 2 or actions.shape[-1] < 2:
                translation.append(np.nan)
                gripper.append(np.nan)
            else:
                translation.append(float(np.linalg.norm(actions[0, :3])))
                gripper.append(float(actions[0, -1]))
        axes[0, 1].plot(x, translation, marker="o", ms=2.5, lw=1.4, color=color, label=mode)
        axes[1, 0].plot(x, gripper, marker="o", ms=2.5, lw=1.4, color=color, label=mode)
    axes[0, 1].set_title("First-action translation magnitude")
    axes[1, 0].set_title("First-action gripper command")
    for axis in (axes[0, 1], axes[1, 0]):
        axis.set_xlabel("environment step")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)

    summary = routed["target_trace_summary"]
    rows = [
        f"relation: {episode['observed_relation']}",
        "outcomes: " + ", ".join(
            f"{mode}={'success' if episode['modes'][mode]['success'] else 'failure'}"
            for mode in MODES
        ),
        f"replans: {summary.get('replans', 0)}",
        f"off→routed first active executed-motion relative L2: {episode['routed_intervention'].get('executed_prefix_motion_relative_l2')}",
        f"current ref spread (m): {summary.get('current_reference_pairwise_spread_m', {}).get('mean')}",
        f"current in-frame fraction: {summary.get('current_reference_in_frame_fraction_mean')}",
        f"routing active fraction: {summary.get('routing_active_fraction')}",
        f"current refs collapsed <=1mm: {summary.get('current_reference_collapsed_le_1mm_fraction')}",
    ]
    axes[1, 1].axis("off")
    axes[1, 1].text(0.0, 1.0, "\n".join(rows), va="top", family="monospace", fontsize=10)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    manifest = _load_json(args.manifest.resolve())
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    all_protocol_valid = True
    for spec in manifest:
        suite = str(spec["task_suite"])
        task_id = int(spec["task_id"])
        trial = int(spec["trial"])
        relation = str(spec["observed_relation"])
        modes: dict[str, Any] = {}
        fingerprints = []
        for mode in MODES:
            run_id = f"{args.diag_id}-{mode}-trial{trial}"
            result_path = _find_one(
                f"*/{run_id}/{suite}/*task{task_id}_results.json",
                root=root,
                label=f"{mode} result for {suite},{task_id},trial{trial}",
            )
            result = _load_json(result_path)
            expected_trials = list(range(13, trial + 1))
            trial_ids = [int(value) for value in result.get("trial_ids", [])]
            if trial_ids != expected_trials:
                raise ValueError(
                    f"Unexpected trial ids: {result_path}; expected {expected_trials}, "
                    f"got {trial_ids}"
                )
            success = trial in {int(value) for value in result.get("success_episodes", [])}
            fingerprint_index = trial_ids.index(trial)
            fingerprints.append(
                str(result["initial_state_fingerprints"][fingerprint_index])
            )
            result_dir = result_path.parent.parent
            videos = sorted(
                (result_dir / suite / "videos").glob(
                    f"*episode=task{task_id}_trial{trial}*.mp4"
                )
            )
            action_trace = _trial_trace(result, "episode_action_traces", trial)
            target_trace = _trial_trace(result, "episode_target3d_traces", trial)
            modes[mode] = {
                "success": bool(success),
                "result_path": str(result_path),
                "rollout_videos": [str(value.resolve()) for value in videos],
                "action_trace": action_trace,
                "target_trace": target_trace,
                "target_trace_summary": _trace_summary(target_trace),
            }
        expected = _expected_outcomes(relation)
        outcome_match = all(modes[mode]["success"] == expected[mode] for mode in MODES)
        fingerprint_match = len(set(fingerprints)) == 1
        all_protocol_valid &= outcome_match and fingerprint_match
        episode_key = f"{suite}_task{task_id}_trial{trial}"
        projection_frames = sorted(
            Path(value["projection_frame"])
            for value in modes["routed"]["target_trace"]
            if value.get("projection_frame") and Path(value["projection_frame"]).is_file()
        )
        projection_video = _write_projection_video(
            projection_frames, report_dir / episode_key / "target3d_projection_trace.mp4"
        )
        episode = {
            "episode_key": episode_key,
            "task_suite": suite,
            "task_id": task_id,
            "trial": trial,
            "observed_relation": relation,
            "fingerprints_match": fingerprint_match,
            "outcomes_match_reference_run": outcome_match,
            "initial_state_fingerprint": fingerprints[0],
            "modes": modes,
            "action_comparisons": {
                "baseline_vs_off": _first_action_metrics(
                    modes["baseline"]["action_trace"], modes["off"]["action_trace"]
                ),
                "off_vs_routed": _first_action_metrics(
                    modes["off"]["action_trace"], modes["routed"]["action_trace"]
                ),
                "baseline_vs_routed": _first_action_metrics(
                    modes["baseline"]["action_trace"], modes["routed"]["action_trace"]
                ),
            },
            "routed_intervention": _first_routed_intervention_metrics(
                modes["off"]["action_trace"],
                modes["routed"]["action_trace"],
                modes["routed"]["target_trace"],
            ),
            "projection_frames": [str(value) for value in projection_frames],
            "projection_video": None if projection_video is None else str(projection_video),
        }
        plot_path = report_dir / episode_key / "diagnostic.png"
        _plot_episode(episode, plot_path, title=episode_key)
        episode["diagnostic_plot"] = str(plot_path.resolve())
        episodes.append(episode)
    return {
        "status": "PASS" if all_protocol_valid else "OUTCOME_DRIFT",
        "diag_id": args.diag_id,
        "manifest": str(args.manifest.resolve()),
        "protocol": {
            "episodes": len(episodes),
            "modes": list(MODES),
            "rollouts": len(episodes) * len(MODES),
            "rng_history": "per-task sequential replay from trial 13",
            "fingerprints_match": all(item["fingerprints_match"] for item in episodes),
            "reference_outcomes_reproduced": all(
                item["outcomes_match_reference_run"] for item in episodes
            ),
        },
        "episodes": episodes,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Target3D V5 discordant-episode diagnosis",
        "",
        f"Status: **{report['status']}**",
        "",
        "| Episode | Relation | Baseline | V5 off | V5 routed | Baseline→off initial motion Δ | Off→routed first-active motion Δ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for episode in report["episodes"]:
        outcomes = ["✓" if episode["modes"][mode]["success"] else "✗" for mode in MODES]
        base_off = episode["action_comparisons"]["baseline_vs_off"][
            "executed_prefix_motion_relative_l2"
        ]
        off_routed = episode["routed_intervention"][
            "executed_prefix_motion_relative_l2"
        ]
        base_off_text = "n/a" if base_off is None else f"{100.0 * base_off:.2f}%"
        off_routed_text = "n/a" if off_routed is None else f"{100.0 * off_routed:.2f}%"
        lines.append(
            f"| `{episode['episode_key']}` | {episode['observed_relation']} | "
            f"{outcomes[0]} | {outcomes[1]} | {outcomes[2]} | {base_off_text} | "
            f"{off_routed_text} |"
        )
    lines.extend(
        [
            "",
            "## Routed Target3D geometry",
            "",
            "| Episode | Active replans | Triangulation valid | Current spread | Current refs collapsed ≤1 mm | Centroid jump P95 | Future displacement |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for episode in report["episodes"]:
        summary = episode["modes"]["routed"]["target_trace_summary"]
        active = summary.get("routing_active_fraction")
        tri = summary.get("current_triangulation_valid_fraction", {}).get("mean")
        spread = summary.get("current_reference_pairwise_spread_m", {}).get("mean")
        collapsed = summary.get("current_reference_collapsed_le_1mm_fraction")
        jump = summary.get("current_reference_centroid_jump_m", {}).get("p95")
        future_displacement = summary.get("future_displacement_m_mean", {}).get("mean")
        pct = lambda value: "n/a" if value is None else f"{100.0 * value:.1f}%"
        mm = lambda value: "n/a" if value is None else f"{1000.0 * value:.2f} mm"
        lines.append(
            f"| `{episode['episode_key']}` | {pct(active)} | {pct(tri)} | "
            f"{mm(spread)} | {pct(collapsed)} | {mm(jump)} | {mm(future_displacement)} |"
        )
    lines.extend(["", "## Artifacts", ""])
    for episode in report["episodes"]:
        lines.append(f"### {episode['episode_key']}")
        lines.append("")
        lines.append(f"- Diagnostic plot: `{episode['diagnostic_plot']}`")
        lines.append(f"- Target3D projection video: `{episode['projection_video']}`")
        for mode in MODES:
            videos = episode["modes"][mode]["rollout_videos"]
            lines.append(f"- {mode} rollout: `{videos[0] if videos else 'missing'}`")
        lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--diag-id", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = analyze(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(report) + "\n", encoding="utf-8")
    print(json.dumps(report["protocol"], indent=2))
    print(f"JSON: {args.output_json.resolve()}")
    print(f"Markdown: {args.output_md.resolve()}")
    if report["status"] != "PASS":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
