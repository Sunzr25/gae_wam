#!/usr/bin/env python3
"""Plot an audited ImageWAM vs GeoEffect step-2500 comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


RUN_ROOT = Path(
    "/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_long/"
    "robotwin-geoeffect-threeway-s30000-seed42-r1"
)
DEFAULT_IMAGE_LOG = RUN_ROOT / "logs/train_imagewam.log"
DEFAULT_GEO_LOG = RUN_ROOT / "logs/train_geoeffect_imagewam.log"
DEFAULT_COMPARISON = (
    RUN_ROOT
    / "imagewam_vs_geoeffect_checkpoint2500_comparison_paired_seed_repair_v1_r1.json"
)
DEFAULT_OUTPUT = Path(
    "artifacts/figures/robotwin_geoeffect_step2500_comparison"
)

TRAIN_RE = re.compile(r"epoch=(\d+)\s+step=(\d+)/(\d+)")
TIME_RE = re.compile(r"(\d{2})/(\d{2}) \[(\d{2}):(\d{2}):(\d{2})\]")
METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_./-]*)="
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

COLORS = {
    "image": "#0072B2",
    "geo": "#D55E00",
    "green": "#009E73",
    "gold": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#64748B",
    "ink": "#172033",
    "grid": "#D8E0EA",
    "panel": "#F8FAFC",
}

TASKS = (
    "adjust_bottle",
    "beat_block_hammer",
    "handover_block",
    "open_microwave",
    "scan_object",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagewam-log", type=Path, default=DEFAULT_IMAGE_LOG)
    parser.add_argument("--geoeffect-log", type=Path, default=DEFAULT_GEO_LOG)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-step", type=int, default=2500)
    parser.add_argument("--smooth-span", type=int, default=20)
    return parser.parse_args()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_training_log(path: Path, checkpoint_step: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    records: list[dict[str, float | int]] = []
    block: list[str] | None = None
    epoch = step = max_steps = start_line = wall_time = None

    def flush() -> None:
        nonlocal block
        if block is None:
            return
        compact = re.sub(r"\s+", "", "".join(block))
        record: dict[str, float | int] = {
            "epoch": int(epoch),
            "step": int(step),
            "max_steps": int(max_steps),
            "_log_line": int(start_line),
            "_wall_time_seconds": float(wall_time),
        }
        for key, raw_value in METRIC_RE.findall(compact):
            if key not in {"epoch", "step"}:
                record[key] = float(raw_value)
        records.append(record)
        block = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = ANSI_RE.sub("", raw_line)
            match = TRAIN_RE.search(line)
            if match:
                flush()
                epoch, step, max_steps = (int(value) for value in match.groups())
                time_match = TIME_RE.search(line)
                if time_match is None:
                    raise RuntimeError(f"Missing rank-0 timestamp in {path}:{line_number}")
                month, day, hour, minute, second = (
                    int(value) for value in time_match.groups()
                )
                wall_time = datetime(
                    2000, month, day, hour, minute, second, tzinfo=timezone.utc
                ).timestamp()
                start_line = line_number
                block = [line[line.index("epoch=") :]]
                continue
            if block is not None:
                if "rank-wise" in line:
                    flush()
                else:
                    block.append(line)
    flush()

    raw = pd.DataFrame.from_records(records).sort_values(["step", "_log_line"])
    selected = raw.loc[raw["step"] <= checkpoint_step].copy()
    duplicate_rows = selected[selected.duplicated("step", keep=False)]
    duplicate_steps = sorted(int(value) for value in duplicate_rows["step"].unique())
    frame = (
        selected.drop_duplicates("step", keep="last")
        .sort_values("step")
        .reset_index(drop=True)
    )
    elapsed = frame["_wall_time_seconds"].diff()
    step_delta = frame["step"].diff()
    frame["wall_step_speed"] = step_delta / elapsed
    required = {"loss", "loss_action", "loss_video", "grad_norm", "lr", "speed"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Missing metrics in {path}: {missing}")
    expected_steps = np.arange(10, checkpoint_step + 1, 10)
    actual_steps = frame["step"].astype(int).to_numpy()
    if not np.array_equal(actual_steps, expected_steps):
        raise RuntimeError(
            f"Step grid is incomplete in {path}: expected {len(expected_steps)}, "
            f"found {len(actual_steps)}"
        )
    if not np.isfinite(frame[list(required)].to_numpy(dtype=float)).all():
        raise RuntimeError(f"Non-finite required metric in {path}")

    canonical = frame.drop(columns=["_log_line"]).to_csv(index=False).encode("utf-8")
    elapsed_seconds = float(
        frame["_wall_time_seconds"].iloc[-1]
        - frame["_wall_time_seconds"].iloc[0]
    )
    covered_steps = int(frame["step"].iloc[-1] - frame["step"].iloc[0])
    audit = {
        "source_log": str(path.resolve()),
        "source_size_bytes_at_read": path.stat().st_size,
        "all_metric_blocks_at_read": int(len(raw)),
        "blocks_through_checkpoint": int(len(selected)),
        "unique_steps_through_checkpoint": int(len(frame)),
        "first_step": int(actual_steps[0]),
        "last_step": int(actual_steps[-1]),
        "step_interval": 10,
        "duplicate_steps_through_checkpoint": duplicate_steps,
        "canonical_table_sha256": sha256_bytes(canonical),
        "finite_required_metrics": True,
        "wall_elapsed_hours_first_to_last_log": elapsed_seconds / 3600.0,
        "wall_effective_step_per_second": covered_steps / elapsed_seconds,
    }
    return frame, audit


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.3,
            "axes.titlesize": 12.5,
            "axes.titleweight": 700,
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#334155",
            "axes.linewidth": 0.8,
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
            "text.color": COLORS["ink"],
            "legend.fontsize": 8.8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def style_axis(ax: plt.Axes, checkpoint_step: int) -> None:
    ax.set_facecolor(COLORS["panel"])
    ax.grid(axis="y", color=COLORS["grid"], alpha=0.65, linewidth=0.7)
    ax.grid(axis="x", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, checkpoint_step)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
    ax.set_xlabel("Optimizer step")


def tail_mean(frame: pd.DataFrame, column: str, width: int = 500) -> float:
    cutoff = int(frame["step"].max()) - width
    return float(frame.loc[frame["step"] > cutoff, column].mean())


def draw_curve(
    ax: plt.Axes,
    frame: pd.DataFrame,
    column: str,
    *,
    label: str,
    color: str,
    span: int,
    raw: bool = True,
    suffix: str = "",
    precision: int = 4,
) -> None:
    valid = frame[["step", column]].dropna()
    x = valid["step"]
    y = valid[column]
    if raw:
        ax.plot(x, y, color=color, alpha=0.13, linewidth=0.55, rasterized=True)
    trend = y.ewm(span=span, adjust=False, min_periods=1).mean()
    ax.plot(
        x,
        trend,
        color=color,
        linewidth=2.15,
        solid_capstyle="round",
        label=f"{label}  {tail_mean(frame, column):.{precision}f}{suffix}",
    )


def add_warmup(ax: plt.Axes) -> None:
    ax.axvline(1500, color=COLORS["slate"], linestyle=(0, (4, 4)), linewidth=1.0, alpha=0.8)


def add_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    *,
    title_y: float = 0.975,
    subtitle_y: float = 0.937,
) -> None:
    fig.suptitle(title, x=0.055, y=title_y, ha="left", fontsize=18, fontweight=800)
    fig.text(0.055, subtitle_y, subtitle, ha="left", fontsize=10.3, color="#64748B")


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_training_overview(
    image: pd.DataFrame,
    geo: pd.DataFrame,
    *,
    span: int,
    checkpoint_step: int,
) -> plt.Figure:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2))
    fig.subplots_adjust(left=0.07, right=0.965, top=0.87, bottom=0.08, hspace=0.36, wspace=0.23)
    add_header(
        fig,
        "Matched 2.5k optimization: ImageWAM vs GeoEffect",
        "Same dataset, seed, global batch and 30k LR schedule · faint = raw 10-step windows · solid = EWMA · legend = last-500-step mean",
    )
    for ax in axes.flat:
        style_axis(ax, checkpoint_step)
        add_warmup(ax)

    ax = axes[0, 0]
    ax.set_title("A   Action-flow objective", loc="left")
    draw_curve(ax, image, "loss_action", label="ImageWAM", color=COLORS["image"], span=span)
    draw_curve(ax, geo, "loss_action", label="GeoEffect", color=COLORS["geo"], span=span)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Action loss (log scale)")
    ax.legend(title="tail mean", frameon=False)

    ax = axes[0, 1]
    ax.set_title("B   Image-editing objective", loc="left")
    draw_curve(ax, image, "loss_video", label="ImageWAM", color=COLORS["image"], span=span)
    draw_curve(ax, geo, "loss_video", label="GeoEffect", color=COLORS["geo"], span=span)
    ax.set_ylabel("Image-edit loss (code key: loss_video)")
    ax.legend(title="tail mean", frameon=False)

    ax = axes[1, 0]
    ax.set_title("C   Global gradient norm", loc="left")
    draw_curve(ax, image, "grad_norm", label="ImageWAM", color=COLORS["image"], span=span, precision=3)
    draw_curve(ax, geo, "grad_norm", label="GeoEffect", color=COLORS["geo"], span=span, precision=3)
    ax.axhline(1.0, color=COLORS["slate"], linewidth=1.0, linestyle=(0, (5, 4)), label="clip threshold = 1")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Gradient norm (log scale)")
    ax.legend(title="tail mean", frameon=False)

    ax = axes[1, 1]
    ax.set_title("D   End-to-end training throughput", loc="left")
    draw_curve(ax, image, "wall_step_speed", label="ImageWAM", color=COLORS["image"], span=span, precision=4, suffix=" step/s")
    draw_curve(ax, geo, "wall_step_speed", label="GeoEffect", color=COLORS["geo"], span=span, precision=4, suffix=" step/s")
    ax.set_ylabel("Wall-clock optimizer steps per second")
    ax.legend(title="tail mean", frameon=False)
    return fig


def plot_geoeffect_diagnostics(
    geo: pd.DataFrame,
    *,
    span: int,
    checkpoint_step: int,
) -> plt.Figure:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2))
    fig.subplots_adjust(left=0.07, right=0.965, top=0.87, bottom=0.08, hspace=0.43, wspace=0.28)
    add_header(
        fig,
        "What the GeoEffect branch learned by step 2,500",
        "Training-only 2D/3D effect supervision · no GeoEffect head is instantiated during policy deployment",
    )
    for ax in axes.flat:
        style_axis(ax, checkpoint_step)
        add_warmup(ax)

    ax = axes[0, 0]
    ax.set_title("A   Auxiliary objectives", loc="left")
    for column, label, color in (
        ("loss_mask", "Mask prediction", COLORS["image"]),
        ("geometric_effect/loss/geometric_effect_total", "GeoEffect raw", COLORS["geo"]),
        ("loss_geometric_effect", "GeoEffect weighted", COLORS["green"]),
    ):
        draw_curve(ax, geo, column, label=label, color=color, span=span, raw=True)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Loss (log scale)")
    ax.legend(title="tail mean", frameon=False)

    ax = axes[0, 1]
    ax.set_title("B   Effect-factorization terms", loc="left")
    for column, label, color in (
        ("geometric_effect/loss/action_teacher", "Action teacher", COLORS["image"]),
        ("geometric_effect/loss/edit_teacher", "Edit teacher", COLORS["gold"]),
        ("geometric_effect/loss/edit_action_agreement", "Edit↔action agreement", COLORS["geo"]),
        ("geometric_effect/loss/shuffled_action_ranking", "Shuffled ranking", COLORS["purple"]),
    ):
        draw_curve(ax, geo, column, label=label, color=color, span=span, raw=False)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Raw term value (log scale)")
    ax.legend(title="tail mean", frameon=False, ncol=2)

    ax = axes[1, 0]
    ax.set_title("C   Teacher coverage and confidence", loc="left")
    for column, label, color in (
        ("geometric_effect/teacher/overall_valid_fraction", "Overall valid", COLORS["image"]),
        ("geometric_effect/teacher/two_d_pair_valid_fraction", "2D pair valid", COLORS["green"]),
        ("geometric_effect/teacher/three_d_pair_valid_fraction", "3D pair valid", COLORS["geo"]),
        ("geometric_effect/teacher/three_d_pair_mean_confidence", "3D confidence", COLORS["purple"]),
    ):
        draw_curve(ax, geo, column, label=label, color=color, span=span, raw=False, precision=3)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Fraction / confidence")
    ax.legend(title="tail mean", frameon=False, ncol=2)

    ax = axes[1, 1]
    ax.set_title("D   Learned effect agreement", loc="left")
    for column, label, color in (
        ("geometric_effect/action_effect_abs_mean", "Action effect magnitude", COLORS["image"]),
        ("geometric_effect/edit_effect_abs_mean", "Edit effect magnitude", COLORS["green"]),
        ("geometric_effect/edit_action_abs_disagreement", "Edit↔action disagreement", COLORS["geo"]),
        ("geometric_effect/shuffled_action_error_gap", "Matched-vs-shuffled gap", COLORS["purple"]),
    ):
        draw_curve(ax, geo, column, label=label, color=color, span=span, raw=False, precision=3)
    ax.axhline(0, color=COLORS["slate"], linewidth=0.8)
    ax.set_ylabel("Absolute feature scale / ranking gap")
    ax.legend(title="tail mean", frameon=False, ncol=2)
    return fig


def _load_comparison(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "COMPLETE":
        raise RuntimeError(f"Comparison is not complete: {path}")
    closed = value["closed_loop"]
    if int(closed["matched_count"]) != 100:
        raise RuntimeError("Expected an exact 100-episode paired comparison")
    if closed.get("frozen_seed_manifest") is None:
        raise RuntimeError("Comparison is not bound to a frozen seed manifest")
    return value


def plot_checkpoint_outcomes(comparison: dict[str, Any]) -> plt.Figure:
    configure_style()
    closed = comparison["closed_loop"]
    endpoint = comparison["endpoint"]
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.25))
    fig.subplots_adjust(left=0.055, right=0.975, top=0.76, bottom=0.19, wspace=0.32)
    add_header(
        fig,
        "Step-2,500 directional gate: control benefit vs editing trade-off",
        "Five RoboTwin tasks × 20 exact frozen seeds per arm · GeoEffect heads disabled at deployment · endpoint uses 128 matched samples",
        title_y=0.975,
        subtitle_y=0.895,
    )

    task_rows = [closed["per_task"][task] for task in TASKS]
    labels = [task.replace("_", "\n") for task in TASKS]
    x = np.arange(len(TASKS))
    width = 0.36
    ax = axes[0]
    ax.set_facecolor(COLORS["panel"])
    ax.bar(x - width / 2, [r["imagewam_success_rate"] * 100 for r in task_rows], width, color=COLORS["image"], label="ImageWAM")
    ax.bar(x + width / 2, [r["geoeffect_success_rate"] * 100 for r in task_rows], width, color=COLORS["geo"], label="GeoEffect")
    ax.set_xticks(x, labels, fontsize=8.3)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("A   Closed-loop success", loc="left")
    ax.grid(axis="y", color=COLORS["grid"], alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    for index, row in enumerate(task_rows):
        delta = 100 * row["paired_success_delta"]
        ax.text(index, max(row["imagewam_success_rate"], row["geoeffect_success_rate"]) * 100 + 3, f"{delta:+.0f}", ha="center", fontsize=8.5, fontweight=700, color=COLORS["ink"])

    ax = axes[1]
    ax.set_facecolor(COLORS["panel"])
    wins = np.array([row["geoeffect_wins"] for row in task_rows])
    losses = -np.array([row["geoeffect_losses"] for row in task_rows])
    ax.barh(x, wins, color=COLORS["green"], label="GeoEffect win")
    ax.barh(x, losses, color=COLORS["geo"], label="GeoEffect loss")
    ax.axvline(0, color=COLORS["slate"], linewidth=0.9)
    ax.set_yticks(x, [task.replace("_", " ") for task in TASKS], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(-4.5, 4.5)
    ax.set_xlabel("Paired trajectories")
    ax.set_title("B   Discordant seed outcomes", loc="left")
    ax.grid(axis="x", color=COLORS["grid"], alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.text(
        0.02,
        -0.22,
        f"Overall: +{100 * closed['paired_success_delta']:.0f} pp  ·  wins/losses/ties = "
        f"{closed['geoeffect_wins']}/{closed['geoeffect_losses']}/{closed['ties']}  ·  "
        f"McNemar p = {closed['exact_mcnemar_p']:.3f}",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#475569",
    )

    ax = axes[2]
    ax.set_facecolor(COLORS["panel"])
    baseline = endpoint["metrics"]["imagewam"]
    candidate = endpoint["metrics"]["geoeffect_imagewam"]
    endpoint_metrics = (
        ("pred_cross_view_rgb_l1", "Cross-view RGB L1"),
        ("cross_view_residual_disagreement_l1", "Residual disagreement"),
        ("target_mask_region_rgb_mae", "Target-region MAE"),
        ("background_rgb_mae", "Background MAE"),
    )
    relative_improvements = []
    endpoint_labels = []
    for key, label in endpoint_metrics:
        base = float(baseline[key])
        cand = float(candidate[key])
        relative_improvements.append(100.0 * (base - cand) / max(abs(base), 1e-12))
        endpoint_labels.append(label)
    y = np.arange(len(endpoint_labels))
    colors = [COLORS["green"] if value >= 0 else COLORS["geo"] for value in relative_improvements]
    ax.barh(y, relative_improvements, color=colors)
    ax.axvline(0, color=COLORS["slate"], linewidth=0.9)
    ax.set_yticks(y, endpoint_labels, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel("Relative improvement (%) · positive is better")
    ax.set_title("C   Mask-free editing endpoint", loc="left")
    ax.grid(axis="x", color=COLORS["grid"], alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    for index, value in enumerate(relative_improvements):
        ax.text(value + (0.8 if value >= 0 else -0.8), index, f"{value:+.1f}%", va="center", ha="left" if value >= 0 else "right", fontsize=8.5, fontweight=700)
    ax.set_xlim(min(-65.0, min(relative_improvements) - 8.0), max(8.0, max(relative_improvements) + 5.0))
    ax.text(
        0.02,
        -0.22,
        f"PSNR Δ = {endpoint['geoeffect_minus_imagewam']['rgb_psnr']:+.2f} dB  ·  "
        f"SSIM Δ = {endpoint['geoeffect_minus_imagewam']['rgb_ssim']:+.4f}",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#475569",
    )
    return fig


def numeric_summary(image: pd.DataFrame, geo: pd.DataFrame, comparison: dict[str, Any]) -> dict[str, Any]:
    common = ("loss_action", "loss_video", "grad_norm", "grad_clip_window_fraction", "wall_step_speed", "lr")
    tail = {
        "imagewam": {key: tail_mean(image, key) for key in common},
        "geoeffect_imagewam": {key: tail_mean(geo, key) for key in common},
    }
    geo_only = (
        "loss_mask",
        "loss_geometric_effect",
        "geometric_effect/loss/geometric_effect_total",
        "geometric_effect/loss/action_teacher",
        "geometric_effect/loss/edit_teacher",
        "geometric_effect/loss/edit_action_agreement",
        "geometric_effect/loss/shuffled_action_ranking",
        "geometric_effect/teacher/overall_valid_fraction",
        "geometric_effect/teacher/two_d_pair_valid_fraction",
        "geometric_effect/teacher/three_d_pair_valid_fraction",
        "geometric_effect/teacher/three_d_pair_mean_confidence",
        "geometric_effect/shuffled_action_error_gap",
    )
    tail["geoeffect_auxiliary"] = {key: tail_mean(geo, key) for key in geo_only}
    return {
        "tail_definition": "mean over optimizer steps 2010..2500 (50 logged windows)",
        "tail_metrics": tail,
        "relative_training_speed": {
            "geoeffect_over_imagewam": tail["geoeffect_imagewam"]["wall_step_speed"] / tail["imagewam"]["wall_step_speed"],
            "geoeffect_slowdown_fraction": 1.0 - tail["geoeffect_imagewam"]["wall_step_speed"] / tail["imagewam"]["wall_step_speed"],
        },
        "closed_loop": comparison["closed_loop"],
        "endpoint": comparison["endpoint"],
    }


def main() -> int:
    args = parse_args()
    if args.checkpoint_step != 2500:
        raise ValueError("This registered comparison is fixed at step 2500")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image, image_audit = parse_training_log(args.imagewam_log, args.checkpoint_step)
    geo, geo_audit = parse_training_log(args.geoeffect_log, args.checkpoint_step)
    if not np.array_equal(image["step"].to_numpy(), geo["step"].to_numpy()):
        raise RuntimeError("ImageWAM and GeoEffect logged-step grids do not match")
    if not np.allclose(image["lr"].to_numpy(), geo["lr"].to_numpy(), rtol=0, atol=1e-12):
        raise RuntimeError("The two arms do not share the same LR trajectory")
    comparison = _load_comparison(args.comparison)

    image_export = image.drop(columns=["_log_line"]).add_prefix("gae_wam/")
    geo_export = geo.drop(columns=["_log_line"]).add_prefix("geoeffect_imagewam/")
    table = pd.concat([image_export, geo_export], axis=1)
    table.to_csv(args.output_dir / "training_metrics_step2500.csv", index=False)

    save_figure(
        plot_training_overview(image, geo, span=args.smooth_span, checkpoint_step=args.checkpoint_step),
        args.output_dir,
        "training_overview",
    )
    save_figure(
        plot_geoeffect_diagnostics(geo, span=args.smooth_span, checkpoint_step=args.checkpoint_step),
        args.output_dir,
        "geoeffect_diagnostics",
    )
    save_figure(
        plot_checkpoint_outcomes(comparison),
        args.output_dir,
        "checkpoint2500_outcomes",
    )

    summary = numeric_summary(image, geo, comparison)
    (args.output_dir / "numeric_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    audit = {
        "format": "robotwin_geoeffect_step2500_plot_audit_v1",
        "status": "PASS",
        "checkpoint_step": args.checkpoint_step,
        "smooth_span_logged_windows": args.smooth_span,
        "imagewam": image_audit,
        "geoeffect_imagewam": geo_audit,
        "matched_step_grid": True,
        "matched_lr_trajectory": True,
        "comparison": str(args.comparison.resolve()),
        "comparison_sha256": sha256_file(args.comparison),
        "paired_closed_loop_episodes": int(comparison["closed_loop"]["matched_count"]),
        "plot_semantics": {
            "raw_trace": "faint line",
            "trend": "exponentially weighted mean",
            "legend_statistic": "unweighted mean over the last 500 optimizer steps",
            "total_loss_cross_arm_comparison": "intentionally omitted because GeoEffect includes mask/effect losses",
        },
    }
    (args.output_dir / "plot_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": "PASS",
        "output_dir": str(args.output_dir.resolve()),
        "training_points_per_arm": len(image),
        "paired_closed_loop_episodes": comparison["closed_loop"]["matched_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
