#!/usr/bin/env python3
"""Visualize non-Fast GeoEffect V3 against V1 and matched ImageWAM."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter


ROOT = Path("/data/user/gae_wam/ImageWAM")
DEFAULT_LOGS = {
    "ImageWAM": ROOT
    / "runs/libero-imagewam-paper-repro-e10-seed42-r1/launcher.log",
    "GeoEffect V1": ROOT
    / "runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/logs/train.log",
    "V3 prefix": ROOT
    / "runs/libero-geoeffect-v3-shared-prefix-e10-seed42-r1/logs/train.log",
    "GeoEffect V3": ROOT
    / "runs/libero-geoeffect-v3-staged-v1teacher-e10-lw0p02-seed42-r1/logs/train.log",
}
DEFAULT_OUTPUT = Path(
    "/data/user/mask3dimagewam/maskimagewam/artifacts/figures/"
    "libero_geoeffect_v3_nonfast_comparison"
)

TRAIN_START_RE = re.compile(r"epoch=(\d+)\s+step=(\d+)/(\d+)")
METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_./-]*)="
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)

COLORS = {
    "ImageWAM": "#64748B",
    "GeoEffect V1": "#2563EB",
    "GeoEffect V3": "#E76F51",
}
STAGE1_END = 6_944
RAMP_END = 13_888
TOTAL_STEPS = 34_720


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--smooth-span",
        type=int,
        default=51,
        help="EWMA span in logged points (logs are normally emitted every 10 steps).",
    )
    parser.add_argument("--final-window", type=int, default=1_000)
    return parser.parse_args()


def parse_training_log(path: Path) -> pd.DataFrame:
    records: list[dict[str, float | int]] = []
    block: list[str] | None = None
    step = max_steps = epoch = None

    def flush() -> None:
        nonlocal block, step, max_steps, epoch
        if block is None or step is None or max_steps is None or epoch is None:
            block = None
            return
        compact = "".join("".join(block).split())
        record: dict[str, float | int] = {
            "epoch": int(epoch),
            "step": int(step),
            "max_steps": int(max_steps),
        }
        for key, raw in METRIC_RE.findall(compact):
            if key not in {"epoch", "step"}:
                record[key] = float(raw)
        records.append(record)
        block = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = TRAIN_START_RE.search(line)
            if match:
                flush()
                epoch, step, max_steps = (int(value) for value in match.groups())
                block = [line[line.index("epoch=") :]]
            elif block is not None:
                if "rank-wise" in line:
                    flush()
                else:
                    block.append(line)
    flush()
    if not records:
        raise RuntimeError(f"No training records found in {path}")
    return (
        pd.DataFrame.from_records(records)
        .sort_values("step")
        .drop_duplicates("step", keep="last")
        .reset_index(drop=True)
    )


def stitch_v3(prefix: pd.DataFrame, continuation: pd.DataFrame) -> pd.DataFrame:
    return (
        pd.concat([prefix, continuation], ignore_index=True, sort=False)
        .sort_values("step")
        .drop_duplicates("step", keep="last")
        .reset_index(drop=True)
    )


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": 700,
            "axes.labelcolor": "#334155",
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
            "text.color": "#172033",
            "axes.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "legend.fontsize": 8.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_v3_stages(ax: plt.Axes, show_labels: bool = False) -> None:
    ax.axvspan(0, STAGE1_END, color="#94A3B8", alpha=0.055, linewidth=0)
    ax.axvspan(STAGE1_END, RAMP_END, color="#F59E0B", alpha=0.055, linewidth=0)
    ax.axvspan(RAMP_END, TOTAL_STEPS, color="#2563EB", alpha=0.028, linewidth=0)
    for boundary in (STAGE1_END, RAMP_END):
        ax.axvline(boundary, color="#475569", linewidth=0.85, alpha=0.52, linestyle=(0, (3, 3)))
    if show_labels:
        transform = ax.get_xaxis_transform()
        label_box = {"facecolor": "#F8FAFC", "edgecolor": "none", "alpha": 0.76, "pad": 1.5}
        ax.text(STAGE1_END / 2, 0.94, "V3: Geo OFF", transform=transform, ha="center", fontsize=8.0, color="#64748B", bbox=label_box)
        ax.text((STAGE1_END + RAMP_END) / 2, 0.94, "V3: ramp", transform=transform, ha="center", fontsize=8.0, color="#B45309", bbox=label_box)
        ax.text((RAMP_END + TOTAL_STEPS) / 2, 0.94, "V3: full", transform=transform, ha="center", fontsize=8.0, color="#1D4ED8", bbox=label_box)


def style_axis(ax: plt.Axes, show_stage_labels: bool = False) -> None:
    ax.set_facecolor("#F8FAFC")
    ax.grid(axis="y", color="#CBD5E1", alpha=0.52, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, TOTAL_STEPS)
    ax.set_xlabel("Optimizer step")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    add_v3_stages(ax, show_stage_labels)


def smooth(frame: pd.DataFrame, metric: str, span: int) -> pd.DataFrame:
    if metric not in frame:
        return pd.DataFrame(columns=["step", metric])
    valid = frame[["step", metric]].dropna().copy()
    if valid.empty:
        return valid
    valid[metric] = valid[metric].ewm(span=span, adjust=False).mean()
    return valid


def plot_metric(
    ax: plt.Axes,
    frames: dict[str, pd.DataFrame],
    metric: str,
    span: int,
    names: tuple[str, ...],
    *,
    ylabel: str,
    title: str,
    legend: bool = False,
    show_stage_labels: bool = False,
) -> None:
    for name in names:
        frame = frames[name]
        valid = frame[["step", metric]].dropna() if metric in frame else pd.DataFrame()
        if valid.empty:
            continue
        ax.plot(valid["step"], valid[metric], color=COLORS[name], alpha=0.045, linewidth=0.45)
        curve = smooth(frame, metric, span)
        ax.plot(curve["step"], curve[metric], color=COLORS[name], linewidth=2.15, label=name)
    style_axis(ax, show_stage_labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if legend:
        ax.legend(frameon=False, loc="upper right")


def exposure(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered = frame.sort_values("step").copy()
    delta_steps = ordered["step"].diff().fillna(ordered["step"]).clip(lower=0)
    weight = ordered.get("geometric_effect/loss_weight", pd.Series(0.0, index=ordered.index)).fillna(0.0)
    lr = ordered.get("lr", pd.Series(0.0, index=ordered.index)).fillna(0.0)
    nominal = (delta_steps * weight).cumsum().to_numpy()
    lr_weighted = (delta_steps * weight * lr).cumsum().to_numpy()
    return ordered["step"].to_numpy(), nominal, lr_weighted


def final_mean(frame: pd.DataFrame, metric: str, window: int) -> float | None:
    if metric not in frame:
        return None
    last_step = int(frame["step"].max())
    values = frame.loc[frame["step"] >= last_step - window, metric].dropna()
    return None if values.empty else float(values.mean())


def main() -> None:
    args = parse_args()
    missing = [str(path) for path in DEFAULT_LOGS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing logs: {missing}")

    baseline = parse_training_log(DEFAULT_LOGS["ImageWAM"])
    v1 = parse_training_log(DEFAULT_LOGS["GeoEffect V1"])
    prefix = parse_training_log(DEFAULT_LOGS["V3 prefix"])
    v3 = stitch_v3(prefix, parse_training_log(DEFAULT_LOGS["GeoEffect V3"]))
    frames = {"ImageWAM": baseline, "GeoEffect V1": v1, "GeoEffect V3": v3}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    configure_style()
    fig, axes = plt.subplots(2, 4, figsize=(21, 10.3), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.91))
    fig.suptitle(
        "LIBERO training curves · non-Fast GeoEffect V3",
        x=0.025,
        y=0.987,
        ha="left",
        fontsize=19,
        fontweight=750,
    )
    fig.text(
        0.025,
        0.951,
        "Matched 10-epoch / 34,720-step budget · V1 teacher · EWMA ≈ "
        f"{args.smooth_span * 10:,} optimizer steps · faint lines are raw logs",
        ha="left",
        color="#64748B",
        fontsize=10.5,
    )


    for frame in frames.values():
        frame["main_objective"] = frame["loss_action"] + frame["loss_video"]

    plot_metric(
        axes[0, 0], frames, "main_objective", args.smooth_span,
        ("ImageWAM", "GeoEffect V1", "GeoEffect V3"),
        ylabel="Action + image loss", title="A. Fair main objective", legend=True,
        show_stage_labels=True,
    )
    plot_metric(
        axes[0, 1], frames, "loss_action", args.smooth_span,
        ("ImageWAM", "GeoEffect V1", "GeoEffect V3"),
        ylabel="Action loss", title="B. Action learning",
    )
    plot_metric(
        axes[0, 2], frames, "loss_video", args.smooth_span,
        ("ImageWAM", "GeoEffect V1", "GeoEffect V3"),
        ylabel="Image-edit loss", title="C. Image-edit learning",
    )
    plot_metric(
        axes[0, 3], frames, "grad_norm", args.smooth_span,
        ("ImageWAM", "GeoEffect V1", "GeoEffect V3"),
        ylabel="Gradient norm", title="D. Numerical stability",
    )

    effect_runs = ("GeoEffect V1", "GeoEffect V3")
    plot_metric(
        axes[1, 0], frames, "geometric_effect/loss/geometric_effect_total",
        args.smooth_span, effect_runs, ylabel="Raw auxiliary loss",
        title="E. GeoEffect objective", legend=True,
    )
    plot_metric(
        axes[1, 1], frames, "geometric_effect/loss/edit_teacher",
        args.smooth_span, effect_runs, ylabel="Edit→teacher error",
        title="F. Edit-effect grounding",
    )
    plot_metric(
        axes[1, 2], frames, "geometric_effect/loss/action_teacher",
        args.smooth_span, effect_runs, ylabel="Action→teacher error",
        title="G. Action-effect grounding",
    )

    ax = axes[1, 3]
    for name in effect_runs:
        for metric, linestyle, label_suffix in (
            ("geometric_effect/shuffled_action_error_gap", "-", "correct–shuffled gap"),
            ("geometric_effect/edit_action_abs_disagreement", (0, (4, 2)), "edit–action disagreement"),
        ):
            curve = smooth(frames[name], metric, args.smooth_span)
            if curve.empty:
                continue
            ax.plot(
                curve["step"], curve[metric], color=COLORS[name],
                linestyle=linestyle, linewidth=2.0,
                label=f"{name} · {label_suffix}",
            )
    style_axis(ax)
    ax.set_title("H. Action-conditioned effect structure")
    ax.set_ylabel("Error / margin")
    ax.legend(frameon=False, fontsize=7.4, loc="best")

    dashboard_png = args.output_dir / "v3_nonfast_training_dashboard.png"
    dashboard_pdf = args.output_dir / "v3_nonfast_training_dashboard.pdf"
    fig.savefig(dashboard_png, dpi=220)
    fig.savefig(dashboard_pdf)
    plt.close(fig)


    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.3), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.86))
    fig.suptitle(
        "V3 schedule and effective GeoEffect learning budget",
        x=0.025,
        y=0.985,
        ha="left",
        fontsize=18,
        fontweight=730,
    )
    fig.text(
        0.025,
        0.922,
        "V3 protects the early backbone, but also delays effect-head learning into cosine LR decay",
        ha="left",
        color="#64748B",
        fontsize=10.3,
    )

    ax = axes[0]
    for name in effect_runs:
        curve = smooth(frames[name], "geometric_effect/loss_weight", 5)
        ax.plot(curve["step"], curve["geometric_effect/loss_weight"], color=COLORS[name], linewidth=2.25, label=name)
    style_axis(ax, show_stage_labels=True)
    ax.set_title("A. GeoEffect loss weight")
    ax.set_ylabel("λgeo")
    ax.legend(frameon=False)

    ax = axes[1]
    for name in effect_runs:
        curve = smooth(frames[name], "lr", 5)
        ax.plot(curve["step"], curve["lr"], color=COLORS[name], linewidth=2.25, label=name)
    style_axis(ax)
    ax.set_title("B. Shared learning-rate schedule")
    ax.set_ylabel("Learning rate")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    exposure_values: dict[str, dict[str, float]] = {}
    for name in effect_runs:
        _, nominal, weighted = exposure(frames[name])
        exposure_values[name] = {
            "nominal": float(nominal[-1]),
            "lr_weighted": float(weighted[-1]),
        }
    v1_nominal = exposure_values["GeoEffect V1"]["nominal"]
    v1_weighted = exposure_values["GeoEffect V1"]["lr_weighted"]
    ratios = np.array(
        [
            [1.0, 1.0],
            [
                exposure_values["GeoEffect V3"]["nominal"] / v1_nominal,
                exposure_values["GeoEffect V3"]["lr_weighted"] / v1_weighted,
            ],
        ]
    )
    ax = axes[2]
    x = np.arange(2)
    width = 0.34
    for index, name in enumerate(effect_runs):
        bars = ax.bar(
            x + (index - 0.5) * width,
            ratios[index] * 100,
            width,
            color=COLORS[name],
            label=name,
            alpha=0.94,
        )
        ax.bar_label(bars, labels=[f"{value:.1f}%" for value in ratios[index] * 100], padding=3, fontsize=9)
    ax.set_facecolor("#F8FAFC")
    ax.grid(axis="y", color="#CBD5E1", alpha=0.52, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(x, ["Nominal exposure", "LR-weighted exposure"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Relative to V1")
    ax.set_title("C. Effective GeoEffect budget")
    ax.legend(frameon=False, loc="lower left")

    exposure_png = args.output_dir / "v3_nonfast_schedule_exposure.png"
    exposure_pdf = args.output_dir / "v3_nonfast_schedule_exposure.pdf"
    fig.savefig(exposure_png, dpi=220)
    fig.savefig(exposure_pdf)
    plt.close(fig)

    final_metrics = (
        "main_objective",
        "loss_action",
        "loss_video",
        "grad_norm",
        "geometric_effect/loss/geometric_effect_total",
        "geometric_effect/loss/edit_teacher",
        "geometric_effect/loss/action_teacher",
        "geometric_effect/shuffled_action_error_gap",
        "geometric_effect/edit_action_abs_disagreement",
    )
    summary: dict[str, object] = {
        "contract": {
            "steps": TOTAL_STEPS,
            "stage1_end": STAGE1_END,
            "ramp_end": RAMP_END,
            "teacher": "v1 (non-Fast)",
            "smooth_span_logged_points": args.smooth_span,
            "final_window_steps": args.final_window,
        },
        "logs": {name: str(path) for name, path in DEFAULT_LOGS.items()},
        "final_window": {
            name: {
                metric: final_mean(frame, metric, args.final_window)
                for metric in final_metrics
            }
            for name, frame in frames.items()
        },
        "exposure": exposure_values,
        "v3_relative_exposure_percent": {
            "nominal": float(ratios[1, 0] * 100),
            "lr_weighted": float(ratios[1, 1] * 100),
        },
    }
    (args.output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    rows = []
    for name, frame in frames.items():
        selected = [column for column in ["step", *final_metrics] if column in frame]
        exported = frame[selected].copy()
        exported.insert(0, "run", name)
        rows.append(exported)
    pd.concat(rows, ignore_index=True, sort=False).to_csv(
        args.output_dir / "training_metrics.csv", index=False
    )

    print(dashboard_png)
    print(exposure_png)
    print(json.dumps(summary["v3_relative_exposure_percent"], indent=2))


if __name__ == "__main__":
    main()
