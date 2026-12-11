#!/usr/bin/env python3
"""Plot and summarize the paper-matched LIBERO GeoEffect training run."""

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


DEFAULT_LOG = Path(
    "/data/user/gae_wam/ImageWAM/runs/"
    "libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/logs/train.log"
)
DEFAULT_OUTPUT = Path(
    "/data/user/mask3dimagewam/maskimagewam/artifacts/figures/"
    "libero_geoeffect_paper_matched_training"
)

TRAIN_START_RE = re.compile(r"epoch=(\d+)\s+step=(\d+)/(\d+)")
METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_./-]*)="
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)

COLORS = {
    "navy": "#264B73",
    "coral": "#E76F51",
    "teal": "#2A9D8F",
    "gold": "#E9A23B",
    "violet": "#7868C9",
    "sky": "#4A9FD8",
    "rose": "#CF5C7A",
    "slate": "#6B7280",
    "green": "#3B9C63",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--smooth-span", type=int, default=51)
    parser.add_argument("--window-points", type=int, default=100)
    return parser.parse_args()


def parse_training_log(log_path: Path) -> pd.DataFrame:
    records: list[dict[str, float | int]] = []
    block: list[str] | None = None
    epoch = step = max_steps = None

    def flush() -> None:
        nonlocal block, epoch, step, max_steps
        if block is None or epoch is None or step is None or max_steps is None:
            block = None
            return


        compact = "".join("".join(block).split())
        record: dict[str, float | int] = {
            "epoch": int(epoch),
            "step": int(step),
            "max_steps": int(max_steps),
        }
        for key, raw_value in METRIC_RE.findall(compact):
            if key not in {"epoch", "step"}:
                record[key] = float(raw_value)
        records.append(record)
        block = None

    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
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
        raise RuntimeError(f"No training records found in {log_path}")
    frame = (
        pd.DataFrame.from_records(records)
        .sort_values("step")
        .drop_duplicates("step", keep="last")
        .reset_index(drop=True)
    )
    required = {
        "loss",
        "loss_action",
        "loss_video",
        "loss_geometric_effect",
        "geometric_effect/loss/geometric_effect_total",
        "geometric_effect/teacher/overall_valid_fraction",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise RuntimeError(f"Missing required metrics: {missing}")
    return frame


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": 700,
            "axes.labelcolor": "#334155",
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
            "text.color": "#1E293B",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "legend.fontsize": 8.5,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def smooth(frame: pd.DataFrame, column: str, span: int) -> pd.Series:
    return frame[column].ewm(span=span, adjust=False, min_periods=1).mean()


def style_axis(ax: plt.Axes, max_step: int, epoch_starts: list[int]) -> None:
    ax.set_facecolor("#F8FAFC")
    ax.grid(axis="y", color="#CBD5E1", alpha=0.5, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    for start in epoch_starts[1:]:
        ax.axvline(start, color="#94A3B8", linewidth=0.6, alpha=0.22, zorder=0)
    ax.set_xlim(0, max_step)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    ax.set_xlabel("Optimizer step")


def plot_curve(
    ax: plt.Axes,
    frame: pd.DataFrame,
    column: str,
    label: str,
    color: str,
    span: int,
    *,
    raw: bool = True,
) -> None:
    valid = frame[["step", column]].dropna()
    if raw:
        ax.plot(valid["step"], valid[column], color=color, alpha=0.10, linewidth=0.65)
    ax.plot(
        valid["step"],
        valid[column].ewm(span=span, adjust=False).mean(),
        color=color,
        linewidth=2.0,
        label=label,
    )


def first_last_summary(
    frame: pd.DataFrame, columns: list[str], window_points: int
) -> dict[str, dict[str, float]]:
    first = frame.head(window_points)
    last = frame.tail(window_points)
    result: dict[str, dict[str, float]] = {}
    for column in columns:
        first_mean = float(first[column].mean())
        last_mean = float(last[column].mean())
        result[column] = {
            "first_mean": first_mean,
            "last_mean": last_mean,
            "relative_change": float((last_mean - first_mean) / first_mean),
            "last_std": float(last[column].std()),
        }
    return result


def main() -> None:
    args = parse_args()
    frame = parse_training_log(args.log)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame["derived/action_share"] = frame["loss_action"] / frame["loss"]
    frame["derived/video_share"] = frame["loss_video"] / frame["loss"]
    frame["derived/effect_share"] = frame["loss_geometric_effect"] / frame["loss"]
    frame["derived/clip_rate_100"] = frame["grad_clip"].rolling(100, min_periods=1).mean()

    max_step = int(frame["max_steps"].max())
    epoch_starts = (
        frame.loc[frame["epoch"].ne(frame["epoch"].shift()), "step"].astype(int).tolist()
    )

    configure_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.4), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.925))
    fig.suptitle(
        "LIBERO GeoEffect · paper-matched training diagnostics",
        x=0.025,
        y=0.988,
        ha="left",
        fontsize=19,
        fontweight=750,
        color="#172033",
    )
    fig.text(
        0.025,
        0.952,
        "10 epochs · 34,720 optimizer steps · EWMA span = 510 steps",
        ha="left",
        fontsize=10.5,
        color="#64748B",
    )

    ax = axes[0, 0]
    plot_curve(ax, frame, "loss", "Total", COLORS["navy"], args.smooth_span)
    plot_curve(ax, frame, "loss_action", "Action", COLORS["coral"], args.smooth_span)
    plot_curve(ax, frame, "loss_video", "Edit", COLORS["teal"], args.smooth_span)
    ax.set_yscale("log")
    ax.set_title("A. Main objectives converge")
    ax.set_ylabel("Loss (log scale)")
    ax.legend(frameon=False, ncol=3)

    ax = axes[0, 1]
    effect_curves = [
        ("geometric_effect/loss/geometric_effect_total", "Effect total", "navy"),
        ("geometric_effect/loss/edit_teacher", "Edit → teacher", "teal"),
        ("geometric_effect/loss/action_teacher", "Action → teacher", "coral"),
        ("geometric_effect/loss/edit_action_agreement", "Edit ↔ action", "violet"),
        ("geometric_effect/loss/shuffled_action_ranking", "Shuffled ranking", "gold"),
    ]
    for column, label, color in effect_curves:
        plot_curve(ax, frame, column, label, COLORS[color], args.smooth_span, raw=False)
    ax.set_title("B. GeoEffect objectives")
    ax.set_ylabel("Raw auxiliary loss")
    ax.legend(frameon=False, ncol=2)

    ax = axes[0, 2]
    coverage_curves = [
        ("geometric_effect/teacher/overall_valid_fraction", "Teacher overall", "navy"),
        ("geometric_effect/teacher/two_d_pair_valid_fraction", "2D valid", "teal"),
        ("geometric_effect/teacher/three_d_pair_valid_fraction", "3D valid", "coral"),
        ("geometric_effect/mean_sample_weight", "Effective sample weight", "gold"),
    ]
    for column, label, color in coverage_curves:
        plot_curve(ax, frame, column, label, COLORS[color], args.smooth_span, raw=False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.0f}%"))
    ax.set_ylim(0, 0.75)
    ax.set_title("C. Supervision availability is stationary")
    ax.set_ylabel("Fraction / mean weight")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    binding_curves = [
        ("geometric_effect/edit_action_abs_disagreement", "Edit–action disagreement", "violet"),
        ("geometric_effect/shuffled_action_error_gap", "Shuffled-action error gap", "green"),
    ]
    for column, label, color in binding_curves:
        plot_curve(ax, frame, column, label, COLORS[color], args.smooth_span)
    ax.set_title("D. Action sensitivity grows, direct agreement does not")
    ax.set_ylabel("Diagnostic value")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    plot_curve(ax, frame, "grad_norm", "Gradient norm", COLORS["navy"], args.smooth_span)
    ax.set_yscale("log")
    ax.set_title("E. Optimizer stabilizes after the first epoch")
    ax.set_ylabel("Gradient norm (log scale)")
    ax2 = ax.twinx()
    ax2.plot(
        frame["step"],
        100 * frame["derived/clip_rate_100"],
        color=COLORS["coral"],
        linewidth=1.8,
        label="Clip rate (1k-step window)",
    )
    ax2.set_ylabel("Clipped steps", color=COLORS["coral"])
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
    ax2.set_ylim(0, 105)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, frameon=False, loc="upper right")

    ax = axes[1, 2]
    shares = [
        ("derived/video_share", "Edit loss", "teal"),
        ("derived/action_share", "Action loss", "coral"),
        ("derived/effect_share", "GeoEffect loss", "violet"),
    ]
    for column, label, color in shares:
        plot_curve(ax, frame, column, label, COLORS[color], args.smooth_span, raw=False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.0f}%"))
    ax.set_ylim(0, 1.05)
    ax.set_title("F. GeoEffect remains a light auxiliary signal")
    ax.set_ylabel("Share of total loss")
    ax.legend(frameon=False)

    for ax in axes.flat:
        style_axis(ax, max_step, epoch_starts)

    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#CBD5E1")
    ax2.tick_params(colors=COLORS["coral"])

    png_path = args.output_dir / "training_curve_dashboard.png"
    pdf_path = args.output_dir / "training_curve_dashboard.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    tracked = [
        "loss",
        "loss_action",
        "loss_video",
        "loss_geometric_effect",
        "geometric_effect/loss/geometric_effect_total",
        "geometric_effect/loss/edit_teacher",
        "geometric_effect/loss/action_teacher",
        "geometric_effect/loss/edit_action_agreement",
        "geometric_effect/loss/shuffled_action_ranking",
        "geometric_effect/teacher/overall_valid_fraction",
        "geometric_effect/teacher/two_d_pair_valid_fraction",
        "geometric_effect/teacher/three_d_pair_valid_fraction",
        "geometric_effect/teacher/three_d_pair_mean_confidence",
        "geometric_effect/teacher/three_d_cycle_error_normalized",
        "geometric_effect/edit_action_abs_disagreement",
        "geometric_effect/shuffled_action_error_gap",
        "geometric_effect/mean_sample_weight",
        "grad_norm",
        "grad_clip",
        "lr",
    ]
    tracked = [column for column in tracked if column in frame]
    window_summary = first_last_summary(frame, tracked, args.window_points)

    smoothed_minima: dict[str, dict[str, float | int]] = {}
    for column in ["loss", "loss_action", "loss_video"]:
        values = smooth(frame, column, args.smooth_span)
        index = int(values.idxmin())
        smoothed_minima[column] = {
            "step": int(frame.loc[index, "step"]),
            "value": float(values.loc[index]),
            "final": float(values.iloc[-1]),
        }

    summary = {
        "source_log": str(args.log),
        "records": int(len(frame)),
        "first_step": int(frame["step"].min()),
        "last_step": int(frame["step"].max()),
        "epochs": int(frame["epoch"].nunique()),
        "window_logged_points": args.window_points,
        "window_optimizer_steps": args.window_points * 10,
        "first_vs_last": window_summary,
        "guards": {
            "infinite_values": int(
                np.isinf(frame.select_dtypes(include=[np.number]).to_numpy()).sum()
            ),
            "grad_norm_max": float(frame["grad_norm"].max()),
            "grad_norm_p99": float(frame["grad_norm"].quantile(0.99)),
            "grad_norm_last_window_p99": float(
                frame["grad_norm"].tail(args.window_points).quantile(0.99)
            ),
            "clip_fraction_all": float(frame["grad_clip"].mean()),
            "clip_fraction_first_window": float(
                frame["grad_clip"].head(args.window_points).mean()
            ),
            "clip_fraction_last_window": float(
                frame["grad_clip"].tail(args.window_points).mean()
            ),
        },
        "smoothed_minima": smoothed_minima,
        "final_loss_share": {
            "action": float(frame["derived/action_share"].tail(args.window_points).mean()),
            "edit": float(frame["derived/video_share"].tail(args.window_points).mean()),
            "geoeffect": float(frame["derived/effect_share"].tail(args.window_points).mean()),
        },
    }

    frame.to_csv(args.output_dir / "training_metrics.csv", index=False)
    frame.groupby("epoch", as_index=False)[tracked].mean().to_csv(
        args.output_dir / "epoch_means.csv", index=False
    )
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
