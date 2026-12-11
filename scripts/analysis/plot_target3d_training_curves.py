#!/usr/bin/env python3
"""Parse Rich-wrapped ImageWAM logs and plot an ICLR-ready training dashboard."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


DEFAULT_LOG = Path(
    "/data/user/gae_wam/ImageWAM/runs/target3d/libero/"
    "j1-libero-v23-seed42-r4/launcher.log"
)
DEFAULT_OUTPUT_DIR = Path("artifacts/figures")

TRAIN_START_RE = re.compile(r"epoch=(\d+)\s+step=(\d+)/(\d+)")
METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_./-]*)="
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)

COLORS = {
    "navy": "#24476B",
    "coral": "#E76F51",
    "teal": "#2A9D8F",
    "gold": "#E9A23B",
    "violet": "#7C6BC4",
    "sky": "#4EA5D9",
    "rose": "#D15D7D",
    "slate": "#697386",
    "green": "#3A9D62",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stem", default="target3d_r4_training_dashboard")
    parser.add_argument(
        "--smooth-span",
        type=int,
        default=51,
        help="EWMA span in logged points; 51 corresponds to about 510 steps.",
    )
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
            if key in {"epoch", "step"}:
                continue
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
                continue
            if block is not None:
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
    expected = {"loss", "loss_action", "loss_video", "target/reference_offset_norm"}
    missing = sorted(expected.difference(frame.columns))
    if missing:
        raise RuntimeError(f"Missing required metrics after parsing: {missing}")
    return frame


def mean_columns(frame: pd.DataFrame, output: str, columns: list[str]) -> None:
    available = [column for column in columns if column in frame]
    if not available:
        return
    frame[output] = frame[available].mean(axis=1)


def add_derived_metrics(frame: pd.DataFrame) -> None:
    mean_columns(
        frame,
        "derived/mask_projection",
        [
            "loss_target/current_mask_projection",
            "loss_target/future_mask_projection",
        ],
    )
    mean_columns(
        frame,
        "derived/reference_to_mask",
        [
            "loss_target/current_reference_to_mask",
            "loss_target/future_reference_to_mask",
        ],
    )
    mean_columns(
        frame,
        "derived/reference_frustum",
        [
            "loss_target/current_reference_frustum",
            "loss_target/future_reference_frustum",
        ],
    )
    for source, target in (
        ("target/reference_offset_norm", "derived/reference_offset_cm"),
        ("target/reference_delta_norm", "derived/reference_delta_cm"),
    ):
        if source in frame:
            frame[target] = frame[source] * 100.0
    for source in (
        "target/trust_region_saturation_fraction",
        "target/final_multi_view_fraction",
        "target/final_zero_view_fraction",
        "target/mask_near_reference_fraction",
        "target/mask_supported_reference_fraction",
        "target/target_kv_confidence_mean",
        "target/triangulation_fallback_fraction",
    ):
        if source in frame:
            frame[f"derived/percent/{source.removeprefix('target/')}"] = frame[source] * 100.0


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.titleweight": 700,
            "axes.labelsize": 10.5,
            "axes.labelcolor": "#334155",
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
            "text.color": "#1E293B",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "legend.fontsize": 9,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("#F8FAFC")
    ax.grid(axis="y", color="#CBD5E1", alpha=0.5, linewidth=0.7)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(length=3, width=0.7)
    ax.set_xlim(0, 30_000)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    ax.set_xlabel("Training step")


def epoch_boundaries(frame: pd.DataFrame) -> list[tuple[int, int]]:
    changes = frame.loc[frame["epoch"].ne(frame["epoch"].shift()), ["step", "epoch"]]
    return [(int(row.step), int(row.epoch)) for row in changes.itertuples(index=False)]


def draw_epoch_guides(ax: plt.Axes, boundaries: list[tuple[int, int]]) -> None:
    for step, epoch in boundaries[1:]:
        ax.axvline(step, color="#94A3B8", linewidth=0.65, alpha=0.28, zorder=0)


def smooth(frame: pd.DataFrame, column: str, span: int) -> pd.Series:
    return frame[column].ewm(span=span, adjust=False, min_periods=1).mean()


def tail_mean(frame: pd.DataFrame, column: str, points: int = 100) -> float:
    return float(frame[column].tail(points).mean())


def plot_raw_and_smooth(
    ax: plt.Axes,
    frame: pd.DataFrame,
    column: str,
    *,
    label: str,
    color: str,
    span: int,
    raw: bool = True,
    linewidth: float = 2.25,
    suffix: str = "",
    precision: int = 3,
) -> None:
    if column not in frame:
        return
    x = frame["step"]
    y = frame[column]
    if raw:
        ax.plot(x, y, color=color, alpha=0.11, linewidth=0.55, rasterized=True)
    final = tail_mean(frame, column)
    ax.plot(
        x,
        smooth(frame, column, span),
        color=color,
        linewidth=linewidth,
        label=f"{label}  {final:.{precision}f}{suffix}",
        solid_capstyle="round",
    )


def plot_dashboard(frame: pd.DataFrame, span: int) -> plt.Figure:
    configure_style()
    figure, axes = plt.subplots(2, 2, figsize=(15.2, 9.4), constrained_layout=False)
    figure.subplots_adjust(left=0.065, right=0.94, top=0.87, bottom=0.085, hspace=0.36, wspace=0.23)
    boundaries = epoch_boundaries(frame)

    for ax in axes.flat:
        style_axis(ax)
        draw_epoch_guides(ax, boundaries)

    ax = axes[0, 0]
    ax.set_title("A   Task learning", loc="left", pad=11)
    plot_raw_and_smooth(ax, frame, "loss", label="Total loss", color=COLORS["navy"], span=span)
    plot_raw_and_smooth(
        ax, frame, "loss_action", label="Action flow", color=COLORS["coral"], span=span
    )
    plot_raw_and_smooth(
        ax, frame, "loss_video", label="Video flow", color=COLORS["teal"], span=span
    )
    ax.set_yscale("log")
    ax.set_ylabel("Loss  (log scale)")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#F8FAFC",
        framealpha=0.92,
        edgecolor="none",
        title="last 1k-step mean",
    )
    for step, epoch in boundaries:
        if epoch > 0:
            ax.text(
                step + 170,
                0.985,
                f"E{epoch}",
                transform=ax.get_xaxis_transform(),
                va="top",
                fontsize=7.5,
                color="#94A3B8",
            )

    ax = axes[0, 1]
    ax.set_title("B   Target-centric 3D supervision", loc="left", pad=11)
    supervision = [
        ("derived/mask_projection", "Mask projection", COLORS["navy"]),
        ("derived/reference_to_mask", "Reference → mask", COLORS["coral"]),
        ("loss_target/pseudo_depth_prior", "Pseudo-depth prior", COLORS["teal"]),
        ("derived/reference_frustum", "Soft frustum", COLORS["gold"]),
        ("loss_target/reference_regularization", "Reference regularizer", COLORS["violet"]),
    ]
    for column, label, color in supervision:
        plot_raw_and_smooth(
            ax,
            frame,
            column,
            label=label,
            color=color,
            span=span,
            raw=False,
            precision=4,
        )
    ax.set_yscale("log")
    ax.set_ylabel("Auxiliary loss  (log scale)")
    ax.legend(
        loc="best",
        frameon=True,
        facecolor="#F8FAFC",
        framealpha=0.92,
        edgecolor="none",
        title="last 1k-step mean",
    )

    ax = axes[1, 0]
    ax.set_title("C   Deformable reference behavior", loc="left", pad=11)
    plot_raw_and_smooth(
        ax,
        frame,
        "derived/reference_offset_cm",
        label="Offset from initialization",
        color=COLORS["coral"],
        span=span,
        suffix=" cm",
        precision=2,
    )
    plot_raw_and_smooth(
        ax,
        frame,
        "derived/reference_delta_cm",
        label="Proposal delta",
        color=COLORS["navy"],
        span=span,
        raw=False,
        suffix=" cm",
        precision=2,
    )
    ax.axhline(
        3.0,
        color=COLORS["slate"],
        linestyle=(0, (5, 4)),
        linewidth=1.25,
        label="3 cm trust-region limit",
    )
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Distance (cm)")
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#F8FAFC",
        framealpha=0.92,
        edgecolor="none",
        title="last 1k-step mean",
    )
    ax.text(
        0.985,
        0.035,
        "Trust limit constrains the final offset, not the proposal delta",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#94A3B8",
    )

    saturation_column = "derived/percent/trust_region_saturation_fraction"
    if saturation_column in frame:
        twin = ax.twinx()
        twin.spines["top"].set_visible(False)
        twin.spines["right"].set_color("#CBD5E1")
        twin.tick_params(colors="#8A6F37", length=3, width=0.7)
        twin.set_ylabel("Saturated tokens (%)", color="#8A6F37")
        twin.plot(
            frame["step"],
            smooth(frame, saturation_column, span),
            color=COLORS["gold"],
            linewidth=1.55,
            alpha=0.9,
            linestyle=(0, (2, 2)),
        )
        twin.set_ylim(0, 100)

    ax = axes[1, 1]
    ax.set_title("D   Multi-view geometry health", loc="left", pad=11)
    health = [
        (
            "derived/percent/final_multi_view_fraction",
            "Multi-view visible",
            COLORS["navy"],
        ),
        (
            "derived/percent/mask_near_reference_fraction",
            "Reference near target",
            COLORS["coral"],
        ),
        (
            "derived/percent/target_kv_confidence_mean",
            "Target-KV confidence",
            COLORS["teal"],
        ),
        (
            "derived/percent/triangulation_fallback_fraction",
            "Triangulation fallback",
            COLORS["gold"],
        ),
        (
            "derived/percent/final_zero_view_fraction",
            "Zero-view token",
            COLORS["violet"],
        ),
    ]
    for column, label, color in health:
        plot_raw_and_smooth(
            ax,
            frame,
            column,
            label=label,
            color=color,
            span=span,
            raw=False,
            suffix="%",
            precision=1,
        )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Fraction / confidence (%)")
    ax.legend(
        loc="center right",
        frameon=True,
        facecolor="#F8FAFC",
        framealpha=0.92,
        edgecolor="none",
        title="last 1k-step mean",
    )

    figure.suptitle(
        "Target3D–ImageWAM  ·  LIBERO r4 training dynamics",
        x=0.065,
        y=0.965,
        ha="left",
        fontsize=20,
        fontweight=700,
        color="#172033",
    )
    figure.text(
        0.065,
        0.925,
        "30,000 optimization steps   •   8× A800   •   global batch 64   •   "
        f"EWMA span {span * 10:,} steps",
        ha="left",
        fontsize=10.5,
        color="#64748B",
    )
    figure.text(
        0.94,
        0.965,
        "target-centric 3D consistency + action flow matching",
        ha="right",
        va="top",
        fontsize=9.5,
        color="#64748B",
    )
    figure.text(
        0.94,
        0.025,
        "Thin traces: raw measurements  ·  Bold traces: exponentially weighted trends",
        ha="right",
        fontsize=8.5,
        color="#94A3B8",
    )
    return figure


def write_summary(frame: pd.DataFrame, output_path: Path) -> None:
    metrics = {
        "records": int(len(frame)),
        "first_step": int(frame["step"].min()),
        "last_step": int(frame["step"].max()),
        "epochs_observed": sorted(int(value) for value in frame["epoch"].unique()),
        "last_100_logged_points_mean": {},
    }
    for column in (
        "loss",
        "loss_action",
        "loss_video",
        "derived/reference_offset_cm",
        "derived/reference_delta_cm",
        "derived/percent/trust_region_saturation_fraction",
        "derived/percent/final_multi_view_fraction",
        "derived/percent/final_zero_view_fraction",
        "derived/percent/mask_near_reference_fraction",
        "derived/percent/target_kv_confidence_mean",
    ):
        if column in frame:
            metrics["last_100_logged_points_mean"][column] = tail_mean(frame, column)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.smooth_span <= 0:
        raise ValueError("--smooth-span must be positive")
    frame = parse_training_log(args.log)
    add_derived_metrics(frame)
    if int(frame["step"].max()) != 30_000:
        raise RuntimeError(f"Expected completed 30k run, got step {int(frame['step'].max())}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{args.stem}_metrics.csv"
    png_path = args.output_dir / f"{args.stem}.png"
    pdf_path = args.output_dir / f"{args.stem}.pdf"
    summary_path = args.output_dir / f"{args.stem}_summary.json"

    frame.to_csv(csv_path, index=False, float_format="%.8g")
    write_summary(frame, summary_path)
    figure = plot_dashboard(frame, args.smooth_span)
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)

    print(f"records={len(frame)} steps={frame['step'].min()}..{frame['step'].max()}")
    print(f"png={png_path.resolve()}")
    print(f"pdf={pdf_path.resolve()}")
    print(f"csv={csv_path.resolve()}")
    print(f"summary={summary_path.resolve()}")


if __name__ == "__main__":
    main()
