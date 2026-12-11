#!/usr/bin/env python3
"""Compare ImageWAM and paper-matched LIBERO GeoEffect training variants."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter


RUNS = {
    "ImageWAM": Path(
        "/data/user/gae_wam/ImageWAM/logs/"
        "train_8gpu_libero-full-20260713-101223.log"
    ),
    "GeoEffect 2D+3D": Path(
        "/data/user/gae_wam/ImageWAM/runs/"
        "libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/logs/train.log"
    ),
    "GeoEffect 2D-only": Path(
        "/data/user/gae_wam/ImageWAM/runs/"
        "libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2/logs/train.log"
    ),
    "DirectAlign (no teacher)": Path(
        "/data/user/gae_wam/ImageWAM/runs/"
        "libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1/logs/train.log"
    ),
}

DEFAULT_OUTPUT = Path(
    "/data/user/mask3dimagewam/maskimagewam/artifacts/figures/"
    "libero_geoeffect_fourway_training"
)

TRAIN_START_RE = re.compile(r"epoch=(\d+)\s+step=(\d+)/(\d+)")
METRIC_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_./-]*)="
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)

COLORS = {
    "ImageWAM": "#64748B",
    "GeoEffect 2D+3D": "#315B7D",
    "GeoEffect 2D-only": "#2A9D8F",
    "DirectAlign (no teacher)": "#E76F51",
}

LINESTYLES = {
    "ImageWAM": (0, (5, 2)),
    "GeoEffect 2D+3D": "-",
    "GeoEffect 2D-only": "-",
    "DirectAlign (no teacher)": "-",
}

METRICS = {
    "loss": "Total loss",
    "loss_action": "Action loss",
    "loss_video": "Image-edit loss",
    "loss_geometric_effect": "Weighted auxiliary loss",
    "geometric_effect/edit_action_abs_disagreement": "Edit–action disagreement",
    "grad_norm": "Gradient norm",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--smooth-span",
        type=int,
        default=51,
        help="EWMA span in logged points; logs are emitted every 10 steps.",
    )
    parser.add_argument("--matched-window", type=int, default=1000)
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
    core_metrics = {"loss", "loss_action", "loss_video"}
    missing_core = sorted(core_metrics.difference(frame.columns))
    if missing_core:
        raise RuntimeError(f"Missing core metrics in {log_path}: {missing_core}")


    for metric in set(METRICS).difference(frame.columns):
        frame[metric] = float("nan")
    return frame


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": 700,
            "axes.labelcolor": "#334155",
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
            "text.color": "#1E293B",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "legend.fontsize": 8.4,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax: plt.Axes, max_step: int) -> None:
    ax.set_facecolor("#F8FAFC")
    ax.grid(axis="y", color="#CBD5E1", alpha=0.55, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, max_step)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    ax.set_xlabel("Optimizer step")


def window_mean(frame: pd.DataFrame, start: int, end: int) -> dict[str, float]:
    window = frame.loc[frame["step"].between(start, end)]
    result: dict[str, float | None] = {"start_step": start, "end_step": end}
    for metric in METRICS:
        value = window[metric].mean()
        result[metric] = None if pd.isna(value) else float(value)
    for metric in (
        "geometric_effect/loss/geometric_effect_total",
        "geometric_effect/loss/edit_teacher",
        "geometric_effect/loss/action_teacher",
        "geometric_effect/loss/direct_edit_action_agreement",
        "geometric_effect/edit_effect_rms",
        "geometric_effect/action_effect_rms",
    ):
        if metric in window:
            value = window[metric].mean()
            result[metric] = None if pd.isna(value) else float(value)
    return result


def percent_delta(value: float, reference: float) -> float:
    return 100.0 * (value - reference) / reference


def build_assessment(
    frames: dict[str, pd.DataFrame],
    summary: dict[str, object],
    matched_start: int,
    matched_end: int,
) -> str:
    baseline_name = "ImageWAM"
    full_name = "GeoEffect 2D+3D"
    two_d_name = "GeoEffect 2D-only"
    direct_name = "DirectAlign (no teacher)"
    baseline_final = summary[baseline_name]["final"]
    full_final = summary[full_name]["final"]
    two_d_final = summary[two_d_name]["final"]
    direct_early = summary[direct_name]["early"]
    direct_matched = summary[direct_name]["matched"]

    disagreement_drop = percent_delta(
        direct_matched["geometric_effect/edit_action_abs_disagreement"],
        direct_early["geometric_effect/edit_action_abs_disagreement"],
    )
    lines = [
        "# LIBERO four-way training-curve assessment",
        "",
        "## Comparison contract",
        "",
        "All four runs use the same four LIBERO training suites, raw FLUX/action "
        "initialization, global batch 80, seed 42 and 10-epoch/34,720-step schedule. "
        "ImageWAM is the earlier published-recipe reproduction; it used the original "
        "128-token text cache and did not log auxiliary/gradient diagnostics. The "
        "GeoEffect runs use the 512-token cache and geometry-synchronized spatial "
        "augmentation. DirectAlign was still running when this snapshot was generated, "
        "so only its shared step interval is used for direct comparison.",
        "",
        "## Findings",
        "",
        f"- In the completed final 1k-step window, 2D+3D versus 2D-only differs by "
        f"{percent_delta(full_final['loss'], two_d_final['loss']):+.2f}% in total loss, "
        f"{percent_delta(full_final['loss_action'], two_d_final['loss_action']):+.2f}% "
        f"in action loss, and "
        f"{percent_delta(full_final['loss_video'], two_d_final['loss_video']):+.2f}% in "
        "image-edit loss. These are small optimization differences, not task-success "
        "evidence.",
        f"- Against ImageWAM in the final 1k steps, 2D+3D differs by "
        f"{percent_delta(full_final['loss_action'], baseline_final['loss_action']):+.2f}% "
        f"in action loss and "
        f"{percent_delta(full_final['loss_video'], baseline_final['loss_video']):+.2f}% "
        "in image-edit loss. The main objectives therefore converge to essentially the "
        "same optimization regime.",
        f"- The 2D+3D raw effect objective is "
        f"{percent_delta(full_final['geometric_effect/loss/geometric_effect_total'], two_d_final['geometric_effect/loss/geometric_effect_total']):+.2f}% "
        "higher than 2D-only at the end, consistent with the additional sparse 3D "
        "constraint making the auxiliary problem harder.",
        f"- DirectAlign edit/action disagreement falls by {disagreement_drop:.1f}% from "
        f"the first 1k steps to steps {matched_start:,}–{matched_end:,}. Its two effect "
        "heads also approach zero magnitude while its direct-alignment loss rounds to "
        "zero. This is a trivial agreement solution, not evidence of learned geometry.",
        "- Gradient-norm trajectories of 2D-only and 2D+3D nearly overlap. There is no "
        "training-curve evidence that adding the 3D teacher destabilizes the policy.",
        "- Closed-loop LIBERO and LIBERO-Plus results, rather than training loss, must "
        "decide whether the sparse 3D anchor adds useful behavior beyond 2D supervision.",
        "",
        "## Status",
        "",
        f"- ImageWAM: {int(frames[baseline_name]['step'].max()):,}/34,720 (complete)",
        f"- 2D+3D: {int(frames[full_name]['step'].max()):,}/34,720 (complete)",
        f"- 2D-only: {int(frames[two_d_name]['step'].max()):,}/34,720 (complete)",
        f"- DirectAlign: {int(frames[direct_name]['step'].max()):,}/34,720 (partial snapshot)",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    missing_logs = [str(path) for path in RUNS.values() if not path.is_file()]
    if missing_logs:
        raise FileNotFoundError(f"Missing logs: {missing_logs}")

    frames = {name: parse_training_log(path) for name, path in RUNS.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    expected_steps = max(int(frame["max_steps"].max()) for frame in frames.values())
    direct_end = int(frames["DirectAlign (no teacher)"]["step"].max())
    matched_start = max(0, direct_end - args.matched_window)

    summary: dict[str, object] = {}
    for name, frame in frames.items():
        run_end = int(frame["step"].max())
        summary[name] = {
            "log": str(RUNS[name]),
            "observed_step": run_end,
            "expected_step": int(frame["max_steps"].max()),
            "complete": run_end >= int(frame["max_steps"].max()),
            "early": window_mean(frame, 0, 1000),
            "matched": window_mean(frame, matched_start, direct_end),
            "final": window_mean(frame, max(0, run_end - 1000), run_end),
        }

    configure_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.2), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.91))
    fig.suptitle(
        "LIBERO ImageWAM / GeoEffect · four-way training comparison",
        x=0.025,
        y=0.985,
        ha="left",
        fontsize=19,
        fontweight=750,
        color="#172033",
    )
    fig.text(
        0.025,
        0.949,
        f"10 epochs / 34,720 steps · EWMA span = {args.smooth_span * 10:,} steps · "
        f"DirectAlign partial at {direct_end:,} · ImageWAM logged main objectives only",
        ha="left",
        fontsize=10.5,
        color="#64748B",
    )

    for panel_index, (metric, title) in enumerate(METRICS.items()):
        ax = axes.flat[panel_index]
        for name, frame in frames.items():
            valid = frame[["step", metric]].dropna()
            if valid.empty:
                continue
            ax.plot(
                valid["step"],
                valid[metric],
                color=COLORS[name],
                alpha=0.065,
                linewidth=0.55,
                zorder=1,
            )
            ax.plot(
                valid["step"],
                valid[metric].ewm(span=args.smooth_span, adjust=False).mean(),
                color=COLORS[name],
                linestyle=LINESTYLES[name],
                linewidth=2.35 if name == "ImageWAM" else 2.0,
                label=name,
                zorder=5 if name == "ImageWAM" else 3,
            )
        style_axis(ax, expected_steps)
        ax.axvline(
            direct_end,
            color=COLORS["DirectAlign (no teacher)"],
            linestyle=(0, (3, 3)),
            linewidth=1.0,
            alpha=0.65,
        )
        ax.set_title(f"{chr(65 + panel_index)}. {title}")
        ax.set_ylabel(title)
        if metric == "loss_geometric_effect":
            ax.set_yscale("symlog", linthresh=1e-6, linscale=0.6)
        if panel_index == 0:
            ax.legend(frameon=False, ncol=1, loc="upper right")
        if metric not in {"loss", "loss_action", "loss_video"}:
            ax.text(
                0.985,
                0.035,
                "ImageWAM: not defined/logged",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.2,
                color=COLORS["ImageWAM"],
            )

    fig.savefig(args.output_dir / "fourway_training_curves.png", dpi=220)
    fig.savefig(args.output_dir / "fourway_training_curves.pdf")
    plt.close(fig)


    baseline = frames["ImageWAM"].set_index("step")
    delta_metrics = {
        "loss": "Total loss difference",
        "loss_action": "Action-loss difference",
        "loss_video": "Image-edit-loss difference",
    }
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.86))
    fig.suptitle(
        "Smoothed difference relative to ImageWAM",
        x=0.025,
        y=0.985,
        ha="left",
        fontsize=18,
        fontweight=700,
        color="#172033",
    )
    fig.text(
        0.025,
        0.925,
        "Positive means higher loss than ImageWAM · compare magnitude, not only sign",
        ha="left",
        fontsize=10.5,
        color="#64748B",
    )
    for panel_index, (metric, title) in enumerate(delta_metrics.items()):
        ax = axes[panel_index]
        baseline_smooth = baseline[metric].ewm(
            span=args.smooth_span, adjust=False
        ).mean()
        ax.axhline(
            0.0,
            color=COLORS["ImageWAM"],
            linestyle=LINESTYLES["ImageWAM"],
            linewidth=2.0,
            label="ImageWAM reference",
        )
        for name, frame in frames.items():
            if name == "ImageWAM":
                continue
            indexed = frame.set_index("step")
            common_steps = indexed.index.intersection(baseline_smooth.index)
            method_smooth = indexed.loc[common_steps, metric].ewm(
                span=args.smooth_span, adjust=False
            ).mean()
            delta = method_smooth - baseline_smooth.loc[common_steps]
            ax.plot(
                common_steps,
                delta,
                color=COLORS[name],
                linewidth=2.0,
                label=name,
            )
        style_axis(ax, expected_steps)
        ax.axvline(
            direct_end,
            color=COLORS["DirectAlign (no teacher)"],
            linestyle=(0, (3, 3)),
            linewidth=1.0,
            alpha=0.65,
        )
        ax.set_title(f"{chr(65 + panel_index)}. {title}")
        ax.set_ylabel("Method − ImageWAM")
        if panel_index == 0:
            ax.legend(frameon=False, fontsize=8.2)
    fig.savefig(args.output_dir / "fourway_delta_vs_imagewam.png", dpi=220)
    fig.savefig(args.output_dir / "fourway_delta_vs_imagewam.pdf")
    plt.close(fig)

    combined = []
    for name, frame in frames.items():
        selected = frame[["step", "max_steps", *METRICS]].copy()
        selected.insert(0, "run", name)
        combined.append(selected)
    pd.concat(combined, ignore_index=True).to_csv(
        args.output_dir / "training_metrics.csv", index=False
    )
    with (args.output_dir / "comparison_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    assessment = build_assessment(frames, summary, matched_start, direct_end)
    (args.output_dir / "assessment.md").write_text(assessment, encoding="utf-8")

    print(f"Wrote comparison to {args.output_dir}")
    print(f"DirectAlign partial step: {direct_end:,}/{expected_steps:,}")


if __name__ == "__main__":
    main()
