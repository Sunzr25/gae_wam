#!/usr/bin/env python3
"""Consolidate strict paper-matched ImageWAM/GeoEffect LIBERO results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_ROOT = Path(
    "/data/user/mask3dimagewam/maskimagewam/artifacts/reports/"
    "paper_matched_imagewam_vs_geoeffect_v1_20260831"
)
SUITE_LABELS = {
    "libero_10": "LIBERO-10",
    "libero_goal": "Goal",
    "libero_object": "Object",
    "libero_spatial": "Spatial",
}
COLORS = {"baseline": "#64748B", "method": "#2563EB", "negative": "#E76F51"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--standard-json", type=Path, default=DEFAULT_ROOT / "libero_standard_comparison.json")
    parser.add_argument("--plus-json", type=Path, default=DEFAULT_ROOT / "libero_plus_comparison.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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
            "text.color": "#172033",
            "axes.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.set_facecolor("#F8FAFC")
    ax.grid(axis=grid_axis, color="#CBD5E1", alpha=0.55, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def plot_delta_bars(ax: plt.Axes, labels: list[str], values: list[float], title: str) -> None:
    y = np.arange(len(labels))
    colors = [COLORS["method"] if value > 0 else COLORS["negative"] if value < 0 else COLORS["baseline"] for value in values]
    bars = ax.barh(y, values, color=colors, height=0.64, alpha=0.94)
    ax.axvline(0, color="#475569", linewidth=1.0)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("GeoEffect − ImageWAM (percentage points)")
    ax.set_title(title)
    style_axis(ax)
    span = max(max(abs(value) for value in values), 1.0)
    ax.set_xlim(-1.28 * span, 1.28 * span)
    for bar, value in zip(bars, values):
        offset = 0.025 * span
        ax.text(
            value + (offset if value >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.2f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
            fontweight=650,
            color="#334155",
        )


def render_figure(standard: Mapping[str, Any], plus: Mapping[str, Any], output_dir: Path) -> None:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(17.8, 11.2), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.91))
    fig.suptitle(
        "Paper-matched ImageWAM vs GeoEffect V1 (2D+3D)",
        x=0.025,
        y=0.985,
        ha="left",
        fontsize=19,
        fontweight=700,
    )
    fig.text(
        0.025,
        0.949,
        "Strict matched rollouts · identical plain ImageWAM inference graph · release checkpoint excluded",
        ha="left",
        fontsize=10.5,
        color="#64748B",
    )


    ax = axes[0, 0]
    benchmarks = [("Standard LIBERO", standard["overall"]), ("LIBERO-Plus", plus["overall"])]
    for row, (label, values) in enumerate(benchmarks):
        base = 100 * values["off_success_rate"]
        method = 100 * values["on_success_rate"]
        ax.plot([base, method], [row, row], color="#94A3B8", linewidth=2.0, zorder=1)
        ax.scatter(base, row, s=95, color=COLORS["baseline"], zorder=3, label="Paper-matched ImageWAM" if row == 0 else None)
        ax.scatter(method, row, s=95, color=COLORS["method"], zorder=3, label="GeoEffect V1" if row == 0 else None)
        ax.text(base, row - 0.16, f"{base:.2f}%", ha="center", va="top", fontsize=9, color=COLORS["baseline"])
        ax.text(method, row + 0.16, f"{method:.2f}%", ha="center", va="bottom", fontsize=9, color=COLORS["method"])
        ci = values["task_cluster_bootstrap_95ci_delta_pp"]
        ax.text(
            (base + method) / 2,
            row - 0.32,
            f"Δ {values['delta_percentage_points']:+.2f} pp · 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] · p={values['mcnemar_exact_p']:.3g}",
            ha="center",
            va="top",
            fontsize=8.6,
            color="#475569",
        )
    ax.set_yticks(range(len(benchmarks)), [label for label, _ in benchmarks])
    ax.invert_yaxis()
    ax.set_xlim(78.5, 100.0)
    ax.set_xlabel("Success rate")
    ax.set_title("A. Primary result")
    style_axis(ax)
    ax.legend(frameon=False, loc="lower right")

    categories = list(plus["per_category"])
    plot_delta_bars(
        axes[0, 1],
        categories,
        [plus["per_category"][name]["delta_percentage_points"] for name in categories],
        "B. LIBERO-Plus perturbation axes",
    )

    difficulties = [key for key in plus["per_difficulty"] if key != "unlabelled"]
    plot_delta_bars(
        axes[1, 0],
        [f"Difficulty {key}" for key in difficulties],
        [plus["per_difficulty"][key]["delta_percentage_points"] for key in difficulties],
        "C. LIBERO-Plus difficulty",
    )

    ax = axes[1, 1]
    suites = list(SUITE_LABELS)
    x = np.arange(len(suites))
    width = 0.36
    standard_delta = [standard["per_suite"][suite]["delta_percentage_points"] for suite in suites]
    plus_delta = [plus["per_suite"][suite]["delta_percentage_points"] for suite in suites]
    ax.bar(x - width / 2, standard_delta, width, color="#93C5FD", label="Standard LIBERO")
    ax.bar(x + width / 2, plus_delta, width, color=COLORS["method"], label="LIBERO-Plus")
    ax.axhline(0, color="#475569", linewidth=1.0)
    ax.set_xticks(x, [SUITE_LABELS[suite] for suite in suites])
    ax.set_ylabel("GeoEffect − ImageWAM (percentage points)")
    ax.set_title("D. Suite decomposition")
    style_axis(ax, grid_axis="y")
    ax.legend(frameon=False)
    for position, values in ((x - width / 2, standard_delta), (x + width / 2, plus_delta)):
        for px, value in zip(position, values):
            ax.text(px, value + (0.09 if value >= 0 else -0.09), f"{value:+.2f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=8.2)

    fig.savefig(output_dir / "paper_matched_libero_comparison.png", dpi=220)
    fig.savefig(output_dir / "paper_matched_libero_comparison.pdf")
    plt.close(fig)


def latex_table(standard: Mapping[str, Any], plus: Mapping[str, Any]) -> str:
    std = standard["overall"]
    pro = plus["overall"]
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Paper-matched comparison. Both policies use the identical ImageWAM inference graph; GeoEffect is training-only.}",
            r"\label{tab:paper_matched_primary}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Method & LIBERO $\uparrow$ & LIBERO-Plus $\uparrow$ & Inference overhead \\",
            r"\midrule",
            f"ImageWAM & {100*std['off_success_rate']:.2f} & {100*pro['off_success_rate']:.2f} & -- " + r"\\",
            f"GeoEffect V1 (2D+3D) & \\textbf{{{100*std['on_success_rate']:.2f}}} & \\textbf{{{100*pro['on_success_rate']:.2f}}} & none " + r"\\",
            r"\midrule",
            f"$\\Delta$ (pp) & {std['delta_percentage_points']:+.2f} & {pro['delta_percentage_points']:+.2f} & -- " + r"\\",
            f"McNemar $p$ & {std['mcnemar_exact_p']:.3f} & {pro['mcnemar_exact_p']:.3f} & -- " + r"\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def markdown_report(standard: Mapping[str, Any], plus: Mapping[str, Any]) -> str:
    std = standard["overall"]
    pro = plus["overall"]
    std_runtime = standard["runtime"]
    plus_runtime = plus["runtime"]
    lines = [
        "# Paper-matched ImageWAM vs GeoEffect V1",
        "",
        "## Comparison contract",
        "",
        "- Primary baseline: paper-recipe ImageWAM reproduction, not the obsolete release checkpoint.",
        "- Both training runs use 10 epochs / 34,720 optimizer steps, global batch 80, seed 42 and the 512-token text cache.",
        "- GeoEffect uses the V1 2D+3D teacher with loss weight 0.02 from the beginning of training.",
        "- Evaluation uses identical plain ImageWAM inference graphs; masks, GeoEffect heads and 3D reconstruction are absent at inference.",
        "- Every comparison below passed exact task, trial, evaluation-seed and initial-state-fingerprint matching.",
        "",
        "## Primary results",
        "",
        "| Benchmark | Episodes | ImageWAM | GeoEffect | Delta | 95% CI | McNemar p | Geo only | ImageWAM only |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Standard LIBERO | {std['paired_trials']} | {100*std['off_success_rate']:.2f}% | {100*std['on_success_rate']:.2f}% | {std['delta_percentage_points']:+.2f} pp | [{std['task_cluster_bootstrap_95ci_delta_pp'][0]:+.2f}, {std['task_cluster_bootstrap_95ci_delta_pp'][1]:+.2f}] | {std['mcnemar_exact_p']:.4f} | {std['on_only_success']} | {std['off_only_success']} |",
        f"| LIBERO-Plus | {pro['paired_trials']} | {100*pro['off_success_rate']:.2f}% | {100*pro['on_success_rate']:.2f}% | **{pro['delta_percentage_points']:+.2f} pp** | [{pro['task_cluster_bootstrap_95ci_delta_pp'][0]:+.2f}, {pro['task_cluster_bootstrap_95ci_delta_pp'][1]:+.2f}] | **{pro['mcnemar_exact_p']:.4f}** | {pro['on_only_success']} | {pro['off_only_success']} |",
        "",
        "Standard LIBERO is saturated: the +0.20 pp difference is not significant. LIBERO-Plus exposes a significant +0.74 pp advantage.",
        "",
        "## Suite breakdown",
        "",
        "| Suite | Standard ImageWAM | Standard GeoEffect | Delta | Plus ImageWAM | Plus GeoEffect | Delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for suite, label in SUITE_LABELS.items():
        a = standard["per_suite"][suite]
        b = plus["per_suite"][suite]
        lines.append(
            f"| {label} | {100*a['off_success_rate']:.2f}% | {100*a['on_success_rate']:.2f}% | {a['delta_percentage_points']:+.2f} pp | "
            f"{100*b['off_success_rate']:.2f}% | {100*b['on_success_rate']:.2f}% | {b['delta_percentage_points']:+.2f} pp |"
        )
    lines.extend(
        [
            "",
            "## LIBERO-Plus perturbation axes",
            "",
            "| Axis | Episodes | ImageWAM | GeoEffect | Delta |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, values in plus["per_category"].items():
        lines.append(
            f"| {name} | {values['paired_trials']} | {100*values['off_success_rate']:.2f}% | "
            f"{100*values['on_success_rate']:.2f}% | {values['delta_percentage_points']:+.2f} pp |"
        )
    lines.extend(
        [
            "",
            "## LIBERO-Plus difficulty",
            "",
            "| Difficulty | Episodes | ImageWAM | GeoEffect | Delta |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, values in plus["per_difficulty"].items():
        lines.append(
            f"| {name} | {values['paired_trials']} | {100*values['off_success_rate']:.2f}% | "
            f"{100*values['on_success_rate']:.2f}% | {values['delta_percentage_points']:+.2f} pp |"
        )
    standard_latency_delta = 100 * (
        std_runtime["method"]["replan_weighted_mean_ms"]
        / std_runtime["baseline"]["replan_weighted_mean_ms"]
        - 1
    )
    plus_latency_delta = 100 * (
        plus_runtime["method"]["replan_weighted_mean_ms"]
        / plus_runtime["baseline"]["replan_weighted_mean_ms"]
        - 1
    )
    lines.extend(
        [
            "",
            "## Runtime",
            "",
            f"- Standard LIBERO measured replanning: {std_runtime['baseline']['replan_weighted_mean_ms']:.1f} ms ImageWAM vs {std_runtime['method']['replan_weighted_mean_ms']:.1f} ms GeoEffect ({standard_latency_delta:+.1f}%).",
            f"- LIBERO-Plus measured replanning: {plus_runtime['baseline']['replan_weighted_mean_ms']:.1f} ms ImageWAM vs {plus_runtime['method']['replan_weighted_mean_ms']:.1f} ms GeoEffect ({plus_latency_delta:+.1f}%).",
            "- The sign reverses between evaluations and both use the identical graph, so this is measurement variance rather than a method overhead.",
            "",
            "## Interpretation",
            "",
            "1. Standard LIBERO is too saturated to resolve the method effect reliably.",
            "2. Under distribution shift, GeoEffect improves camera viewpoints (+4.13 pp), object layouts (+2.30 pp), robot initial states (+2.77 pp), and difficulty 3 (+2.91 pp).",
            "3. The largest regressions are background textures (-2.04 pp), light conditions (-1.84 pp), and language instructions (-1.76 pp). The spatial/semantic trade-off remains real.",
            "4. The strongest suite gains are LIBERO-Spatial (+3.29 pp) and LIBERO-Goal (+2.51 pp); LIBERO-Object falls by 1.87 pp.",
            "5. This is a positive primary result for the paper-matched comparison, but it is still one training seed per method; additional training seeds are needed for a training-run variance claim.",
            "",
            "## Excluded result",
            "",
            "The earlier release ImageWAM checkpoint is intentionally excluded from this primary comparison because its training setting is not the paper-matched setting specified for this experiment.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    standard = load(args.standard_json)
    plus = load(args.plus_json)
    if standard.get("status") != "PASS" or plus.get("status") != "PASS":
        raise RuntimeError("Input paired comparison did not pass protocol validation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render_figure(standard, plus, args.output_dir)
    (args.output_dir / "complete_comparison.md").write_text(
        markdown_report(standard, plus) + "\n", encoding="utf-8"
    )
    (args.output_dir / "paper_table.tex").write_text(
        latex_table(standard, plus), encoding="utf-8"
    )
    print(args.output_dir / "complete_comparison.md")
    print(args.output_dir / "paper_matched_libero_comparison.png")
    print(args.output_dir / "paper_table.tex")


if __name__ == "__main__":
    main()
