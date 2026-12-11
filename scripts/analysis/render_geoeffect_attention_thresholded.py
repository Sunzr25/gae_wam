#!/usr/bin/env python3
"""Re-render saved paired attention with shared display-only thresholds (CPU)."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, TwoSlopeNorm
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "artifacts/reports/geoeffect_action_attention_20260909"
ARMS = ("imagewam", "geoeffect")
PHASES = ("no_effect_approach", "contact_onset", "active_manipulation", "placement_late_effect")
PHASE_NAMES = ("Approach", "Contact onset", "Manipulation", "Placement")


def upscale(value):

    return np.concatenate([
        np.asarray(Image.fromarray(value[:, start:start+14].astype(np.float32)).resize((224, 224), Image.Resampling.BILINEAR))
        for start in (0, 14)
    ], axis=1)


def main(source):
    manifest = json.loads((source / "source_manifest.json").read_text())
    with (source / "paired_attention_metrics.csv").open() as f:
        metrics = {row["identity_id"]: row for row in csv.DictReader(f)}
    maps = {}
    for sample in manifest["samples"]:
        sid = sample["identity_id"]
        maps[sid] = {}
        for arm in ARMS:
            with np.load(source / arm / f"{sid}.npz") as payload:
                avg = payload["maps"].astype(np.float64).mean((0, 1, 2))
            maps[sid][arm] = avg / avg.sum()
    pooled = np.concatenate([maps[s["identity_id"]][a].ravel() for s in manifest["samples"] for a in ARMS])
    differences = np.concatenate([np.abs(maps[s["identity_id"]]["geoeffect"] - maps[s["identity_id"]]["imagewam"]).ravel() for s in manifest["samples"]])
    selected = [next(s for s in manifest["samples"] if s["suite"] == suite and s["task_id"] == 0 and s["phase"] == phase)
                for suite, phase in zip(("libero_spatial", "libero_object", "libero_goal", "libero_10"), PHASES)]
    out = source / "thresholded"
    out.mkdir(exist_ok=True)
    settings = {"scope": "Display only: no inference, source-array edits, or statistics changes", "source_manifest": str(source / "source_manifest.json"),
                "selection": [s["identity_id"] for s in selected], "threshold_population": "All 160 observations x both methods x all 14x28 RGB patch probabilities; shared threshold, not per-model/per-image/per-camera quantiles",
                "normalization": "P(patch | all RGB tokens), unchanged from original figure; no renormalization after thresholding",
                "difference": "GeoEffect minus ImageWAM before any threshold; symmetric display threshold on absolute difference", "versions": {}}
    vmax = max(float(maps[s["identity_id"]][a].max()) for s in selected for a in ARMS)
    dmax = max(float(abs(maps[s["identity_id"]]["geoeffect"] - maps[s["identity_id"]]["imagewam"]).max()) for s in selected)
    norm, dnorm = PowerNorm(.5, vmin=0, vmax=vmax), TwoSlopeNorm(vmin=-dmax, vcenter=0, vmax=dmax)
    plt.rcParams.update({"font.size": 10})
    for quantile in (90, 95):
        threshold = float(np.percentile(pooled, quantile))
        diff_threshold = float(np.percentile(differences, quantile))
        settings["versions"][str(quantile)] = {"attention_threshold": threshold, "absolute_difference_threshold": diff_threshold, "vmax": vmax, "difference_vmax": dmax}
        fig, axes = plt.subplots(4, 4, figsize=(20, 12.4))
        for ri, sample in enumerate(selected):
            sid = sample["identity_id"]
            with np.load(source / "inputs" / sid / "input.npz") as inp:
                rgb, mask = inp["rgb"], inp["mask"].copy()
                for vi, valid in enumerate(inp["mask_valid"]):
                    if not valid:
                        mask[:, vi*224:(vi+1)*224] = 0
            for ci, ax in enumerate(axes[ri]):
                ax.imshow(rgb)
                if ci in (1, 2):
                    arm = ARMS[ci-1]
                    dense = upscale(maps[sid][arm])

                    im = ax.imshow(dense, cmap="magma", norm=norm, alpha=np.where(dense >= threshold, .78, 0.0), interpolation="nearest")
                    mass = float(metrics[sid][f"{arm}_rgb_mass"])
                    target = float(metrics[sid][f"{arm}_target_given_valid_rgb"])
                    ax.set_title(f"{'ImageWAM' if arm=='imagewam' else 'GeoEffect'}: target {target:.1%}\nRGB attention mass {mass:.1%}")
                elif ci == 3:
                    dense = upscale(maps[sid]["geoeffect"] - maps[sid]["imagewam"])
                    dim = ax.imshow(dense, cmap="coolwarm", norm=dnorm, alpha=np.where(np.abs(dense) >= diff_threshold, .78, 0.0), interpolation="nearest")
                    ax.set_title("GeoEffect - ImageWAM\nRed: more; blue: less")
                else:
                    ax.set_title(f"{sample['suite']} / task {sample['task_id']:02d}\n{PHASE_NAMES[ri]}")
                if mask.any() and not mask.all():
                    ax.contour(mask, levels=[.5], colors=["#35ed9e"], linewidths=.65)
                ax.axvline(223.5, color="white", lw=.7)
                ax.set_xlim(-.5, 447.5); ax.set_ylim(223.5, -.5); ax.axis("off")
            axes[ri, 0].text(0, -.05, sample["language"], transform=axes[ri, 0].transAxes, fontsize=7.5, wrap=True, va="top")
        fig.suptitle(f"ImageWAM vs GeoEffect V1 | Dual-view attention | Shared Q{quantile} display threshold", fontsize=17, y=.99)
        fig.text(.5, .02, f"Weak overlays are transparent: attention < {threshold:.6f}; absolute difference < {diff_threshold:.6f}.\nThresholds pooled over all 160 observations and both methods; same threshold and color scale for both models and both views.\nTitles report original unthresholded metrics. No re-normalization after thresholding. Green = offline SAM3 target mask, not input.\nBilinear display within each camera, native 14 x 28 token grid. Attention is not causal attribution.", ha="center", fontsize=9)
        fig.subplots_adjust(left=.01, right=.99, top=.92, bottom=.18, hspace=.38, wspace=.06)
        ca = fig.add_axes([.28, .115, .28, .012]); fig.colorbar(im, cax=ca, orientation="horizontal", label="P(RGB patch | RGB attention), same original color scale")
        ca = fig.add_axes([.68, .115, .22, .012]); fig.colorbar(dim, cax=ca, orientation="horizontal", label="Signed change in conditional patch probability")
        fig.savefig(out / f"attention_comparison_q{quantile}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"Q{quantile}: attention >= {threshold:.6f}; |difference| >= {diff_threshold:.6f}")
    (out / "display_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    (out / "README_ZH.md").write_text(
        "# 双视角 attention：提高显示阈值\n\n"
        "保留外部相机和腕部相机的拼接布局，以及原来的四个固定示例。只改变透明度，不改变 attention 数值或统计。\n\n"
        "- `attention_comparison_q90.png`：以全部 160 个观测、两个模型的原生 RGB 条件概率合并分布的第 90 百分位为阈值。\n"
        "- `attention_comparison_q95.png`：更严格的第 95 百分位版本。\n"
        "- 阈值跨模型、跨图像、跨相机共享；不是每张图各选前 10%/5%，每个面板实际保留比例可不同。\n"
        "- 小于阈值的覆盖层透明，直接显示原 RGB；不将保留部分重新归一化。两档使用相同的原始色标上限。\n"
        "- 差异由未阈值化的原始 map 相减，再对绝对差异取共享阈值；正负变化同等处理。\n"
        "- 空间插值仅用于展示（两相机边界不跨界插值），不增加原生 14×28 attention 的定位精度。\n"
        "- 标题中的目标占比和 RGB attention 质量仍是原始完整值；不把阈值图当成新的模型性能证据。\n\n"
        "复现：`python scripts/analysis/render_geoeffect_attention_thresholded.py`（CPU，无需新推理）。具体阈值见 `display_settings.json`。\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT)
    main(parser.parse_args().source)
