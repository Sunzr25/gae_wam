<!-- Copyright 2026 Zhirui Sun. SPDX-License-Identifier: MIT -->
<div align="center">

# Gae-WAM

### Aligning Visual and Action Predictions<br>through Geometric Action Effects

**Zhirui Sun** · **Qin Wan** · **Xulong Bai** · **Chubin Zhang** · **Jianan Wang** · **Yansong Tang**

Tsinghua University · Astribot

[Paper](https://sunzr25.github.io/GaeWAM/downloads/paper.pdf) · [Project Page](https://sunzr25.github.io/GaeWAM/) · [Demo](https://sunzr25.github.io/GaeWAM/#demonstrations) · [Method](#method) · [Results](#results) · [Quick start](#quick-start) · [Citation](#citation)

</div>

<p align="center">
  <a href="https://sunzr25.github.io/GaeWAM/">
    <img src="https://sunzr25.github.io/GaeWAM/assets/overview.webp" width="1000" alt="Gae-WAM overview: object change connects visual and action predictions through a shared geometric action effect.">
  </a>
</p>

**Object change is a shared description of what a robot predicts and how it acts.** A world action model predicts a future observation and an action chunk from the same scene transition, but the two predictions live in different spaces. Gae-WAM gives them a common target: the target object's camera-relative projection change and its estimated displacement in a world frame. Supervision on this *geometric action effect* is training-only — deployment stays action-only, with no extra teacher, future-image sampling, or effect head.

This repository is the research code and results archive for the paper: model, training and evaluation entry points, configs, ablations, and result JSONs. It does **not** ship checkpoints, base model weights, training data, teacher caches, or simulator assets.

## Method

<p align="center">
  <img src="https://sunzr25.github.io/GaeWAM/assets/architecture.webp" width="1000" alt="Gae-WAM architecture: a shared geometric action-effect reference grounds the visual and action branches, with an explicit cross-branch consistency term.">
</p>

1. **Shared geometric reference.** From paired current and endpoint observations, target masks, and calibrated views, build the target's 2D centroid and area change together with its 3D displacement in a common world frame.
2. **Two-sided grounding.** A scene-conditioned head estimates the same effect from the predicted image endpoint; a second head estimates it from the predicted action chunk. Both branches are scored in one geometric space.
3. **Cross-branch consistency.** An explicit edit–action agreement couples the two estimates during joint training. All added components are dropped at inference, so the deployment inputs and action-generation procedure are unchanged from the base ImageWAM model.

## Results

### LIBERO and LIBERO-Plus

Training seed 42, final step 34,720. Seeds 42/43/44 are **evaluation** seeds, not independent trainings. Each cell reports successes over three evaluation seeds.

| Method | LIBERO | LIBERO-Plus |
|---|---:|---:|
| ImageWAM | 2938 / 3000 (97.93%) | 24165 / 30090 (80.31%) |
| **Gae-WAM (2D+3D)** | **2943 / 3000 (98.10%)** | **24428 / 30090 (81.18%)** |
| Grounding-only | 2945 / 3000 (98.17%) | 24263 / 30090 (80.63%) |
| DirectAlign | 2925 / 3000 (97.50%) | 24360 / 30090 (80.96%) |
| FullAlign | 2930 / 3000 (97.67%) | 24330 / 30090 (80.86%) |
| 2D-only | 2926 / 3000 (97.53%) | 24287 / 30090 (80.71%) |

Gae-WAM improves LIBERO-Plus aggregate success by about **0.87 pp** over ImageWAM. Gains are not uniform across the seven perturbation axes, and negative results are retained in the released JSONs.

### RoboTwin 2.0

Clean-only training; 50 tasks × 100 rollouts per setting. Historical expert admission can affect which scenes were accepted, so episodes are not guaranteed to pair one-to-one across evaluations.

| Setting | Eval seed | ImageWAM Clean | Gae-WAM Clean | ImageWAM Random | Gae-WAM Random |
|---|---:|---:|---:|---:|---:|
| Original recipe | 43 | 4101 / 5000 (82.02%) | 4201 / 5000 (84.02%) | 858 / 5000 (17.16%) | 738 / 5000 (14.76%) |
| I1 vs E3, 30k | 42 | 4010 / 5000 (80.20%) | 4072 / 5000 (81.44%) | 666 / 5000 (13.32%) | 651 / 5000 (13.02%) |

Gae-WAM is stronger under clean conditions and slightly weaker under random conditions in the 30k comparison; both results are kept as recorded.

<p align="center">
  <img src="https://sunzr25.github.io/GaeWAM/assets/rollouts.webp" width="1000" alt="Qualitative rollouts on LIBERO and RoboTwin, comparing ImageWAM and Gae-WAM.">
</p>

### Real-world Astribot S1

Four tasks, eight single-task models (ImageWAM and Gae-WAM per task). Open-loop accuracy is reported; a closed-loop success table is not claimed.

| Task | Demonstrations | Train / held-out |
|---|---:|---:|
| Basketball into basket | 898 | 848 / 50 |
| Fold towel | 978 | 928 / 50 |
| Pen holder | 799 | 749 / 50 |
| Gift packing | 1060 | 1010 / 50 |

<p align="center">
  <img src="https://sunzr25.github.io/GaeWAM/assets/real-world.webp" width="1000" alt="Real-world Astribot S1 setup and task images.">
</p>

### Additional studies

Prior variants are also archived: **GT-3D displacement** reaches 978/1000 (97.80%) on LIBERO and 8189/10030 (81.65%) on LIBERO-Plus, while **Mask-ImageWAM** reaches 846/1000 (84.60%) and 6286/10030 (62.67%) under its recorded action-only protocol.

## Repository layout

| Path | Contents |
|---|---|
| [`src/gae_wam/`](src/gae_wam) | Model, geometric effect heads, datasets, trainer, runtime |
| [`configs/`](configs) | Training, evaluation, data, and model configs |
| [`experiments/`](experiments) | LIBERO and RoboTwin evaluation entry points, policy interfaces |
| [`scripts/`](scripts) | Training/eval launchers, analysis, geometry, masks, deployment |
| [`results/`](results) | Aggregated results, per-seed JSONs, result catalog |
| [`artifacts/`](artifacts) | Reports, diagnostics, paired statistics, deployment checks |
| [`docs/`](docs) | Design notes and experiment documentation |
| [`tests/`](tests) | Regression tests for modules added by this work |
| [`experiments_archive/`](experiments_archive) | Per-run configs, normalization stats, frozen code snapshots |

The Python package is `gae_wam`. Historical names — `ImageWAM` / `imagewam`, `EffectWAM`, `GeoEffect` / `geoeffect`, `2D+3D` — are retained in source, configs, and result records to preserve experiment identity. Detailed documentation under `docs/` is currently in Chinese.

## Quick start

No GPU, checkpoint, or dataset is needed to inspect and check the archive:

```bash
unzip gae_wam.zip && cd gae_wam
python -m json.tool results/summary.json
python scripts/analysis/verify_gae_wam_archive_20260925.py --root .
```

The self-check validates the released tables: 36 formal LIBERO / LIBERO-Plus groups, 198,540 rollouts, and 3,006 detailed rows.

Training and evaluation require FLUX.2 base models, an ActionDiT initialization, prepared LIBERO / LIBERO-Plus / RoboTwin data, teacher caches, and the simulator stack. Entry points are listed in the paper and in [`scripts/flux2/`](scripts/flux2); paths in the configs are anonymized placeholders (`/data/...`) and must be mapped to your own filesystem before running.

## Demo

<p align="center">
  <a href="https://sunzr25.github.io/GaeWAM/#demonstrations">
    <img src="https://sunzr25.github.io/GaeWAM/assets/video-poster.webp" width="900" alt="Gae-WAM real-world demonstration video">
  </a>
</p>

See the [project page](https://sunzr25.github.io/GaeWAM/#demonstrations) for the full demonstration video and interactive figures.

## Citation

If you find Gae-WAM useful in your research, please cite:

```bibtex
@misc{sun2026gaewam,
  title  = {Gae-WAM: Aligning Visual and Action Predictions through Geometric Action Effects},
  author = {Sun, Zhirui and Wan, Qin and Bai, Xulong and Zhang, Chubin and Wang, Jianan and Tang, Yansong},
  year   = {2026},
  note   = {Project page: https://sunzr25.github.io/GaeWAM/}
}
```

## Acknowledgments and license

Built on the **ImageWAM** framework, with code and assets from **FLUX.2**, **Qwen**, **LIBERO**, **LIBERO-Plus**, **RoboTwin 2.0**, and the other projects vendored under [`third_party/`](third_party). Third-party code retains its original authorship and license terms; nothing is relicensed here. The Astribot data and robot interfaces follow their respective agreements.

Gae-WAM additions and modifications are released under the [MIT License](LICENSE).
