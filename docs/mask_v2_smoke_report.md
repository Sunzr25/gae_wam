# Mask-ImageWAM V2 Smoke Report

Date: 2026-07-16

## Scope

- Task: `pick up the milk and place it in the basket`
- Suite/episode: `libero_object_no_noops_lerobot`, episode 273
- Frames: 150, both external and wrist cameras
- Hardware: one NVIDIA A800 80GB
- Store: `/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_sam3_masks_v2_smoke_milk`

## Results

- Processed episodes: 1
- Valid fraction over processed frame-camera pairs: 1.000
- Endpoint pair valid fraction: 1.000
- Low-quality target count: 0
- External chosen alias: `milk carton`, seed frame 0, valid fraction 1.000
- Wrist chosen alias: `red and white milk carton`, seed frame 74, valid fraction 1.000
- The external specific alias first succeeded at frame 112 and covered 0.740, so the
  ordered fallback policy selects the generic alias. The wrist specific alias covers
  1.000 and is selected before its generic fallback.

The aligned V1/V2 renderer checked 12 evenly spaced frame-camera examples. The mask
remained on the red-and-white milk carton during approach, grasp, transport, close-up,
and placement; no basket or neighboring object contamination was observed.

Artifacts:

- Random V2 grid: `smoke_grid.png`
- Aligned comparisons: `v1_v2_comparison/`
- Comparison index: `v1_v2_comparison/index.json`
- Numeric audit: `audit.json`

## Remaining Gate

This smoke validates the official SAM3 API, adaptive seed retry, alias fallback,
per-target gating, output schema, audit, and comparison renderer for one high-frequency
V1 failure. It does not replace the 18-task, 36 episode-camera V2 pilot. Full generation
must wait for the unattended pilot audit acceptance file.
