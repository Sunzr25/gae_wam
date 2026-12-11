# LIBERO Training Contract Audit (2026-08-31)

## Scope

This audit covers every executed paper-scale LIBERO training run currently present under
`/data/user/gae_wam/ImageWAM/runs/libero-*` with a resolved `config.yaml` and either
a training log or a checkpoint. Preflight-only directories, failed duplicate
`libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r1`, unstarted branch configurations,
and the externally released ImageWAM checkpoint are not treated as local training runs.

Evidence sources are the per-run resolved configs, retained training logs/checkpoints,
the launcher configuration, and the persistent training virtual environment. Values marked
`artifact gap` were not serialized at launch and therefore cannot be reconstructed exactly.

## Contract table

The short labels below correspond, in order, to these exact run IDs:
`libero-imagewam-paper-repro-e10-seed42-r1`,
`libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1`,
`libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2`,
`libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1`,
`libero-geoeffect-paper-matched-e10-lw0p01-seed42-r1`,
`libero-geoeffect-paper-matched-e10-lw0p05-seed42-r1`,
`libero-geoeffect-v3-shared-prefix-e10-seed42-r1`,
`libero-geoeffect-v3-staged-v1teacher-e10-lw0p02-seed42-r1`,
`libero-geoeffect-v3-1-heads-prefix-e10-seed42-r1`,
`libero-geoeffect-v3-1-gradient-coupling-e10-lw0p02-seed42-r1`, and
`libero-geoeffect-v3-fast-from-start-e10-lw0p02-seed42-r1`.

| Run | Git commit | GPU model | GPU count | CUDA version | PyTorch | NCCL | FlashAttention / xFormers | Precision | Seed | Qwen context / cache | Dataset path / version | Dataset size | Per-GPU batch | Grad accum | Optimizer | Learning rate | Scheduler | Warmup | Weight decay | Epochs | Optimizer steps | Augmentation | Action-DiT init | FLUX init | Resume checkpoint |
|---|---|---:|---:|---|---|---|---|---|---:|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---|---|---|
| ImageWAM paper repro | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | PyTorch build/runtime `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / `flux2_qwen3_cache_4b_len512` | LIBERO MuJoCo `3.3.2`, four LeRobot-v2 no-noop roots³ | 277,713 samples; 1,712 episodes | 10 | 1 | AdamW, betas=(0.9,0.95), DeepSpeed ZeRO-1 | 1e-4 | linear warmup → cosine, eta_min=1e-6 | 1,736 (5%) | 0.01 | 10 | 34,720 | A0 | A-DiT | FLUX-4B | none |
| GeoEffect V1 2D+3D, λ=.02 | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | AdamW (0.9,0.95), ZeRO-1 | 1e-4 | linear → cosine, eta_min=1e-6 | 1,736 | 0.01 | 10 | 34,720 | A1 | A-DiT | FLUX-4B | none |
| GeoEffect 2D-only, λ=.02 | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | AdamW (0.9,0.95), ZeRO-1 | 1e-4 | linear → cosine, eta_min=1e-6 | 1,736 | 0.01 | 10 | 34,720 | A1 | A-DiT | FLUX-4B | none |
| DirectAlign, λ=.02 | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | AdamW (0.9,0.95), ZeRO-1 | 1e-4 | linear → cosine, eta_min=1e-6 | 1,736 | 0.01 | 10 | 34,720 | A0 | A-DiT | FLUX-4B | none |
| GeoEffect V1 2D+3D, λ=.01 | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | AdamW (0.9,0.95), ZeRO-1 | 1e-4 | linear → cosine, eta_min=1e-6 | 1,736 | 0.01 | 10 | 34,720 | A1 | A-DiT | FLUX-4B | none |
| GeoEffect V1 2D+3D, λ=.05 | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | AdamW (0.9,0.95), ZeRO-1 | 1e-4 | linear → cosine, eta_min=1e-6 | 1,736 | 0.01 | 10 | 34,720 | A1 | A-DiT | FLUX-4B | none |
| V3 shared ImageWAM-only prefix | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | AdamW (0.9,0.95), ZeRO-1 | 1e-4 | same 34,720-step schedule | 1,736 | 0.01 | 10-epoch budget | 6,944 prefix steps (global schedule preserved) | A1 | A-DiT | FLUX-4B | none |
| V3 hard-off staged continuation | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | restored AdamW/ZeRO-1 state | 1e-4 schedule peak; no restart | restored linear→cosine schedule | restored; already passed at resume | 0.01 | 10 total | resume global step 6,944 → 34,720 | A1 | A-DiT | FLUX-4B | full state `geoeffect_v3_shared_prefix_step006944` |
| V3.1 heads-only prefix | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | AdamW (0.9,0.95), ZeRO-1 | 1e-4 | same 34,720-step schedule | 1,736 | 0.01 | 10-epoch budget | 3,472 prefix steps (global schedule preserved) | A1 | A-DiT | FLUX-4B | none |
| V3.1 gradient-coupling continuation | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | restored AdamW/ZeRO-1 state | 1e-4 schedule peak; no restart | restored linear→cosine schedule | restored; resume during cosine phase | 0.01 | 10 total | resume global step 3,472 → planned 34,720 | A1 | A-DiT | FLUX-4B | full state `geoeffect_v3_1_heads_prefix_step003472` |
| Fast-V3 from-start | `2d9774b` + dirty working tree; exact diff **artifact gap** | A800-SXM4-80GB¹ | 8 | `12.6`; NCCL build `12.4` | `2.6.0+cu126` | `2.21.5+cuda12.4` | not installed² | bf16 | 42 | 512 / same cache | same LIBERO 3.3.2 roots³ | 277,713; 1,712 ep. | 10 | 1 | AdamW (0.9,0.95), ZeRO-1 | 1e-4 | linear → cosine, eta_min=1e-6 | 1,736 | 0.01 | 10 | planned 34,720 | A1 | A-DiT | FLUX-4B | none |

### Abbreviations and exact shared paths

- **A0 (published ImageWAM augmentation):** probability 0.65; types
  `[corrupt_only, color_only, both, both]`; color jitter
  `(brightness=.3, contrast=.3, saturation=.25, hue=.04)`; gamma `[.8,1.25]`;
  Gaussian noise std `.015`; random resized crop scale `[.92,1.0]` with preserved
  aspect ratio; rotation `±8°`; exposure `[-.25,.25] EV`.
- **A1:** A0 plus `geometry_consistent_spatial: true`, synchronizing spatial
  augmentation with geometry-derived supervision.
- **Dataset roots³:**
  `libero_spatial_no_noops_lerobot`, `libero_object_no_noops_lerobot`,
  `libero_goal_no_noops_lerobot`, and `libero_10_no_noops_lerobot`, all under
  `/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/`.
- **Qwen cache:**
  `/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/flux2_qwen3_cache_4b_len512`.
- **A-DiT:**
  `/data/user/gae_wam/ImageWAM/checkpoints/action_dit_flux2_4b_libero_init.pt`.
- **FLUX-4B:**
  `/data/user/gae_wam/ImageWAM/checkpoints/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors`.

## Audit qualifications

1. **Git provenance is incomplete.** All runs resolve to the repository base commit
   `2d9774b160291c719ac048e033baa548b6ff7c05`, but GeoEffect was implemented in a dirty,
   uncommitted working tree and no per-run patch/snapshot was stored. The exact source state
   for an old run therefore cannot be reconstructed from its artifacts alone.
2. **GPU model was not serialized per run.** Launch logs prove eight local ranks and the
   jobs used the A800-SXM4-80GB allocation pool, but the run artifacts do not contain an
   `nvidia-smi` inventory. GPU count is directly evidenced; the model field relies on the
   platform allocation rather than a per-run hardware manifest.
3. **Environment freeze is incomplete.** Training logs directly record PyTorch
   `2.6.0+cu126` and NCCL `2.21.5+cuda12.4`. The persistent venv currently has neither
   `flash-attn` nor `xformers`, but no per-run `pip freeze` was saved. Thus “not installed”
   is strongly supported by the persistent environment and configs, not an immutable launch
   snapshot.
4. **The comparable completed paper runs are otherwise aligned.** They share dataset,
   sample count, global batch 80, seed 42, initialization checkpoints, precision, optimizer,
   LR schedule, warmup, weight decay, and total optimizer budget. The intended method or
   ablation objective and geometry-synchronized augmentation flag are the meaningful
   differences.

¹ GPU model qualification is explained above. ² Environment qualification is explained
above. ³ Dataset paths are expanded above.
