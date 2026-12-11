# Formal LIBERO Mask-ImageWAM, training seed42

This is a new full training run, not a continuation of the old 500-step or
938-step mask policies. No simulator evaluation is attached to this command.

## Frozen protocol

- Parent: `libero-imagewam-paper-repro-e10-seed42-r1/config.yaml`.
- Full EffectWAM comparator: `libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1`.
- Training data: the same Fast-WAM MuJoCo3.3.2 LIBERO, 40 tasks, 1712 demos,
  277713 frames. No extra filtering, validation holdout, or nominal-2000 fill.
- FLUX.2-klein-base-4B + original LIBERO ActionDiT initialization; `resume=null`.
- Seed42; Qwen text length512; the separate dataset `context_len=128` remains
  the parent's value and is NOT the Qwen text length.
- Eight GPUs, per-rank batch10, accumulation1, global batch80.
- Ten epochs = 34720 optimizer steps. AdamW, LR1e-4, weight decay0.01,
  cosine schedule, 5% warmup (1736 steps), BF16, grad norm clip1, ZeRO1.
- Same RGB augmentation including spatial crop and rotation. The existing
  geometry-consistent transform synchronizes masks, without changing RGB
  augmentation or adding geometry inputs.
- Same current/future endpoint layout (t and t+16), camera composition and
  action supervision. Same SAM3 v2.3-final mask sidecar as full EffectWAM.
- Current RGB+mask conditioning; current-mask dropout0.5; RGB+future-mask
  joint latent prediction. Loss = 0.5 RGB + 0.5 mask + 1.0 action.
- No GeoEffect teacher, geometric grounding, agreement, or target tokens.
- Invalid mask views only suppress corresponding mask loss, not data windows
  or native RGB/action supervision.
- Future deployment uses action-only inference with the unknown-mask sentinel;
  this is the local MaskWAM-style adaptation, not an audited official MaskWAM
  reproduction. Oracle-mask evaluation would be a separately labeled protocol.

`parent_child_config_diff.json` contains every resolved configuration difference.
`parents/` retains the actual parent configs. No historical config was modified.

## Code and initialization

The current source is frozen into `source.tar`. Its checksum is consumed by the
launcher before extraction. The exact historical dirty source is unavailable;
the new run does not claim a byte-identical historical implementation.

Only two code changes exist in this packet (`frozen_code_changes.diff`):

1. Preserve CPU/device RNG around the temporary Linear initializers used to
   expand mask IO. RGB slices are copied exactly; mask slices start at zero.
   Extra layer construction therefore cannot perturb subsequent common
   initialization or diffusion noise. Existing isolated mask dropout/noise
   streams remain unchanged.
2. Keep this new run's weights at 5k milestones, final34720 and latest; retain
   latest resumable state. Saving still occurs every1000 steps. Pruning never
   targets any other run, checkpoint, or data directory.

No shared trainer/model file was edited by this preparation.

## Commands

CPU checks:

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_libero_mask_imagewam_seed42_34720_8gpu_20260913.sh preflight
cd artifacts/launch_bundles/libero_mask_imagewam_seed42_20260913_r1/code
CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:src OMP_NUM_THREADS=1 \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q \
  -p no:cacheprovider tests/test_libero_mask_formal_seed42.py \
  tests/test_mask_imagewam.py tests/test_geometry_aligned_augmentation.py
```

Formal training (exactly eight allocated GPUs):

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_libero_mask_imagewam_seed42_34720_8gpu_20260913.sh
```

The retained worker mounts this filesystem at `/intern`, not `/data`.
From the local controller, enqueue with a portable cwd and explicit worker path:

```bash
bash scripts/cluster/gpu_queue.sh enqueue \
  --name libero-mask-imagewam-formal-seed42-34720-20260913-pathfix --cwd /tmp -- \
  bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_libero_mask_imagewam_seed42_34720_8gpu_20260913.sh
```

Only submit once: the run-root existence check rejects duplicate training.
The initial queue descriptor using `/data` failed before script launch;
no model, optimizer step or run directory was created by that failed descriptor.

The run root is:
`/data/user/gae_wam/ImageWAM/runs/libero-mask-imagewam-paper-matched-e10-seed42-20260913-r1`.
Logs are `logs/train.log`; fixed evaluation checkpoint is
`checkpoints/weights/step_034720.pt`. The command refuses an existing run root,
does not auto-resume or retry, and never starts simulator evaluation.

CPU regression: 27 tests passed (`cpu_tests.log`, `cpu_tests.xml`). Real-data
sample checks and actual training launch state are recorded separately; tests
alone are not a claim that the 4B training has completed.
