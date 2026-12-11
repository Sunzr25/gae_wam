# Mask-ImageWAM V2.3 Repair Execution

## Frozen Inputs

- V2.2 base store: `libero_sam3_masks_v2_2_final_8gpu/merged`
- V2.2 audit: 1,712/1,712 episodes complete, 196 low-quality prompts in 193 episodes
- Repair scope: 23 tasks, 961 episodes, 1,922 episode-camera outputs
- Diagnostic scope: 42 episodes, including 19 failures and 23 passing controls
- V2.2 is read-only. V2.3 is built into a new store by task-level overlay.

## 1. Eight-GPU Diagnostic

The launcher contains all default paths and environment variables:

```bash
bash scripts/mask/run_libero_sam3_v2_3_diagnostic_8gpu.sh
```

It regenerates the frozen failure selector, launches eight resumable shards, merges
the diagnostic subset, and writes `audit.json`. Expected progress is 84
episode-camera outputs:

```bash
python scripts/mask/check_libero_sam3_progress.py \
  --output-root /data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_sam3_masks_v2_3_diagnostic_8gpu \
  --expected-episode-cameras 84
```

The first V2.3 diagnostic completed all 42 episodes but retained six target-level
failures. V2.3.1 fixed five; V2.3.2 fixes the remaining stove-knob wrong-object
case. The accepted prompt map is:

```bash
configs/mask/libero_sam3_prompts_v2_3_2.json
```

The V2.3.1 regression covered 12 episodes and 24 episode-camera outputs. The
V2.3.2 stove regression adds the former failure and one passing control. Its
visual audit and SHA-bound acceptance gate are in
`artifacts/mask_v2_3_2_stove_audit/`. The repair launcher enforces this gate.

## 2. Eight-GPU Repair

```bash
bash scripts/mask/run_libero_sam3_v2_3_repair_8gpu.sh
```

The output is intentionally an incomplete global store because only the 23 repair
tasks are regenerated. All 961 selected episodes must nevertheless be complete:

```bash
python scripts/mask/check_libero_sam3_progress.py \
  --output-root /data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_sam3_masks_v2_3_repair_8gpu \
  --expected-episode-cameras 1922
```

The shard stores resume only when the checkpoint, prompt SHA, V3 algorithm version,
thresholds, and geometry match. A mismatch stops instead of mixing generations.

## 3. Build and Strict Audit

```bash
bash scripts/mask/build_libero_sam3_v2_3_final.sh
```

The builder copies the complete V2.2 store, replaces every episode belonging to the
23 repair tasks, records checksums in `provenance.json`, and publishes atomically to:

```text
/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_sam3_masks_v2_3_final/merged
```

It then enforces a complete-store audit. Success requires zero missing prompt stats,
zero low-quality prompts, and endpoint-pair validity of at least 0.85. The stricter
scientific comparison is against the frozen V2.2 endpoint value, 0.9770; any
regression must be visually explained before training.

## 4. Training

Only point training at the final merged store after the strict audit passes. The
Qwen/dataset context length remains 512; do not reuse a 128-token reproduction cache.

```bash
export MASK_SIDECAR_DIR=/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_sam3_masks_v2_3_final/merged
bash scripts/flux2/run_train_mask_imagewam_libero.sh
```
