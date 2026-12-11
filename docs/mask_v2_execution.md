# Mask-ImageWAM V2 Execution Order

## 1. Eight-GPU Pilot

Run from `/data/user/mask3dimagewam/maskimagewam` on a node where all eight
GPUs are visible:

```bash
bash scripts/mask/run_libero_sam3_v2_pilot_8gpu.sh
```

The single script owns all environment defaults, launches eight shards, resumes
compatible shard stores, merges the 18-task subset, and writes the numeric audit.
It processes one episode per V1-failing task, for 36 episode-camera outputs.

Check progress without opening individual logs:

```bash
python scripts/mask/check_libero_sam3_progress.py \
  --output-root /data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_sam3_masks_v2_pilot_8gpu \
  --expected-episode-cameras 36
```

## 2. Unattended Audit

Provide the audit checklist to the audit agent. The agent must
produce `v2_pilot_acceptance.json` or a blocker report. It compares every processed
V2 episode-camera against aligned V1 frames and may rerun only affected tasks for at
most two prompt iterations.

Do not start full generation from numeric coverage alone. In particular, a valid mask
on a basket, target point, plate, or robot can produce high coverage while being
semantically wrong.

## 3. Full V2 Generation

Only after the acceptance artifact exists and all pilot gates pass:

```bash
bash scripts/mask/run_libero_sam3_v2_final_8gpu.sh
```

The final merged store is expected at:

```text
/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_sam3_masks_v2_final_8gpu/merged
```

The formal launcher keeps strict complete-store merge and audit behavior. Existing
compatible shards are skipped by their `processed` arrays; a changed prompt-map SHA,
checkpoint, algorithm version, or mask threshold stops resume instead of mixing data.

## 4. Mask-ImageWAM Training

After the full store passes audit, set it as `MASK_SIDECAR_DIR` and use the existing
training wrapper. Qwen and dataset context lengths are fixed at 512; the old 128-token
reproduction cache is not accepted.

```bash
export MASK_SIDECAR_DIR=/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_sam3_masks_v2_final_8gpu/merged
bash scripts/flux2/run_train_mask_imagewam_libero.sh
```
