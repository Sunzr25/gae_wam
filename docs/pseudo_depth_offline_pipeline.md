# Offline weak pseudo-depth pipeline

## Readiness audit

The four local LIBERO LeRobot stores contain:

- 277,713 frames;
- two 512x512 RGB videos per frame;
- 1,712 episodes;
- the exact dataset order used by `configs/data/libero_2cam.yaml`:
  spatial, object, goal, then LIBERO-10.

The official Transformers-format
`depth-anything/Depth-Anything-V2-Small-hf` checkpoint is available locally at:

```text
/data/user/gae_wam/ImageWAM/checkpoints/depth_anything/
  Depth-Anything-V2-Small-hf
```

It contains `config.json`, `preprocessor_config.json`, and a 99,173,660-byte
`model.safetensors`. The generator still uses `local_files_only=true`: it never
downloads weights and fails before decoding RGB or creating output if this
directory is missing or incomplete.

The project environment at
`/data/user/mask3dimagewam/.target3d_venv/bin/python` already contains
PyAV and Transformers. Model loading, source discovery, and a real CPU
inference smoke have now been exercised.

## What pseudo-depth is—and is not

Pseudo-depth is a low-weight, training-only relative-depth prior. It is not:

- sensor depth;
- an input to standard policy inference;
- a requirement for the no-pseudo baseline;
- a dense 3D reconstruction target.

The auxiliary loss normalizes predicted and pseudo depth before comparison, so
a relative monocular depth checkpoint is sufficient. Depth Anything V2's raw
relative output was verified to have **inverse-depth orientation**: larger
values mean closer points. The generator therefore stores its negative so the
supervision has the same near-to-far ordering expected by the target-geometry
loss. Standard inference still uses RGB, camera K/T, language, proprioception,
and persistent sparse 3D tokens—never online depth.

## Every-fourth-frame policy

The default is `--frame-stride 4`. Over 277,713 frames this schedules:

- 69,429 time steps;
- 138,858 RGB images across two cameras;
- approximately 3.24 GiB of sparse float16 predictions at 112x112;
- approximately 12.98 GiB after merging into the dense array shape required by
  `target_geometry_v1`.

Only frames whose **global frame index** is divisible by four are generated.
Other frames are stored as zero with `pseudo_depth_valid=false`; depth is not
held or interpolated across time. Consequently the weak loss applies to about
25% of training frames before the model's configured pseudo-depth dropout.

Shards are assigned by episode to avoid decoding the same MP4 in every worker.
The union of all shards still equals global indices `0,4,8,...`. The old
`frame_index % num_shards` behavior was incorrect when stride and shard count
shared a divisor and has been removed.

## Model gate and dry-run

A valid local model directory must contain:

- `config.json`;
- `preprocessor_config.json`;
- local `.safetensors` or `.bin` weights, or their index file.

No network fallback is allowed. The local model path is:

```bash
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
DATA=/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2
DEPTH_MODEL=/data/user/gae_wam/ImageWAM/checkpoints/depth_anything/Depth-Anything-V2-Small-hf
OUT=/absolute/path/to/libero_pseudo_depth_v2

"${PYTHON}" scripts/geometry/generate_pseudo_depth_sidecar.py generate \
  --dataset-root \
    "${DATA}/libero_spatial_no_noops_lerobot" \
    "${DATA}/libero_object_no_noops_lerobot" \
    "${DATA}/libero_goal_no_noops_lerobot" \
    "${DATA}/libero_10_no_noops_lerobot" \
  --model-path "${DEPTH_MODEL}" \
  --output-dir "${OUT}" \
  --frame-stride 4 \
  --height 112 \
  --width 112 \
  --num-shards 1 \
  --shard-index 0 \
  --dry-run
```

Dry-run validates the model cache, all dataset metadata, both camera keys and
every episode video. It prints the frame/image counts and storage estimate,
but does not load the model, decode videos, or create output.

### Verified dry-run, 2026-07-28

The command above completed successfully against the four real LIBERO stores:

- source shape: 277,713 time steps × 2 RGB cameras;
- every-fourth-frame schedule: 69,429 time steps / 138,858 images;
- model cache, all episode metadata, both camera keys, and every video path:
  present;
- planned output: float16 112×112;
- estimated sparse output: 3.24 GiB;
- estimated dense merged output: 12.98 GiB.

This dry-run preceded the completed production generation described below.

## Verified oriented CPU smoke

On 2026-07-28, real model inference with the inverse-depth sign correction was
run on CPU for two stride-selected frames (`global_frame_index=[0,4]`),
covering both cameras:

```bash
"${PYTHON}" scripts/geometry/generate_pseudo_depth_sidecar.py generate \
  --dataset-root \
    "${DATA}/libero_spatial_no_noops_lerobot" \
    "${DATA}/libero_object_no_noops_lerobot" \
    "${DATA}/libero_goal_no_noops_lerobot" \
    "${DATA}/libero_10_no_noops_lerobot" \
  --model-path "${DEPTH_MODEL}" \
  --output-dir "${OUT}-oriented-cpu-smoke" \
  --frame-stride 4 \
  --height 112 \
  --width 112 \
  --batch-frames 1 \
  --max-selected-frames 2 \
  --device cpu
```

The published shard reported `status=complete` and
`next_position=2`. Array checks were:

| Field | Result |
| --- | --- |
| `pseudo_depth` | `float16 [2,2,112,112]` |
| finite | all values finite |
| overall range | `[-8.375, -0.2705078125]` |
| `pseudo_depth_valid` | `bool [2,2]`, 4/4 true |
| per-frame/view standard deviation | approximately `[2.121, 2.435, 2.096, 2.394]` |

The earlier positive-range smoke was the check that exposed the orientation
bug; it is superseded and is not a valid current output. The oriented result
verifies the real decode → processor → Depth Anything → sign correction →
resize → atomic shard path. It is a functional check, not a throughput result.

## Completed eight-shard production run

All eight episode-assigned shards completed and were merged at:

```text
/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/
  libero_pseudo_depth_v1/merged
```

The merged store is `float16 [277713,2,112,112]`. Exactly 69,429 frames are
valid, matching global indices divisible by four, with no partial shards or
coverage gaps. A deterministic 1,024-sample audit reported:

| Check | Result |
| --- | --- |
| finite values | all finite |
| overall range | `[-10.6953125, -0.0]` |
| positive values | none |
| per-camera mean | approximately `[-3.233, -2.115]` |
| per-camera std | approximately `[1.828, 2.475]` |
| minimum per-image std | `1.085` |

The merged output was attached by hardlink to a new immutable package:

```text
/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/
  libero_target_geometry_v1_pseudo
```

The original `libero_target_geometry_v1` was not modified. Loader boundary
checks at indices `0,1,4,53228,53229,277712` passed, and the package manifest
explicitly records `training_only=true` and `online_inference=false`.

## Resumption and atomicity

Generation writes:

```text
OUT/
  .shard-0000.inprogress/
    manifest.json
    progress.json
    frame_indices.npy
    pseudo_depth.npy
    pseudo_depth_valid.npy
```

After each batch, the depth and validity memory maps are flushed first, then
`progress.json` is replaced atomically. If interrupted after a flush but before
progress publication, that batch is safely recomputed. Resume verifies source
identity, shape, stride, shard configuration and exact frame indices.

Only after every selected frame is committed is the work directory atomically
renamed to `shard-0000/`. Existing complete shards are not overwritten.

For parallel generation, launch shard indices `0..N-1` with identical
arguments except `--shard-index`. Do not run two processes for the same shard.
When all shards are complete:

```bash
"${PYTHON}" scripts/geometry/generate_pseudo_depth_sidecar.py merge \
  --output-dir "${OUT}"
```

Merge requires every configured shard, verifies exact stride coverage with no
duplicates, streams into dense float16 arrays, marks unsampled frames invalid,
and atomically publishes `OUT/merged/`.

The merged files are:

```text
merged/pseudo_depth.npy        # [277713,2,112,112] float16
merged/pseudo_depth_valid.npy  # [277713,2] bool
merged/manifest.json
```

These arrays are packaging inputs for a new `target_geometry_v1` directory.
They must be paired with geometry having the same 277,713-frame ordering;
neither the source geometry nor calibration exporter should be modified in
place.

## Safely attach merged pseudo-depth

Use the packaging tool only after the merged pseudo-depth manifest reports
`status=complete`. It always publishes a **new** `target_geometry_v1`
directory; it refuses to modify either input, overwrite an existing output, or
place the output inside an input directory.

First validate the complete contract without writing:

```bash
GEOMETRY=/absolute/path/to/libero_target_geometry_v1
PSEUDO="${OUT}/merged"
PACKAGED=/absolute/path/to/libero_target_geometry_with_pseudo_v1

"${PYTHON}" scripts/geometry/package_pseudo_depth_geometry.py \
  --geometry-dir "${GEOMETRY}" \
  --pseudo-depth-dir "${PSEUDO}" \
  --output-dir "${PACKAGED}" \
  --expected-frame-stride 4 \
  --dry-run
```

The default publication mode uses hardlinks, so attaching a roughly 13 GiB
dense depth array on the same filesystem does not duplicate its data blocks:

```bash
"${PYTHON}" scripts/geometry/package_pseudo_depth_geometry.py \
  --geometry-dir "${GEOMETRY}" \
  --pseudo-depth-dir "${PSEUDO}" \
  --output-dir "${PACKAGED}" \
  --expected-frame-stride 4 \
  --link-mode hardlink
```

Hardlink mode fails explicitly if any source and destination cannot be linked;
it never silently falls back to a large copy. For a deliberate
cross-filesystem package, choose copy mode and ensure the destination has
enough free space:

```bash
"${PYTHON}" scripts/geometry/package_pseudo_depth_geometry.py \
  --geometry-dir "${GEOMETRY}" \
  --pseudo-depth-dir "${PSEUDO}" \
  --output-dir "${PACKAGED}" \
  --expected-frame-stride 4 \
  --link-mode copy
```

Before publication the tool verifies:

- identical frame count and camera order/count in geometry and pseudo-depth;
- geometry calibration shapes/dtypes and pseudo-depth
  `float16 [F,C,H,W]` / validity `bool [F,C]`;
- `training_only=true` and `online_inference_depth=false`;
- complete per-frame camera validity, exact stride coverage, manifest counts,
  minimum valid coverage, and sampled finite values;
- an output manifest that retains the original calibration files and adds the
  pseudo-depth files plus immutable source provenance.

Files are first assembled in a sibling staging directory. The manifest is
written with file-level atomic replacement and `fsync`; only a fully validated
directory is renamed to the requested output. A failed validation or link
removes staging and leaves both inputs and the final output untouched.

## No-pseudo smoke path

Although the depth checkpoint and oriented two-frame inference path are now
verified, the eight-shard full generation is still in progress and no merged
store has been attached. The explicit no-pseudo ablation therefore remains the
completed training control:

```bash
REQUIRE_PSEUDO_DEPTH=false \
TASK=libero_flux2_klein_4b_target3d_no_pseudo_imagewam \
TARGET3D_EXECUTE=true \
bash scripts/flux2/run_target3d_smoke.sh
```

This requires a valid K/T geometry sidecar but does not require
`pseudo_depth.npy`. The task config sets pseudo-depth loss weight to zero and
dropout to one. It is also the correct control experiment even after a depth
checkpoint becomes available.
