# Mask-ImageWAM Implementation

This repository is the isolated Mask-ImageWAM branch. The original ImageWAM
reproduction remains under `/data/user/gae_wam/ImageWAM` and is not used
as a working tree for mask changes.

## V1 Contract

- Backbone: FLUX.2 klein 4B initialized from the released ImageWAM LIBERO checkpoint.
- Visual condition: current RGB plus current task-object mask.
- Prediction targets: endpoint RGB plus endpoint task-object mask.
- Horizon: `t` and `t+16`; intermediate masks are not loaded or supervised.
- Views: external and wrist cameras are concatenated with the same geometry as RGB.
- Fusion: RGB and mask are encoded by the shared FLUX.2 autoencoder, concatenated in
  latent channel space, and processed by expanded input/output projections.
- Loss weights: action `1.0`, RGB `0.5`, mask `0.5`.
- Mask dropout: `0.5` on the current mask condition.
- Qwen context: exactly `512` tokens. The old reproduction cache at length 128 is
  incompatible with this branch.

The task mask denotes manipulated entities, not every visible object. The explicit
40-task prompt mapping is in `configs/mask/libero_sam3_prompts.json`. Multi-stage
tasks use the union of their manipulated entities.

## Mask Store

The full LIBERO training set has 277,713 unique frames. Saving one sidecar per
training window would duplicate masks and create 277,713 small files. V1 instead
uses `packed_frames_v1`:

- each unique frame and camera is annotated once;
- binary masks are bit-packed in `masks.npy` (about 3.24 GiB at 224x224, two views);
- `valid.npy`, `confidence.npy`, and `area_ratio.npy` retain quality metadata;
- `prompt_stats.json` retains per-prompt coverage for every episode-camera pair, so
  one successful object cannot hide a failed object in a multi-stage task;
- episode bounds prevent `t+16` from crossing into the next demonstration;
- each training sample only unpacks masks at offsets `[0, 16]`.

The processor still supports legacy `sample_XXXXXXXX.npz` sidecars for unit tests
and tiny debugging subsets.

## Data Preparation

SAM 3 must remain in a separate environment because its Python, PyTorch, and CUDA
requirements differ from ImageWAM:

```bash
bash scripts/mask/setup_sam3_env.sh
conda activate sam3
hf auth login
python scripts/mask/check_sam3_access.py --sam-version sam3.1
```

Checkpoint access to `facebook/sam3` or `facebook/sam3.1` must be approved before
generation. `hf auth whoami` and repository metadata visibility do not prove gated
file access; the check above performs a real `config.json` download. Alternatively,
pass an approved local checkpoint with `--checkpoint`. Validate all LIBERO metadata,
videos, and prompts without loading the model:

When Hugging Face approval is pending, the `facebook/sam3` ModelScope mirror can be
used for SAM 3.0. The downloader compares against the current Hugging Face LFS
SHA-256 when accessible and can separately verify ModelScope's linked object ETag:

```bash
python -m pip install modelscope
python scripts/mask/download_sam3_modelscope.py \
  --output ../checkpoints/sam3_modelscope/sam3.pt \
  --accept-modelscope-revision
```

The acceptance flag does not claim byte equality with Hugging Face current `main`.
It requires the local SHA-256 to match ModelScope's linked object ETag. Record the
checkpoint source and digest in the generated mask manifest.

Prompt development is preserved as a staged audit trail:

- `libero_sam3_prompts_v1_brand.json`: initial task-name prompts;
- `libero_sam3_prompts_v2_generic.json`: generic categories and color cues;
- `libero_sam3_prompts_v3_color.json`: asset-color diagnostic;
- `libero_sam3_prompts_v4_instance_count.json`: generic box prompts with instance counts;
- `libero_sam3_prompts_v5_visibility.json`: occlusion-aware and part-name diagnostic;
- `libero_sam3_prompts_v6_synonyms.json`: difficult-object synonym sweep;
- `libero_sam3_prompts.json`: accepted configuration after per-prompt pilot checks.

The accepted prompt map SHA-256 is
`8a40937ae69e17bcc354a74f62f3656a2ae662d34e099ace53ec616a744d085a`.
The unified 40-task pilot identified four remaining per-prompt failures; the exact
final-map rerun of those four tasks reached endpoint coverage `1.0`, with zero
missing prompt records and zero failed semantic prompts. Full generation still
must pass the strict complete-store audit; pilot success is not a substitute for
auditing all 1,712 demonstrations.

```bash
python scripts/mask/generate_libero_sam3_masks.py \
  --data-root "$DATA_ROOT" \
  --output-dir "$DATA_ROOT/libero_sam3_masks_v1" \
  --metadata-only
```

Run one episode first, inspect it, then resume the same output directory without
`--max-episodes`:

```bash
python scripts/mask/generate_libero_sam3_masks.py \
  --data-root "$DATA_ROOT" \
  --output-dir "$DATA_ROOT/libero_sam3_masks_v1" \
  --max-episodes 1

python scripts/mask/generate_libero_sam3_masks.py \
  --data-root "$DATA_ROOT" \
  --output-dir "$DATA_ROOT/libero_sam3_masks_v1"
```

Before full generation, run one representative episode for every task and audit
the 40-task pilot:

```bash
python scripts/mask/generate_libero_sam3_masks.py \
  --data-root "$DATA_ROOT" \
  --output-dir "$DATA_ROOT/libero_sam3_masks_v1" \
  --one-episode-per-task
```

To repair or compare prompts without rerunning the full pilot, repeat `--task`
with exact task names and write to a new output directory. Prompt-map changes are
deliberately incompatible with an existing store.

The generator is resumable at the episode-camera level. A store remains
`status=incomplete` until every frame in both cameras has been processed.
Changing the SAM version, prompt map, geometry, or quality thresholds requires a
new output directory or an explicit `--overwrite`; these fields are protected by
the manifest compatibility check.

LIBERO videos are AV1 encoded. The default `--video-input-mode=auto` detects and
decodes AV1 with PyAV into a temporary lossless PNG frame directory because
standard OpenCV wheels often lack AV1 support. System `ffprobe`/`ffmpeg` are only
fallbacks when PyAV is unavailable; temporary frames are deleted after each camera.

### Full generation on eight GPUs

Do not point multiple generators at the same memmap store. The launcher writes
one resumable store per GPU, waits for every shard, validates and merges disjoint
episode-camera slices, then runs the strict complete-store audit:

For this workspace, request eight GPUs and use the self-contained submit script:

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/mask/run_libero_sam3_final_8gpu.sh
```

All paths and environment defaults are defined inside that file. The generic
launcher below remains available for other datasets or output locations:

```bash
export DATA_ROOT=/path/to/libero_mujoco3.3.2
export SAM3_CHECKPOINT=/path/to/sam3.pt
export OUTPUT_ROOT=/path/to/libero_sam3_masks_final
export SAM3_PYTHON=/path/to/persistent/envs/sam3/bin/python
NUM_GPUS=8 bash scripts/mask/run_libero_sam3_8gpu.sh
```

The launcher invokes `SAM3_PYTHON` directly; submitted Pods do not need
`conda init` or `conda activate`. In this workspace the persistent interpreter is
`/data/user/mask3dimagewam/envs/sam3/bin/python`.

Per-GPU logs are written to `$OUTPUT_ROOT/logs`. Rerunning the same command resumes
completed episode-camera slices in each shard. The training mask path is
`$OUTPUT_ROOT/merged`; shard directories are generation artifacts and must not be
passed to the dataset processor.

Audit coverage before training:

```bash
python scripts/mask/audit_mask_store.py \
  --store "$DATA_ROOT/libero_sam3_masks_v1" \
  --output "$DATA_ROOT/libero_sam3_masks_v1/audit.json" \
  --require-complete \
  --min-valid-fraction 0.85
```

Low-validity episodes must be reviewed or regenerated. They should not silently
become background-mask supervision. The audit also fails a complete store when
any required semantic prompt is below the threshold in both cameras, when its
minimum instance count is not met, or when prompt statistics are missing.
Per-camera low coverage remains in the report for diagnosis but is not by itself
a hard failure because wrist-view occlusion can be physically correct.

Render a random overlay grid for manual review in the ImageWAM environment:

```bash
conda activate imagewam
python scripts/mask/render_mask_audit_grid.py \
  --data-root "$DATA_ROOT" \
  --store "$DATA_ROOT/libero_sam3_masks_v1" \
  --output "$DATA_ROOT/libero_sam3_masks_v1/audit_grid.png"
```

For a task-balanced failure review, use `--sampling episode --camera external`
or `--camera wrist`, together with `--include-invalid` to render empty detections.

## Local SAM3 mask audit platform

After generation or shard merge, start the local research audit UI with one command:

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/mask/run_mask_audit_ui.sh
```

The default URL is `http://0.0.0.0:8501`. On first launch the wrapper creates a
small UI virtual environment next to the repository when Streamlit or PyAV is not
available. Set `MASK_AUDIT_BOOTSTRAP=0` to require a preconfigured interpreter
instead. The following environment variables override every runtime path without
editing code:

```bash
MASK_AUDIT_STORE=/path/to/packed_store \
MASK_AUDIT_DATA_ROOT=/path/to/libero_mujoco3.3.2 \
MASK_AUDIT_DB=/path/to/mask_audit.sqlite3 \
MASK_AUDIT_EXPORT_DIR=/path/to/exports \
MASK_AUDIT_PORT=8502 \
MASK_AUDIT_REVIEWER=researcher_name \
  bash scripts/mask/run_mask_audit_ui.sh
```

The launcher prefers
`libero_sam3_masks_final_8gpu/merged`. If that directory does not exist while GPU
generation is still running, it selects the shard with the most processed
frame-camera pairs and displays a persistent `INCOMPLETE` warning. A shard is only
a live, read-only preview and must never be supplied as final training data. Once
`merged` exists, restart the UI so a batch is created against the final version.

The UI is organized as four dense research workspaces:

1. **Automatic audit** reads an existing `audit.json`, displays completion,
   processed/valid/endpoint fractions, prompt failures, quantiles and all 40 task
   coverage rows. The re-audit button calls the canonical
   `scripts/mask/audit_mask_store.py` with a fixed argument list. Its derived report
   is saved beside the audit database, and quality-gate errors are shown without
   crashing the server.
2. **Sampling batches** creates seeded `random`, `task-balanced`, or
   `failure-driven` manifests. Task-balanced sampling first covers available
   task-by-camera-by-episode-period strata; failure-driven sampling prioritizes
   invalid masks, low confidence, area anomalies, low-quality prompts and endpoint
   failures. Batch manifests include all filters and version digests and are stored
   both in SQLite and under `exports/batches/`.
3. **Sample review** shows RGB, a 38%-alpha high-contrast overlay and mask-only
   panels. It supports episode timeline navigation, adjacent frames and a short
   looping GIF for tracking drift/flicker review. Each review records status, the
   controlled error taxonomy, severity, notes, suggested prompt and regeneration
   intent.
4. **Reports and repair planning** aggregates failures by task, prompt, camera and
   error type. It exports JSON, CSV, Markdown, and `repair_plan.json`. The repair
   plan contains task/episode/camera evidence, suggested prompt and actions. It is
   planning-only and never launches GPU work.

All NumPy arrays are opened with `mmap_mode="r"`. Only the requested packed mask
slice is restored with `np.unpackbits(..., bitorder="big", count=width)`. AV1 video
is decoded on demand with PyAV and retained in a size-bounded frame LRU. The UI
never writes `manifest.json`, `masks.npy`, metadata arrays, prompt statistics, or
source videos.

Review state is stored independently in SQLite (WAL mode). Its review upsert key is
`(mask_version_hash, global_frame, camera_index, reviewer)`. Each row also retains
the batch, manifest SHA, prompt-map SHA and checkpoint SHA. Consequently, records
for an old mask version remain queryable but are not silently presented as reviews
of a regenerated store. Default writable locations are:

- database: `var/mask_audit/mask_audit.sqlite3`;
- WAL files: `var/mask_audit/mask_audit.sqlite3-wal` and `-shm` while active;
- batch manifests and reports: `var/mask_audit/exports/`;
- derived canonical audit: `var/mask_audit/audit_<mask-version>.json`.

Focused synthetic tests do not require the full mask store or video corpus:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_mask_audit_ui.py
```

When a generic prompt matches several same-class objects, the fixed external view
selects the instance with the largest centroid motion over the full demonstration;
the wrist view selects the largest median-area track. This uses future frames only
inside offline pseudo-label generation. It is not exposed to the policy at training
or evaluation time, and must be disclosed as a trajectory-level annotation
heuristic in comparisons with online mask providers.

## Training

Build the required 512-token Qwen cache once:

```bash
conda activate imagewam
bash scripts/flux2/precompute_libero_qwen3_cache.sh
```

Then launch Mask-ImageWAM:

```bash
export MASK_SIDECAR_DIR="$DATA_ROOT/libero_sam3_masks_v1"
bash scripts/flux2/run_train_mask_imagewam_libero.sh
```

The launcher rejects a missing/incomplete mask manifest and any Qwen cache that
does not contain all 40 length-512 entries.

## Evaluation Protocols

Run the standard mask-free protocol for direct comparison with ImageWAM:

```bash
MASK_PROVIDER=none CKPT_PATH=/path/to/model.pt \
  bash scripts/flux2/run_eval_mask_imagewam_libero.sh
```

Run the simulator-oracle upper bound separately:

```bash
MASK_PROVIDER=libero_oracle CKPT_PATH=/path/to/model.pt \
  bash scripts/flux2/run_eval_mask_imagewam_libero.sh
```

`libero_oracle` enables LIBERO instance segmentation and selects only the
manipulated simulator instances listed in
`configs/mask/libero_oracle_target_instances.json`. Articulated drawers use the
cabinet instance mask because LIBERO instance rendering does not expose a separate
semantic drawer ID. Oracle-mask results must not be reported in the same column as
mask-free or online-SAM results.

## Required Ablations

Use the same RGB demonstrations, split, action labels, initialization, optimizer,
and compute budget for all local comparisons:

1. ImageWAM reproduction: no mask input or mask target.
2. B0: current mask input, mask loss weight `0.0`.
3. B1: current mask input plus endpoint future-mask loss.
4. B1 without prompt: mask dropout `1.0` at evaluation/training ablation.
5. B1 noisy mask: controlled erosion, dilation, shift, and missing-mask corruption.

This is fair because mask pseudo-labels add supervision but do not change the RGB
demonstrations or action labels. SAM 3 generation cost and mask availability must
be reported explicitly. Paper numbers from MaskWAM are reference-only unless run
under the same local protocol.

## Verification

Run the focused regression suite through the project wrapper so Python imports this
working tree instead of the separately installed ImageWAM package:

```bash
conda activate imagewam
bash scripts/mask/run_mask_imagewam_tests.sh
```
