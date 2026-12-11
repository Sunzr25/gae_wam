# GeoBind frozen ImageWAM cache

`scripts/data/produce_geobind_frozen_cache.py` is the only supported producer
for the cache consumed by `export_geobind_oracle_archive.py`. It is a
fail-closed join over real matched RoboTwin branch artifacts; it does not have
a synthetic, zero-fill, padding, or task-name-prompt mode.

## Inputs and fixed model recipe

The producer accepts explicit `--checkpoint` and `--dataset-stats` paths but
verifies them against the pinned official release:

- repository: `yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin`
- revision: `ca99fe8a80bb4d7252b733996772347ba361d4f1`
- `model.pt`: 9,035,500,409 bytes, SHA-256
  `f405b144f14bfb7a82ad6e4fea70d266b5526c9bb4e1e985a6e03f0c18da50f1`
- release `dataset_stats.json`: SHA-256
  `7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095`
- release `config.yaml`: SHA-256
  `44d3cd107cdf9015061b7300e045c79f641f827fd7f9e0c85a6278a11504772e`

The FLUX.2 base weights, autoencoder, source checkout, and every file in the
local Qwen3-4B snapshot are also hashed into the cache provenance. The pinned
release declares `qwen_context_len: 128` in train, validation, and model
configuration; the producer checks all three and asserts that the loaded
runtime model still uses 128. The deployment `ImageWAMProcessor` performs
image/action/state processing and has no text-context setting; tokenization is
owned by the model text encoder, so there is no independent processor length
to override. The training-only action initialization checkpoint and all
LIBERO checkpoints are rejected. Model loading must report a complete MoT
state and a strictly loaded proprio encoder, with no missing or unexpected
keys.

## Matched instruction contract

Matched physical and mirror branches must receive the same language. First
generate the versioned instruction manifest from completed pair manifests:

```bash
python scripts/data/write_geobind_matched_instruction_manifest.py \
  --pair-root /path/to/role_pairs \
  --output /path/to/role_pairs/matched_instructions.json
```

The default selects only files named `pair_manifest.json`. For an audited
reindex that intentionally remains beside a legacy canonical file, pass the
same explicit basename to both commands, for example
`--pair-manifest-name pair_manifest.rebuilt_v2.json`. There is no discovery
fallback: a missing or malformed selected file fails even if another manifest
exists. The instruction manifest binds every selected relative path and
SHA-256, and producer preflight verifies that exact set before reading any
branch.

The helper assigns one fixed arm-neutral sentence to every seed of each pilot
task. Each row cites the task's RoboTwin
`description/task_instruction/<task>.json#/full_description`, records that
source text, and declares the deterministic
`geobind_arm_neutral_task_text_v1` canonicalization. The producer reopens the
RoboTwin JSON and verifies it. Free-form instructions and left/right arm text
are rejected.

## Alignment and action semantics

For aligned observation frame `f`, RGB and proprio come from raw HDF5 row
`f`. The official unified RoboTwin conversion was checked to satisfy
`action[t] == observation.state[t+1]`; therefore the 16-step expert target is
raw `joint_action/vector[f+1:f+17]`. A row is complete only if `f+16` is still
inside the branch. Tail replication and changing the manifest-selected frame
are forbidden.

`base_hidden` is captured without changing the model path: a pre-hook on the
FLUX.2 action head records the final solver evaluation's post-MoT,
pre-action-head `[1,T,H]` tokens, asserts one head call per inference step, and
means all `T=16` valid tokens. `base_action` is the policy's denormalized native
RoboTwin `[16,14]` qpos output. The first source row is inferred twice and must
be exactly repeatable under the fixed seed.

## Preflight and production

```bash
export FLUX2_MODEL_PATH=/path/to/flux-2-klein-base-4b.safetensors
export FLUX2_AE_MODEL_PATH=/path/to/ae.safetensors
export FLUX2_SRC_PATH=/path/to/flux2
export FLUX2_QWEN3_MODEL_PATH=/path/to/Qwen3-4B

python scripts/data/produce_geobind_frozen_cache.py \
  --pair-root /path/to/role_pairs \
  --pair-manifest-name pair_manifest.json \
  --checkpoint checkpoints/imagewam_release/robotwin/flux2_klein_4b/model.pt \
  --dataset-stats checkpoints/imagewam_release/robotwin/flux2_klein_4b/dataset_stats.json \
  --release-config checkpoints/imagewam_release/robotwin/flux2_klein_4b/config.yaml \
  --instruction-manifest /path/to/role_pairs/matched_instructions.json \
  --sim-task robotwin_flux2_klein_4b_base_clean_imagewam \
  --seed 42 \
  --preflight-only
```

Remove `--preflight-only` and add `--output /path/to/frozen_cache.npz` only
after preflight passes. The output is written atomically and revalidated
against the exporter cache contract before installation. Any aligned frame
without a complete future target blocks the whole cache; regenerate the pair
manifest with horizon-aware alignment rather than padding it.

For a one-row, real-model development smoke, remove `--preflight-only`, add
`--development-max-rows 1`, and write to a separate output path. Preflight
still audits every selected pair/source artifact before loading the model.
That cache is stamped
`frozen_imagewam_aligned_cache_development_v1` and is intentionally rejected
by the scientific exporter; rerun without `--development-max-rows` for an
exporter-compatible cache.

The scientific exporter must receive the same explicit manifest basename:

```bash
python scripts/data/export_geobind_oracle_archive.py \
  --pair-root /path/to/role_pairs \
  --pair-manifest-name pair_manifest.rebuilt_v2.json \
  --frozen-cache /path/to/frozen_cache.npz \
  --output /path/to/geobind_oracle_v2.npz
```

It recomputes the selected manifest set and hashes, and also rehashes each
referenced role sidecar, branch manifest, HDF5 episode, and saved planner
trajectory against the cache row before joining geometry to hidden/action
data. The archive carries the cache SHA, canonical recipe scalars, all model,
instruction, and inference hashes, and the exact dynamic semantic-assignment
provenance from the matched manifest.
