# GeoBind real frozen-cache development smoke

`scripts/data/run_geobind_real_cache_dev_smoke.sh` is the single-job,
fail-closed entry point for validating the real frozen ImageWAM path. It uses
an explicitly named pair manifest, creates a fixed arm-neutral instruction
manifest, runs the full source/model preflight, and then performs real
checkpoint inference. It never downloads a model and never labels its output
as scientific evidence.

## Default: one real cache row

The default intentionally uses the audited seed-1 rebuild and performs the
minimum real-model test:

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/data/run_geobind_real_cache_dev_smoke.sh
```

The fixed defaults are:

- pair root:
  `artifacts/geobind/robotwin_role_pairs_real_smoke_seed1_20260809`;
- manifest basename: `pair_manifest.rebuilt_v2.json` (there is no fallback to
  the legacy `pair_manifest.json`);
- official RoboTwin ImageWAM release, compact `288x256` camera layout,
  16-step action horizon, 20 solver steps, and inference seed 42;
- `CACHE_SCOPE=one_row`, which passes `--development-max-rows 1`.

The producer first audits every selected manifest, branch, sidecar, HDF5,
trajectory and model asset. Only then does it load the 4B model and infer the
first deterministic cache row twice. The resulting provenance is
`frozen_imagewam_aligned_cache_development_v1`.

A one-row cache cannot satisfy a complete pair manifest: the seed-1 rebuild
contains 30 aligned pairs and 38 unique observation rows. Therefore the
default workflow stops successfully after the one-row cache and writes:

```text
scientific=false
archive=SKIPPED_ONE_ROW_CACHE_CANNOT_COVER_COMPLETE_PAIR_MANIFEST
gate=SKIPPED_NO_ARCHIVE
decision=DEVELOPMENT_REAL_MODEL_SMOKE_ONLY
```

This is a deliberate contract boundary, not a missing-data fallback.

## Explicit full-cache development path

To infer every selected observation and continue through archive validation:

```bash
cd /data/user/mask3dimagewam/maskimagewam
CACHE_SCOPE=full \
OUTPUT_DIR=/data/user/mask3dimagewam/maskimagewam/artifacts/geobind/real_cache_full_dev_seed1 \
bash scripts/data/run_geobind_real_cache_dev_smoke.sh
```

Full mode omits `--development-max-rows`, but the exporter is always invoked
with `--allow-development-small` and the gate with both
`--allow-noncanonical-provenance` and `--contract-only`. Consequently the
archive and gate remain development-only even though the frozen cache covers
all selected rows. A command failure, malformed report, accidental
`scientific=true`, or a non-PASS contract exits nonzero.

The current gate may require enough tasks or independent episodes to construct
its train/validation/test split even in contract-only mode. If a one-task
archive reaches that check and is rejected, the wrapper records
`failed_stage=non_scientific_contract_gate` and exits nonzero; it does not
reinterpret the archive as a successful gate.

## Outputs and safety

Each run uses a new absolute `OUTPUT_DIR`; existing output directories are
refused so reports from different attempts cannot mix. The output directory
must also be outside the immutable pair source. Every command receives the
same explicit manifest basename and canonical model paths. Key JSON fields are
checked between stages, and `pipeline_status.txt` records the terminal stage,
exit code, scope and `scientific=false`.

All paths can be overridden explicitly with environment variables such as
`PAIR_ROOT`, `PAIR_MANIFEST_NAME`, `CHECKPOINT`, `DATASET_STATS`,
`RELEASE_CONFIG`, `FLUX2_MODEL_PATH`, `AE_MODEL_PATH`, `FLUX2_SRC_PATH`, and
`QWEN3_MODEL_PATH`. Such overrides are still rehashed and validated by the
producer against the pinned official release.

Focused wrapper regression:

```bash
PYTHONPATH=src:. ../.target3d_venv/bin/python -m pytest -q \
  tests/test_geobind_real_cache_dev_smoke_shell.py
```
