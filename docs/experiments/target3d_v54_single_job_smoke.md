# V5.4 single-job mechanism smoke

This is an engineering-only 1,000-step warm-start experiment. It freezes the
matched ImageWAM base and warm-starts the V5 Target3D component so the repaired
geometry-contrast route can be checked quickly. It is **not** the final
one-stage paper-training recipe.

Run the complete train → strict audit → paired rollout workflow with one queued
job:

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_target3d_v54_geometry_contrast_smoke1000_libero_pipeline.sh
```

For a new attempt, use a new controlled revision suffix:

```bash
RUN_ID=target3d-v54-geometry-contrast-smoke1000-libero-seed42-r2 \
  bash scripts/flux2/run_target3d_v54_geometry_contrast_smoke1000_libero_pipeline.sh
```

The pipeline fails before evaluation if training, exact-step trainer state,
checkpoint integrity, or the V5.4 resolved-config contract is invalid. The eval
launcher independently reconstructs inference behavior from the checkpoint's
owning `config.yaml`, then the model validates the embedded checkpoint contract
again while loading. A scientific log-only `NO_GO` is preserved in status but
still runs the short paired rollout by design.

Pipeline status is updated atomically at:

```text
/data/user/gae_wam/ImageWAM/runs/target3d/libero/_pipeline_status/<RUN_ID>/pipeline_status.txt
```

The rollout compares the same checkpoint in `off`, `current`, and `ungated`
modes on the same two initial states. Completed training and rollout artifacts
are reusable: `PIPELINE_MODE=auto` skips clean completed training, reruns the
strict audit in an isolated attempt directory, and the eval manifest skips only
arms that pass its checkpoint-bound completeness audit.
