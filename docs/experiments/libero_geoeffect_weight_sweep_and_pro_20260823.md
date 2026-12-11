# GeoEffect LIBERO weight preselection and LIBERO-Pro evaluation

Date: 2026-08-23

## Decision

The preliminary GeoEffect total-loss weight is screened at `0.01`, `0.02`, and
`0.05`.  All other variables are held fixed: the same 30k ImageWAM
initialization, task data, seed 42, global batch 48, 2D+3D teacher, cycle gate,
2,500 optimizer steps, and plain ImageWAM inference graph.

Weight selection uses standard LIBERO only: the fixed 13 historically
non-perfect tasks and absolute initial-state trials 25--49.  LIBERO-Pro is not
used for hyperparameter selection.  The primary screen criterion is task-macro
closed-loop success; ties use micro success and then the smaller loss weight.

One-job eight-GPU entrypoint:

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_libero_geoeffect_weight_sweep_train_eval_8gpu.sh
```

The report is written to:

```text
/data/user/gae_wam/ImageWAM/runs/geoeffect/libero_weight_sweeps/<sweep-id>/evaluation/comparison.{json,md}
```

This is a preliminary parameter choice, not the final method comparison.  The
selected arm still needs a matched ImageWAM control in the final benchmark.

## LIBERO-Pro protocol

The evaluator uses LIBERO-Pro at pinned code commit
`0bcf73621c789ffd6ed8858467a89df9ca94fd6b`.  The corresponding Hugging Face
release directly provides 4 base suites × 4 pre-generated perturbation axes ×
10 tasks:

- `object`: object attributes;
- `swap`: initial positions/spatial configuration;
- `lan`: semantic instruction paraphrase;
- `task`: changed task goal/structure.

The fifth `environment` axis is generated locally with the pinned official
`EnvironmentReplacePerturbator`, because the Hugging Face release has no
`*_env` BDDL/init directories.  The resulting five-axis protocol has 200 tasks
and follows the paper's 50 episodes per task.  ImageWAM and GeoEffect are
evaluated on exactly the same saved initial states, giving 10,000 episodes per
policy and 20,000 total.  Official LIBERO-Pro rollout limits are used: spatial
220, object 280, goal 300, and LIBERO-10 520 steps.

The upstream environment implementation always chooses `living_room_table`.
Consequently, 35/40 environment tasks change scene while five LIBERO-10 tasks
that already use a living-room table are official no-ops.  We retain these five
for leaderboard comparability and disclose them; we do not silently replace
the upstream mapping with a custom derangement.  The old 160-task manifest is
retained only as a four-axis diagnostic subset.

GeoEffect has no inference-only module: both arms load
`libero_flux2_klein_4b_base_imagewam`, use no mask, and do not instantiate the
training teacher/effect heads.

After choosing a weight, run:

```bash
cd /data/user/mask3dimagewam/maskimagewam
GEOEFFECT_CKPT=/absolute/path/to/selected/checkpoints/weights/step_002500.pt \
  bash scripts/flux2/run_eval_geoeffect_libero_pro_official200_8gpu.sh
```

The paired report is written under
`artifacts/libero_pro/<evaluation-id>/comparison.{json,md}`.

## Verified contracts

- All three Hydra weight overrides resolve to the mask-free 2D+3D GeoEffect
  task and change only `model.geometric_effect.loss_weight`.
- A 64-window real teacher preflight passed before launching any long job.
- All 200 LIBERO-Pro five-axis task identities and 50 init states/task register;
  the 40 environment tasks comprise 35 changed scenes and five disclosed
  upstream no-ops.
- Real OSMesa reset and `set_init_state` passed for object, position, semantic,
  and task perturbations; both agent and wrist RGB observations are 256×256.
- The semantic command is read from BDDL `:language`, so paraphrases reach the
  text encoder instead of being replaced by the original filename.
- The generic paired analyzer rejects task, trial, seed, initial-state,
  checkpoint, or inference-graph mismatches before reporting a score.
