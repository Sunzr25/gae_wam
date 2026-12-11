# RoboTwin full-50 evaluation seed43: existing ImageWAM / EffectWAM checkpoints

Prepared only; no GPU job, training, or rollout started on 2026-09-16.

## Submit as two eight-GPU jobs

ImageWAM:

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_imagewam_seed43_8gpu_20260916.sh eval
```

EffectWAM (the original full V1 2D+3D, not prompt-gated routing):

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_effectwam_seed43_8gpu_20260916.sh eval
```

Each job needs eight allocated GPUs, and sequentially evaluates all 50 tasks on
Clean and then Random, 100 episodes/task/phase: 5,000 + 5,000 = 10,000 per method.
Two jobs running simultaneously need 16 GPUs. Each invocation creates a fresh
output directory; do not resubmit a running job or treat this as automatic resume.

## Fixed protocol

- Training seed remains 42; only **evaluation seed changes to 43**.
- Checkpoints remain the respective final step030000 from the original runs.
- ImageWAM: `robotwin-v3-clean-imagewam-30k-8gpu-seed42-20260908-r1`.
- EffectWAM: `robotwin-partial-training-20260909/geoeffect-30k-8gpu-seed42-r1`.
- Qwen128, BF16, action/proprio14D, compact288x256 three-camera input, checkpoint
  normalization, action-only, horizon16/replan16/denoise10; no mask/teacher inputs.
- Same frozen evaluator, observation updates, expert admission filter, unseen
  instructions, timeouts, failure handling, videos and rendering runtime as seed42.
- Scene candidate seeds start at **4,400,000**. Policy inference follows seed43.
  The inherited expert-filter protocol is not changed to a new fixed-seed manifest.
- Same evaluation seed does not prove identical accepted scenes/instructions
  across policies; retain actual per-episode identities before any paired claim.

## Output and permissions

New job parent:

`/data/user/mask3dimagewam/runs/robotwin-seed43-full50-eval-20260916/`

Subdirectories are `imagewam-eval-<unique>/evaluation` or
`effectwam-eval-<unique>/evaluation`. Startup prints the exact path. Manifest,
resolved configs, original seed42 preparation references, exact seed-only config
diff and manager logs are saved there. Completed scores go into
`summary_clean_random/summary.json` and per-task / per-rollout CSVs.

Launchers are 0755; the new output parent is sticky 01777 for platform UIDs.
Historical output contents, launchers, trainers, evaluators and frozen bundles
were not modified. Omit `eval` or pass `preflight` for CPU preparation only.

## Actual checks

- Six new CPU regression tests passed (0.32 seconds); three Bash syntax checks passed.
- Both complete preflights passed as UID/GID65534, including checkpoint metadata,
  normalization, source/asset read access, private source extraction and output creation.
- For each method/phase, effective config changes only at `seed` and the inherited
  `EVALUATION.target3d_runtime.perturbation_seed`: 42 → 43. Hydra output timestamp
  differences are separately recorded. The latter runtime seed is inactive on
  these mask-/teacher-disabled deployment graphs.
- EffectWAM's preparation also confirmed 1,607 frozen source files match the
  audited ImageWAM reference and its seed42-normalized deployment config is equal.
- Actual non-root preflight packets:
  - `imagewam-preflight-csRJkEZt/evaluation`
  - `effectwam-preflight-s9ofREBC/evaluation`
  under the new output parent above.
- No new CUDA/SAPIEN/cuRobo smoke test was run. The launchers retain the existing
  prepared driver runtime and refuse an unsupported driver or non-eight-GPU allocation.

New preparation helper: `scripts/analysis/prepare_robotwin_seed43_eval_20260916.py`.
Common launcher: `scripts/flux2/run_eval_robotwin_seed43_common_8gpu_20260916.sh`.
Tests: `tests/test_robotwin_seed43_eval_20260916.py`.
