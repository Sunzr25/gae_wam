# RoboTwin E3 full 30k preparation (2026-09-20)

## Submission

One platform allocation: 8 H100-class 80 GB GPUs.

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e3_full30k_8gpu_20260920.sh
```

CPU-only readiness check (does not train or evaluate):

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e3_full30k_8gpu_20260920.sh preflight
```

Output:
`/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/e3_weakagree-seed42-sched30000-stop30000-r1`

The existing launcher refuses an existing training output directory. It does not
implicitly resume or overwrite. No evaluation is chained after training.

## Resume audit

Existing screen:
`/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/e3_weakagree-seed42-sched30000-stop6000-r1`

It contains `checkpoints/weights/step_006000.pt`, but `checkpoints/state/`
is empty. `completion.json` records `optimizer_state=false`; its actual config
has `save_training_state=false`. The 30k scheduler horizon was preserved in the
screen, but optimizer moments and resumable training state were not saved.
Strict continuation is therefore unavailable. A weights-only warm start would
reset optimizer state and would not be equivalent to uninterrupted full training.
This submission instead uses the same base initialization and full 30k recipe as
E1, with E3's agreement coefficient. It does not load the 6k policy checkpoint.

## Effective recipe

- Clean only: 50 tasks / 2,500 demonstrations (2,475 train, 25 validation).
- Training seed 42; global batch 384 = 12 per GPU x 8 x accumulation 4.
- BF16, same frozen training source and base initialization as E1/E3 screening.
- 30,000 optimizer steps; cosine horizon 30,000; warmup 1,500; no 6k early stop.
- Action/proprio LR 1e-4; video LR 3e-5; effect head LR 1e-4.
- Geometry global weight 0.01; explicit agreement weight 0.25; ramp 1,500.
- Compared with the actual E1 full30k config, only agreement changes (0.5 to 0.25),
  apart from run labels, output and job-local staging/cache paths.
- Same 2D/3D teachers, validity rules, losses, sampling and augmentation as E3 6k.
- Qwen128 (RoboTwin protocol), mask disabled as policy input; masks are teacher data.
- Only final `checkpoints/weights/step_030000.pt`; no intermediate checkpoints,
  no optimizer-state checkpoint, no automatic evaluation.

No trainer or shared launcher change is needed. The new entry point reuses the
existing `run_robotwin_h_tuning_sched30k_8gpu_20260917.sh` in `train30k` mode.
Actual source is the existing frozen `robotwin_partial_training_20260909_r1` bundle.

## Validation commands

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider tests/test_robotwin_e3_full30k_20260920.py tests/test_robotwin_h_tuning_20260917.py
runuser -u nobody -- bash scripts/flux2/submit_robotwin_h_e3_full30k_8gpu_20260920.sh preflight
```

Readiness is checked on CPU; allocation-specific GPU memory and local staging
space are checked by the existing launcher when the user submits the job.

Actual preparation results:

- 54 CPU tests passed, including comparison with the actual saved E3 6k and E1
  30k configs, frozen optimizer LR groups and scheduler/checkpoint behavior.
- Non-root (`nobody`) full30k preflight passed. Readiness record:
  `/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/e3_weakagree-sched30000-stop30000-preflight-TuZOTa8n/prepared/readiness.json`.
- FakeTensor-only inspection of the actual 6k weights confirmed step 6000 and
  absence of optimizer/scheduler entries; no policy was instantiated.
- New submission script mode 755; shell syntax check passed.
- No training, inference, simulator or evaluation was launched during preparation.
