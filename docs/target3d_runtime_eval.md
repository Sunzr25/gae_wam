# target3d evaluation/runtime contract

The standard target3d path consumes RGB, current camera calibration, proprioception
and language. It does **not** call SAM and does **not** consume online or sensor
depth. Target masks remain an offline training signal (or an explicitly enabled
mask ablation).

## Replan behavior

At an action replan, the runtime passes:

- `camera_intrinsics_cv`: `[1,C,3,3]`
- `world_to_camera_cv`: `[1,C,4,4]`, mapping world points to OpenCV camera coordinates
- `view_valid`: `[1,C]`
- `camera_image_size`: `[1,C,2]` in `(height,width)` order
- `previous_target_state`: state returned by the previous replan
- `return_target_state=true`

The returned `target_state` is stored only after a successful replan. Executing
the remaining actions in the queue does not call the target module. It is reset
at each episode boundary.

LIBERO obtains both camera poses from the current MuJoCo simulator state and
updates intrinsics for the exact 180-degree rotation, resize and centered crop
used by evaluation. RoboTwin reads `intrinsic_cv` and `extrinsic_cv` already
provided per camera by `TASK_ENV.get_obs()`, then rescales intrinsics to the T
layout view sizes. Missing calibration fails immediately; neither adapter
invents identity matrices.

## Robustness and latency knobs

Both `configs/sim_libero.yaml` and `configs/sim_robotwin.yaml` expose
`EVALUATION.target3d_runtime`:

- `camera_drop_count`
- `calibration_rotation_std_deg`
- `calibration_translation_std_m`
- `calibration_intrinsics_std_fraction`
- `calibration_principal_point_std_px`
- `perturbation_seed`
- `latency_warmup_replans` (default 20)
- `latency_measure_replans` (default 100)

Camera drop blackens the corresponding RGB view and marks its geometry invalid.
Noise is deterministic from `perturbation_seed + replan_index`.

LIBERO writes the aggregate `replan_latency` (including P50/P95 in milliseconds)
into each task result JSON. RoboTwin prints the aggregate and, when
`latency_enabled=true`, writes `latency_<task>.json` under the evaluation output.

Example:

```bash
python experiments/libero/eval_libero_single.py \
  task=libero_flux2_klein_4b_target3d_imagewam \
  ckpt=/path/to/checkpoint.pt \
  EVALUATION.dataset_stats_path=/path/to/dataset_stats.json \
  EVALUATION.target3d_runtime.camera_drop_count=1 \
  EVALUATION.target3d_runtime.calibration_rotation_std_deg=1.0
```

For standard measurements, leave every perturbation at zero and
`EVALUATION.mask_provider=none`.
