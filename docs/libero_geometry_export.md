# LIBERO truth geometry export

`scripts/geometry/export_libero_geometry.py` builds the calibration input used
by `target_geometry_v1`. It never estimates a camera matrix and never inserts an
identity fallback.

## Sources and coordinate convention

- MuJoCo truth supplies both camera `fovy`, `cam_xpos`, and `cam_xmat`.
- `observation.states.ee_state` in every LeRobot parquet supplies
  `[x,y,z, axis-angle]`.
- `world_to_ee` is the inverse of the resulting `T_world_ee`.
- `ee_to_wrist_camera_cv` is measured in MuJoCo and validated after moving the
  robot.
- `world_to_camera_cv` uses OpenCV x-right, y-down, z-forward coordinates and
  left multiplication.
- The training videos are rotated 180 degrees. The exporter absorbs this into
  a pi rotation of the camera frame, retaining positive focal lengths.
- Image sizes are stored in `(height,width)` order. The data processor later
  scales K from 512×512 to the per-view training size.

External `agentview` calibration is task/arena dependent. Therefore the
recommended `--bddl-root` mode resolves every episode using both dataset suite
and task, calibrates each selected BDDL, and writes the external matrix
per-frame. Matching by task text alone is unsafe because LIBERO-10 and LIBERO-90
contain duplicate language instructions.

## Direct sidecar build

The dataset directory order must be identical to `configs/data/libero_2cam.yaml`.

```bash
export LIBERO_CONFIG_PATH=/path/to/valid/libero/config-directory
export MUJOCO_GL=egl
export PYTHONPATH=src

python scripts/geometry/build_target_geometry_sidecar.py \
  --platform libero \
  --libero-dataset-dir \
    /data/libero_spatial_no_noops_lerobot \
    /data/libero_object_no_noops_lerobot \
    /data/libero_goal_no_noops_lerobot \
    /data/libero_10_no_noops_lerobot \
  --libero-bddl-root third_party/LIBERO/libero/libero/bddl_files \
  --libero-calibrate-all-dataset-tasks \
  --libero-export-npz /data/libero_target3d_calibration.npz \
  --libero-report-json /data/libero_target3d_calibration.report.json \
  --output-dir /data/libero_target_geometry_v1 \
  --observation-offsets 0 16
```

For a quick four-episode smoke test, append
`--libero-max-episodes-per-dataset 1`. The
`--libero-calibrate-all-dataset-tasks` flag still audits all 40 tasks even when
the exported frame set is limited.

The intermediate NPZ contains:

- `external_intrinsic_cv`: `[F,3,3]`
- `wrist_intrinsic_cv`: `[F,3,3]`
- `external_world_to_camera_cv`: `[F,4,4]`
- `world_to_ee`: `[F,4,4]`
- `ee_to_wrist_camera_cv`: `[4,4]`
- `view_valid`: `[F,2]`
- `episode_starts`, `episode_ends`: `[E]`
- `image_sizes_hw`: `[2,2]`

The builder composes the dynamic wrist matrix as:

```text
world_to_wrist_camera_cv = ee_to_wrist_camera_cv @ world_to_ee
```

## Verified dry-run

On the local MuJoCo 3.3.2 LIBERO data, a one-episode-per-suite export produced
653 frames and 4 episodes. An additional calibration audit covered all 40
tasks:

- all 40 `(suite, task)` pairs resolved uniquely;
- intrinsics were identical across all 40 tasks (maximum absolute difference
  `0`);
- the fixed EE-to-wrist transform differed by at most
  `1.20e-7 m` and `0 degrees`;
- four distinct external `agentview` transforms were found, confirming that a
  single global external matrix would be incorrect;
- per-task wrist rigid-composition validation had maximum translation error
  `2.41e-7 m`, rotation error `0 degrees`, and reprojection error
  `7.63e-5 px`;
- external-camera static validation error was exactly `0`.

The generated `target_geometry_v1` sidecar was re-opened through
`TargetGeometrySidecar`; for two observation times it returned K/T tensors with
shapes `[2,2,3,3]` and `[2,2,4,4]`.
