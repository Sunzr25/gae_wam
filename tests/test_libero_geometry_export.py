from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


exporter = _load_script(
    "export_libero_geometry",
    "scripts/geometry/export_libero_geometry.py",
)
builder = _load_script(
    "build_target_geometry_sidecar",
    "scripts/geometry/build_target_geometry_sidecar.py",
)


class _MockModel:
    def __init__(self):
        self.cam_fovy = np.asarray([60.0, 60.0], dtype=np.float32)

    @staticmethod
    def camera_name2id(name: str) -> int:
        return {"agentview": 0, "robot0_eye_in_hand": 1}[name]


def _mujoco_pose_for_stored_w2c(stored_w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image_rotation = np.eye(4, dtype=np.float32)
    image_rotation[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    native_w2c = image_rotation @ stored_w2c
    camera_to_world_cv = np.linalg.inv(native_w2c)
    mujoco_rotation = camera_to_world_cv[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return camera_to_world_cv[:3, 3], mujoco_rotation


class _MockEnv:
    def __init__(self):
        self.model = _MockModel()
        self.data = SimpleNamespace(
            cam_xpos=np.zeros((2, 3), dtype=np.float32),
            cam_xmat=np.zeros((2, 9), dtype=np.float32),
        )
        self.sim = SimpleNamespace(model=self.model, data=self.data)
        self.external_w2c = np.eye(4, dtype=np.float32)
        self.external_w2c[:3, 3] = np.asarray([0.2, -0.1, 1.0])
        self.ee_to_wrist = np.eye(4, dtype=np.float32)
        self.ee_to_wrist[:3, 3] = np.asarray([0.03, -0.02, 0.08])
        self.step_index = 0

    def _world_from_ee(self) -> np.ndarray:
        transform = np.eye(4, dtype=np.float32)
        transform[:3, 3] = np.asarray(
            [0.4 + 0.01 * self.step_index, -0.1, 0.8], dtype=np.float32
        )
        return transform

    def _observation(self):
        world_from_ee = self._world_from_ee()
        wrist_w2c = self.ee_to_wrist @ np.linalg.inv(world_from_ee)
        for index, transform in enumerate((self.external_w2c, wrist_w2c)):
            position, rotation = _mujoco_pose_for_stored_w2c(transform)
            self.data.cam_xpos[index] = position
            self.data.cam_xmat[index] = rotation.reshape(-1)
        return {
            "robot0_eef_pos": world_from_ee[:3, 3].copy(),
            "robot0_eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }

    def reset(self):
        self.step_index = 0
        return self._observation()

    def step(self, action):
        del action
        self.step_index += 1
        return self._observation(), 0.0, False, {}


def test_axis_angle_state_round_trip_and_dynamic_composition():
    states = np.asarray(
        [
            [0.1, -0.2, 0.9, 0.0, 0.0, 0.0],
            [0.2, -0.1, 1.0, np.pi, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    world_to_ee = exporter.world_to_ee_from_states(states)
    assert world_to_ee.shape == (2, 4, 4)
    np.testing.assert_allclose(
        np.linalg.inv(world_to_ee[0])[:3, 3],
        states[0, :3],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.linalg.det(world_to_ee[:, :3, :3]),
        np.ones(2),
        atol=1e-5,
    )


def test_mock_mujoco_calibration_is_rigid_and_not_identity():
    env = _MockEnv()
    calibration = exporter.extract_calibration_from_env(
        env,
        image_size_hw=(512, 512),
        validation_steps=5,
    )
    np.testing.assert_allclose(
        calibration.external_world_to_camera_cv,
        env.external_w2c,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        calibration.ee_to_wrist_camera_cv,
        env.ee_to_wrist,
        atol=2e-6,
    )
    assert (
        calibration.validation["wrist_composition"]["translation_m"] < 1e-6
    )
    assert calibration.external_intrinsic_cv[0, 0] > 0
    assert calibration.external_intrinsic_cv[0, 2] == pytest.approx(255.0)


def test_export_payload_connects_to_sidecar_builder_mapping():
    calibration = exporter.extract_calibration_from_env(
        _MockEnv(),
        image_size_hw=(512, 512),
        validation_steps=2,
    )
    states = np.asarray(
        [
            [0.4, -0.1, 0.8, 0.0, 0.0, 0.0],
            [0.5, -0.1, 0.8, 0.0, 0.0, 0.0],
            [0.2, 0.2, 0.9, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    payload = exporter.build_export_payload(
        calibration,
        states,
        np.asarray([0, 2], dtype=np.int64),
        np.asarray([2, 3], dtype=np.int64),
    )
    sidecar_values = builder.build_libero(payload)
    assert sidecar_values["intrinsics"].shape == (3, 2, 3, 3)
    assert sidecar_values["world_to_camera"].shape == (3, 2, 4, 4)
    assert not np.allclose(
        sidecar_values["world_to_camera"][:, 1],
        np.eye(4),
    )
    expected_wrist = (
        calibration.ee_to_wrist_camera_cv @ payload["world_to_ee"][1]
    )
    np.testing.assert_allclose(
        sidecar_values["world_to_camera"][1, 1],
        expected_wrist,
        atol=1e-6,
    )


def test_all_40_dataset_task_names_resolve_to_exactly_one_bddl():
    data_root = Path(
        "/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2"
    )
    if not data_root.exists():
        pytest.skip("Local LIBERO dataset is not available.")
    task_specs = []
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        path = data_root / f"{suite}_no_noops_lerobot/meta/tasks.jsonl"
        task_specs.extend(
            (suite, json.loads(line)["task"])
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    resolved = exporter.resolve_task_bddl_files(
        task_specs,
        bddl_root=PROJECT_ROOT
        / "third_party/LIBERO/libero/libero/bddl_files",
    )
    assert len(resolved) == 40
    assert len(set(resolved.values())) == 40


def test_multitask_payload_keeps_task_specific_external_camera():
    first = exporter.extract_calibration_from_env(
        _MockEnv(), image_size_hw=(512, 512), validation_steps=1
    )
    second_external = first.external_world_to_camera_cv.copy()
    second_external[0, 3] += 0.5
    second = exporter.LiberoCalibration(
        external_intrinsic_cv=first.external_intrinsic_cv,
        wrist_intrinsic_cv=first.wrist_intrinsic_cv,
        external_world_to_camera_cv=second_external,
        ee_to_wrist_camera_cv=first.ee_to_wrist_camera_cv,
        image_sizes_hw=first.image_sizes_hw,
        validation=first.validation,
    )
    states = np.asarray(
        [
            [0.4, -0.1, 0.8, 0.0, 0.0, 0.0],
            [0.5, -0.1, 0.8, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    provenance = [
        {
            "task": ["task a"],
            "dataset_dir": "/tmp/libero_spatial_no_noops_lerobot",
            "frame_start": 0,
            "frame_end": 1,
        },
        {
            "task": ["task b"],
            "dataset_dir": "/tmp/libero_object_no_noops_lerobot",
            "frame_start": 1,
            "frame_end": 2,
        },
    ]
    payload, report = exporter.build_multitask_export_payload(
        {
            ("libero_spatial", "task a"): first,
            ("libero_object", "task b"): second,
        },
        states,
        np.asarray([0, 1]),
        np.asarray([1, 2]),
        provenance,
    )
    assert not np.allclose(
        payload["external_world_to_camera_cv"][0],
        payload["external_world_to_camera_cv"][1],
    )
    assert report["num_unique_external_world_to_camera_1e-6"] == 2
    assert report["ee_to_wrist_max_translation_m"] == pytest.approx(0.0)


def test_identity_calibration_is_rejected():
    with pytest.raises(ValueError, match="identity"):
        exporter.LiberoCalibration(
            external_intrinsic_cv=np.eye(3, dtype=np.float32),
            wrist_intrinsic_cv=np.eye(3, dtype=np.float32),
            external_world_to_camera_cv=np.eye(4, dtype=np.float32),
            ee_to_wrist_camera_cv=np.eye(4, dtype=np.float32),
            image_sizes_hw=np.asarray([[512, 512], [512, 512]]),
            validation={},
        ).validate()
