from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.target3d_runtime import (
    CameraGeometry,
    ReplanLatencyTracker,
    aggregate_target_diagnostics,
    choose_dropped_views,
    invoke_target3d_replan,
    libero_geometry_from_sim,
    perturb_geometry,
    robotwin_geometry_from_observation,
    summarize_target_state,
)


def _identity_geometry(views: int = 2) -> CameraGeometry:
    return CameraGeometry(
        camera_intrinsics_cv=np.broadcast_to(
            np.eye(3, dtype=np.float32), (views, 3, 3)
        ).copy(),
        world_to_camera_cv=np.broadcast_to(
            np.eye(4, dtype=np.float32), (views, 4, 4)
        ).copy(),
        view_valid=np.ones(views, dtype=np.bool_),
        camera_image_size=np.full((views, 2), 64, dtype=np.float32),
    )


def test_robotwin_observation_geometry_resizes_intrinsics_and_requires_calibration():
    observation = {"observation": {}}
    for name, shape in zip(
        ("head_camera", "left_camera", "right_camera"),
        ((240, 320), (120, 160), (120, 160)),
    ):
        observation["observation"][name] = {
            "rgb": np.zeros((*shape, 3), dtype=np.uint8),
            "intrinsic_cv": np.asarray(
                [[200.0, 0.0, shape[1] / 2], [0.0, 180.0, shape[0] / 2], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            ),

            "extrinsic_cv": np.eye(4, dtype=np.float32)[:3],
        }
    geometry = robotwin_geometry_from_observation(
        observation,
        output_sizes_hw=((192, 256), (96, 128), (96, 128)),
    )
    assert geometry.camera_intrinsics_cv.shape == (3, 3, 3)
    assert geometry.camera_intrinsics_cv[0, 0, 0] == pytest.approx(160.0)
    assert geometry.camera_intrinsics_cv[0, 1, 1] == pytest.approx(144.0)
    assert geometry.world_to_camera_cv.shape == (3, 4, 4)
    np.testing.assert_allclose(
        geometry.world_to_camera_cv[:, 3, :],
        np.broadcast_to([0, 0, 0, 1], (3, 4)),
    )
    del observation["observation"]["left_camera"]["extrinsic_cv"]
    with pytest.raises(KeyError, match="Do not substitute identity"):
        robotwin_geometry_from_observation(
            observation,
            output_sizes_hw=((192, 256), (96, 128), (96, 128)),
        )


def test_libero_adapter_uses_current_sim_pose_and_pixel_transform():
    model = SimpleNamespace(
        cam_fovy=np.asarray([90.0, 90.0], dtype=np.float32),
        camera_name2id=lambda name: {"agentview": 0, "robot0_eye_in_hand": 1}[name],
    )
    camera_to_world_rotation = np.broadcast_to(
        np.eye(3, dtype=np.float32), (2, 3, 3)
    ).copy()
    data = SimpleNamespace(
        cam_xpos=np.asarray([[1.0, 2.0, 3.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        cam_xmat=camera_to_world_rotation.reshape(2, 9),
    )
    env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data))
    geometry = libero_geometry_from_sim(
        env,
        source_size_hw=(256, 256),
        output_sizes_hw=((224, 224), (224, 224)),
    )
    assert geometry.camera_intrinsics_cv.shape == (2, 3, 3)

    assert geometry.camera_intrinsics_cv[0, 0, 0] < 0
    assert geometry.camera_intrinsics_cv[0, 1, 1] < 0
    assert not np.allclose(geometry.world_to_camera_cv[0], np.eye(4))


def test_camera_drop_and_calibration_noise_are_reproducible():
    dropped = choose_dropped_views(3, drop_count=1, seed=7)
    first = perturb_geometry(
        _identity_geometry(3),
        dropped_views=dropped,
        rotation_std_deg=1.0,
        translation_std_m=0.01,
        intrinsics_std_fraction=0.02,
        seed=13,
    )
    second = perturb_geometry(
        _identity_geometry(3),
        dropped_views=dropped,
        rotation_std_deg=1.0,
        translation_std_m=0.01,
        intrinsics_std_fraction=0.02,
        seed=13,
    )
    np.testing.assert_allclose(first.world_to_camera_cv, second.world_to_camera_cv)
    assert int(first.view_valid.sum()) == 2


class _MockTarget3DModel:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def infer_action(self, **kwargs):
        self.calls.append(kwargs)
        previous = kwargs["previous_target_state"]
        generation = 0 if previous is None else previous["generation"] + 1
        return {
            "action": torch.zeros(2, 7),
            "target_state": {"generation": generation},
        }


def test_replan_invocation_forwards_geometry_and_persists_only_returned_state():
    model = _MockTarget3DModel()
    prediction, state = invoke_target3d_replan(
        model,
        {"prompt": "pick target", "input_image": torch.zeros(1, 3, 64, 128)},
        geometry=_identity_geometry(),
        previous_target_state=None,
    )
    assert prediction["action"].shape == (2, 7)
    assert state == {"generation": 0}
    _, next_state = invoke_target3d_replan(
        model,
        {"prompt": "pick target", "input_image": torch.zeros(1, 3, 64, 128)},
        geometry=_identity_geometry(),
        previous_target_state=state,
    )
    assert next_state == {"generation": 1}
    assert model.calls[1]["previous_target_state"] is state
    assert model.calls[1]["camera_intrinsics_cv"].shape == (1, 2, 3, 3)
    with pytest.raises(ValueError, match="Online depth/SAM"):
        invoke_target3d_replan(
            model,
            {"pseudo_depth": torch.ones(1)},
            geometry=_identity_geometry(),
            previous_target_state=None,
        )


def test_latency_tracker_uses_requested_warmup_and_measure_windows(tmp_path):
    tracker = ReplanLatencyTracker(warmup=20, measure=100)
    for index in range(120):
        tracker.add(index / 1000.0)
    summary = tracker.summary()
    assert summary["complete"] is True
    assert summary["measured"] == 100
    assert summary["p50_ms"] == pytest.approx(69.5)
    assert summary["p95_ms"] == pytest.approx(114.05)
    output = tmp_path / "latency.json"
    tracker.save_json(output)
    assert '"p50_ms": 69.5' in output.read_text()


def test_target_state_diagnostics_are_finite_and_aggregated():
    state = SimpleNamespace(
        auxiliary={
            "temporal_previous_weight": torch.tensor([[0.1, 0.3]]),
            "temporal_reprojection_error": torch.tensor([[float("nan"), 0.2]]),
            "temporal_reference_drift": torch.tensor([[0.01, 0.02]]),
            "current_triangulation_valid": torch.tensor([[True, False]]),
            "triangulation_fallback": torch.tensor([[False, True]]),
            "target_action_geometry_score": torch.tensor([[0.7]]),
            "target_action_semantic_score": torch.tensor([[0.8]]),
            "target_action_reliability_score": torch.tensor([[0.56]]),
            "target_action_base_gate": torch.tensor([[0.56]]),
            "target_action_utility": torch.tensor([0.75]),
            "target_action_utility_gate": torch.tensor([0.5]),
            "target_action_final_gate": torch.tensor([[0.28]]),
            "target_action_cap_scale": torch.tensor([0.9]),
            "target_action_cap_saturated": torch.tensor([0.0]),
        }
    )
    summary = summarize_target_state(state)
    assert summary["previous_weight_mean"] == pytest.approx(0.2)
    assert summary["reprojection_error_mean"] == pytest.approx(0.2)
    assert summary["current_triangulation_valid_fraction"] == pytest.approx(0.5)
    assert summary["target_action_geometry_score_mean"] == pytest.approx(0.7)
    assert summary["target_action_semantic_score_mean"] == pytest.approx(0.8)
    assert summary["target_action_base_gate_mean"] == pytest.approx(0.56)
    assert summary["target_action_utility_gate_mean"] == pytest.approx(0.5)
    assert summary["target_action_final_gate_mean"] == pytest.approx(0.28)
    assert summary["target_action_cap_saturated_mean"] == pytest.approx(0.0)
    aggregate = aggregate_target_diagnostics([summary, summary])
    assert aggregate["replans"] == 2
    assert aggregate["previous_weight_mean"]["p95"] == pytest.approx(0.2)
