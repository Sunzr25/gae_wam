from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from gae_wam.diagnostics.effect_consistency import (
    VisualEffect,
    image_fidelity_metrics,
    triplet_effect_metrics,
)
from gae_wam.diagnostics.future_action import (
    action_equivalence,
    infer_action_and_endpoint,
)
from gae_wam.diagnostics.phase_sampling import (
    DemonstrationMotionProfile,
    PHASES,
    select_phase_states,
)
from gae_wam.diagnostics.targeted_replay import (
    capture_simulator_snapshot,
    restore_simulator_snapshot,
    snapshot_state_error,
)
from scripts.analysis.run_future_action_targeted_replay import _resolve_target_instance
from scripts.analysis.segment_future_action_replay_sam3 import _camera_specs


class _DummyModel:
    stack = "flux2"
    action_conditioned_edit_enabled = False

    def infer_action(self, **kwargs):
        generator = torch.Generator().manual_seed(int(kwargs["seed"]))
        return {"action": torch.randn(16, 7, generator=generator)}

    def infer_video_flux2(self, **kwargs):


        kwargs["action_condition"].add_(100.0)
        return {"image": torch.zeros(3, 16, 32)}


class _FakeSim:
    def __init__(self):
        self.state = np.arange(8, dtype=np.float64)

    def get_state(self):
        return self

    def flatten(self):
        return self.state.copy()

    def set_state_from_flattened(self, value):
        self.state = np.asarray(value, dtype=np.float64).copy()

    def forward(self):
        pass


class _FakeEnv:
    def __init__(self):
        self.sim = _FakeSim()

    def regenerate_obs_from_state(self, state):
        self.sim.set_state_from_flattened(state)
        return {"state": self.sim.state.copy()}


def test_diagnostic_action_is_identical_for_twenty_inputs():
    model = _DummyModel()
    errors = []
    for index in range(20):
        kwargs = {
            "prompt": f"task {index}",
            "input_image": torch.zeros(1, 3, 16, 32),
            "action_horizon": 16,
            "seed": 42 + index,
        }
        original = model.infer_action(**kwargs)["action"]
        diagnostic = infer_action_and_endpoint(model, kwargs)
        errors.append(action_equivalence(original, diagnostic.action))
        assert diagnostic.predicted_endpoint.shape == (16, 32, 3)
    assert max(item["max_abs_error"] for item in errors) == 0.0
    assert np.mean([item["mean_abs_error"] for item in errors]) == 0.0


def test_snapshot_restore_is_exact_and_restores_process_rngs():
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    env = _FakeEnv()
    snapshot = capture_simulator_snapshot(env)
    expected = (random.random(), np.random.rand(), torch.rand(()).item())
    env.sim.state += 3.0
    random.random()
    np.random.rand()
    torch.rand(())
    restore_simulator_snapshot(env, snapshot)
    actual = (random.random(), np.random.rand(), torch.rand(()).item())
    assert snapshot_state_error(env, snapshot) == 0.0
    assert actual == expected


def test_manifest_primary_target_overrides_mapping_order():
    mapping = {"put both objects away": ["first_object", "moving_object"]}
    identity = {"primary_target_instance": "moving_object"}
    assert (
        _resolve_target_instance(identity, "put both objects away", mapping)
        == "moving_object"
    )


def test_multi_target_identity_requires_frozen_primary_target():
    mapping = {"put both objects away": ["first_object", "second_object"]}
    try:
        _resolve_target_instance({}, "put both objects away", mapping)
    except ValueError as error:
        assert "must freeze primary_target_instance" in str(error)
    else:
        raise AssertionError("Missing multi-target primary target was accepted.")


def test_sam_prompt_tracks_the_manifest_selected_target() -> None:
    task = "put first and second objects away"
    prompt_map = {
        task: [
            {"target": "first", "aliases": ["first object"]},
            {"target": "second", "aliases": ["second object"]},
        ]
    }
    target_map = {task: ["first_object_1", "second_object_1"]}

    specs = _camera_specs(prompt_map, target_map, task, "second_object_1", 0)

    assert len(specs) == 1
    assert specs[0].target == "second:second_object_1"
    assert specs[0].min_instances == 1
    assert {candidate.text for candidate in specs[0].candidates} == {"second object"}
    assert {candidate.selection for candidate in specs[0].candidates} == {
        "max_reference_overlap"
    }


def test_image_fidelity_identity():
    image = np.full((8, 8, 3), 127, dtype=np.uint8)
    metrics = image_fidelity_metrics(image, image)
    assert metrics["mae"] == 0.0
    assert metrics["psnr"] > 100.0


def test_phase_selector_is_balanced_and_uses_demo_motion():
    frames = 112
    horizon = 16
    position = np.zeros((frames, 3), dtype=np.float32)


    position[31:71, 0] = np.linspace(0.0, 0.08, 40)
    position[71:, 0] = 0.08
    position[76:96, 1] = np.linspace(0.0, 0.05, 20)
    position[96:, 1] = 0.05
    velocity = np.zeros(frames, dtype=np.float32)
    velocity[1:] = np.linalg.norm(position[1:] - position[:-1], axis=-1)
    effect = np.linalg.norm(position[horizon:] - position[:-horizon], axis=-1)
    cumulative = np.linalg.norm(position[:-horizon] - position[0], axis=-1)
    contact = np.zeros(frames, dtype=bool)
    contact[30:96] = True
    profile = DemonstrationMotionProfile(
        moments=np.zeros((frames, 1, 3), dtype=np.float32),
        validity=np.ones((frames, 1), dtype=bool),
        velocity=velocity,
        horizon_effect=effect,
        cumulative_displacement=cumulative,
        contact=contact,
        horizon=horizon,
    )
    selected = select_phase_states(profile, states_per_phase=2)
    assert tuple(selected) == PHASES
    assert all(len(selected[phase]) == 2 for phase in PHASES)
    flattened = [frame for phase in PHASES for frame in selected[phase]]
    assert len(set(flattened)) == 8
    assert max(effect[frame] for frame in selected["no_effect_approach"]) == 0.0
    assert min(effect[frame] for frame in selected["active_manipulation"]) > 0.02
    assert min(effect[frame] for frame in selected["placement_late_effect"]) > 0.01


def _effect(values, *, confidence=0.8):
    values = np.asarray(values, dtype=np.float32)
    return VisualEffect(
        values=values,
        weights=np.ones_like(values),
        validity=np.ones_like(values, dtype=bool),
        two_d_dim=6,
        metrics={"three_d_pair_mean_confidence": confidence},
    )


def test_triplet_effect_metrics_separates_visual_action_and_closure():
    demo = _effect([0.2, 0, 0, 0.2, 0, 0, 0.1, 0, 0])
    visual = _effect([0.3, 0, 0, 0.3, 0, 0, 0.2, 0, 0])
    executed = _effect([0.1, 0, 0, 0.1, 0, 0, 0.0, 0, 0])
    metrics = triplet_effect_metrics(
        visual=visual,
        executed=executed,
        demo=demo,
        object_translation_exec_m=np.asarray([0.0, 0.0, 0.0]),
        object_translation_demo_m=np.asarray([0.02, 0.0, 0.0]),
    )
    assert np.isclose(metrics["e_visual_2d"], 0.1 / 3.0)
    assert np.isclose(metrics["e_action_2d"], 0.1 / 3.0)
    assert np.isclose(metrics["e_closure_2d"], 0.2 / 3.0)
    assert np.isclose(metrics["e_visual_3d_l2_m"], 0.02)
    assert np.isclose(metrics["e_action_3d_l2_m"], 0.02)
    assert np.isclose(metrics["e_closure_3d_l2_m"], 0.04)


def test_triplet_3d_requires_high_confidence_visual_teacher():
    visual = _effect(np.zeros(9), confidence=0.49)
    metrics = triplet_effect_metrics(
        visual=visual,
        executed=_effect(np.zeros(9)),
        demo=_effect(np.zeros(9)),
        object_translation_exec_m=np.zeros(3),
        object_translation_demo_m=np.zeros(3),
    )
    assert metrics["effect_3d_teacher_valid"] is True
    assert metrics["effect_3d_high_confidence_valid"] is False
    assert np.isnan(metrics["e_closure_3d_l2_m"])


def test_frozen_manifest_contract():
    root = Path(__file__).resolve().parents[1]
    path = root / "artifacts/future_action_targeted_replay/v1/sampling_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["selection_status"] == "frozen_before_model_inference"
    assert payload["outcome_conditioned_selection"] is False
    assert len(payload["full_primary"]) == 320
    assert len(payload["smoke_primary"]) == 16
    assert not any(
        "success" in item or "failure" in item
        for item in payload["full_primary"] + payload["smoke_primary"]
    )
