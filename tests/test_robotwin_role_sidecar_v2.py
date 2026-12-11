from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from scripts.data.robotwin_role_sidecar import (
    MOVE_EVENT_SCHEMA_VERSION,
    PILOT_ROLE_DEFINITIONS,
    ROLE_SIDECAR_FORMAT,
    ROLE_SIDECAR_VERSION,
    SCIENTIFIC_ACTION_HORIZON,
    PhysicalIntervention,
    RoleFrameRecorder,
    apply_physical_intervention,
    build_action_chunk_event_context,
    capture_role_frame,
    default_interventions,
    resolve_move_event,
    role_schema,
    scientific_anchor_event_context,
    validate_role_arrays,
)


class FakePose:
    def __init__(self, p, q=(1.0, 0.0, 0.0, 0.0)):
        self.p = np.asarray(p, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float64)


class FakeEntity:
    def __init__(self, xyz):
        self.pose = FakePose(xyz)

    def get_pose(self):
        return self.pose

    def set_pose(self, pose):
        self.pose = pose


class FakeActor:
    def __init__(self, xyz):
        self.actor = FakeEntity(xyz)

    def get_pose(self):
        return self.actor.get_pose()

    def get_functional_point(self, index, ret="list"):
        offset = np.asarray((0.0, 0.0, 0.01 * int(index)), dtype=np.float64)
        pose = FakePose(self.get_pose().p + offset)
        return pose if ret == "pose" else pose.p.tolist() + pose.q.tolist()


class FakeRobot:
    def get_left_gripper_val(self):
        return 0.2

    def get_right_gripper_val(self):
        return 0.7


class FakeHandoverRollout:
    """Small task exposing the same seven top-level move calls as upstream."""

    def __init__(self, *, pictures_per_move: int = 4):
        self.box = FakeActor((-0.2, 0.1, 0.84))
        self.target_box = FakeActor((0.2, 0.18, 0.75))
        self.robot = FakeRobot()
        self.save_data = True
        self.pictures_per_move = int(pictures_per_move)
        self.picture_count = 0

    def get_arm_pose(self, side):
        return [-0.4 if side == "left" else 0.4, 0.0, 0.9, 1, 0, 0, 0]

    def _take_picture(self):
        self.picture_count += 1

    def move(self, *args, **kwargs):
        del args, kwargs
        for _ in range(self.pictures_per_move):
            self._take_picture()


class FakePlaceCansTask:
    def __init__(self):
        self.object1 = FakeActor((-0.2, -0.1, 0.8))
        self.object2 = FakeActor((0.2, -0.1, 0.8))
        self.plasticbox = FakeActor((0.0, -0.12, 0.75))
        self.robot = FakeRobot()

    def get_arm_pose(self, side):
        return [-0.4 if side == "left" else 0.4, 0.0, 0.9, 1, 0, 0, 0]


class FakeSingleObjectPlacementTask:
    def __init__(self, task_name):
        if task_name == "move_pillbottle_pad":
            self.pillbottle = FakeActor((0.18, -0.04, 0.80))
            self.pad = FakeActor((0.12, -0.15, 0.74))
        elif task_name == "place_container_plate":
            self.container = FakeActor((-0.23, -0.03, 0.80))
            self.plate = FakeActor((-0.05, -0.12, 0.74))
        else:
            raise KeyError(task_name)
        self.robot = FakeRobot()

    def get_arm_pose(self, side):
        return [-0.4 if side == "left" else 0.4, 0.0, 0.9, 1, 0, 0, 0]


def _record_complete_handover(*, pictures_per_move: int = 4):
    task = FakeHandoverRollout(pictures_per_move=pictures_per_move)
    recorder = RoleFrameRecorder("handover_block")
    recorder.attach(task)
    for raw_move_index in range(7):
        task.move(raw_move_index)
    return task, recorder


def test_handover_schema_exactly_matches_all_seven_upstream_moves():
    schema = role_schema("handover_block")
    assert ROLE_SIDECAR_VERSION == 2
    assert ROLE_SIDECAR_FORMAT == "robotwin2_role_sidecar_v2"
    assert schema["format"] == ROLE_SIDECAR_FORMAT
    assert schema["schema_version"] == 2
    assert schema["move_event_schema_version"] == MOVE_EVENT_SCHEMA_VERSION
    assert schema["move_event_count"] == 7
    assert [item["event"] for item in schema["move_events"]] == [
        "first_arm_grasp",
        "first_arm_lift",
        "move_to_transfer_pose",
        "receiver_grasp",
        "giver_release",
        "giver_retreat",
        "place_on_target",
    ]
    assert schema["move_events"][5]["phase"] == "handover"
    assert schema["move_events"][6]["phase"] == "release"
    assert len(schema["move_event_schema_sha256"]) == 64
    int(schema["move_event_schema_sha256"], 16)
    assert len(schema["role_schema_sha256"]) == 64
    int(schema["role_schema_sha256"], 16)
    assert schema["scientific_action_contract"] == {
        "action_horizon": 16,
        "expert_action_offset": 1,
        "source_slice": "joint_action[t + 1 : t + 17]",
        "tail_padding_allowed": False,
    }


def test_capture_preserves_raw_move_index_and_never_clamps_out_of_range():
    task = FakeHandoverRollout()
    task._role_sidecar_handover_giver = "left"
    final_frame = capture_role_frame(task, "handover_block", event_index=6)
    assert final_frame["raw_move_index"] == np.int16(6)
    assert final_frame["event_index"] == np.int16(6)
    assert final_frame["event"] == "place_on_target"
    assert final_frame["phase_name"] == "release"
    np.testing.assert_array_equal(
        final_frame["manipuland_eef_assignment"],
        [[False, True], [False, False]],
    )
    np.testing.assert_array_equal(
        final_frame["manipuland_goal_assignment"],
        [[False, True], [False, False]],
    )

    for raw_move_index in (-1, 7):
        with pytest.raises(IndexError, match="refusing to clamp or swallow"):
            capture_role_frame(
                task, "handover_block", event_index=raw_move_index
            )


def test_place_cans_has_two_visible_goals_fixed_arms_and_declared_interventions():
    task = FakePlaceCansTask()
    frame = capture_role_frame(task, "place_cans_plasticbox", event_index=4)
    assert frame["errors"] == []
    np.testing.assert_allclose(frame["manipuland_xyz"][:, 0], [-0.2, 0.2])
    np.testing.assert_allclose(frame["goal_xyz"][:, 2], [0.76, 0.75])
    np.testing.assert_array_equal(
        frame["manipuland_eef_assignment"], [[True, False], [False, True]]
    )
    np.testing.assert_array_equal(
        frame["manipuland_goal_assignment"], [[True, False], [False, True]]
    )

    object2_before = task.object2.get_pose().p.copy()
    box_before = task.plasticbox.get_pose().p.copy()
    apply_physical_intervention(
        task,
        "place_cans_plasticbox",
        PhysicalIntervention("m", "M_SHIFT", (0.0, 0.04, 0.0)),
    )
    np.testing.assert_allclose(task.object1.get_pose().p, [-0.2, -0.06, 0.8])
    np.testing.assert_allclose(task.object2.get_pose().p, object2_before)
    np.testing.assert_allclose(task.plasticbox.get_pose().p, box_before)

    apply_physical_intervention(
        task,
        "place_cans_plasticbox",
        PhysicalIntervention("g", "G_SHIFT", (0.04, 0.0, 0.0)),
    )
    np.testing.assert_allclose(task.plasticbox.get_pose().p, [0.04, -0.12, 0.75])


@pytest.mark.parametrize(
    (
        "task_name",
        "manipuland_attribute",
        "goal_attribute",
        "goal_functional_point",
        "expected_arm_assignment",
    ),
    [
        (
            "move_pillbottle_pad",
            "pillbottle",
            "pad",
            1,
            [[False, True], [False, False]],
        ),
        (
            "place_container_plate",
            "container",
            "plate",
            0,
            [[True, False], [False, False]],
        ),
    ],
)
def test_calibration_tasks_bind_visible_roles_and_track_geometry_dynamically(
    task_name,
    manipuland_attribute,
    goal_attribute,
    goal_functional_point,
    expected_arm_assignment,
):
    task = FakeSingleObjectPlacementTask(task_name)
    manipuland = getattr(task, manipuland_attribute)
    goal = getattr(task, goal_attribute)
    frame_before = capture_role_frame(task, task_name, event_index=0)
    assert frame_before["errors"] == []
    np.testing.assert_allclose(
        frame_before["manipuland_xyz"][0], manipuland.get_pose().p
    )
    np.testing.assert_allclose(
        frame_before["goal_xyz"][0],
        goal.get_functional_point(goal_functional_point, "pose").p,
    )
    np.testing.assert_array_equal(
        frame_before["manipuland_eef_assignment"], expected_arm_assignment
    )
    np.testing.assert_array_equal(
        frame_before["manipuland_goal_assignment"],
        [[True, False], [False, False]],
    )

    manipuland_before = manipuland.get_pose().p.copy()
    goal_before = goal.get_pose().p.copy()
    apply_physical_intervention(
        task,
        task_name,
        PhysicalIntervention("m_pos_02cm", "M_SHIFT", (0.0, 0.02, 0.0)),
    )
    np.testing.assert_allclose(
        manipuland.get_pose().p, manipuland_before + [0.0, 0.02, 0.0]
    )
    np.testing.assert_allclose(goal.get_pose().p, goal_before)

    apply_physical_intervention(
        task,
        task_name,
        PhysicalIntervention("g_pos_02cm", "G_SHIFT", (0.02, 0.0, 0.0)),
    )
    np.testing.assert_allclose(goal.get_pose().p, goal_before + [0.02, 0.0, 0.0])
    frame_after = capture_role_frame(task, task_name, event_index=0)
    np.testing.assert_allclose(
        frame_after["goal_xyz"][0] - frame_before["goal_xyz"][0],
        [0.02, 0.0, 0.0],
        atol=1e-7,
    )


@pytest.mark.parametrize("task_name", ["move_pillbottle_pad", "place_container_plate"])
@pytest.mark.parametrize("magnitude_m", [0.01, 0.02, 0.04])
def test_calibration_task_default_interventions_use_preregistered_axes(
    task_name, magnitude_m
):
    m_shift, g_shift, _ = default_interventions(
        task_name, seed=11, magnitude_m=magnitude_m
    )
    m_delta = np.asarray(m_shift.delta_xyz)
    g_delta = np.asarray(g_shift.delta_xyz)
    assert np.flatnonzero(m_delta).tolist() == [1]
    assert np.flatnonzero(g_delta).tolist() == [0]
    assert abs(m_delta[1]) == pytest.approx(magnitude_m)
    assert abs(g_delta[0]) == pytest.approx(magnitude_m)


def test_recorder_writes_strict_raw_timeline_and_16_step_event_context(tmp_path):
    _, recorder = _record_complete_handover(pictures_per_move=4)
    arrays = recorder.arrays()
    np.testing.assert_array_equal(
        np.unique(arrays["raw_move_index"]), np.arange(7, dtype=np.int16)
    )
    np.testing.assert_array_equal(
        arrays["raw_move_index"], arrays["event_index"]
    )
    assert arrays["action_chunk_event_index"].shape == (
        28,
        SCIENTIFIC_ACTION_HORIZON,
    )
    assert arrays["action_chunk_complete"].dtype == np.bool_
    assert bool(arrays["action_chunk_complete"][0])
    assert bool(arrays["action_chunk_crosses_event"][0])
    assert int(arrays["action_chunk_event_transition_count"][0]) == 4
    assert not bool(arrays["action_chunk_complete"][-1])
    assert int(arrays["action_chunk_event_transition_count"][-1]) == -1

    anchor = scientific_anchor_event_context(arrays, 0)
    assert anchor["observation_event_index"] == 0
    assert anchor["target_event_index"] == [
        0,
        0,
        0,
        1,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        3,
        3,
        3,
        3,
        4,
    ]
    assert anchor["action_chunk_crosses_event"] is True
    assert anchor["event_transition_count"] == 4

    output = tmp_path / "role_sidecar_v2"
    manifest = recorder.write(
        output,
        seed=3,
        branch_id="base",
        intervention=None,
    )
    assert manifest["format"] == "robotwin2_role_sidecar_v2"
    assert manifest["rollout_event_schema_validated"] is True
    assert manifest["observed_raw_move_indices"] == list(range(7))
    saved = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert saved["move_event_schema_sha256"] == manifest["move_event_schema_sha256"]
    with np.load(output / "frames.npz", allow_pickle=False) as written:
        np.testing.assert_array_equal(written["raw_move_index"], arrays["raw_move_index"])
        np.testing.assert_array_equal(
            written["action_chunk_crosses_event"],
            arrays["action_chunk_crosses_event"],
        )


def test_recorder_fails_closed_on_extra_or_missing_upstream_move():
    task, recorder = _record_complete_handover(pictures_per_move=1)
    with pytest.raises(IndexError, match="raw move index 7"):
        task.move("unexpected-eighth-move")

    partial_task = FakeHandoverRollout(pictures_per_move=1)
    partial = RoleFrameRecorder("handover_block")
    partial.attach(partial_task)
    for raw_move_index in range(6):
        partial_task.move(raw_move_index)
    with pytest.raises(ValueError, match="must cover exactly raw move indices"):
        partial.arrays()

    arrays = recorder.arrays()
    corrupted = {name: value.copy() for name, value in arrays.items()}
    corrupted["raw_move_index"][-1] = np.int16(5)
    with pytest.raises(ValueError, match="must cover exactly raw move indices"):
        validate_role_arrays("handover_block", corrupted)


def test_action_context_marks_cross_event_without_padding_or_contract_changes():
    events = np.asarray([0] * 20 + [1] * 20, dtype=np.int16)
    context = build_action_chunk_event_context(events)
    assert bool(context["action_chunk_complete"][1])
    assert not bool(context["action_chunk_crosses_event"][1])
    assert int(context["action_chunk_event_transition_count"][1]) == 0
    assert bool(context["action_chunk_crosses_event"][10])
    assert int(context["action_chunk_event_transition_count"][10]) == 1
    assert not bool(context["action_chunk_complete"][-1])
    assert context["action_chunk_event_index"][-1].tolist() == [-1] * 16
    with pytest.raises(ValueError, match="action_horizon is frozen at 16"):
        build_action_chunk_event_context(events, action_horizon=8)
    with pytest.raises(ValueError, match="expert_action_offset is frozen at 1"):
        build_action_chunk_event_context(events, expert_action_offset=0)


@pytest.mark.parametrize(
    ("task_name", "expected_events"),
    [
        ("beat_block_hammer", ["grasp_hammer", "lift_hammer", "strike_block"]),
        (
            "scan_object",
            ["dual_grasp", "dual_lift", "position_scanned_object", "align_scanner"],
        ),
        (
            "put_object_cabinet",
            [
                "grasp_object",
                "grasp_drawer_handle",
                "pull_drawer_1",
                "pull_drawer_2",
                "pull_drawer_3",
                "pull_drawer_4",
                "lift_object",
                "place_in_drawer",
            ],
        ),
        (
            "place_cans_plasticbox",
            [
                "dual_grasp_cans",
                "dual_lift_cans",
                "place_left_can",
                "left_arm_retreat",
                "place_right_can_and_left_return",
                "right_arm_retreat",
                "right_arm_return",
            ],
        ),
        (
            "move_pillbottle_pad",
            ["grasp_pillbottle", "lift_pillbottle", "place_on_pad"],
        ),
        (
            "place_container_plate",
            ["grasp_container", "lift_container", "place_on_plate", "arm_retreat"],
        ),
    ],
)
def test_other_pilot_task_event_schemas_do_not_regress(task_name, expected_events):
    schema = role_schema(task_name)
    assert [item["event"] for item in schema["move_events"]] == expected_events
    assert schema["move_event_count"] == len(expected_events)
    for raw_move_index, expected_event in enumerate(expected_events):
        mapped, event = resolve_move_event(task_name, raw_move_index)
        assert mapped == raw_move_index
        assert event.event == expected_event
    with pytest.raises(IndexError, match="refusing to clamp or swallow"):
        resolve_move_event(task_name, len(expected_events))


    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert len(digest) == 64
    assert PILOT_ROLE_DEFINITIONS[task_name].move_events
