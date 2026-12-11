from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle

import h5py
import numpy as np
import pytest

import scripts.data.generate_robotwin2_matched_interventions as matched_generator
from scripts.data.generate_robotwin2_matched_interventions import (
    ACTION_HORIZON,
    ALIGNMENT_PROGRESS_BINS,
    EXPERT_ACTION_OFFSET,
    FAILURE_RECEIPT_FORMAT,
    PAIR_FORMAT,
    _load_existing_complete_group,
    _validate_measured_translation,
    collect_matched_seed,
    inspect_ffmpeg,
    preflight,
    rebuild_pair_manifest_from_completed_group,
    validate_bound_raw_artifacts,
    validate_pair_manifest,
)
from scripts.data.robotwin_role_sidecar import (
    GOAL_TYPES,
    PILOT_ROLE_DEFINITIONS,
    PILOT_TASKS,
    ROLE_SIDECAR_FORMAT,
    PhysicalIntervention,
    RoleFrameRecorder,
    apply_physical_intervention,
    capture_role_frame,
    default_interventions,
    role_schema,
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
    def __init__(self, xyz, functional_offsets=((0.0, 0.0, 0.0), (0.0, 0.0, 0.02))):
        self.actor = FakeEntity(xyz)
        self.functional_offsets = tuple(
            np.asarray(offset, dtype=np.float64) for offset in functional_offsets
        )

    def get_pose(self):
        return self.actor.get_pose()

    def get_functional_point(self, index, ret="list"):
        pose = FakePose(self.get_pose().p + self.functional_offsets[index])
        return pose if ret == "pose" else pose.p.tolist() + pose.q.tolist()


class FakeRobot:
    def get_left_gripper_val(self):
        return 0.2

    def get_right_gripper_val(self):
        return 0.7


class FakeScanTask:
    def __init__(self):
        self.scanner = FakeActor((-0.2, -0.1, 0.8))
        self.object = FakeActor((0.2, -0.1, 0.8))
        self.left_object_target_pose = [-0.03, -0.02, 0.95, 1, 0, 0, 0]
        self.right_object_target_pose = [0.03, -0.02, 0.95, 1, 0, 0, 0]
        self.robot = FakeRobot()

    def get_arm_pose(self, side):
        return [-0.4 if side == "left" else 0.4, 0.0, 0.9, 1, 0, 0, 0]


class FakeHandoverTask:
    def __init__(self):
        self.box = FakeActor((-0.2, 0.1, 0.84))
        self.target_box = FakeActor((0.2, 0.18, 0.75))
        self.robot = FakeRobot()
        self._role_sidecar_handover_giver = "left"

    def get_arm_pose(self, side):
        return [-0.4 if side == "left" else 0.4, 0.0, 0.9, 1, 0, 0, 0]


class FakeBeatTask:
    def __init__(self):
        self.hammer = FakeActor((0.0, -0.06, 0.783))
        self.block = FakeActor((0.2, 0.05, 0.76))
        self.robot = FakeRobot()
        self.plan_success = True
        self.save_data = False
        self.left_joint_path = []
        self.right_joint_path = []
        self.frame_index = 0
        self.setup_kwargs = None
        self.stable_check_calls = 0

    def setup_demo(self, **kwargs):
        self.setup_kwargs = kwargs
        assert kwargs["need_plan"] is True
        assert "left_joint_path" not in kwargs
        assert "right_joint_path" not in kwargs
        self.save_data = kwargs["save_data"]

    def get_arm_pose(self, side):
        return [-0.35 if side == "left" else 0.35, 0.0, 0.9, 1, 0, 0, 0]

    def check_stable(self):
        self.stable_check_calls += 1
        return True, []

    def geobind_capture_nuisance_snapshot(self, *, task_name, config):
        camera = {
            "intrinsic_cv": np.eye(3).tolist(),
            "extrinsic_cv": np.eye(4)[:3].tolist(),
            "cam2world_gl": np.eye(4).tolist(),
        }
        actors = []
        for scene_id, name, attribute, actor in (
            (1, "hammer", "hammer", self.hammer),
            (2, "block", "block", self.block),
        ):
            pose = actor.get_pose()
            actors.append(
                {
                    "scene_id": scene_id,
                    "name": name,
                    "pose": {"p": pose.p.tolist(), "q_wxyz": pose.q.tolist()},
                    "task_attributes": [attribute],
                }
            )
        articulation = lambda side: {
            "binding": f"robot.{side}_entity",
            "bindings": [f"robot.{side}_entity"],
            "scene_identity": {
                "key": f"entity:{100 if side == 'left' else 101}",
                "articulation_scene_id": 100 if side == "left" else 101,
                "link_scene_ids": [10 if side == "left" else 11],
            },
            "name": side,
            "qpos": [0.0, 0.0],
            "qlimits": matched_generator._joint_limit_payload(
                [[-1.0, 1.0], [-1.0, 1.0]],
                field_path=f"articulations.robot.{side}_entity.qlimits",
            ),
            "link_scene_ids": [10 if side == "left" else 11],
            "link_names": [f"{side}_link"],
        }
        return {
            "format": matched_generator.NUISANCE_CAPTURE_PROTOCOL,
            "camera_capture_protocol": matched_generator.CAMERA_CAPTURE_PROTOCOL,
            "task_name": task_name,
            "task_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "task_config_sha256": matched_generator.stable_fingerprint(dict(config)),
            "robot": {
                "left": {"qpos": [0.0, 0.0], "entity_name": "left", "active_joint_names": ["l0", "l1"]},
                "right": {"qpos": [0.0, 0.0], "entity_name": "right", "active_joint_names": ["r0", "r1"]},
            },
            "cameras": {"head_camera": camera},
            "actors": actors,
            "articulations": [articulation("left"), articulation("right")],
            "articulation_enumeration": {
                "format": matched_generator.ARTICULATION_ENUMERATION_PROTOCOL,
                "enumeration_api": "scene.get_all_articulations",
                "scene_reported_count": 0,
                "unique_articulation_count": 2,
                "candidate_binding_count": 2,
                "robot_bindings": ["robot.left_entity", "robot.right_entity"],
                "scene_bindings": [],
                "task_bindings": [],
                "scene_reported_articulation_keys": [],
                "captured_unique_articulation_keys": ["entity:100", "entity:101"],
            },
            "virtual_task_state": {},
            "model_identity": {
                "task_actor_bindings": [
                    {"task_attribute": "hammer", "scene_entity_ids": [1]},
                    {"task_attribute": "block", "scene_entity_ids": [2]},
                ],
                "task_info": {},
            },
        }

    def _take_picture(self):
        if self.save_data:
            self.frame_index += 1

    def move(self, marker):
        self._take_picture()

    def play_once(self):


        h = self.hammer.get_pose().p.astype(np.float32)
        b = self.block.get_pose().p.astype(np.float32)
        self.left_joint_path = [{"status": "Success", "position": h[None]}]
        self.right_joint_path = [{"status": "Success", "position": b[None]}]
        self.move("grasp")
        self.move("lift")
        self.move("strike")


        for _ in range(ACTION_HORIZON):
            self._take_picture()
        return {}

    def check_success(self):
        return True

    def save_traj_data(self, index):
        path = Path(self.setup_kwargs["save_path"]) / "_traj_data"
        path.mkdir(parents=True, exist_ok=True)
        (path / f"episode{index}.marker").write_text("fresh-plan")
        with (path / f"episode{index}.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "left_joint_path": self.left_joint_path,
                    "right_joint_path": self.right_joint_path,
                },
                handle,
            )

    def merge_pkl_to_hdf5_video(self):
        root = Path(self.setup_kwargs["save_path"])
        (root / "data").mkdir(exist_ok=True)
        with h5py.File(root / "data" / "episode0.hdf5", "w") as archive:
            archive.create_dataset(
                "joint_action/vector",
                data=np.zeros((self.frame_index, 14), dtype=np.float32),
            )

    def remove_data_cache(self):
        return None

    def close_env(self, clear_cache=False):
        return None


class FakeBeatNoCrossTask(FakeBeatTask):
    """Fake official rollout whose first 16 action targets stay in event 0."""

    def play_once(self):
        h = self.hammer.get_pose().p.astype(np.float32)
        b = self.block.get_pose().p.astype(np.float32)
        self.left_joint_path = [{"status": "Success", "position": h[None]}]
        self.right_joint_path = [{"status": "Success", "position": b[None]}]
        for marker in ("grasp", "lift", "strike"):
            self.move(marker)
            for _ in range(ACTION_HORIZON):
                self._take_picture()
        return {}


def _trusted_renderer_setup_exception(
    message="failed to find a rendering device",
):
    renderer_namespace = {}
    exec(
        compile(
            "def __init__():\n" f"    raise RuntimeError({message!r})\n",
            "/tmp/trusted/sapien/wrapper/renderer.py",
            "exec",
        ),
        renderer_namespace,
    )
    base_namespace = {}
    exec(
        compile(
            "def setup_scene(renderer_constructor):\n"
            "    renderer_constructor()\n",
            "/tmp/trusted/envs/_base_task.py",
            "exec",
        ),
        base_namespace,
    )
    try:
        base_namespace["setup_scene"](renderer_namespace["__init__"])
    except RuntimeError as error:
        return error
    raise AssertionError("test did not produce the renderer setup exception")


def _trusted_renderer_cleanup_exception():
    namespace = {}
    exec(
        compile(
            "def close_env():\n"
            "    raise RuntimeError('failed to find a rendering device')\n",
            "/tmp/trusted/envs/_base_task.py",
            "exec",
        ),
        namespace,
    )
    try:
        namespace["close_env"]()
    except RuntimeError as error:
        return error
    raise AssertionError("test did not produce the renderer cleanup exception")


def test_renderer_failure_classification_requires_exact_trusted_context():
    verified = _trusted_renderer_setup_exception()
    category, stage = matched_generator._classify_collection_failure(
        verified, "task_setup"
    )
    assert (category, stage) == ("infrastructure_failure", "task_setup")
    assert matched_generator._collection_failure_subtype(
        verified,
        failure_category=category,
        failure_stage=stage,
    ) == "rendering_device_unavailable"

    construction = _trusted_renderer_setup_exception()
    construction_category, construction_stage = (
        matched_generator._classify_collection_failure(
            construction, "task_construction"
        )
    )
    assert (construction_category, construction_stage) == (
        "infrastructure_failure",
        "task_construction",
    )

    cleanup = _trusted_renderer_cleanup_exception()
    cleanup_category, cleanup_stage = (
        matched_generator._classify_collection_failure(cleanup, "cleanup")
    )
    assert (cleanup_category, cleanup_stage) == (
        "infrastructure_failure",
        "cleanup",
    )
    assert matched_generator._collection_failure_subtype(
        cleanup,
        failure_category=cleanup_category,
        failure_stage=cleanup_stage,
    ) == "rendering_device_unavailable"

    bare_message = RuntimeError("failed to find a rendering device")
    assert matched_generator._classify_collection_failure(
        bare_message, "task_setup"
    )[0] == "protocol_failure"

    wrong_stage = _trusted_renderer_setup_exception()
    assert matched_generator._classify_collection_failure(
        wrong_stage, "official_expert_play_once"
    )[0] == "protocol_failure"

    near_miss = _trusted_renderer_setup_exception(
        "failed to find rendering device"
    )
    assert matched_generator._classify_collection_failure(
        near_miss, "task_setup"
    )[0] == "protocol_failure"


def test_cleanup_failure_does_not_replace_primary_renderer_failure(tmp_path):
    class SetupAndCleanupFailureTask:
        def setup_demo(self, **_kwargs):
            raise _trusted_renderer_setup_exception()

        def close_env(self, clear_cache=False):
            assert clear_cache is True
            raise RuntimeError("secondary cleanup failure")

    with pytest.raises(
        RuntimeError, match="failed to find a rendering device"
    ) as raised:
        matched_generator.collect_expert_branch(
            task_factory=SetupAndCleanupFailureTask,
            task_name="beat_block_hammer",
            config={},
            seed=0,
            branch_id="base",
            output_dir=tmp_path / "primary_failure",
            intervention=None,
        )
    error = raised.value
    assert str(error) == "failed to find a rendering device"
    assert error.geobind_failure_category == "infrastructure_failure"
    assert error.geobind_failure_subtype == "rendering_device_unavailable"
    assert error.geobind_failure_stage == "task_setup"
    assert any(
        "secondary cleanup failure" in note
        for note in getattr(error, "__notes__", ())
    )


def test_cleanup_renderer_failure_is_raised_when_no_primary_error(tmp_path):
    class CleanupRendererFailureTask(FakeBeatTask):
        def close_env(self, clear_cache=False):
            assert clear_cache is True
            raise _trusted_renderer_cleanup_exception()

    with pytest.raises(
        RuntimeError, match="^failed to find a rendering device$"
    ) as raised:
        matched_generator.collect_expert_branch(
            task_factory=CleanupRendererFailureTask,
            task_name="beat_block_hammer",
            config={},
            seed=0,
            branch_id="base",
            output_dir=tmp_path / "cleanup_failure",
            intervention=None,
        )
    error = raised.value
    assert error.geobind_failure_category == "infrastructure_failure"
    assert error.geobind_failure_subtype == "rendering_device_unavailable"
    assert error.geobind_failure_stage == "cleanup"
    assert (tmp_path / "cleanup_failure" / "branch_manifest.json").is_file()


def test_role_schema_keeps_pilot_roles_independent_and_typed():
    assert set(PILOT_ROLE_DEFINITIONS) == set(PILOT_TASKS)
    scan = role_schema("scan_object")
    assert scan["format"] == ROLE_SIDECAR_FORMAT
    assert [role["role_id"] for role in scan["manipulands"]] == [
        "scanned_object",
        "scanner_tool",
    ]
    cabinet = role_schema("put_object_cabinet")
    assert [role["role_id"] for role in cabinet["manipulands"]] == [
        "portable_object",
        "drawer",
    ]
    goal_types = {
        role["goal_type"]
        for task in PILOT_TASKS
        for role in role_schema(task)["goals"]
    }
    assert goal_types <= GOAL_TYPES
    assert {"actor_functional_point", "articulated_anchor", "virtual_pose", "other_eef"} <= goal_types


def test_scan_frame_resolves_virtual_goal_other_roles_and_both_eefs():
    task = FakeScanTask()
    frame = capture_role_frame(task, "scan_object", event_index=3)
    assert frame["errors"] == []
    assert frame["manipuland_xyz"].shape == (2, 3)
    np.testing.assert_allclose(frame["manipuland_xyz"][:, 0], [0.2, -0.2])

    np.testing.assert_allclose(frame["goal_xyz"][0], [0.03, -0.02, 0.95])
    np.testing.assert_allclose(frame["eef_xyz"][:, 0], [-0.4, 0.4])
    np.testing.assert_allclose(frame["gripper_state"], [0.2, 0.7])
    assert frame["phase_name"] == "interact"
    np.testing.assert_array_equal(
        frame["manipuland_eef_assignment"], [[False, True], [True, False]]
    )
    np.testing.assert_array_equal(
        frame["manipuland_goal_assignment"], [[False, False], [False, True]]
    )


def test_handover_assignment_changes_by_event_without_reinferring_from_moved_box():
    task = FakeHandoverTask()
    before = capture_role_frame(task, "handover_block", event_index=0)
    np.testing.assert_array_equal(
        before["manipuland_eef_assignment"], [[True, False], [False, False]]
    )
    np.testing.assert_array_equal(
        before["manipuland_goal_assignment"], [[True, False], [False, False]]
    )


    task.box.actor.set_pose(FakePose((0.0, 0.0, 0.9)))
    during = capture_role_frame(task, "handover_block", event_index=3)
    after = capture_role_frame(task, "handover_block", event_index=4)
    np.testing.assert_array_equal(
        during["manipuland_eef_assignment"], [[True, True], [False, False]]
    )
    np.testing.assert_array_equal(
        after["manipuland_eef_assignment"], [[False, True], [False, False]]
    )
    np.testing.assert_array_equal(
        after["manipuland_goal_assignment"], [[False, True], [False, False]]
    )


def test_m_and_g_shifts_change_only_the_declared_scene_role():
    m_task = FakeBeatTask()
    block_before = m_task.block.get_pose().p.copy()
    audit = apply_physical_intervention(
        m_task,
        "beat_block_hammer",
        PhysicalIntervention("m", "M_SHIFT", (0.0, 0.04, 0.0)),
    )
    np.testing.assert_allclose(m_task.hammer.get_pose().p, [0.0, -0.02, 0.783])
    np.testing.assert_allclose(m_task.block.get_pose().p, block_before)
    assert audit["action_policy"].startswith("must_reinvoke")

    g_task = FakeBeatTask()
    hammer_before = g_task.hammer.get_pose().p.copy()
    apply_physical_intervention(
        g_task,
        "beat_block_hammer",
        PhysicalIntervention("g", "G_SHIFT", (-0.04, 0.0, 0.0)),
    )
    np.testing.assert_allclose(g_task.block.get_pose().p, [0.16, 0.05, 0.76])
    np.testing.assert_allclose(g_task.hammer.get_pose().p, hammer_before)


def _measured_translation_payload(actual_delta):
    declared = [0.0, 0.04, 0.0]
    immediate = {
        "locator": {
            "kind": "actor_pose",
            "attribute": "hammer",
            "functional_point": None,
            "selector": None,
            "source": "simulator_actor_pose",
        },
        "before_xyz": [0.0, -0.06, 0.7834],
        "after_xyz": [0.0, -0.02, 0.7834],
    }
    measured = {
        "locator": dict(immediate["locator"]),
        "before_xyz": list(immediate["before_xyz"]),
        "after_xyz": (
            np.asarray(immediate["before_xyz"], dtype=np.float64)
            + np.asarray(actual_delta, dtype=np.float64)
        ).tolist(),
        "delta_xyz_actual": list(actual_delta),
        "measurement_stage": "after_single_post_operation_check_stable",
    }
    intervention = {
        "intervention_id": "m_shift_pos_04cm",
        "kind": "M_SHIFT",
        "delta_xyz": declared,
    }
    branch = {
        "branch_id": "m_shift_pos_04cm",
        "intervention_kind": "m_shift",
        "intervention": intervention,
        "role_delta_xyz_actual": [measured],
        "intervention_audit": {
            "intervention": intervention,
            "changes": [immediate],
            "post_settle_changes": [measured],
        },
    }
    member = {
        "branch_id": "m_shift_pos_04cm",
        "intervention_kind": "m_shift",
        "role_delta_xyz_actual": [measured],
    }
    return branch, member


def test_measured_translation_accepts_submillimetre_post_settle_drift():


    branch, member = _measured_translation_payload(
        [0.00017276372091146186, 0.040003370493650436, -4.172325134277344e-7]
    )
    _validate_measured_translation(
        pair_id="realistic-settle",
        branch_payload=branch,
        changed_member=member,
        axis=1,
        direction=1.0,
    )


@pytest.mark.parametrize(
    "actual_delta",
    (
        [0.0012, 0.04, 0.0],
        [0.0, 0.035, 0.0],
        [0.0, -0.04, 0.0],
    ),
)
def test_measured_translation_rejects_material_residual(actual_delta):
    branch, member = _measured_translation_payload(actual_delta)
    with pytest.raises(ValueError, match="requested=.*actual=.*limit="):
        _validate_measured_translation(
            pair_id="invalid-settle",
            branch_payload=branch,
            changed_member=member,
            axis=1,
            direction=1.0,
        )


def test_scan_goal_shift_moves_both_virtual_candidates_not_scene_actors():
    task = FakeScanTask()
    scanner_before = task.scanner.get_pose().p.copy()
    object_before = task.object.get_pose().p.copy()
    apply_physical_intervention(
        task,
        "scan_object",
        PhysicalIntervention("g", "G_SHIFT", (0.0, 0.04, 0.0)),
    )
    assert task.left_object_target_pose[:2] == pytest.approx([-0.03, 0.02])
    assert task.right_object_target_pose[:2] == pytest.approx([0.03, 0.02])
    np.testing.assert_allclose(task.scanner.get_pose().p, scanner_before)
    np.testing.assert_allclose(task.object.get_pose().p, object_before)


def test_scan_mirror_changes_scene_layout_but_keeps_arm_named_work_poses():
    task = FakeScanTask()
    left_target = list(task.left_object_target_pose)
    right_target = list(task.right_object_target_pose)
    apply_physical_intervention(
        task,
        "scan_object",
        PhysicalIntervention("mirror_lr", "MIRROR"),
    )
    assert task.object.get_pose().p[0] == pytest.approx(-0.2)
    assert task.scanner.get_pose().p[0] == pytest.approx(0.2)
    assert task.left_object_target_pose == left_target
    assert task.right_object_target_pose == right_target


def test_d_shift_fails_closed_without_a_stable_distractor_identity():
    task = FakeBeatTask()
    with pytest.raises(NotImplementedError, match="distractor role"):
        apply_physical_intervention(
            task,
            "beat_block_hammer",
            PhysicalIntervention("d", "D_SHIFT", (0.04, 0.0, 0.0)),
        )


def test_default_interventions_are_deterministic_bounded_and_include_mirror():
    first = default_interventions("handover_block", seed=17)
    second = default_interventions("handover_block", seed=17)
    assert first == second
    assert [item.kind for item in first] == ["M_SHIFT", "G_SHIFT", "MIRROR"]
    assert np.linalg.norm(first[0].delta_xyz) == pytest.approx(0.04)
    assert np.linalg.norm(first[1].delta_xyz) == pytest.approx(0.04)


def test_role_timeline_adds_normalized_progress_without_equal_length_assumption():
    task = FakeBeatTask()
    recorder = RoleFrameRecorder("beat_block_hammer")
    recorder.frames = [
        capture_role_frame(task, "beat_block_hammer", event_index=event)
        for event in (0, 0, 0, 1, 1, 2)
    ]
    arrays = recorder.arrays()
    np.testing.assert_allclose(
        arrays["phase_progress"], [0.0, 0.5, 1.0, 0.0, 1.0, 0.5]
    )
    np.testing.assert_array_equal(arrays["progress_bin"], [0, 5, 9, 0, 9, 5])


def test_matched_generator_replans_every_branch_and_writes_auditable_sidecars(tmp_path):
    created = []

    def factory():
        task = FakeBeatTask()
        created.append(task)
        return task

    interventions = default_interventions("beat_block_hammer", seed=3)
    manifest = collect_matched_seed(
        task_factory=factory,
        task_name="beat_block_hammer",
        config={},
        seed=3,
        interventions=interventions,
        output_root=tmp_path,
    )
    assert manifest["format"] == PAIR_FORMAT
    assert manifest["attempt_provenance"]["mode"] == "fresh_collection"
    assert manifest["attempt_provenance"]["scientific_eligible"] is True
    assert validate_bound_raw_artifacts(
        tmp_path / "beat_block_hammer" / "seed_000003", manifest
    )["validated"] is True
    assert manifest["action_horizon"] == ACTION_HORIZON
    assert manifest["expert_action_offset"] == EXPERT_ACTION_OFFSET
    assert manifest["alignment_progress_bins"] == list(ALIGNMENT_PROGRESS_BINS)
    assert manifest["action_chunk_contract"]["tail_padding_allowed"] is False
    assert (
        manifest["action_chunk_contract"]["source_slice"]
        == "joint_action[frame_index + 1 : frame_index + action_horizon + 1]"
    )
    assert len(created) == 5
    assert all(task.setup_kwargs["need_plan"] is True for task in created)
    assert all(task.stable_check_calls == 1 for task in created)
    branches = [manifest["base"], manifest["sham"], *manifest["variants"]]
    assert len({item["expert_invocation_id"] for item in branches}) == 5
    assert len({item["expert_plan_id"] for item in branches}) == 5
    assert manifest["sham"]["intervention_kind"] == "sham_replan"
    assert manifest["sham"]["intervention_applied"] is False
    assert manifest["sham"]["intervention"] is None
    assert manifest["sham"]["role_delta_xyz_actual"] == []


    assert manifest["sham"]["trajectory_sha256"] == manifest["base"]["trajectory_sha256"]
    assert {item["non_intervention_scene_fingerprint"] for item in branches} == {
        manifest["non_intervention_scene_fingerprint"]
    }
    assert all(pair["expert_replanned_in_both_branches"] for pair in manifest["pairs"])
    assert all(pair["action_path_reused"] is False for pair in manifest["pairs"])
    assert len(manifest["pairs"]) == 4
    assert len(manifest["pair_members"]) == 8
    assert {member["pair_member"] for member in manifest["pair_members"]} == {0, 1}
    assert {member["intervention_kind"] for member in manifest["pair_members"]} == {
        "base",
        "sham_replan",
        "m_shift",
        "g_shift",
        "mirror_lr",
    }
    assert all(member["expert_replanned"] for member in manifest["pair_members"])
    assert all(
        member["replan_provenance"] == "fresh_official_play_once_need_plan_true"
        for member in manifest["pair_members"]
    )
    assert all(
        member["role_delta_xyz_actual"]
        for member in manifest["pair_members"]
        if member["pair_member"] == 1
        and member["intervention_kind"] != "sham_replan"
    )
    sham_member = next(
        member
        for member in manifest["pair_members"]
        if member["intervention_kind"] == "sham_replan"
    )
    assert sham_member["role_delta_xyz_actual"] == []
    assert sham_member["intervention_applied"] is False
    assert sham_member["intervention_axis"] == -1
    assert sham_member["intervention_direction"] == 0.0
    assert sham_member["intervention_axis_name"] is None
    assert sham_member["intervention_direction_name"] is None
    assert all(member["need_plan"] is True for member in manifest["pair_members"])
    assert all(
        member["official_expert_entrypoint"] == "play_once"
        for member in manifest["pair_members"]
    )
    assert all(
        member["action_path_reused"] is False
        for member in manifest["pair_members"]
    )
    assert all(
        member["shared_base_seed"] == 3
        and member["episode_id"] == 3
        and member["branch_pair_uid"] == member["pair_uid"]
        for member in manifest["pair_members"]
    )
    assert {pair["intervention_kind"] for pair in manifest["pairs"]} == {
        "sham_replan",
        "m_shift",
        "g_shift",
        "mirror_lr",
    }
    assert {
        (pair["intervention_kind"], pair["intervention_axis"], pair["intervention_direction"])
        for pair in manifest["pairs"]
    } >= {
        ("sham_replan", -1, 0.0),
        ("mirror_lr", 0, -1.0),
    }
    assert {
        (
            pair["intervention_kind"],
            pair["intervention_axis_name"],
            pair["intervention_direction_name"],
        )
        for pair in manifest["pairs"]
    } >= {
        ("sham_replan", None, None),
        ("mirror_lr", "x", "reflection"),
    }
    assert manifest["base_group_id"] == "beat_block_hammer:seed-000003"
    assert manifest["scene_nuisance_hash"] == manifest["base"][
        "pre_operation_nuisance_fingerprint"
    ]
    assert manifest["scene_nuisance_hash"] != manifest[
        "non_intervention_scene_fingerprint"
    ]
    assert manifest["core_complete"] is True
    assert manifest["branch_failures"] == []
    assert manifest["pair_level_completeness"]["optional_stress_complete"] is True
    assert manifest["branch_order"]["actual_attempt_kind_order"] == manifest[
        "branch_order"
    ]["planned_kind_order"]
    assert all(pair["nuisance_diff_audit"]["passed"] for pair in manifest["pairs"])
    assert len(manifest["task_context_hash"]) == 64


    assert (
        manifest["task_context_hash"]
        == "0bea3d630b5db0089ede001ea396c53ab642d658434733a18614e315533b7d8d"
    )
    assert len(manifest["role_schema_hash"]) == 64
    assert all(
        sample["base_group_id"] == manifest["base_group_id"]
        and sample["scene_nuisance_hash"] == manifest["scene_nuisance_hash"]
        and sample["task_context_hash"] == manifest["task_context_hash"]
        and sample["role_schema_hash"] == manifest["role_schema_hash"]
        and sample["phase"] == float(sample["phase_index"])
        for sample in manifest["aligned_samples"]
    )
    initial = [
        sample
        for sample in manifest["aligned_samples"]
        if sample["estimand"] == "initial_state_layout_response"
    ]
    auxiliary = [
        sample
        for sample in manifest["aligned_samples"]
        if sample["estimand"] == "trajectory_total_effect_auxiliary"
    ]

    assert len(initial) == 4
    assert len(auxiliary) == 8
    assert len(manifest["aligned_samples"]) == 12
    assert len({sample["pair_id"] for sample in manifest["aligned_samples"]}) == 12
    assert len(
        {sample["branch_pair_uid"] for sample in manifest["aligned_samples"]}
    ) == 12
    assert all(
        sample["anchor_stage"]
        == "rollout_frame0_post_common_settle_pre_action"
        and all(member["frame_index"] == 0 for member in sample["members"])
        for sample in initial
    )


    assert sum(sample["primary_eligible"] for sample in initial) == 0
    assert manifest["primary_causal_eligible"] is False
    assert all(
        any(member["action_chunk_crosses_event"] for member in sample["members"])
        for sample in initial
    )
    assert all(not sample["primary_eligible"] for sample in auxiliary)
    assert all(
        sample["phase_progress_delta"] == pytest.approx(0.0)
        and sample["action_horizon"] == ACTION_HORIZON
        and sample["expert_action_offset"] == EXPERT_ACTION_OFFSET
        and sample["tail_padding_used"] is False
        and len(sample["members"]) == 2
        and {member["pair_id"] for member in sample["members"]}
        == {sample["pair_id"]}
        and {member["branch_pair_uid"] for member in sample["members"]}
        == {sample["branch_pair_uid"]}
        and all(
            member["action_chunk_complete"] is True
            and member["tail_padding_used"] is False
            and member["expert_action_offset"] == EXPERT_ACTION_OFFSET
            and member["action_chunk_start_frame"]
            == member["frame_index"] + EXPERT_ACTION_OFFSET
            and member["action_chunk_end_exclusive"]
            == member["frame_index"] + EXPERT_ACTION_OFFSET + ACTION_HORIZON
            and member["action_chunk_end_exclusive"]
            <= member["branch_num_role_frames"]
            for member in sample["members"]
        )
        for sample in manifest["aligned_samples"]
    )
    assert any(
        pair["base_trajectory_sha256"] != pair["intervention_trajectory_sha256"]
        for pair in manifest["pairs"]
    )

    group = tmp_path / "beat_block_hammer" / "seed_000003"
    saved = json.loads((group / "pair_manifest.json").read_text())
    assert saved["status"] == "complete"
    for branch in (
        "base",
        "sham_replan",
        *(item.intervention_id for item in interventions),
    ):
        role_root = group / branch / "role_sidecar_v2"
        sidecar = json.loads((role_root / "manifest.json").read_text())
        assert sidecar["status"] == "complete"
        assert sidecar["num_frames"] == ACTION_HORIZON + 3
        with np.load(role_root / "frames.npz", allow_pickle=False) as arrays:
            assert arrays["manipuland_xyz"].shape == (ACTION_HORIZON + 3, 2, 3)
            assert arrays["goal_xyz"].shape == (ACTION_HORIZON + 3, 2, 3)
            assert arrays["manipuland_eef_assignment"].shape == (
                ACTION_HORIZON + 3,
                2,
                2,
            )
            assert arrays["manipuland_goal_assignment"].shape == (
                ACTION_HORIZON + 3,
                2,
                2,
            )
            np.testing.assert_allclose(arrays["phase_progress"][:3], [0.5, 0.5, 0.0])
            np.testing.assert_array_equal(arrays["progress_bin"][:3], [5, 5, 0])

    broken = json.loads(json.dumps(manifest))
    broken_member = broken["pair_members"][1]
    broken_member["expert_replanned"] = False
    next(
        pair for pair in broken["pairs"] if pair["pair_id"] == broken_member["pair_id"]
    )["members"][1]["expert_replanned"] = False
    with pytest.raises(ValueError, match="non-replanned"):
        validate_pair_manifest(broken)

    broken_sham = json.loads(json.dumps(manifest))
    broken_sham_member = next(
        member
        for member in broken_sham["pair_members"]
        if member["intervention_kind"] == "sham_replan"
    )
    broken_sham_member["intervention_applied"] = True
    next(
        pair
        for pair in broken_sham["pairs"]
        if pair["pair_id"] == broken_sham_member["pair_id"]
    )["members"][1]["intervention_applied"] = True
    with pytest.raises(ValueError, match="geometry-preserving sham"):
        validate_pair_manifest(broken_sham)

    broken_alignment = json.loads(json.dumps(manifest))
    broken_alignment["aligned_samples"][0]["members"][1]["event_index"] += 1
    with pytest.raises(ValueError, match="action-event metadata|mixes event/progress"):
        validate_pair_manifest(broken_alignment)

    broken_horizon = json.loads(json.dumps(manifest))
    broken_horizon["aligned_samples"][0]["members"][1][
        "action_chunk_end_exclusive"
    ] += 1
    with pytest.raises(ValueError, match="native complete"):
        validate_pair_manifest(broken_horizon)


    broken_endpoint = json.loads(json.dumps(manifest))
    endpoint_member = broken_endpoint["aligned_samples"][0]["members"][0]
    endpoint_member["frame_index"] = (
        endpoint_member["branch_num_role_frames"] - ACTION_HORIZON
    )
    endpoint_member["action_chunk_start_frame"] = (
        endpoint_member["frame_index"] + EXPERT_ACTION_OFFSET
    )
    endpoint_member["action_chunk_end_exclusive"] = (
        endpoint_member["frame_index"]
        + EXPERT_ACTION_OFFSET
        + ACTION_HORIZON
    )
    with pytest.raises(ValueError, match="native complete"):
        validate_pair_manifest(broken_endpoint)

    broken_anchors = json.loads(json.dumps(manifest))
    broken_anchors["alignment_progress_bins"] = [0, 5, 9]
    with pytest.raises(ValueError, match="pre-registered interior anchors"):
        validate_pair_manifest(broken_anchors)

    broken_scene = json.loads(json.dumps(manifest))
    broken_scene_member = broken_scene["pair_members"][1]
    broken_scene_member["non_intervention_scene_fingerprint"] = "0" * 64
    next(
        pair
        for pair in broken_scene["pairs"]
        if pair["pair_id"] == broken_scene_member["pair_id"]
    )["members"][1]["non_intervention_scene_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="different scene"):
        validate_pair_manifest(broken_scene)

    broken_branch_identity = json.loads(json.dumps(manifest))
    broken_branch_identity["base"]["task_name"] = "scan_object"
    with pytest.raises(ValueError, match="task/seed disagrees"):
        validate_pair_manifest(broken_branch_identity)

    broken_sample_identity = json.loads(json.dumps(manifest))
    broken_sample_identity["aligned_samples"][0]["task_id"] = "scan_object"
    with pytest.raises(ValueError, match="Aligned sample task/seed"):
        validate_pair_manifest(broken_sample_identity)

    broken_pair_branch = json.loads(json.dumps(manifest))
    sham_pair = next(
        pair
        for pair in broken_pair_branch["pairs"]
        if pair["intervention_kind"] == "sham_replan"
    )
    sham_pair["intervention_branch"] = "base"
    with pytest.raises(ValueError, match="branch/member identities"):
        validate_pair_manifest(broken_pair_branch)

    broken_embedded_kind = json.loads(json.dumps(manifest))
    m_branch = next(
        branch
        for branch in broken_embedded_kind["variants"]
        if branch["intervention_kind"] == "m_shift"
    )
    m_branch["intervention"]["kind"] = "G_SHIFT"
    m_branch["intervention_audit"]["intervention"]["kind"] = "G_SHIFT"
    with pytest.raises(ValueError, match="embedded intervention identity"):
        validate_pair_manifest(broken_embedded_kind)

    broken_retry = json.loads(json.dumps(manifest))
    broken_retry["attempt_provenance"].update(
        {
            "mode": "development_retry_terminal_failure",
            "development_retry_terminal_failure_override": True,
            "prior_terminal_failure_receipts": ["failure.json"],
            "scientific_eligible": True,
        }
    )
    with pytest.raises(ValueError, match="Development retry provenance"):
        validate_pair_manifest(broken_retry)

    broken_snapshot_identity = json.loads(json.dumps(manifest))
    broken_snapshot_identity["base"]["pre_operation_nuisance_snapshot"][
        "task_name"
    ] = "scan_object"
    broken_snapshot_identity["base"]["pre_operation_nuisance_fingerprint"] = (
        matched_generator.stable_fingerprint(
            broken_snapshot_identity["base"]["pre_operation_nuisance_snapshot"]
        )
    )
    with pytest.raises(ValueError, match="enumerated nuisance snapshot is invalid"):
        validate_pair_manifest(broken_snapshot_identity)

    broken_raw_hash = json.loads(json.dumps(manifest))
    broken_raw_hash["raw_artifacts"]["branches"]["base"]["files"]["hdf5"][
        "sha256"
    ] = "0" * 64
    validate_pair_manifest(broken_raw_hash)
    with pytest.raises(ValueError, match="raw artifact hash/contract differs"):
        validate_bound_raw_artifacts(
            tmp_path / "beat_block_hammer" / "seed_000003",
            broken_raw_hash,
        )


def test_no_cross_frame0_group_is_primary_causal_eligible(tmp_path: Path):
    interventions = default_interventions("beat_block_hammer", seed=12)[:2]
    manifest = collect_matched_seed(
        task_factory=FakeBeatNoCrossTask,
        task_name="beat_block_hammer",
        config={},
        seed=12,
        interventions=interventions,
        output_root=tmp_path,
    )
    initial = [
        sample
        for sample in manifest["aligned_samples"]
        if sample["estimand"] == "initial_state_layout_response"
    ]
    assert {sample["intervention_kind"] for sample in initial} == {
        "sham_replan",
        "m_shift",
        "g_shift",
    }
    assert all(sample["primary_eligible"] is True for sample in initial)
    assert all(
        not any(member["action_chunk_crosses_event"] for member in sample["members"])
        for sample in initial
    )
    assert manifest["primary_causal_eligible"] is True
    validate_pair_manifest(manifest)
    assert validate_bound_raw_artifacts(
        tmp_path / "beat_block_hammer" / "seed_000012", manifest
    )["validated"] is True


def test_preflight_reports_missing_assets_instead_of_claiming_a_real_pilot(tmp_path):
    root = tmp_path / "RoboTwin"
    (root / "envs").mkdir(parents=True)
    (root / "task_config").mkdir()
    (root / "assets" / "embodiments" / "aloha-agilex").mkdir(parents=True)
    (root / "task_config" / "demo_clean_role_pair_pilot.yml").write_text("{}")
    (root / "assets" / "embodiments" / "aloha-agilex" / "config.yml").write_text("{}")
    for task in PILOT_TASKS:
        (root / "envs" / f"{task}.py").write_text("# task")
    report = preflight(root)
    assert report["ready"] is False
    assert report["real_pilot_generated"] is False
    assert report["fresh_expert_planner"]["ready"] is False
    assert len(report["fresh_expert_planner"]["missing_planner_configs"]) == 2
    assert report["tasks"]["beat_block_hammer"]["missing_object_bundles"] == [
        "020_hammer"
    ]
    assert report["tasks"]["place_cans_plasticbox"]["missing_object_bundles"] == [
        "062_plasticbox",
        "071_can",
    ]
    assert "scan_object" not in report["tasks"]


def test_rebuild_manifest_reaudits_raw_branches_and_never_mutates_them(tmp_path):
    interventions = default_interventions("beat_block_hammer", seed=4)
    original = collect_matched_seed(
        task_factory=lambda: FakeBeatTask(),
        task_name="beat_block_hammer",
        config={},
        seed=4,
        interventions=interventions,
        output_root=tmp_path,
    )
    group = tmp_path / "beat_block_hammer" / "seed_000004"
    legacy_path = group / "pair_manifest.json"
    legacy_bytes = legacy_path.read_bytes()
    raw_paths = sorted(
        path
        for branch in group.iterdir()
        if branch.is_dir()
        for path in branch.rglob("*")
        if path.is_file()
    )
    raw_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in raw_paths
    }

    def fake_hdf5_auditor(path: Path, expected_frames: int):
        with h5py.File(path, "r") as archive:
            assert archive["joint_action/vector"].shape == (expected_frames, 14)
        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "num_frames": expected_frames,
            "num_frame_datasets": 1,
        }

    rebuilt = rebuild_pair_manifest_from_completed_group(
        group_root=group,
        config={},
        hdf5_auditor=fake_hdf5_auditor,
    )
    rebuilt_path = group / "pair_manifest.rebuilt_v2.json"
    assert rebuilt_path.is_file()
    assert legacy_path.read_bytes() == legacy_bytes
    assert raw_hashes == {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in raw_paths
    }
    validate_pair_manifest(rebuilt)
    validate_pair_manifest(json.loads(rebuilt_path.read_text(encoding="utf-8")))
    reused = _load_existing_complete_group(
        tmp_path, task_name="beat_block_hammer", seed=4
    )
    assert reused is not None
    assert reused["base_group_id"] == original["base_group_id"]
    assert rebuilt["task_context_hash"] == original["task_context_hash"]
    assert rebuilt["alignment_progress_bins"] == [1, 5, 8]
    assert len(rebuilt["aligned_samples"]) == 12
    assert all(
        member["expert_action_offset"] == 1
        and member["action_chunk_start_frame"] == member["frame_index"] + 1
        and member["action_chunk_end_exclusive"] == member["frame_index"] + 17
        for sample in rebuilt["aligned_samples"]
        for member in sample["members"]
    )
    assert rebuilt["rebuild_provenance"]["raw_branch_mutation"] is False
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        rebuild_pair_manifest_from_completed_group(
            group_root=group,
            config={},
            hdf5_auditor=fake_hdf5_auditor,
        )


def test_ffmpeg_preflight_requires_an_executable_that_answers_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    executable = tmp_path / "ffmpeg"
    executable.write_text(
        "#!/bin/sh\necho 'ffmpeg version test-fixture'\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    report = inspect_ffmpeg()
    assert report["path"] == str(executable.resolve())
    assert report["version_line"] == "ffmpeg version test-fixture"


def test_pair_wrapper_resolves_versioned_imageio_ffmpeg_via_private_shim():
    wrapper = (
        Path(__file__).resolve().parents[1]
        / "scripts/data/run_robotwin2_geobind_pair_pilot.sh"
    ).read_text(encoding="utf-8")
    assert "imageio_ffmpeg.get_ffmpeg_exe()" in wrapper
    assert "artifacts/runtime/robotwin_ffmpeg/bin" in wrapper
    assert 'FFMPEG_SHIM="${FFMPEG_SHIM_DIR}/ffmpeg"' in wrapper
    assert 'export PATH="${FFMPEG_DIR}:${PATH}"' in wrapper
    assert 'export IMAGEIO_FFMPEG_EXE="${FFMPEG_BIN}"' in wrapper
    assert 'SEEDS="${SEEDS:-0:100}"' in wrapper
    assert "robotwin_role_pairs_v2" in wrapper
    assert "place_cans_plasticbox" in wrapper
    assert 'IFS=\',\' read -r -a TASK_ARRAY <<< "${TASKS}"' in wrapper
    assert 'TASK_ARGS+=(--task "${task_name}")' in wrapper
    assert '"${TASK_ARGS[@]}"' in wrapper
    assert "eval " not in wrapper
    assert (
        'TARGET_SUCCESSFUL_SEEDS_PER_TASK="${TARGET_SUCCESSFUL_SEEDS_PER_TASK:-20}"'
        in wrapper
    )
    assert '--target-successful-seeds-per-task "${TARGET_SUCCESSFUL_SEEDS_PER_TASK}"' in wrapper


def test_failed_seed_collection_removes_every_partial_group_directory(tmp_path):
    def failing_collector(**kwargs):
        kwargs["output_dir"].mkdir(parents=True)
        (kwargs["output_dir"] / "partial.marker").write_text("not evidence")
        raise matched_generator.PlannerTaskFailure("planner unavailable")

    with pytest.raises(RuntimeError, match="planner unavailable"):
        collect_matched_seed(
            task_factory=lambda: FakeBeatTask(),
            task_name="beat_block_hammer",
            config={},
            seed=9,
            interventions=default_interventions("beat_block_hammer", seed=9),
            output_root=tmp_path,
            collector=failing_collector,
        )
    assert not (tmp_path / "beat_block_hammer").exists()
    receipts = list(
        (tmp_path / "_failures" / "beat_block_hammer" / "seed_000009").glob(
            "*.failure.json"
        )
    )
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
    assert receipt["format"] == FAILURE_RECEIPT_FORMAT
    assert receipt["status"] == "failed_candidate_terminal"
    assert receipt["resume_terminal"] is True
    assert receipt["failure_category"] == "planner_task_failure"
    assert receipt["retry_policy"] == "no_retry_without_explicit_development_override"
    assert receipt["complete"] is False
    assert receipt["scientific_evidence"] is False
    assert receipt["failed_branch"] == "base"
    assert receipt["exception_type"] == "PlannerTaskFailure"
    assert receipt["pair_manifest_written"] is False
    assert receipt["final_group_created"] is False
    assert receipt["temporary_group_removed"] is True


def test_play_once_exception_is_protocol_failure_not_candidate_exclusion(tmp_path):
    class PlayOnceBugTask(FakeBeatTask):
        def play_once(self):
            raise ValueError("synthetic task implementation bug")

    with pytest.raises(ValueError, match="implementation bug"):
        collect_matched_seed(
            task_factory=PlayOnceBugTask,
            task_name="beat_block_hammer",
            config={},
            seed=13,
            interventions=default_interventions(
                "beat_block_hammer", seed=13
            ),
            output_root=tmp_path,
        )
    receipt_path = next(
        (tmp_path / "_failures/beat_block_hammer/seed_000013").glob(
            "*.failure.json"
        )
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["failure_stage"] == "official_expert_play_once"
    assert receipt["failure_category"] == "protocol_failure"
    assert receipt["status"] == "failed_protocol_blocking"
    assert receipt["resume_terminal"] is False


def test_explicit_plan_success_false_is_terminal_planner_candidate(tmp_path):
    class ExplicitPlannerFailureTask(FakeBeatTask):
        def play_once(self):
            super().play_once()
            self.plan_success = False

    with pytest.raises(
        matched_generator.PlannerTaskFailure,
        match="Official expert planning failed",
    ):
        collect_matched_seed(
            task_factory=ExplicitPlannerFailureTask,
            task_name="beat_block_hammer",
            config={},
            seed=14,
            interventions=default_interventions(
                "beat_block_hammer", seed=14
            ),
            output_root=tmp_path,
        )
    receipt_path = next(
        (tmp_path / "_failures/beat_block_hammer/seed_000014").glob(
            "*.failure.json"
        )
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["failure_stage"] == "planner_success_check"
    assert receipt["failure_category"] == "planner_task_failure"
    assert receipt["status"] == "failed_candidate_terminal"
    assert receipt["resume_terminal"] is True


def test_optional_mirror_failure_keeps_strict_core_group(tmp_path):
    created = []

    def factory():
        task = FakeBeatTask()
        created.append(task)
        return task

    def fail_only_mirror(**kwargs):
        if kwargs["branch_kind"] == "mirror_lr":
            kwargs["output_dir"].mkdir(parents=True)
            (kwargs["output_dir"] / "partial.marker").write_text("not evidence")
            error = RuntimeError("mirror stress planner failure")
            error.geobind_failure_category = "planner_task_failure"
            error.geobind_failure_stage = "official_expert_play_once"
            raise error
        return matched_generator.collect_expert_branch(**kwargs)

    manifest = collect_matched_seed(
        task_factory=factory,
        task_name="beat_block_hammer",
        config={},
        seed=5,
        interventions=default_interventions("beat_block_hammer", seed=5),
        output_root=tmp_path,
        collector=fail_only_mirror,
    )
    validate_pair_manifest(manifest)
    assert manifest["core_complete"] is True
    assert {pair["intervention_kind"] for pair in manifest["pairs"]} == {
        "sham_replan",
        "m_shift",
        "g_shift",
    }
    assert manifest["pair_level_completeness"]["optional_stress_complete"] is False
    assert len(manifest["branch_failures"]) == 1
    failure = manifest["branch_failures"][0]
    assert failure["optional_stress"] is True
    assert failure["seed_resume_terminal"] is False
    assert failure["failure_category"] == "planner_task_failure"
    group = tmp_path / "beat_block_hammer" / "seed_000005"
    assert not (group / "mirror_lr").exists()
    assert (group / failure["receipt_relative_path"]).is_file()
    assert len(created) == 4


def test_preregistered_order_is_task_seed_only_and_position_balanced():
    for task_name in matched_generator.PRIMARY_SCIENTIFIC_TASKS:
        orders = [
            matched_generator.preregistered_branch_order(
                task_name, seed, include_mirror_stress=True
            )
            for seed in range(5)
        ]
        assert all(set(order) == set(matched_generator.CANONICAL_BRANCH_ORDER) for order in orders)
        for position in range(5):
            assert {order[position] for order in orders} == set(
                matched_generator.CANONICAL_BRANCH_ORDER
            )
        assert orders == [
            matched_generator.preregistered_branch_order(
                task_name, seed, include_mirror_stress=True
            )
            for seed in range(5)
        ]


def test_scientific_preregistration_rejects_a_shrunk_candidate_pool():
    payload, seeds, binding = matched_generator.load_scientific_preregistration()
    canonical = matched_generator.scientific_preregistration_status(
        tasks=payload["primary_tasks"],
        seeds=seeds,
        task_config=payload["task_config"],
        magnitude_m=payload["requested_translation_m"],
        runtime_task_config_sha256_by_task=payload[
            "runtime_task_config_sha256_by_task"
        ],
    )
    assert canonical["matches"] is True
    assert canonical["mismatches"] == []
    assert {
        key: canonical[key]
        for key in (
            "format",
            "protocol_id",
            "relative_path",
            "sha256",
            "ordered_candidate_seeds_sha256",
        )
    } == binding

    shrunk = matched_generator.scientific_preregistration_status(
        tasks=payload["primary_tasks"],
        seeds=seeds[5:],
        task_config=payload["task_config"],
        magnitude_m=payload["requested_translation_m"],
        runtime_task_config_sha256_by_task=payload[
            "runtime_task_config_sha256_by_task"
        ],
    )
    assert shrunk["matches"] is False
    assert shrunk["mismatches"] == ["ordered_candidate_seed_pool_differs"]


def test_preregistered_runtime_task_config_hashes_match_current_merge():
    payload, _, _ = matched_generator.load_scientific_preregistration()
    robotwin_root = matched_generator.REPOSITORY_ROOT / "third_party" / "RoboTwin"
    actual = {
        task: matched_generator.stable_fingerprint(
            matched_generator._load_runtime_config(
                robotwin_root,
                task_name=task,
                task_config=payload["task_config"],
            )
        )
        for task in matched_generator.PRIMARY_SCIENTIFIC_TASKS
    }
    assert actual == payload["runtime_task_config_sha256_by_task"]


def test_infrastructure_failure_receipt_is_typed_and_retryable(tmp_path):
    def infrastructure_failure(**kwargs):
        raise OSError(28, "No space left on device")

    with pytest.raises(OSError):
        collect_matched_seed(
            task_factory=lambda: FakeBeatTask(),
            task_name="beat_block_hammer",
            config={},
            seed=0,
            interventions=default_interventions("beat_block_hammer", seed=0),
            output_root=tmp_path,
            collector=infrastructure_failure,
        )
    receipt_path = next(
        (tmp_path / "_failures/beat_block_hammer/seed_000000").glob(
            "*.failure.json"
        )
    )
    receipt = json.loads(receipt_path.read_text())
    assert receipt["failure_category"] == "infrastructure_failure"
    assert receipt["resume_terminal"] is False
    assert receipt["status"] == "failed_attempt_retryable"
    assert receipt["retry_policy"] == (
        "abort_run_then_retry_same_candidate_after_recovery"
    )
    assert receipt["planned_branch_order"] == matched_generator.preregistered_branch_order(
        "beat_block_hammer", 0, include_mirror_stress=True
    )


def test_main_aborts_when_candidate_failure_has_no_durable_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    robotwin_root = tmp_path / "RoboTwin"
    robotwin_root.mkdir()
    output_root = tmp_path / "pairs"
    monkeypatch.setattr(
        matched_generator,
        "preflight",
        lambda *args, **kwargs: {"ready": True, "errors": []},
    )
    monkeypatch.setattr(
        matched_generator, "_load_runtime_config", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        matched_generator, "_task_factory", lambda *args, **kwargs: object
    )

    def fail_without_receipt(**_kwargs):
        raise RuntimeError("planner crashed before receipt publication")

    monkeypatch.setattr(
        matched_generator, "collect_matched_seed", fail_without_receipt
    )
    monkeypatch.setattr(
        matched_generator.sys,
        "argv",
        [
            "generate_robotwin2_matched_interventions.py",
            "--robotwin-root",
            str(robotwin_root),
            "--output-dir",
            str(output_root),
            "--task",
            "beat_block_hammer",
            "--seed",
            "0:2",
            "--target-successful-seeds-per-task",
            "1",
        ],
    )
    with pytest.raises(RuntimeError, match="without a durable terminal"):
        matched_generator.main()
    assert not (output_root / "collection_manifest.json").exists()


@pytest.mark.parametrize(
    ("failure_category", "expected_status", "expected_resume_terminal"),
    [
        ("infrastructure_failure", "failed_attempt_retryable", False),
        ("protocol_failure", "failed_protocol_blocking", False),
    ],
)
def test_nonplanner_failure_aborts_without_advancing_candidate_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_category: str,
    expected_status: str,
    expected_resume_terminal: bool,
):
    robotwin_root = tmp_path / "RoboTwin"
    robotwin_root.mkdir()
    output_root = tmp_path / "pairs"
    attempted: list[int] = []
    monkeypatch.setattr(
        matched_generator,
        "preflight",
        lambda *args, **kwargs: {"ready": True, "errors": []},
    )
    monkeypatch.setattr(
        matched_generator, "_load_runtime_config", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        matched_generator, "_task_factory", lambda *args, **kwargs: object
    )

    def fail_with_typed_receipt(**kwargs):
        seed = int(kwargs["seed"])
        attempted.append(seed)
        error = RuntimeError(f"synthetic {failure_category}")
        receipt = matched_generator._write_seed_failure_receipt(
            output_root=kwargs["output_root"],
            task_name=kwargs["task_name"],
            seed=seed,
            attempt_id=f"typed{failure_category}",
            failed_branch="base",
            completed_branches=[],
            planned_branch_order=["base"],
            actual_branch_attempt_order=["base"],
            failure_category=failure_category,
            failure_stage="base",
            final_group=(
                kwargs["output_root"]
                / kwargs["task_name"]
                / f"seed_{seed:06d}"
            ),
            temporary_group_removed=True,
            error=error,
            candidate_context=kwargs["candidate_context"],
        )
        error.geobind_failure_receipt = str(receipt)
        error.geobind_failure_metadata = {
            "failure_category": failure_category,
            "failure_stage": "base",
        }
        raise error

    monkeypatch.setattr(
        matched_generator, "collect_matched_seed", fail_with_typed_receipt
    )
    monkeypatch.setattr(
        matched_generator.sys,
        "argv",
        [
            "generate_robotwin2_matched_interventions.py",
            "--robotwin-root",
            str(robotwin_root),
            "--output-dir",
            str(output_root),
            "--task",
            "beat_block_hammer",
            "--seed",
            "0:3",
            "--target-successful-seeds-per-task",
            "1",
        ],
    )
    with pytest.raises(RuntimeError, match="non-candidate"):
        matched_generator.main()
    assert attempted == [0]
    assert not (output_root / "collection_manifest.json").exists()
    receipt_path = next(
        (output_root / "_failures/beat_block_hammer/seed_000000").glob(
            "*.failure.json"
        )
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["format"] == FAILURE_RECEIPT_FORMAT
    assert receipt["status"] == expected_status
    assert receipt["resume_terminal"] is expected_resume_terminal
    if failure_category == "infrastructure_failure":
        assert matched_generator._load_terminal_failure_receipts(
            output_root, task_name="beat_block_hammer", seed=0
        ) == []
    else:
        with pytest.raises(RuntimeError, match="blocks this collection"):
            matched_generator._load_terminal_failure_receipts(
                output_root, task_name="beat_block_hammer", seed=0
            )


def test_v2_nuisance_diff_rejects_undeclared_camera_change(tmp_path):
    manifest = collect_matched_seed(
        task_factory=lambda: FakeBeatTask(),
        task_name="beat_block_hammer",
        config={},
        seed=6,
        interventions=default_interventions("beat_block_hammer", seed=6),
        output_root=tmp_path,
    )
    broken = json.loads(json.dumps(manifest))
    branch = broken["variants"][0]
    branch["post_settle_nuisance_snapshot"]["cameras"]["head_camera"][
        "intrinsic_cv"
    ][0][0] = 2.0
    branch["post_settle_nuisance_fingerprint"] = matched_generator.stable_fingerprint(
        branch["post_settle_nuisance_snapshot"]
    )
    with pytest.raises(ValueError, match="camera|invariant"):
        validate_pair_manifest(broken)


def test_nuisance_camera_contract_uses_native_3x4_extrinsic():
    task = FakeBeatTask()
    snapshot = task.geobind_capture_nuisance_snapshot(
        task_name="beat_block_hammer", config={}
    )
    matched_generator._validate_nuisance_snapshot(
        snapshot, task_name="beat_block_hammer", config={}
    )
    broken = json.loads(json.dumps(snapshot))
    broken["cameras"]["head_camera"]["extrinsic_cv"] = np.eye(4).tolist()
    with pytest.raises(ValueError, match="extrinsic_cv.*shape"):
        matched_generator._validate_nuisance_snapshot(
            broken, task_name="beat_block_hammer", config={}
        )


def test_nuisance_contract_accepts_one_shared_dual_arm_articulation():
    task = FakeBeatTask()
    snapshot = task.geobind_capture_nuisance_snapshot(
        task_name="beat_block_hammer", config={}
    )


    snapshot["robot"]["left"]["entity_name"] = ""
    snapshot["robot"]["right"]["entity_name"] = ""
    shared = snapshot["articulations"][0]
    shared["bindings"] = ["robot.left_entity", "robot.right_entity"]
    enumeration = snapshot["articulation_enumeration"]
    enumeration["unique_articulation_count"] = 1
    enumeration["captured_unique_articulation_keys"] = [
        shared["scene_identity"]["key"]
    ]
    snapshot["articulations"] = [shared]
    matched_generator._validate_nuisance_snapshot(
        snapshot, task_name="beat_block_hammer", config={}
    )


def test_nuisance_contract_binds_one_joint_name_per_robot_qpos_entry():
    task = FakeBeatTask()
    snapshot = task.geobind_capture_nuisance_snapshot(
        task_name="beat_block_hammer", config={}
    )
    snapshot["robot"]["left"]["active_joint_names"] = ["l0"]
    with pytest.raises(ValueError, match="robot.left.active_joint_names"):
        matched_generator._validate_nuisance_snapshot(
            snapshot, task_name="beat_block_hammer", config={}
        )


def test_nuisance_contract_rejects_unproven_scene_articulation_coverage():
    task = FakeBeatTask()
    snapshot = task.geobind_capture_nuisance_snapshot(
        task_name="beat_block_hammer", config={}
    )
    snapshot["articulation_enumeration"]["scene_reported_count"] = 1
    snapshot["articulation_enumeration"]["scene_bindings"] = [
        "scene.articulation[0]"
    ]
    snapshot["articulation_enumeration"]["scene_reported_articulation_keys"] = [
        "entity:999"
    ]
    snapshot["articulation_enumeration"]["candidate_binding_count"] = 3
    with pytest.raises(ValueError, match="counts/binding coverage"):
        matched_generator._validate_nuisance_snapshot(
            snapshot, task_name="beat_block_hammer", config={}
        )


def test_joint_limit_payload_encodes_unbounded_endpoints_stably():
    limits = np.asarray(
        [[-np.inf, np.inf], [-np.inf, 0.75], [-0.5, np.inf], [0.0, 0.0]]
    )
    first = matched_generator._joint_limit_payload(
        limits, field_path="articulations.fixture.qlimits"
    )
    second = matched_generator._joint_limit_payload(
        limits.copy(), field_path="articulations.fixture.qlimits"
    )
    assert first == second
    assert matched_generator.stable_fingerprint(first) == matched_generator.stable_fingerprint(
        second
    )
    assert first["values"] == [
        [None, None],
        [None, 0.75],
        [-0.5, None],
        [0.0, 0.0],
    ]
    assert first["finite_mask"] == [
        [False, False],
        [False, True],
        [True, False],
        [True, True],
    ]
    matched_generator._validate_joint_limit_payload(
        first,
        field_path="articulations.fixture.qlimits",
        expected_joint_count=4,
    )


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ([[0.0, np.nan]], r"fixture\.qlimits.*NaN.*index=\(0, 1\)"),
        ([[np.inf, np.inf]], r"fixture\.qlimits.*invalid unbounded-limit direction"),
        ([[-np.inf, -np.inf]], r"fixture\.qlimits.*invalid unbounded-limit direction"),
        ([[1.0, 0.0]], r"fixture\.qlimits.*lower > upper.*joint=0"),
    ],
)
def test_joint_limit_payload_rejects_corrupt_limits_with_field_path(limits, message):
    with pytest.raises(ValueError, match=message):
        matched_generator._joint_limit_payload(
            limits, field_path="articulations.fixture.qlimits"
        )


def test_finite_nuisance_error_reports_exact_field_path_and_index():
    with pytest.raises(
        ValueError,
        match=r"cameras\.head_camera\.intrinsic_cv.*non-finite.*index=\(1, 2\)",
    ):
        value = np.eye(3)
        value[1, 2] = np.nan
        matched_generator._rounded_numeric(
            value, field_path="cameras.head_camera.intrinsic_cv"
        )


def test_collection_stops_after_target_successes_not_candidate_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    robotwin_root = tmp_path / "RoboTwin"
    robotwin_root.mkdir()
    output_root = tmp_path / "pairs"
    attempted: list[int] = []

    monkeypatch.setattr(
        matched_generator,
        "preflight",
        lambda *args, **kwargs: {"ready": True, "errors": []},
    )
    monkeypatch.setattr(
        matched_generator, "_load_runtime_config", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        matched_generator, "_task_factory", lambda *args, **kwargs: object
    )

    def fake_collect(**kwargs):
        seed = int(kwargs["seed"])
        attempted.append(seed)
        if seed == 0:
            error = matched_generator.PlannerTaskFailure(
                "candidate planner failure"
            )
            receipt = matched_generator._write_seed_failure_receipt(
                output_root=kwargs["output_root"],
                task_name=kwargs["task_name"],
                seed=seed,
                attempt_id="fakeattempt",
                failed_branch="base",
                completed_branches=[],
                planned_branch_order=["base"],
                actual_branch_attempt_order=["base"],
                failure_category="planner_task_failure",
                failure_stage="base",
                final_group=(
                    kwargs["output_root"]
                    / kwargs["task_name"]
                    / f"seed_{seed:06d}"
                ),
                temporary_group_removed=True,
                error=error,
                candidate_context=kwargs["candidate_context"],
            )
            error.geobind_failure_receipt = str(receipt)
            raise error
        manifest = {
            "format": PAIR_FORMAT,
            "task_name": "beat_block_hammer",
            "shared_base_seed": seed,
            "base_group_id": f"beat_block_hammer:seed-{seed:06d}",
            "pairs": [
                {"intervention_kind": kind}
                for kind in ("sham_replan", "m_shift", "g_shift", "mirror_lr")
            ],
            "aligned_samples": [{"sample": seed}],
                "status": "complete",
                "core_complete": True,
                "primary_causal_eligible": True,
            "attempt_provenance": {"scientific_eligible": True},
            "task_config_sha256": matched_generator.stable_fingerprint({}),
            "completion_level": "core_plus_optional_stress_complete",
            "branch_failures": [],
        }
        matched_generator._json_atomic(
            kwargs["output_root"]
            / "beat_block_hammer"
            / f"seed_{seed:06d}"
            / "pair_manifest.json",
            manifest,
        )
        return manifest

    monkeypatch.setattr(matched_generator, "collect_matched_seed", fake_collect)
    monkeypatch.setattr(
        matched_generator.sys,
        "argv",
        [
            "generate_robotwin2_matched_interventions.py",
            "--robotwin-root",
            str(robotwin_root),
            "--output-dir",
            str(output_root),
            "--task",
            "beat_block_hammer",
            "--seed",
            "0:10",
            "--target-successful-seeds-per-task",
            "2",
        ],
    )
    assert matched_generator.main() == 0
    assert attempted == [0, 1, 2]
    collection = json.loads(
        (output_root / "collection_manifest.json").read_text(encoding="utf-8")
    )
    matched_generator.validate_collection_manifest(collection)
    assert collection["status"] == "target_complete"
    assert collection["target_reached"] is True
    assert collection["task_seed_counts"] == {"beat_block_hammer": 2}
    assert collection["candidate_attempts_by_task"] == {"beat_block_hammer": 3}
    assert collection["num_failed_candidate_seeds"] == 1
    assert collection["num_complete_groups"] == 2
    assert collection["num_scientific_eligible_groups"] == 2
    assert collection["num_independent_base_groups"] == 2
    assert collection["candidate_failures"][0]["failure_receipt"].endswith(
        "attempt_fakeattempt.failure.json"
    )
    assert collection["candidate_failures"][0]["reason"] == (
        "candidate_collection_failed"
    )
    denominator = collection["candidate_denominator"]
    assert denominator["num_task_seed_candidates"] == 10
    assert len(denominator["all_candidates"]) == 10
    assert [row["status"] for row in denominator["all_candidates"][:3]] == [
        "failed_candidate",
        "newly_collected_complete_v2",
        "newly_collected_complete_v2",
    ]
    assert denominator["all_candidates"][0]["reason"] == (
        "candidate_collection_failed"
    )
    assert denominator["all_candidates"][0]["reason"] != (
        "candidate_iteration_not_reached"
    )
    assert all(
        row["reason"] == "target_success_count_already_reached"
        for row in denominator["all_candidates"][3:]
    )

    monkeypatch.setattr(matched_generator, "validate_pair_manifest", lambda _: None)
    bound = matched_generator.validate_bound_collection_manifest(
        output_root / "collection_manifest.json",
        [
            output_root / group["pair_manifest_relative_path"]
            for group in collection["groups"]
            if group["scientific_eligible"] is True
        ],
    )
    assert bound["scientific_eligible_groups"] == 2
    assert bound["candidate_task_seed_count"] == 10

    receipt_hash_tamper = json.loads(json.dumps(collection))
    receipt_hash_tamper["candidate_failures"][0][
        "failure_receipt_bindings"
    ][0]["sha256"] = "b" * 64
    receipt_hash_tamper["candidate_denominator"]["all_candidates"][0][
        "failure_receipt_bindings"
    ][0]["sha256"] = "b" * 64
    matched_generator._json_atomic(
        output_root / "collection_manifest.json", receipt_hash_tamper
    )
    with pytest.raises(ValueError, match="content/hash binding mismatch"):
        matched_generator.validate_bound_collection_manifest(
            output_root / "collection_manifest.json",
            [
                output_root / group["pair_manifest_relative_path"]
                for group in collection["groups"]
                if group["scientific_eligible"] is True
            ],
        )
    matched_generator._json_atomic(
        output_root / "collection_manifest.json", collection
    )

    tampered = json.loads(json.dumps(collection))
    tampered["groups"][0]["pair_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not bind its pair manifest"):
        matched_generator.validate_collection_manifest(tampered)

    impossible_prefix = json.loads(json.dumps(collection))
    first = impossible_prefix["candidate_denominator"]["all_candidates"][0]
    first.update(
        {
            "status": "not_considered",
            "reason": "target_success_count_already_reached",
        }
    )
    first.pop("failure_receipt", None)
    first.pop("exception_type", None)
    first.pop("exception_message", None)
    impossible_prefix["candidate_denominator"]["status_counts_by_task"] = {
        "beat_block_hammer": {
            "newly_collected_complete_v2": 2,
            "not_considered": 8,
        }
    }
    impossible_prefix["candidate_denominator"][
        "scientific_acceptance_rate_by_task"
    ] = {"beat_block_hammer": 1.0}
    impossible_prefix["candidate_considered_by_task"] = {
        "beat_block_hammer": 2
    }
    impossible_prefix["candidate_attempts_by_task"] = {"beat_block_hammer": 2}
    impossible_prefix["candidate_failures"] = []
    impossible_prefix["num_failed_candidate_seeds"] = 0


    with pytest.raises(ValueError):
        matched_generator.validate_collection_manifest(impossible_prefix)

    primary_spoof = json.loads(json.dumps(collection))
    primary_spoof["groups"][0]["primary_causal_eligible"] = False
    matched_generator._json_atomic(
        output_root / "collection_manifest.json", primary_spoof
    )
    scientific_pair_paths = [
        output_root / group["pair_manifest_relative_path"]
        for group in primary_spoof["groups"]
        if group["scientific_eligible"] is True
    ]


    with pytest.raises(ValueError):
        matched_generator.validate_bound_collection_manifest(
            output_root / "collection_manifest.json", scientific_pair_paths
        )

    scientific_spoof = json.loads(json.dumps(collection))
    spoofed_group = scientific_spoof["groups"][0]
    spoofed_group["scientific_eligible"] = False
    spoofed_identity = (spoofed_group["task"], spoofed_group["seed"])
    spoofed_outcome = next(
        row
        for row in scientific_spoof["candidate_denominator"]["all_candidates"]
        if (row["task"], row["seed"]) == spoofed_identity
    )
    spoofed_outcome["scientific_eligible"] = False
    scientific_spoof["task_seed_counts"] = {"beat_block_hammer": 1}
    scientific_spoof["num_scientific_eligible_groups"] = 1
    scientific_spoof["num_independent_base_groups"] = 1
    scientific_spoof["target_successful_seeds_per_task"] = 1
    scientific_spoof["target_reached_by_task"] = {"beat_block_hammer": True}
    scientific_spoof["target_reached"] = True
    scientific_spoof["candidate_denominator"][
        "scientific_acceptance_rate_by_task"
    ] = {"beat_block_hammer": 1.0 / 3.0}
    matched_generator._json_atomic(
        output_root / "collection_manifest.json", scientific_spoof
    )
    remaining_scientific_paths = [
        output_root / group["pair_manifest_relative_path"]
        for group in scientific_spoof["groups"]
        if group["scientific_eligible"] is True
    ]


    with pytest.raises(
        ValueError,
        match="different candidate denominator|scientific eligibility mismatch",
    ):
        matched_generator.validate_bound_collection_manifest(
            output_root / "collection_manifest.json",
            remaining_scientific_paths,
        )


def test_canonical_v2_cli_rejects_non_preregistered_shift_magnitude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    robotwin_root = tmp_path / "RoboTwin"
    robotwin_root.mkdir()
    monkeypatch.setattr(
        matched_generator,
        "preflight",
        lambda *args, **kwargs: {"ready": True, "errors": []},
    )
    monkeypatch.setattr(
        matched_generator.sys,
        "argv",
        [
            "generate_robotwin2_matched_interventions.py",
            "--robotwin-root",
            str(robotwin_root),
            "--output-dir",
            str(tmp_path / "pairs"),
            "--task",
            "beat_block_hammer",
            "--magnitude-m",
            "0.02",
        ],
    )
    with pytest.raises(ValueError, match="pre-registered at exactly 0.04 m"):
        matched_generator.main()


def _development_candidate_context_for_test(
    *, task_name: str, seeds: list[int], seed: int, target: int
) -> dict:
    runtime_hashes = {task_name: matched_generator.stable_fingerprint({})}
    preregistration = matched_generator.scientific_preregistration_status(
        tasks=[task_name],
        seeds=seeds,
        task_config=matched_generator.DEFAULT_TASK_CONFIG,
        magnitude_m=matched_generator.SCIENTIFIC_DECLARED_SHIFT_M,
        runtime_task_config_sha256_by_task=runtime_hashes,
    )
    return {
        "preregistration": {
            key: preregistration[key]
            for key in (
                "format",
                "protocol_id",
                "relative_path",
                "sha256",
                "ordered_candidate_seeds_sha256",
            )
        },
        "collection_preregistration_match": preregistration["matches"],
        "candidate_seed_pool_count": len(seeds),
        "candidate_seed_pool_sha256": matched_generator.stable_fingerprint(seeds),
        "candidate_index_for_task": seeds.index(seed),
        "candidate_considered_ordinal_for_task": seeds.index(seed) + 1,
        "target_successful_seeds_per_task": target,
        "task_collection_scope": [task_name],
        "task_collection_scope_sha256": matched_generator.stable_fingerprint(
            [task_name]
        ),
    }


def test_main_resume_skips_terminal_failure_without_development_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    robotwin_root = tmp_path / "RoboTwin"
    robotwin_root.mkdir()
    output_root = tmp_path / "pairs"
    attempted = []
    monkeypatch.setattr(
        matched_generator,
        "preflight",
        lambda *args, **kwargs: {"ready": True, "errors": []},
    )
    monkeypatch.setattr(
        matched_generator, "_load_runtime_config", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        matched_generator, "_task_factory", lambda *args, **kwargs: object
    )
    monkeypatch.setattr(
        matched_generator,
        "_load_terminal_failure_receipts",
        lambda output_root, *, task_name, seed: (
            [
                {
                    "receipt_path": f"/receipts/{task_name}-seed{seed}.json",
                    "format": FAILURE_RECEIPT_FORMAT,
                    "failure_category": "planner_task_failure",
                    "candidate_context": _development_candidate_context_for_test(
                        task_name=task_name,
                        seeds=list(range(4)),
                        seed=seed,
                        target=1,
                    ),
                }
            ]
            if seed == 0
            else []
        ),
    )
    monkeypatch.setattr(
        matched_generator,
        "_bind_failure_receipt",
        lambda **kwargs: {
            "format": FAILURE_RECEIPT_FORMAT,
            "relative_path": (
                f"_failures/{kwargs['task_name']}/"
                f"seed_{int(kwargs['seed']):06d}/attempt_fake.failure.json"
            ),
            "sha256": "a" * 64,
            "attempt_id": "fake",
            "failure_category": "planner_task_failure",
        },
    )

    def fake_collect(**kwargs):
        seed = int(kwargs["seed"])
        attempted.append(seed)
        return {
            "format": PAIR_FORMAT,
            "base_group_id": f"beat_block_hammer:seed-{seed:06d}",
            "pairs": [
                {"intervention_kind": kind}
                for kind in ("sham_replan", "m_shift", "g_shift")
            ],
            "aligned_samples": [{"sample": seed}],
                "status": "complete",
                "core_complete": True,
                "primary_causal_eligible": True,
                "attempt_provenance": {"scientific_eligible": True},
                "completion_level": "core_complete_optional_stress_failed_or_not_requested",
            "branch_failures": [],
        }

    monkeypatch.setattr(matched_generator, "collect_matched_seed", fake_collect)
    monkeypatch.setattr(
        matched_generator.sys,
        "argv",
        [
            "generate_robotwin2_matched_interventions.py",
            "--robotwin-root",
            str(robotwin_root),
            "--output-dir",
            str(output_root),
            "--task",
            "beat_block_hammer",
            "--seed",
            "0:4",
            "--target-successful-seeds-per-task",
            "1",
        ],
    )
    assert matched_generator.main() == 0
    assert attempted == [1]
    collection = json.loads((output_root / "collection_manifest.json").read_text())
    assert collection["terminal_failures_skipped_by_task"] == {
        "beat_block_hammer": 1
    }
    assert collection["candidate_denominator"]["all_candidates"][0][
        "status"
    ] == "terminal_failure_not_retried"


def test_development_retry_does_not_satisfy_scientific_collection_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    robotwin_root = tmp_path / "RoboTwin"
    robotwin_root.mkdir()
    output_root = tmp_path / "pairs"
    attempted: list[int] = []

    monkeypatch.setattr(
        matched_generator,
        "preflight",
        lambda *args, **kwargs: {"ready": True, "errors": []},
    )
    monkeypatch.setattr(
        matched_generator, "_load_runtime_config", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        matched_generator, "_task_factory", lambda *args, **kwargs: object
    )
    monkeypatch.setattr(
        matched_generator,
        "_load_terminal_failure_receipts",
        lambda output_root, *, task_name, seed: (
            [
                {
                    "receipt_path": f"/receipts/{task_name}-seed{seed}.json",
                    "format": FAILURE_RECEIPT_FORMAT,
                    "failure_category": "planner_task_failure",
                    "candidate_context": _development_candidate_context_for_test(
                        task_name=task_name,
                        seeds=list(range(3)),
                        seed=seed,
                        target=1,
                    ),
                }
            ]
            if seed == 0
            else []
        ),
    )

    def fake_collect(**kwargs):
        seed = int(kwargs["seed"])
        attempted.append(seed)
        development_retry = bool(
            kwargs["development_retry_terminal_failure_override"]
        )
        manifest = {
            "format": PAIR_FORMAT,
            "task_name": "beat_block_hammer",
            "shared_base_seed": seed,
            "base_group_id": f"beat_block_hammer:seed-{seed:06d}",
            "pairs": [
                {"intervention_kind": kind}
                for kind in ("sham_replan", "m_shift", "g_shift")
            ],
            "aligned_samples": [{"sample": seed}],
            "status": "complete",
            "core_complete": True,
            "primary_causal_eligible": True,
            "attempt_provenance": {
                "scientific_eligible": not development_retry,
            },
            "completion_level": (
                "core_complete_optional_stress_failed_or_not_requested"
            ),
            "branch_failures": [],
        }
        matched_generator._json_atomic(
            output_root
            / "beat_block_hammer"
            / f"seed_{seed:06d}"
            / "pair_manifest.json",
            manifest,
        )
        return manifest

    monkeypatch.setattr(matched_generator, "collect_matched_seed", fake_collect)
    monkeypatch.setattr(
        matched_generator.sys,
        "argv",
        [
            "generate_robotwin2_matched_interventions.py",
            "--robotwin-root",
            str(robotwin_root),
            "--output-dir",
            str(output_root),
            "--task",
            "beat_block_hammer",
            "--seed",
            "0:3",
            "--target-successful-seeds-per-task",
            "1",
            "--development-retry-terminal-failures",
        ],
    )

    assert matched_generator.main() == 0
    assert attempted == [0, 1]
    collection = json.loads(
        (output_root / "collection_manifest.json").read_text(encoding="utf-8")
    )
    outcomes = collection["candidate_denominator"]["all_candidates"]
    assert outcomes[0]["scientific_eligible"] is False
    assert outcomes[1]["scientific_eligible"] is True
    assert outcomes[2]["status"] == "not_considered"
    assert collection["task_seed_counts"] == {"beat_block_hammer": 1}
    assert collection["target_reached"] is True


@pytest.mark.parametrize("auxiliary_kind", ["frame0_cross_event", "development_retry"])
def test_strict_resume_preserves_complete_v2_auxiliary_groups(
    tmp_path: Path, auxiliary_kind: str
):
    if auxiliary_kind == "frame0_cross_event":
        task_factory = FakeBeatTask
        retry_kwargs = {}
    else:
        task_factory = FakeBeatNoCrossTask
        retry_kwargs = {
            "development_retry_terminal_failure_override": True,
            "prior_terminal_failure_receipts": ["failure.json"],
        }

    manifest = collect_matched_seed(
        task_factory=task_factory,
        task_name="beat_block_hammer",
        config={},
        seed=12,
        interventions=default_interventions("beat_block_hammer", seed=12)[:2],
        output_root=tmp_path,
        **retry_kwargs,
    )
    assert manifest["format"] == PAIR_FORMAT
    assert manifest["status"] == "complete"
    assert (
        manifest["primary_causal_eligible"]
        and manifest["attempt_provenance"]["scientific_eligible"]
    ) is False

    loaded = _load_existing_complete_group(
        tmp_path,
        task_name="beat_block_hammer",
        seed=12,
        require_scientific_v2=True,
    )
    assert loaded is not None
    assert loaded["base_group_id"] == manifest["base_group_id"]


def test_main_aborts_if_existing_group_belongs_to_another_candidate_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    robotwin_root = tmp_path / "RoboTwin"
    robotwin_root.mkdir()
    output_root = tmp_path / "pairs"
    collect_matched_seed(
        task_factory=FakeBeatNoCrossTask,
        task_name="beat_block_hammer",
        config={},
        seed=0,
        interventions=default_interventions("beat_block_hammer", seed=0)[:2],
        output_root=output_root,
    )
    monkeypatch.setattr(
        matched_generator,
        "preflight",
        lambda *args, **kwargs: {"ready": True, "errors": []},
    )
    monkeypatch.setattr(
        matched_generator, "_load_runtime_config", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        matched_generator, "_task_factory", lambda *args, **kwargs: object
    )
    monkeypatch.setattr(
        matched_generator.sys,
        "argv",
        [
            "generate_robotwin2_matched_interventions.py",
            "--robotwin-root",
            str(robotwin_root),
            "--output-dir",
            str(output_root),
            "--task",
            "beat_block_hammer",
            "--seed",
            "0:2",
            "--target-successful-seeds-per-task",
            "1",
        ],
    )
    with pytest.raises(RuntimeError, match="different candidate denominator"):
        matched_generator.main()
