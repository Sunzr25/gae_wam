#!/usr/bin/env python3
"""Auditable RoboTwin role geometry for GeoBind-WAM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


ROLE_SIDECAR_VERSION = 2
ROLE_SIDECAR_FORMAT = "robotwin2_role_sidecar_v2"
MOVE_EVENT_SCHEMA_VERSION = "robotwin2_official_play_once_move_events_v2"
COORDINATE_CONVENTION = "robotwin_world_xyz_meters"
ROLE_SLOTS = 2
SCIENTIFIC_ACTION_HORIZON = 16
SCIENTIFIC_EXPERT_ACTION_OFFSET = 1
PILOT_TASKS = (
    "beat_block_hammer",
    "handover_block",
    "place_cans_plasticbox",
    "scan_object",
    "put_object_cabinet",


    "move_pillbottle_pad",
    "place_container_plate",
)
GOAL_TYPES = frozenset(
    {
        "actor_functional_point",
        "articulated_anchor",
        "virtual_pose",
        "other_eef",
    }
)
ROLE_KINDS = frozenset({"manipuland", "articulated_part", "goal"})
LOCATOR_KINDS = frozenset(
    {"actor_pose", "functional_point", "virtual_pose", "other_eef"}
)


@dataclass(frozen=True)
class RoleLocator:
    """How to resolve one role point from an initialized RoboTwin task."""

    kind: str
    attribute: str | None = None
    functional_point: int | None = None
    selector: str | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if self.kind not in LOCATOR_KINDS:
            raise ValueError(f"Unsupported role locator kind: {self.kind!r}")
        if self.kind in {"actor_pose", "functional_point", "virtual_pose"} and not self.attribute:
            raise ValueError(f"{self.kind} locator requires an attribute")
        if self.kind == "functional_point" and self.functional_point is None:
            raise ValueError("functional_point locator requires an index")
        if self.kind == "other_eef" and not self.selector:
            raise ValueError("other_eef locator requires a selector")


@dataclass(frozen=True)
class RoleDefinition:
    role_id: str
    role_kind: str
    locator: RoleLocator
    goal_type: str | None = None
    interaction_for: str | None = None

    def __post_init__(self) -> None:
        if self.role_kind not in ROLE_KINDS:
            raise ValueError(f"Unsupported role kind: {self.role_kind!r}")
        if self.role_kind == "goal":
            if self.goal_type not in GOAL_TYPES:
                raise ValueError(
                    f"Goal {self.role_id!r} needs one of {sorted(GOAL_TYPES)}, "
                    f"got {self.goal_type!r}"
                )
        elif self.goal_type is not None:
            raise ValueError("Only goal roles may define goal_type")


@dataclass(frozen=True)
class PhaseDefinition:
    phase: str
    event: str


@dataclass(frozen=True)
class TaskRoleDefinition:
    manipulands: tuple[RoleDefinition, ...]
    goals: tuple[RoleDefinition, ...]
    move_events: tuple[PhaseDefinition, ...]
    intervention_targets: Mapping[str, tuple[RoleLocator, ...]]
    default_shift_axes: Mapping[str, int]

    def __post_init__(self) -> None:
        role_ids = [role.role_id for role in self.manipulands + self.goals]
        if len(role_ids) != len(set(role_ids)):
            raise ValueError(f"Duplicate role IDs: {role_ids}")
        if not self.manipulands or not self.goals or not self.move_events:
            raise ValueError("Every pilot task needs manipulands, goals, and events")
        event_names = [event.event for event in self.move_events]
        if any(not event.phase or not event.event for event in self.move_events):
            raise ValueError("Every move event needs a non-empty phase and event name")
        if len(event_names) != len(set(event_names)):
            raise ValueError(f"Move event names must be unique: {event_names}")
        for kind in ("M_SHIFT", "G_SHIFT", "MIRROR"):
            if not self.intervention_targets.get(kind):
                raise ValueError(f"Pilot task is missing {kind} targets")


def _actor(attribute: str) -> RoleLocator:
    return RoleLocator(
        "actor_pose", attribute=attribute, source="simulator_actor_pose"
    )


def _functional(attribute: str, point: int, *, source: str = "simulator_actor_functional_point") -> RoleLocator:
    return RoleLocator(
        "functional_point",
        attribute=attribute,
        functional_point=point,
        source=source,
    )


def _virtual(attribute: str, selector: str | None = None) -> RoleLocator:
    return RoleLocator(
        "virtual_pose",
        attribute=attribute,
        selector=selector,
        source="task_expert_virtual_pose",
    )


def _other_eef(selector: str) -> RoleLocator:
    return RoleLocator(
        "other_eef", selector=selector, source="robot_forward_kinematics"
    )


PILOT_ROLE_DEFINITIONS: dict[str, TaskRoleDefinition] = {
    "beat_block_hammer": TaskRoleDefinition(
        manipulands=(
            RoleDefinition("hammer", "manipuland", _actor("hammer")),
        ),
        goals=(
            RoleDefinition(
                "impact_point",
                "goal",
                _functional("block", 1),
                goal_type="actor_functional_point",
                interaction_for="hammer",
            ),
        ),
        move_events=(
            PhaseDefinition("acquire", "grasp_hammer"),
            PhaseDefinition("transport", "lift_hammer"),
            PhaseDefinition("interact", "strike_block"),
        ),
        intervention_targets={
            "M_SHIFT": (_actor("hammer"),),
            "G_SHIFT": (_actor("block"),),
            "MIRROR": (_actor("hammer"), _actor("block")),
        },
        default_shift_axes={"M_SHIFT": 1, "G_SHIFT": 0},
    ),
    "handover_block": TaskRoleDefinition(
        manipulands=(
            RoleDefinition("handover_object", "manipuland", _actor("box")),
        ),
        goals=(
            RoleDefinition(
                "receiver_eef",
                "goal",
                _other_eef("opposite_of_box_side"),
                goal_type="other_eef",
                interaction_for="handover_object",
            ),
            RoleDefinition(
                "placement_target",
                "goal",
                _functional("target_box", 1),
                goal_type="actor_functional_point",
                interaction_for="handover_object",
            ),
        ),
        move_events=(
            PhaseDefinition("acquire", "first_arm_grasp"),
            PhaseDefinition("transport", "first_arm_lift"),
            PhaseDefinition("handover", "move_to_transfer_pose"),
            PhaseDefinition("handover", "receiver_grasp"),
            PhaseDefinition("handover", "giver_release"),
            PhaseDefinition("handover", "giver_retreat"),
            PhaseDefinition("release", "place_on_target"),
        ),
        intervention_targets={
            "M_SHIFT": (_actor("box"),),
            "G_SHIFT": (_actor("target_box"),),
            "MIRROR": (_actor("box"), _actor("target_box")),
        },
        default_shift_axes={"M_SHIFT": 1, "G_SHIFT": 0},
    ),
    "move_pillbottle_pad": TaskRoleDefinition(
        manipulands=(
            RoleDefinition(
                "pillbottle", "manipuland", _actor("pillbottle")
            ),
        ),
        goals=(
            RoleDefinition(
                "pad_target",
                "goal",
                _functional("pad", 1),
                goal_type="actor_functional_point",
                interaction_for="pillbottle",
            ),
        ),
        move_events=(
            PhaseDefinition("acquire", "grasp_pillbottle"),
            PhaseDefinition("transport", "lift_pillbottle"),
            PhaseDefinition("release", "place_on_pad"),
        ),
        intervention_targets={
            "M_SHIFT": (_actor("pillbottle"),),
            "G_SHIFT": (_actor("pad"),),
            "MIRROR": (_actor("pillbottle"), _actor("pad")),
        },

        default_shift_axes={"M_SHIFT": 1, "G_SHIFT": 0},
    ),
    "place_cans_plasticbox": TaskRoleDefinition(
        manipulands=(
            RoleDefinition("left_can", "manipuland", _actor("object1")),
            RoleDefinition("right_can", "manipuland", _actor("object2")),
        ),
        goals=(
            RoleDefinition(
                "left_can_box_target",
                "goal",
                _functional("plasticbox", 1),
                goal_type="actor_functional_point",
                interaction_for="left_can",
            ),
            RoleDefinition(
                "right_can_box_target",
                "goal",
                _functional("plasticbox", 0),
                goal_type="actor_functional_point",
                interaction_for="right_can",
            ),
        ),
        move_events=(
            PhaseDefinition("acquire", "dual_grasp_cans"),
            PhaseDefinition("transport", "dual_lift_cans"),
            PhaseDefinition("release_left", "place_left_can"),
            PhaseDefinition("retreat_left", "left_arm_retreat"),
            PhaseDefinition("release_right", "place_right_can_and_left_return"),
            PhaseDefinition("retreat_right", "right_arm_retreat"),
            PhaseDefinition("reset", "right_arm_return"),
        ),
        intervention_targets={
            "M_SHIFT": (_actor("object1"),),
            "G_SHIFT": (_actor("plasticbox"),),
            "MIRROR": (
                _actor("object1"),
                _actor("object2"),
                _actor("plasticbox"),
            ),
        },
        default_shift_axes={"M_SHIFT": 1, "G_SHIFT": 0},
    ),
    "place_container_plate": TaskRoleDefinition(
        manipulands=(
            RoleDefinition(
                "container", "manipuland", _actor("container")
            ),
        ),
        goals=(
            RoleDefinition(
                "plate_target",
                "goal",
                _functional("plate", 0),
                goal_type="actor_functional_point",
                interaction_for="container",
            ),
        ),
        move_events=(
            PhaseDefinition("acquire", "grasp_container"),
            PhaseDefinition("transport", "lift_container"),
            PhaseDefinition("release", "place_on_plate"),
            PhaseDefinition("retreat", "arm_retreat"),
        ),
        intervention_targets={
            "M_SHIFT": (_actor("container"),),
            "G_SHIFT": (_actor("plate"),),
            "MIRROR": (_actor("container"), _actor("plate")),
        },

        default_shift_axes={"M_SHIFT": 1, "G_SHIFT": 0},
    ),
    "scan_object": TaskRoleDefinition(
        manipulands=(
            RoleDefinition("scanned_object", "manipuland", _actor("object")),
            RoleDefinition("scanner_tool", "manipuland", _actor("scanner")),
        ),
        goals=(
            RoleDefinition(
                "object_staging_pose",
                "goal",
                _virtual(
                    "left_object_target_pose",
                    selector="staging_pose_for_object_arm",
                ),
                goal_type="virtual_pose",
                interaction_for="scanned_object",
            ),
            RoleDefinition(
                "scan_contact_point",
                "goal",
                _functional("object", 1),
                goal_type="actor_functional_point",
                interaction_for="scanner_tool",
            ),
        ),
        move_events=(
            PhaseDefinition("acquire", "dual_grasp"),
            PhaseDefinition("transport", "dual_lift"),
            PhaseDefinition("stage", "position_scanned_object"),
            PhaseDefinition("interact", "align_scanner"),
        ),
        intervention_targets={
            "M_SHIFT": (_actor("object"),),


            "G_SHIFT": (
                _virtual("left_object_target_pose"),
                _virtual("right_object_target_pose"),
            ),
            "MIRROR": (
                _actor("object"),
                _actor("scanner"),
            ),
        },


        default_shift_axes={"M_SHIFT": 0, "G_SHIFT": 1},
    ),
    "put_object_cabinet": TaskRoleDefinition(
        manipulands=(
            RoleDefinition("portable_object", "manipuland", _actor("object")),
            RoleDefinition(
                "drawer",
                "articulated_part",
                _functional(
                    "cabinet", 0, source="simulator_articulation_functional_point"
                ),
            ),
        ),
        goals=(
            RoleDefinition(
                "drawer_interior_anchor",
                "goal",
                _functional(
                    "cabinet", 0, source="simulator_articulation_functional_point"
                ),
                goal_type="articulated_anchor",
                interaction_for="portable_object",
            ),
        ),
        move_events=(
            PhaseDefinition("acquire", "grasp_object"),
            PhaseDefinition("open", "grasp_drawer_handle"),
            PhaseDefinition("open", "pull_drawer_1"),
            PhaseDefinition("open", "pull_drawer_2"),
            PhaseDefinition("open", "pull_drawer_3"),
            PhaseDefinition("open", "pull_drawer_4"),
            PhaseDefinition("transport", "lift_object"),
            PhaseDefinition("release", "place_in_drawer"),
        ),
        intervention_targets={
            "M_SHIFT": (_actor("object"),),
            "G_SHIFT": (_actor("cabinet"),),
            "MIRROR": (_actor("object"), _actor("cabinet")),
        },
        default_shift_axes={"M_SHIFT": 1, "G_SHIFT": 0},
    ),
}


@dataclass(frozen=True)
class PhysicalIntervention:
    intervention_id: str
    kind: str
    delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.kind not in {"M_SHIFT", "G_SHIFT", "D_SHIFT", "MIRROR"}:
            raise ValueError(f"Unsupported intervention kind: {self.kind!r}")
        delta = np.asarray(self.delta_xyz, dtype=np.float64)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("delta_xyz must be a finite xyz vector")
        magnitude = float(np.linalg.norm(delta))
        if self.kind in {"M_SHIFT", "G_SHIFT", "D_SHIFT"}:
            if not 0.01 <= magnitude <= 0.08:
                raise ValueError(
                    "Physical shifts must be between 1 and 8 cm; this keeps the "
                    "intervention measurable without silently leaving the task workspace."
                )
        elif magnitude != 0.0:
            raise ValueError("MIRROR does not take delta_xyz")


def role_schema(task_name: str) -> dict[str, Any]:
    """Return a JSON-serializable, static schema for one supported task."""

    definition = PILOT_ROLE_DEFINITIONS.get(task_name)
    if definition is None:
        raise KeyError(
            f"No role_sidecar_v2 definition for {task_name!r}; fail closed instead "
            "of collapsing unknown roles into one target."
        )
    phase_vocabulary = list(
        dict.fromkeys(event.phase for event in definition.move_events)
    )
    goal_to_manipuland = {
        goal.role_id: goal.interaction_for for goal in definition.goals
    }
    move_events = [asdict(event) for event in definition.move_events]
    move_event_schema_sha256 = hashlib.sha256(
        json.dumps(
            {
                "version": MOVE_EVENT_SCHEMA_VERSION,
                "task_name": task_name,
                "move_events": move_events,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    schema = {
        "format": ROLE_SIDECAR_FORMAT,
        "schema_version": ROLE_SIDECAR_VERSION,
        "coordinate_convention": COORDINATE_CONVENTION,
        "task_name": task_name,
        "manipulands": [asdict(role) for role in definition.manipulands],
        "goals": [asdict(role) for role in definition.goals],
        "role_slots": ROLE_SLOTS,
        "padding_policy": "unused slots are NaN with valid=false",
        "eef_order": ["left", "right"],
        "gripper_order": ["left", "right"],
        "phase_vocabulary": phase_vocabulary,
        "goal_to_manipuland": goal_to_manipuland,
        "move_event_schema_version": MOVE_EVENT_SCHEMA_VERSION,
        "move_event_schema_sha256": move_event_schema_sha256,
        "move_event_source": "exact ordered task.play_once move calls",
        "move_event_count": len(move_events),
        "move_event_validation": "strict_complete_no_clamp_no_extra_moves",
        "move_events": move_events,
        "scientific_action_contract": {
            "action_horizon": SCIENTIFIC_ACTION_HORIZON,
            "expert_action_offset": SCIENTIFIC_EXPERT_ACTION_OFFSET,
            "source_slice": "joint_action[t + 1 : t + 17]",
            "tail_padding_allowed": False,
        },
        "frame_arrays": {
            "manipuland_xyz": "float32[F,2,3], semantic role slots, world meters",
            "manipuland_valid": "bool[F,2]",
            "manipuland_eef_assignment": "bool[F,2,2], semantic role x left/right EEF",
            "goal_xyz": "float32[F,2,3], semantic role slots, world meters",
            "goal_valid": "bool[F,2]",
            "goal_active": "bool[F,2], phase-conditioned interaction relevance",
            "manipuland_goal_assignment": "bool[F,2,2], manipuland slot x goal slot",
            "eef_xyz": "float32[F,2,3], left/right world meters",
            "eef_valid": "bool[F,2]",
            "gripper_state": "float32[F,2], native normalized opening",
            "gripper_valid": "bool[F,2]",
            "phase": "float32[F], index into phase_vocabulary for oracle gate",
            "phase_index": "int16[F], index into phase_vocabulary",
            "event_index": "int16[F], move-call event schema index",
            "raw_move_index": (
                "int16[F], unmodified upstream task.move call index; v2 maps "
                "it one-to-one to event_index and rejects unknown values"
            ),
            "phase_progress": (
                "float32[F], normalized progress within the current move event; "
                "computed post-hoc after the complete rollout; auxiliary alignment "
                "metadata only, never a realtime policy input or primary causal covariate"
            ),
            "progress_bin": (
                "int8[F], phase_progress quantized into 10 closed-open bins"
            ),
            "action_chunk_event_index": (
                "int16[F,16], event index for joint_action[t+1:t+17], "
                "-1 only where the native target row is unavailable"
            ),
            "action_chunk_complete": (
                "bool[F], true iff the native 16-step next-state action target exists"
            ),
            "action_chunk_crosses_event": (
                "bool[F], complete anchor whose t+1:t+17 target leaves the "
                "observation event"
            ),
            "action_chunk_event_transition_count": (
                "int8[F], event transitions from observation through 16 action "
                "targets; -1 for incomplete anchors"
            ),
        },
    }
    schema["role_schema_sha256"] = hashlib.sha256(
        json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return schema


def _as_xyz(value: Any) -> np.ndarray:
    if hasattr(value, "p"):
        value = value.p
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size < 3 or not np.isfinite(array[:3]).all():
        raise ValueError(f"Could not read a finite xyz point from {value!r}")
    return array[:3].astype(np.float32)


def _wrapped_entity(value: Any) -> Any:
    return getattr(value, "actor", value)


def _read_actor_pose(value: Any) -> Any:
    for candidate in (value, _wrapped_entity(value)):
        for name in ("get_pose", "get_root_pose"):
            method = getattr(candidate, name, None)
            if callable(method):
                return method()
    raise AttributeError(f"{type(value).__name__} exposes no actor/root pose")


def _write_actor_pose(value: Any, xyz: Sequence[float]) -> None:
    wrapper = value
    entity = _wrapped_entity(value)
    pose = _read_actor_pose(wrapper)
    quaternion = np.asarray(getattr(pose, "q", [1.0, 0.0, 0.0, 0.0]))
    try:
        updated_pose = type(pose)(np.asarray(xyz, dtype=np.float64), quaternion)
    except Exception as error:
        raise TypeError(
            f"Could not construct {type(pose).__name__} for intervention"
        ) from error
    for candidate in (entity, wrapper):
        for name in ("set_pose", "set_root_pose"):
            method = getattr(candidate, name, None)
            if callable(method):
                method(updated_pose)
                return
    raise AttributeError(f"{type(value).__name__} exposes no actor/root pose setter")


def _box_side(task: Any) -> str:
    return "left" if float(_as_xyz(_read_actor_pose(task.box))[0]) < 0.0 else "right"


def _resolve_virtual_pose(task: Any, locator: RoleLocator) -> Any:
    attribute = locator.attribute
    if locator.selector == "staging_pose_for_object_arm":
        scanner_xyz = _as_xyz(_read_actor_pose(task.scanner))
        object_arm = "right" if float(scanner_xyz[0]) < 0.0 else "left"
        attribute = (
            "right_object_target_pose"
            if object_arm == "right"
            else "left_object_target_pose"
        )
    if not attribute or not hasattr(task, attribute):
        raise AttributeError(f"Task has no virtual pose attribute {attribute!r}")
    return getattr(task, attribute)


def resolve_role_xyz(task: Any, locator: RoleLocator) -> np.ndarray:
    """Resolve one role point; errors are surfaced to the sidecar validity audit."""

    if locator.kind == "actor_pose":
        if not locator.attribute or not hasattr(task, locator.attribute):
            raise AttributeError(f"Task has no actor attribute {locator.attribute!r}")
        return _as_xyz(_read_actor_pose(getattr(task, locator.attribute)))
    if locator.kind == "functional_point":
        if not locator.attribute or not hasattr(task, locator.attribute):
            raise AttributeError(f"Task has no actor attribute {locator.attribute!r}")
        actor = getattr(task, locator.attribute)
        return _as_xyz(actor.get_functional_point(locator.functional_point, "pose"))
    if locator.kind == "virtual_pose":
        return _as_xyz(_resolve_virtual_pose(task, locator))
    if locator.kind == "other_eef":
        if locator.selector == "opposite_of_box_side":
            giver = getattr(task, "_role_sidecar_handover_giver", _box_side(task))
            side = "right" if giver == "left" else "left"
        elif locator.selector in {"left", "right"}:
            side = locator.selector
        else:
            raise ValueError(f"Unsupported EEF selector {locator.selector!r}")
        return _as_xyz(task.get_arm_pose(side))
    raise AssertionError(locator.kind)


def _capture_many(task: Any, roles: Sequence[RoleDefinition]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if len(roles) > ROLE_SLOTS:
        raise ValueError(
            f"role_sidecar_v2 supports {ROLE_SLOTS} pilot slots, got {len(roles)}"
        )
    xyz = np.full((ROLE_SLOTS, 3), np.nan, dtype=np.float32)
    valid = np.zeros((ROLE_SLOTS,), dtype=np.bool_)
    errors: list[str] = []
    for index, role in enumerate(roles):
        try:
            xyz[index] = resolve_role_xyz(task, role.locator)
            valid[index] = True
        except Exception as error:
            errors.append(f"{role.role_id}: {type(error).__name__}: {error}")
    return xyz, valid, errors


def _arm_index(side: str) -> int:
    return 0 if side == "left" else 1


def _manipuland_eef_assignment(
    task: Any, task_name: str, event_index: int
) -> np.ndarray:
    """Return dynamic semantic-manipuland to left/right EEF assignment."""

    assignment = np.zeros((ROLE_SLOTS, 2), dtype=np.bool_)
    if task_name == "beat_block_hammer":
        side = "left" if resolve_role_xyz(task, _actor("block"))[0] < 0 else "right"
        assignment[0, _arm_index(side)] = True
    elif task_name == "handover_block":
        giver = getattr(task, "_role_sidecar_handover_giver", _box_side(task))
        receiver = "right" if giver == "left" else "left"
        if event_index <= 2:
            assignment[0, _arm_index(giver)] = True
        elif event_index == 3:
            assignment[0, _arm_index(giver)] = True
            assignment[0, _arm_index(receiver)] = True
        else:
            assignment[0, _arm_index(receiver)] = True
    elif task_name == "move_pillbottle_pad":
        side = getattr(
            task,
            "_role_sidecar_manipuland_arm",
            "right"
            if resolve_role_xyz(task, _actor("pillbottle"))[0] > 0
            else "left",
        )
        assignment[0, _arm_index(side)] = True
    elif task_name == "place_cans_plasticbox":


        assignment[0, _arm_index("left")] = True
        assignment[1, _arm_index("right")] = True
    elif task_name == "place_container_plate":
        side = getattr(
            task,
            "_role_sidecar_manipuland_arm",
            "right"
            if resolve_role_xyz(task, _actor("container"))[0] > 0
            else "left",
        )
        assignment[0, _arm_index(side)] = True
    elif task_name == "scan_object":
        scanner_side = getattr(
            task,
            "_role_sidecar_scanner_arm",
            "left" if resolve_role_xyz(task, _actor("scanner"))[0] < 0 else "right",
        )
        object_side = "right" if scanner_side == "left" else "left"

        assignment[0, _arm_index(object_side)] = True
        assignment[1, _arm_index(scanner_side)] = True
    elif task_name == "put_object_cabinet":
        object_side = getattr(
            task,
            "_role_sidecar_object_arm",
            "right" if resolve_role_xyz(task, _actor("object"))[0] > 0 else "left",
        )
        drawer_side = "right" if object_side == "left" else "left"
        assignment[0, _arm_index(object_side)] = True
        assignment[1, _arm_index(drawer_side)] = True
    else:
        raise KeyError(task_name)
    return assignment


def _manipuland_goal_assignment(task_name: str, event_index: int) -> np.ndarray:
    """Return dynamic edges with axes [semantic manipuland, semantic goal]."""

    assignment = np.zeros((ROLE_SLOTS, ROLE_SLOTS), dtype=np.bool_)
    if task_name == "beat_block_hammer":
        assignment[0, 0] = True
    elif task_name == "handover_block":

        assignment[0, 0 if event_index <= 3 else 1] = True
    elif task_name == "move_pillbottle_pad":
        assignment[0, 0] = True
    elif task_name == "place_cans_plasticbox":


        assignment[0, 0] = True
        assignment[1, 1] = True
    elif task_name == "place_container_plate":
        assignment[0, 0] = True
    elif task_name == "scan_object":
        if event_index <= 2:
            assignment[0, 0] = True
        else:
            assignment[1, 1] = True
    elif task_name == "put_object_cabinet":


        if event_index == 0 or event_index >= 6:
            assignment[0, 0] = True
    return assignment


def resolve_move_event(task_name: str, raw_move_index: int) -> tuple[int, PhaseDefinition]:
    """Map one upstream ``task.move`` call to its registered semantic event."""

    definition = PILOT_ROLE_DEFINITIONS.get(task_name)
    if definition is None:
        raise KeyError(f"No role_sidecar_v2 definition for {task_name!r}")
    raw_index = int(raw_move_index)
    if raw_index < 0 or raw_index >= len(definition.move_events):
        raise IndexError(
            f"{task_name} raw move index {raw_index} is outside its registered "
            f"event schema [0, {len(definition.move_events) - 1}]; refusing "
            "to clamp or swallow an upstream move"
        )
    return raw_index, definition.move_events[raw_index]


def build_action_chunk_event_context(
    event_index: Sequence[int] | np.ndarray,
    *,
    action_horizon: int = SCIENTIFIC_ACTION_HORIZON,
    expert_action_offset: int = SCIENTIFIC_EXPERT_ACTION_OFFSET,
) -> dict[str, np.ndarray]:
    """Describe event boundaries for the frozen 16-step action contract."""

    if int(action_horizon) != SCIENTIFIC_ACTION_HORIZON:
        raise ValueError(
            f"GeoBind scientific action_horizon is frozen at "
            f"{SCIENTIFIC_ACTION_HORIZON}, got {action_horizon}"
        )
    if int(expert_action_offset) != SCIENTIFIC_EXPERT_ACTION_OFFSET:
        raise ValueError(
            f"GeoBind scientific expert_action_offset is frozen at "
            f"{SCIENTIFIC_EXPERT_ACTION_OFFSET}, got {expert_action_offset}"
        )
    events = np.asarray(event_index)
    if events.ndim != 1 or events.size == 0:
        raise ValueError("event_index must be a non-empty one-dimensional array")
    if not np.issubdtype(events.dtype, np.integer):
        raise TypeError("event_index must have an integer dtype")
    events = events.astype(np.int16, copy=False)
    frame_count = int(events.size)
    target_events = np.full(
        (frame_count, SCIENTIFIC_ACTION_HORIZON), -1, dtype=np.int16
    )
    complete = np.zeros((frame_count,), dtype=np.bool_)
    crosses = np.zeros((frame_count,), dtype=np.bool_)
    transition_count = np.full((frame_count,), -1, dtype=np.int8)
    for frame_index in range(frame_count):
        start = frame_index + SCIENTIFIC_EXPERT_ACTION_OFFSET
        available = min(SCIENTIFIC_ACTION_HORIZON, frame_count - start)
        if available > 0:
            target_events[frame_index, :available] = events[
                start : start + available
            ]
        if available != SCIENTIFIC_ACTION_HORIZON:
            continue
        complete[frame_index] = True
        timeline = np.concatenate(
            (events[frame_index : frame_index + 1], target_events[frame_index])
        )
        transitions = int(np.count_nonzero(timeline[1:] != timeline[:-1]))
        transition_count[frame_index] = np.int8(transitions)
        crosses[frame_index] = transitions > 0
    return {
        "action_chunk_event_index": target_events,
        "action_chunk_complete": complete,
        "action_chunk_crosses_event": crosses,
        "action_chunk_event_transition_count": transition_count,
    }


def scientific_anchor_event_context(
    arrays: Mapping[str, np.ndarray], frame_index: int
) -> dict[str, Any]:
    """Return a small, explicit event audit for one candidate anchor frame."""

    index = int(frame_index)
    event_index = np.asarray(arrays["event_index"])
    if index < 0 or index >= event_index.shape[0]:
        raise IndexError(f"anchor frame {index} is outside [0, {event_index.shape[0]})")
    context = build_action_chunk_event_context(event_index)
    target_events = context["action_chunk_event_index"][index]
    return {
        "frame_index": index,
        "observation_event_index": int(event_index[index]),
        "target_event_index": target_events.astype(int).tolist(),
        "action_chunk_complete": bool(context["action_chunk_complete"][index]),
        "action_chunk_crosses_event": bool(
            context["action_chunk_crosses_event"][index]
        ),
        "event_transition_count": int(
            context["action_chunk_event_transition_count"][index]
        ),
    }


def capture_role_frame(task: Any, task_name: str, *, event_index: int) -> dict[str, Any]:
    """Capture one frame without hiding missing roles behind zero coordinates."""

    definition = PILOT_ROLE_DEFINITIONS.get(task_name)
    if definition is None:
        raise KeyError(f"No role_sidecar_v2 definition for {task_name!r}")
    raw_move_index = int(event_index)
    mapped_event_index, event = resolve_move_event(task_name, raw_move_index)
    manipuland_xyz, manipuland_valid, errors = _capture_many(
        task, definition.manipulands
    )
    goal_xyz, goal_valid, goal_errors = _capture_many(task, definition.goals)
    errors.extend(goal_errors)

    eef_xyz = np.full((2, 3), np.nan, dtype=np.float32)
    eef_valid = np.zeros((2,), dtype=np.bool_)
    gripper = np.full((2,), np.nan, dtype=np.float32)
    gripper_valid = np.zeros((2,), dtype=np.bool_)
    for index, side in enumerate(("left", "right")):
        try:
            eef_xyz[index] = _as_xyz(task.get_arm_pose(side))
            eef_valid[index] = True
        except Exception as error:
            errors.append(f"{side}_eef: {type(error).__name__}: {error}")
        try:
            method = getattr(task.robot, f"get_{side}_gripper_val")
            value = float(method())
            if not np.isfinite(value):
                raise ValueError("non-finite gripper value")
            gripper[index] = value
            gripper_valid[index] = True
        except Exception as error:
            errors.append(f"{side}_gripper: {type(error).__name__}: {error}")

    phase_vocabulary = list(
        dict.fromkeys(item.phase for item in definition.move_events)
    )
    phase_index = phase_vocabulary.index(event.phase)
    assignment = _manipuland_eef_assignment(task, task_name, mapped_event_index)
    assignment &= manipuland_valid[:, None]
    manipuland_goal_assignment = _manipuland_goal_assignment(
        task_name, mapped_event_index
    )
    manipuland_goal_assignment &= manipuland_valid[:, None]
    manipuland_goal_assignment &= goal_valid[None, :]
    goal_active = manipuland_goal_assignment.any(axis=0)
    return {
        "manipuland_xyz": manipuland_xyz,
        "manipuland_valid": manipuland_valid,
        "manipuland_eef_assignment": assignment,
        "goal_xyz": goal_xyz,
        "goal_valid": goal_valid,
        "goal_active": goal_active,
        "manipuland_goal_assignment": manipuland_goal_assignment,
        "eef_xyz": eef_xyz,
        "eef_valid": eef_valid,
        "gripper_state": gripper,
        "gripper_valid": gripper_valid,
        "phase": np.float32(phase_index),
        "phase_index": np.int16(phase_index),
        "event_index": np.int16(mapped_event_index),
        "raw_move_index": np.int16(raw_move_index),
        "phase_name": event.phase,
        "event": event.event,
        "errors": errors,
    }


class RoleFrameRecorder:
    """Record roles at exactly the frames emitted by ``_take_picture``."""

    def __init__(self, task_name: str):
        role_schema(task_name)
        self.task_name = task_name
        self.frames: list[dict[str, Any]] = []
        self.move_index = -1
        self._attached = False

    def attach(self, task: Any) -> None:
        if self._attached:
            raise RuntimeError("RoleFrameRecorder is already attached")


        if self.task_name == "handover_block":
            task._role_sidecar_handover_giver = _box_side(task)
        elif self.task_name == "move_pillbottle_pad":
            task._role_sidecar_manipuland_arm = (
                "right"
                if resolve_role_xyz(task, _actor("pillbottle"))[0] > 0
                else "left"
            )
        elif self.task_name == "place_container_plate":
            task._role_sidecar_manipuland_arm = (
                "right"
                if resolve_role_xyz(task, _actor("container"))[0] > 0
                else "left"
            )
        elif self.task_name == "scan_object":
            task._role_sidecar_scanner_arm = (
                "left"
                if resolve_role_xyz(task, _actor("scanner"))[0] < 0
                else "right"
            )
        elif self.task_name == "put_object_cabinet":
            task._role_sidecar_object_arm = (
                "right"
                if resolve_role_xyz(task, _actor("object"))[0] > 0
                else "left"
            )
        original_move = task.move
        original_take_picture = task._take_picture

        def move_with_event(*args: Any, **kwargs: Any) -> Any:
            next_raw_move_index = self.move_index + 1


            resolve_move_event(self.task_name, next_raw_move_index)
            self.move_index = next_raw_move_index
            return original_move(*args, **kwargs)

        def take_picture_with_roles(*args: Any, **kwargs: Any) -> Any:


            if getattr(task, "save_data", False):
                self.frames.append(
                    capture_role_frame(
                        task,
                        self.task_name,
                        event_index=self.move_index,
                    )
                )
            return original_take_picture(*args, **kwargs)

        task.move = move_with_event
        task._take_picture = take_picture_with_roles
        self._attached = True

    def arrays(self) -> dict[str, np.ndarray]:
        if not self.frames:
            raise ValueError("No role frames were recorded")
        array_names = (
            "manipuland_xyz",
            "manipuland_valid",
            "manipuland_eef_assignment",
            "goal_xyz",
            "goal_valid",
            "goal_active",
            "manipuland_goal_assignment",
            "eef_xyz",
            "eef_valid",
            "gripper_state",
            "gripper_valid",
            "phase",
            "phase_index",
            "event_index",
            "raw_move_index",
        )
        arrays = {
            name: np.stack([frame[name] for frame in self.frames])
            for name in array_names
        }


        event_index = np.asarray(arrays["event_index"])
        phase_index = np.asarray(arrays["phase_index"])
        phase_progress = np.full(event_index.shape, np.nan, dtype=np.float32)
        for phase_value, event_value in sorted(
            set(zip(phase_index.tolist(), event_index.tolist()))
        ):
            indices = np.flatnonzero(
                (phase_index == phase_value) & (event_index == event_value)
            )
            if indices.size == 1:
                phase_progress[indices] = np.float32(0.5)
            else:
                phase_progress[indices] = np.linspace(
                    0.0, 1.0, indices.size, dtype=np.float32
                )
        arrays["phase_progress"] = phase_progress
        arrays["progress_bin"] = np.minimum(
            (phase_progress * 10.0).astype(np.int16), 9
        ).astype(np.int8)
        arrays.update(build_action_chunk_event_context(arrays["event_index"]))
        validate_role_arrays(self.task_name, arrays)
        return arrays

    def write(
        self,
        output_dir: str | Path,
        *,
        seed: int,
        branch_id: str,
        intervention: PhysicalIntervention | None,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite role sidecar: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.arrays()
        invalid_frames = sum(bool(frame["errors"]) for frame in self.frames)
        manifest = role_schema(self.task_name)
        manifest.update(
            {
                "status": "complete" if invalid_frames == 0 else "invalid",
                "seed": int(seed),
                "branch_id": branch_id,
                "intervention": None if intervention is None else asdict(intervention),
                "num_frames": len(self.frames),
                "observed_raw_move_indices": sorted(
                    {int(frame["raw_move_index"]) for frame in self.frames}
                ),
                "rollout_event_schema_validated": True,
                "frames_with_resolution_errors": invalid_frames,
                "files": {"arrays": "frames.npz"},
            }
        )
        with tempfile.TemporaryDirectory(
            prefix=f".{output.name}.tmp-", dir=output.parent
        ) as temporary_name:
            temporary = Path(temporary_name)
            np.savez_compressed(temporary / "frames.npz", **arrays)
            (temporary / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, output)
        return manifest


def validate_role_arrays(task_name: str, arrays: Mapping[str, np.ndarray]) -> None:
    if task_name not in PILOT_ROLE_DEFINITIONS:
        raise KeyError(task_name)
    required = {
        "manipuland_xyz": (ROLE_SLOTS, 3),
        "manipuland_valid": (ROLE_SLOTS,),
        "manipuland_eef_assignment": (ROLE_SLOTS, 2),
        "goal_xyz": (ROLE_SLOTS, 3),
        "goal_valid": (ROLE_SLOTS,),
        "goal_active": (ROLE_SLOTS,),
        "manipuland_goal_assignment": (ROLE_SLOTS, ROLE_SLOTS),
        "eef_xyz": (2, 3),
        "eef_valid": (2,),
        "gripper_state": (2,),
        "gripper_valid": (2,),
        "phase": (),
        "phase_index": (),
        "event_index": (),
        "raw_move_index": (),
        "phase_progress": (),
        "progress_bin": (),
        "action_chunk_event_index": (SCIENTIFIC_ACTION_HORIZON,),
        "action_chunk_complete": (),
        "action_chunk_crosses_event": (),
        "action_chunk_event_transition_count": (),
    }
    missing = sorted(set(required) - set(arrays))
    if missing:
        raise ValueError(f"Role sidecar is missing arrays: {missing}")
    frame_counts = {np.asarray(arrays[name]).shape[0] for name in required}
    if len(frame_counts) != 1 or next(iter(frame_counts)) <= 0:
        raise ValueError(f"Role arrays have inconsistent frame counts: {frame_counts}")
    for name, tail in required.items():
        array = np.asarray(arrays[name])
        if array.shape[1:] != tail:
            raise ValueError(f"{name} must end in {tail}, got {array.shape}")
    phase_progress = np.asarray(arrays["phase_progress"])
    progress_bin = np.asarray(arrays["progress_bin"])
    if phase_progress.dtype != np.float32:
        raise TypeError("phase_progress must have float32 dtype")
    if progress_bin.dtype != np.int8:
        raise TypeError("progress_bin must have int8 dtype")
    for name in ("phase_index", "event_index", "raw_move_index"):
        if np.asarray(arrays[name]).dtype != np.int16:
            raise TypeError(f"{name} must have int16 dtype")
    if np.asarray(arrays["phase"]).dtype != np.float32:
        raise TypeError("phase must have float32 dtype")
    if np.asarray(arrays["action_chunk_event_index"]).dtype != np.int16:
        raise TypeError("action_chunk_event_index must have int16 dtype")
    if np.asarray(arrays["action_chunk_event_transition_count"]).dtype != np.int8:
        raise TypeError("action_chunk_event_transition_count must have int8 dtype")
    if not np.isfinite(phase_progress).all() or bool(
        ((phase_progress < 0.0) | (phase_progress > 1.0)).any()
    ):
        raise ValueError("phase_progress must be finite and in [0, 1]")
    expected_bin = np.minimum(
        (phase_progress * 10.0).astype(np.int16), 9
    ).astype(np.int8)
    if not np.array_equal(progress_bin, expected_bin):
        raise ValueError("progress_bin must be the 10-bin quantization of phase_progress")
    for name in (
        "manipuland_valid",
        "manipuland_eef_assignment",
        "goal_valid",
        "goal_active",
        "manipuland_goal_assignment",
        "eef_valid",
        "gripper_valid",
        "action_chunk_complete",
        "action_chunk_crosses_event",
    ):
        if np.asarray(arrays[name]).dtype != np.bool_:
            raise TypeError(f"{name} must have bool dtype")
    for value_name, valid_name in (
        ("manipuland_xyz", "manipuland_valid"),
        ("goal_xyz", "goal_valid"),
        ("eef_xyz", "eef_valid"),
        ("gripper_state", "gripper_valid"),
    ):
        value = np.asarray(arrays[value_name])
        valid = np.asarray(arrays[valid_name])
        finite = np.isfinite(value)
        finite_per_item = finite.all(axis=-1) if value.ndim > valid.ndim else finite
        if not np.array_equal(finite_per_item, valid):
            raise ValueError(
                f"{value_name} finite entries do not exactly match {valid_name}"
            )
    manipuland_valid = np.asarray(arrays["manipuland_valid"])
    goal_valid = np.asarray(arrays["goal_valid"])
    eef_assignment = np.asarray(arrays["manipuland_eef_assignment"])
    goal_assignment = np.asarray(arrays["manipuland_goal_assignment"])
    if bool((eef_assignment & ~manipuland_valid[..., None]).any()):
        raise ValueError("Invalid manipuland slots may not have EEF edges")
    if bool((goal_assignment & ~manipuland_valid[..., None]).any()):
        raise ValueError("Invalid manipuland slots may not have goal edges")
    if bool((goal_assignment & ~goal_valid[:, None, :]).any()):
        raise ValueError("Invalid goal slots may not have manipuland edges")
    if not np.array_equal(
        np.asarray(arrays["goal_active"]), goal_assignment.any(axis=1)
    ):
        raise ValueError("goal_active must equal any manipuland->goal edge")

    raw_move_index = np.asarray(arrays["raw_move_index"])
    event_index = np.asarray(arrays["event_index"])
    phase_index = np.asarray(arrays["phase_index"])
    phase = np.asarray(arrays["phase"])
    definition = PILOT_ROLE_DEFINITIONS[task_name]
    expected_raw_indices = np.arange(len(definition.move_events), dtype=np.int16)
    observed_raw_indices = np.unique(raw_move_index)
    if not np.array_equal(observed_raw_indices, expected_raw_indices):
        raise ValueError(
            f"{task_name} rollout must cover exactly raw move indices "
            f"{expected_raw_indices.tolist()}, got {observed_raw_indices.tolist()}"
        )
    if bool((np.diff(raw_move_index.astype(np.int32)) < 0).any()):
        raise ValueError("raw_move_index must be monotonic and event-contiguous")
    if not np.array_equal(event_index, raw_move_index):
        raise ValueError(
            "role_sidecar_v2 requires one-to-one raw_move_index/event_index mapping"
        )
    phase_vocabulary = list(
        dict.fromkeys(item.phase for item in definition.move_events)
    )
    expected_phase = np.asarray(
        [
            phase_vocabulary.index(definition.move_events[int(raw)].phase)
            for raw in raw_move_index
        ],
        dtype=np.int16,
    )
    if not np.array_equal(phase_index, expected_phase):
        raise ValueError("phase_index does not match the registered move event schema")
    if not np.array_equal(phase, expected_phase.astype(np.float32)):
        raise ValueError("phase must exactly equal float32 phase_index")

    expected_action_context = build_action_chunk_event_context(event_index)
    for name, expected in expected_action_context.items():
        if not np.array_equal(np.asarray(arrays[name]), expected):
            raise ValueError(
                f"{name} does not match the frozen t+1:t+17 event context"
            )


def default_interventions(
    task_name: str, *, seed: int, magnitude_m: float = 0.04
) -> tuple[PhysicalIntervention, ...]:
    definition = PILOT_ROLE_DEFINITIONS.get(task_name)
    if definition is None:
        raise KeyError(f"No intervention definition for {task_name!r}")
    digest = hashlib.sha256(f"{task_name}:{int(seed)}".encode()).digest()
    signs = (1.0 if digest[0] % 2 else -1.0, 1.0 if digest[1] % 2 else -1.0)
    result: list[PhysicalIntervention] = []
    for index, kind in enumerate(("M_SHIFT", "G_SHIFT")):
        delta = [0.0, 0.0, 0.0]
        delta[definition.default_shift_axes[kind]] = signs[index] * magnitude_m
        result.append(
            PhysicalIntervention(
                intervention_id=f"{kind.lower()}_{'pos' if signs[index] > 0 else 'neg'}_{int(round(magnitude_m * 100)):02d}cm",
                kind=kind,
                delta_xyz=tuple(delta),
            )
        )
    result.append(PhysicalIntervention("mirror_lr", "MIRROR"))
    return tuple(result)


def _replace_virtual_xyz(task: Any, locator: RoleLocator, xyz: np.ndarray) -> None:
    if not locator.attribute or not hasattr(task, locator.attribute):
        raise AttributeError(f"Task has no virtual pose {locator.attribute!r}")
    old = getattr(task, locator.attribute)
    values = np.asarray(old, dtype=np.float64).reshape(-1).copy()
    if values.size < 3:
        raise ValueError(f"Virtual pose {locator.attribute!r} has fewer than 3 values")
    values[:3] = xyz
    setattr(task, locator.attribute, values.tolist())


def _intervention_locator_xyz(task: Any, locator: RoleLocator) -> np.ndarray:
    if locator.kind == "actor_pose":
        return resolve_role_xyz(task, locator)
    if locator.kind == "virtual_pose":
        if not locator.attribute or not hasattr(task, locator.attribute):
            raise AttributeError(f"Task has no virtual pose {locator.attribute!r}")
        return _as_xyz(getattr(task, locator.attribute))
    raise ValueError(
        f"Interventions may only move actor roots or explicit virtual poses, got {locator.kind}"
    )


def _set_intervention_locator_xyz(task: Any, locator: RoleLocator, xyz: np.ndarray) -> None:
    if locator.kind == "actor_pose":
        assert locator.attribute is not None
        _write_actor_pose(getattr(task, locator.attribute), xyz)
        return
    if locator.kind == "virtual_pose":
        _replace_virtual_xyz(task, locator, xyz)
        return
    raise ValueError(f"Cannot move intervention locator kind {locator.kind!r}")


def apply_physical_intervention(
    task: Any, task_name: str, intervention: PhysicalIntervention
) -> dict[str, Any]:
    """Mutate scene geometry only; this function never touches action paths."""

    definition = PILOT_ROLE_DEFINITIONS.get(task_name)
    if definition is None:
        raise KeyError(f"No intervention definition for {task_name!r}")
    if intervention.kind == "D_SHIFT":
        raise NotImplementedError(
            "D_SHIFT is deliberately gated until a simulator-native distractor role "
            "with a stable actor identity is available; clutter cannot be guessed by name."
        )
    locators = definition.intervention_targets[intervention.kind]
    delta = np.asarray(intervention.delta_xyz, dtype=np.float64)
    changes: list[dict[str, Any]] = []
    for locator in locators:
        before = _intervention_locator_xyz(task, locator).astype(np.float64)
        after = before.copy()
        if intervention.kind == "MIRROR":
            after[0] *= -1.0
        else:
            after += delta
        _set_intervention_locator_xyz(task, locator, after)
        observed = _intervention_locator_xyz(task, locator).astype(np.float64)
        if not np.allclose(observed, after, atol=1e-6):
            raise RuntimeError(
                f"Intervention did not persist for {locator.attribute}: "
                f"wanted {after}, observed {observed}"
            )
        changes.append(
            {
                "locator": asdict(locator),
                "before_xyz": before.tolist(),
                "after_xyz": observed.tolist(),
            }
        )
    return {
        "intervention": asdict(intervention),
        "transform": (
            "x_translation_reflection_orientation_unchanged"
            if intervention.kind == "MIRROR"
            else "world_translation"
        ),
        "changes": changes,
        "action_policy": "must_reinvoke_task_play_once_with_need_plan_true",
    }
