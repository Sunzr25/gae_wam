"""Task-target actor resolution for native RoboTwin segmentation masks.

The policy-side target mask is deliberately narrower than RoboTwin's generic
actor segmentation: it contains only the object(s) manipulated by the task and
never the robot, grippers, table, or receptacle.  Task classes expose those
objects under stable attributes after ``load_actors``; this module is the one
auditable mapping between task names and those attributes.

No SAPIEN import is made here so the resolver and ID handling can be tested on
machines without a renderer installation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


# Values are attributes populated by each task's ``load_actors``.  Sequence
# attributes (for example ``bread`` and ``bottles``) are recursively expanded.
# The semantic rule is "all manipulated task objects", matching the target-only
# mask used by Target3D.  Receptacles and tools that are not the semantic target
# are intentionally excluded.
TASK_TARGET_ACTOR_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    "adjust_bottle": ("bottle",),
    "beat_block_hammer": ("hammer",),
    "blocks_ranking_rgb": ("block1", "block2", "block3"),
    "blocks_ranking_size": ("block1", "block2", "block3"),
    "click_alarmclock": ("alarm",),
    "click_bell": ("bell",),
    "dump_bin_bigbin": ("deskbin",),
    "grab_roller": ("roller",),
    "handover_block": ("box",),
    "handover_mic": ("microphone",),
    "hanging_mug": ("mug",),
    "lift_pot": ("pot",),
    "move_can_pot": ("can",),
    "move_pillbottle_pad": ("pillbottle",),
    "move_playingcard_away": ("playingcards",),
    "move_stapler_pad": ("stapler",),
    "open_laptop": ("laptop",),
    "open_microwave": ("microwave",),
    "pick_diverse_bottles": ("bottle1", "bottle2"),
    "pick_dual_bottles": ("bottle1", "bottle2"),
    "place_a2b_left": ("object",),
    "place_a2b_right": ("object",),
    "place_bread_basket": ("bread",),
    "place_bread_skillet": ("bread",),
    "place_burger_fries": ("hamburg", "frenchfries"),
    "place_can_basket": ("can",),
    "place_cans_plasticbox": ("object1", "object2"),
    "place_container_plate": ("container",),
    "place_dual_shoes": ("left_shoe", "right_shoe"),
    "place_empty_cup": ("cup",),
    "place_fan": ("fan",),
    "place_mouse_pad": ("mouse",),
    "place_object_basket": ("object",),
    "place_object_scale": ("object",),
    "place_object_stand": ("object",),
    "place_phone_stand": ("phone",),
    "place_shoe": ("shoe",),
    "press_stapler": ("stapler",),
    "put_bottles_dustbin": ("bottles",),
    "put_object_cabinet": ("object",),
    "rotate_qrcode": ("qrcode",),
    "scan_object": ("object",),
    "shake_bottle": ("bottle",),
    "shake_bottle_horizontally": ("bottle",),
    "stack_blocks_three": ("block1", "block2", "block3"),
    "stack_blocks_two": ("block1", "block2"),
    "stack_bowls_three": ("bowl1", "bowl2", "bowl3"),
    "stack_bowls_two": ("bowl1", "bowl2"),
    "stamp_seal": ("seal",),
    "turn_switch": ("switch",),
}


def _flatten_targets(value: Any) -> Iterable[Any]:
    """Yield actor wrappers from nested task attributes without splitting arrays."""

    if value is None:
        return
    if isinstance(value, Mapping):
        for child in value.values():
            yield from _flatten_targets(child)
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for child in value:
            yield from _flatten_targets(child)
        return
    yield value


def resolve_task_target_actors(task: Any, task_name: str | None = None) -> tuple[Any, ...]:
    """Resolve the configured target actor wrappers for one initialized task."""

    resolved_name = str(task_name or getattr(task, "task_name", "")).strip()
    if resolved_name not in TASK_TARGET_ACTOR_ATTRIBUTES:
        raise KeyError(
            f"No native target-mask mapping for RoboTwin task {resolved_name!r}."
        )
    targets: list[Any] = []
    for attribute in TASK_TARGET_ACTOR_ATTRIBUTES[resolved_name]:
        if not hasattr(task, attribute):
            raise AttributeError(
                f"RoboTwin task {resolved_name!r} did not create target attribute "
                f"{attribute!r} in load_actors()."
            )
        targets.extend(_flatten_targets(getattr(task, attribute)))
    if not targets:
        raise ValueError(f"RoboTwin task {resolved_name!r} resolved no target actors.")
    return tuple(targets)


def _read_positive_scene_id(value: Any) -> int | None:
    """Return a SAPIEN per-scene entity ID from an entity-like object."""

    candidates = [value]
    entity = getattr(value, "entity", None)
    if entity is not None and entity is not value:
        candidates.append(entity)
    for candidate in candidates:
        for attribute in ("per_scene_id", "get_per_scene_id", "scene_id"):
            if not hasattr(candidate, attribute):
                continue
            scene_id = getattr(candidate, attribute)
            scene_id = scene_id() if callable(scene_id) else scene_id
            try:
                scene_id = int(scene_id)
            except (TypeError, ValueError):
                continue
            # Zero is the renderer background label and must never be targeted.
            if scene_id > 0:
                return scene_id
    return None


def target_actor_scene_ids(targets: Iterable[Any]) -> np.ndarray:
    """Return unique raw actor-segmentation IDs for Actor/ArticulationActor values."""

    scene_ids: set[int] = set()
    unresolved: list[str] = []
    for target in targets:
        actor = getattr(target, "actor", target)
        get_links = getattr(actor, "get_links", None)
        render_entities = list(get_links()) if callable(get_links) else [actor]
        target_ids = {
            scene_id
            for entity in render_entities
            if (scene_id := _read_positive_scene_id(entity)) is not None
        }
        if not target_ids:
            unresolved.append(
                getattr(target, "get_name", lambda: type(target).__name__)()
            )
        scene_ids.update(target_ids)
    if unresolved:
        raise RuntimeError(
            "Could not resolve SAPIEN per_scene_id for target actor(s): "
            + ", ".join(map(str, unresolved))
        )
    if not scene_ids:
        raise ValueError("No positive target actor scene IDs were resolved.")
    return np.asarray(sorted(scene_ids), dtype=np.uint32)


def binary_target_mask(actor_segmentation_ids: np.ndarray, target_ids: Iterable[int]) -> np.ndarray:
    """Convert a raw actor-ID image to a target-only uint8 mask in ``{0,1}``."""

    labels = np.asarray(actor_segmentation_ids)
    if labels.ndim != 2:
        raise ValueError(
            "actor_segmentation_ids must be a two-dimensional label image, got "
            f"{labels.shape}."
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(
            f"actor_segmentation_ids must have integer dtype, got {labels.dtype}."
        )
    ids = np.asarray(list(target_ids), dtype=np.uint32).reshape(-1)
    ids = np.unique(ids[ids > 0])
    if ids.size == 0:
        raise ValueError("target_ids must contain at least one positive scene ID.")
    return np.isin(labels, ids).astype(np.uint8)
