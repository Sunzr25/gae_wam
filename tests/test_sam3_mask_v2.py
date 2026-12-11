from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.mask.generate_libero_sam3_masks import (
    PromptCandidate,
    PromptSpec,
    _normalize_prompt_specs,
    annotate_video,
    merge_selected_instances,
    run_prompt_on_video,
    select_object_ids,
)


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        video_input_mode="direct",
        height=4,
        width=4,
        confidence_threshold=0.5,
        min_area_ratio=0.01,
        max_area_ratio=0.5,
    )


def test_v2_prompt_schema_preserves_legacy_and_parses_aliases() -> None:
    legacy = _normalize_prompt_specs(
        "legacy task",
        [{"text": "can", "selection": "max_area"}, "blue box"],
    )
    assert [value.target for value in legacy] == ["can", "blue_box"]
    assert legacy[0].candidates == (PromptCandidate("can", "max_area"),)

    v2 = _normalize_prompt_specs(
        "v2 task",
        [
            {
                "target": "alphabet_soup",
                "aliases": [
                    "red alphabet soup can",
                    {"text": "alphabet soup can", "selection": "max_motion"},
                ],
                "selection": "max_area",
                "max_area_ratio": 0.15,
            }
        ],
    )
    assert v2[0].target == "alphabet_soup"
    assert v2[0].candidates == (
        PromptCandidate("red alphabet soup can", "max_area"),
        PromptCandidate("alphabet soup can", "max_motion"),
    )
    assert v2[0].max_area_ratio == 0.15


def test_alias_candidates_compete_instead_of_union() -> None:
    small = np.zeros((4, 4), dtype=np.bool_)
    small[1:3, 1:3] = True
    wrong = np.zeros((4, 4), dtype=np.bool_)
    wrong[:, :2] = True

    def fake_run(_predictor, _path, candidate, _threshold, _min_area, _max_area, **_kwargs):
        if candidate.text == "generic box":
            return {0: (wrong, 0.7)}, 1, 0, []
        return {0: (small, 0.9), 1: (small, 0.9)}, 1, 0, []

    target = PromptSpec(
        target="cream_cheese",
        candidates=(
            PromptCandidate("generic box"),
            PromptCandidate("blue cream cheese box"),
        ),
    )
    with patch(
        "scripts.mask.generate_libero_sam3_masks.run_prompt_on_video",
        side_effect=fake_run,
    ):
        masks, valid, confidence, stats = annotate_video(
            object(), Path("unused.mp4"), [target], 2, _args()
        )

    assert masks[:, 1:3, 1:3].all()
    assert not masks[:, :, 0].any()
    assert valid.all()
    assert np.allclose(confidence, 0.9)
    assert stats[0]["text"] == "blue cream cheese box"
    assert [value["selected"] for value in stats[0]["candidates"]] == [False, True]


def test_specific_alias_has_priority_once_coverage_is_qualified() -> None:
    specific = np.zeros((4, 4), dtype=np.bool_)
    specific[1:3, 1:3] = True
    generic = np.zeros((4, 4), dtype=np.bool_)
    generic[:, :2] = True

    def fake_run(_predictor, _path, candidate, _threshold, _min_area, _max_area, **_kwargs):
        if candidate.text == "red and white milk carton":
            return {index: (specific, 0.7) for index in range(9)}, 1, 0, []
        return {index: (generic, 0.95) for index in range(10)}, 1, 0, []

    target = PromptSpec(
        target="milk_carton",
        candidates=(
            PromptCandidate("red and white milk carton"),
            PromptCandidate("milk carton"),
        ),
    )
    with patch(
        "scripts.mask.generate_libero_sam3_masks.run_prompt_on_video",
        side_effect=fake_run,
    ):
        masks, valid, _, stats = annotate_video(
            object(), Path("unused.mp4"), [target], 10, _args()
        )

    assert stats[0]["text"] == "red and white milk carton"
    assert [value["selected"] for value in stats[0]["candidates"]] == [True]
    assert valid[:9].all()
    assert not bool(valid[9])
    assert masks[:9, 1:3, 1:3].all()
    assert not masks[:, :, 0].any()


def test_missing_target_invalidates_entire_multi_target_union() -> None:
    basket = np.ones((4, 4), dtype=np.bool_)
    object_mask = np.zeros((4, 4), dtype=np.bool_)
    object_mask[1:3, 1:3] = True

    def fake_run(_predictor, _path, candidate, _threshold, _min_area, _max_area, **_kwargs):
        mask = basket if candidate.text == "can" else object_mask
        return {0: (mask, 0.9)}, 1, 0, []

    prompts = [
        PromptSpec(
            target="alphabet_soup",
            candidates=(PromptCandidate("can"),),
            max_area_ratio=0.2,
        ),
        PromptSpec(
            target="cream_cheese",
            candidates=(PromptCandidate("blue cream cheese box"),),
        ),
    ]
    with patch(
        "scripts.mask.generate_libero_sam3_masks.run_prompt_on_video",
        side_effect=fake_run,
    ):
        masks, valid, confidence, stats = annotate_video(
            object(), Path("unused.mp4"), prompts, 1, _args()
        )

    assert not masks.any()
    assert not bool(valid[0])
    assert np.isclose(float(confidence[0]), 0.0)
    assert stats[0]["valid_frame_fraction"] == 0.0
    assert stats[1]["valid_frame_fraction"] == 1.0


def test_balanced_selection_rejects_oversized_instance() -> None:
    target = np.zeros((10, 10), dtype=np.bool_)
    target[2:5, 2:5] = True
    oversized = np.ones((10, 10), dtype=np.bool_)
    frames = {
        frame_index: {
            1: (target, 0.85),
            2: (oversized, 0.99),
        }
        for frame_index in range(3)
    }

    assert select_object_ids(
        frames,
        "balanced",
        min_area_ratio=0.01,
        max_area_ratio=0.2,
    ) == {1}


def test_reference_overlap_selects_the_frozen_physical_instance() -> None:
    first = np.zeros((8, 8), dtype=np.bool_)
    first[1:3, 1:3] = True
    selected = np.zeros((8, 8), dtype=np.bool_)
    selected[5:7, 5:7] = True
    frames = {
        0: {1: (first, 0.99), 2: (selected, 0.80)},
        1: {1: (first, 0.99), 2: (selected, 0.80)},
    }

    assert select_object_ids(
        frames,
        "max_reference_overlap",
        reference_mask=selected,
    ) == {2}


def test_reference_overlap_rejects_a_single_wrong_text_hit() -> None:
    wrong = np.zeros((8, 8), dtype=np.bool_)
    wrong[1:3, 1:3] = True
    reference = np.zeros((8, 8), dtype=np.bool_)
    reference[5:7, 5:7] = True

    assert select_object_ids(
        {0: {1: (wrong, 0.99)}},
        "max_reference_overlap",
        reference_mask=reference,
    ) == set()


def test_box_prompt_is_sent_and_used_at_fractional_seed(tmp_path: Path) -> None:
    for frame_index in range(5):
        (tmp_path / f"{frame_index:06d}.png").touch()
    inside = np.zeros((8, 8), dtype=np.bool_)
    inside[4:7, 4:7] = True
    outside = np.zeros((8, 8), dtype=np.bool_)
    outside[0:2, 0:2] = True

    class FakePredictor:
        def __init__(self) -> None:
            self.prompt_requests: list[dict[str, object]] = []

        def handle_request(self, request: dict[str, object]) -> dict[str, object]:
            if request["type"] == "start_session":
                return {"session_id": "session"}
            if request["type"] == "close_session":
                return {}
            self.prompt_requests.append(request)
            return {
                "frame_index": int(request["frame_index"]),
                "outputs": {
                    "out_obj_ids": np.asarray([1, 2]),
                    "out_binary_masks": np.stack([outside, inside]),
                    "out_probs": np.asarray([0.99, 0.8]),
                },
            }

        def handle_stream_request(self, _request: dict[str, object]):
            return iter(())

    predictor = FakePredictor()
    outputs, selected_count, seed_frame, _ = run_prompt_on_video(
        predictor,
        tmp_path,
        PromptCandidate(
            "target",
            selection="max_reference_overlap",
            seed_fractions=(0.5,),
        ),
        confidence_threshold=0.5,
        min_area_ratio=0.0,
        max_area_ratio=1.0,
        required_valid_fraction=0.0,
        frame_count=5,
        bounding_boxes_by_frame={2: (0.5, 0.5, 0.4, 0.4)},
    )

    assert seed_frame == 2
    assert selected_count == 1
    assert predictor.prompt_requests[0]["bounding_boxes"] == [[0.5, 0.5, 0.4000000059604645, 0.4000000059604645]]
    assert predictor.prompt_requests[0]["bounding_box_labels"] == [1]
    np.testing.assert_array_equal(outputs[2][0], inside)


def test_seed_attempts_can_fill_complementary_temporal_segments(tmp_path: Path) -> None:
    target = np.zeros((8, 8), dtype=np.bool_)
    target[2:6, 2:6] = True

    class FakePredictor:
        def __init__(self) -> None:
            self.sessions = 0

        def handle_request(self, request: dict[str, object]) -> dict[str, object]:
            if request["type"] == "start_session":
                session_id = f"session-{self.sessions}"
                self.sessions += 1
                return {"session_id": session_id}
            if request["type"] == "close_session":
                return {}
            return {
                "frame_index": int(request["frame_index"]),
                "outputs": {
                    "out_obj_ids": np.asarray([1]),
                    "out_binary_masks": target[None],
                    "out_probs": np.asarray([0.9]),
                },
            }

        def handle_stream_request(self, request: dict[str, object]):
            session_id = str(request["session_id"])
            frame_index = 1 if session_id == "session-0" else 2
            yield {
                "frame_index": frame_index,
                "outputs": {
                    "out_obj_ids": np.asarray([1]),
                    "out_binary_masks": target[None],
                    "out_probs": np.asarray([0.9]),
                },
            }

    outputs, selected_count, _, attempts = run_prompt_on_video(
        FakePredictor(),
        tmp_path,
        PromptCandidate("target", selection="all", seed_fractions=(0.0, 1.0)),
        confidence_threshold=0.5,
        min_area_ratio=0.0,
        max_area_ratio=1.0,
        required_valid_fraction=1.0,
        frame_count=4,
        merge_seed_attempts=True,
    )

    assert sorted(outputs) == [0, 1, 2, 3]
    assert selected_count == 1
    assert [value["contributed_frame_count"] for value in attempts] == [2, 2]


def test_grouped_target_requires_every_selected_instance_per_frame() -> None:
    first = np.zeros((4, 4), dtype=np.bool_)
    first[:2, :2] = True
    second = np.zeros((4, 4), dtype=np.bool_)
    second[2:, 2:] = True
    frames = {
        0: {1: (first, 0.8), 2: (second, 0.9)},
        1: {1: (first, 0.8)},
    }

    merged = merge_selected_instances(frames, {1, 2}, min_instances=2)

    assert set(merged) == {0}
    np.testing.assert_array_equal(merged[0][0], first | second)
    assert merged[0][1] == 0.9


def test_adaptive_seed_retries_after_empty_first_frame(tmp_path: Path) -> None:
    for frame_index in range(5):
        (tmp_path / f"{frame_index:06d}.png").touch()

    mask = np.zeros((4, 4), dtype=np.bool_)
    mask[1:3, 1:3] = True

    class FakePredictor:
        def __init__(self) -> None:
            self.next_session = 0
            self.seed_frames: list[int] = []
            self.closed_sessions: list[str] = []
            self.propagation_requests: list[dict[str, object]] = []

        def handle_request(self, request: dict[str, object]) -> dict[str, object]:
            if request["type"] == "start_session":
                session_id = f"session-{self.next_session}"
                self.next_session += 1
                return {"session_id": session_id}
            if request["type"] == "close_session":
                self.closed_sessions.append(str(request["session_id"]))
                return {}
            seed_frame = int(request["frame_index"])
            self.seed_frames.append(seed_frame)
            if seed_frame == 0:
                outputs = {
                    "out_obj_ids": np.asarray([], dtype=np.int64),
                    "out_binary_masks": np.empty((0, 4, 4), dtype=np.bool_),
                    "out_probs": np.asarray([], dtype=np.float32),
                }
            else:
                outputs = {
                    "out_obj_ids": np.asarray([7], dtype=np.int64),
                    "out_binary_masks": mask[None],
                    "out_probs": np.asarray([0.9], dtype=np.float32),
                }
            return {"frame_index": seed_frame, "outputs": outputs}

        def handle_stream_request(self, request: dict[str, object]):
            self.propagation_requests.append(request)
            return iter(())

    predictor = FakePredictor()
    outputs, selected_count, seed_frame, seed_attempts = run_prompt_on_video(
        predictor,
        tmp_path,
        PromptCandidate("blue cream cheese box", seed_fractions=(0.0, 0.25)),
        confidence_threshold=0.5,
        min_area_ratio=0.01,
        max_area_ratio=0.5,
    )

    assert predictor.seed_frames == [0, 1]
    assert predictor.closed_sessions == ["session-0", "session-1"]
    assert predictor.propagation_requests[0]["propagation_direction"] == "forward"
    assert predictor.propagation_requests[0]["start_frame_index"] == 1
    assert predictor.propagation_requests[1]["propagation_direction"] == "backward"
    assert seed_frame == 1
    assert selected_count == 1
    assert [value["seed_frame"] for value in seed_attempts] == [0, 1]
    assert [value["selected"] for value in seed_attempts] == [False, True]
    np.testing.assert_array_equal(outputs[1][0], mask)


def test_adaptive_seed_chooses_best_coverage_when_none_qualify(tmp_path: Path) -> None:
    for frame_index in range(5):
        (tmp_path / f"{frame_index:06d}.png").touch()
    mask = np.zeros((4, 4), dtype=np.bool_)
    mask[1:3, 1:3] = True

    def output(frame_index: int) -> dict[str, object]:
        return {
            "frame_index": frame_index,
            "outputs": {
                "out_obj_ids": np.asarray([1], dtype=np.int64),
                "out_binary_masks": mask[None],
                "out_probs": np.asarray([0.9], dtype=np.float32),
            },
        }

    class FakePredictor:
        def __init__(self) -> None:
            self.next_session = 0
            self.seeds: dict[str, int] = {}

        def handle_request(self, request: dict[str, object]) -> dict[str, object]:
            if request["type"] == "start_session":
                session_id = f"session-{self.next_session}"
                self.next_session += 1
                return {"session_id": session_id}
            if request["type"] == "close_session":
                return {}
            session_id = str(request["session_id"])
            seed = int(request["frame_index"])
            self.seeds[session_id] = seed
            return output(seed)

        def handle_stream_request(self, request: dict[str, object]):
            seed = self.seeds[str(request["session_id"])]
            direction = request["propagation_direction"]
            if seed == 0:
                frames = [1] if direction == "forward" else []
            else:
                frames = [2, 3] if direction == "forward" else [0]
            return iter(output(frame_index) for frame_index in frames)

    outputs, _, seed_frame, attempts = run_prompt_on_video(
        FakePredictor(),
        tmp_path,
        PromptCandidate("object", seed_fractions=(0.0, 0.25)),
        confidence_threshold=0.5,
        min_area_ratio=0.01,
        max_area_ratio=0.5,
        required_valid_fraction=0.9,
    )

    assert seed_frame == 1
    assert set(outputs) == {0, 1, 2, 3}
    assert [value["valid_frame_fraction"] for value in attempts] == [0.4, 0.8]
    assert [value["selected"] for value in attempts] == [False, True]
