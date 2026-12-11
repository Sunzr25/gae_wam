from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.mask.generate_astribot_sam3_masks import (
    build_collection_index,
    extract_manipulated_object,
    select_episodes,
    select_moving_bbox_track,
    temporal_windows,
)


def _write_root(root: Path, tasks: list[str], lengths: list[int]) -> None:
    (root / "meta").mkdir(parents=True)
    features = {
        key: {"shape": [3, 720 if "head" in key else 360, 1280 if "head" in key else 640]}
        for key in (
            "images_dict.head.rgb",
            "images_dict.left.rgb",
            "images_dict.right.rgb",
        )
    }
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.0",
                "total_episodes": len(tasks),
                "total_frames": sum(lengths),
                "chunks_size": 1000,
                "fps": 30,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": features,
            }
        ),
        encoding="utf-8",
    )
    (root / "meta" / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": index, "tasks": [task], "length": length}) + "\n"
            for index, (task, length) in enumerate(zip(tasks, lengths, strict=True))
        ),
        encoding="utf-8",
    )


def test_build_collection_index_preserves_root_and_frame_order(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_root(first, ["put the apple in basket", "back home"], [3, 2])
    _write_root(second, ["pick up the cup"], [4])

    episodes, roots = build_collection_index([first, second])

    assert [(value.global_start, value.global_end) for value in episodes] == [
        (0, 3),
        (3, 5),
        (5, 9),
    ]
    assert [value.root_index for value in episodes] == [0, 0, 1]
    assert roots[1]["global_frame_start"] == 5


def test_collection_chunk_uses_local_index_not_stale_metadata(tmp_path: Path) -> None:
    root = tmp_path / "pnp"
    _write_root(root, ["pick up the cup"] * 3, [1] * 3)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["chunks_size"] = 2
    info_path.write_text(json.dumps(info))
    records_path = root / "meta" / "episodes.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    records[1]["episode_chunk"] = 1
    records[2]["episode_chunk"] = 0
    records_path.write_text("".join(json.dumps(row) + "\n" for row in records))
    episodes, _ = build_collection_index([root])
    assert [episode.episode_chunk for episode in episodes] == [0, 0, 1]


def test_target_extraction_and_targetless_episode_filter(tmp_path: Path) -> None:
    root = tmp_path / "pnp"
    _write_root(
        root,
        [
            "put the small plush strawberry in woven basket",
            "the right arm pick up the toy basketball",
            "back home",
        ],
        [3, 4, 2],
    )
    episodes, _ = build_collection_index([root])

    assert extract_manipulated_object(episodes[0].task, "pnp") == "small plush strawberry"
    assert extract_manipulated_object(episodes[1].task, "pnp") == "toy basketball"
    assert extract_manipulated_object(episodes[2].task, "pnp") is None
    np.testing.assert_array_equal(
        select_episodes(
            episodes,
            profile="pnp",
            one_episode_per_task=False,
            one_episode_per_root=False,
            local_episode_indices=None,
            root_count=1,
            max_episodes=None,
        ),
        np.asarray([0, 1], dtype=np.int64),
    )


def _synthetic_boxes(*, target_moves: bool) -> np.ndarray:
    frames = 60
    slots = 6
    boxes = np.full((frames, slots, 5), -1, dtype=np.float32)
    base_centers = np.asarray(
        [[0.15, 0.2], [0.3, 0.65], [0.45, 0.3], [0.6, 0.7], [0.75, 0.25], [0.85, 0.65]],
        dtype=np.float32,
    )
    for frame in range(frames):
        camera_shift = np.asarray([0.08 * frame / frames, -0.04 * frame / frames])
        for slot, center in enumerate(base_centers):
            current = center + camera_shift
            if target_moves and slot == 2:
                current = current + np.asarray([0.3 * frame / (frames - 1), 0.2 * frame / (frames - 1)])
            x, y = current * np.asarray([1000, 500])
            boxes[frame, slot] = [10 + slot, x - 20, y - 15, x + 20, y + 15]
    return boxes


def test_bbox_motion_prior_rejects_camera_motion_and_selects_target() -> None:
    priors, stats = select_moving_bbox_track(
        _synthetic_boxes(target_moves=True), image_width=1000, image_height=500
    )

    assert stats["accepted"] is True
    assert stats["selected"]["slot"] == 2
    assert priors is not None and len(priors) == 60
    assert all(0.0 <= value <= 1.0 for value in priors[0])


def test_bbox_motion_prior_rejects_static_scene() -> None:
    priors, stats = select_moving_bbox_track(
        _synthetic_boxes(target_moves=False), image_width=1000, image_height=500
    )

    assert priors is None
    assert stats["accepted"] is False


def test_temporal_windows_cover_long_episode_with_overlap() -> None:
    windows = temporal_windows(953, 320, 48)

    assert windows == [(0, 320), (211, 531), (422, 742), (633, 953)]
    assert all(left_end > right_start for (_, left_end), (right_start, _) in zip(windows, windows[1:]))
    assert temporal_windows(151, 320, 48) == [(0, 151)]


def test_expanded_roles_are_separate_targets() -> None:
    from scripts.mask.generate_astribot_sam3_masks import prompt_specs
    box = prompt_specs(profile='unpack_parcel', task='Open box', camera_name='head', use_box_prior=False)
    knife = prompt_specs(profile='unpack_parcel', task='Open box', camera_name='head', use_box_prior=False, target_role='tool')
    assert len(box) == len(knife) == 1
    assert box[0].target != knife[0].target
    assert all(x.selection == 'max_area' for x in box[0].candidates)


def test_root_split_never_splits_collection_or_source_labels() -> None:
    import random
    from scripts.data.select_astribot_real_1700 import split_by_root
    rows = [{'root_index': i, 'root': f'/root/batch-{i}', 'episode_index': j}
            for i,n in enumerate([177,177,59,48]) for j in range(n)]
    train, val = split_by_root(rows, {'train': 300, 'validation': 59}, random.Random(42))
    assert {r['root_index'] for r in val} == {2}
    assert not {r['root_index'] for r in train} & {r['root_index'] for r in val}


def test_teacher_pair_sampling_does_not_cross_episode_boundaries() -> None:
    from scripts.analysis.audit_astribot_teachers import sample_pairs
    current, endpoint, positions = sample_pairs(np.array([0,40]), np.array([40,30]), 16, 16)
    assert np.all(endpoint-current == 16)
    assert np.all(endpoint[positions==0] < 40)
    assert np.all(current[positions==1] >= 40)
    assert np.all(endpoint[positions==1] < 70)
