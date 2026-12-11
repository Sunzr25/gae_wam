import ast
import argparse
import io
import importlib.util
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np
import pytest
from PIL import Image
import yaml

from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
from scripts.geometry.export_robotwin2_official_raw import (
    _archive_relative_path,
    lerobot_source_episode_order,
)
from scripts.mask.prepare_robotwin2_native_replay import prepare_task
from scripts.mask.export_robotwin2_native_target_masks import (
    export,
    read_native_masks,
    resize_binary_mask,
    rgb_alignment_metrics,
    validate_rgb_alignment,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_MASK_PATH = (
    REPO_ROOT / "third_party" / "RoboTwin" / "envs" / "target_mask.py"
)
SPEC = importlib.util.spec_from_file_location("robotwin_target_mask", TARGET_MASK_PATH)
assert SPEC is not None and SPEC.loader is not None
target_mask = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(target_mask)


class FakeEntity:
    def __init__(self, scene_id: int):
        self.per_scene_id = scene_id


class FakeLink:
    def __init__(self, scene_id: int):
        self.entity = FakeEntity(scene_id)


class FakeArticulation:
    def __init__(self, *scene_ids: int):
        self._links = [FakeLink(scene_id) for scene_id in scene_ids]

    def get_links(self):
        return self._links


class FakeActor:
    def __init__(self, scene_id: int):
        self.actor = FakeEntity(scene_id)

    def get_name(self):
        return f"actor-{self.actor.per_scene_id}"


class FakeArticulationActor:
    def __init__(self, *scene_ids: int):
        self.actor = FakeArticulation(*scene_ids)

    def get_name(self):
        return "articulation"


def _assigned_self_attributes(task_name: str) -> set[str]:
    path = REPO_ROOT / "third_party" / "RoboTwin" / "envs" / f"{task_name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    attributes = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            attributes.add(node.attr)
    return attributes


def test_native_target_mapping_covers_all_50_official_tasks_and_real_attributes():
    mapping = target_mask.TASK_TARGET_ACTOR_ATTRIBUTES
    assert set(mapping) == set(OFFICIAL_TASK_NAMES)
    assert len(mapping) == 50
    for task_name, target_attributes in mapping.items():
        assert target_attributes
        assert set(target_attributes) <= _assigned_self_attributes(task_name)


def test_native_collection_configs_keep_segmentation_target_only():
    config_root = REPO_ROOT / "third_party" / "RoboTwin" / "task_config"
    expected_episodes = {
        "demo_clean_target_mask_pilot.yml": 1,
        "demo_clean_target_mask.yml": 50,
    }
    for filename, episode_count in expected_episodes.items():
        config = yaml.safe_load(
            (config_root / filename).read_text(encoding="utf-8")
        )
        assert config["episode_num"] == episode_count
        assert config["use_seed"] is True
        assert config["data_type"]["rgb"] is True
        assert config["data_type"]["target_actor_segmentation"] is True
        assert config["data_type"]["actor_segmentation"] is False


def test_resolver_expands_multi_target_sequences_and_excludes_receptacle():
    class Task:
        task_name = "place_bread_basket"
        bread = [FakeActor(301), FakeActor(302)]
        breadbasket = FakeActor(999)

    targets = target_mask.resolve_task_target_actors(Task())
    ids = target_mask.target_actor_scene_ids(targets)
    np.testing.assert_array_equal(ids, np.asarray([301, 302], dtype=np.uint32))


def test_articulation_uses_all_link_entity_ids():
    ids = target_mask.target_actor_scene_ids([FakeArticulationActor(12, 513)])
    np.testing.assert_array_equal(ids, np.asarray([12, 513], dtype=np.uint32))


def test_binary_mask_preserves_ids_above_uint8_and_excludes_robot_and_background():
    labels = np.asarray(
        [
            [0, 44, 300, 301],
            [300, 7, 301, 999],
        ],
        dtype=np.uint32,
    )
    result = target_mask.binary_target_mask(labels, [300, 301])
    np.testing.assert_array_equal(
        result,
        np.asarray([[0, 0, 1, 1], [1, 0, 1, 0]], dtype=np.uint8),
    )


def test_binary_mask_rejects_background_as_only_target():
    with pytest.raises(ValueError, match="positive scene ID"):
        target_mask.binary_target_mask(np.zeros((2, 2), dtype=np.uint32), [0])


def test_unknown_task_fails_closed_instead_of_masking_all_actors():
    class Task:
        task_name = "unknown_task"

    with pytest.raises(KeyError, match="No native target-mask mapping"):
        target_mask.resolve_task_target_actors(Task())


def test_official_archive_download_path_includes_dataset_directory():
    assert (
        _archive_relative_path("adjust_bottle", "clean", 50)
        == "dataset/adjust_bottle/aloha-agilex_clean_50.zip"
    )


def test_public_lerobot_episode_order_is_explicitly_lexicographic():
    members = {
        episode: f"task/data/episode{episode}.hdf5"
        for episode in range(21)
    }
    assert lerobot_source_episode_order(members) == [
        0,
        1,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        2,
        20,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
    ]


def test_prepare_native_replay_extracts_only_seed_and_trajectory_assets(tmp_path):
    archive_path = tmp_path / "clean.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        prefix = "adjust_bottle/aloha-agilex/demo_clean"
        archive.writestr(
            f"{prefix}/seed.txt", " ".join(str(value) for value in range(50))
        )
        for episode in range(50):
            archive.writestr(
                f"{prefix}/_traj_data/episode{episode}.pkl",
                pickle.dumps({"episode": episode}),
            )

        archive.writestr(f"{prefix}/data/episode0.hdf5", b"not-copied")

    robotwin_root = tmp_path / "RoboTwin"
    result = prepare_task(
        archive_path=archive_path,
        robotwin_root=robotwin_root,
        task_name="adjust_bottle",
        task_config="demo_clean_target_mask",
        overwrite=False,
    )
    destination = (
        robotwin_root / "data" / "adjust_bottle" / "demo_clean_target_mask"
    )
    assert result["num_seeds"] == 50
    assert (destination / "seed.txt").is_file()
    assert (destination / "_traj_data" / "episode49.pkl").is_file()
    assert not (destination / "data" / "episode0.hdf5").exists()


def _jpeg(image: np.ndarray) -> bytes:
    output = io.BytesIO()
    Image.fromarray(image.astype(np.uint8)).save(output, format="JPEG", quality=95)
    return output.getvalue()


def test_rgb_alignment_accepts_identical_replay_and_reports_all_samples():
    frames = [
        _jpeg(np.full((16, 20, 3), value, dtype=np.uint8))
        for value in (20, 80, 140)
    ]
    episode = {"observation/head_camera/rgb": frames}
    result = validate_rgb_alignment(
        episode,
        episode,
        camera_name="head_camera",
        target_length=3,
        alignment_frames=3,
        max_rgb_mae=0.0,
        min_rgb_psnr=90.0,
    )
    assert result["sampled_frames"] == 3
    assert result["worst_mae"] == 0.0
    assert result["worst_psnr"] == 99.0


def test_rgb_alignment_fails_closed_for_different_replay():
    official = {
        "observation/head_camera/rgb": [
            _jpeg(np.zeros((16, 20, 3), dtype=np.uint8))
        ]
    }
    replay = {
        "observation/head_camera/rgb": [
            _jpeg(np.full((16, 20, 3), 100, dtype=np.uint8))
        ]
    }
    with pytest.raises(ValueError, match="Do not attach these masks"):
        validate_rgb_alignment(
            official,
            replay,
            camera_name="head_camera",
            target_length=1,
            alignment_frames=1,
            max_rgb_mae=2.0,
            min_rgb_psnr=35.0,
        )


def test_native_mask_resize_is_nearest_neighbor_binary():
    source = np.asarray([[0, 1], [1, 0]], dtype=np.uint8)
    result = resize_binary_mask(source, height=4, width=4)
    assert set(np.unique(result)) == {0, 1}
    np.testing.assert_array_equal(result[:2, :2], np.zeros((2, 2), dtype=np.uint8))
    np.testing.assert_array_equal(result[:2, 2:], np.ones((2, 2), dtype=np.uint8))


def test_rgb_metric_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="RGB shape mismatch"):
        rgb_alignment_metrics(
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 3, 3), dtype=np.uint8),
        )


def test_read_native_masks_uses_target_only_hdf5_key():
    episode = {
        "observation/head_camera/target_mask": np.asarray(
            [[[0, 1], [0, 0]], [[1, 0], [0, 0]]], dtype=np.uint8
        )
    }
    masks = read_native_masks(
        episode,
        camera_name="head_camera",
        target_length=2,
        height=2,
        width=2,
    )
    assert masks.shape == (2, 2, 2)
    np.testing.assert_array_equal(masks[0], [[0, 1], [0, 0]])


def _robotwin_episode_hdf5(
    frames: list[bytes], *, include_masks: bool
) -> bytes:
    import h5py

    output = io.BytesIO()
    with h5py.File(output, "w") as episode:
        for camera in ("head_camera", "left_camera", "right_camera"):
            group = episode.require_group(f"observation/{camera}")
            width = max(len(frame) for frame in frames)
            group.create_dataset(
                "rgb", data=np.asarray(frames, dtype=f"S{width}"), dtype=f"S{width}"
            )
            if include_masks:
                masks = np.zeros((len(frames), 4, 4), dtype=np.uint8)
                masks[:, 1:3, 1:3] = 1
                group.create_dataset("target_mask", data=masks)
    return output.getvalue()


def test_native_exporter_end_to_end_writes_aligned_packed_sidecar(tmp_path):
    import pandas as pd

    frames = [
        _jpeg(np.full((4, 4, 3), value, dtype=np.uint8))
        for value in (30, 90, 150)
    ]
    dataset_root = tmp_path / "dataset"
    (dataset_root / "meta" / "episodes").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        json.dumps({"total_frames": 3, "total_episodes": 1}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "episode_index": [0],
            "dataset_from_index": [0],
            "dataset_to_index": [3],
            "length": [3],
        }
    ).to_parquet(dataset_root / "meta" / "episodes" / "episodes.parquet")

    archive_root = tmp_path / "archives"
    archive_path = (
        archive_root / "adjust_bottle" / "aloha-agilex_clean_50.zip"
    )
    archive_path.parent.mkdir(parents=True)
    official_hdf5 = _robotwin_episode_hdf5(frames, include_masks=False)
    with zipfile.ZipFile(archive_path, "w") as archive:
        for episode in range(50):
            archive.writestr(
                f"adjust_bottle/demo_clean/data/episode{episode}.hdf5",
                official_hdf5,
            )

    native_root = tmp_path / "native"
    native_episode = (
        native_root
        / "adjust_bottle"
        / "demo_clean_target_mask"
        / "data"
        / "episode0.hdf5"
    )
    native_episode.parent.mkdir(parents=True)
    native_episode.write_bytes(
        _robotwin_episode_hdf5(frames, include_masks=True)
    )
    output_dir = tmp_path / "sidecar"
    manifest = export(
        argparse.Namespace(
            dataset_root=dataset_root,
            episodes_parquet=None,
            archive_root=archive_root,
            native_root=native_root,
            native_task_config="demo_clean_target_mask",
            output_dir=output_dir,
            height=4,
            width=4,
            observation_offsets=[0, 2],
            task_indices=[0],
            process_task_indices=[0],
            one_episode_per_task=True,
            num_shards=1,
            shard_index=0,
            max_episodes=None,
            alignment_frames=3,
            max_rgb_mae=0.0,
            min_rgb_psnr=90.0,
            initialize_only=False,
            overwrite=False,
            download_missing=False,
            discard_downloaded=False,
            hf_repo_id="unused",
            hf_revision="unused",
        )
    )
    assert manifest["status"] == "complete"
    assert manifest["source"] == "robotwin_simulator_native_target_actor_segmentation"
    assert np.load(output_dir / "processed.npy").all()
    assert np.load(output_dir / "valid.npy").all()
    packed = np.load(output_dir / "masks.npy")
    unpacked = np.unpackbits(packed, axis=-1, count=4, bitorder="big")
    assert unpacked.shape == (3, 3, 4, 4)
    assert np.all(unpacked[:, :, 1:3, 1:3] == 1)
