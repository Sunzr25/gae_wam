import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher
from scripts.data.prepare_astribot_four_task_assets import write_frozen
from scripts.geometry.export_astribot_full_teachers import audit_outputs, export_episode, window_frames
from scripts.mask.reuse_astribot_four_task_masks import compatible, same_episode


def toy(length=22, source_start=100):
    masks = np.zeros((length, 3, 16, 32), np.uint8)
    for t in range(length):
        masks[t, :, 5:10, 3 + t // 8:9 + t // 8] = 1
    manifest = dict(width=32, height=16)
    arrays = dict(masks=np.packbits(masks, axis=-1, bitorder="big"),
                  valid=np.ones((length, 3), bool), confidence=np.full((length, 3), .8, np.float32),
                  source_frame_indices=np.arange(source_start, source_start + length))
    record = dict(global_episode=0, length=length, global_start=source_start)
    return manifest, arrays, record


@pytest.mark.parametrize("length,n", [(1, 1), (10, 10), (16, 16), (22, 22)])
def test_all_windows_match_imagewam_tail(length, n):
    a, b = window_frames(length)
    assert len(a) == n
    assert (b == np.minimum(a + 16, length - 1)).all()
    assert not len(b) or b[-1] < length


def test_dense_matches_existing_teacher_and_keeps_invalid():
    manifest, arrays, record = toy()
    teacher = TargetGeometryEffectTeacher(enable_3d=False)
    full = export_episode(manifest, arrays, record, 0, teacher, batch_size=2)
    assert full["values"].shape == (22, 12)
    assert np.array_equal(full["endpoint_source_frame"], np.minimum(np.arange(116, 138), 121))
    assert full["endpoint_clamped"].sum() == 16
    assert not full["values"][-1].any()
    from scripts.geometry.export_astribot_full_teachers import batch_inputs
    kwargs = batch_inputs(arrays, manifest, np.arange(22), np.minimum(np.arange(16, 38), 21), "cpu")
    direct = teacher(**kwargs)
    np.testing.assert_allclose(full["values"], direct.values.numpy(), atol=1e-7)
    np.testing.assert_allclose(full["weights"], direct.weights.numpy(), atol=1e-7)
    reversed_kwargs = {k: kwargs[k.replace("current_", "endpoint_", 1) if k.startswith("current_")
                                 else k.replace("endpoint_", "current_", 1)] for k in kwargs}
    np.testing.assert_allclose(teacher(**reversed_kwargs).values.numpy(), -full["values"], atol=1e-7)
    arrays["valid"][:, 1:] = False
    partial = export_episode(manifest, arrays, record, 0, teacher)
    assert partial["validity"][:, :3].all()
    assert not partial["validity"][:, 3:].any()
    arrays["valid"][:] = False
    invalid = export_episode(manifest, arrays, record, 0, teacher)
    assert len(invalid["values"]) == 22 and not invalid["validity"].any()
    assert not invalid["weights"].any() and np.isfinite(invalid["values"]).all()


def test_candidate_cannot_enter_training_fields():
    manifest, arrays, record = toy()
    class AlwaysValidCandidate:
        def __call__(self, **kwargs):
            n = len(kwargs["current_masks"])
            return SimpleNamespace(values=torch.ones(n, 12), weights=torch.ones(n, 12),
                                   validity=torch.ones(n, 12, dtype=torch.bool))
    poses = np.tile(np.eye(4, dtype=np.float32), (22, 3, 1, 1))
    k = np.tile(np.eye(3, dtype=np.float32), (3, 1, 1))
    result = export_episode(manifest, arrays, record, 0, TargetGeometryEffectTeacher(enable_3d=False),
                            geometry=(poses, k), candidate_teacher=AlwaysValidCandidate())
    assert result["candidate_validity"].all()
    for key in ("values", "weights", "validity"):
        assert not result[key][:, 9:].any()


def test_nonfinite_inputs_rejected_and_source_identity_checked():
    manifest, arrays, record = toy()
    teacher = TargetGeometryEffectTeacher(enable_3d=False)
    arrays["source_frame_indices"][0] += 1
    with pytest.raises(ValueError, match="mapping"):
        export_episode(manifest, arrays, record, 0, teacher)
    arrays["source_frame_indices"][0] -= 1
    arrays["confidence"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        export_episode(manifest, arrays, record, 0, teacher)


def test_frozen_resume_and_complete_audit(tmp_path):
    path = tmp_path / "manifest.json"
    write_frozen(path, {"offset": 16})
    write_frozen(path, {"offset": 16})
    with pytest.raises(ValueError, match="NEW output"):
        write_frozen(path, {"offset": 32})
    m, a, r = toy()
    assert not audit_outputs(tmp_path, [r], 16)["complete"]
    result = export_episode(m, a, r, 0, TargetGeometryEffectTeacher(enable_3d=False))
    np.savez_compressed(tmp_path / "episode-000000.npz", **result)
    assert audit_outputs(tmp_path, [r], 16)["complete"]
    result["endpoint_local_frame"][0] = 17
    np.savez_compressed(tmp_path / "episode-000000.npz", **result)
    with pytest.raises(ValueError, match="mapping"):
        audit_outputs(tmp_path, [r], 16)


def test_reuse_compares_media_not_basename_or_length(tmp_path):
    paths = [tmp_path / name for name in ("old", "new")]
    info = dict(chunks_size=1000, data_path="data/episode_{episode_index:06d}.parquet",
                video_path="videos/{video_key}/episode_{episode_index:06d}.mp4")
    from scripts.mask.generate_astribot_sam3_masks import CAMERA_KEYS
    for root in paths:
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_text(json.dumps(info))
        for relative in ["data/episode_000000.parquet"] + [f"videos/{key}/episode_000000.mp4" for key in CAMERA_KEYS]:
            f = root / relative
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"abc")
    assert same_episode(*paths, 0)
    (paths[1] / "data/episode_000000.parquet").write_bytes(b"def")
    assert not same_episode(*paths, 0)
    assert compatible({"generation_config": {"version": "v6"}}, {"generation_config": {"version": "v7"}})
    assert not compatible({"generation_config": {"height": 144}}, {"generation_config": {"height": 288}})
