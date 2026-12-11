import ast
import importlib.util
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import traceback
import zipfile

import numpy as np
from PIL import Image
import pytest

from scripts.data.robotwin_full50_native_repair_20260908 import (
    compare_episode, pending_source_episodes, write_passing_cameras,
)
from scripts.geometry.export_robotwin2_official_raw import RAW_CAMERA_NAMES


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "artifacts/launch_bundles/robotwin_full50_native_20260908_r5/source"
VENDOR = SNAPSHOT / "third_party/RoboTwin"
spec = importlib.util.spec_from_file_location("repair_official", VENDOR / "envs/official_replay.py")
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)


def test_recorded_variant_and_rng_preserved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assets = tmp_path / "assets/objects/077_phone"
    assets.mkdir(parents=True)
    (assets / "model_data1.json").write_text("{}")
    scene = {"episode_40": {"info": {"{A}": "077_phone/base1"}}}
    (tmp_path / "official_scene_info.json").write_text(json.dumps(scene))
    task = SimpleNamespace(need_plan=False, save_dir=tmp_path, ep_num=40)
    np.random.seed(51)
    sampled = np.random.choice([1, 0, 4, 3, 2])
    state = np.random.get_state()
    assert official.official_model_id(task, "077_phone", sampled, "{A}") == 1
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])
    with pytest.raises(ValueError, match="class mismatch"):
        official.official_model_id(task, "047_mouse", 0, "{A}")
    with pytest.raises(FileNotFoundError):
        official.official_model_id(SimpleNamespace(need_plan=False, save_dir=tmp_path / "missing", ep_num=40),
                                  "077_phone", 0, "{A}")
    assert official.official_model_id(SimpleNamespace(need_plan=True), "077_phone", 4, "{A}") == 4


def test_scene_identity_is_not_just_same_seed(tmp_path):
    expected = {"info": {"{A}": "077_phone/base1"}, "texture_info": {"table_texture": None}}
    (tmp_path / "official_scene_info.json").write_text(json.dumps({"episode_0": expected}))
    official.verify_official_scene(tmp_path, 0, expected)
    with pytest.raises(ValueError, match="Scene identity"):
        official.verify_official_scene(tmp_path, 0, dict(expected, info={"{A}": "077_phone/base0"}))


@pytest.mark.parametrize("task,count", [("place_a2b_left", 2), ("place_a2b_right", 2),
                                      ("place_object_scale", 1), ("place_object_stand", 1),
                                      ("put_object_cabinet", 1)])
def test_only_variant_override_added_to_task(task, count):
    previous = ROOT / "artifacts/launch_bundles/robotwin_full50_native_20260908_r4/source/third_party/RoboTwin/envs"
    original = (previous / (task+".py")).read_text()
    changed = (VENDOR / "envs" / (task+".py")).read_text()
    lines = [line for line in changed.splitlines(keepends=True) if "official_model_id" not in line]
    assert "".join(lines) == original
    assert changed.count("= official_model_id(") == count


def jpeg(value):
    b = io.BytesIO()
    Image.fromarray(np.full((4, 8, 3), value, dtype=np.uint8)).save(b, format="JPEG")
    return b.getvalue()


def episode(value=20):
    result = {}
    for camera in RAW_CAMERA_NAMES:
        prefix = "observation/"+camera+"/"
        result[prefix+"rgb"] = np.array([jpeg(value)]*3, dtype=object)
        result[prefix+"intrinsic_cv"] = np.tile(np.eye(3), (3, 1, 1))
        result[prefix+"extrinsic_cv"] = np.tile(np.eye(4)[:3], (3, 1, 1))
        result[prefix+"target_mask"] = np.ones((3, 4, 8), dtype=np.uint8)
    return result


def test_original_pixel_gate_is_not_relaxed():
    a, b = episode(), episode()
    result = compare_episode(a, b, 2)
    assert all(v["status"] == "PASS" for v in result.values())
    camera = RAW_CAMERA_NAMES[1]
    b["observation/"+camera+"/rgb"][1] = jpeg(200)
    result = compare_episode(a, b, 2)
    assert result[camera]["status"] == "FAIL"
    assert result[camera]["per_frame"][1]["psnr"] < 35
    assert result[RAW_CAMERA_NAMES[0]]["status"] == "PASS"


def test_partial_export_never_overwrites_pass_and_keeps_empty_masks():
    arrays = dict(masks=np.zeros((2, 3, 4, 1), np.uint8), valid=np.zeros((2, 3), bool),
                  confidence=np.zeros((2, 3), np.float16), processed=np.zeros((1, 3), bool))
    arrays["processed"][0, 0] = True
    arrays["masks"][:, 0] = 17
    arrays["valid"][:, 0] = True
    arrays["confidence"][:, 0] = .75
    b = episode()
    b["observation/"+RAW_CAMERA_NAMES[2]+"/target_mask"][:] = 0
    checks = {camera: dict(status="PASS") for camera in RAW_CAMERA_NAMES}
    checks[RAW_CAMERA_NAMES[1]]["status"] = "FAIL"
    assert write_passing_cameras(arrays, 0, 0, 2, b, checks, 4, 8) == [2]
    assert (arrays["masks"][:, 0] == 17).all()
    assert (arrays["confidence"][:, 0] == .75).all()
    assert arrays["processed"].tolist() == [[True, False, True]]
    assert not arrays["valid"][:, 2].any() and not arrays["confidence"][:, 2].any()
    assert not arrays["masks"][:, 1:].any()


def test_original_episode_ids_not_lerobot_lexicographic_ids():
    order = sorted(range(50), key=lambda i: f"episode{i}.hdf5")
    processed = np.ones((2500, 3), bool)
    processed[11*50+8, 2] = False
    assert order[8] == 16
    assert pending_source_episodes(11, processed, order) == [16]


def collector_function():
    tree = ast.parse((VENDOR / "script/collect_data.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    namespace = dict(os=os, json=json, Path=Path, traceback=traceback,
                     verify_official_scene=official.verify_official_scene)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "collector_cpu", "exec"), namespace)
    return namespace["run"]


def test_collection_failure_not_silently_resumed_or_stops_later_episode(tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    request.write_text("[0, 1]")
    monkeypatch.setenv("ROBOTWIN_REPLAY_EPISODES", str(request))
    (tmp_path / "seed.txt").write_text("7 9")
    scenes = {f"episode_{i}": {"info": {"{A}": "077_phone/base1"}} for i in range(2)}
    (tmp_path / "official_scene_info.json").write_text(json.dumps(scenes))
    class Task:
        def setup_demo(self, now_ep_num, seed, **kwargs):
            self.ep = now_ep_num
            assert seed == [7, 9][now_ep_num]
        def load_tran_data(self, episode):
            return dict(left_joint_path=[episode], right_joint_path=[episode])
        def set_path_lst(self, args):
            assert args["left_joint_path"] == [self.ep]
        def play_once(self):
            return scenes[f"episode_{self.ep}"]
        def close_env(self, **kwargs):
            pass
        def merge_pkl_to_hdf5_video(self):
            (tmp_path / "data").mkdir(exist_ok=True)
            (tmp_path / "data" / f"episode{self.ep}.hdf5").write_bytes(b"toy")
        def remove_data_cache(self):
            pass
        def check_success(self):
            return self.ep == 1
    args = dict(task_name="toy", use_seed=True, collect_data=True, clear_cache_freq=5,
                episode_num=2, save_path=str(tmp_path))
    with pytest.raises(RuntimeError, match="Failed original episodes"):
        collector_function()(Task(), args)
    assert json.loads((tmp_path / "native_episode_status/episode0.json").read_text())["status"] == "FAIL"
    assert json.loads((tmp_path / "native_episode_status/episode1.json").read_text())["status"] == "PASS"
    with pytest.raises(FileExistsError, match="Refusing overwrite"):
        collector_function()(Task(), args)


def test_renderer_teacher_exporter_and_target_mapping_unchanged():
    prior = ROOT / "artifacts/launch_bundles/robotwin_full50_native_20260908_r4/source"
    for rel in ["third_party/RoboTwin/envs/_base_task.py", "third_party/RoboTwin/envs/camera/camera.py",
                "third_party/RoboTwin/envs/target_mask.py", "scripts/mask/export_robotwin2_native_target_masks.py",
                "third_party/RoboTwin/task_config/demo_clean_target_mask.yml"]:
        assert (prior / rel).read_bytes() == (SNAPSHOT / rel).read_bytes()


def test_all_official_variants_for_five_tasks_are_locally_available(tmp_path, monkeypatch):
    raw = Path("/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared/official_raw_clean")
    assets = ROOT / "third_party/RoboTwin/assets"
    if not raw.is_dir() or not assets.is_dir():
        pytest.skip("Real official archives/assets are not mounted")
    (tmp_path / "assets").symlink_to(assets, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    cases = {"place_a2b_left": ["{A}", "{B}"], "place_a2b_right": ["{A}", "{B}"],
             "place_object_scale": ["{B}"], "place_object_stand": ["{A}"], "put_object_cabinet": ["{A}"]}
    for task, roles in cases.items():
        with zipfile.ZipFile(raw / task / "aloha-agilex_clean_50.zip") as archive:
            content = archive.read("aloha-agilex_clean_50/scene_info.json")
        (tmp_path / "official_scene_info.json").write_bytes(content)
        scenes = json.loads(content)
        assert len(scenes) == 50
        for ep in range(50):
            obj = SimpleNamespace(need_plan=False, save_dir=tmp_path, ep_num=ep)
            for role in roles:
                model, value = scenes[f"episode_{ep}"]["info"][role].rsplit("/base", 1)
                assert official.official_model_id(obj, model, -1, role) == int(value)


def test_cpu_orchestrator_salvages_later_episodes_without_gpu_or_overwrite(tmp_path, monkeypatch):
    import h5py
    import sys
    import scripts.data.robotwin_full50_native_repair_20260908 as repair
    run, previous, prep, code = [tmp_path / name for name in ("run", "previous", "prep", "code")]
    run.mkdir(); (run / "logs").mkdir(); previous.mkdir()
    store = prep / "robotwin_target_masks_geoeffect_full50_clean_v1"
    store.mkdir(parents=True)
    indices = np.array([t*550+i for t in range(50) for i in range(50)])
    arrays = dict(masks=np.zeros((2500, 3, 4, 1), np.uint8), valid=np.zeros((2500, 3), bool),
                  confidence=np.zeros((2500, 3), np.float16), processed=np.ones((2500, 3), bool),
                  selected_episode_indices=indices, selected_stored_starts=np.arange(2500),
                  episode_starts=np.arange(27500), episode_ends=np.arange(27500)+1)
    arrays["processed"][550:600] = False  
    arrays["masks"][0] = 17
    manifest = dict(source=repair.SOURCE, target_policy=repair.TARGET, height=4, width=8,
                    rgb_alignment=dict(required=True, sampled_frames_per_episode_camera=3, max_mae=2.0, min_psnr=35.0),
                    files={key: key+".npy" for key in arrays})
    for key, value in arrays.items():
        np.save(store / (key+".npy"), value)
    (store / "manifest.json").write_text(json.dumps(manifest))
    tasks = [dict(task_index=t, task=repair.OFFICIAL_TASK_NAMES[t], status="failed" if t == 11 else "complete",
                  failed_stage="full_rgb_alignment") for t in range(50)]
    (previous / "summary.json").write_text(json.dumps(dict(status="FAIL", mask_root=str(store), mask_source=repair.SOURCE, tasks=tasks)))
    native_dir = previous / "code/third_party/RoboTwin/data/lift_pot/demo_clean_target_mask"
    (native_dir / "data").mkdir(parents=True)
    scenes = {f"episode_{i}": {"info": {"{A}": "060_kitchenpot/base0"}} for i in range(50)}
    (native_dir / "scene_info.json").write_text(json.dumps(scenes))
    archive_path = prep / "official_raw_clean/lift_pot/aloha-agilex_clean_50.zip"
    archive_path.parent.mkdir(parents=True)
    def hdf5_bytes():
        stream = io.BytesIO()
        with h5py.File(stream, "w") as f:
            for camera in RAW_CAMERA_NAMES:
                prefix = "observation/"+camera+"/"
                f.create_dataset(prefix+"rgb", data=np.array([jpeg(20)]*2))
                f.create_dataset(prefix+"target_mask", data=np.ones((2, 4, 8), np.uint8))
            f.create_dataset("joint_action/vector", data=np.zeros((2, 14)))
        return stream.getvalue()
    payload = hdf5_bytes()
    with zipfile.ZipFile(archive_path, "w") as z:
        z.writestr("aloha-agilex_clean_50/scene_info.json", json.dumps(scenes))
        for ep in range(50):
            z.writestr(f"aloha-agilex_clean_50/data/episode{ep}.hdf5", payload)
            (native_dir / f"data/episode{ep}.hdf5").write_bytes(payload)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setattr(repair, "_finalize_status", lambda path: dict(status="complete", processed_episode_camera_fraction=1.0))
    calls = []
    def fake_subprocess(command, **kwargs):
        calls.append(command)

        assert str(command[1]).endswith("audit_robotwin_geoeffect_full50_sidecars.py")
        (run / "sidecar_audit.json").write_text('{"status":"PASS"}')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(repair.subprocess, "run", fake_subprocess)
    certificate = tmp_path / "certs/old/sidecar_audit.json"
    (tmp_path / "certs/full50_sidecars_v1").mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["repair", "--run", str(run), "--repo", str(code),
                         "--data", str(tmp_path / "dataset"), "--prep", str(prep),
                         "--previous-run", str(previous), "--certificate", str(certificate)])
    repair.main()
    assert np.load(store / "processed.npy").all()
    assert (np.load(store / "masks.npy")[0] == 17).all()
    assert len(list((run / "alignment").glob("*.json"))) == 50
    assert json.loads((run / "summary.json").read_text())["status"] == "PASS"
    assert len(calls) == 1


def test_frozen_prepare_copies_official_scene_seeds_and_paths_exactly(tmp_path):
    spec = importlib.util.spec_from_file_location("repair_prepare", SNAPSHOT / "scripts/mask/prepare_robotwin2_native_replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archive = tmp_path / "official.zip"
    scene = json.dumps({f"episode_{i}": {"info": {"{A}": "077_phone/base1"}} for i in range(50)}).encode()
    seeds = " ".join(map(str, range(50))).encode()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("aloha-agilex_clean_50/scene_info.json", scene)
        z.writestr("aloha-agilex_clean_50/seed.txt", seeds)
        for i in range(50):
            z.writestr(f"aloha-agilex_clean_50/_traj_data/episode{i}.pkl", f"trajectory {i}")
    args = dict(archive_path=archive, robotwin_root=tmp_path / "vendor", task_name="toy",
                task_config="demo_clean_target_mask", overwrite=False)
    module.prepare_task(**args)
    target = tmp_path / "vendor/data/toy/demo_clean_target_mask"
    assert (target / "official_scene_info.json").read_bytes() == scene
    assert (target / "seed.txt").read_bytes() == seeds
    assert (target / "_traj_data/episode40.pkl").read_text() == "trajectory 40"
    with pytest.raises(FileExistsError):
        module.prepare_task(**args)
