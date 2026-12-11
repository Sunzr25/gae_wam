import json
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.data.robotwin_full50_native_20260908 import SOURCE, TARGET, copy_certified_native


TASKS = [0, 1, 3, 6, 8, 17, 19, 25, 26, 28, 35, 37, 41, 44, 46]


def store(path, indices, complete):
    path.mkdir()
    indices = np.asarray(indices)
    n = len(indices)
    arrays = dict(episode_starts=np.arange(27500), episode_ends=np.arange(1, 27501),
                  selected_episode_indices=indices, selected_stored_starts=np.arange(n),
                  source_frame_indices=indices.copy(), processed=np.full((n, 3), complete),
                  masks=np.full((n, 3, 1, 1), 173 if complete else 0, dtype=np.uint8),
                  valid=np.full((n, 3), complete),
                  confidence=np.full((n, 3), .75 if complete else 0, dtype=np.float16))
    manifest = dict(status="complete" if complete else "incomplete", source=SOURCE,
                    target_policy=TARGET, height=1, width=8, camera_names=["head", "left", "right"],
                    observation_offsets=[0, 16], files={k: k + ".npy" for k in arrays})
    for k, a in arrays.items():
        np.save(path / manifest["files"][k], a)
    (path / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def inputs(tmp_path):
    native = tmp_path / "native"
    store(native, [t*550+i for t in TASKS for i in range(50)], True)
    certificate = tmp_path / "certificate.json"
    certificate.write_text(json.dumps(dict(status="PASS", episodes=750,
                                          mask_root=str(native), task_indices=TASKS)))
    return native, certificate


@pytest.mark.parametrize("pilot", [True, False])
def test_exact_copy_and_untouched_other_tasks(inputs, tmp_path, pilot):
    native, certificate = inputs
    target = tmp_path / "target"
    indices = np.array([t*550+i for t in range(50) for i in range(1 if pilot else 50)])
    store(target, indices, False)
    before = {p.name: p.read_bytes() for p in native.iterdir()}
    result = copy_certified_native(native, target, certificate)
    assert result["copied_episodes"] == (15 if pilot else 750)
    chosen = np.isin(indices // 550, TASKS)
    done = np.load(target / "processed.npy")
    assert done[chosen].all() and not done[~chosen].any()
    for name, value in [("masks", 173), ("valid", 1), ("confidence", .75)]:
        array = np.load(target / f"{name}.npy")
        assert (array[chosen] == value).all() and (array[~chosen] == 0).all()
    assert json.loads((target / "manifest.json").read_text())["source"] == SOURCE
    assert before == {p.name: p.read_bytes() for p in native.iterdir()}


def test_wrong_frame_identity_rejected(inputs, tmp_path):
    native, certificate = inputs
    target = tmp_path / "target"
    store(target, np.arange(50)*550, False)
    frames = np.load(target / "source_frame_indices.npy", mmap_mode="r+")
    frames[0] += 1
    frames.flush()
    with pytest.raises(AssertionError):
        copy_certified_native(native, target, certificate)
    assert not np.load(target / "processed.npy").any()


def test_sam_source_rejected(inputs, tmp_path):
    native, certificate = inputs
    target = tmp_path / "target"
    store(target, np.arange(50)*550, False)
    p = target / "manifest.json"
    data = json.loads(p.read_text())
    data["source"] = "robotwin_native_and_lerobot_v3_sam3_training_only"
    p.write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        copy_certified_native(native, target, certificate)


def test_runner_keeps_native_implementation_and_thresholds():
    code = Path("scripts/data/robotwin_full50_native_20260908.py").read_text()
    assert 'scripts/mask/run_robotwin2_native_mask_task.sh' in code
    assert 'scripts/mask/export_robotwin2_native_target_masks.py' in code
    assert '--max-rgb-mae' not in code and '--min-rgb-psnr' not in code
    assert 'annotate_video(' not in code and 'build_predictor(' not in code
    assert 'NATIVE_MASK_PILOT="true"' in code and 'NATIVE_MASK_PILOT="false"' in code


def pose_function():
    path = Path("artifacts/launch_bundles/robotwin_full50_native_20260908_r4/source/"
                "third_party/RoboTwin/envs/_base_task.py")
    tree = ast.parse(path.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "choose_best_pose")
    namespace = {"ArmTag": object}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["choose_best_pose"]


@pytest.mark.parametrize("arm", ["left", "right"])
def test_replay_pose_never_requires_planner(arm):

    obj = SimpleNamespace(need_plan=False, plan_success=True)
    pose = [1, 2, 3, 1, 0, 0, 0]
    assert pose_function()(obj, pose, [0]*7, arm) == pose


def test_planning_pose_path_unchanged():
    calls = []
    def planner(targets):
        calls.append(targets)
        return dict(status=["Success", "Failed"], position=[[1, 2], []])
    robot = SimpleNamespace(left_plan_multi_path=planner,
                            create_target_pose_list=lambda *args: ["first", "second"])
    obj = SimpleNamespace(need_plan=True, plan_success=True, robot=robot)
    assert pose_function()(obj, [0]*7, [0]*7, "left") == "first"
    assert calls == [["first", "second"]]


def test_failure_pose_path_unchanged():
    obj = SimpleNamespace(need_plan=False, plan_success=False)
    assert pose_function()(obj, [0]*7, [0]*7, "left") == [-1]*7
