"""Extend the existing native replay/export pipeline to all 50 clean tasks."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys

import numpy as np

from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
from scripts.mask.generate_robotwin2_sam3_masks import _finalize_status


SOURCE = "robotwin_simulator_native_target_actor_segmentation"
TARGET = "all_manipulated_task_objects_no_robot_arm_gripper_or_receptacle"


def read_json(path):
    return json.loads(Path(path).read_text())


def record(path, value):
    value = dict(value, updated_at=datetime.now(timezone.utc).isoformat())
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def copy_certified_native(native, target, certificate):
    """Copy only exact source-frame matches, preserving mask/valid/confidence."""
    audit = read_json(certificate)
    nm, tm = read_json(native / "manifest.json"), read_json(target / "manifest.json")
    assert audit["status"] == "PASS" and audit["episodes"] == 750
    assert Path(audit["mask_root"]).resolve() == native.resolve()
    assert nm["status"] == "complete" and nm["source"] == tm["source"] == SOURCE
    for key in ("height", "width", "camera_names", "observation_offsets", "target_policy"):
        assert nm[key] == tm[key], key
    keys = ("episode_starts", "episode_ends", "selected_episode_indices",
            "selected_stored_starts", "source_frame_indices", "processed", "masks",
            "valid", "confidence")
    na = {k: np.load(native / nm["files"][k], mmap_mode="r") for k in keys}
    ta = {k: np.load(target / tm["files"][k], mmap_mode="r+" if k in
                    ("processed", "masks", "valid", "confidence") else "r") for k in keys}
    assert na["processed"].all()
    for key in ("episode_starts", "episode_ends"):
        np.testing.assert_array_equal(na[key], ta[key])
    tasks = sorted(set((na["selected_episode_indices"] // 550).tolist()))
    assert tasks == audit["task_indices"] and len(tasks) == 15
    copied = 0
    for n, ep in enumerate(na["selected_episode_indices"]):
        t = int(np.searchsorted(ta["selected_episode_indices"], ep))
        if t == len(ta["selected_episode_indices"]) or ta["selected_episode_indices"][t] != ep:
            continue
        length = int(na["episode_ends"][ep] - na["episode_starts"][ep])
        src, dst = int(na["selected_stored_starts"][n]), int(ta["selected_stored_starts"][t])
        np.testing.assert_array_equal(na["source_frame_indices"][src:src+length],
                                      ta["source_frame_indices"][dst:dst+length])
        for key in ("masks", "valid", "confidence"):
            ta[key][dst:dst+length] = na[key][src:src+length]
        copied += 1
    for key in ("masks", "valid", "confidence"):
        ta[key].flush()
    reused = np.isin(ta["selected_episode_indices"] // 550, tasks)
    ta["processed"][reused] = True
    ta["processed"].flush()
    return dict(source=str(native), certificate=str(certificate), task_indices=tasks,
                copied_episodes=copied, masks_valid_confidence_unchanged=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--prep", type=Path, required=True)
    p.add_argument("--certificate", type=Path, required=True)
    p.add_argument("--previous-run", type=Path)
    args = p.parse_args()
    run, code = args.run, args.repo
    vendor = code / "third_party/RoboTwin"
    native = args.prep / "robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2"
    pilot = args.prep / ("robotwin_native_target_masks_full50_pilot_20260908_r4"
                         if args.previous_run else "robotwin_native_target_masks_full50_pilot_20260908_r3")
    full = args.prep / "robotwin_target_masks_geoeffect_full50_clean_v1"
    geometry = args.prep / "robotwin_target_geometry_geoeffect_full50_clean_v1"
    archive = args.prep / "official_raw_clean"
    protocol = code / "configs/eval/robotwin_geoeffect_full50_clean_epoch5_v1.json"
    python = sys.executable
    exporter = code / "scripts/mask/export_robotwin2_native_target_masks.py"
    runner = code / "scripts/mask/run_robotwin2_native_mask_task.sh"
    prepare = code / "scripts/mask/prepare_robotwin2_native_replay.py"
    env = dict(os.environ, PYTHONPATH=f"{code}:{code / 'src'}")
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        env.pop(key, None)
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    assert len(gpu_ids) == 8
    assert not pilot.exists(), "Preserve existing pilot"
    previous = None
    if args.previous_run:
        previous = read_json(args.previous_run / "summary.json")
        assert previous["mask_root"] == str(full) and previous["mask_source"] == SOURCE
        assert previous["status"] == "FAIL", "Retry requires a finished failed predecessor"
    else:
        assert not full.exists(), "Preserve existing store; inspect before resuming"
    gm = read_json(geometry / "manifest.json")
    assert gm["status"] == "complete" and gm["coverage"]["selected_episodes"] == 2500
    logs = run / "logs"
    receipts = run / "tasks"
    receipts.mkdir()

    def execute(command, log, command_env=None):
        with log.open("x") as out:
            result = subprocess.run([str(v) for v in command], cwd=code,
                                    env=command_env or env, stdout=out, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"exit={result.returncode}; log={log}")

    def export_command(store, pilot_mode=False, task=None):
        cmd = [python, exporter, "--dataset-root", args.data, "--archive-root", archive,
               "--native-root", vendor / "data", "--native-task-config",
               "demo_clean_target_mask_pilot" if pilot_mode else "demo_clean_target_mask",
               "--output-dir", store, "--observation-offsets", "0", "16"]
        if pilot_mode:
            cmd += ["--one-episode-per-task"]
        if task is not None:
            cmd += ["--process-task-index", str(task), "--num-shards", "50", "--shard-index", str(task)]
        return cmd

    for name, store, mode in (("pilot", pilot, True), ("full", full, False)):
        if name == "full" and previous:
            continue
        execute(export_command(store, mode) + ["--initialize-only"], logs / f"{name}_init.log")
        reused = copy_certified_native(native, store, args.certificate)
        record(run / f"{name}_native_reuse.json", reused)
    old_tasks = reused["task_indices"]
    if previous:
        fm = read_json(full / "manifest.json")
        assert fm["source"] == SOURCE and fm["target_policy"] == TARGET
        selected = np.load(full / fm["files"]["selected_episode_indices"])
        expected = np.array([t*550+i for t in range(50) for i in range(50)])
        np.testing.assert_array_equal(selected, expected)
        done = np.load(full / fm["files"]["processed"], mmap_mode="r")
        old_tasks = [t for t in range(50) if done[selected//550 == t].all()]
        previous_states = {t["task_index"]: t["status"] for t in previous["tasks"]}
        assert all(previous_states[t] == "failed" for t in range(50) if t not in old_tasks)
        record(run / "full_native_reuse.json", dict(source=str(full), previous_run=str(args.previous_run),
               task_indices=old_tasks, copied_episodes=0, existing_completed_episodes=len(old_tasks)*50,
               masks_valid_confidence_unchanged=True))
    for task in old_tasks:
        record(receipts / f"{task:02d}.json", dict(task_index=task, task=OFFICIAL_TASK_NAMES[task],
               status="reused_previous_native" if previous else "reused_certified", episodes=50,
               source=str(full if previous else native)))
    work = queue.Queue()
    for task in range(50):
        if task not in old_tasks:
            work.put(task)

    def worker(gpu):
        while True:
            try:
                task = work.get_nowait()
            except queue.Empty:
                return
            name = OFFICIAL_TASK_NAMES[task]
            receipt = dict(task_index=task, task=name, gpu=gpu, episodes=0)
            path = receipts / f"{task:02d}.json"
            task_env = dict(env, REPO_ROOT=str(code), ROBOTWIN_VENDOR_ROOT=str(vendor),
                            ROBOTWIN_ROOT=str(args.data), ROBOTWIN_PREP_ROOT=str(args.prep),
                            ROBOTWIN_ARCHIVE_ROOT=str(archive), ROBOTWIN_PYTHON=python,
                            EXPORT_PYTHON=python, EXPORT_AFTER_COLLECTION="false",
                            ROBOTWIN_NATIVE_LOG_ROOT=str(run / "native_logs"),
                            TASK_INDEX=str(task), GPU_ID=gpu)
            try:
                receipt["status"] = "pilot_replay"
                record(path, receipt)
                execute(["bash", runner], logs / f"{task:02d}_{name}_pilot_replay.log",
                        dict(task_env, NATIVE_MASK_PILOT="true"))
                receipt["status"] = "pilot_rgb_alignment"
                record(path, receipt)
                execute(export_command(pilot, True, task), logs / f"{task:02d}_{name}_pilot_export.log")
                receipt["status"] = "full_replay"
                record(path, receipt)
                execute([python, prepare, "--archive-root", archive, "--robotwin-root", vendor,
                         "--task-config", "demo_clean_target_mask", "--task-index", str(task)],
                        logs / f"{task:02d}_{name}_full_prepare.log")

                src = vendor / "data" / name / "demo_clean_target_mask_pilot"
                dst = vendor / "data" / name / "demo_clean_target_mask"
                (dst / "data").mkdir()
                shutil.copy2(src / "data/episode0.hdf5", dst / "data/episode0.hdf5")
                shutil.copy2(src / "scene_info.json", dst / "scene_info.json")
                execute(["bash", runner], logs / f"{task:02d}_{name}_full_replay.log",
                        dict(task_env, NATIVE_MASK_PILOT="false"))
                count = len(list((dst / "data").glob("episode*.hdf5")))
                assert count == 50, f"Incomplete replay: {count}/50"
                receipt["status"] = "full_rgb_alignment"
                record(path, receipt)
                execute(export_command(full, False, task), logs / f"{task:02d}_{name}_full_export.log")
                receipt.update(status="complete", episodes=50)
            except Exception as error:
                receipt.update(failed_stage=receipt["status"], status="failed", error=str(error))
            record(path, receipt)
            print(json.dumps(receipt), flush=True)
            work.task_done()

    print(f"Native-only: {len(old_tasks)} completed tasks reused; {work.qsize()} tasks "
          "pilot -> RGB gate -> full replay/export", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, gpu_ids))
    manifest = _finalize_status(full)
    _finalize_status(pilot)
    tasks = [read_json(receipts / f"{i:02d}.json") for i in range(50)]
    failures = [t for t in tasks if t["status"] == "failed"]
    record(run / "summary.json", dict(status="FAIL" if failures else "awaiting_teacher_audit",
           tasks=tasks, failed_tasks=[t["task"] for t in failures], mask_root=str(full),
           processed_fraction=manifest["processed_episode_camera_fraction"],
           no_policy_training=True, no_new_trajectories=True, mask_source=SOURCE))
    if failures or manifest["status"] != "complete":
        raise SystemExit("Native mask collection incomplete; failed tasks retained, no training")
    assert manifest["source"] == SOURCE and manifest["target_policy"] == TARGET
    execute([python, code / "scripts/analysis/audit_robotwin_geoeffect_full50_sidecars.py",
             "--protocol", protocol, "--mask-root", full, "--geometry-root", geometry,
             "--output", run / "sidecar_audit.json"], logs / "final_teacher_audit.log")

    final_audit = args.certificate.parent.parent / "full50_sidecars_v1/sidecar_audit.json"
    with final_audit.open("x") as destination:
        destination.write((run / "sidecar_audit.json").read_text())
    record(run / "summary.json", dict(status="PASS", tasks=tasks, mask_root=str(full),
           audit=str(run / "sidecar_audit.json"), no_policy_training=True,
           mask_source=SOURCE))
    print("Native full50 masks and teacher audit PASS; no policy training or rollout evaluation", flush=True)


if __name__ == "__main__":
    main()
