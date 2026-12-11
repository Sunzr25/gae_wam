"""Finish original native replays; isolate RGB-rejected cameras without dropping data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import zipfile

import numpy as np

from scripts.data.robotwin_full50_native_20260908 import SOURCE, TARGET, read_json, record
from scripts.data.robotwin_full50_native_repair_20260908 import CONFIG, compare_episode, write_passing_cameras
from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES, RAW_CAMERA_NAMES, _episode_members, lerobot_source_episode_order
from scripts.mask.export_robotwin2_native_target_masks import _open_hdf5, _open_zip_hdf5
from gae_wam.datasets.lerobot.partial_mask_store import validate_partial_mask_store


STORE_NAME = "robotwin_target_masks_geoeffect_full50_clean_partial_v1"


def exclude_unaccepted(arrays, row, start, length):
    """Never turn a rejected camera into processed=True or discard its window."""
    cameras = np.flatnonzero(~arrays["processed"][row])
    for camera in cameras:
        for key in ("masks", "valid", "confidence"):
            arrays[key][start:start+length, camera] = 0
        arrays["excluded"][row, camera] = True
    for key in ("masks", "valid", "confidence", "excluded"):
        if hasattr(arrays[key], "flush"):
            arrays[key].flush()
    return cameras.tolist()


def existing_replay(previous, legacy, task, name, episode):
    """Deterministic reuse based on replay receipts, not on RGB outcome."""
    directory = previous / "code/third_party/RoboTwin/data" / name / CONFIG
    receipt = directory / "native_episode_status" / f"episode{episode}.json"
    if receipt.is_file():
        return directory, receipt, read_json(receipt)["status"] == "PASS"
    old_task = read_json(legacy / "tasks" / f"{task:02d}.json")
    if old_task.get("failed_stage") == "full_rgb_alignment":
        return legacy / "code/third_party/RoboTwin/data" / name / CONFIG, legacy / "tasks" / f"{task:02d}.json", True
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "repo", "prep", "previous-run", "legacy-run"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    run, code = args.run, args.repo
    vendor = code / "third_party/RoboTwin"
    original = args.prep / "robotwin_target_masks_geoeffect_full50_clean_v1"
    full = args.prep / STORE_NAME
    previous = read_json(args.previous_run / "summary.json")
    assert previous["status"] in ("FAIL", "PASS") and Path(previous["mask_root"]).resolve() == original.resolve()
    manifest = read_json(original / "manifest.json")
    assert manifest["source"] == SOURCE and manifest["target_policy"] == TARGET
    assert manifest["rgb_alignment"] == dict(required=True, sampled_frames_per_episode_camera=3, max_mae=2.0, min_psnr=35.0)
    full.mkdir()
    for relative in manifest["files"].values():
        shutil.copy2(original / relative, full / relative)
    manifest.update(status="incomplete", parent_mask_root=str(original),
                    predecessor_run=str(args.previous_run), exclusion_policy="reject_camera_keep_training_window_v1")
    manifest["files"].update(excluded="excluded.npy", exclusion_ledger="exclusion_ledger.json")
    np.save(full / "excluded.npy", np.zeros((2500, 3), dtype=bool))
    record(full / "manifest.json", manifest)
    arrays = {key: np.load(full / manifest["files"][key], mmap_mode="r+" if key in
              ("masks", "valid", "confidence", "processed", "excluded") else "r")
              for key in ("masks", "valid", "confidence", "processed", "excluded", "selected_episode_indices",
                          "selected_stored_starts", "episode_starts", "episode_ends")}
    np.testing.assert_array_equal(arrays["selected_episode_indices"], [t*550+i for t in range(50) for i in range(50)])
    for folder in ("tasks", "alignment", "requests"):
        (run / folder).mkdir()
    env = dict(os.environ, PYTHONPATH=f"{code}:{code / 'src'}")
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        env.pop(key, None)
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    assert len(gpu_ids) == 8
    work = queue.Queue()
    for task in range(50):
        work.put(task)

    def execute(command, log, task_env):
        with log.open("x") as out:
            return subprocess.run([str(c) for c in command], cwd=vendor, env=task_env,
                                  stdout=out, stderr=subprocess.STDOUT).returncode

    def worker(gpu):
        while True:
            try:
                task = work.get_nowait()
            except queue.Empty:
                return
            name = OFFICIAL_TASK_NAMES[task]
            state = dict(task=name, task_index=task, status="running", exclusions=[])
            path = run / "tasks" / f"{task:02d}.json"
            record(path, state)
            try:
                if not arrays["processed"][task*50:(task+1)*50].all():
                    archive_path = args.prep / "official_raw_clean" / name / "aloha-agilex_clean_50.zip"
                    with zipfile.ZipFile(archive_path) as archive:
                        members = _episode_members(archive)
                        assert set(members) == set(range(50))
                        order = lerobot_source_episode_order(members)
                        scenes = json.loads(archive.read("aloha-agilex_clean_50/scene_info.json"))

                        def ingest(ep, directory, evidence, success):
                            row = task*50 + order.index(ep)
                            global_ep = int(arrays["selected_episode_indices"][row])
                            start = int(arrays["selected_stored_starts"][row])
                            length = int(arrays["episode_ends"][global_ep] - arrays["episode_starts"][global_ep])
                            native = directory / "data" / f"episode{ep}.hdf5"
                            report = dict(task=name, source_episode=ep, global_episode=global_ep,
                                          native_hdf5=str(native), replay_evidence=str(evidence))
                            if not success:
                                report["rejection_reason"] = "recorded_replay_failure"
                            else:


                                actual_scene = read_json(directory / "scene_info.json")[f"episode_{ep}"]
                                if actual_scene != scenes[f"episode_{ep}"]:
                                    report["rejection_reason"] = "scene_identity_mismatch"
                                else:
                                    with _open_zip_hdf5(archive, members[ep]) as a, _open_hdf5(native) as b:
                                        if not np.array_equal(a["joint_action/vector"][:], b["joint_action/vector"][:]):
                                            report["rejection_reason"] = "joint_trajectory_mismatch"
                                        else:
                                            report["cameras"] = compare_episode(a, b, length)
                                            write_passing_cameras(arrays, row, start, length, b, report["cameras"],
                                                                  manifest["height"], manifest["width"])
                            audit_path = run / "alignment" / f"{task:02d}_{ep:02d}.json"
                            record(audit_path, report)
                            rejected = exclude_unaccepted(arrays, row, start, length)
                            for camera in rejected:
                                state["exclusions"].append(dict(selected_row=row, camera_index=camera,
                                    camera=RAW_CAMERA_NAMES[camera], task=name, source_episode=ep,
                                    global_episode=global_ep, evidence=str(audit_path),
                                    reason=report.get("rejection_reason", "rgb_alignment_gate_failed")))
                            record(path, state)

                        missing = []
                        for local, ep in enumerate(order):
                            if arrays["processed"][task*50+local].all():
                                continue
                            reusable = existing_replay(args.previous_run, args.legacy_run, task, name, ep)
                            if reusable:
                                ingest(ep, *reusable)
                            else:
                                missing.append(ep)
                        if missing:
                            task_env = dict(env, CUDA_VISIBLE_DEVICES=gpu)
                            rc = execute([sys.executable, code / "scripts/mask/prepare_robotwin2_native_replay.py",
                                "--archive-root", args.prep / "official_raw_clean", "--robotwin-root", vendor,
                                "--task-config", CONFIG, "--task-index", task], run / "logs" / f"{task:02d}_prepare.log", task_env)
                            assert rc == 0, "Replay preparation failed"
                            request = run / "requests" / f"{task:02d}.json"
                            request.write_text(json.dumps(missing))
                            state.update(requested_source_episodes=missing, status="replaying_missing")
                            record(path, state)
                            state["collection_exit_code"] = execute([sys.executable, vendor / "script/collect_data.py", name, CONFIG],
                                run / "logs" / f"{task:02d}_collect.log", dict(task_env, ROBOTWIN_REPLAY_EPISODES=str(request)))
                            destination = vendor / "data" / name / CONFIG
                            for ep in missing:
                                receipt = destination / "native_episode_status" / f"episode{ep}.json"
                                ingest(ep, destination, receipt, read_json(receipt)["status"] == "PASS")
                state["status"] = "accounted"
            except Exception as error:
                state.update(status="blocked", error=repr(error))
            record(path, state)
            print(json.dumps({k:v for k,v in state.items() if k != "exclusions"}), flush=True)
            work.task_done()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, gpu_ids))
    tasks = [read_json(run / "tasks" / f"{t:02d}.json") for t in range(50)]
    ledger = [item for task in tasks for item in task["exclusions"]]
    (full / "exclusion_ledger.json").write_text(json.dumps(ledger, indent=2)+"\n")
    pending = int((~(arrays["processed"] | arrays["excluded"])).sum())
    manifest.update(status="incomplete" if pending else "complete_with_exclusions",
                    processed_episode_camera_fraction=float(arrays["processed"].mean()),
                    excluded_episode_camera_fraction=float(arrays["excluded"].mean()),
                    pending_episode_cameras=pending)
    record(full / "manifest.json", manifest)
    summary = dict(status="BLOCKED" if pending else "awaiting_teacher_audit", mask_root=str(full),
                   tasks=tasks, no_policy_training=True, no_policy_evaluation=True, pending_episode_cameras=pending)
    record(run / "summary.json", summary)
    if pending:
        raise SystemExit("Unattempted/unreadable cameras remain pending; no training")
    validate_partial_mask_store(full, manifest, check_masks=True)
    rc = execute([sys.executable, code / "scripts/analysis/audit_robotwin_partial_teacher_20260908.py",
        "--mask-root", full, "--geometry-root", args.prep / "robotwin_target_geometry_geoeffect_full50_clean_v1",
        "--output", run / "teacher_audit.json"], run / "logs/teacher_audit.log", dict(env, CUDA_VISIBLE_DEVICES=""))
    record(run / "summary.json", dict(summary, status="PASS" if rc == 0 else "BLOCKED", teacher_audit=str(run / "teacher_audit.json")))
    if rc:
        raise SystemExit("Teacher audit has blockers; all original training data retained")


if __name__ == "__main__":
    main()
