"""Repair original native-mask replays, preserving completed episode-cameras."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import zipfile

import numpy as np

from scripts.data.robotwin_full50_native_20260908 import SOURCE, TARGET, read_json, record
from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_TASK_NAMES, RAW_CAMERA_NAMES, _episode_members, lerobot_source_episode_order,
)
from scripts.mask.export_robotwin2_native_target_masks import (
    _open_zip_hdf5, _open_hdf5, _decode_jpeg, _alignment_frame_indices,
    rgb_alignment_metrics, validate_rgb_alignment, read_native_masks,
)
from scripts.mask.generate_robotwin2_sam3_masks import _finalize_status


PROBE_EPISODES = {11: 16, 16: 17, 21: 40, 29: 0, 39: 6}
CONFIG = "demo_clean_target_mask"


def pending_source_episodes(task, processed, source_order):
    return [source_order[i] for i in range(50) if not processed[task*50+i].all()]


def compare_episode(official, replay, length):
    """Call the existing validator without changing any threshold or preprocessing."""
    result = {}
    for camera in RAW_CAMERA_NAMES:
        item = dict(status="FAIL")
        key = f"observation/{camera}/"
        try:
            item["rgb_alignment"] = validate_rgb_alignment(
                official, replay, camera_name=camera, target_length=length,
                alignment_frames=3, max_rgb_mae=2.0, min_rgb_psnr=35.0,
            )
            item["status"] = "PASS"
        except (ValueError, KeyError) as error:
            item["error"] = str(error)

            frames = []
            if key+"rgb" in official and key+"rgb" in replay:
                for f in _alignment_frame_indices(length, 3):
                    if f < min(len(official[key+"rgb"]), len(replay[key+"rgb"])):
                        try:
                            metrics = rgb_alignment_metrics(_decode_jpeg(official[key+"rgb"][f]),
                                                            _decode_jpeg(replay[key+"rgb"][f]))
                            frames.append(dict(frame=int(f), **metrics))
                        except ValueError:
                            pass
            item["per_frame"] = frames
        for name in ("intrinsic_cv", "extrinsic_cv"):
            if key+name in official and key+name in replay:
                a, b = official[key+name][:], replay[key+name][:]
                if a.shape == b.shape:
                    item[name+"_max_abs_diff"] = float(np.max(np.abs(a-b)))
        result[camera] = item
    return result


def write_passing_cameras(arrays, row, start, length, replay, comparisons, height, width):
    """Identical pack/valid/confidence rules to the old exporter; never overwrite PASS."""
    written = []
    for camera_index, camera in enumerate(RAW_CAMERA_NAMES):
        if arrays["processed"][row, camera_index] or comparisons[camera]["status"] != "PASS":
            continue
        masks = read_native_masks(replay, camera_name=camera, target_length=length,
                                  height=height, width=width)
        valid = masks.reshape(length, -1).any(axis=1)
        arrays["masks"][start:start+length, camera_index] = np.packbits(masks, axis=-1, bitorder="big")
        arrays["valid"][start:start+length, camera_index] = valid
        arrays["confidence"][start:start+length, camera_index] = valid.astype(np.float16)
        for key in ("masks", "valid", "confidence"):
            if hasattr(arrays[key], "flush"):
                arrays[key].flush()
        arrays["processed"][row, camera_index] = True
        if hasattr(arrays["processed"], "flush"):
            arrays["processed"].flush()
        written.append(camera_index)
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "repo", "data", "prep", "previous-run", "certificate"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    run, code, previous = args.run, args.repo, args.previous_run
    vendor = code / "third_party/RoboTwin"
    full = args.prep / "robotwin_target_masks_geoeffect_full50_clean_v1"
    geometry = args.prep / "robotwin_target_geometry_geoeffect_full50_clean_v1"
    old = read_json(previous / "summary.json")
    assert old["status"] == "FAIL" and old["mask_root"] == str(full) and old["mask_source"] == SOURCE
    manifest = read_json(full / "manifest.json")
    assert manifest["source"] == SOURCE and manifest["target_policy"] == TARGET
    assert manifest["rgb_alignment"] == dict(required=True, sampled_frames_per_episode_camera=3,
                                             max_mae=2.0, min_psnr=35.0)
    arrays = {key: np.load(full / manifest["files"][key], mmap_mode="r+" if key in
              ("masks", "valid", "confidence", "processed") else "r")
              for key in ("masks", "valid", "confidence", "processed", "selected_episode_indices",
                          "selected_stored_starts", "episode_starts", "episode_ends")}
    np.testing.assert_array_equal(arrays["selected_episode_indices"],
                                  [t*550+i for t in range(50) for i in range(50)])
    old_states = {t["task_index"]: t for t in old["tasks"]}
    for folder in ("tasks", "alignment", "requests"):
        (run / folder).mkdir()
    env = dict(os.environ, PYTHONPATH=f"{code}:{code / 'src'}")
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        env.pop(key, None)
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    assert len(gpu_ids) == 8
    work = queue.Queue()
    for task, name in enumerate(OFFICIAL_TASK_NAMES):
        if arrays["processed"][task*50:(task+1)*50].all():
            record(run / "tasks" / f"{task:02d}.json", dict(task_index=task, task=name,
                   status="reused_previous_native", episodes=50))
        else:
            assert old_states[task]["status"] == "failed", old_states[task]
            work.put(task)
    record(run / "repair_plan.json", dict(previous_run=str(previous), original_episodes=2500,
           probe_source_episodes=PROBE_EPISODES, thresholds=manifest["rgb_alignment"],
           completed_cameras_preserved=True, rendering_settings_unchanged=True,
           rendering_failures_not_claimed_fixed=True, no_policy_training=True))

    def execute(command, log, task_env):
        with log.open("x") as output:
            return subprocess.run([str(c) for c in command], cwd=vendor, env=task_env,
                                  stdout=output, stderr=subprocess.STDOUT).returncode

    def worker(gpu):
        while True:
            try:
                task = work.get_nowait()
            except queue.Empty:
                return
            name = OFFICIAL_TASK_NAMES[task]
            receipt = dict(task_index=task, task=name, gpu=gpu, status="cpu_salvage")
            receipt_path = run / "tasks" / f"{task:02d}.json"
            record(receipt_path, receipt)
            try:
                archive_path = args.prep / "official_raw_clean" / name / "aloha-agilex_clean_50.zip"
                destination = vendor / "data" / name / CONFIG
                old_dir = previous / "code/third_party/RoboTwin/data" / name / CONFIG
                task_env = dict(env, CUDA_VISIBLE_DEVICES=gpu)
                with zipfile.ZipFile(archive_path) as archive:
                    members = _episode_members(archive)
                    assert set(members) == set(range(50))
                    source_order = lerobot_source_episode_order(members)
                    official_scenes = json.loads(archive.read("aloha-agilex_clean_50/scene_info.json"))

                    def ingest(ep, directory, tag):
                        row = task*50 + source_order.index(ep)
                        global_ep = int(arrays["selected_episode_indices"][row])
                        length = int(arrays["episode_ends"][global_ep]-arrays["episode_starts"][global_ep])
                        start = int(arrays["selected_stored_starts"][row])
                        audit = dict(task=name, task_index=task, source_episode=ep,
                                     global_episode=global_ep, source_tag=tag, status="FAIL")
                        native = directory / "data" / f"episode{ep}.hdf5"
                        audit["native_hdf5"] = str(native)
                        try:
                            scene = read_json(directory / "scene_info.json")[f"episode_{ep}"]
                            if scene != official_scenes[f"episode_{ep}"]:
                                raise ValueError(f"Official/replay scene identity mismatch: {scene}")
                            if tag == "repair":
                                status = read_json(directory / "native_episode_status" / f"episode{ep}.json")
                                assert status["status"] == "PASS" and status["check_success"]
                            with _open_zip_hdf5(archive, members[ep]) as a, _open_hdf5(native) as b:
                                np.testing.assert_array_equal(a["joint_action/vector"][:], b["joint_action/vector"][:])
                                comparisons = compare_episode(a, b, length)
                                audit["cameras"] = comparisons
                                written = write_passing_cameras(arrays, row, start, length, b, comparisons,
                                                                manifest["height"], manifest["width"])
                                audit["written_camera_indices"] = written
                                audit["status"] = "PASS" if arrays["processed"][row].all() else "FAIL"
                        except Exception as error:
                            audit["error"] = repr(error)
                        record(run / "alignment" / f"{task:02d}_{ep:02d}_{tag}.json", audit)
                        with (full / f"native_alignment_repair_r5_shard-{task:03d}.jsonl").open("a") as out:
                            out.write(json.dumps(audit) + "\n")
                        return audit["status"] == "PASS"


                    if old_states[task].get("failed_stage") == "full_rgb_alignment":
                        for ep in pending_source_episodes(task, arrays["processed"], source_order):
                            ingest(ep, old_dir, "previous_success_checked")
                    pending = pending_source_episodes(task, arrays["processed"], source_order)
                    if pending:
                        prepare = [sys.executable, code / "scripts/mask/prepare_robotwin2_native_replay.py",
                                   "--archive-root", args.prep / "official_raw_clean", "--robotwin-root", vendor,
                                   "--task-config", CONFIG, "--task-index", task]
                        assert execute(prepare, run / "logs" / f"{task:02d}_prepare.log", task_env) == 0

                        def collect(episodes, phase):
                            if not episodes:
                                return
                            request = run / "requests" / f"{task:02d}_{phase}.json"
                            with request.open("x") as out:
                                json.dump(episodes, out)
                            receipt.update(status=phase, requested_source_episodes=episodes)
                            record(receipt_path, receipt)
                            rc = execute([sys.executable, vendor / "script/collect_data.py", name, CONFIG],
                                         run / "logs" / f"{task:02d}_{phase}.log",
                                         dict(task_env, ROBOTWIN_REPLAY_EPISODES=str(request)))
                            receipt[phase+"_exit_code"] = rc
                            for ep in episodes:
                                ingest(ep, destination, "repair")

                        probe = PROBE_EPISODES.get(task, pending[0])
                        probes = list(dict.fromkeys([pending[0], probe]))
                        probes = [ep for ep in probes if ep in pending]
                        collect(probes, "repair_probe")
                        left = pending_source_episodes(task, arrays["processed"], source_order)
                        if any(ep in left for ep in probes):
                            receipt["blocker"] = "Known-failure probe still fails original scene/success/RGB gate; no blind full-task rerun"
                        else:
                            collect(left, "repair_full")
                    incomplete = pending_source_episodes(task, arrays["processed"], source_order)
                    receipt.update(status="failed" if incomplete else "complete", episodes=50-len(incomplete),
                                   incomplete_source_episodes=incomplete)
            except Exception as error:
                receipt.update(status="failed", error=repr(error))
            record(receipt_path, receipt)
            print(json.dumps(receipt), flush=True)
            work.task_done()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, gpu_ids))
    final = _finalize_status(full)
    tasks = [read_json(run / "tasks" / f"{t:02d}.json") for t in range(50)]
    failed = [t for t in tasks if t["status"] == "failed"]
    summary = dict(status="FAIL" if failed else "awaiting_teacher_audit", tasks=tasks,
                   failed_tasks=[t["task"] for t in failed], mask_root=str(full), mask_source=SOURCE,
                   processed_fraction=final["processed_episode_camera_fraction"], no_policy_training=True,
                   no_new_trajectories=True)
    record(run / "summary.json", summary)
    if failed or final["status"] != "complete":
        raise SystemExit("Incomplete native teacher; unresolved cases retained; no training")
    command = [sys.executable, code / "scripts/analysis/audit_robotwin_geoeffect_full50_sidecars.py",
               "--protocol", code / "configs/eval/robotwin_geoeffect_full50_clean_epoch5_v1.json",
               "--mask-root", full, "--geometry-root", geometry, "--output", run / "sidecar_audit.json"]
    assert execute(command, run / "logs/final_teacher_audit.log", env) == 0
    audit = read_json(run / "sidecar_audit.json")
    assert audit["status"] == "PASS"
    target = args.certificate.parent.parent / "full50_sidecars_v1/sidecar_audit.json"
    with target.open("x") as out:
        out.write((run / "sidecar_audit.json").read_text())
    record(run / "summary.json", dict(summary, status="PASS", audit=str(run / "sidecar_audit.json")))


if __name__ == "__main__":
    main()
