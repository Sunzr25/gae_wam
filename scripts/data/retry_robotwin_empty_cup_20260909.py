"""One bounded retry of excluded cup views; retain all certified parent data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np

from gae_wam.datasets.lerobot.partial_mask_store import validate_partial_mask_store
from scripts.data.robotwin_full50_native_20260908 import read_json, record
from scripts.data.robotwin_full50_native_repair_20260908 import CONFIG, compare_episode, write_passing_cameras
from scripts.geometry.export_robotwin2_official_raw import _episode_members, lerobot_source_episode_order, RAW_CAMERA_NAMES
from scripts.mask.export_robotwin2_native_target_masks import _open_hdf5, _open_zip_hdf5


PARENT_NAME = "robotwin_target_masks_geoeffect_full50_clean_partial_v1"
OUTPUT_NAME = "robotwin_target_masks_geoeffect_full50_clean_partial_cup_retry_v1"
TASK = "place_empty_cup"


def retry_episodes(ledger):
    return sorted({int(row["source_episode"]) for row in ledger if row["task"] == TASK})


def accept_recovered_views(arrays, row, start, length, replay, checks, height, width):
    recovered = write_passing_cameras(arrays, row, start, length, replay, checks, height, width)
    for camera in recovered:
        arrays["excluded"][row, camera] = False
    if hasattr(arrays["excluded"], "flush"):
        arrays["excluded"].flush()
    return recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "repo", "prep"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args()
    run,code = args.run,args.repo
    parent,output = args.prep/PARENT_NAME,args.prep/OUTPUT_NAME
    manifest = read_json(parent/"manifest.json")
    validate_partial_mask_store(parent,manifest,check_masks=True)
    ledger = read_json(parent/manifest["files"]["exclusion_ledger"])
    episodes = retry_episodes(ledger)
    assert episodes and all(0 <= ep < 50 for ep in episodes)
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    assert len(gpu_ids) == 8
    output.mkdir()
    for relative in manifest["files"].values():
        shutil.copy2(parent/relative,output/relative)
    manifest.update(status="incomplete", parent_mask_root=str(parent), cup_retry_run=str(run))
    record(output/"manifest.json",manifest)
    arrays = {key:np.load(output/manifest["files"][key],mmap_mode="r+" if key in
              ("masks","valid","confidence","processed","excluded") else "r")
              for key in ("masks","valid","confidence","processed","excluded","selected_episode_indices",
                          "selected_stored_starts","episode_starts","episode_ends")}
    before = np.array(arrays["processed"])
    (run/"alignment").mkdir(); (run/"workers").mkdir()
    record(run/"retry_plan.json",dict(parent_mask_root=str(parent),output_mask_root=str(output),
        source_episodes=episodes, attempts_per_episode=1, threshold_changes=False,
        parallel_workers=8, no_policy_training=True, no_policy_evaluation=True))

    def worker(item):
        index,gpu = item
        requested = episodes[index::8]
        workdir = run/"workers"/f"worker{index}"
        workdir.mkdir()
        vendor = workdir/"RoboTwin"
        shutil.copytree(code/"third_party/RoboTwin",vendor,symlinks=True)
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONPATH=f"{code}:{code/'src'}")
        request = workdir/"requested_episodes.json"
        request.write_text(json.dumps(requested))
        env["ROBOTWIN_REPLAY_EPISODES"] = str(request)
        result = dict(worker=index,source_episodes=requested,status="running")
        record(workdir/"status.json",result)
        def execute(command,name):
            with (workdir/name).open("x") as log:
                return subprocess.run([str(v) for v in command],cwd=vendor,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        try:
            rc = execute([sys.executable,code/"scripts/mask/prepare_robotwin2_native_replay.py",
                "--archive-root",args.prep/"official_raw_clean","--robotwin-root",vendor,
                "--task-config",CONFIG,"--task-index","29"],"prepare.log")
            assert rc == 0, "Replay preparation failed"
            result["collection_exit_code"] = execute([sys.executable,vendor/"script/collect_data.py",TASK,CONFIG],"collect.log")
            destination = vendor/"data"/TASK/CONFIG
            archive_path = args.prep/"official_raw_clean"/TASK/"aloha-agilex_clean_50.zip"
            with zipfile.ZipFile(archive_path) as archive:
                members = _episode_members(archive)
                order = lerobot_source_episode_order(members)
                scenes = json.loads(archive.read("aloha-agilex_clean_50/scene_info.json"))
                for ep in requested:
                    report = dict(source_episode=ep,status="retry_failed_parent_retained")
                    try:
                        receipt = destination/"native_episode_status"/f"episode{ep}.json"
                        status = read_json(receipt)
                        report["replay_receipt"] = str(receipt)
                        assert status["status"] == "PASS" and status["check_success"] and status["scene_identity"]
                        assert read_json(destination/"scene_info.json")[f"episode_{ep}"] == scenes[f"episode_{ep}"]
                        row = 29*50+order.index(ep)
                        global_ep = int(arrays["selected_episode_indices"][row])
                        start = int(arrays["selected_stored_starts"][row])
                        length = int(arrays["episode_ends"][global_ep]-arrays["episode_starts"][global_ep])
                        native = destination/"data"/f"episode{ep}.hdf5"
                        with _open_zip_hdf5(archive,members[ep]) as a,_open_hdf5(native) as b:
                            np.testing.assert_array_equal(a["joint_action/vector"][:],b["joint_action/vector"][:])
                            checks = compare_episode(a,b,length)
                            recovered = accept_recovered_views(arrays,row,start,length,b,checks,manifest["height"],manifest["width"])
                        report.update(status="audited", cameras=checks, recovered_camera_indices=recovered,
                                      selected_row=row,global_episode=global_ep,native_hdf5=str(native))
                    except Exception as error:
                        report["error"] = repr(error)
                    record(run/"alignment"/f"episode{ep:02d}.json",report)
            result["status"] = "finished"
        except Exception as error:
            result.update(status="failed",error=repr(error))
        record(workdir/"status.json",result)
        print(json.dumps(result),flush=True)
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        workers = list(pool.map(worker,enumerate(gpu_ids)))
    assert not np.any(before & ~arrays["processed"]), "A certified parent camera was removed"
    retained = []
    for row in ledger:
        if arrays["excluded"][row["selected_row"],row["camera_index"]]:
            if row["task"] == TASK:
                row["additional_retry_evidence"] = str(run/"alignment"/f"episode{row['source_episode']:02d}.json")
            retained.append(row)
    (output/"exclusion_ledger.json").write_text(json.dumps(retained,indent=2)+"\n")
    recovered = int((arrays["processed"] & ~before).sum())
    manifest.update(status="complete_with_exclusions",processed_episode_camera_fraction=float(arrays["processed"].mean()),
                    excluded_episode_camera_fraction=float(arrays["excluded"].mean()),pending_episode_cameras=0)
    record(output/"manifest.json",manifest)
    accounting = validate_partial_mask_store(output,manifest,check_masks=True)
    summary = dict(status="awaiting_teacher_audit",source_episodes=episodes,workers=workers,
        recovered_episode_cameras=recovered,mask_root=str(output),accounting=accounting,
        no_policy_training=True,no_policy_evaluation=True)
    record(run/"summary.json",summary)
    with (run/"logs/teacher_audit.log").open("x") as log:
        rc = subprocess.run([sys.executable,str(code/"scripts/analysis/audit_robotwin_partial_teacher_20260908.py"),
            "--mask-root",str(output),"--geometry-root",str(args.prep/"robotwin_target_geometry_geoeffect_full50_clean_v1"),
            "--output",str(run/"teacher_audit.json")],cwd=code,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),
            stdout=log,stderr=subprocess.STDOUT).returncode
    audit = read_json(run/"teacher_audit.json")
    record(run/"summary.json",dict(summary,status="retry_finished",teacher_audit_status=audit["status"],
        teacher_audit_exit_code=rc,teacher_blockers=audit.get("blockers",[]),
        note="Retry finished does not mean the original teacher quality gate passed"))


if __name__ == "__main__":
    main()
