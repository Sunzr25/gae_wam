#!/usr/bin/env python3
"""Offline RoboTwin gallery: recorded MP4s + exact log identities, no model/env imports."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import html
import itertools
import json
from pathlib import Path
import shutil
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

ROOTS = {
    "imagewam": Path("/data/user/mask3dimagewam/runs/robotwin-imagewam-full50-eval-20260910/clean30k-eval-EKjLttKm/evaluation"),
    "effectwam": Path("/data/user/mask3dimagewam/runs/robotwin-geoeffect-full50-eval-20260911/eval-miMag5xH/evaluation"),
}
METHODS = tuple(ROOTS)
LABELS = {"imagewam": "ImageWAM", "effectwam": "EffectWAM"}
PLANNED = [
    ("clean", "handover_block", 4300012, "only_effectwam"),
    ("clean", "blocks_ranking_size", 4300015, "only_effectwam"),
    ("clean", "move_stapler_pad", 4300040, "only_effectwam"),
    ("random", "beat_block_hammer", 4300004, "only_effectwam"),
    ("clean", "adjust_bottle", 4300037, "both_success"),
    ("random", "blocks_ranking_rgb", 4300027, "only_imagewam"),
]
CAMERAS = {"head_camera": [0, 0, 320, 240],
           "left_camera": [0, 240, 320, 480], "right_camera": [320, 240, 640, 480],
           "recorded_mosaic": [0, 0, 640, 480]}
LIMITATIONS = [
    "Post-hoc qualitative selection; selected outcomes are not an estimate of overall performance.",
    "Exact task/condition/evaluation-seed/scene-seed/instruction match, NOT certified identical initial simulator states.",
    "No complete initial simulator state or executed action trace was saved in these source records.",
    "First-frame differences are reported, not used as proof of equal hidden state or a reason to rerun.",
    "Sources are lossy H.264 recordings. PNG exports preserve decoded frames, not pre-encoding sensor pixels.",
    "Failure videos lack the observation after their last action. Last recorded frame is not the final state.",
    "Frame index maps to policy action-call count, not SAPIEN physics steps or wall-clock seconds.",
    "Video FPS=10 is playback FPS, not a claim about control frequency.",
    "Sequences illustrate behavior, not a causal mechanism or visual-action consistency proof.",
]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def fresh(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refuse nonempty output: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def csv_write(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["case_id"])
        w.writeheader()
        w.writerows(rows)


def category(i, e):
    if type(i) is not bool or type(e) is not bool:
        raise ValueError("Unknown outcome")
    return "both_success" if i and e else "only_effectwam" if e else "only_imagewam" if i else "both_failure"


def index_unique(rows):
    out = {}
    for r in rows:
        key = (r["phase"], r["task"], r["evaluation_seed"], r["scene_seed"])
        if key in out:
            raise ValueError(f"Duplicate episode key; no outcome-based retry selection: {key}")
        out[key] = r
    return out


def inventory(output):
    output = fresh(output)
    (output / "resolved_configs").mkdir()
    manifests = {m: read(root / "manifest.json") for m, root in ROOTS.items()}
    all_rows, per_method, source = [], {}, {}
    for m, root in ROOTS.items():
        manifest = manifests[m]
        source[m] = dict(packet=str(root), manifest=str(root / "manifest.json"),
                         checkpoint=manifest["source"], training_seed=manifest["training_seed"],
                         evaluation_seed=manifest["evaluation_seed"], simulator_binary_version="unknown")
        shutil.copy2(root / "manifest.json", output / "resolved_configs" / f"{m}_manifest.json")
        shutil.copy2(manifest["source"]["config"], output / "resolved_configs" / f"{m}_training.yaml")
        per_method[m] = []
        for phase, result_dir in manifest["result_dirs"].items():
            config = yaml.safe_load((root / f"{phase}_resolved.yaml").read_text())
            shutil.copy2(root / f"{phase}_resolved.yaml", output / "resolved_configs" / f"{m}_{phase}.yaml")
            assert config["seed"] == manifest["evaluation_seed"] == 42
            ev = config["EVALUATION"]
            assert ev["skip_get_obs_within_replan"] is False
            source[m][phase + "_inference"] = {k: ev.get(k) for k in (
                "task_config", "action_horizon", "replan_steps", "num_inference_steps", "text_cfg_scale",
                "skip_get_obs_within_replan", "robotwin_camera_layout", "instruction_type", "action_mode")}
            for task in sorted(manifest["tasks"]):
                log = Path(result_dir) / task / "episode_end_states.jsonl"
                rr = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
                if len(rr) != 100:
                    raise ValueError(f"Expected complete 100-episode source: {log}")
                for line_no, r in enumerate(rr, 1):
                    if type(r["success"]) is not bool:
                        raise ValueError(f"Unknown outcome: {log}:{line_no}")
                    video = Path(r["video_path"])
                    record = dict(method=m, phase=phase, task=task, training_seed=manifest["training_seed"],
                        evaluation_seed=manifest["evaluation_seed"], scene_seed=r["seed"], episode_idx=r["episode_idx"],
                        instruction=r["instruction"], success=r["success"], action_calls=r["take_action_cnt"],
                        step_limit=r["step_lim"], video_path=str(video), video_present=video.is_file() and video.stat().st_size > 0,
                        source_log=str(log), source_line=line_no, checkpoint=manifest["source"]["checkpoint"],
                        checkpoint_step=manifest["source"]["step"], initial_state_id=None, snapshot=None,
                        perturbation_instance_id=None, recovery_type="R0_existing_video")
                    per_method[m].append(record)
        all_rows.extend(per_method[m])
        index_unique(per_method[m])
    for phase in ("clean", "random"):
        assert source["imagewam"][phase + "_inference"] == source["effectwam"][phase + "_inference"]
    ix, ex = [index_unique(per_method[m]) for m in METHODS]
    pairs, audit = [], {}
    for phase in ("clean", "random"):
        ik, ek = [{k for k in x if k[0] == phase} for x in (ix, ex)]
        shared = sorted(ik & ek)
        rejected = 0
        for key in shared:
            i, e = ix[key], ex[key]
            if i["instruction"] != e["instruction"]:
                rejected += 1
                continue
            assert i["step_limit"] == e["step_limit"]
            cid = f"{phase}__{i['task']}__scene{i['scene_seed']}"
            pairs.append(dict(case_id=cid, phase=phase, task=i["task"], scene_seed=i["scene_seed"],
                evaluation_seed=i["evaluation_seed"], instruction=i["instruction"], category=category(i["success"], e["success"]),
                imagewam=i, effectwam=e, initial_state_certified=False, inference_config_match=True))
        pp = [p for p in pairs if p["phase"] == phase]
        counts = {c: sum(p["category"] == c for p in pp) for c in ("both_success", "only_effectwam", "only_imagewam", "both_failure")}
        assert sum(counts.values()) == len(pp)
        audit[phase] = dict(common_scene_seeds=len(shared), instruction_mismatch=rejected,
            metadata_matched=len(pp), imagewam_without_scene_match=len(ik-ek), effectwam_without_scene_match=len(ek-ik),
            categories=counts, total_successes={m: sum(r["success"] for r in per_method[m] if r["phase"] == phase) for m in METHODS},
            total_episodes_per_method=5000)
    selected = []
    for phase, task, seed, cls in PLANNED:
        matches = [p for p in pairs if (p["phase"], p["task"], p["scene_seed"]) == (phase, task, seed)]
        assert len(matches) == 1 and matches[0]["category"] == cls
        assert all(matches[0][m]["video_present"] for m in METHODS)
        selected.append(matches[0])
    assert max(Counter(c["task"] for c in selected).values()) <= 2
    rules = dict(selection_seed=20260913, sampling="deterministic; no RNG needed", selection="post-hoc, not preregistered",
        four_positive="Four cases retained from the previously discussed plan; no new frame screening to find more wins.",
        references="Lexicographically first clean both-success and random only-ImageWAM metadata-matched case.",
        max_pairs=6, max_per_task=2, exclusion="Duplicate keys raise; different instruction excluded; no success-based retry dedup.",
        primary_pair_key=["phase", "original_task", "evaluation_seed", "scene_seed", "exact_instruction"],
        time_schedule="0, half shorter recorded duration, shorter end, midpoint of the two ends, longer end",
        relative_schedule="Independent 0/25/50/75/100% recorded duration; NOT semantic-stage/time alignment",
        ROI="One fixed workspace rectangle per case, identical for both methods and every frame; no output-conditioned tracking.")
    write(output / "source_manifest.json", source)
    write(output / "inventory.json", all_rows)
    write(output / "pairing_audit.json", audit)
    write(output / "metadata_matched_pairs.json", pairs)
    write(output / "locked_candidates.json", dict(created_utc=datetime.now(timezone.utc).isoformat(), candidates=selected))
    write(output / "selection_rules.json", rules)
    csv_write(output / "candidates_B.csv", [dict(case_id=c["case_id"], phase=c["phase"], task=c["task"], scene_seed=c["scene_seed"],
        category=c["category"], instruction=c["instruction"], imagewam_episode=c["imagewam"]["episode_idx"],
        effectwam_episode=c["effectwam"]["episode_idx"]) for c in selected])
    write(output / "budget_ledger.json", dict(new_episode_starts=0, new_inference=0, gpu_jobs=0, mode="offline existing MP4 decoding only"))
    text = "# RoboTwin pairing audit\n\n" + json.dumps(audit, indent=2) + "\n\n" + "\n".join("- " + x for x in LIMITATIONS)
    (output / "pairing_audit.md").write_text(text + "\n")
    print(json.dumps(dict(output=str(output), episodes=len(all_rows), locked=len(selected), pairing=audit), indent=2), flush=True)


def reader(path):
    return imageio.get_reader(str(path), format="FFMPEG", input_params=["-threads", "1"], output_params=["-threads", "1"])


def font(size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


def starts(source, output):
    output = fresh(output)
    cases = read(Path(source) / "locked_candidates.json")["candidates"]
    sheet = Image.new("RGB", (960, len(cases)*410), "white")
    for row, case in enumerate(cases):
        for col, m in enumerate(METHODS):
            r = reader(case[m]["video_path"])
            try:
                im = Image.fromarray(r.get_data(0)).crop(CAMERAS["head_camera"])
            finally:
                r.close()
            im.save(output / f"{case['case_id']}__{m}__head_camera__start.png")
            sheet.paste(im.resize((480, 360)), (col*480, row*410+50))
            d = ImageDraw.Draw(sheet)
            d.text((col*480+8, row*410+6), f"{case['phase']} / {case['task']}", font=font(18), fill="black")
            d.text((col*480+8, row*410+28), LABELS[m]+f" | scene {case['scene_seed']}", font=font(16), fill="black")
    sheet.save(output / "initial_head_pairs.png")


def schedules(ends):
    short, long = min(ends), max(ends)
    common = [0, round(short / 2), short, round((short + long) / 2), long]
    return {"control_aligned": [[k if k <= end else None for k in common] for end in ends],
            "relative_progress": [np.linspace(0, end, 5).round().astype(int).tolist() for end in ends]}


def validate_roi(roi):
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= 320 and 0 <= y0 < y1 <= 240):
        raise ValueError("ROI outside native head_camera frame")


def tile(frame, rec, step, end, camera, roi, width=360):
    height = 422 if camera == "head_camera" else 326
    canvas = Image.new("RGB", (width, height), "#f7f7f7")
    d = ImageDraw.Draw(canvas)
    label = LABELS[rec["method"]]
    if step is None:
        d.text((12, 110), label + ": Terminated", fill="black", font=font(20))
        d.text((12, 144), f"End action call: {rec['action_calls']}", fill="black", font=font(17))
        d.text((12, 176), "No repeated final frame", fill="#555", font=font(16))
        return canvas
    im = Image.fromarray(frame).crop(CAMERAS[camera])
    canvas.paste(im.resize((360, 270), Image.Resampling.LANCZOS), (0, 30))
    d.text((6, 6), f"{label} | action-call step {step}", fill="black", font=font(16))
    if step == end:
        note = f"Success at {step}" if rec["success"] else f"Last recorded {step}; failure logged at {rec['action_calls']}"
        d.text((6, 304), note, fill="black", font=font(12))
    if camera == "head_camera":
        scale = 360 / 320
        box = [round(x * scale) for x in roi]
        d.rectangle((box[0], box[1]+30, box[2], box[3]+30), outline="#ffce35", width=2)
        crop = im.crop(roi)
        scale = min(190 / crop.width, 94 / crop.height)
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
        canvas.paste(crop, (6, 324))
        d.text((208, 352), "Shared ROI", fill="black", font=font(15))
        d.text((208, 378), "viewing aid", fill="#555", font=font(14))
    return canvas


def closeup_tile(frame, rec, step, end, roi):
    if step is None:
        return tile(frame, rec, step, end, "recorded_mosaic", roi)
    canvas = Image.new("RGB", (360, 326), "#f7f7f7")
    im = Image.fromarray(frame).crop(CAMERAS["head_camera"]).crop(roi)
    factor = min(360 / im.width, 270 / im.height)
    im = im.resize((round(im.width*factor), round(im.height*factor)), Image.Resampling.LANCZOS)
    canvas.paste(im, ((360-im.width)//2, 30+(270-im.height)//2))
    d = ImageDraw.Draw(canvas)
    d.text((6, 6), f"{LABELS[rec['method']]} | action-call step {step}", font=font(16), fill="black")
    if step == end:
        note = f"Success at {step}" if rec["success"] else f"Last recorded {step}; failure logged at {rec['action_calls']}"
        d.text((6, 304), note, font=font(12), fill="black")
    return canvas


def extract(rec, steps, output, case, roi, manifests):
    r = reader(rec["video_path"])
    meta = r.get_meta_data()
    count = r.count_frames()
    expected = rec["action_calls"] + int(rec["success"])
    if count != expected or tuple(meta["size"]) != (640, 480):
        r.close()
        raise ValueError(f"Frame/action mapping mismatch: {rec['video_path']} {count} vs {expected}, size {meta['size']}")
    if meta["fps"] != 10:
        raise ValueError("Unexpected source playback FPS")
    chosen = {}
    try:
        for step in sorted(steps):
            frame = r.get_data(step)
            chosen[step] = frame
            for camera, bounds in CAMERAS.items():
                rel = Path("raw_assets") / f"{case['case_id']}__{rec['method']}__{camera}__{step:06d}.png"
                im = Image.fromarray(frame).crop(bounds)
                im.save(output / rel)
                crop_rel = None
                if camera == "head_camera":
                    crop_rel = Path("cropped_assets") / rel.name
                    im.crop(roi).save(output / crop_rel)
                manifests.append(dict(case_id=case["case_id"], method=rec["method"], task=case["task"], phase=case["phase"],
                    training_seed=rec["training_seed"], evaluation_seed=rec["evaluation_seed"], scene_seed=rec["scene_seed"],
                    checkpoint=rec["checkpoint"], checkpoint_step=rec["checkpoint_step"], episode_idx=rec["episode_idx"],
                    snapshot=None, horizon=None, prediction_mode="not_applicable_closed_loop", camera=camera,
                    camera_is_wrist=camera in ("left_camera", "right_camera"), source_path=rec["video_path"],
                    frame_index=step, action_call_step=step, physics_step=None, sampling="success_terminal" if rec["success"] and step == count-1 else "before_next_action_call",
                    video_time_seconds=step / meta["fps"], playback_fps=meta["fps"], ROI=roi if camera == "head_camera" else None,
                    raw_output=str(rel), crop_output=str(crop_rel) if crop_rel else None,
                    success=rec["success"], success_source=f"{rec['source_log']}:{rec['source_line']}",
                    unresolved="Initial simulator state not saved; MP4 is lossy; failed rollout post-final-action frame missing."))
    finally:
        r.close()
    dest = output / "videos" / f"{case['case_id']}__{rec['method']}__original_mosaic.mp4"
    shutil.copy2(rec["video_path"], dest)
    manifests.append(dict(case_id=case["case_id"], method=rec["method"], source_path=rec["video_path"],
                          output=str(dest.relative_to(output)), kind="byte_copied_original_video", frames=count, fps=meta["fps"]))
    return chosen, dict(frames=count, expected_frames=expected, size=meta["size"], fps=meta["fps"],
                        success_terminal_present=rec["success"], frame_to_action_mapping_pass=True)


def synchronized(case, output, roi):
    rs = [reader(case[m]["video_path"]) for m in METHODS]
    rel = Path("videos") / f"{case['case_id']}__head_camera__control_aligned.mp4"
    writer = imageio.get_writer(str(output / rel), format="FFMPEG", codec="libx264", fps=10, pixelformat="yuv420p",
                               macro_block_size=1, ffmpeg_params=["-threads", "1", "-crf", "20"])
    count = 0
    try:
        for step, frames in enumerate(itertools.zip_longest(*rs)):
            canvas = Image.new("RGB", (480, 808), "white")
            for row, (m, frame) in enumerate(zip(METHODS, frames)):
                y = row * 404
                d = ImageDraw.Draw(canvas)
                rec = case[m]
                if frame is None:
                    d.text((14, y+100), f"{LABELS[m]}: Terminated at {rec['action_calls']}", font=font(20), fill="black")
                    continue
                im = Image.fromarray(frame).crop(CAMERAS["head_camera"]).resize((480, 360), Image.Resampling.LANCZOS)
                canvas.paste(im, (0, y+30))
                text = f"{LABELS[m]} | action-call step {step}"
                if rec["success"] and step == rec["action_calls"]:
                    text += " | Success"
                elif not rec["success"] and step == rec["action_calls"] - 1:
                    text += " | Last recorded"
                d.text((8, y+7), text, font=font(17), fill="black")
                d.rectangle((round(roi[0]*1.5), y+30+round(roi[1]*1.5), round(roi[2]*1.5), y+30+round(roi[3]*1.5)), outline="#ffce35", width=2)
            writer.append_data(np.asarray(canvas))
            count += 1
    finally:
        writer.close()
        for r in rs:
            r.close()
    check = reader(output / rel)
    try:
        assert check.count_frames() == count
        check.get_data(0)
        check.get_data(count-1)
    finally:
        check.close()
    return dict(output=str(rel), frames=count, fps=10, source_videos=[case[m]["video_path"] for m in METHODS],
                mapping="output frame k is recorded action-call step k; terminated row is blank, not frozen")


def compose(source, output, pilot=False, roi_file=None):
    begin = time.monotonic()
    source = Path(source).resolve()
    output = fresh(output)
    for name in ("videos", "raw_assets", "cropped_assets", "contact_sheets", "cases"):
        (output / name).mkdir()
    cases = read(source / "locked_candidates.json")["candidates"]
    if pilot:
        cases = cases[:1]
    rois = read(roi_file) if roi_file else {}
    assets, validation, index_cards = [], [], []
    for case in cases:
        print("Composing " + case["case_id"], flush=True)
        cid = case["case_id"]
        roi = rois.get(cid, [0, 0, 320, 240])
        validate_roi(roi)
        ends = [case[m]["action_calls"] - int(not case[m]["success"]) for m in METHODS]
        plans = schedules(ends)
        frames, info = {}, {}
        for row, m in enumerate(METHODS):
            needed = {k for schedule in plans.values() for k in schedule[row] if k is not None}
            frames[m], info[m] = extract(case[m], needed, output, case, roi, assets)
        a, b = [frames[m][0].astype(np.float32) for m in METHODS]
        initial = {camera: float(np.abs(a[y0:y1, x0:x1]-b[y0:y1, x0:x1]).mean())
                   for camera, (x0, y0, x1, y1) in CAMERAS.items()}
        body = f"<h1>{html.escape(cid)}</h1><p>{html.escape(case['instruction'])}</p>"
        body += f"<p>Historical outcomes: ImageWAM {'Success' if case['imagewam']['success'] else 'Failure'}; EffectWAM {'Success' if case['effectwam']['success'] else 'Failure'}. Training/evaluation seed 42; final checkpoint step 30000; scene seed {case['scene_seed']}.</p>"
        body += "<p>Metadata-matched historical executions, not certified identical simulator snapshots. Yellow box = shared viewing ROI, NOT mask/attention/predicted motion.</p>"
        for mode, schedule in plans.items():
            for camera in CAMERAS:
                h = 422 if camera == "head_camera" else 326
                sheet = Image.new("RGB", (1800, 2*h+76), "white")
                d = ImageDraw.Draw(sheet)
                title = f"{case['phase']} / {case['task']} | {camera} | {mode}"
                d.text((10, 8), title, fill="black", font=font(23))
                subtitle = "Independent relative progress; NOT equal elapsed time or aligned semantic stages" if mode == "relative_progress" else "Same action-call index; shorter rollout becomes Terminated"
                d.text((10, 43), subtitle, fill="#555", font=font(18))
                for row, m in enumerate(METHODS):
                    for col, step in enumerate(schedule[row]):
                        sheet.paste(tile(frames[m].get(step), case[m], step, ends[row], camera, roi), (col*360, 76+row*h))
                rel = Path("contact_sheets") / f"{cid}__{camera}__{mode}.png"
                sheet.save(output / rel)
                assets.append(dict(case_id=cid, kind="contact_sheet", camera=camera, schedule=mode,
                    action_call_steps=schedule, methods=list(METHODS), output=str(rel),
                    ROI=roi if camera == "head_camera" else None, source_paths=[case[m]["video_path"] for m in METHODS]))
                body += f'<h2>{camera} / {mode}</h2><a href="../{rel}"><img width="100%" src="../{rel}"></a>'
                if camera == "head_camera":
                    zoom = Image.new("RGB", (1800, 728), "white")
                    zd = ImageDraw.Draw(zoom)
                    zd.text((10, 8), f"{case['phase']} / {case['task']} | shared head_camera ROI {roi}", font=font(23), fill="black")
                    zd.text((10, 43), subtitle, font=font(18), fill="#555")
                    for row, m in enumerate(METHODS):
                        for col, step in enumerate(schedule[row]):
                            zoom.paste(closeup_tile(frames[m].get(step), case[m], step, ends[row], roi), (360*col, 76+326*row))
                    zrel = Path("contact_sheets") / f"{cid}__head_camera_ROI__{mode}.png"
                    zoom.save(output / zrel)
                    assets.append(dict(case_id=cid, kind="ROI_contact_sheet", camera="head_camera", ROI=roi, schedule=mode,
                        action_call_steps=schedule, methods=list(METHODS), output=str(zrel), source_paths=[case[m]["video_path"] for m in METHODS]))
                    body += f'<h3>Uniform workspace close-up</h3><a href="../{zrel}"><img width="100%" src="../{zrel}"></a>'
                    body += '<p>Click individual unannotated head-camera frames:</p>'
                    for row, m in enumerate(METHODS):
                        body += f'<p>{LABELS[m]}: '
                        for step in schedule[row]:
                            if step is not None:
                                name = f"{cid}__{m}__head_camera__{step:06d}.png"
                                body += f'<a href="../raw_assets/{name}">step {step}</a> · '
                        body += '</p>'
        video = synchronized(case, output, roi)
        assets.append(dict(case_id=cid, kind="synchronized_video", **video))
        body += f'<h2>Control-aligned video: head_camera</h2><video width="480" controls preload="metadata" src="../{video["output"]}"></video>'
        for m in METHODS:
            name = f"{cid}__{m}__original_mosaic.mp4"
            body += f'<h2>{LABELS[m]}: original three-view video</h2><video width="640" controls preload="metadata" src="../videos/{name}"></video>'
        body += "<h2>Source and timing</h2><pre>" + html.escape(json.dumps(dict(pair=case, initial_frame_mean_absolute_RGB_difference=initial, video=info), indent=2)) + "</pre>"
        (output / "cases" / f"{cid}.html").write_text(page(body))
        index_cards.append(f'<section><h2><a href="cases/{cid}.html">{cid}</a></h2><p>{case["category"]}</p><a href="cases/{cid}.html"><img width="100%" src="contact_sheets/{cid}__head_camera__relative_progress.png"></a></section>')
        validation.append(dict(case_id=cid, videos=info, initial_frame_mae_0_255=initial, initial_state_certified=False,
            ROI=roi, ROI_shared_and_in_bounds=True, source_records=2, new_rollouts=0, synchronized=video))
    with (output / "asset_manifest.jsonl").open("w") as f:
        for item in assets:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    write(output / "validation_report.json", dict(cases=validation, total_pairs=len(cases),
        episode_starts=0, model_inference=0, gpu_jobs=0, workers=1, source_videos_copied=2*len(cases),
        elapsed_seconds=time.monotonic()-begin, all_outputs_traceable=True,
        initial_state_full_certification=False, manual_visual_review="pending", limitations=LIMITATIONS))
    write(output / "ROI.json", {c["case_id"]: rois.get(c["case_id"], [0, 0, 320, 240]) for c in cases})
    body = "<h1>RoboTwin closed-loop qualitative gallery</h1><p>Existing historical videos only. No new training, inference or rollout.</p>"
    body += "<ul>" + "".join("<li>" + html.escape(x) + "</li>" for x in LIMITATIONS) + "</ul>"
    body += "<p>中文结论与推荐见交付包根目录的 review_shortlist.md。全部正向及反向候选均保留。</p>"
    (output / "index.html").write_text(page(body + "".join(index_cards)))
    print(json.dumps(dict(output=str(output), pairs=len(cases), seconds=time.monotonic()-begin)), flush=True)


def page(body):
    return '<!doctype html><html><head><meta charset="utf-8"><title>RoboTwin closed-loop gallery</title><style>body{max-width:1840px;margin:24px auto;padding:16px;font-family:Arial,sans-serif;color:#222;background:#eee}section{background:white;padding:12px;margin:24px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}img{height:auto}video{max-width:100%}a{color:#155da1}</style></head><body>' + body + '</body></html>'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=("inventory", "starts", "compose"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--roi-file", type=Path)
    a = p.parse_args()
    if a.stage == "inventory":
        inventory(a.output)
    elif a.stage == "starts":
        if a.source is None:
            p.error("starts requires --source inventory directory")
        starts(a.source, a.output)
    else:
        if a.source is None:
            p.error("compose requires --source inventory directory")
        compose(a.source, a.output, a.pilot, a.roi_file)


if __name__ == "__main__":
    main()
