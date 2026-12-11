#!/usr/bin/env python3
"""Redraw ONLY the five previously shortlisted cases, using existing PNGs."""
from __future__ import annotations

import argparse
import base64
import csv
from html import escape
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import shutil
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[2]
LIBERO = PROJECT / "artifacts/figure3_rollout_capture/20260913_locked_r2"
ROBOTWIN = PROJECT / "artifacts/robotwin_closed_loop_gallery/20260917_r1"
METHODS = ("imagewam", "effectwam")
LABELS = {"imagewam": "ImageWAM", "effectwam": "EffectWAM"}
CASES = [
    ("libero", "B__libero_10__config0779__seed44__trial0", "Moka pot onto stove"),
    ("libero", "B__libero_object__config0756__seed43__trial0", "BBQ sauce into basket"),
    ("robotwin", "clean__handover_block__scene4300012", "Block handover and placement"),
    ("robotwin", "clean__blocks_ranking_size__scene4300015", "Ordering blocks by size"),
    ("robotwin", "random__beat_block_hammer__scene4300004", "Hammer and block (execution reference)"),
]
ROBOT_CAMERAS = {"head_camera": (0, 0, 320, 240), "left_camera": (0, 240, 320, 480),
                 "right_camera": (320, 240, 640, 480)}
CAMERA_LABELS = {"agentview": ("Main view", "agentview"),
    "robot0_eye_in_hand": ("Wrist view", "robot0_eye_in_hand"),
    "head_camera": ("Main view", "head_camera"), "left_camera": ("Left wrist", "left_camera"),
    "right_camera": ("Right wrist", "right_camera")}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def verify_same_step(records):
    """Reject a mixed camera/time/checkpoint column, even if pictures look alike."""
    identity = [(r["case_id"], r["method"], r["source_step"], r["training_seed"],
                 r["evaluation_seed"], r["checkpoint"]) for r in records]
    if len(set(identity)) != 1 or len({r["camera"] for r in records}) != len(records):
        raise ValueError("Mixed camera-column identity or duplicate camera")


def load_case(benchmark, cid, title):
    if benchmark == "libero":
        assert cid in read(LIBERO / "manual_review.json")["recommended"]
        case = next(c for c in read(LIBERO / "locked_candidates.json")["candidates"] if c["case_id"] == cid)
        all_assets = [json.loads(x) for x in (LIBERO / "asset_source_index.jsonl").read_text().splitlines()]
        selected = [a for a in all_assets if a["case_id"] == cid]
        cameras = ["agentview", "robot0_eye_in_hand"]
        records, episodes = {}, {}
        for method in METHODS:
            sm = "geoeffect" if method == "effectwam" else method
            ep = read(LIBERO / "raw_frames" / cid / sm / "episode.json")
            assert ep["exception"] is None and type(ep["success"]) is bool
            if method == "effectwam":
                assert len(ep["paired_start_checks"]) == 2
                assert all(not c["errors"] for c in ep["paired_start_checks"])
            episodes[method] = dict(end=ep["environment_steps"], wait=ep["wait_steps"],
                outcome_step=ep["policy_control_steps"], success=ep["success"], terminal_frame_present=True)
            for a in selected:
                if a["method"] != sm:
                    continue
                r = dict(a, method=method, original_method=sm, source_step=a["environment_step"],
                    display_step=a["policy_control_step"], source_png=a["raw_output"],
                    original_source=a["original_file"], camera=a["camera"], success=ep["success"],
                    upstream_asset_type="native recorded PNG, display rotated 180 degrees by prior audited exporter")
                records[method, a["camera"], a["environment_step"]] = r
        waits = [episodes[m]["wait"] for m in METHODS]
        assert len(set(waits)) == 1
        wait = waits[0]
        ends = [episodes[m]["end"] for m in METHODS]
        common = np.linspace(wait, max(ends), 5).round().astype(int).tolist()
        plans = {"control_aligned": [[s if s <= end else None for s in common] for end in ends],
                 "relative_progress": [np.linspace(wait, end, 5).round().astype(int).tolist() for end in ends]}
        return dict(case_id=cid, benchmark="LIBERO-Plus", title=title, source_root=str(LIBERO), cameras=cameras,
            records=records, episodes=episodes, schedules=plans, camera_size=(256, 256),
            evaluation_seed=case["evaluation_seed"], task=case["task"], condition=case["axis"],
            provenance="Previously captured matched execution; not historical evaluator-video recovery.",
            limitation="Recorded start RGB/flattened state matched; full controller/RNG state and historical binaries not certified.",
            interpretation="Representative execution comparison; not evidence of a causal mechanism.")
    assert cid in read(ROBOTWIN / "manual_review.json")["recommended"]
    case = next(c for c in read(ROBOTWIN / "locked_candidates.json")["candidates"] if c["case_id"] == cid)
    assets = [json.loads(x) for x in (ROBOTWIN / "gallery/asset_manifest.jsonl").read_text().splitlines()]
    assets = [a for a in assets if a["case_id"] == cid]
    records, episodes = {}, {}
    for method in METHODS:
        r = case[method]
        episodes[method] = dict(end=r["action_calls"]-int(not r["success"]), wait=0,
            outcome_step=r["action_calls"], success=r["success"], terminal_frame_present=r["success"])
        for a in assets:
            if a.get("method") != method or not a.get("raw_output") or a["camera"] not in ROBOT_CAMERAS:
                continue
            record = dict(a, source_step=a["frame_index"], display_step=a["action_call_step"],
                source_png=str(ROBOTWIN / "gallery" / a["raw_output"]), original_source=a["source_path"],
                upstream_asset_type="Decoded historical lossy MP4 frame; PNG is not pre-compression raw RGB")
            records[method, a["camera"], a["frame_index"]] = record
    plans = {a["schedule"]: a["action_call_steps"] for a in assets
             if a.get("kind") == "contact_sheet" and a["camera"] == "head_camera"}
    return dict(case_id=cid, benchmark="RoboTwin", title=title, source_root=str(ROBOTWIN), cameras=list(ROBOT_CAMERAS),
        records=records, episodes=episodes, schedules=plans, camera_size=(320, 240), evaluation_seed=case["evaluation_seed"],
        task=case["task"], condition=case["phase"], instruction=case["instruction"], scene_seed=case["scene_seed"],
        provenance="Existing historical MP4 frames; same task/condition/scene seed/instruction; no new rollout.",
        limitation="Initial simulator state not saved. Failed rollout has no post-final-action image.",
        interpretation="Execution illustration only; occluded contact is not a clear correction claim." if case["phase"] == "random"
        else "Representative execution comparison; not an overall success-rate estimate.")


def verify_and_copy(record, output, cache):
    key = (record["case_id"], record["method"], record["camera"], record["source_step"])
    if key in cache:
        return cache[key]
    src = Path(record["source_png"])
    with Image.open(src) as loaded:
        im = loaded.convert("RGB")
    if record["benchmark"] == "LIBERO-Plus":
        with Image.open(record["original_source"]) as native:
            expected = native.convert("RGB").transpose(Image.Transpose.ROTATE_180)
        np.testing.assert_array_equal(np.asarray(im), np.asarray(expected))
    else:
        mosaic = Path(str(src).replace("__" + record["camera"] + "__", "__recorded_mosaic__"))
        with Image.open(mosaic) as native:
            expected = native.convert("RGB").crop(ROBOT_CAMERAS[record["camera"]])
        np.testing.assert_array_equal(np.asarray(im), np.asarray(expected))
    rel = Path("raw_assets") / f"{record['case_id']}__{record['method']}__{record['camera']}__{record['source_step']:06d}.png"
    shutil.copy2(src, output / rel)
    assert src.read_bytes() == (output / rel).read_bytes()
    cache[key] = (im, str(rel))
    return cache[key]


class Canvas:
    """PNG preview + SVG with lossless embedded images and editable text."""
    def __init__(self, width, height):
        self.im = Image.new("RGB", (width, height), "white")
        self.draw = ImageDraw.Draw(self.im)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                    '<rect width="100%" height="100%" fill="white"/>']

    def text(self, x, y, text, size=20, fill="#20242b", bold=False):
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        f = ImageFont.truetype(font_path, size)
        self.draw.text((x, y), text, font=f, fill=fill)
        self.svg.append(f'<text x="{x}" y="{y}" dominant-baseline="text-before-edge" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{fill}">{escape(text)}</text>')

    def rect(self, x, y, width, height, fill):
        self.draw.rectangle((x, y, x+width-1, y+height-1), fill=fill)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}"/>')

    def image(self, x, y, width, height, im):
        self.im.paste(im.resize((width, height), Image.Resampling.LANCZOS), (x, y))
        data = io.BytesIO()
        im.save(data, format="PNG")
        encoded = base64.b64encode(data.getvalue()).decode("ascii")
        self.svg.append(f'<image x="{x}" y="{y}" width="{width}" height="{height}" preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{encoded}"/>')

    def save(self, stem):
        self.im.save(stem.with_suffix(".png"), dpi=(300, 300))
        stem.with_suffix(".svg").write_text("\n".join(self.svg) + "\n</svg>\n")


def compose_case(case, mode, output, cache, manifest):
    panel_w = 340
    panel_h = round(panel_w * case["camera_size"][1] / case["camera_size"][0])
    left, gap, top = 202, 12, 144
    row_h = panel_h + 12
    block_h = 80 + len(case["cameras"]) * row_h
    width = left + 5*panel_w + 4*gap + 22
    height = top + 2*block_h + 104
    canvas = Canvas(width, height)
    canvas.text(22, 14, f"{case['benchmark']} | {case['title']}", 32, bold=True)
    canvas.text(22, 61, f"{case['condition']} | train seed 42 | eval seed {case['evaluation_seed']} | real main + wrist cameras", 22)
    caption = "Each policy at its own 0/25/50/75/100% progress; columns are NOT equal elapsed times." if mode == "relative_progress" else "Same control/action-call index in each column; terminated views are blank, not repeated."
    canvas.text(22, 98, caption, 21, fill="#555d67")
    schedule = case["schedules"][mode]
    for mi, method in enumerate(METHODS):
        base_y = top + mi*block_h
        ep = case["episodes"][method]
        canvas.rect(14, base_y, width-28, 39, "#eaf0f5" if mi == 0 else "#eaf3ef")
        outcome = "Success" if ep["success"] else "Failure"
        canvas.text(24, base_y+5, LABELS[method], 25, bold=True)

        canvas.text(250, base_y+9, f"{outcome} in corresponding evaluator log at step {ep['outcome_step']}", 19)
        for col, step in enumerate(schedule[mi]):
            x = left + col*(panel_w+gap)
            if step is None:
                label = f"Terminated at {ep['outcome_step']}"
            else:
                label = f"Step {step-ep['wait']}"
                if step == ep["end"]:
                    label += " | " + (outcome if ep["terminal_frame_present"] else "Last recorded")
            canvas.text(x+4, base_y+47, label, 19, bold=True)
            column_records = []
            for ci, camera in enumerate(case["cameras"]):
                y = base_y + 80 + ci*row_h
                if col == 0:
                    name, code = CAMERA_LABELS[camera]
                    canvas.text(22, y+panel_h//2-30, name, 21, bold=True)
                    canvas.text(22, y+panel_h//2+3, code, 14, fill="#555d67")
                if step is None:
                    canvas.rect(x, y, panel_w, panel_h, "#f0f1f2")
                    canvas.text(x+45, y+panel_h//2-16, "No further recorded frame", 18, fill="#686d72")
                    continue
                record = dict(case["records"][method, camera, step], benchmark=case["benchmark"])
                column_records.append(record)
                im, rel = verify_and_copy(record, output, cache)
                assert im.size == case["camera_size"]
                canvas.image(x, y, panel_w, panel_h, im)
                manifest.append(dict(record, exported_png=rel, figure=f"figures/{case['case_id']}__{mode}",
                    row_method=method, camera_row=ci, temporal_column=col, timing_mode=mode,
                    crop=None, current_redraw_transform="none; full previously audited display PNG; common proportional scaling only"))
            if step is not None:
                verify_same_step(column_records)
                assert len(column_records) == len(case["cameras"])
    footer = top + 2*block_h + 8
    canvas.text(22, footer, "Same real step across every camera within a method/column. Wrist cameras move with the arm.", 20)
    canvas.text(22, footer+30, case["interpretation"], 19, fill="#555d67")
    if case["benchmark"] == "RoboTwin":
        note = ("Failed rollout: no image after the last action; Last recorded is not the terminal state."
                if any(not ep['success'] for ep in case['episodes'].values())
                else "Success labels are from the corresponding evaluator logs, not inferred from the images.")
        canvas.text(22, footer+58, note, 18, fill="#555d67")
    else:
        canvas.text(22, footer+58, "Existing matched capture reused offline. No new rollout or frame selection in this redraw.", 18, fill="#555d67")
    stem = output / "figures" / f"{case['case_id']}__{mode}"
    canvas.save(stem)
    return dict(case_id=case["case_id"], mode=mode, width=width, height=height,
        png=str(stem.with_suffix(".png").relative_to(output)), svg=str(stem.with_suffix(".svg").relative_to(output)),
        temporal_schedule=schedule, real_camera_rows=case["cameras"], step_unit="policy control step" if case["benchmark"] == "LIBERO-Plus" else "policy action-call count")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ("href", "src") and v)


def build(output, pilot=False):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refuse nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("figures", "raw_assets", "source_records", "code", "cases"):
        (output / name).mkdir()
    cases = [load_case(*args) for args in ([CASES[0], CASES[2]] if pilot else CASES)]
    cache, manifest, figures, cards = {}, [], [], []
    for case in cases:
        print("Redrawing " + case["case_id"], flush=True)
        body = f'<section><h2>{escape(case["benchmark"]+" / "+case["title"])}</h2><p>{escape(case["case_id"])}</p>'
        body += f'<p>{escape(case["provenance"])} {escape(case["limitation"])}</p><p>{escape(case["interpretation"])}</p>'
        case_figures = []
        for mode in ("relative_progress", "control_aligned"):
            info = compose_case(case, mode, output, cache, manifest)
            figures.append(info)
            case_figures.append(info)
            body += f'<h3>{mode}</h3><p><a href="{info["png"]}">Full-size PNG</a> · <a href="{info["svg"]}">Editable-text SVG</a></p><a href="{info["png"]}"><img width="100%" src="{info["png"]}"></a>'
        case_page = Path("cases") / f"{case['case_id']}.html"
        detail = body.replace('href="figures/', 'href="../figures/').replace('src="figures/', 'src="../figures/') + '</section>'
        (output / case_page).write_text('<!doctype html><meta charset="utf-8"><title>Multi-view case</title><style>body{font:17px Arial,sans-serif;max-width:2000px;margin:24px auto;padding:16px}img{height:auto}</style><a href="../index.html">返回全部精选案例</a>' + detail)
        cards.append(f'<section><h2>{escape(case["benchmark"]+" / "+case["title"])}</h2><p>{escape(case["condition"])}</p><a href="{case_page}"><img width="100%" src="{case_figures[0]["png"]}"></a><p><a href="{case_page}">打开两种时间对齐方式、原尺寸 PNG / SVG</a></p></section>')
    write(output / "selected_cases.json", [{k: v for k, v in c.items() if k != "records"} for c in cases])
    write(output / "figure_manifest.json", figures)
    with (output / "asset_manifest.jsonl").open("w") as f:
        for r in manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for benchmark, root in (("libero", LIBERO), ("robotwin", ROBOTWIN)):
        for filename in ("manual_review.json", "review_shortlist.md"):
            shutil.copy2(root / filename, output / "source_records" / f"{benchmark}_{filename}")
    shutil.copy2(__file__, output / "code" / Path(__file__).name)
    shutil.copy2(PROJECT / "tests/test_figure3_multiview_redraw.py", output / "code/test_figure3_multiview_redraw.py")
    body = '<!doctype html><html><head><meta charset="utf-8"><title>Figure 3 main + wrist views</title><style>body{font:17px Arial,sans-serif;max-width:1700px;margin:25px auto;padding:15px;background:#eee;color:#222}section{background:white;padding:15px;margin:25px 0}img{height:auto}a{color:#155a9a}</style></head><body>'
    body += '<h1>Figure 3：主视角 + 真实腕部视角</h1><p>只重画此前推荐的 5 个案例（试排版时为 2 个）。每种方法下相机等宽排列，每列相机严格同一步。没有用主视角放大替代腕部图，也没有重新挑选更有利时间点。</p>'
    body += '<p>LIBERO：agentview + robot0_eye_in_hand。RoboTwin：head_camera + left_camera + right_camera。PNG 为预览/成图，SVG 含原分辨率无损 PNG 与可编辑文字。</p>'
    body += '<p>上下方法在 relative_progress 版不是相同耗时；另附同控制步版。random 锤击仍只是执行展示备选，不因增加腕部画面就自动升级为显著纠错证据。</p>'
    body += '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px">'+''.join(cards) + '</div></body></html>'
    (output / "index.html").write_text(body)
    link_count = 0
    for page in output.rglob("*.html"):
        parser = Links()
        parser.feed(page.read_text())
        for link in parser.links:
            uri = urlsplit(link)
            assert not uri.scheme and (page.parent / unquote(uri.path)).is_file()
            link_count += 1
    for path in (output / "figures").glob("*.png"):
        with Image.open(path) as im:
            im.verify()
    write(output / "validation_report.json", dict(cases=len(cases), png_figures=len(figures), svg_figures=len(figures),
        unique_source_camera_frames=len(cache), manifest_rows=len(manifest), original_frame_choices_preserved=True,
        same_step_all_cameras_per_column=True, crop_used=False, ROI_used_as_wrist=False,
        exact_source_png_copy=True, libero_rotation_verified=True, robotwin_camera_mosaic_crop_verified=True,
        links_checked=link_count, broken_links=0, new_inference=0, new_training=0, new_rollouts=0, gpu_jobs=0,
        visual_review="pending", pilot=pilot))
    print(json.dumps(dict(output=str(output), cases=len(cases), figures=len(figures), raw_frames=len(cache))), flush=True)


def package(source, zip_path):
    source, zip_path = Path(source).resolve(), Path(zip_path).resolve()
    review = read(source / "manual_review.json")
    expected = {c["case_id"] for c in read(source / "selected_cases.json")}
    assert set(review["relative_progress_figures_opened"]) == expected
    v = read(source / "validation_report.json")
    v["visual_review"] = review
    rows = [json.loads(x) for x in (source / "asset_manifest.jsonl").read_text().splitlines()]
    embedded_count = 0
    for path in (source / "figures").glob("*.svg"):
        images = ET.parse(path).findall(".//{http://www.w3.org/2000/svg}image")
        rr = [r for r in rows if Path(r["figure"]).name == path.stem]
        assert len(images) == len(rr)
        for node, row in zip(images, rr):
            data = base64.b64decode(node.attrib["href"].split(",", 1)[1])
            with Image.open(io.BytesIO(data)) as im, Image.open(source / row["exported_png"]) as raw:
                np.testing.assert_array_equal(np.asarray(im), np.asarray(raw))
            embedded_count += 1
    v["svg_embedded_frames_pixel_checked"] = embedded_count
    v["svg_contains_real_camera_frames_not_generated_images"] = True
    write(source / "validation_report.json", v)
    shutil.copy2(__file__, source / "code" / Path(__file__).name)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "x") as z:
        for p in sorted(source.rglob("*")):
            if p.is_file():
                z.write(p, f"figure3_multiview/{p.relative_to(source)}", compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        count = len(z.infolist())
    print(json.dumps(dict(zip=str(zip_path), bytes=zip_path.stat().st_size, files=count, crc_pass=True)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--package", type=Path, help="Package an already built and manually reviewed output")
    a = p.parse_args()
    if a.package:
        package(a.output, a.package)
    else:
        build(a.output, a.pilot)


if __name__ == "__main__":
    main()
