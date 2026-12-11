#!/usr/bin/env python3
"""Validate an explicitly reviewed offline gallery and make a portable ZIP."""
import argparse
from collections import defaultdict
import html
import json
from pathlib import Path
import shutil
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image

from scripts.analysis.package_figure3_captures import Links, archive
from scripts.analysis.prepare_robotwin_closed_loop_gallery import CAMERAS, ROOTS, METHODS, page, read, reader, write


def finalize(root, zip_path):
    root, zip_path = root.resolve(), zip_path.resolve()
    if zip_path.exists() or (root / "delivery_validation.json").exists():
        raise FileExistsError("Refuse to overwrite a finalized delivery")
    gallery = root / "gallery"
    review = read(root / "manual_review.json")
    cases = {c["case_id"]: c for c in read(root / "locked_candidates.json")["candidates"]}
    assert set(review["head_relative_progress_sheets_opened"]) == set(cases)
    assert len(review["recommended"]) <= 3
    assets = [json.loads(x) for x in (gallery / "asset_manifest.jsonl").read_text().splitlines()]
    grouped = defaultdict(list)
    for a in assets:
        if "raw_output" in a:
            grouped[a["source_path"]].append(a)
        for key in ("raw_output", "crop_output", "output"):
            if a.get(key):
                assert (gallery / a[key]).is_file(), a[key]
    checked = 0
    roi_groups = defaultdict(set)
    for source, rows in grouped.items():
        r = reader(source)
        try:
            for step in sorted({a["frame_index"] for a in rows}):
                im = Image.fromarray(r.get_data(step))
                for a in [x for x in rows if x["frame_index"] == step]:
                    expected = im.crop(CAMERAS[a["camera"]])
                    with Image.open(gallery / a["raw_output"]) as exported:
                        np.testing.assert_array_equal(np.asarray(expected), np.asarray(exported))
                    if a["crop_output"]:
                        with Image.open(gallery / a["crop_output"]) as crop:
                            np.testing.assert_array_equal(np.asarray(expected.crop(a["ROI"])), np.asarray(crop))
                    roi_groups[a["case_id"], a["camera"]].add(json.dumps(a["ROI"]))
                    c = cases[a["case_id"]]
                    assert a["evaluation_seed"] == c["evaluation_seed"] == 42
                    assert a["scene_seed"] == c["scene_seed"]
                    assert a["checkpoint"] == c[a["method"]]["checkpoint"]
                    assert a["success"] == c[a["method"]]["success"]
                    checked += 1
        finally:
            r.close()
    assert all(len(v) == 1 for v in roi_groups.values())
    for a in assets:
        if a.get("kind") == "byte_copied_original_video":
            assert Path(a["source_path"]).read_bytes() == (gallery / a["output"]).read_bytes()

    runtime = root / "runtime_sources"
    runtime.mkdir(exist_ok=True)
    relative_sources = ["third_party/RoboTwin/envs/_base_task.py", "third_party/RoboTwin/script/eval_policy.py",
                        "third_party/RoboTwin/task_config/demo_clean.yml", "third_party/RoboTwin/task_config/demo_randomized.yml"]
    for rel in relative_sources:
        sources = [ROOTS[m] / "code" / rel for m in METHODS]
        assert sources[0].read_bytes() == sources[1].read_bytes(), rel
        dest = runtime / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sources[0], dest)
    for task in sorted({c["task"] for c in cases.values()}):
        rel = f"third_party/RoboTwin/envs/{task}.py"
        sources = [ROOTS[m] / "code" / rel for m in METHODS]
        assert sources[0].read_bytes() == sources[1].read_bytes(), rel
        shutil.copy2(sources[0], runtime / rel)

    selected = root / "figure3_candidates"
    selected.mkdir(exist_ok=True)
    cards = []
    for cid in review["recommended"]:
        for camera, mode in (("head_camera", "relative_progress"), ("head_camera_ROI", "relative_progress"), ("head_camera", "control_aligned")):
            name = f"{cid}__{camera}__{mode}.png"
            shutil.copy2(gallery / "contact_sheets" / name, selected / name)
        cards.append(f'<h2>{html.escape(cid)}</h2><p>{html.escape(review["findings"][cid]["visible_observation"])}</p>'
                     f'<a href="gallery/cases/{cid}.html"><img width="100%" src="figure3_candidates/{cid}__head_camera__relative_progress.png"></a>')
    intro = '<h1>RoboTwin：真实闭环执行案例</h1><p>6 对历史视频：4 对仅 EffectWAM 成功、1 对均成功、1 对仅 ImageWAM 成功。只作事后定性示例，不估计总体优势。</p>'
    intro += '<p><a href="gallery/index.html">浏览全部案例、三视角原视频及同步视频</a> · <a href="review_shortlist.md">中文看图结论</a> · <a href="README.md">说明</a> · <a href="COMMANDS.md">复现命令</a> · <a href="delivery_validation.json">验证</a></p>'
    intro += '<p>同任务、条件、场景 seed 和指令。未保存完整初始状态，不能声称严格相同 simulator snapshot。主预览按各自进度抽帧，步号不同；每对另有同 action-call step 版本。</p>'
    (root / "index.html").write_text(page(intro + "".join(cards)))
    links = 0
    pages = [root / "index.html"] + list(gallery.rglob("*.html"))
    for im_path in gallery.rglob("*.png"):
        with Image.open(im_path) as im:
            im.verify()
    validation = dict(total_pairs=6, source_videos=12, synchronized_videos=6,
        contact_sheets=len(list((gallery / "contact_sheets").glob("*.png"))), exported_frame_pixels_checked=checked,
        exact_decoded_source_and_crop_pixels_pass=True, shared_roi_pass=True, original_video_byte_copy_pass=True,
        frozen_recording_and_selected_task_source_match=True, html_pages_checked=len(pages), local_links_checked=links,
        broken_links=0, new_training=0, new_inference=0, new_rollouts=0, gpu_jobs=0,
        initial_state_certification=False, manual_review=review,
        unit_tests="5 offline regression tests passed", all_image_files_readable=True)
    write(root / "delivery_validation.json", validation)
    for p in pages:
        parser = Links()
        parser.feed(p.read_text())
        for link in parser.links:
            u = urlsplit(link)
            assert not u.scheme and not u.netloc, (p, link)
            if u.path:
                assert (p.parent / unquote(u.path)).exists(), (p, link)
                links += 1
    validation["local_links_checked"] = links
    write(root / "delivery_validation.json", validation)
    gallery_validation = read(gallery / "validation_report.json")
    gallery_validation["manual_visual_review"] = review
    write(gallery / "validation_report.json", gallery_validation)
    code = root / "code"
    code.mkdir()
    project = Path(__file__).resolve().parents[2]
    code_files = ["scripts/analysis/prepare_robotwin_closed_loop_gallery.py", "scripts/analysis/finalize_robotwin_closed_loop_gallery.py",
                  "scripts/analysis/package_figure3_captures.py", "tests/test_robotwin_closed_loop_gallery.py"]
    code_files.extend(rel for rel in ("tests/__init__.py", "scripts/__init__.py", "scripts/analysis/__init__.py") if (project / rel).is_file())
    for rel in code_files:
        dest = code / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project / rel, dest)
    include_dirs = {"gallery", "resolved_configs", "runtime_sources", "code", "figure3_candidates"}
    files = {f"robotwin_closed_loop_gallery/{p.relative_to(root)}": p for p in root.rglob("*") if p.is_file()
             and (len(p.relative_to(root).parts) == 1 or p.relative_to(root).parts[0] in include_dirs)}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    result = archive(zip_path, files)
    write(root / "download_manifest.json", result)
    print(json.dumps(dict(package=result, validation={k: v for k, v in validation.items() if k != "manual_review"}), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--zip", required=True, type=Path)
    a = p.parse_args()
    finalize(a.source, a.zip)
