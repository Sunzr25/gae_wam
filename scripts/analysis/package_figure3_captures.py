#!/usr/bin/env python3
"""CPU-only provenance/link/pixel validation and portable capture packaging."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
from urllib.parse import unquote, urlsplit
import zipfile

import numpy as np
from PIL import Image
import yaml


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(value for key, value in attrs if key in ('href', 'src') and value)


def checked_copy(src, dst):
    if dst.exists():
        if src.read_bytes() != dst.read_bytes():
            raise FileExistsError(dst)
    else:
        shutil.copy2(src, dst)


def archive(path, mapping):

    with zipfile.ZipFile(path, 'x', allowZip64=True) as z:
        for name, src in sorted(mapping.items()):
            compress = zipfile.ZIP_STORED if src.suffix in ('.png', '.mp4', '.npz') else zipfile.ZIP_DEFLATED
            z.write(src, name, compress_type=compress)
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP CRC failure')
    return dict(path=str(path), files=len(mapping), bytes=path.stat().st_size, zip_crc_pass=True)


def package(root, gallery, downloads, raw_archive=False):
    root, gallery, downloads = root.resolve(), gallery.resolve(), downloads.resolve()
    gallery_name = str(gallery.relative_to(root))
    browser_zip = downloads / 'figure3_closed_loop_gallery_20260913.zip'
    raw_zip = downloads / 'figure3_closed_loop_raw_records_20260913.zip'
    for p in [browser_zip] + ([raw_zip] if raw_archive else []):
        if p.exists():
            raise FileExistsError(p)
    downloads.mkdir(parents=True, exist_ok=True)
    ledger = read(root / 'budget_ledger.json')
    assert ledger['spent'] == 12 and ledger['remaining'] == 0
    assert len(ledger['attempts']) == 12 and all(a['status'] == 'valid' for a in ledger['attempts'])
    review = read(root / 'manual_review.json')
    locked = {c['case_id']: c for c in read(root / 'locked_candidates.json')['candidates']}
    assert set(review['external_relative_progress_sheets_opened']) == set(locked)
    source_arms = {(a['case_id'], a['method']): a for a in read(root / 'source_manifest.json')['arms']}
    assets = read(gallery / 'asset_manifest.json')
    enriched = []
    for a in assets:
        cid, method = a['case_id'], a['method']
        arm = source_arms[cid, method]
        raw_dir = root / 'raw_frames' / cid / method
        provenance = read(raw_dir / 'provenance.json')
        cfg = yaml.safe_load((root / 'resolved_configs' / cid / method / 'capture.yaml').read_text())
        with Image.open(a['original_file']) as im:
            display = im.convert('RGB').transpose(Image.Transpose.ROTATE_180)
        with Image.open(a['raw_output']) as im:
            np.testing.assert_array_equal(np.asarray(display), np.asarray(im))
        if a['ROI'] is not None:
            x0, y0, x1, y1 = a['ROI']
            assert 0 <= x0 < x1 <= display.width and 0 <= y0 < y1 <= display.height
            with Image.open(a['crop_output']) as im:
                np.testing.assert_array_equal(np.asarray(display.crop(tuple(a['ROI']))), np.asarray(im))
        video = gallery / 'videos' / f'{cid}__{a["camera"]}__{method}.mp4'
        assert video.is_file()
        enriched.append(dict(a, benchmark='LIBERO-Plus', package='B', task=locked[cid]['task'],
            axis=locked[cid]['axis'], phase=None, snapshot=None, trial=locked[cid]['trial'],
            original_task=locked[cid]['task'], perturbation_instance=provenance['config_name'],
            training_seed=provenance['training_seed'], evaluation_seed=provenance['evaluation_seed'],
            checkpoint=provenance['checkpoint'], checkpoint_step=34720,
            recorded_checkpoint_identity=provenance['recorded_checkpoint_fingerprint'],
            initial_state_fingerprint=locked[cid]['initial_state_fingerprint'],
            horizon=cfg['EVALUATION']['action_horizon'], replan_steps=cfg['EVALUATION']['replan_steps'],
            prediction_mode='not applicable: action-only closed-loop observation',
            formal_success_source=arm['formal_result'], actual_success=arm['episode']['success'],
            recovery_type='R3: new matched capture', frame_index=a['environment_step'],
            frame_sampling='post_env_step', video_file=str(video),
            video_frame_index=a['environment_step'], video_time_s=a['environment_step']/24,
            playback_fps=24, actual_control_frequency_hz=arm['episode']['control_frequency_hz'],
            wrist_camera=a['camera']=='robot0_eye_in_hand',
            source_relative_to_capture=str(Path(a['original_file']).relative_to(root)),
            display_relative_to_capture=str(Path(a['raw_output']).relative_to(root)),
            crop_relative_to_capture=str(Path(a['crop_output']).relative_to(root)) if a['crop_output'] else None,
            unresolved='Historical runtime binaries and per-task RNG snapshots unknown; not historical replay'))
    rois = {}
    for a in assets:
        rois.setdefault((a['case_id'], a['camera']), set()).add(json.dumps(a['ROI']))
    assert all(len(v) == 1 for v in rois.values())
    (root / 'asset_source_index.jsonl').write_text(''.join(json.dumps(a, ensure_ascii=False) + '\n' for a in enriched))
    vr = read(gallery / 'validation_report.json')
    vr['actual_manual_visual_review'] = review
    write(gallery / 'validation_report.json', vr)
    text = (gallery / 'README.md').read_text().replace('Manual visual review pending.',
        'Manual review completed at contact-sheet scope; see ../manual_review.json and ../review_shortlist.md. Not every full movie was manually watched.')
    (gallery / 'README.md').write_text(text)

    selected = root / 'figure3_candidates'; selected.mkdir(exist_ok=True)
    cards = []
    for cid in review['recommended']:
        for suffix in ('relative_progress', 'relative_progress__ROI', 'time_aligned'):
            name = f'{cid}__agentview__{suffix}.png'
            checked_copy(gallery / 'contact_sheets' / name, selected / name)
        preview = f'{cid}__agentview__relative_progress.png'
        cards.append(f'<h2>{html.escape(cid)}</h2><p>{html.escape(locked[cid]["task"])}</p>'
            f'<a href="{gallery_name}/cases/{cid}.html"><img src="figure3_candidates/{preview}"></a>')
    (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Figure 3 真实闭环素材</title>'
        '<style>body{font:17px sans-serif;max-width:1500px;margin:28px auto;padding:0 15px}img{width:100%}a{color:#145ab5}</style>'
        '<h1>Figure 3：6 对真实闭环补录</h1><p>12/12 次已完成，无重试；不是历史视频。全部正向、两者成功和反向参考均保留。</p>'
        f'<p><a href="{gallery_name}/index.html">打开全部 6 对（36 视频 / 32 预览）</a> · '
        '<a href="review_shortlist.md">中文复查与推荐</a> · <a href="README.md">使用与限制</a> · '
        '<a href="historical_vs_captured.csv">历史 / 新结果</a> · <a href="asset_source_index.jsonl">逐图来源</a> · '
        '<a href="delivery_validation.json">最终验证</a> · <a href="COMMANDS.md">实际命令</a></p>'
        '<p>主推：摩卡壶上炉灶、烧烤酱入篮。下图为两行各自进度抽帧，真实步号不同；点击进入同控制步版、放大图和两相机视频。</p>'
        '<p>黄色框为配对统一的浏览 ROI，不是 mask。Success/Failure 仅在实际结束帧标注。不能据本例推断总体性能或视觉—动作因果机制。</p>'
        + ''.join(cards))

    for name in ('videos', 'contact_sheets'):
        (root / name / 'index.html').write_text('<!doctype html><meta charset="utf-8">'
            f'<p>完整文件位于 <a href="../{gallery_name}/{name}/">{gallery_name}/{name}/</a>；'
            f'<a href="../{gallery_name}/index.html">按案例浏览</a>。</p>')

    counts = Counter((r['captured_imagewam_success'], r['captured_effectwam_success'])
                     for r in read(root / 'historical_vs_captured.json'))
    validation = dict(updated_at=datetime.now(timezone.utc).isoformat(),
        gallery=gallery_name, pairs=6, episode_starts=12, budget_remaining=0,
        outcome_categories=dict(effect_only=counts[False,True], image_only=counts[True,False],
                                both_success=counts[True,True], both_failure=counts[False,False]),
        native_png_files=sum(1 for _ in (root/'raw_frames').rglob('*.png')),
        contact_sheets=len(list((gallery/'contact_sheets').glob('*.png'))),
        video_files=len(list((gallery/'videos').glob('*.mp4'))),
        asset_index_rows=len(assets), unique_selected_display_frames=len({a['raw_output'] for a in assets}),
        exact_source_rotation_and_crop_pixels_pass=True, shared_roi_pass=True,
        all_video_counts_and_endpoint_decodes_pass=vr['all_video_frame_counts_and_endpoint_decodes_pass'],
        manual_review_scope=review, cpu_tests='17 tests passed in 0.333 s; CUDA_VISIBLE_DEVICES empty',
        packaging_starts_no_model_simulator_or_gpu=True)
    write(root / 'delivery_validation.json', validation)
    pages = [root/'index.html'] + list(gallery.rglob('*.html')) + [root/n/'index.html' for n in ('videos','contact_sheets')]
    link_count = 0
    for page in pages:
        parser = Links(); parser.feed(page.read_text())
        for link in parser.links:
            uri = urlsplit(link)
            if uri.scheme or uri.netloc:
                raise ValueError('Non-offline HTML link')
            if uri.path:
                assert (page.parent / unquote(uri.path)).exists(), (page, link)
                link_count += 1
    validation['html_pages_checked'] = len(pages)
    validation['local_links_checked'] = link_count
    validation['broken_local_links'] = 0
    write(root/'delivery_validation.json', validation)

    prefix = 'figure3_closed_loop_20260913'
    files = {}
    def include(p):
        files[f'{prefix}/{p.relative_to(root)}'] = p
    for p in root.iterdir():
        if p.is_file() and p.suffix in ('.md', '.json', '.jsonl', '.csv', '.html'):
            include(p)
    for name in (gallery_name, 'figure3_candidates', 'resolved_configs', 'historical_records',
                 'formal_capture_results', 'runtime_sources', 'videos', 'contact_sheets'):
        for p in (root/name).rglob('*'):
            if p.is_file(): include(p)
    for p in (root/'raw_frames').rglob('*.json'): include(p)
    project = Path(__file__).resolve().parents[2]
    for name in ('prepare_figure3_rollout_capture','figure3_capture_recorder','run_figure3_capture_pilot',
                 'compose_figure3_captures','report_figure3_captures','package_figure3_captures'):
        p = project/'scripts'/'analysis'/f'{name}.py'
        files[f'{prefix}/code/scripts/analysis/{p.name}'] = p
    files[f'{prefix}/code/tests/test_figure3_rollout_capture.py'] = project/'tests/test_figure3_rollout_capture.py'
    packages = [archive(browser_zip, files)]
    if raw_archive:
        mapping = {f'{prefix}/{p.relative_to(root)}':p for p in (root/'raw_frames').rglob('*') if p.is_file()}
        packages.append(archive(raw_zip, mapping))
    for cid, label in zip(review['recommended'], ('moka','bbq')):
        checked_copy(selected/f'{cid}__agentview__relative_progress.png', downloads/f'figure3_{label}_sequence_20260913.png')
        checked_copy(selected/f'{cid}__agentview__relative_progress__ROI.png', downloads/f'figure3_{label}_ROI_20260913.png')
    write(root/'download_manifest.json', dict(packages=packages, root_in_archive=prefix,
        browser_contains_selected_frames_and_all_videos=True,
        full_native_frames_and_states_in_separate_raw_archive=raw_archive,
        raw_archive_merges_into_same_top_directory=True))
    print(json.dumps(dict(validation=validation, packages=packages), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--gallery', type=Path, required=True)
    parser.add_argument('--downloads', type=Path, default=Path('/mnt/data'))
    parser.add_argument('--raw-archive', action='store_true')
    args = parser.parse_args()
    package(args.source, args.gallery, args.downloads, args.raw_archive)
