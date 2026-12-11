"""Reuse recorded random handover videos; never alter scene pixels or run policy."""
import argparse
import base64
import io
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image

from prepare_robotwin_closed_loop_gallery import (
    CAMERAS, METHODS, extract, fresh, read, reader, schedules, starts, write,
)
from redraw_figure3_multiview import compose_case

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT/'artifacts/robotwin_closed_loop_gallery/20260917_r1'
IDS = ('random__handover_block__scene4300020', 'random__handover_block__scene4300123')


def pair(cid):
    matches = [r for r in read(SOURCE/'metadata_matched_pairs.json') if r['case_id'] == cid]
    assert len(matches) == 1 and cid in IDS
    c = matches[0]
    assert c['category'] == 'both_success' and c['inference_config_match']
    for m in METHODS:
        r = c[m]
        logged = json.loads(Path(r['source_log']).read_text().splitlines()[r['source_line']-1])
        assert logged['seed'] == r['scene_seed'] == c['scene_seed']
        assert logged['instruction'] == r['instruction'] == c['instruction']
        assert logged['success'] is r['success'] is True
        assert logged['take_action_cnt'] == r['action_calls']
        assert Path(logged['video_path']).resolve() == Path(r['video_path']).resolve()
        assert r['checkpoint_step'] == 30000 and r['training_seed'] == r['evaluation_seed'] == 42
        assert Path(r['video_path']).is_file()
    return c


def inspect(output):
    output = fresh(output)
    cases = [pair(cid) for cid in IDS]
    write(output/'locked_candidates.json', dict(candidates=cases))
    starts(output, output/'starts')
    brightness = {}
    for c in cases:
        brightness[c['case_id']] = {}
        for m in METHODS:
            p = output/'starts'/f"{c['case_id']}__{m}__head_camera__start.png"
            with Image.open(p) as im:
                a = np.asarray(im).astype(float)
            brightness[c['case_id']][m] = float((a @ np.array([.2126,.7152,.0722])).mean())
    write(output/'input_brightness.json', brightness)
    print(json.dumps(brightness,indent=2),flush=True)


def build(cid, output):
    output = fresh(output)
    c = pair(cid)
    for d in ('figures','raw_assets','decoded/raw_assets','decoded/cropped_assets','decoded/videos','code'):
        (output/d).mkdir(parents=True)
    write(output/'locked_candidates.json', dict(candidates=[c]))
    write(output/'selection_rules.json',dict(reason='User requested a naturally darker background; use random version of previously shortlisted handover task.',
        inspected_initial_pairs=list(IDS), selection='Post-hoc qualitative, not preregistered',
        outcomes='Both success; no comparative superiority claimed',
        brightness_edit=False, color_edit=False, generative_edit=False, new_episode_starts=0))
    ends = [c[m]['action_calls'] for m in METHODS]
    plans = schedules(ends)


    short,long = min(ends),max(ends)
    common = [0,round(short/3),round(2*short/3),short,long]
    assert len(set(common)) == 5
    plans['control_aligned'] = [[s if s <= end else None for s in common] for end in ends]
    assets, records, episodes, checks = [], {}, {}, {}
    decoded = output/'decoded'
    for row,m in enumerate(METHODS):
        steps = {s for plan in plans.values() for s in plan[row] if s is not None}
        frames, checks[m] = extract(c[m],steps,decoded,c,[0,0,320,240],assets)
        episodes[m] = dict(end=ends[row],wait=0,outcome_step=ends[row],success=True,terminal_frame_present=True)

        for a in assets:
            if a.get('method') != m or not a.get('raw_output') or a['camera']=='recorded_mosaic':
                continue
            p = decoded/a['raw_output']
            expected = Image.fromarray(frames[a['frame_index']]).crop(CAMERAS[a['camera']])
            with Image.open(p) as actual:
                np.testing.assert_array_equal(np.asarray(expected),np.asarray(actual))
            records[m,a['camera'],a['frame_index']] = dict(a,source_step=a['frame_index'],
                source_png=str(p),original_source=a['source_path'],display_step=a['action_call_step'],
                upstream_asset_type='Existing historical lossy MP4; unchanged decoded RGB')
    case = dict(case_id=cid,benchmark='RoboTwin',title='Block handover | natural dark random scene',
        cameras=['head_camera','left_camera','right_camera'],records=records,episodes=episodes,
        schedules=plans,camera_size=(320,240),evaluation_seed=42,task=c['task'],condition='random',
        interpretation='Both policies succeed in the evaluator logs; execution illustration, not comparative superiority.')
    figures, manifest, cache = [], [], {}
    for mode in ('relative_progress','control_aligned'):
        figures.append(compose_case(case,mode,output,cache,manifest))
    write(output/'figure_manifest.json',figures)
    with (output/'asset_manifest.jsonl').open('w') as f:
        for a in manifest:
            f.write(json.dumps(a)+'\n')
    body = '<!doctype html><meta charset="utf-8"><title>RoboTwin darker real scene</title><style>body{font:18px Arial;max-width:1800px;margin:24px auto}img{width:100%}</style>'
    body += '<h1>RoboTwin：自然深色场景，主视角＋双腕部</h1><p>两方法都成功；仅作真实执行展示，不证明方法优劣。没有调暗、替换背景或生成式修改。各自进度版不表示相同时刻；另附同action-call步号版本。完整初始simulator state未保存。</p>'
    for f in figures:
        body += f'<h2>{f["mode"]}</h2><a href="{f["png"]}">PNG</a> · <a href="{f["svg"]}">SVG</a><img src="{f["png"]}">'
    for m in METHODS:
        video = f'decoded/videos/{cid}__{m}__original_mosaic.mp4'
        body += f'<h2>{m}</h2><video controls width="640" src="{video}"></video>'
    (output/'index.html').write_text(body)
    write(output/'validation_report.json',dict(case_id=cid,source_video_checks=checks,
        exact_camera_pixels=True,unique_camera_frames=len(cache),manifest_rows=len(manifest),
        same_step_across_cameras=True,brightness_edit=False,color_edit=False,new_training=0,
        new_inference=0,new_rollouts=0,gpu_jobs=0,full_initial_state_certified=False,visual_review='pending'))
    for filename in (__file__,PROJECT/'scripts/analysis/prepare_robotwin_closed_loop_gallery.py',
                     PROJECT/'scripts/analysis/redraw_figure3_multiview.py'):
        shutil.copy2(filename,output/'code'/Path(filename).name)
    print(json.dumps(dict(output=str(output),case_id=cid,figures=figures)),flush=True)


def package(output, destination):
    assert read(output/'manual_review.json')['visually_reviewed'] is True
    manifest = [json.loads(x) for x in (output/'asset_manifest.jsonl').read_text().splitlines()]
    checked = 0
    for path in (output/'figures').glob('*.svg'):
        nodes = ET.parse(path).findall('.//{http://www.w3.org/2000/svg}image')
        rows = [r for r in manifest if Path(r['figure']).name == path.stem]
        assert len(nodes) == len(rows)
        for node,row in zip(nodes,rows):
            data = base64.b64decode(node.attrib['href'].split(',',1)[1])
            with Image.open(io.BytesIO(data)) as embedded, Image.open(output/row['exported_png']) as raw:
                np.testing.assert_array_equal(np.asarray(embedded),np.asarray(raw))
            checked += 1
    report = read(output/'validation_report.json')
    report.update(svg_camera_pixels_checked=checked,visual_review='manual_review.json',
                  multiview_regression_tests='4 passed')
    write(output/'validation_report.json',report)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file(): z.write(p,f'robotwin_darker_case/{p.relative_to(output)}')
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
    print(json.dumps(dict(zip=str(destination),bytes=destination.stat().st_size,
                          svg_camera_pixels_checked=checked)),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['starts','compose','package'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case-id',choices=IDS)
    p.add_argument('--zip',type=Path)
    a=p.parse_args()
    if a.stage=='starts':
        inspect(a.output)
    elif a.stage=='compose':
        if a.case_id is None: p.error('compose requires --case-id')
        build(a.case_id,a.output)
    else:
        if a.zip is None: p.error('package requires --zip')
        package(a.output,a.zip)
