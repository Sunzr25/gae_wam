"""Export existing real observations as unmodified PNGs; CPU only, no inference."""
import argparse
import html
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


PROFILES = {
    'basketball': '篮球入筐',
    'fold_towel': '叠毛巾',
    'penholder': '收纳笔',
    'pack_gift': '礼物装盒',
}
CAMERAS = {
    'cam_high': ('head', '头部相机'),
    'cam_left_wrist': ('left', '左腕相机'),
    'cam_right_wrist': ('right', '右腕相机'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    source = repo / 'artifacts/deployment/astribot_imagewam_20260911'
    runs = repo.parent / 'runs/astribot-four-single-30k-20260910-r1'
    archive = args.output.with_suffix('.zip')
    if args.output.exists() or archive.exists():
        raise FileExistsError('Use a fresh output directory and zip filename')
    args.output.mkdir(parents=True)
    records, sections = [], []
    for profile, title in PROFILES.items():
        observation = source / f'{profile}_observation.npz'
        manifest = runs / f'{profile}-imagewam-s30000-seed42-r2/assets/validation.json'
        with np.load(observation, allow_pickle=False) as data:
            root = Path(str(data['source_root']))
            episode, frame = int(data['source_episode']), int(data['source_frame'])
            matches = [r for r in json.loads(manifest.read_text())
                       if Path(r['root']) == root and r['episode_index'] == episode]
            assert len(matches) == 1
            row = matches[0]
            assert 0 <= frame < row['frames']
            assert str(data['prompt']) == row['task']
            images = []
            for camera, (view, label) in CAMERAS.items():
                rgb = data[camera]
                assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3
                video = root / f'videos/chunk-{episode//1000:03d}/images_dict.{view}.rgb/episode_{episode:06d}.mp4'
                assert video.is_file(), video
                name = f'{profile}_{view}_ep{episode:06d}_f{frame:06d}.png'
                target = args.output / name
                Image.fromarray(rgb).save(target)
                with Image.open(target) as saved:
                    assert np.array_equal(np.asarray(saved), rgb)
                records.append(dict(profile=profile, task=title, instruction=row['task'],
                                    split='validation', camera=camera, raw_camera=f'images_dict.{view}.rgb',
                                    source_observation=str(observation), source_video=str(video),
                                    original_root=row['original_root'], staged_root=str(root),
                                    episode_index=episode, frame_index=frame, frame_index_base=0,
                                    episode_frames=row['frames'], shape=list(rgb.shape), output=name,
                                    image_type='recorded_demonstration_observation',
                                    model_inference=False, success_label=None,
                                    processing='Lossless PNG export of stored uint8 RGB; no pixel edits'))
                images.append(f'<figure><a href="{name}"><img src="{name}" alt="{title} {label}"></a>'
                              f'<figcaption>{label} · {camera} · {rgb.shape[1]}×{rgb.shape[0]}</figcaption></figure>')
            sections.append(f'<section><h2>{title} / {profile}</h2>'
                            f'<p>原始采集示范 · validation · episode {episode} · frame {frame}（从0计数）</p>'
                            f'<p>{html.escape(row["task"])}</p><div class="views">{"".join(images)}</div>'
                            f'<details><summary>数据来源</summary><pre>{html.escape(str(root))}\n'
                            f'原始目录：{html.escape(row["original_root"])}</pre></details></section>')
    (args.output / 'source_manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    (args.output / 'index.html').write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>星尘四任务真实场景</title>'
        '<style>body{font:16px sans-serif;max-width:1500px;margin:24px auto;padding:0 16px;'
        'background:#202328;color:#f4f4f4}section{margin:28px 0;padding:18px;background:#30343b}'
        '.views{display:grid;grid-template-columns:2fr 1fr 1fr;gap:12px;align-items:start}'
        'figure{margin:0}img{width:100%;height:auto}figcaption{padding-top:8px}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:850px){.views{grid-template-columns:1fr}}</style>'
        '<h1>星尘四任务：真实采集场景</h1>'
        '<p>真实示范观测，不是模型预测或执行结果；点击查看无标注原图。每任务三相机对应同一记录帧号。'
        '没有调色、裁剪、生成式修改或新增推理；同帧号不代表已验证硬件同步。</p>'
        + ''.join(sections) + '</html>')
    (args.output / 'README.md').write_text(
        '# 星尘四任务真实场景图\n\n打开 index.html 浏览；12张PNG保持保存观测的原生分辨率与像素。\n\n'
        '这些是已有真实示范数据，不是ImageWAM/EffectWAM执行结果，不附加任务成功标签。\n'
        '每任务使用已有部署预热样本，即固定验证清单第一条轨迹约1/4位置；不按模型结果筛选。\n'
        'source_manifest.json记录原视频、原始与暂存root、episode及从0计数的frame。\n'
        '三路相同frame index沿用数据记录，不宣称硬件曝光完全同步。\n')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(args.output.iterdir()):
            bundle.write(p, arcname=f'{args.output.name}/{p.name}')
    print(json.dumps(dict(output=str(args.output), archive=str(archive), images=len(records),
                          native_pixels_preserved=True, model_inference=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
