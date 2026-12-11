"""Export a few recorded lumo1 microwave frames on CPU; no model/simulator."""
import argparse
import html
import json
from pathlib import Path
import zipfile

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq


SOURCE = Path('/data/user/lumo1-sft/microwave')
BATCHES = (
    '20251021_microwave_food_s1_10',
    '20251028_Microwave_Food_s1_30',
    '20251106_Microwave_Food_S1_42',
)
CAMERAS = {'head': '头部相机', 'left': '左腕相机', 'right': '右腕相机'}


def main(output):
    archive = output.with_suffix('.zip')
    if output.exists() or archive.exists():
        raise FileExistsError('Use a new output directory/archive; source files are read-only')
    output.mkdir(parents=True)
    records, sections = [], []
    for batch in BATCHES:
        root = SOURCE / batch
        info = json.loads((root / 'meta/info.json').read_text())
        with (root / 'meta/episodes.jsonl').open() as f:
            episode = next(json.loads(line) for line in f if json.loads(line)['episode_index'] == 0)
        parquet = root / 'data/chunk-000/episode_000000.parquet'
        table = pq.read_table(parquet, columns=['frame_index', 'episode_index', 'timestamp'])
        assert table.num_rows == episode['length']
        indices = (0, table.num_rows // 2)
        by_frame = {i: {} for i in indices}
        for camera, label in CAMERAS.items():
            feature = f'images_dict.{camera}.rgb'
            video = root / f'videos/chunk-000/{feature}/episode_000000.mp4'
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                stream.thread_count = 1
                for index, frame in enumerate(container.decode(stream)):
                    if index not in by_frame:
                        continue
                    row = table.slice(index, 1).to_pylist()[0]
                    assert row['frame_index'] == index and row['episode_index'] == 0
                    rgb = frame.to_ndarray(format='rgb24')
                    expected = info['features'][feature]['shape']
                    assert list(rgb.shape) == [expected[1], expected[2], expected[0]]
                    name = f'{batch}_{camera}_ep000000_f{index:06d}.png'
                    Image.fromarray(rgb).save(output / name)
                    with Image.open(output / name) as saved:
                        assert np.array_equal(np.asarray(saved), rgb)
                    record = dict(batch=batch, episode_index=0, frame_index=index,
                        camera=feature, camera_label=label, source_video=str(video),
                        source_parquet=str(parquet), instruction=episode['tasks'],
                        dataset_timestamp=row['timestamp'], video_time=frame.time,
                        video_pts=frame.pts, video_time_base=str(frame.time_base),
                        video_fps=float(stream.average_rate), output=name,
                        image_type='recorded_demonstration', model_inference=False,
                        success_label=None, shape=list(rgb.shape),
                        processing='CPU video decode to RGB; native-size lossless PNG; no crop or enhancement')
                    records.append(record)
                    by_frame[index][camera] = record
                    if index == max(indices):
                        break
            assert all(camera in by_frame[i] for i in indices), video
        for index in indices:
            figures = ''.join(
                f'<figure><a href="{by_frame[index][c]["output"]}"><img src="{by_frame[index][c]["output"]}"></a>'
                f'<figcaption>{label} · {by_frame[index][c]["camera"]}</figcaption></figure>'
                for c, label in CAMERAS.items())
            sections.append(f'<section><h2>{html.escape(batch)}</h2>'
                f'<p>episode 0 · frame {index}（0起算） · 示范记录，不附加成功标签</p>'
                f'<p>{html.escape(" / ".join(episode["tasks"]))}</p>'
                f'<div class="views">{figures}</div></section>')
    (output / 'source_manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    (output / 'index.html').write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>lumo1 微波炉真机场景</title>'
        '<style>body{font:16px sans-serif;background:#252830;color:#eee;max-width:1500px;margin:24px auto;padding:16px}'
        '.views{display:grid;grid-template-columns:2fr 1fr 1fr;gap:12px}figure{margin:0}img{width:100%;height:auto}'
        'section{padding:16px;margin:24px 0;background:#343941}figcaption{padding:8px 0}'
        '@media(max-width:850px){.views{grid-template-columns:1fr}}</style>'
        '<h1>lumo1 微波炉：真实示范场景</h1><p>三个采集批次，各 episode 0 的首帧和中间帧。'
        '点击查看原尺寸 PNG。没有调色、裁剪、生成式编辑或模型推理。'
        '相同帧号沿用数据对应关系，不宣称经过硬件曝光同步验证。</p>'
        + ''.join(sections) + '</html>')
    (output / 'README.md').write_text(
        '# lumo1 微波炉真机场景\n\n'
        f'原始数据：`{SOURCE}`。\n\n'
        '打开 index.html 浏览；18 张 PNG = 3 个批次 × 2 帧 × 3 相机。\n'
        '批次名见 source_manifest.json；每批固定 episode 0，frame 0 和 floor(length/2)。\n'
        '头部 1280×720，左右腕各 640×360；仅从原视频 CPU 解码，无裁剪、调色或生成式处理。\n'
        '视频本身是已压缩的 HEVC；PNG 无损保存解码像素，不宣称恢复传感器原始未压缩图像。\n'
        '这些是采集示范，不是 ImageWAM/EffectWAM 执行结果，无新增成功标签。\n'
        '所选批次 meta/info.json 只列头部/左腕/右腕三路 RGB，没有独立外部第三视角。\n'
        '没有模型推理、仿真、机器人连接或源文件修改。\n')
    output.chmod(0o755)
    for file in output.iterdir():
        file.chmod(0o644)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(output.iterdir()):
            bundle.write(file, arcname=f'{output.name}/{file.name}')
    archive.chmod(0o644)
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    print(json.dumps(dict(output=str(output), archive=str(archive), images=len(records),
                          archive_bytes=archive.stat().st_size, model_inference=False), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
