"""Export the two annotated makeup-brush operations from one real train episode."""
import argparse
import json
from pathlib import Path
import subprocess

import av
import imageio_ffmpeg
import pyarrow.parquet as pq
from PIL import Image, ImageDraw


TRAIN = Path('/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/penholder-imagewam-s30000-seed42-r2/assets/train.json')


def export(output):
    output.mkdir(parents=True, exist_ok=False)
    row = next(r for r in json.loads(TRAIN.read_text())
               if r['root_index'] == 1 and r['episode_index'] == 0)
    assert row['split'] == 'train' and row['frames'] == 475
    root = Path(row['original_root'])
    parquet = root/'data/chunk-000/episode_000000.parquet'
    data = pq.read_table(parquet, columns=['frame_index', 'timestamp', 'finegrained_prompt']).to_pylist()
    labels = [bytes(r['finegrained_prompt']).decode().strip() for r in data]
    assert [r['frame_index'] for r in data] == list(range(475))
    operations = [
        ('white_makeup_brush', 'large white makeup brush', 0, 180, 0, 195),
        ('blue_makeup_brush', 'large blue makeup brush', 181, 301, 166, 316),
    ]
    for _, target, start, end, _, _ in operations:
        assert all(target in label for label in labels[start:end+1])

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    records = []
    clips = [('both_brushes_and_marker', None, 0, 474, 0, 474, 'head')]
    clips += [(*op, camera) for op in operations for camera in ['head', 'right']]
    for name, target, op_start, op_end, start, end, camera in clips:
        source = root/f'videos/chunk-000/images_dict.{camera}.rgb/episode_000000.mp4'
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            assert stream.frames == 475 and stream.average_rate == 30
            shape = (stream.width, stream.height)
        dest = output/f'{name}_{camera}.mp4'
        subprocess.run([
            ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
            '-threads', '1', '-i', str(source), '-map', '0:v:0', '-an',
            '-vf', f'trim=start_frame={start}:end_frame={end+1},setpts=PTS-STARTPTS',
            '-filter_threads', '1', '-c:v', 'libx264', '-threads', '2',
            '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-r', '30', '-fps_mode', 'cfr', '-movflags', '+faststart', str(dest)
        ], check=True)
        count = end-start+1
        review_indices = sorted({round(i*(count-1)/7) for i in range(8)})
        sheet = Image.new('RGB', (4*400, 2*253), 'white')
        draw = ImageDraw.Draw(sheet)
        with av.open(str(dest)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            assert (stream.width, stream.height) == shape and stream.average_rate == 30
            seen = 0
            for index, frame in enumerate(container.decode(stream)):
                assert abs(frame.time-index/30) < 1e-5
                if index in review_indices:
                    k = review_indices.index(index)
                    x, y = (k % 4)*400, (k//4)*253
                    sheet.paste(frame.to_image().resize((400, 225)), (x, y+28))
                    draw.text((x+5, y+6), f'{camera}: source f{start+index}  {(start+index)/30:.2f}s', fill='black')
                seen += 1
            assert seen == count
        contact = output/f'{name}_{camera}_review.jpg'
        sheet.save(contact, quality=93)
        record = dict(
            object_annotation=target, source_manifest=str(TRAIN), source_parquet=str(parquet),
            source_video=str(source), root_index=1, episode_index=0, split='train',
            prompt=row['task'], camera=f'images_dict.{camera}.rgb',
            annotated_operation_frames_inclusive=[op_start, op_end],
            exported_frames_inclusive=[start, end], source_video_start_seconds=start/30,
            source_video_end_exclusive_seconds=(end+1)/30,
            source_parquet_first_timestamp=data[start]['timestamp'],
            source_parquet_last_timestamp=data[end]['timestamp'],
            operation_annotations=list(dict.fromkeys(labels[op_start:op_end+1])),
            video=dest.name, duration_seconds=count/30, frames=count, fps=30,
            width=shape[0], height=shape[1], bytes=dest.stat().st_size,
            review_contact_sheet=contact.name,
            review_source_frames=[start+i for i in review_indices],
            formal_success_label=None, model_execution=False,
            visual_review='pending', processing='CPU H264 transcode; original resolution and speed; clips include context around annotation boundaries',
        )
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    (output/'source_manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')
    (output/'README.md').write_text(
        '# 两种化妆刷：真实训练示范\n\n'
        '来源：20250917_Insert_pen_s1_5 / episode_000000，属于当前收纳笔模型 train 集。\n'
        '指令：`clean the pens on the table`。不是训练后模型的执行视频，没有正式成功标签。\n\n'
        '- `both_brushes_and_marker_head.mp4`：完整头部视角，顺序为白色刷、蓝色刷、黄色笔。\n'
        '- `white_makeup_brush_head.mp4` / `white_makeup_brush_right.mp4`：白色刷，头部 / 右腕视角。\n'
        '- `blue_makeup_brush_head.mp4` / `blue_makeup_brush_right.mp4`：标注为蓝色刷，头部 / 右腕视角。\n\n'
        '分段边界来自逐帧 finegrained_prompt，并保留最多前后 15 帧上下文。'
        '视频保持原始分辨率及 30 FPS，不改变速度，不改变场景；完整来源与帧号见 source_manifest.json。'
        'review 图片供人工核对，不作为额外的成功认证。\n'
    )
    output.chmod(0o755)
    for path in output.iterdir():
        path.chmod(0o644)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    export(parser.parse_args().output)
