"""Export three real training demonstrations, head view only; CPU-only."""
import argparse
import filecmp
import json
from pathlib import Path
import shutil
import subprocess

import av
import imageio_ffmpeg


RUNS = Path('/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1')
TASKS = ('fold_towel', 'basketball', 'penholder')


def export(output):
    output.mkdir(parents=True, exist_ok=False)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    records = []
    for task in TASKS:
        manifest = RUNS/f'{task}-imagewam-s30000-seed42-r2/assets/train.json'
        row = min(json.loads(manifest.read_text()), key=lambda r: (r['root_index'], r['episode_index']))
        assert row['split'] == 'train'
        episode = row['episode_index']
        source = Path(row['original_root'])/f'videos/chunk-{episode//1000:03d}/images_dict.head.rgb/episode_{episode:06d}.mp4'
        stem = f'{task}_head_ep{episode:06d}'
        original, browser = output/f'{stem}_original.mp4', output/f'{stem}.mp4'
        shutil.copyfile(source, original)
        assert filecmp.cmp(source, original, shallow=False)
        with av.open(str(original)) as container:
            stream = container.streams.video[0]
            expected = (stream.width, stream.height, stream.frames, stream.average_rate)
            assert stream.frames == row['frames']
            duration = float(stream.duration * stream.time_base)

        indices = [round(i*(row['frames']-1)/11) for i in range(12)]
        select = '+'.join(f'eq(n,{i})' for i in indices)
        common = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                  '-threads', '1', '-i', str(original)]
        contact = output/f'{stem}_review.jpg'
        subprocess.run(common + ['-vf', f"select='{select}',scale=640:-1,tile=3x4",
                                 '-frames:v', '1', '-threads', '1', str(contact)], check=True)
        subprocess.run(common + ['-map', '0:v:0', '-an', '-c:v', 'libx264', '-threads', '2',
                                 '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
                                 '-fps_mode', 'passthrough', '-movflags', '+faststart', str(browser)], check=True)
        with av.open(str(browser)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            assert (stream.width, stream.height, stream.frames, stream.average_rate) == expected
            times = [frame.time for frame in container.decode(stream)]
            assert len(times) == row['frames'] and times[0] == 0
        records.append(dict(task=task, prompt=row['task'], split='train',
            source_manifest=str(manifest), source_video=str(source),
            root_index=row['root_index'], episode_index=episode, camera='images_dict.head.rgb',
            frames=row['frames'], fps=float(expected[3]), width=expected[0], height=expected[1],
            duration_seconds=duration, original_copy=original.name, browser_video=browser.name,
            browser_bytes=browser.stat().st_size, review_contact_sheet=contact.name,
            review_frame_indices=indices, formal_success_label=None,
            model_execution=False, visual_review='pending',
            processing='Complete original copied; H.264 browsing copy re-encoded on CPU without trimming, resizing or speed changes'))
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
    (output/'source_manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')
    output.chmod(0o755)
    for path in output.iterdir():
        path.chmod(0o644)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    export(parser.parse_args().output)
