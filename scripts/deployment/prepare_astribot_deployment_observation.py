"""Export one held-out observation for server warm-up."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


def extract(spec):
    record = spec['splits']['validation'][0]
    root, ep = Path(record['root']), record['episode_index']
    frame = min(record['frames'] // 4, record['frames'] - 1)
    data = pq.read_table(root / f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet',
                         columns=['cartesian_so3_dict.cartesian_pose_state'])
    result = dict(state=np.asarray(data.column(0)[frame].as_py(), np.float64), prompt=np.array(record['task']))
    for view, name in [('head', 'cam_high'), ('left', 'cam_left_wrist'), ('right', 'cam_right_wrist')]:
        path = root / f'videos/chunk-{ep//1000:03d}/images_dict.{view}.rgb/episode_{ep:06d}.mp4'
        reader = cv2.VideoCapture(str(path))
        try:
            reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = reader.read()
            if not ok:
                raise ValueError(f'Cannot decode {path} frame {frame}')
            result[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            reader.release()
    result.update(source_episode=np.array(ep), source_frame=np.array(frame), source_root=np.array(str(root)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, choices=('basketball', 'fold_towel', 'penholder', 'pack_gift'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path, default=Path(__file__).resolve().parents[2] / 'artifacts/astribot_four_task_imagewam_20260910_r1/selection.json')
    args = parser.parse_args()
    record = extract(json.loads(args.plan.read_text())['profiles'][args.profile])
    with args.output.open('xb') as f:
        np.savez_compressed(f, **record)
    print(json.dumps(dict(output=str(args.output), profile=args.profile, source_episode=int(record['source_episode']),
                          source_frame=int(record['source_frame']), robot_connected=False)))


if __name__ == '__main__':
    main()
