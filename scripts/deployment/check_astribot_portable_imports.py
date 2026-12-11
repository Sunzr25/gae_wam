"""CPU import check against the selected run's frozen code; no model allocation."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--flux2-src', type=Path, required=True)
    parser.add_argument('--vla-root', type=Path, required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    frozen = args.run_dir.resolve() / 'code/src'
    if not (frozen / 'gae_wam/runtime.py').is_file():
        parser.error('Missing frozen code/src in the extracted checkpoint package')
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(frozen), str(args.flux2_src.resolve() / 'src'), str(root)]
    names = ['gae_wam.runtime', 'gae_wam.models.backbones.imagewam',
             'gae_wam.models.backbones.flux2_video_expert',
             'gae_wam.datasets.astribot_basketball',
             'gae_wam.datasets.lerobot.robot_video_dataset',
             'flux2.model', 'flux2.autoencoder', 'flux2.sampling',
             'scripts.deployment.astribot_imagewam_policy',
             'scripts.deployment.astribot_imagewam_server', 'websockets', 'msgpack']
    origins = {name: importlib.import_module(name).__file__ for name in names}
    from scripts.deployment.astribot_imagewam_server import load_wire
    import numpy as np
    import torch
    wire = load_wire(args.vla_root)
    original = np.arange(34, dtype=np.float64)
    restored = wire.unpackb(wire.packb({'state': original}))['state']
    np.testing.assert_array_equal(original, restored)
    if not Path(origins['gae_wam.runtime']).is_relative_to(frozen):
        raise RuntimeError('Wrong ImageWAM source imported')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU check unexpectedly initialized CUDA')
    print(json.dumps(dict(ready=True, imports=origins, numpy_wire_roundtrip=True,
                         cuda_initialized=False, model_loaded=False,
                         robot_connected=False), indent=2))


if __name__ == '__main__':
    main()
