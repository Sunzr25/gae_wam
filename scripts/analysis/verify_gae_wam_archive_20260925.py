#!/usr/bin/env python3
"""CPU-only check of exported gae_wam results and package boundaries."""
import argparse
import json
from pathlib import Path


def verify(root):
    root = Path(root)
    summary = json.loads((root / 'results/summary.json').read_text())
    formal = summary['libero_formal_by_seed']
    assert len(formal) == 36
    assert sum(r['N'] for r in formal) == 198540
    assert len({(r['benchmark'], r['method'], r['evaluation_seed']) for r in formal}) == 36
    detailed = json.loads((root / 'results/libero/all_statistics.json').read_text())
    for r in formal:
        assert r['training_seed'] == 42 and r['checkpoint_step'] == 34720
        assert (root / r['archived_summary']).is_file()
        for scope, count in [('suite', 4)] + ([('axis', 7)] if r['benchmark'] == 'LIBERO-Plus' else []):
            group = [x for x in detailed if x['benchmark'] == r['benchmark'] and
                     x['method'] == r['method'] and x['evaluation_seed'] == r['evaluation_seed'] and x['scope'] == scope]
            assert len(group) == count
            assert sum(x['successes'] for x in group) == r['successes']
            assert sum(x['trials'] for x in group) == r['N']
    assert len(summary['astribot_open_loop']) == 8
    files = [p for p in root.rglob('*') if p.is_file()]
    forbidden = {'.pt', '.pth', '.ckpt', '.safetensors', '.bin', '.npy', '.npz', '.parquet', '.pyc'}
    for p in files:
        assert not p.is_symlink(), p
        assert p.suffix not in forbidden and not p.name.startswith('.env'), p
        assert p.suffix != '.mp4' or p.name == 'gae_wam_demo.mp4', p
    for r in json.loads((root / 'results/result_catalog.json').read_text()):
        assert (root / r['archive']).is_file()
    return {'passed': True, 'formal_groups': 36, 'formal_rollouts': 198540,
            'detailed_libero_rows': len(detailed), 'files': len(files),
            'checkpoint_files': 0, 'gpu_work': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    print(json.dumps(verify(p.parse_args().root), indent=2))
