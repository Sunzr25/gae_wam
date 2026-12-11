"""CPU-only permission audit of the exact four-task submission dependencies."""
import json
import os
from pathlib import Path
import tarfile
import tempfile

REPO = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path('/data/user/gae_wam/ImageWAM/checkpoints')
RUN_PARENT = Path('/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1')


def readable(path):
    with path.open('rb') as handle:
        if not handle.read(1):
            raise ValueError(f'Empty dependency: {path}')


def main():
    report = dict(uid=os.getuid(), profiles={}, gpu_used=False)
    readable(REPO / 'scripts/flux2/run_astribot_four_imagewam_sequential_30k_8gpu_20260910.sh')
    readable(REPO / 'scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh')
    bundle = REPO / 'artifacts/launch_bundles/astribot_four_single_30k_20260910_r2_qwen_fix/source.tar'
    readable(bundle)


    with tempfile.TemporaryDirectory(prefix='permission-check-', dir=RUN_PARENT) as tmp:
        target = Path(tmp)
        with tarfile.open(bundle) as archive:
            archive.extractall(target, filter='data')
        checked = 0
        for folder in ('src', 'configs', 'scripts'):
            for p in (target / folder).rglob('*'):
                if p.is_file():

                    with p.open('rb') as handle:
                        handle.read(1)
                    checked += 1
        (target / 'logs').mkdir()
        (target / 'logs/probe.log').write_text('permission probe\n')
        report['extracted_readable_files'] = checked
    with tempfile.TemporaryDirectory(prefix='astribot-local-permission-', dir=os.getenv('ASTRIBOT_CACHE_BASE', '/tmp')) as tmp:
        (Path(tmp) / 'probe').write_bytes(b'local cache writable')
    report['output_and_local_cache_write'] = 'PASS'

    plan = json.loads((REPO / 'artifacts/astribot_four_task_imagewam_20260910_r1/selection.json').read_text())
    for profile, spec in plan['profiles'].items():
        count = 0
        for root in map(Path, spec['dataset_dirs']):
            readable(root / 'meta/info.json')
            readable(root / 'meta/tasks.jsonl')
        for records in spec['splits'].values():
            for r in records:
                ep, root = r['episode_index'], Path(r['root'])
                readable(root / f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet')
                for view in ('head', 'left', 'right'):
                    readable(root / f'videos/chunk-{ep//1000:03d}/images_dict.{view}.rgb/episode_{ep:06d}.mp4')
                count += 4
        report['profiles'][profile] = dict(episodes=spec['source_episodes'], readable_data_files=count)
        print(f'[permissions] {profile}: {count} source files readable', flush=True)
    weights = [MODEL_ROOT / 'flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors',
               MODEL_ROOT / 'flux2/FLUX.2-dev/ae.safetensors']
    qwen = MODEL_ROOT / 'qwen/Qwen3-4B'
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json'):
        readable(qwen / name)
    index = json.loads((qwen / 'model.safetensors.index.json').read_text())
    weights.extend(qwen / name for name in sorted(set(index['weight_map'].values())))
    weights.extend(MODEL_ROOT / f'imagewam_release/{benchmark}/flux2_klein_4b/model.pt' for benchmark in ('libero', 'robotwin'))
    for path in weights:
        readable(path)
    report['readable_weights'] = [str(p) for p in weights]
    flux2 = Path('/data/user/gae_wam/ImageWAM/third_party/flux2')
    for p in (flux2 / 'src').rglob('*.py'):
        with p.open('rb') as handle:
            handle.read(1)
    report['passed'] = True
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
