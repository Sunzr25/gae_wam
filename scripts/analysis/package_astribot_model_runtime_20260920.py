"""Package complementary model-serving source and CPU-check it; no upload/GPU."""
import argparse
import ast
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO.parent / 'runs/astribot-four-single-30k-20260910-r1'
FLUX = Path('/data/user/gae_wam/ImageWAM/third_party/flux2')
WEIGHTS = Path('/data/user/gae_wam/ImageWAM/checkpoints/flux2')
BASE = WEIGHTS / 'FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors'
VAE = WEIGHTS / 'FLUX.2-dev/ae.safetensors'
NAME = 'astribot_model_runtime_20260920'


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPO / 'artifacts/downloads' / NAME)
    args = parser.parse_args()
    out = args.output.resolve()
    archive = out.with_name(out.name + '.tar.gz')
    if out.exists() or archive.exists():
        parser.error('Refusing to overwrite an existing bundle or archive')
    out.mkdir(parents=True)
    start = time.monotonic()
    sources = []

    def copy(src, relative):
        dst = out / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        dst.chmod(0o755 if dst.suffix == '.sh' else 0o644)
        sources.append(dict(output=str(relative), source=str(src), bytes=dst.stat().st_size))

    deploy = 'scripts/deployment'
    for name in ('astribot_imagewam_policy.py', 'astribot_imagewam_server.py',
                 'run_astribot_portable_server.sh', 'check_astribot_portable_imports.py'):
        copy(REPO / deploy / name, Path(deploy) / name)
    copy(REPO / deploy / 'README_portable_20260920.md', Path('README.md'))
    copy(REPO / 'docs/experiments/astribot_imagewam_deployment_20260911.md',
         Path('docs/astribot_imagewam_deployment_history.md'))
    copy(REPO / 'LICENSE', Path('LICENSE'))
    copy(REPO / 'tests/test_astribot_portable_assets_20260920.py',
         Path('tests/test_astribot_portable_assets_20260920.py'))
    for path in sorted((FLUX / 'src').rglob('*.py')):
        copy(path, Path('third_party/flux2') / path.relative_to(FLUX))
    for path in [FLUX / 'LICENSE.md', FLUX / 'pyproject.toml', *sorted((FLUX / 'model_licenses').iterdir())]:
        if path.is_file():
            copy(path, Path('third_party/flux2') / path.relative_to(FLUX))
    for profile in ('basketball', 'fold_towel', 'penholder', 'pack_gift'):
        name = profile + '_observation.npz'
        copy(REPO / 'artifacts/deployment/astribot_imagewam_20260911' / name, Path('observations') / name)

    (out / 'start_server.sh').write_text('''#!/usr/bin/env bash
set -euo pipefail
DEPLOY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-preflight}"
if [[ $# -gt 0 ]]; then shift; fi
exec bash "$DEPLOY_ROOT/scripts/deployment/run_astribot_portable_server.sh" "$MODE" \\
  --flux2-src "$DEPLOY_ROOT/third_party/flux2" "$@"
''')
    (out / 'start_server.sh').chmod(0o755)

    import torch
    import websockets
    dependencies = ['numpy', 'accelerate', 'transformers', 'huggingface-hub', 'safetensors',
                    'datasets', 'pyarrow', 'opencv-python-headless', 'scipy', 'einops',
                    'hydra-core', 'omegaconf', 'PyYAML', 'Pillow', 'av', 'imageio',
                    'imageio-ffmpeg', 'boto3', 'termcolor', 'msgpack', 'packaging',
                    'tqdm', 'pandas', 'jsonlines', 'sentencepiece', 'h5py', 'GitPython', 'rich']
    versions = {name: md.version(name) for name in dependencies}
    versions['websockets'] = websockets.__version__
    (out / 'requirements-runtime.txt').write_text(
        '# Python 3.11. Install matched PyTorch/torchvision separately (see README).\n'
        '# Direct runtime/import dependencies pinned to the observed working environment.\n'
        + ''.join(f'{name}=={version}\n' for name, version in versions.items()))
    write_json(out / 'environment_observed.json', dict(
        python=platform.python_version(), torch=torch.__version__, torchvision=md.version('torchvision'),
        torch_cuda=torch.version.cuda, dependencies=versions,
        fresh_environment_install_tested=False, wheels_included=False))
    write_json(out / 'external_assets.json', dict(
        required_weights=[dict(name=p.name, source=str(p), bytes=p.stat().st_size, included=False)
                          for p in (BASE, VAE)],
        checkpoint_package='astribot_basketball_imagewam_30k_8parts_20260920',
        frozen_model_source='Use each checkpoint run/code/src, already in checkpoint package',
        excluded=['vla_server', 'astribot_eval', 'ROS1', 'astribot SDK', 'datasets',
                  'teacher caches', 'checkpoints', 'Python environment', 'CUDA driver'],
        qwen_weights_required=False, qwen512_cache_required=True))
    write_json(out / 'source_manifest.json', dict(
        files=sources, source_code_note='Working-tree deployment helpers, unchanged run-frozen model code',
        training_or_evaluation_changed=False, ks3_upload=False))

    checks = out / 'validation'
    checks.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', IMAGEWAM_PYTHON=sys.executable,
               PYTHONPATH=os.pathsep.join([str(out), str(REPO / 'artifacts/runtime/astribot-deployment-py311')]))
    commands = []

    def check(name, command):
        print(f'CPU check: {name}', flush=True)
        with (checks / (name + '.log')).open('x') as log:
            result = subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        commands.append(dict(name=name, command=command, returncode=result.returncode))
        if result.returncode:
            raise RuntimeError(f'{name} failed; see {checks / (name + ".log")}')

    for path in out.rglob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    for path in out.rglob('*.sh'):
        subprocess.run(['bash', '-n', str(path)], check=True)
    check('portable_path_tests', [sys.executable, '-m', 'pytest', '-q',
          'tests/test_astribot_portable_assets_20260920.py', '-p', 'no:cacheprovider'])
    run = RUNS / 'basketball-imagewam-s30000-seed42-r2'
    check('frozen_model_imports', [sys.executable, str(out / deploy / 'check_astribot_portable_imports.py'),
          '--run-dir', str(run), '--flux2-src', str(out / 'third_party/flux2'),
          '--vla-root', str(REPO.parent / 'vla_server')])
    for method in ('imagewam', 'geoeffect'):
        run = RUNS / f'basketball-{method}-s30000-seed42-r2'
        before = (run / 'config.yaml').read_bytes()
        check(method + '_preflight', ['bash', str(out / 'start_server.sh'), 'preflight',
              '--run-dir', str(run), '--profile', 'basketball',
              '--vla-root', str(REPO.parent / 'vla_server'),
              '--flux2-model', str(BASE), '--vae-model', str(VAE)])
        assert (run / 'config.yaml').read_bytes() == before

    write_json(checks / 'report.json', dict(
        cpu_checks_passed=True, commands=commands, scripts_syntax_passed=True,
        original_training_configs_unchanged=True, model_inference_run=False,
        gpu_job_started=False, robot_connected=False, ks3_upload=False,
        limitations=['Tested in existing model environment; clean-machine install not tested.',
                     'No GPU inference, robot SDK or hardware verification in this packaging task.',
                     'Base FLUX and VAE weights are required separately.'],
        elapsed_seconds=round(time.monotonic() - start, 2)))
    for path in out.rglob('*'):
        if path.is_dir():
            path.chmod(0o755)
        elif path.is_file():
            path.chmod(0o755 if path.suffix == '.sh' else 0o644)
    out.chmod(0o755)
    with tarfile.open(archive, 'x:gz') as tar:
        tar.add(out, arcname=out.name)
    archive.chmod(0o644)
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        assert all(m.isdir() or m.isfile() for m in members)
        assert all(not m.name.startswith('/') and '..' not in Path(m.name).parts for m in members)
        for member in members:
            if member.isfile():
                local = out.parent / member.name
                with tar.extractfile(member) as stream:
                    assert stream.read() == local.read_bytes(), member.name
    print(json.dumps(dict(ready=True, archive=str(archive), compressed_bytes=archive.stat().st_size,
                         archive_content_compared=True, cpu_checks_passed=True,
                         ks3_upload=False), indent=2), flush=True)


if __name__ == '__main__':
    main()
