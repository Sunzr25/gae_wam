"""Freeze evaluation code and a separate readable Vulkan runtime; no GPU work."""
import json
import io
from pathlib import Path
import shutil
import tarfile

from scripts.analysis.prepare_robotwin_imagewam_full50_eval_20260910 import REPO, BUNDLE


def official_eval_source(source):
    """Restore upstream setup exception propagation in this private bundle only."""
    start = ('        try:\n'
             '            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)\n'
             '        except UnStableError as e:\n'
             '            if fixed_record is not None:\n')
    if source.count(start) != 1:
        raise ValueError('Expected the audited rollout setup block exactly once')
    left = source.index(start)
    right = source.index('        if fixed_record is None:\n', left)
    return (source[:left]
            + '        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)\n'
            + source[right:])


def main():
    BUNDLE.mkdir(parents=True, exist_ok=False)
    entries = ['src', 'configs', 'scripts', 'experiments',
               'third_party/RoboTwin/envs', 'third_party/RoboTwin/script',
               'third_party/RoboTwin/task_config', 'third_party/RoboTwin/description',
               'third_party/RoboTwin/policy/__init__.py',
               'third_party/RoboTwin/README.vendor.md', 'third_party/RoboTwin/LICENSE']
    def include(info):
        if '__pycache__' in Path(info.name).parts or info.name.endswith('.pyc') or info.name.startswith('third_party/RoboTwin/envs/curobo'):
            return None
        if info.name == 'third_party/RoboTwin/script/eval_policy.py':
            return None
        return info
    with tarfile.open(BUNDLE / 'source.tar', 'x') as archive:
        for name in entries:
            archive.add(REPO / name, arcname=name, filter=include)
        name = 'third_party/RoboTwin/script/eval_policy.py'
        content = official_eval_source((REPO / name).read_text()).encode()
        info = archive.gettarinfo(REPO / name, arcname=name)
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))
    source = REPO / 'artifacts/runtime/nvidia-vulkan/550.90.07'
    runtime = BUNDLE / 'runtime/550.90.07'
    shutil.copytree(source, runtime, symlinks=True)


    for path in [runtime, *runtime.rglob('*')]:
        if not path.is_symlink():
            path.chmod(0o755 if path.is_dir() else 0o644)
    for name, lib in [('nvidia_icd.json', 'libGLX_nvidia.so.0'), ('10_nvidia.json', 'libEGL_nvidia.so.0')]:
        value = json.loads((runtime / name).read_text())
        value['ICD']['library_path'] = str(runtime / 'lib' / lib)
        (runtime / name).write_text(json.dumps(value, indent=2))
    (BUNDLE / 'package.json').write_text(json.dumps(dict(
        code_archive='source.tar', original_vulkan_runtime=str(source),
        copied_vulkan_runtime=str(runtime), original_runtime_modified=False,
        simulator_assets='Read-only symlink to existing RoboTwin assets at job preparation',
        protocol_revision='r2_official_100_per_task_per_phase',
        private_evaluator_change='Remove only post-admission setup exception/reseed handler',
        shared_evaluator_modified=False,
        gpu_used=False), indent=2))
    print(BUNDLE)


if __name__ == '__main__':
    main()
