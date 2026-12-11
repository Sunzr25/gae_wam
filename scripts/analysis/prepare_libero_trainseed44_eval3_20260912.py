"""Derive an independent seed44 packet from the finalized seed43 snapshot, CPU only."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import yaml

REPO = Path('/data/user/mask3dimagewam/maskimagewam')
SOURCE = REPO/'artifacts/launch_bundles/libero_trainseed43_eval3_20260912_r2'
DEST = REPO/'artifacts/launch_bundles/libero_trainseed44_eval3_20260912_r1'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def remap_paths(value):

    if isinstance(value, str):
        return value.replace('trainseed43', 'trainseed44')
    if isinstance(value, list):
        return [remap_paths(v) for v in value]
    if isinstance(value, dict):
        return {k: remap_paths(v) for k, v in value.items()}
    return value


def differences(a, b, prefix=''):
    result = []
    for key in sorted(set(a) | set(b)):
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            result.extend(differences(a[key], b[key], name))
        elif a.get(key) != b.get(key) or (key in a) != (key in b):
            result.append(dict(key=name, parent=a.get(key), child=b.get(key)))
    return result


def prepare():
    parent_manifest = json.loads((SOURCE/'manifest.json').read_text())
    for name, key in [('training_source.tar', 'training_source_sha256'),
                      ('evaluation_source.tar', 'evaluation_source_sha256'), ('plans.json', 'plans_sha256')]:
        assert digest(SOURCE/name) == parent_manifest[key], f'Seed43 frozen artifact changed: {name}'
    DEST.mkdir(parents=True, exist_ok=False)
    code = DEST/'code'; code.mkdir()
    subprocess.run(['tar', '--keep-old-files', '-xf', str(SOURCE/'training_source.tar'), '-C', str(code)], check=True)
    shutil.copytree(SOURCE/'parents', DEST/'parents')
    shutil.copyfile(SOURCE/'evaluation_source.tar', DEST/'evaluation_source.tar')


    original = (code/'scripts/analysis/libero_trainseed43_eval3_20260912.py').read_text()
    controller = original.replace('seed43', 'seed44').replace('seed-43', 'seed-44')
    controller = controller.replace('train43', 'train44')
    controller = controller.replace('libero_trainseed44_eval3_20260912_r2', DEST.name)
    controller = controller.replace('c.update(seed=43,', 'c.update(seed=44,')
    controller = controller.replace('training_seed=43', 'training_seed=44')
    controller = controller.replace("receipt['training_seed'] == 43", "receipt['training_seed'] == 44")
    controller = controller.replace('seed42 -> 43', 'seed42 -> 44')
    controller = controller.replace("'29581'", "'29585'").replace("'29583'", "'29587'")
    (code/'scripts/analysis/libero_trainseed44_eval3_20260912.py').write_text(controller)
    import difflib
    (DEST/'controller_diff_from_seed43.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(True), controller.splitlines(True), fromfile='seed43_controller', tofile='seed44_controller')))

    old_plans = json.loads((SOURCE/'plans.json').read_text())
    plans = remap_paths(copy.deepcopy(old_plans))
    for method, plan in plans.items():
        c = plan['config']; c['seed'] = 44
        assert {d['key'] for d in differences(old_plans[method]['config'], c)} == {'seed', 'output_dir', 'wandb.name'}
        mother = yaml.safe_load((DEST/'parents'/f'{method}.yaml').read_text())
        plan['parent_child_diff'] = differences(mother, c)
        plan['seed43_to_seed44_diff'] = differences(old_plans[method]['config'], c)
        config = code/'configs/standalone'/f'{plan["config_name"]}.yaml'
        config.write_text(yaml.safe_dump(c, sort_keys=False))
        for spec in plan['evaluation']:
            spec['training_seed'] = 44
            spec['comparison_status'] = 'New independent training seed44; no old-seed42/43 outcome reuse'
            assert spec['evaluation_seed'] in (42, 43, 44)
            assert spec['resolved_config']['seed'] == spec['evaluation_seed']
            assert f'seed={spec["evaluation_seed"]}' in spec['overrides']
        assert len(plan['evaluation']) == 6
        assert sum(s['rollouts'] for s in plan['evaluation']) == 33090
    (DEST/'plans.json').write_text(json.dumps(plans, indent=2)+'\n')


    with tarfile.open(SOURCE/'training_source.tar') as archive:
        inherited = [m for m in archive.getmembers() if m.isfile() and
                     (m.name.startswith('src/') or m.name.startswith('scripts/accelerate_configs/')
                      or m.name.startswith('scripts/ds_configs/') or m.name == 'scripts/train.py')]
        for member in inherited:
            assert archive.extractfile(member).read() == (code/member.name).read_bytes(), member.name
    with tarfile.open(DEST/'training_source.tar', 'x') as archive:
        for path in sorted(code.rglob('*')):
            if path.is_file(): archive.add(path, arcname=str(path.relative_to(code)), recursive=False)
    manifest = dict(parent_manifest)
    manifest.update(training_source_sha256=digest(DEST/'training_source.tar'),
        evaluation_source_sha256=digest(DEST/'evaluation_source.tar'), plans_sha256=digest(DEST/'plans.json'),
        inherited_from_bundle=str(SOURCE), inherited_training_source_sha256=parent_manifest['training_source_sha256'],
        inherited_execution_files_identical=len(inherited), training_seed=44,
        optimization_changes='Seed43 -> 44 and new output/name only; identical training and evaluation implementation.',
        training_started=False, rollouts_executed=0)
    assert manifest['evaluation_source_sha256'] == parent_manifest['evaluation_source_sha256']
    (DEST/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'PREPARED {DEST}; inherited {len(inherited)} identical execution files. No GPU work.')


if __name__ == '__main__':
    prepare()
