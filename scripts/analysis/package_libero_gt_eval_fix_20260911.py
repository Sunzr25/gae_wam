"""Package the tested, isolated r2 fix; never edit r1 or submit a GPU task."""
import difflib
import hashlib
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

import yaml

from prepare_libero_gt_training_20260911 import differences

REPO = Path(__file__).resolve().parents[2]
OLD = REPO/'artifacts/launch_bundles/libero_gt_displacement_20260911_r1'
NEW = REPO/'artifacts/launch_bundles/libero_gt_displacement_20260911_r2'
REPORT = REPO/'artifacts/reports/libero_gt_displacement_training_20260911_r2'
CONFIG = 'configs/standalone/libero_geoeffect_gt_displacement_e10_seed42.yaml'


def main():
    suites = ET.parse(REPORT/'cpu_regression.xml').getroot().iter('testsuite')
    counts = {key: 0 for key in ['tests', 'failures', 'errors', 'skipped']}
    for suite in suites:
        for key in counts:
            counts[key] += int(suite.get(key, '0'))
    assert counts['tests'] > 0 and not counts['failures'] and not counts['errors'] and not counts['skipped']
    old_files = {p.relative_to(OLD/'code'): p for p in (OLD/'code').rglob('*') if p.is_file()}
    new_files = {p.relative_to(NEW/'code'): p for p in (NEW/'code').rglob('*') if p.is_file()}
    assert old_files.keys() == new_files.keys()
    changed = [str(rel) for rel in old_files if old_files[rel].read_bytes() != new_files[rel].read_bytes()]
    assert set(changed) == {CONFIG, 'src/gae_wam/trainer.py'}, changed
    old_config = yaml.safe_load((OLD/'code'/CONFIG).read_text())
    new_config = yaml.safe_load((NEW/'code'/CONFIG).read_text())
    config_diff = differences(old_config, new_config)
    assert {r['key'] for r in config_diff} == {'output_dir', 'wandb.name'}
    assert new_config['resume'] is None and new_config['seed'] == 42
    assert new_config['eval_every'] == 100 and new_config['eval_num_samples'] == 8
    assert not Path(new_config['output_dir']).exists()
    patch = ''.join(''.join(difflib.unified_diff(
        (OLD/'code'/rel).read_text().splitlines(True),
        (NEW/'code'/rel).read_text().splitlines(True), fromfile='r1/'+rel, tofile='r2/'+rel))
        for rel in changed)
    with (REPORT/'r1_r2_code_diff.patch').open('x') as f:
        f.write(patch)
    with (REPORT/'r1_r2_config_diff.json').open('x') as f:
        json.dump(config_diff, f, indent=2)
    original_report = REPO/'artifacts/reports/libero_gt_displacement_training_20260911'
    manifest = json.loads((original_report/'training_manifest.json').read_text())
    mother_config = yaml.safe_load((Path(manifest['mother_run'])/'config.yaml').read_text())
    manifest.update(child_run=new_config['output_dir'], child_config=str(NEW/'code'/CONFIG),
                    source_bundle=str(NEW), failed_run_preserved=old_config['output_dir'],
                    restart_reason='first validation at step100 dropped the actual GT sample index',
                    config_diff=differences(mother_config, new_config), r1_r2_config_diff=config_diff,
                    code_changes_from_r1=changed, regression=counts, training_started=False)
    with (REPORT/'training_manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
    with tarfile.open(NEW/'source.tar', 'x') as archive:
        archive.add(NEW/'code', arcname='.')

    digest = hashlib.sha256((NEW/'source.tar').read_bytes()).hexdigest()
    with (NEW/'source.sha256').open('x') as f:
        f.write(f'{digest}  source.tar\n')
    print(json.dumps(dict(tests=counts, changed=changed, config_diff=config_diff,
                         run=new_config['output_dir'], bundle=str(NEW)), indent=2))


if __name__ == '__main__':
    main()
