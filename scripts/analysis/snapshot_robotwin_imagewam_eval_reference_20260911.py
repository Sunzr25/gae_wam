"""Publish only reference code/configs; never chmod the running baseline packet."""
import json
from pathlib import Path
import shutil
import tarfile

from scripts.analysis.prepare_robotwin_imagewam_full50_eval_20260910 import BUNDLE, REPO, TASK_CONFIG

SOURCE = Path('/data/user/mask3dimagewam/runs/robotwin-imagewam-full50-eval-20260910/clean30k-eval-EKjLttKm/evaluation')
OUTPUT = REPO / 'artifacts/launch_bundles/robotwin_geoeffect_full50_eval_20260911/reference'


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    code = OUTPUT / 'code'
    code.mkdir()
    checked = 0
    with tarfile.open(BUNDLE / 'source.tar') as archive:
        for member in archive.getmembers():
            if member.isfile():
                if (SOURCE / 'code' / member.name).read_bytes() != archive.extractfile(member).read():
                    raise ValueError(f'Baseline code differs from bundle: {member.name}')
                checked += 1
        archive.extractall(code, filter='data')
    for name in ('manifest.json', 'clean_resolved.yaml', 'random_resolved.yaml',
                 'assets/dataset_stats.json', 'assets/source_training_config.yaml',
                 f'code/configs/task/{TASK_CONFIG}.yaml'):
        dest = OUTPUT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / name, dest)
        dest.chmod(0o644)
    receipt = dict(source_packet=str(SOURCE), copied_to=str(OUTPUT), matched_bundle_files=checked,
                   bundle=str(BUNDLE / 'source.tar'), baseline_modified=False,
                   baseline_permissions_modified=False, rollout_outputs_copied=False)
    (OUTPUT / 'snapshot_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
