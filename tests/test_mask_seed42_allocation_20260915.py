import json
from scripts.analysis import resume_mask_imagewam_seed42_8gpu_20260915 as migration


def test_only_dispatch_and_output_change():
    plan = json.loads((migration.old.BUNDLE/'plan.json').read_text())
    source = next(s for s in plan['specs'] if s['evaluation_seed'] == 42 and s['benchmark'] == 'plus')
    before = json.dumps(source, sort_keys=True)
    spec, diff = migration.migrated_spec(source)
    assert set(diff) == {'output_dir', 'EVALUATION.output_dir', 'MULTIRUN.num_gpus'}
    assert spec['num_gpus'] == 8 and source['num_gpus'] == 1
    assert json.dumps(source, sort_keys=True) == before
    assert spec['resolved_config']['model'] == source['resolved_config']['model']
    assert spec['evaluation_seed'] == source['evaluation_seed'] == 42
    assert spec['checkpoint'] == source['checkpoint']
    assert 'MULTIRUN.num_gpus=8' in spec['overrides']
