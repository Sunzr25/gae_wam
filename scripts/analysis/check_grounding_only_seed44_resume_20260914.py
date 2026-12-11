"""Read-only guard for the narrowly repaired, existing seed44 Plus evaluation."""
import fcntl
import hashlib
import json
import os
from pathlib import Path

from experiments.libero.result_registry import reconcile_results

REPO = Path(__file__).resolve().parents[2]
CASE = REPO/'evaluate_results/grounding_only_eval_seeds42_43_44_v1/seed44/plus'
REPORT = REPO/'artifacts/reports/grounding_only_seed44_constructor_repair_20260914_r1'


def main():
    manifest = json.loads((CASE/'launch_manifest.json').read_text())
    spec = manifest['spec']
    assert (spec['benchmark'], spec['evaluation_seed'], spec['training_seed'], spec['checkpoint_step']) == ('plus',44,42,34720)
    from scripts.analysis.grounding_only_eval_seeds42_43_44_20260907 import build_specs, select_specs
    current_spec = select_specs(build_specs(), '44', 'plus')[0]
    assert current_spec == spec, 'Existing checkpoint/config ownership receipt no longer matches the launcher.'
    repair = json.loads((REPORT/'repair_manifest.json').read_text())
    for relative, expected in repair['patched_code_sha256'].items():
        actual = hashlib.sha256((CASE/'code'/relative).read_bytes()).hexdigest()
        assert actual == expected, f'Repaired private evaluator changed: {relative}'
    with (CASE/'execution.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registry = reconcile_results(output_dir=Path(spec['result_dir']),
            task_file=CASE/'code'/spec['task_file'],expected_num_trials=1,archive_noncanonical=False)
        assert not registry.duplicate_results, 'Duplicate results; do not choose by success.'
        assert not registry.invalid_results and not registry.unexpected_results
        for result in registry.canonical_results:
            row = result.payload
            assert row['evaluation_seed'] == 44
            assert row['checkpoint_fingerprint'] == manifest['checkpoint_fingerprint']
            assert row['action_mode'] == 'baseline' and row['trial_ids'] == [0]
        expected = len(registry.expected)
        assert expected == 10030


        root = Path(spec['result_dir'])
        for path in [CASE, CASE/'logs', CASE/'code', root, root/'task_logs',
                     root/'task_chunks', root/'task_status', root/'libero_object']:
            assert os.access(path, os.W_OK | os.X_OK), f'Resume directory not writable: {path}'
        for path in [CASE/'execution.lock', CASE/'logs/launcher.log']:
            assert os.access(path, os.R_OK | os.W_OK), f'Resume file not writable: {path}'
        print(json.dumps(dict(status='READY',benchmark='LIBERO-Plus',evaluation_seed=44,
            expected=expected,completed=len(registry.completed),remaining=len(registry.pending),
            existing_successes=sum(x.payload['successes'] for x in registry.canonical_results),
            standard='already complete; not executed by this entry',policy_retries=False,
            constructor_sample_attempt_limit=8,new_rollouts_executed=0),indent=2),flush=True)


if __name__ == '__main__':
    main()
