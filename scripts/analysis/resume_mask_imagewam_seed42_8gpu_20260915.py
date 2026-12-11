"""Move the interrupted single-GPU seed42 evaluation to the existing 8-GPU queue."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from scripts.analysis import eval_libero_mask_imagewam_20260915 as old
from scripts.analysis.grounding_only_eval_seeds42_43_44_20260907 import flatten
from experiments.libero.result_registry import validate_result_file

OUT = old.SHARED_REPO/'evaluate_results/libero_mask_imagewam_seed42_8gpu_remaining_20260915_r1'


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    path.chmod(0o644)


def migrated_spec(source):
    spec = copy.deepcopy(source)
    result = OUT/'plus/results'/old.RUN.name/'mask-imagewam-plus-seed42-step34720-8gpu-remaining-r1'
    spec.update(case_dir=str(OUT/'plus'), result_dir=str(result), num_gpus=8)
    spec['resolved_config']['output_dir'] = spec['case_dir']
    spec['resolved_config']['EVALUATION']['output_dir'] = str(result)
    spec['resolved_config']['MULTIRUN']['num_gpus'] = 8
    spec['overrides'] = old.replace_overrides(spec['overrides'], {
        'output_dir=': spec['case_dir'], '++EVALUATION.output_dir=': json.dumps(str(result)),
        'MULTIRUN.num_gpus=': '8',
    })
    left, right = dict(flatten(source['resolved_config'])), dict(flatten(spec['resolved_config']))
    differences = {k: [left[k], right[k]] for k in left if left[k] != right[k]}
    assert set(differences) == {'output_dir', 'EVALUATION.output_dir', 'MULTIRUN.num_gpus'}
    assert old.normalized_protocol(source['resolved_config']) == old.normalized_protocol(spec['resolved_config'])
    return spec, differences


def validated_sources(source, code):
    expected = set((line.split(',')[0], int(line.split(',')[1]))
                   for line in (code/source['task_file']).read_text().splitlines() if line.strip())
    rows = old._load_results(Path(source['result_dir']))
    assert set(rows) <= expected
    for row in rows.values():
        validate_result_file(Path(row['_result_path']), expected_num_trials=1)
        assert row['evaluation_seed'] == 42 and row['trial_ids'] == [0]
        assert row['checkpoint_fingerprint'] == source['checkpoint_fingerprint']
        assert row['action_mode'] == 'baseline' and row['mask_provider'] == 'none'
        assert len(row['initial_state_fingerprints']) == 1
        old._read_success_vector(row, [0])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'preflight', 'run', 'resume'])
    args = p.parse_args()
    plan, specs = old.preflight(42)
    code = Path(plan['code']); standard, source = specs
    spec, differences = migrated_spec(source)

    with (old.OUTPUT/'seed42/execution.lock').open('r') as origin_lock:
        fcntl.flock(origin_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        standard_audit = old.audit(standard, code)
        rows = validated_sources(source, code)
        if args.mode == 'prepare':
            OUT.mkdir(exist_ok=False)
            destination = Path(spec['result_dir']); destination.mkdir(parents=True)
            imports = []
            for row in rows.values():
                src = Path(row['_result_path'])
                dst = destination/src.relative_to(source['result_dir'])
                dst.parent.mkdir(exist_ok=True)
                shutil.copyfile(src, dst)
                assert src.read_bytes() == dst.read_bytes()
                imports.append(dict(source=str(src), destination=str(dst),
                                    suite=row['task_suite'], task_id=row['task_id']))
            save(OUT/'migration_manifest.json', dict(
                created_at=datetime.now(timezone.utc).isoformat(), spec=spec,
                source_bundle=str(old.BUNDLE), source_plus=source, standard_audit=standard_audit,
                config_diff=differences, imported_results=imports, completed_plus=len(rows),
                remaining_plus=10030-len(rows),
                reason='User clarified: Mask seed42 uses existing eight-GPU allocation; local single GPU is for mechanism probe.',
                interruption='Only local Mask evaluation was terminated (launcher PGID2021668, residual dispatcher PID3105276). In-flight incomplete episode is unscored; completed results of both outcomes are retained. No other job stopped.',
                limitations='Remaining episodes move to queue host/environment. Evaluator/model source and inference settings unchanged; host-level numerical differences remain possible.'))

            for path in [OUT, *OUT.rglob('*')]:
                path.chmod(0o1777 if path.is_dir() else 0o644)
        saved = json.loads((OUT/'migration_manifest.json').read_text())
        assert saved['spec'] == spec
        assert len(rows) == saved['completed_plus'], 'Original evaluation changed after migration'
        for item in saved['imported_results']:
            assert Path(item['source']).read_bytes() == Path(item['destination']).read_bytes()
        print(json.dumps(dict(preflight='PASS', standard_completed=1000, standard_successes=standard_audit['successes'],
            plus_imported=len(rows), remaining=10030-len(rows), num_gpus=8, output=str(OUT)), indent=2), flush=True)
        if args.mode in ['prepare', 'preflight']: return
        import torch
        if torch.cuda.device_count() != 8: raise RuntimeError('Exactly eight allocated GPUs required')
        if (OUT/'launch_started.json').exists() and args.mode != 'resume':
            raise FileExistsError('Use explicit resume; no automatic repeated launch')
        with (OUT/'execution.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cache = Path(tempfile.mkdtemp(prefix='mask-imagewam-seed42-8gpu-'))
            for name in ['numba', 'matplotlib', 'xdg', 'tmux']: (cache/name).mkdir()
            env = old.environment(spec, code, cache)

            env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, range(8)))
            receipt = dict(host=os.uname().nodename, pid=os.getpid(), num_gpus=torch.cuda.device_count(),
                           cache=str(cache), command=old.command(spec, code, spec['checkpoint_fingerprint']),
                           versions={k: old.importlib.metadata.version(k) for k in ['torch','mujoco','robosuite']})
            if not (OUT/'launch_started.json').exists(): save(OUT/'launch_started.json', receipt)
            with (OUT/'launcher.log').open('a') as stream:
                subprocess.run(receipt['command'], cwd=code, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            result = old.audit(spec, code)
            save(OUT/'completion_audit.json', result)
            save(OUT/'summary_both.json', [standard_audit, result])
            print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__': main()
