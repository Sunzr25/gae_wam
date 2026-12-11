"""Prepare a new evaluation seed for the existing local step30k pair; CPU only."""
import argparse
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import yaml

from scripts.analysis import prepare_robotwin_imagewam_full50_eval_20260910 as image
from scripts.analysis import prepare_robotwin_geoeffect_full50_eval_20260911 as effect

EVAL_SEED = 43
ALLOWED_SEED_DIFF = {'seed', 'EVALUATION.target3d_runtime.perturbation_seed'}


def reseed_overrides(overrides):
    if overrides.count('seed=42') != 1:
        raise ValueError('Expected exactly one original evaluation seed override')
    return ['seed=43' if arg == 'seed=42' else arg for arg in overrides]


def validate_seed_diff(before, after):
    diff = effect.differences(before, after)
    if {d['path'] for d in diff} != ALLOWED_SEED_DIFF:
        raise ValueError(f'Unexpected protocol difference: {diff}')
    if not all(d['reference'] == 42 and d['candidate'] == 43 for d in diff):
        raise ValueError('Wrong seed transition')
    return diff


def prepare(method, packet, gpu_ids):
    packet = packet.resolve()
    if packet.exists():
        raise FileExistsError('New packet only; never overwrite/resume seed42 results')
    if gpu_ids != list(range(8)):
        raise ValueError('Use eight allocated slots 0,1,2,3,4,5,6,7 as in seed42')
    if method == 'imagewam':
        manifest = image.prepare('clean30k', packet, gpu_ids)
    elif method == 'effectwam':
        manifest = effect.prepare(packet, gpu_ids)
    else:
        raise ValueError(method)
    if not manifest['ready']:
        raise RuntimeError(manifest['blockers'])
    if manifest['training_seed'] != 42 or manifest['source']['step'] != 30000:
        raise ValueError('Must keep the original training-seed42 final step30000')


    (packet/'seed42_preparation_reference.json').write_text(json.dumps(manifest,indent=2)+'\n')
    commands, seed_diff, timestamp_diff = {}, {}, {}
    with initialize_config_dir(config_dir=str(packet/'code/configs'), version_base='1.3'):
        for phase in ('clean','random'):
            old_path = packet/f'{phase}_resolved.yaml'
            before = yaml.safe_load(old_path.read_text())
            commands[phase] = reseed_overrides(manifest['command_overrides'][phase])
            after = OmegaConf.to_container(compose(config_name='sim_robotwin', overrides=commands[phase]),resolve=True)
            timestamp_diff[phase] = effect.differences(before['output_dir'],after['output_dir'],'output_dir')
            before['output_dir'] = after['output_dir']
            seed_diff[phase] = validate_seed_diff(before,after)
            assert after['ckpt'] == manifest['source']['checkpoint']
            assert after['EVALUATION']['eval_num_episodes'] == 100
            assert after['EVALUATION']['eval_seed_manifest'] is None
            assert after['EVALUATION']['action_horizon'] == after['EVALUATION']['replan_steps'] == 16
            assert after['EVALUATION']['num_inference_steps'] == 10
            assert not after['EVALUATION']['skip_get_obs_within_replan']
            old_path.rename(packet/f'{phase}_seed42_reference.yaml')
            OmegaConf.save(OmegaConf.create(after),old_path)
    manifest.update(method='ImageWAM' if method=='imagewam' else '2D+3D / EffectWAM V1',
        evaluation_seed=EVAL_SEED, candidate_seed_start=100000*(1+EVAL_SEED),
        seed_protocol='Existing expert-solvable candidate filter starts at 4,400,000 (100000*(1+43)); policy inference seed also follows 43. Actual accepted seeds/instructions must be recorded. Not a frozen paired scene set.',
        command_overrides=commands, seed_only_resolved_config_diff=seed_diff,
        seed43_allowed_timestamp_output_diff=timestamp_diff,
        training_started=False,evaluation_started=False,gpu_smoke_performed=False,
        paired_claim='Same evaluator/checkpoint protocol across methods; same evaluation seed alone does not certify identical accepted scenes or instructions.',
        allocation='One eight-GPU allocation per method; clean then random sequentially.',
        preparation_entrypoint=str(Path(__file__).resolve()))
    (packet/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(method=manifest['method'],training_seed=42,evaluation_seed=43,
        checkpoint=manifest['source']['checkpoint'],candidate_seed_start=4400000,
        expected_rollouts=manifest['expected_rollouts'],seed_only_config_diff=seed_diff,
        ready=True,training_started=False,evaluation_started=False,packet=str(packet)),indent=2),flush=True)
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['imagewam','effectwam'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu-ids',default='0,1,2,3,4,5,6,7')
    a=p.parse_args();prepare(a.method,a.output,list(map(int,a.gpu_ids.split(','))))
