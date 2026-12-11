"""CPU contract check of the REAL evaluator using a toy action producer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from scripts.analysis.run_mechanism_view_probe_20260915 import config_preflight, dump
from experiments.libero import eval_libero_single as evaluator
from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json


class ToyActionProducer:
    torch_dtype = torch.bfloat16
    geometric_effect_enabled = False

    def __init__(self): self.inputs = []

    def infer_action(self, **kwargs):
        self.inputs.append(kwargs)
        return {'action': torch.linspace(-.8,.8,16*7).reshape(1,16,7)}

    def infer_joint(self, **kwargs):
        raise AssertionError('Future-image generation must never be called')


def check(out):
    if torch.cuda.is_available():raise ValueError('This contract check must run with CUDA hidden')
    plan=json.loads((out/'plan.json').read_text())
    config_preflight(plan['configs'])
    identity=plan['pilot_identity_ids'][0]
    state=out/'states'/identity
    record=json.loads((state/'record.json').read_text())
    reference={}; count=0
    for method,source in plan['configs'].items():
        cfg=OmegaConf.load(source['config'])
        model=ToyActionProducer()
        processor=instantiate(cfg.data.train.processor).eval()
        stats=load_dataset_stats_from_json(str(evaluator._resolve_dataset_stats_path(cfg)))
        processor.set_normalizer_from_stats(stats)
        h,w=map(int,cfg.data.train.video_size)
        for variant in record['variants']:
            view=variant['view']
            with np.load(state/f'{view}_obs.npz',allow_pickle=False) as z:obs={k:z[k] for k in z.files}
            actions,_,future=evaluator._predict_action_chunk(obs,record['language'],model,processor,cfg,
                action_horizon=16,input_w=w,input_h=h,model_device='cpu')
            inputs=model.inputs[-1]
            assert future is None and actions.shape==(16,7) and np.isfinite(actions).all()
            assert (inputs['seed'],inputs['rand_device'],inputs['num_inference_steps'],inputs['action_horizon'])==(42,'cpu',10,16)
            assert inputs['input_image'].shape==(1,3,224,448)
            assert inputs['proprio'].shape==(1,8)
            assert 'input_mask' not in inputs and 'camera_intrinsics_cv' not in inputs
            if view not in reference:
                reference[view]=(inputs,actions)
            else:
                saved,a=reference[view]
                assert torch.equal(saved['input_image'],inputs['input_image'])
                assert torch.equal(saved['proprio'],inputs['proprio'])
                assert saved['prompt']==inputs['prompt']
                np.testing.assert_array_equal(a,actions)
            count+=1
    result=dict(status='PASS',toy_calls=count,actual_policy_queries=0,checkpoint_loads=0,
        all_four_methods_receive_identical_per_view_inputs=True,identical_active_denormalization=True,
        fixed_inference_noise_arguments=True,action_only_dispatch=True,no_teacher_or_mask_input=True,
        limitation='Toy producer validates evaluator wiring, not learned policy behavior or CUDA execution.')
    dump(out/'cpu_input_contract.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    check(p.parse_args().output.resolve())
