"""Compare actual full-model common initial parameters on CPU; no training."""
import argparse
import gc
import json
from pathlib import Path

import torch
import yaml

from gae_wam.runtime import create_imagewam_flux2_klein
from scripts.analysis.check_grounding_full_initialization_20260907 import byte_digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--config-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists()
    records={};torch.set_num_threads(1)
    for arm in ['imagewam','geoeffect']:
        c=yaml.safe_load((a.config_dir/f'{arm}.yaml').read_text())
        m=c['model'];m.pop('_target_');torch.manual_seed(c['seed'])
        model=create_imagewam_flux2_klein(**m,model_dtype=torch.bfloat16,device='cpu')
        common={n:byte_digest(t) for n,t in model.named_parameters()
                if not n.startswith(('geometric_effect_module.','geometric_effect_teacher.'))}
        records[arm]={'common_parameter_hashes':common,
                      'rng_after_model':byte_digest(torch.get_rng_state())}
        print(arm,len(common),'common tensors',flush=True)
        del model;gc.collect()
    x,y=[r['common_parameter_hashes'] for r in records.values()]
    mismatch=[n for n in x.keys()|y.keys() if x.get(n)!=y.get(n)]
    result=dict(common_initialization_equal=not mismatch,mismatches=mismatch,
        records=records,device='cpu',training_steps=0,gpu_used=False,
        note='Hashes enforce current pair initialization equality, not equivalence to any historical run. Extra GeoEffect heads can consume additional RNG after common parameters initialize.')
    a.output.write_text(json.dumps(result,indent=2))
    assert not mismatch, mismatch
    print('PASS: all common initial parameters identical.',flush=True)


if __name__=='__main__':main()
