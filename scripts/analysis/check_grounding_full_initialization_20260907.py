"""Sequential CPU-only full-model initialization comparison; no training steps."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import torch
import yaml
from gae_wam.runtime import create_imagewam_flux2_klein


def byte_digest(tensor):
    x=tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(memoryview(x.numpy())).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1)
    cfg=yaml.safe_load(args.config.read_text());assert cfg['seed']==42 and cfg['resume'] is None
    model_cfg=copy.deepcopy(cfg['model']);model_cfg.pop('_target_')
    assert not model_cfg['load_text_encoder'] and model_cfg['qwen_context_len']==512
    assert not model_cfg.get('mask_enabled',False)
    records={}
    for label,weight in [('mother_current_code',.5),('grounding_only_current_code',0.)]:
        model_cfg['geometric_effect']['alignment']['agreement_weight']=weight
        torch.manual_seed(cfg['seed']);before=byte_digest(torch.get_rng_state());started=time.monotonic()
        model=create_imagewam_flux2_klein(**model_cfg,model_dtype=torch.bfloat16,device='cpu')
        records[label]=dict(parameter_hashes={name:byte_digest(t) for name,t in model.named_parameters()},
            buffer_hashes={name:byte_digest(t) for name,t in model.named_buffers()},
            parameter_count=sum(t.numel() for t in model.parameters()),rng_before=before,
            rng_after=byte_digest(torch.get_rng_state()),elapsed_seconds=time.monotonic()-started)
        print(label,records[label]['parameter_count'],'parameters hashed',flush=True)
        del model;gc.collect()
    a,b=records.values()
    mismatches={kind:[k for k in set(a[kind])|set(b[kind]) if a[kind].get(k)!=b[kind].get(k)] for kind in ['parameter_hashes','buffer_hashes']}
    identical=not any(mismatches.values()) and a['rng_after']==b['rng_after'] and a['rng_before']==b['rng_before']
    result=dict(status='PASS_CURRENT_FULL_MODEL_ONLY' if identical else 'FAIL',identical=identical,mismatches=mismatches,records=records,
        seed=42,device='cpu',dtype='bfloat16',config=str(args.config),agreement_weights=[.5,0.],
        historical_step_zero_verified=False,
        limitation='Current parent/child full-model equality does not prove exact identity to missing 2026-08-24 historical initialization or CUDA RNG route.',
        training_steps=0,gpu_used=False)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    assert identical
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2),flush=True)


if __name__=='__main__':main()
