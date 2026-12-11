"""CPU audit/admission of the actual basketball pilot; no new training."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from gae_wam.datasets.astribot_basketball import AstribotBasketballDataset


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    reports={}
    for split in ('train','validation'):
        d=AstribotBasketballDataset(a.prepared,split,a.prepared/'dataset_stats.json',a.prepared/'qwen512',augment=False)
        rows=[]
        for ep in np.linspace(0,len(d.records)-1,12,dtype=int):
            for frac in (0,.5,1):
                t=min(int(d.records[ep]['frames']*frac),d.records[ep]['frames']-1)
                idx=int(d.ends[ep-1] if ep else 0)+t
                sample=d[idx]
                assert sample['video'].shape==(3,2,288,320) and sample['action'].shape==(16,34)
                assert sample['proprio'].shape==(1,34) and sample['text_hidden_states'].shape[0]==512
                assert all(torch.isfinite(v).all() for v in sample.values() if isinstance(v,torch.Tensor))
                assert not any(k in sample for k in ('mask_video','target_masks','world_to_camera_cv'))
                valid=~sample['action_is_pad'];base=d.arrays[ep][0][t]
                absolute=d.processor.absolute_commands(sample['action'],base)
                target=d.arrays[ep][1][t:t+int(valid.sum())]
                rows.append(dict(episode=d.records[ep]['episode_index'],frame=t,valid_actions=int(valid.sum()),
                    normalized_clamp_fraction=float((sample['action'][valid].abs()>=4.9999).float().mean()),
                    codec_normalizer_roundtrip_max_abs=float(np.max(np.abs(absolute[valid]-target)))))
        reports[split]=dict(episodes=len(d.records),windows=len(d),samples=rows)
    result=dict(cpu_passed=True,split_audits=reports)
    if a.smoke:
        config=(a.smoke/'config.yaml').read_text()
        assert 'stop_after_steps: 64' in config and 'max_steps: 16620' in config
        weights=a.smoke/'checkpoints/weights/step_000064.pt'
        assert weights.is_file() and weights.stat().st_size>1000000
        ev=json.loads((a.smoke/'eval/action_only_step_000064.json').read_text())
        assert ev['samples']==8 and all(math.isfinite(v) for v in ev['metrics'].values())
        log=(a.smoke/'logs/train.log').read_text()
        assert 'Traceback (most recent call last)' not in log

        plain=(a.smoke/'code/train_astribot_basketball.log').read_text()
        train_lines=[line for line in plain.splitlines() if '[train]' in line and 'step=' in line]
        assert train_lines and any('step=64/16620' in line for line in train_lines)
        losses=[float(re.search(r'\bloss=(\S+)',line).group(1)) for line in train_lines]
        grads=[float(re.search(r'\bgrad_norm=(\S+)',line).group(1)) for line in train_lines]
        assert all(math.isfinite(v) for v in losses+grads) and any(v>0 for v in grads)
        result.update(passed=True,smoke_steps=64,formal_steps=16620,smoke_run=str(a.smoke),
                      smoke_eval=ev['metrics'],training_log_loss_values=losses,
                      training_log_grad_norms=grads,
                      caveat='finite training/inference admission, not a robot success-rate claim')
        (a.output/'smoke_admission.json').write_text(json.dumps(result,indent=2))
    else:
        (a.output/'cpu_data_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='split_audits'},indent=2),flush=True)


if __name__=='__main__':main()
