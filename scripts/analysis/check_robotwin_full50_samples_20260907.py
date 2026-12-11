"""Read one real training window per task, CPU-only, with no random retry."""
import argparse
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from gae_wam.utils.misc import register_work_dir


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--dataset-root',type=Path,help='Use the actual node-local staged copy when provided')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);register_work_dir(a.output)
    c=OmegaConf.load(a.config)
    if a.dataset_root is not None:
        c.data.train.dataset_dirs=[str(a.dataset_root)]
    dataset=hydra.utils.instantiate(c.data.train,_recursive_=False)
    assert len(dataset)==545062
    base=dataset.lerobot_dataset;entry=base.multi_dataset._datasets[0]


    column=np.asarray(entry.dataset.hf_dataset.select_columns(['episode_index']).with_format('numpy')['episode_index'])
    assert set(np.unique(column))==set(entry.episodes)
    tasks,indices=np.unique(column//550,return_index=True)
    rows=[];seen=set()
    for task,idx in zip(tasks.tolist(),indices.tolist()):
        episode=int(column[idx])


        raw=base.multi_dataset[idx]
        actual=int(torch.as_tensor(raw['episode_index']).reshape(-1)[0])
        assert actual==episode, (task,episode,actual,idx)
        sample=dataset[idx]
        assert sample['video'].shape==(3,2,288,256)
        assert sample['action'].shape==(16,14)
        assert sample['text_hidden_states'].shape==(512,7680)
        for key,value in sample.items():
            if isinstance(value,torch.Tensor): assert torch.isfinite(value).all(),key
        rows.append(dict(task_index=task,episode_index=episode,window=idx,
                         action_shape=list(sample['action'].shape),video_shape=list(sample['video'].shape)))
        seen.add(task)
        print('sample_pass',task,episode,flush=True)
    assert seen==set(range(50))
    (a.output/'samples.json').write_text(json.dumps(dict(passed=True,tasks=50,windows=50,
        gpu_used=False,training_steps=0,rows=rows),indent=2))


if __name__=='__main__':main()
