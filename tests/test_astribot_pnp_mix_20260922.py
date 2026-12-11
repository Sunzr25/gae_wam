"""CPU regressions against the actual frozen PnP packet; no model or GPU loading."""
import copy
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from scripts.analysis import prepare_astribot_pnp_mix_20260922 as pnp


def test_actual_split_batch_disjoint_and_no_duplicate_motion():
    spec=pnp.load(pnp.PACKET/'selection.json')
    assert spec['episodes']=={'train':900,'validation':80}
    a,b=spec['splits']['train'],spec['splits']['validation']
    assert not ({r['root'] for r in a}&{r['root'] for r in b})
    assert set(r['task'] for r in a)==set(r['task'] for r in b)==set(pnp.PROMPTS)
    audit={(r['root'],r['episode_index']):r for r in pnp.load(pnp.PACKET/'audit.json')}
    fp=[audit[(r['original_root'],r['episode_index'])]['motion_fingerprint'] for r in a+b]
    assert len(fp)==len(set(fp))
    assert all(audit[(r['original_root'],r['episode_index'])]['technical_pass'] for r in a+b)
    assert all(r['source_success'] is None for r in a+b)


def test_deterministic_selection():
    original=pnp.REPO/'artifacts/astribot_pnp_mix_20260922_r1'
    assert pnp.select(pnp.load(pnp.PACKET/'audit.json'))==pnp.load(original/'selection.json')
    resolved=pnp.load(pnp.PACKET/'selection.json')
    mapping=pnp.load(pnp.PACKET/'staging_report.json')['root_mapping']
    inverse={v:k for k,v in mapping.items()}
    for rows in resolved['splits'].values():
        for r in rows:r['root']=inverse[r['root']]
    for key in ('dataset_dirs','held_out_roots'):resolved[key]=[inverse[x] for x in resolved[key]]
    assert resolved==pnp.load(original/'selection.json')
    assert (pnp.PACKET/'configs/train.yaml').read_bytes()==(original/'configs/train.yaml').read_bytes()


def test_preflight_does_not_access_unmounted_original_sources():
    original_stat=Path.stat;original_open=Path.open
    def stat(self,*args,**kwargs):
        if self.is_relative_to(pnp.SOURCE):raise FileNotFoundError('Simulated absent public source mount')
        return original_stat(self,*args,**kwargs)
    def fopen(self,*args,**kwargs):
        if self.is_relative_to(pnp.SOURCE):raise FileNotFoundError('Simulated absent public source mount')
        return original_open(self,*args,**kwargs)
    with patch.object(Path,'stat',stat),patch.object(Path,'open',fopen):
        assert pnp.check(pnp.PACKET)['technical_preflight_pass']


def test_runtime_cache_uses_staged_selection(tmp_path):
    spec=pnp.load(pnp.PACKET/'selection.json')
    assert all(r['root'].startswith('/data/user/mask3dimagewam/data/')
               for rows in spec['splits'].values() for r in rows)
    class StopBeforeDecode(Exception):pass
    def inspect(received,output,workers):
        assert received==spec and workers==2
        raise StopBeforeDecode
    with patch('scripts.data.prepare_astribot_four_task_imagewam.prepare_cache',inspect):
        with pytest.raises(StopBeforeDecode):pnp.cache(pnp.PACKET,tmp_path,tmp_path)


def test_staging_and_frozen_submit_code():
    report=pnp.load(pnp.PACKET/'staging_report.json')
    assert report['files']==3920 and report['all_files_byte_equal']
    assert (pnp.REPO/pnp.SUPPORT).read_bytes()==(pnp.PACKET/'code'/pnp.SUPPORT).read_bytes()


def test_recorded_quality_exclusions_not_relabelled_failures():
    audit=pnp.load(pnp.PACKET/'audit.json')
    rejected=[r for r in audit if not r['technical_pass']]
    assert len(rejected)==12
    assert all(r['source_success'] is None for r in rejected)
    assert all('command_translation_jump_gt_10cm_per_frame_requires_review' in r['reject_reasons'] for r in rejected)


def test_training_recipe_and_epoch_ceiling():
    c=yaml.safe_load((pnp.PACKET/'configs/train.yaml').read_text())
    s=pnp.load(pnp.PACKET/'selection.json')
    assert c['max_steps']==30000 and c['batch_size']*8*c['gradient_accumulation_steps']==64
    assert int(c['num_epochs'])*s['steps_per_epoch']>=30000
    assert c['resume'] is None and c['stop_after_steps'] is None
    assert c['save_every']==0 and c['save_training_state'] is False
    assert c['model']['mask_enabled'] is False and not c['model'].get('geometric_effect')
    assert c['learning_rate']==c['action_learning_rate']==c['proprio_learning_rate']==5e-5
    assert c['video_learning_rate']==1e-5 and c['warmup_steps']==500
    assert c['model']['action_dit_pretrained_path'].endswith('action_dit_flux2_4b_robotwin_init.pt')
    assert c['data']['train']['override_instruction'] is None


def test_launcher_requires_explicit_unlabelled_protocol_before_gpu_work():
    text=(pnp.REPO/'scripts/flux2/run_astribot_pnp_mix_imagewam_30k_8h100_20260922.sh').read_text()
    assert text.index('launch-check')<text.index('torch.cuda.device_count')
    with pytest.raises(ValueError,match='Success labels'):
        pnp.check(pnp.PACKET,launch=True)


def test_three_view_decode_action_codec_and_multitask_dataset(tmp_path):
    import torch
    from scripts.data.prepare_astribot_basketball_pilot import prepare_one,prepare_stats
    from gae_wam.datasets.astribot_single_task import AstribotSingleTaskDataset
    row=pnp.load(pnp.PACKET/'selection.json')['splits']['train'][0]
    (tmp_path/'train').mkdir()
    prepared=prepare_one((row,'train',tmp_path))
    pnp.write(tmp_path/'train.json',[prepared])
    prepare_stats([prepared],tmp_path)

    def text(self,r):
        return r['task'],(torch.zeros(512,4),torch.ones(512,dtype=torch.bool))
    with patch.object(AstribotSingleTaskDataset,'_prompt_and_text',text):
        ds=AstribotSingleTaskDataset(prepared_root=tmp_path,split='train',
            pretrained_norm_stats=tmp_path/'dataset_stats.json',qwen_text_cache_dir=tmp_path,
            is_training_set=False,augment=False)
        a=ds[0];z=ds[len(ds)-1]
        assert a['video'].shape==(3,2,288,320)
        assert a['action'].shape==(16,34)
        assert a['prompt']==row['task'] and a['dataset_name']=='astribot_pnp_mix'
        assert torch.isfinite(a['action']).all() and torch.isfinite(a['video']).all()
        assert int(z['action_is_pad'].sum())==15
        assert prepared['roundtrip_max_abs']<2e-4


def test_no_training_when_called_with_preflight():
    launcher=pnp.REPO/'scripts/flux2/run_astribot_pnp_mix_imagewam_30k_8h100_20260922.sh'
    subprocess.run(['bash','-n',str(launcher)],check=True)
    assert launcher.stat().st_mode & 0o111 == 0o111
    assert not (pnp.RUN_PARENT/'pnp-mix-imagewam-s30000-seed42-r1').exists()
