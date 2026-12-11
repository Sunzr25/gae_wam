import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra.utils import instantiate

from scripts.analysis.prepare_robotwin_fastwam_16gpu_20260907 import configs, check_pair, budget, DATA_REVISION
from gae_wam.datasets.robotwin_fastwam import RetainedFrameLookup, FastwamGeoEffectProcessor
from gae_wam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDataset
from gae_wam.datasets.lerobot.target_geometry import TargetGeometrySidecar
from gae_wam.datasets.lerobot.transforms.image import VideoAugmentation


@pytest.mark.parametrize('split',['clean','all'])
def test_release_derived_config_and_instantiable_processor(split):
    pair=configs(split)
    check_pair(pair)
    for phase in ('train','val'):
        p=instantiate(pair['geoeffect']['data'][phase]['processor'])
        assert isinstance(p,FastwamGeoEffectProcessor)
    selection=pair['imagewam']['data']['train']['episode_index_filter']
    if split=='all': assert selection is None
    else: assert selection == dict(mode='periodic_prefix',period=550,keep_first=50)
    stats=pair['imagewam']['data']['train']['pretrained_norm_stats']
    if split=='clean': assert stats.endswith('dataset_stats_clean_train_nonidle.json')
    else: assert stats.endswith('robotwin2.0-fastwam/dataset_stats.json')


@pytest.mark.parametrize('key,value',[('batch_size',8),('max_steps',7100),('resume','old.pt'),('num_epochs',10)])
def test_pair_rejects_protocol_drift(key,value):
    pair=configs();pair['geoeffect'][key]=value
    with pytest.raises(AssertionError): check_pair(pair)


@pytest.mark.parametrize('seed',list(range(8)))
def test_original_rgb_and_geometric_rgb_augmentation_identical(seed):
    cfg=copy.deepcopy(configs()['imagewam']['data']['train']['video_augmentation'])
    cfg.pop('_target_'); cfg['p']=1.
    aug=VideoAugmentation(**cfg)
    torch.manual_seed(123)
    frames=torch.rand(3,2,3,32,40)
    masks=(frames[:,:,:1]>.5).float()
    K=torch.eye(3).expand(3,2,3,3).clone()
    sizes=torch.tensor([32,40]).expand(3,2,2)
    torch.manual_seed(seed); expected=aug(frames); expected_rng=torch.get_rng_state()
    torch.manual_seed(seed)
    result=aug.forward_geometry_aligned(frames,masks=masks,camera_intrinsics_cv=K,camera_image_size=sizes)
    torch.testing.assert_close(result['frames'],expected,rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),expected_rng)
    assert torch.isfinite(result['camera_intrinsics_cv']).all()


@pytest.fixture
def lookup(tmp_path):
    path=tmp_path/'nonidle.json'
    path.write_text(json.dumps({'episodes':{'0':[[0,5],[10,40]],'1':[[0,40]]}}))
    return RetainedFrameLookup(path)


@pytest.mark.parametrize('current',[0,3,4,10,20,38,39])
def test_teacher_endpoints_match_real_nonidle_loader(lookup,current):
    keep=list(range(5))+list(range(10,40))
    fake=SimpleNamespace(_nonidle_filtered_indices=keep,_nonidle_keep_indices_by_episode_pos=[keep],
                         _nonidle_raw_index_to_keep_rank={x:i for i,x in enumerate(keep)},
                         delta_indices={'rgb':[0,16],'action':list(range(16))})
    query,pad=LeRobotDataset._get_query_indices(fake,current,0)
    offsets=lookup.offsets(current,np.array([0,40]),np.array([40,80]))
    assert [current+x for x in offsets]==query['rgb']
    if current==3:
        assert query['rgb']==[3,24]  
    if current==39:
        assert query['rgb']==[39,39] and pad['rgb_is_pad'][1]


def test_removed_frame_rejected_and_unfiltered_val_preserved(lookup):
    with pytest.raises(ValueError): lookup.offsets(7,np.array([0,40]),np.array([40,80]))
    plain=RetainedFrameLookup(None)
    assert plain.offsets(3,np.array([0,40]),np.array([40,80]))==(0,16)
    assert plain.offsets(39,np.array([0,40]),np.array([40,80]))==(0,0)
    assert lookup.offsets(43,np.array([0,40]),np.array([40,80]))==(0,16)


def test_packed_masks_and_geometry_use_matching_future_without_mutating_store(lookup):
    p=instantiate(configs()['geoeffect']['data']['train']['processor'])
    p._retained_lookup=lookup
    confidence=np.arange(80,dtype=np.float32).reshape(80,1)
    masks=np.zeros((80,1,8,1),dtype=np.uint8);masks[24]=255
    source=dict(repo_id='yuanty/robotwin2.0-fastwam',revision=DATA_REVISION,index_space='original_release_frame')
    store=dict(manifest=dict(num_frames=80,num_cameras=1,width=8,height=8,source_dataset=source),
               masks=masks,valid=np.ones((80,1),dtype=np.bool_),confidence=confidence,
               episode_starts=np.array([0,40]),episode_ends=np.array([40,80]),
               source_frame_indices=None,episode_coverage=None,observation_offsets=(0,16))
    p._packed_mask_store=store
    out=p._load_packed_mask_sidecar(3,num_cameras=1,num_steps=2,height=8,width=8)
    torch.testing.assert_close(out[2],torch.tensor([[3.,24.]]))
    assert out[0][0,1].sum()==64 and store['observation_offsets']==(0,16)

    geo=object.__new__(TargetGeometrySidecar)
    geo.manifest=dict(source_dataset=source)
    geo.num_frames=80;geo.num_cameras=1;geo.observation_offsets=(0,16)
    geo.episode_starts=store['episode_starts'];geo.episode_ends=store['episode_ends']
    geo.episode_geometry_valid=np.ones(2,dtype=np.bool_);geo.image_sizes_hw=np.array([[8,8]])
    K=np.broadcast_to(np.eye(3),(80,1,3,3)).copy()
    T=np.broadcast_to(np.eye(4),(80,1,4,4)).copy();T[:,0,0,3]=np.arange(80)
    geo.arrays=dict(intrinsics=K,world_to_camera=T,view_valid=np.ones((80,1),dtype=np.bool_))
    p._geometry_sidecar=geo
    result=p._load_target_geometry(3,num_cameras=1,num_steps=2,height=8,width=8)
    torch.testing.assert_close(result.world_to_camera_cv[0,:,0,3],torch.tensor([3.,24.]))
    assert geo.observation_offsets==(0,16)


def test_old_v3_teacher_cannot_silently_be_reused():
    p=instantiate(configs()['geoeffect']['data']['train']['processor'])
    with pytest.raises(ValueError,match='provenance'): p._check_source({})
    with pytest.raises(ValueError,match='provenance'):
        p._check_source({'source_dataset':dict(repo_id='lerobot/robotwin_unified',revision=DATA_REVISION,index_space='original_release_frame')})


def test_budget_is_computed_after_filtering_and_episode_split():
    lengths=[40]*1100
    ranges={str(i):[[0,5],[10,40]] for i in range(1100)}
    all_result=budget(lengths,ranges,'all');clean_result=budget(lengths,ranges,'clean')
    assert all_result['selected_episodes']==1100
    assert clean_result['selected_episodes']==100
    assert clean_result['train_episodes']==99 and clean_result['val_episodes']==1
    assert clean_result['train_windows']==99*35 and clean_result['val_windows']==40
    assert clean_result['optimizer_steps']==50
    with pytest.raises(ValueError): budget(lengths,{},'clean')
    with pytest.raises(ValueError): budget(lengths,{str(i):[] for i in range(1100)},'clean')
