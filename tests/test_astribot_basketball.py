import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from gae_wam.datasets.astribot_basketball import (
    encode_actions, decode_actions, rotation_6d, rotation_matrix,
    compose_rgb, BasketballProcessor, POSE_STARTS, AstribotBasketballDataset,
)


def poses(n=17):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n,34)) * .1
    for s in POSE_STARTS:
        x[:,s+3:s+9] = rotation_6d(Rotation.random(n, random_state=rng).as_matrix())
    x[:,[18,28]] = rng.uniform(0,100,(n,2))
    return x


def test_rotation_rows_not_columns():
    r = Rotation.from_euler('xyz',[.2,.4,.7]).as_matrix()
    np.testing.assert_allclose(rotation_matrix(r[:2].ravel()), r, atol=1e-12)


def test_full_wire_roundtrip_and_fixed_anchor():
    x = poses()
    a = encode_actions(x[1:], x[0])
    np.testing.assert_allclose(decode_actions(a, x[0]), x[1:], atol=4e-6)
    for s in POSE_STARTS:
        np.testing.assert_allclose(a[:,s:s+3], x[1:,s:s+3]-x[0,s:s+3], atol=1e-7)
    np.testing.assert_allclose(a[:,[18,28,29,30]], x[1:,[18,28,29,30]], atol=4e-6)
    assert not np.allclose(a[1:,0:3], np.diff(x[1:,0:3], axis=0))


@pytest.mark.parametrize('bad',[np.nan,np.inf])
def test_reject_nonfinite(bad):
    x=poses();x[1,0]=bad
    with pytest.raises(ValueError): encode_actions(x[1:],x[0])


def test_reject_wrong_dimension_and_degenerate_rotation():
    x=poses()
    with pytest.raises(ValueError): encode_actions(x[1:,:31],x[0,:31])
    x[1,3:9]=0
    with pytest.raises(ValueError): encode_actions(x[1:],x[0])


def test_view_order_and_aspect_preserving_padding():
    h=np.full((720,1280,3),(255,0,0),np.uint8)
    l=np.full((360,640,3),(0,255,0),np.uint8)
    r=np.full((360,640,3),(0,0,255),np.uint8)
    out=compose_rgb(h,l,r)
    assert out.shape==(288,320,3)
    assert tuple(out[100,100])==(255,0,0)
    assert tuple(out[240,80])==(0,255,0)
    assert tuple(out[240,240])==(0,0,255)
    assert not out[:6].any()


def test_normalization_and_absolute_deployment_roundtrip(tmp_path):
    x=poses();a=encode_actions(x[1:],x[0])
    stats={}
    for k,v in [('action',a),('state',x)]:
        stats[k]={'default':{'global_min':v.min(0).tolist(),'global_max':v.max(0).tolist(),
                            'global_q01':v.min(0).tolist(),'global_q99':v.max(0).tolist()}}
    p=tmp_path/'stats.json';p.write_text(json.dumps(stats))
    processor=BasketballProcessor(p)
    b=processor.normalize(a,x[:1])
    assert torch.isfinite(b['action']).all()
    np.testing.assert_allclose(processor.absolute_commands(b['action'],x[0]),x[1:],atol=2e-5)


def test_dataset_padding_current_state_only_and_no_mask(tmp_path):
    x=poses(20);a=encode_actions(x,x[0])
    stats={k:{'default':{'global_min':v.min(0).tolist(),'global_max':v.max(0).tolist(),
                        'global_q01':v.min(0).tolist(),'global_q99':v.max(0).tolist()}}
           for k,v in [('state',x),('action',a)]}
    (tmp_path/'stats.json').write_text(json.dumps(stats))
    np.savez(tmp_path/'state.npz',state=x,command=x)
    np.save(tmp_path/'rgb.npy',np.full((20,288,320,3),127,np.uint8))
    (tmp_path/'train.json').write_text(json.dumps([{'frames':20,'state_action_file':'state.npz','rgb_file':'rgb.npy'}]))
    d=AstribotBasketballDataset(tmp_path,'train',tmp_path/'stats.json',tmp_path,augment=False)
    d._text=(torch.zeros(512,4),torch.ones(512,dtype=torch.bool))
    original=d[0]
    d.arrays[0][0][1:]=poses(19)*2
    changed=d[0]
    assert torch.equal(original['proprio'],changed['proprio'])
    assert torch.equal(original['action'],changed['action'])
    assert original['proprio'].shape==(1,34)
    assert original['video'].shape==(3,2,288,320)
    assert 'mask_video' not in original and 'target_masks' not in original
    last=d[19]
    assert (~last['action_is_pad']).sum()==1
    assert torch.isfinite(last['action']).all()
