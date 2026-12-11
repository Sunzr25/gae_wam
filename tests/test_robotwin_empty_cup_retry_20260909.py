import numpy as np

from scripts.data.retry_robotwin_empty_cup_20260909 import retry_episodes, accept_recovered_views
from scripts.geometry.export_robotwin2_official_raw import RAW_CAMERA_NAMES


def test_retry_targets_only_excluded_cup_episodes_once():
    ledger = [dict(task='place_empty_cup',source_episode=ep) for ep in [8,1,8,16]]
    ledger += [dict(task='lift_pot',source_episode=22)]
    episodes = retry_episodes(ledger)
    assert episodes == [1,8,16]
    shards = [episodes[i::8] for i in range(8)]
    assert sorted(ep for shard in shards for ep in shard) == episodes


def test_only_passing_retry_camera_is_recovered_and_existing_views_unchanged():
    a = dict(masks=np.zeros((2,3,4,1),np.uint8),valid=np.zeros((2,3),bool),
        confidence=np.zeros((2,3),np.float16),processed=np.array([[True,False,False]]),
        excluded=np.array([[False,True,True]]))
    a['masks'][:,0] = 17; a['valid'][:,0] = True; a['confidence'][:,0] = .75
    replay = {f'observation/{cam}/target_mask':np.ones((3,4,8),np.uint8) for cam in RAW_CAMERA_NAMES}
    checks = {cam:dict(status='PASS' if i < 2 else 'FAIL') for i,cam in enumerate(RAW_CAMERA_NAMES)}
    assert accept_recovered_views(a,0,0,2,replay,checks,4,8) == [1]
    assert a['processed'].tolist() == [[True,True,False]]
    assert a['excluded'].tolist() == [[False,False,True]]
    assert (a['masks'][:,0] == 17).all() and (a['confidence'][:,0] == .75).all()
    assert not a['valid'][:,2].any() and not a['masks'][:,2].any()
