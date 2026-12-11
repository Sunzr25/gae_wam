import copy

import pytest

from scripts.analysis.prepare_robotwin_full50_pair_20260907 import configs, check_pair, sidecar_blockers


@pytest.fixture(scope='module')
def pair():
    return configs()


def test_shared_config_is_matched(pair):
    assert check_pair(pair)


@pytest.mark.parametrize('change', ['mask', 'release', 'task49', 'augmentation', 'agreement', 'batch'])
def test_reject_protocol_drift(pair, change):
    p=copy.deepcopy(pair);c=p['geoeffect']
    if change=='mask': c['model']['mask_enabled']=True
    elif change=='release': c['resume']='/released/model.pt'
    elif change=='task49': c['data']['train']['episode_index_filter']['task_indices'].pop()
    elif change=='augmentation': c['data']['train']['video_augmentation']['rotate']={'degrees':5}
    elif change=='agreement': c['model']['geometric_effect']['alignment']['agreement_weight']=0
    elif change=='batch': c['batch_size']=16
    with pytest.raises(AssertionError): check_pair(p)


def test_missing_sidecars_block_method(pair, tmp_path, monkeypatch):
    import scripts.analysis.prepare_robotwin_full50_pair_20260907 as audit
    p=copy.deepcopy(pair['geoeffect'])
    for key in ['mask_sidecar_dir','geometry_sidecar_dir']:
        p['data']['train']['processor'][key]=str(tmp_path/key)
    monkeypatch.setattr(audit,'SIDE_AUDIT',tmp_path/'absent.json')
    assert len(sidecar_blockers(p))==3


@pytest.mark.parametrize('filtered', [False, True])
def test_row_first_exactly_matches_legacy_query(filtered):
    from types import SimpleNamespace
    import torch
    from gae_wam.datasets.robotwin_full50 import query_selected_rows
    data={'action':[torch.arange(14).float()+i for i in range(4)],
          'observation.state':[torch.arange(14).float()-i for i in range(4)]}
    class Rows:
        def __getitem__(self, indices):
            assert isinstance(indices,list), 'Must not load an entire column'
            return {k:[v[i] for i in indices] for k,v in data.items()}
    mapping={100+i:i for i in range(4)} if filtered else None
    selected=[0,2,2,3];absolute=[i+100 for i in selected] if filtered else selected
    ds=SimpleNamespace(meta=SimpleNamespace(video_keys=['rgb']),
        _absolute_to_relative_idx=mapping,hf_dataset=Rows())
    result=query_selected_rows(ds,{'action':absolute,'observation.state':absolute,'rgb':absolute})
    assert set(result)==set(data)
    for key in data:
        assert torch.equal(result[key],torch.stack([data[key][i] for i in selected]))
