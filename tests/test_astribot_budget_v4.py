from scripts.data.prepare_astribot_budget_v4 import balanced_subset, QUOTAS
from scripts.mask import generate_astribot_cached_masks as cached


def test_budget_is_1700_with_completed_profiles_unchanged():
    assert sum(QUOTAS.values())==1700
    assert QUOTAS['basketball']==500 and QUOTAS['pnp']==800


def test_balanced_subset_is_deterministic_and_outcome_independent():
    rows=[{'root':r,'episode_index':i,'quality':'bad'} for r in ['a','b','c'] for i in range(10)]
    a=balanced_subset(rows,8,42)
    b=balanced_subset([{**r,'quality':'good'} for r in reversed(rows)],8,42)
    assert [(r['root'],r['episode_index']) for r in a]==[(r['root'],r['episode_index']) for r in b]
    counts=[sum(x['root']==r for x in a) for r in ['a','b','c']]
    assert max(counts)-min(counts)<=1


def test_cached_annotator_preserves_call_and_closes_on_failure(monkeypatch):
    from types import SimpleNamespace
    class Predictor:
        def __init__(self):
            self.calls=[]
            self._all_inference_states={'s':{'state':{'input_batch':SimpleNamespace(
                img_batch=SimpleNamespace(thread=SimpleNamespace(join=lambda:None),exception=None))}}}
        def handle_request(self,request):
            self.calls.append(request['type'])
            return {'session_id':'s'}
    backend=Predictor()
    def fake(predictor, value, *, threshold):
        assert value==42 and threshold==.5
        predictor.handle_request({'type':'start_session','resource_path':'window'})
        raise ValueError('probe')
    monkeypatch.setattr(cached,'original_annotate',fake)
    import pytest
    with pytest.raises(ValueError,match='probe'):
        cached.annotate_cached(backend,42,threshold=.5)
    assert backend.calls==['start_session','close_session']
