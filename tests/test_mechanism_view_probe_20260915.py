import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.analysis.run_mechanism_view_probe_20260915 import (
    CAM_FIELDS, LOCK, ROOT, camera_candidates, camera_pose, reserve, scale_controls, selected,
)


def test_all_80_states_have_two_official_camera_only_variants():
    lock=json.loads(LOCK.read_text())
    classification=json.loads((ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json').read_text())
    for r in lock['states']:
        vs=camera_candidates(r['identity'],classification)
        assert len(vs)==2 and vs[0]['config_id']!=vs[1]['config_id']
        assert all(v['config_name'].endswith('_initstate_0') for v in vs)


def test_camera_producer_is_normalized_like_mujoco_xml_and_fields_restored():
    class Fake:
        def _setup_camera(self,arena):
            arena.set_camera('agentview',[1,2,3],[.5,.5,.5,.51])
    obj=Fake()
    for k in CAM_FIELDS:setattr(obj,k,0)
    result=camera_pose(SimpleNamespace(env=obj),dict(zip(CAM_FIELDS,[20,15,1.,0,0])))
    assert np.linalg.norm(result['quat'])==pytest.approx(1.)
    assert all(getattr(obj,k)==0 for k in CAM_FIELDS)


def test_controller_physical_scaling_clipping_and_units():
    c=dict(input_min=[-1]*6,input_max=[1]*6,output_min=[-.05]*3+[-.5]*3,output_max=[.05]*3+[.5]*3)
    a=np.array([[2,-2,.5,2,-2,.5,1.]])
    np.testing.assert_allclose(scale_controls(a,c),[[.05,-.05,.025,.5,-.5,.25]])


def test_no_duplicate_attempts_or_budget_overrun(tmp_path):
    p=tmp_path/'ledger.json'
    p.write_text(json.dumps(dict(action_queries={})))
    reserve(tmp_path,'action_queries','state/method/nominal')
    with pytest.raises(ValueError,match='already recorded'):
        reserve(tmp_path,'action_queries','state/method/nominal')
    p.write_text(json.dumps(dict(action_queries={str(i):{} for i in range(960)})))
    with pytest.raises(ValueError,match='Budget'):
        reserve(tmp_path,'action_queries','new')


def test_pilot_and_remaining_are_disjoint_and_complete():
    p=json.loads(LOCK.read_text())
    assert len(selected(p,'pilot'))==8 and len(selected(p,'remaining'))==72
    a={r['identity']['identity_id'] for r in selected(p,'pilot')}
    b={r['identity']['identity_id'] for r in selected(p,'remaining')}
    assert not a&b and len(a|b)==80
