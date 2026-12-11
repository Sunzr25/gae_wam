"""CPU-only synthetic metadata/video fixtures, never an experimental rollout."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.analysis import prepare_figure3_candidates as f


def record(arm):
    p=f.AUDIT/'runs'/arm/f.HISTORICAL/'record.json'
    r=json.loads(p.read_text());r['_evaluation_seed']=42;r['_inference_steps']=10
    return r


def test_real_a_pair_metadata():
    assert not f.compare_a_records(record('imagewam'),record('geoeffect'))


@pytest.mark.parametrize('field,value', [('demo_frame_index',99),('temporal_horizon',12),('initial_state_index',0),('phase','contact_onset')])
def test_a_cross_snapshot_or_horizon_rejected(field,value):
    a,b=record('imagewam'),record('geoeffect');b['identity'][field]=value
    assert f.compare_a_records(a,b)


def test_a_wrong_checkpoint_and_seed():
    a,b=record('imagewam'),record('geoeffect')
    b['checkpoint']=a['checkpoint']
    assert f.compare_a_records(a,b)
    b=record('geoeffect');b['_evaluation_seed']=43
    assert f.compare_a_records(a,b)


def pair_row():
    return dict(suite='libero_spatial',original_task_id=1,config_id=11,config_name='name',axis='Camera Viewpoints',
        evaluation_seed=42,trial=0,initial_state_fingerprint='known-test-initial-state',instruction='instruction',
        source_status='verified',protocol={'horizon':16},model={'context':512},success=True)


@pytest.mark.parametrize('field,value',[('evaluation_seed',43),('initial_state_fingerprint','different'),('config_id',12),('instruction',None),('source_status','quarantine')])
def test_b_pair_constraints(field,value):
    a,b=pair_row(),pair_row();b[field]=value
    assert f.pair_b(a,b)


def test_success_four_categories_and_unknown():
    groups=[f.outcome_group(i,e) for i in [True,False] for e in [True,False]]
    assert set(groups)==set(f.GROUPS)
    assert f.outcome_group(None,True)=='unknown_outcome'
    r=dict(trial_ids=[0,1],success_episodes=[1],failure_episodes=[0],successes=1,total_episodes=2)
    assert f.outcome(r,0) is False and f.outcome(r,1) is True
    r['success_episodes']=[0,1]
    assert f.outcome(r,0) is None


def test_roi_common_union_and_bounds():
    a=np.zeros((224,224),np.uint8);b=a.copy();a[0:10,0:10]=1;b[210:,210:]=1
    roi,_=f.shared_roi(a,b,224,224);f.validate_roi(roi,224,224)
    assert roi==[0,0,224,224]
    a[:]=0;b[:]=0;assert f.shared_roi(a,b,224,224)[0]==[0,0,224,224]
    with pytest.raises(AssertionError):f.validate_roi([-1,0,40,20],224,224)


def test_termination_never_repeats_last_frame():
    targets,plans,mode=f.aligned_frames([3,9],slots=5)
    assert targets==[0,2,4,6,8]
    assert plans[0]==[0,2,None,None,None]
    assert mode=='video_frame_only'
    t,p,m=f.aligned_frames([3,5],[[30,31,32],[30,31,32,33,34]],5)
    assert p[0]==[0,1,2,None,None] and m=='recorded_control_step'
    with pytest.raises(AssertionError):f.aligned_frames([3,2],[[0,1],[0,1]])


def test_exact_video_frame_decode_cpu(tmp_path):
    import cv2
    cv2.setNumThreads(1)
    path=tmp_path/'synthetic_fixture_not_experiment.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),8,(32,32))
    assert writer.isOpened()
    for level in [0,40,80,120,160]:writer.write(np.full((32,32,3),level,np.uint8))
    writer.release()
    result=f.decode_frames(path,[0,2,4])
    assert list(result)==[0,2,4]
    assert abs(np.asarray(result[2]).mean()-80)<3


def test_diversity_and_seed_reproducibility():
    rows=[]
    for task in range(4):
        for seed in [42,43,44]:
            for config in range(3):
                rows.append(dict(case_id=f'{task}-{seed}-{config}',formal_eligible=True,suite='libero_10',original_task_id=task,
                    config_id=config,trial=0,evaluation_seed=seed,usable_visual_candidate=False,axis='Camera Viewpoints',outcome_group='effect_only_success'))
    a=f.select_b(rows,8,0,2,20260913);b=f.select_b(list(reversed(rows)),8,0,2,20260913)
    assert [x['case_id'] for x in a]==[x['case_id'] for x in b]
    assert len({(x['original_task_id'],x['config_id']) for x in a})==len(a)
    assert all(sum(r['original_task_id']==t for r in a)<=2 for t in range(4))


def test_nonempty_output_refused_before_work(tmp_path):
    (tmp_path/'keep.txt').write_text('preserve')
    cmd=[sys.executable,str(Path(f.__file__)), '--output',str(tmp_path)]
    result=subprocess.run(cmd,capture_output=True,text=True)
    assert result.returncode!=0 and 'Refusing nonempty output' in result.stderr
    assert (tmp_path/'keep.txt').read_text()=='preserve'


def test_b_keeps_non_camera_axes():
    axes=['Camera Viewpoints','Background Textures','Language Instructions','Light Conditions',
          'Objects Layout','Robot Initial States','Sensor Noise']
    rows=[]
    for task in range(20):
        for i,axis in enumerate(axes):
            rows.append(dict(case_id=f'{task}-{i}',formal_eligible=True,suite='libero_10',original_task_id=task,
                config_id=i,trial=0,evaluation_seed=42,usable_visual_candidate=False,axis=axis,outcome_group='effect_only_success'))
    selected=f.select_b(rows,20,0,2,20260913)
    assert len(selected)==20 and {r['axis'] for r in selected}==set(axes)
    assert sum(r['axis']=='Camera Viewpoints' for r in selected)==14


def test_no_model_or_simulator_imports():
    import ast
    tree=ast.parse(Path(f.__file__).read_text());imports=[]
    for n in ast.walk(tree):
        if isinstance(n,ast.Import):imports.extend(a.name for a in n.names)
        if isinstance(n,ast.ImportFrom):imports.append(n.module or '')
    assert not any(x.split('.')[0] in ['torch','transformers','mujoco','robosuite','libero'] for x in imports)
    assert f.prediction_evidence()['mode']=='full_sample_from_noise'


@pytest.mark.parametrize('duplicate,expected_reason',[(True,'ambiguous_duplicate_or_retry'),(False,'missing_pair')])
def test_duplicate_or_missing_b_never_cherry_picked(monkeypatch,duplicate,expected_reason):
    a=pair_row();a.update(method='imagewam',task='test task',source_result='fixture',success=False)
    b=copy.deepcopy(a);b.update(method='geoeffect',success=True)
    rows=[a,a,b] if duplicate else [a]
    monkeypatch.setattr(f,'load_b_source',lambda *args:(rows,[]))
    pairs,audit=f.inventory_b([{'status':'verified'}],[],1)
    assert len(pairs)==1 and not pairs[0]['formal_eligible']
    assert expected_reason in pairs[0]['problems']
    assert audit['pair_count']==0 and audit['four_categories_sum_check']
    assert f.select_b(pairs,20,4,2,1)==[]
