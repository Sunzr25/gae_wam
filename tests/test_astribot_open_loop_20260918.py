import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis.astribot_open_loop_metrics_20260918 import (
    errors, summarize, rotations, angles, validate_commands, combine,
)
from scripts.analysis.astribot_open_loop_20260918 import source_paths, write, collect, PROFILES, METHODS


def commands(n=20):
    value=np.zeros((n,34),dtype=np.float64)
    for p in (0,9,19):value[:,p+3:p+9]=[1,0,0,0,1,0]
    value[:,[18,28]]=50
    return value


def selected(rows,horizon=1,subset='all',arm='both'):
    return next(r for r in rows if (r['horizon'],r['subset'],r['arm'])==(horizon,subset,arm))


def test_perfect_predictions_tail_mask_and_empty_motion():
    gt=commands(3);frames=np.arange(3)
    pred=np.broadcast_to(gt[0],(3,16,34)).copy()
    values=errors(pred,gt,gt,frames);rows=summarize(values)
    assert values['valid'].sum()==6
    assert selected(rows)['joint_pct']==100
    assert selected(rows,'all16')['N']==6
    assert selected(rows,16)['N']==0 and selected(rows,16)['joint_pct'] is None
    assert selected(rows,1,'moving')['N']==0
    assert selected(rows,1,'low_motion')['N']==3


def test_time_alignment_is_command_t_not_t_plus_one():
    gt=commands();gt[:,9]=np.arange(len(gt))*.01
    pred=np.broadcast_to(gt[:16],(1,16,34)).copy()
    values=errors(pred,gt,gt,[0])
    assert np.max(values['position_cm'])<1e-10
    assert values['moving'].tolist()==[True]


@pytest.mark.parametrize('delta,expected',[(.005,100),(.03,0)])
def test_physical_cm_threshold_and_both_arm_joint(delta,expected):
    gt=commands();pred=np.broadcast_to(gt[0],(1,16,34)).copy();pred[...,9]+=delta
    rows=summarize(errors(pred,gt,gt,[0]))
    assert selected(rows)['position_2cm_pct']==expected
    assert selected(rows,arm='right')['joint_pct']==100
    assert selected(rows)['N']==1 


def test_rotation_is_geodesic_row6d():
    gt=commands();pred=np.broadcast_to(gt[0],(1,16,34)).copy()
    pred[...,12:18]=[0,-1,0,1,0,0]
    rows=summarize(errors(pred,gt,gt,[0]))
    assert selected(rows,arm='left')['rotation_deg_mean']==pytest.approx(90)
    assert selected(rows)['rotation_10deg_pct']==0
    assert rotations(np.array([1.,0,0,0,1,0]))[1]


@pytest.mark.parametrize('invalid',[np.nan,np.inf])
def test_invalid_predictions_count_as_incorrect_not_dropped(invalid):
    gt=commands();pred=np.broadcast_to(gt[0],(2,16,34)).copy();pred[0]=invalid
    with np.errstate(invalid='ignore',divide='ignore'):
        rows=summarize(errors(pred,gt,gt,[0,1]))
    row=selected(rows)
    assert row['N']==2 and row['joint_pct']==50 and row['invalid_predictions']==1


def test_gripper_range_not_silently_clipped():
    gt=commands();pred=np.broadcast_to(gt[0],(1,16,34)).copy();pred[...,18]=105
    row=selected(summarize(errors(pred,gt,gt,[0])))
    assert row['gripper_out_of_range']==1 and row['gripper_10_pct']==0


def test_motion_labels_independent_of_model_output():
    gt=commands();gt[8:,18]=80
    a=np.broadcast_to(gt[0],(1,16,34)).copy();b=a.copy();b[...,9]=100
    va=errors(a,gt,gt,[0]);vb=errors(b,gt,gt,[0])
    assert va['moving'].tolist()==vb['moving'].tolist()==[True]


def test_command_rotation_validation_and_frame_identity():
    gt=commands();bad=gt.copy();bad[:,12:18]=0
    with pytest.raises(ValueError,match='rotation'):validate_commands(bad)
    pred=np.broadcast_to(gt[0],(2,16,34))
    with pytest.raises(ValueError,match='Duplicate'):errors(pred,gt,gt,[1,1])
    with pytest.raises(ValueError,match='out-of-range'):errors(pred,gt,gt,[-1,2])


def test_aggregate_denominators_equal_episode_sum():
    gt=commands();pred=np.broadcast_to(gt[0],(2,16,34))
    a=errors(pred,gt,gt,[0,1]);b=errors(pred,gt,gt,[18,19])
    agg=selected(summarize(combine([a,b])),'all16')
    assert agg['N']==35 and agg['joint_correct']==35


def test_source_paths_keep_root_and_original_episode_identity():
    p,v=source_paths(dict(root='/dataset/root2',episode_index=1002))
    assert str(p)=='/dataset/root2/data/chunk-001/episode_001002.parquet'
    assert 'images_dict.left.rgb' in str(v[1])


def test_json_output_refuses_overwrite_and_nonfinite(tmp_path):
    p=tmp_path/'report.json';write(p,{'test':1},True)
    with pytest.raises(FileExistsError):write(p,{'test':2},True)
    assert json.loads(p.read_text())=={'test':1}
    with pytest.raises(ValueError):write(tmp_path/'bad.json',{'test':float('nan')},True)


def test_worker_uses_current_observation_and_shared_seed():
    source=(Path(__file__).resolve().parents[1]/'scripts/analysis/astribot_open_loop_20260918.py').read_text()
    assert 'policy.seed = EVALUATION_SEED + offset + frame' in source
    assert "obs = dict(state=state[frame], images=images, prompt=record['task']" in source
    assert "result = policy.infer(obs)" in source
    assert 'astribot_sdk' not in source and 'env.step(' not in source


@pytest.fixture
def completed_pilot(tmp_path):
    jobs={};gt=commands();frames=np.array([0,10,4]);frames.sort()
    prediction=np.broadcast_to(gt[0],(3,16,34)).copy()
    value=errors(prediction,gt,gt,frames)
    for profile in PROFILES:
        for method in METHODS:
            job=f'{profile}_{method}';jobs[job]=dict(profile=profile,method=method,frames=20)
            folder=tmp_path/'pilot'/job;folder.mkdir(parents=True)
            np.savez(folder/'episode.npz',frame_indices=frames,prediction_seed=frames+20260918,
                     recorded_state=gt,demonstrated_command=gt,valid=value['valid'],moving=value['moving'])
            metrics=[dict(profile=profile,method=m,**r) for m in (method,'hold_current_state') for r in summarize(value)]
            write(folder/'summary.json',dict(complete=True,frames=3,episodes=1,invalid_predictions=0,
                wall_seconds=1,load_seconds=.5,inference_seconds_mean=.1,inference_seconds_p95=.1,
                peak_gpu_allocated_gib=10,metrics=metrics),True)
    write(tmp_path/'manifest.json',dict(jobs=jobs,protocol={}),True)
    return tmp_path


def test_full_collection_outputs_unique_hold_baselines_and_browser(completed_pilot):
    import csv
    root=completed_pilot;collect(root,'pilot')
    report=json.loads((root/'pilot/validation_report.json').read_text())
    assert report['matched_frame_seed_and_gt'] and len(report['jobs'])==8
    rows=list(csv.DictReader((root/'pilot/all_metrics.csv').open()))
    assert len(rows)==4*3*45
    assert report['comparison'][0]['hold_joint_pct']==100
    assert (root/'pilot/index.html').is_file()


def test_collection_rejects_seed_mismatch(completed_pilot):
    root=completed_pilot;p=root/'pilot/basketball_geoeffect/episode.npz'
    with np.load(p) as z:values={k:z[k].copy() for k in z.files}
    values['prediction_seed'][0]+=1;np.savez(p,**values)
    with pytest.raises(ValueError,match='Unmatched prediction_seed'):collect(root,'pilot')
    assert not (root/'pilot/validation_report.json').exists()


def test_deployment_kwargs_match_all_eight_actual_frozen_flux_factories():
    import ast
    import yaml
    from scripts.deployment.astribot_imagewam_policy import deployment_config
    from scripts.analysis.astribot_open_loop_20260918 import RUNS
    for profile in PROFILES:
        for method in METHODS:
            run=RUNS/f'{profile}-{method}-s30000-seed42-r2'
            tree=ast.parse((run/'code/src/gae_wam/runtime.py').read_text())
            func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='create_imagewam_flux2_klein')
            accepted={a.arg for a in func.args.args+func.args.kwonlyargs}
            deployed=deployment_config(yaml.safe_load((run/'config.yaml').read_text()))
            assert set(deployed)-{'_target_'}<=accepted
