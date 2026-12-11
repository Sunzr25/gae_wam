"""CPU-only direct method contrasts from existing final rollout JSON files."""
import ast
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import binomtest

from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'artifacts/reports/geoeffect_grounding_paired_20260907/B_paired_statistics'
METHODS = ['2D+3D','DirectAlign','2D-only','ImageWAM']
EXPECTED = {'LIBERO':{42:[982,972,983,980],43:[976,982,970,977]},
            'LIBERO-Plus':{42:[8152,8100,8065,8078],43:[8156,8127,8107,8023]}}
AXES = {'Background Textures':1076,'Camera Viewpoints':1599,'Language Instructions':1537,
        'Light Conditions':1142,'Objects Layout':1525,'Robot Initial States':1550,'Sensor Noise':1601}


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def unique(rows):
    out={}
    for row in rows:
        key=(row['benchmark'],row['suite'],row['original_task_id'],row['config_id'],row['evaluation_seed'],row['trial'])
        if key in out: raise ValueError(f'duplicate key: {key}')
        out[key]=row
    return out


def paired(m,c):
    if set(m)!=set(c):raise ValueError('missing key between arms')
    out=[]
    for key in sorted(m):
        a,b=m[key],c[key]
        for field in ['initial_state_fingerprint','instruction','perturbation','config_name']:
            if a[field]!=b[field]:raise ValueError(f'pair mismatch {field}: {key}')
        out.append(dict(a,M=int(a['success']),C=int(b['success'])))
    return out


def cluster_counts(rows):
    groups=defaultdict(lambda:[0,0,0])
    for r in rows:
        g=groups[(r['suite'],r['original_task_id'])]
        g[0]+=r['M']-r['C'];g[1]+=1;g[2]+=r['M']
    return groups


def statistics(rows, samples=20000, bootstrap_seed=20260907):
    groups=cluster_counts(rows); rng=np.random.default_rng(bootstrap_seed)
    numerator=np.zeros(samples);denominator=np.zeros(samples)
    for suite in sorted({k[0] for k in groups}):
        a=np.array([groups[k][:2] for k in sorted(groups) if k[0]==suite])
        draw=rng.integers(0,len(a),size=(samples,len(a)))
        numerator+=a[draw,0].sum(1);denominator+=a[draw,1].sum(1)
    lo,hi=np.percentile(100*numerator/denominator,[2.5,97.5])
    counts=Counter((r['M'],r['C']) for r in rows)
    n11,n10,n01,n00=[counts[k] for k in [(1,1),(1,0),(0,1),(0,0)]]
    p=binomtest(n10,n10+n01,.5,alternative='two-sided').pvalue if n10+n01 else 1.
    return dict(N=len(rows),M_success=n11+n10,C_success=n11+n01,n11=n11,n10=n10,n01=n01,n00=n00,
                delta_pp=100*(n10-n01)/len(rows),ci_low_pp=float(lo),ci_high_pp=float(hi),
                mcnemar_exact_p=float(p),clusters=len(groups),bootstrap_samples=samples,bootstrap_seed=bootstrap_seed)


def holm(ps):
    order=np.argsort(ps);out=np.zeros(len(ps));previous=0.
    for i,j in enumerate(order):
        previous=max(previous,min(1.,float(ps[j])*(len(ps)-i)));out[j]=previous
    return out.tolist()


def task_map(path):
    tree=ast.parse(path.read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                and any(getattr(t,'id','')=='libero_task_map' for t in n.targets))


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT,help='New, non-existing output directory')
    OUT=parser.parse_args().output
    if OUT.exists():raise FileExistsError(f'Output exists; preserve it: {OUT}')
    OUT.mkdir(parents=True)
    base=task_map(ROOT/'third_party/LIBERO/libero/libero/benchmark/libero_suite_task_map.py')
    classification=json.loads((ROOT/'third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json').read_text())
    table=list(csv.DictReader((ROOT/'artifacts/reports/libero_completed_seeds42_43_44_20260906/overall.csv').open()))
    sources=[];arms={};inference={};protocols={};raw_rows=[]
    protocol_keys=['num_trials','trial_start','num_steps_wait','replan_steps','binarize_gripper','use_action_ensembler',
                   'action_horizon','num_inference_steps','sigma_shift','text_cfg_scale','negative_prompt','rand_device',
                   'tiled','mask_provider','action_mode','target3d_runtime']
    for item in table:
        seed=int(item['evaluation_seed']);benchmark=item['benchmark'];method=item['method']
        if seed not in [42,43] or method not in METHODS:continue
        directory=Path(item['summary']).parent
        summary=json.loads((directory/'summary.json').read_text())
        model=yaml.safe_load((directory/'model_overrides.yaml').read_text())
        manager=yaml.safe_load((directory/'manager_config.yaml').read_text())
        evaluation=manager['EVALUATION']
        protocol={k:evaluation.get(k) for k in protocol_keys}
        protocol['eval_num_inference_steps']=manager.get('eval_num_inference_steps')
        group=(benchmark,seed)
        if group in inference and model!=inference[group]:raise ValueError(f'inference differs {group}/{method}')
        if group in protocols and protocol!=protocols[group]:raise ValueError(f'protocol differs {group}/{method}: '+str([(k,protocol[k],protocols[group][k]) for k in protocol if protocol[k]!=protocols[group][k]]))
        inference[group]=model;protocols[group]=protocol
        results=_load_results(directory);rows=[];fingerprints=set()
        for (suite,config_id),r in sorted(results.items()):
            trials=r['trial_ids']; expected_trials=25 if benchmark=='LIBERO' else 1
            if trials!=list(range(expected_trials)) or r['evaluation_seed']!=seed:raise ValueError('trial/seed mismatch')
            if r['total_episodes']!=expected_trials:raise ValueError('wrong rollout count')
            success=_read_success_vector(r,trials)
            init=r['initial_state_fingerprints']
            if len(init)!=expected_trials or not all(init):raise ValueError('missing initial state identity')
            if benchmark=='LIBERO-Plus':
                label=classification[suite][config_id];name=label['name'];axis=label['category']
                matches=[i for i,n in enumerate(base[suite]) if name.lower()==n.lower() or name.lower().startswith(n.lower()+'_')]
                if len(matches)!=1:raise ValueError(f'original task mapping ambiguous: {name}')
                original=matches[0]
            else:original=config_id;name=base[suite][original];axis='Standard'
            for field in ['action_horizon','replan_steps','action_mode','mask_provider']:
                if r.get(field)!=evaluation.get(field):raise ValueError(f'result protocol mismatch {field}')
            fingerprints.add(r.get('checkpoint_fingerprint'))
            for i,trial in enumerate(trials):
                rows.append(dict(benchmark=benchmark,method=method,suite=suite,original_task_id=original,
                                 original_task_name=base[suite][original],config_id=config_id,config_name=name,
                                 perturbation=axis,evaluation_seed=seed,trial=trial,initial_state_fingerprint=init[i],
                                 instruction=r['task_description'],success=int(success[i]),source_result=r['_result_path']))
        if len(fingerprints)!=1 or None in fingerprints:raise ValueError('checkpoint identity inconsistent')
        expected=EXPECTED[benchmark][seed][METHODS.index(method)]
        if sum(r['success'] for r in rows)!=expected:raise ValueError(f'marginal regression mismatch {group}/{method}')
        if benchmark=='LIBERO-Plus' and dict(Counter(r['perturbation'] for r in rows))!=AXES:raise ValueError('axis denominators differ')
        if benchmark=='LIBERO' and set(Counter(r['suite'] for r in rows).values())!={250}:raise ValueError('suite denominators differ')
        arms[(benchmark,seed,method)]=unique(rows);raw_rows+=rows
        ckpt=Path(summary['ckpt']);run=ckpt.parents[2]
        config=yaml.safe_load((run/'config.yaml').read_text())
        sources.append(dict(benchmark=benchmark,evaluation_seed=seed,method=method,training_seed=config['seed'],
                            run=str(run),checkpoint=str(ckpt),checkpoint_fingerprint=next(iter(fingerprints)),
                            checkpoint_step=34720,summary=str(directory/'summary.json'),inference_model=model,
                            inference_protocol=protocol,training_config=str(run/'config.yaml'),successes=expected,N=len(rows)))
        print('loaded',benchmark,seed,method,len(rows),expected,flush=True)
    comparisons=[];paired_rows=[];contributions=[]
    for benchmark in EXPECTED:
        for control in ['DirectAlign','2D-only']:
            both=[]
            for seed in [42,43]:
                rows=paired(arms[(benchmark,seed,'2D+3D')],arms[(benchmark,seed,control)])
                both+=rows
                for r in rows:paired_rows.append(dict(comparison='2D+3D - '+control,**r))
            for seed,rows in [('42',[r for r in both if r['evaluation_seed']==42]),('43',[r for r in both if r['evaluation_seed']==43]),('42+43',both)]:
                subdivisions={'overall':rows}
                for axis in sorted({r['perturbation'] if benchmark=='LIBERO-Plus' else r['suite'] for r in rows}):
                    subdivisions[axis]=[r for r in rows if (r['perturbation'] if benchmark=='LIBERO-Plus' else r['suite'])==axis]
                for axis,subset in subdivisions.items():
                    comparisons.append(dict(benchmark=benchmark,comparison='2D+3D - '+control,evaluation_seeds=seed,
                                            axis=axis,**statistics(subset),holm_p=None,holm_family='',
                                            audit_status='log_pairing_pass_historical_protocol_unverified'))
                for suite,task in sorted(cluster_counts(rows)):
                    subset=[r for r in rows if (r['suite'],r['original_task_id'])==(suite,task)]
                    for axis in ['overall']+sorted({r['perturbation'] for r in subset}):
                        sub=subset if axis=='overall' else [r for r in subset if r['perturbation']==axis]
                        ct=Counter((r['M'],r['C']) for r in sub)
                        contributions.append(dict(benchmark=benchmark,comparison='2D+3D - '+control,evaluation_seeds=seed,
                                                  suite=suite,original_task_id=task,original_task_name=sub[0]['original_task_name'],
                                                  axis=axis,N=len(sub),M_success=sum(r['M'] for r in sub),C_success=sum(r['C'] for r in sub),
                                                  net_delta=ct[(1,0)]-ct[(0,1)],n10=ct[(1,0)],n01=ct[(0,1)]))
    for overall in [True,False]:
        family=[r for r in comparisons if r['benchmark']=='LIBERO-Plus' and r['evaluation_seeds']=='42+43' and (r['axis']=='overall')==overall]
        assert len(family)==(2 if overall else 14)
        for r,p in zip(family,holm([r['mcnemar_exact_p'] for r in family])):
            r['holm_p']=p;r['holm_family']='Plus combined overall (2)' if overall else 'Plus combined exploratory axes (14)'
    write_csv(OUT/'paired_rollouts.csv',paired_rows);write_csv(OUT/'paired_statistics.csv',comparisons)
    write_csv(OUT/'per_task_contributions.csv',contributions)
    (OUT/'paired_statistics.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    (OUT/'source_manifest.json').write_text(json.dumps(dict(sources=sources,bootstrap_seed=20260907,bootstrap_samples=20000,
        plus_protocol=json.loads((ROOT/'artifacts/libero_plus/protocol/full10030_v1/protocol.json').read_text()),
        historical_simulator_binary_version_verified=False, historical_evaluator_source_snapshot_verified=False,
        selection='Only final canonical task results; reject duplicates, no success-based retry selection; seed44 and FullAlign excluded.'),indent=2)+'\n')
    for r in comparisons:
        if r['evaluation_seeds']=='42+43':print(r,flush=True)


if __name__=='__main__':main()
