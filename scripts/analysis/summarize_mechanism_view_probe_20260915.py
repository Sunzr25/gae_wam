"""CPU-only summaries of saved action queries; no checkpoint or simulator loading."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.analysis.run_mechanism_view_probe_20260915 import METHODS, SLUG, read, scale_controls


def summarize(root, phase):
    plan, ledger = read(root/'plan.json'), read(root/'ledger.json')
    states = [s for s in plan['states'] if phase == 'all' or s['identity']['identity_id'] in plan['pilot_identity_ids']]
    rows, visibility, nominal = [], [], {m: [] for m in METHODS}
    for state in states:
        identity = state['identity']['identity_id']; directory = root/'states'/identity
        assert ledger['state_preparations'][identity]['status'] == 'complete'
        record = read(directory/'record.json'); controller = record['controller']
        assert record['restore_state_error'] == 0 and record['restore_rgb_equal']
        task = (state['identity']['base_suite'], state['identity']['base_task_index'])


        for variant in record['variants']:
            assert variant['physical_state_error'] == 0 and variant['wrist_rgb_identical'] and variant['proprio_identical']
            mask = Image.open(directory/f'{variant["view"]}_visibility.png')
            assert mask.size == (256, 256)
            pixels = int(np.count_nonzero(np.asarray(mask.resize((224,224), Image.Resampling.NEAREST))))
            visibility.append(dict(identity=identity, view=variant['view'], model_input_target_pixels=pixels))
        demo = scale_controls(np.load(directory/'demo_actions.npy'), controller)[:12]
        for method in METHODS:
            actions = {}
            for view in ['nominal','variant_1','variant_2']:
                entry = ledger['action_queries'][f'{identity}/{method}/{view}']
                assert entry['status'] == 'complete'
                a = np.load(entry['output'], allow_pickle=False)
                assert a.shape == (16,7) and np.isfinite(a).all()
                actions[view] = a[:12]
            scaled = {v:scale_controls(a,controller) for v,a in actions.items()}
            nominal[method].append(scaled['nominal'].mean(axis=0))
            row = dict(identity=identity, suite=task[0], original_task_id=task[1], method=method,
                view_translation_mm=np.mean([np.linalg.norm(scaled[v][:,:3]-scaled['nominal'][:,:3],axis=1).mean()*1000
                                            for v in ['variant_1','variant_2']]),
                view_rotation_deg=np.mean([np.linalg.norm(scaled[v][:,3:]-scaled['nominal'][:,3:],axis=1).mean()*180/np.pi
                                          for v in ['variant_1','variant_2']]),
                gripper_flip_fraction=np.mean([np.mean(actions[v][:,6]!=actions['nominal'][:,6]) for v in ['variant_1','variant_2']]),
                nominal_demo_translation_mm=np.linalg.norm(scaled['nominal'][:,:3]-demo[:,:3],axis=1).mean()*1000,
                nominal_demo_rotation_deg=np.linalg.norm(scaled['nominal'][:,3:]-demo[:,3:],axis=1).mean()*180/np.pi)
            rows.append(row)
    metrics = ['view_translation_mm','view_rotation_deg','gripper_flip_fraction',
               'nominal_demo_translation_mm','nominal_demo_rotation_deg']
    tasks = sorted({(r['suite'],r['original_task_id']) for r in rows})
    values = np.array([[[np.mean([r[k] for r in rows if r['method']==m and (r['suite'],r['original_task_id'])==t])
                         for k in metrics] for t in tasks] for m in METHODS])
    rng = np.random.default_rng(20260907)
    draws = []
    for suite in sorted({t[0] for t in tasks}):
        ids = [i for i,t in enumerate(tasks) if t[0]==suite]
        draws.append(rng.choice(ids, size=(20000,len(ids)), replace=True))
    draws = np.concatenate(draws,axis=1)
    boot = values[:,draws,:].mean(axis=2)
    contrasts = []
    for method in ['ImageWAM','Grounding-only','2D-only']:
        mi, full = METHODS.index(method), METHODS.index('2D+3D')
        for j, metric in enumerate(metrics):
            lo, hi = np.percentile(boot[mi,:,j]-boot[full,:,j],[2.5,97.5])
            contrasts.append(dict(control=method,metric=metric,
                control_minus_effectwam=float((values[mi,:,j]-values[full,:,j]).mean()),
                ci95_low=float(lo),ci95_high=float(hi)))
    output = root/f'{phase}_analysis'; output.mkdir(exist_ok=False)
    with (output/'per_state_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report = dict(status='PASS',phase=phase,states=len(states),original_task_clusters=len(tasks),
        completed_policy_queries=len(states)*12,methods=METHODS,
        all_actions_finite=True,shape=[16,7],analyzed_prefix=12,
        all_camera_interventions_preserve_physics_wrist_proprio=True,
        visibility=visibility,zero_visible_views=sum(v['model_input_target_pixels']==0 for v in visibility),
        method_means={m:dict(zip(metrics,values[i].mean(axis=0).tolist())) for i,m in enumerate(METHODS)},
        nominal_between_state_translation_spread_mm={m:float(np.linalg.norm(np.std(nominal[m],axis=0)[:3])*1000) for m in METHODS},
        paired_contrasts=contrasts,bootstrap=dict(samples=20000,bootstrap_seed=20260907,
            cluster='suite, original_task_id; both phases and camera variants stay together',stratify='suite',
            ci='pointwise percentile 95%; not simultaneous'),
        scope='Fixed-state action sensitivity, not closed-loop performance or object displacement. Low drift alone is not evidence of a useful mechanism. Demonstration commands are one feasible reference, not unique ground truth.',
        selection='Locked before this probe; post-hoc research motivated by previously viewed benchmark results.',
        training_seed=42,inference_seed=42,independent_training_seed_variance=False,
        worker_costs=ledger['worker_attempts'],training_steps=0,policy_env_steps=0)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(10,2.9),layout='constrained')
    for ax,metric,title in zip(axes,['view_translation_mm','view_rotation_deg','nominal_demo_translation_mm'],
                             ['Camera-induced translation drift\nreduction (mm / command)',
                              'Camera-induced rotation drift\nreduction (deg / command)',
                              'Nominal demonstration error\nreduction (mm / command)']):
        relevant=[r for r in contrasts if r['metric']==metric]
        for i,r in enumerate(relevant):
            x=r['control_minus_effectwam']
            ax.plot([r['ci95_low'],r['ci95_high']],[i,i],color='#31688e',lw=1.5)
            ax.plot(x,i,'o',color='#31688e',ms=5)
        ax.axvline(0,color='.5',ls=':',lw=.8)
        ax.set_yticks(range(3),[r['control'] for r in relevant]);ax.invert_yaxis()
        ax.set_title(title,fontsize=9);ax.set_xlabel('Control − EffectWAM')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Fixed-state action probe: {len(states)} states / {len(tasks)} original tasks'+(' — PILOT ONLY' if phase=='pilot' else ''),fontsize=11)
    for ext in ['pdf','svg','png']:fig.savefig(output/f'paired_action_probe.{ext}',dpi=600)
    plt.close(fig)
    (output/'README.md').write_text(
        '# Saved-action mechanism diagnostic\n\n'
        'Dots: control minus EffectWAM. Intervals: pointwise suite-stratified original-task bootstrap (20,000 draws). '
        'Positive means smaller measured drift/error for EffectWAM. All locked states are retained, including invisible targets. '
        'Inspect visibility and nominal responsiveness before interpretation. Different valid actions can disagree with the demonstration. '
        'No closed-loop outcomes, causal mechanism proof, or independent training-seed variance are estimated.\n\n'
        +('Pilot has only four original tasks; it is a technical check, not a paper result.\n' if phase=='pilot' else '')
    )
    for p in output.iterdir():p.chmod(0o644)
    print(json.dumps({k:report[k] for k in ['status','states','original_task_clusters','completed_policy_queries','zero_visible_views','method_means']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['pilot','all'],default='pilot');args=p.parse_args()
    summarize(args.output.resolve(),args.phase)
