#!/usr/bin/env python3
"""Read-only audit of capture sources; write reports only inside this new bundle."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
import yaml

from scripts.analysis.compose_figure3_captures import validate_episode


def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def report(root):
    root=root.resolve();locked=read(root/'locked_candidates.json')['candidates'];ledger=read(root/'budget_ledger.json')
    assert ledger['spent']==len(ledger['attempts'])<=12 and ledger['remaining']==12-ledger['spent']
    keys=[(a['case_id'],a['method']) for a in ledger['attempts']]
    assert len(set(keys))==len(keys), 'Duplicate attempt: no retries are allowed'
    records={key:a for key,a in zip(keys,ledger['attempts'])}
    rows=[];arms=[];history=[]
    for c in locked:
        row=dict(case_id=c['case_id'],task=c['task'],axis=c['axis'],evaluation_seed=c['evaluation_seed'],
            training_seed=42,checkpoint_step=34720,trial=c['trial'],recovery_type='R3',
            historical_imagewam_success=c['imagewam_success'],historical_effectwam_success=c['geoeffect_success'],
            captured_imagewam_success=None,captured_effectwam_success=None,historical_category_reproduced=None,
            paired_start_verified=False,status='pending')
        pair={}
        for method,label in [('imagewam','imagewam'),('geoeffect','effectwam')]:
            attempt=records.get((c['case_id'],method))
            raw=root/'raw_frames'/c['case_id']/method
            archived=yaml.safe_load((root/'historical_records'/c['case_id']/method/'eval_config.yaml').read_text())
            chunk=Path(archived['EVALUATION']['task_chunk_file'])
            position=None;chunk_length=None
            if chunk.exists():
                lines=[s.strip() for s in chunk.read_text().splitlines() if s.strip() and not s.lstrip().startswith('#')]
                key=f'{c["suite"]},{c["config_id"]}'
                position=lines.index(key) if key in lines else None;chunk_length=len(lines)
            history.append(dict(case_id=c['case_id'],method=method,chunk_source=str(chunk),
                chunk_length=chunk_length,zero_based_position=position,
                per_task_inference_rng_snapshot='not saved',historical_binary_version='unknown'))
            if not attempt:continue
            if attempt['status']!='valid':
                row['status']=attempt['status'];continue
            episode,frames=validate_episode(raw)

            formal=list((root/'formal_capture_results'/c['case_id']).glob(f'*/{method}/{c["suite"]}/gpu0_task{c["config_id"]}_results.json'))
            if len(formal)!=1:raise ValueError('Missing/ambiguous formal result')
            result=read(formal[0]);cfg=yaml.safe_load(Path(c['recovery_audit'][method]['capture_config']).read_text())
            assert result['trial_ids']==[c['trial']] and result['evaluation_seed']==c['evaluation_seed']
            assert result['task_suite']==c['suite'] and result['task_id']==c['config_id']
            assert result['task_description']==c['instruction']
            assert result['initial_state_fingerprints']==[c['initial_state_fingerprint']]
            assert result['checkpoint_fingerprint']==c['arms'][method]['checkpoint_fingerprint']
            assert result['successes']==int(episode['success'])
            assert result['success_episodes']==([c['trial']] if episode['success'] else [])
            assert cfg['EVALUATION']['action_horizon']==16 and cfg['EVALUATION']['replan_steps']==12
            assert not cfg['EVALUATION']['visualize_future_video'] and cfg['EVALUATION']['mask_provider']=='none'
            row['captured_'+label+'_success']=episode['success']
            row[label+'_policy_steps']=episode['policy_control_steps']
            row[label+'_total_s']=attempt['elapsed_s']
            pair[method]=raw
            arms.append(dict(case_id=c['case_id'],method=method,formal_result=str(formal[0]),
                original_historical_result=c['arms'][method]['source_result'],checkpoint=c['arms'][method]['checkpoint'],
                recorded_checkpoint_identity=c['arms'][method]['checkpoint_fingerprint'],
                episode=episode,load_cost=read(raw/'load_cost.json'),
                peak_torch_reserved_bytes=attempt['peak_torch_reserved_bytes'],
                frames_index=str(raw/'frames.json'),actual_action_sequence=str(raw/'executed_actions.json'),
                query_sequence=str(raw/'action_queries.json'),runtime_source=str(root/'runtime_sources'/f'attempt_{attempt["attempt"]:02d}'),
                current_capture_not_historical_replay=True))
        if len(pair)==2:
            for step in [0,30]:
                np.testing.assert_array_equal(np.load(pair['imagewam']/f'start_state_{step:06d}.npy'),np.load(pair['geoeffect']/f'start_state_{step:06d}.npy'))
            row.update(paired_start_verified=True,status='complete',historical_category_reproduced=
                (row['captured_imagewam_success'],row['captured_effectwam_success'])==(c['imagewam_success'],c['geoeffect_success']))
        rows.append(row)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (root/'historical_vs_captured.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    write(root/'historical_vs_captured.json',rows)
    write(root/'source_manifest.json',dict(arms=arms,historical_chunk_audit=history,
        historical_main_table_untouched=True,no_new_checkpoint_hash=True,
        limitation='Historical per-task RNG states and full binary versions unavailable. Fresh independently seeded workers are new matched captures.'))
    summary=dict(updated_at=datetime.now(timezone.utc).isoformat(),locked_pairs=len(locked),
        completed_pairs=sum(r['status']=='complete' for r in rows),valid_captured_episodes=len(arms),
        attempts_spent=ledger['spent'],budget_remaining=ledger['remaining'],max_attempts=12,
        actual_episode_starts=sum(a.get('actual_episode_started',False) for a in ledger['attempts']),
        technical_exceptions=sum(a['status']=='technical_exception' for a in ledger['attempts']),
        duplicate_attempts=0,pairs_start_verified=sum(r['paired_start_verified'] for r in rows),
        native_camera_frames=sum(a['episode']['frame_count_per_camera']*2 for a in arms),
        raw_png_bytes=sum(a['episode']['raw_bytes'] for a in arms),
        total_worker_elapsed_s=sum(a.get('elapsed_s',0) for a in ledger['attempts']),
        peak_torch_reserved_bytes=max((a.get('peak_torch_reserved_bytes',0) for a in ledger['attempts']),default=0),
        original_inputs_and_action_chunk_protocol_retained=True,actual_actions_and_terminal_frames_verified=True,
        new_training=0,new_visualization_rollout_episodes=len(arms),new_future_image_generation=0,
        teacher_runs=0,other_jobs_modified=0,full_benchmark_evaluations=0,
        source_type='R3: current-environment new matched capture',historical_binary_reproduction=False,
        statistics='No significance test or aggregate performance claim on this post-hoc sample')
    write(root/'validation_report.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True)
    report(parser.parse_args().source)
