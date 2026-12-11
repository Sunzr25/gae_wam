"""Report time-cap scenarios from retained training logs, without claiming a real-rig benchmark."""
import argparse
import json
from math import ceil
from pathlib import Path
import re


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection-dir',type=Path,required=True)
    p.add_argument('--runs-root',type=Path,required=True)
    p.add_argument('--output-json',type=Path,required=True)
    args=p.parse_args()
    summary=json.loads((args.selection_dir/'summary.json').read_text())
    plan=json.loads((args.selection_dir/'plan.json').read_text())
    references=[]
    for name,relative in [
        ('libero-imagewam-paper-repro-e10-seed42-r1','launcher.log'),
        ('libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1','logs/train.log'),
        ('libero-full-state-align-paper-matched-e10-lw0p02-seed42-r1','logs/train.log')]:
        log=args.runs_root/name/relative
        values=[float(x) for x in re.findall(r'speed=([0-9.]+)',log.read_text(errors='replace'))]
        if not values:raise ValueError(f'No measured speeds in {log}')
        references.append({'run':name,'log':str(log),'speed_records':len(values),
                           'last_reported_steps_per_second':values[-1],
                           'views':2,'global_batch':80,'completed_steps':34720,
                           'caveat':'Rounded cumulative log speed; not Astribot throughput.'})
    train_frames=sum(x['train_frames'] for x in summary['profiles'].values())
    steps=plan['training_budget']['max_steps'];soft=plan['training_budget']['max_wall_time_seconds']
    scenarios=[]
    for speed in [.4,.3,.25,.2,.16,.12]:
        scenarios.append({'assumed_steps_per_second':speed,'uninterrupted_target_update_hours':steps/speed/3600,
                          'updates_before_32h_soft_cap':min(steps,int(soft*speed)),
                          'can_finish_target_updates_before_soft_cap':steps/speed<=soft})
    result={'selection_dir':str(args.selection_dir),'train_episodes':summary['train_episodes'],
            'validation_episodes':summary['validation_episodes'],'train_frames':train_frames,
            'reference_runs':references,'training_budget':plan['training_budget'],
            'ten_epoch_reference_global_batch':80,
            'ten_epoch_all_frame_steps':ceil(train_frames/80)*10,
            'ten_epoch_hours_even_at_libero_0p4_steps_per_second':ceil(train_frames/80)*10/.4/3600,
            'minimum_speed_for_20000_updates_in_32h':steps/soft,
            'scenarios':scenarios,'actual_astribot_training_benchmarked':False,
            'conclusion':'Dataset size is decoupled from a fixed update/time budget. Runtime is capped; complete epochs and convergence are not guaranteed.'}
    args.output_json.parent.mkdir(parents=True,exist_ok=True)
    args.output_json.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
