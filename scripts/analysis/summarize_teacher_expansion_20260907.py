"""Reproduce descriptive direction/stability checks from frozen CPU outputs."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--real',type=Path,required=True);p.add_argument('--libero',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    records=[json.loads(f.read_text()) for f in sorted(a.real.glob('episode_*.json'))]
    def real(variant):
        return {k:np.concatenate([r['runs'][variant][field] for r in records]) for k,field in [('valid','per_sample_valid'),('xyz','per_sample_xyz_m')]}
    lib=np.load(a.libero/'per_window.npz');results={}
    for benchmark in ['real','libero']:
        base=real('bounded_exploratory_not_validated_cycle_0.2') if benchmark=='real' else {k:lib['baseline_'+k] for k in ['valid','xyz']}
        out={}
        for variant in ['wrist_translation_10mm','wrist_rotation_1deg']:
            r=real(variant+'_cycle_0.2') if benchmark=='real' else {k:lib[variant+'_'+k] for k in ['valid','xyz']}
            valid=base['valid']&r['valid']&(np.linalg.norm(base['xyz'],axis=1)>=.01)&(np.linalg.norm(r['xyz'],axis=1)>=.01)
            x,y=base['xyz'][valid],r['xyz'][valid]
            cos=(x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
            angle=np.degrees(np.arccos(np.clip(cos,-1,1)))
            err=np.linalg.norm(x-y,axis=1)/np.linalg.norm(x,axis=1)
            out[variant]=dict(n_common_nontrivial=int(valid.sum()),angle_degrees_p50_p90=np.quantile(angle,[.5,.9]).tolist(),
                cosine_negative=int((cos<0).sum()),relative_change_p50_p90=np.quantile(err,[.5,.9]).tolist(),
                base_valid_lost=int((base['valid']&~r['valid']).sum()))
        results[benchmark]=out
    results['interpretation']='Post-hoc descriptive sensitivity, not absolute accuracy. Direction uses both valid displacement magnitudes >=1cm. Different task/motion distributions; no significance claim.'
    a.output.write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))


if __name__=='__main__':main()
