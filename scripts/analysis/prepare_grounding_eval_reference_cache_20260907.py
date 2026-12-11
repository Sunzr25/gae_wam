"""Publish only in-scope reference records for unprivileged eval; never chmod history."""
import json
import os
from pathlib import Path

from scripts.analysis.grounding_only_eval_seeds42_43_44_20260907 import REPO, RUN, CACHE_REL, references
from scripts.analysis.compare_target3d_paired_eval import _load_results, _read_success_vector


def main():
    os.umask(0o022)
    out=REPO/CACHE_REL
    out.mkdir(parents=True,exist_ok=False)
    manifest=[]
    for (benchmark,seed),directory in sorted(references().items()):
        dest=out/f'{benchmark}_seed{seed}';dest.mkdir()
        for name in ['manager_config.yaml','model_overrides.yaml','summary.json']:
            (dest/name).write_bytes((directory/name).read_bytes())
        rows=list(_load_results(directory).values())
        trials=list(range(25 if benchmark=='standard' else 1))
        assert len(rows)==(40 if benchmark=='standard' else 10030)
        for r in rows:
            assert r['trial_ids']==trials and r['evaluation_seed']==seed
            _read_success_vector(r,trials)
            assert len(r['initial_state_fingerprints'])==len(trials)

        (dest/'raw_results.json').write_text(json.dumps(rows))
        manifest.append(dict(benchmark=benchmark,evaluation_seed=seed,source=str(directory),
            source_records=len(rows),rollouts=len(rows)*len(trials),
            successes=sum(r['successes'] for r in rows),duplicate_keys=0,
            metadata='Byte copies of manager_config/model_overrides/summary; raw JSON values retained'))
        print('Published read-only reference',benchmark,seed,len(rows),flush=True)
    stats=RUN.parent/'libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/dataset_stats.json'
    (out/'mother_dataset_stats.json').write_bytes(stats.read_bytes())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
