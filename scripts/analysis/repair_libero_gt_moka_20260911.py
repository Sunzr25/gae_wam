"""Complete only the download-interrupted moka task; preserve the other 39."""
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from export_libero_gt_displacement_20260911 import extract_task

ROOT=Path('/data/user/mask3dimagewam/maskimagewam/artifacts/libero_gt_displacement_full_20260911_r3')
SOURCE=ROOT/'raw/libero_10__03.hdf5'
EXPECTED_BYTES=2061429892


def main():
    previous=json.loads((ROOT/'completion.json').read_text())
    assert previous['status']=='FAILED_SKIP_EXPERIMENT' and 'exit status 28' in previous['error']
    assert SOURCE.stat().st_size==EXPECTED_BYTES, 'Finish the resumed download before extraction'
    with h5py.File(SOURCE,'r') as f:
        assert len(f['data'])==50
    tasks=json.loads((ROOT/'task_plan.json').read_text())
    episodes=json.loads((ROOT/'episode_index.json').read_text())
    missing=[t for t in tasks if not (ROOT/'tasks'/f'{t["id"]}.json').exists()]
    assert [t['id'] for t in missing]==['libero_10__03'], 'Repair only the one known interrupted task'
    task=missing[0]
    assert not (ROOT/'tasks/libero_10__03.npz').exists()
    before={p:p.stat().st_mtime_ns for p in (ROOT/'tasks').iterdir()}
    result=extract_task(task,source_hdf5=SOURCE)
    assert all(p.stat().st_mtime_ns==stamp for p,stamp in before.items()), 'Existing task files were modified'
    positions=np.full((277713,3),np.nan,dtype=np.float64)
    total_episodes=0
    for item in tasks:
        record=json.loads((ROOT/'tasks'/f'{item["id"]}.json').read_text())
        assert record['task']==item
        total_episodes+=len(record['mappings'])
        with np.load(ROOT/'tasks'/f'{item["id"]}.npz') as values:
            assert len(values.files)==len(item['episodes'])
            for ep in item['episodes']:
                value=values[f'ep_{ep["episode_index"]:06d}']
                assert value.shape==(ep['length'],3) and np.isfinite(value).all()
                positions[ep['global_start']:ep['global_end']]=value
    assert total_episodes==1712 and np.isfinite(positions).all()
    starts=np.array([e['global_start'] for e in episodes],dtype=np.int64)
    ends=np.array([e['global_end'] for e in episodes],dtype=np.int64)
    geometry=Path('/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/libero_target_geometry_v1_pseudo')
    assert np.array_equal(starts,np.load(geometry/'episode_starts.npy',mmap_mode='r'))
    assert np.array_equal(ends,np.load(geometry/'episode_ends.npy',mmap_mode='r'))
    for name,value in [('positions_world',positions),('episode_starts',starts),('episode_ends',ends)]:
        path=ROOT/f'{name}.npy'
        assert not path.exists(), f'Preserve existing merged output: {path}'
        np.save(path,value)
    archive=ROOT/'completion_failed_download_20260911.json'
    assert not archive.exists()
    shutil.copy2(ROOT/'completion.json',archive)
    summary=dict(status='READY',source=previous['source'],extraction_passes=1,
                 full_dataset_replay_validation=False,training_started=False,
                 tasks=40,episodes=1712,frames=277713,units='metre',frame='world',observation_offsets=[0,16],
                 dataset_dirs=list(dict.fromkeys(t['dataset'] for t in tasks)),
                 repair=dict(task='libero_10__03',cause='download timeout, not mapping mismatch',
                             resumed_from_bytes=1541077672,source_bytes=EXPECTED_BYTES,
                             reused_completed_tasks=39,replayed_completed_tasks=0,result=result,
                             previous_failure=str(archive)))
    temporary=ROOT/'completion_repaired.json.tmp'
    temporary.write_text(json.dumps(summary,indent=2)+'\n')
    temporary.replace(ROOT/'completion.json')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
