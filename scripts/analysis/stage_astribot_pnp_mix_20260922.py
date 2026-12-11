"""Stage the exact selected PnP files into the platform-visible project mount."""
import copy
from concurrent.futures import ThreadPoolExecutor
import filecmp
import json
from pathlib import Path
import shutil
import time

from scripts.analysis import prepare_astribot_pnp_mix_20260922 as pnp

ORIGINAL = pnp.REPO/'artifacts/astribot_pnp_mix_20260922_r1'
STAGED = Path('/data/user/mask3dimagewam/data/astribot_pnp_mix_20260922_r1')


def stage():
    started=time.monotonic()
    spec=pnp.load(ORIGINAL/'selection.json')
    audit={(r['root'],r['episode_index']):r for r in pnp.load(ORIGINAL/'audit.json')}
    mapping={root:str(STAGED/Path(root).relative_to(pnp.SOURCE)) for root in spec['dataset_dirs']}
    jobs=[]
    for rows in spec['splits'].values():
        for r in rows:
            a=audit[(r['root'],r['episode_index'])]
            assert a['technical_pass']
            for key,src in pnp.paths(r).items():
                i=a['file_identities'][key];st=src.stat()
                assert (st.st_size,st.st_mtime_ns)==(i['bytes'],i['mtime_ns']),str(src)
                dst=Path(mapping[r['root']])/src.relative_to(r['root'])
                jobs.append((src,dst,i))
    needed=sum(i['bytes'] for _,_,i in jobs)
    if shutil.disk_usage(STAGED.parent).free<needed+1024**3:raise ValueError('Insufficient staging space')
    if pnp.PACKET.exists():raise FileExistsError(pnp.PACKET)
    STAGED.mkdir(exist_ok=False)

    def copy_one(job):
        src,dst,identity=job
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
        dst.chmod(0o644)
        st=dst.stat()
        if (st.st_size,st.st_mtime_ns)!=(identity['bytes'],identity['mtime_ns']):
            raise ValueError(f'Copy metadata differs: {dst}')
        if not filecmp.cmp(src,dst,shallow=False):raise ValueError(f'Copy bytes differ: {dst}')
        return st.st_size

    copied=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n,size in enumerate(pool.map(copy_one,jobs),1):
            copied+=size
            if n%200==0 or n==len(jobs):
                print(f'[stage] {n}/{len(jobs)} files; {copied/1e9:.2f} GB; byte comparison PASS',flush=True)
    report=dict(original_packet=str(ORIGINAL),runtime_packet=str(pnp.PACKET),
        original_root=str(pnp.SOURCE),staged_root=str(STAGED),root_mapping=mapping,
        files=len(jobs),bytes=copied,all_files_byte_equal=True,mtime_preserved=True,
        train_episodes=900,validation_episodes=80,selection_changed=False,
        training_config_changed=False,training_started=False,
        elapsed_seconds=round(time.monotonic()-started,1))
    pnp.write(STAGED/'staging_complete.json',report)

    pnp.PACKET.mkdir()
    for name in ('code','configs'):
        shutil.copytree(ORIGINAL/name,pnp.PACKET/name)
    shutil.copy2(pnp.REPO/pnp.SUPPORT,pnp.PACKET/'code'/pnp.SUPPORT)
    for name in ('audit.json','audit_summary.json','initialization_validation.json'):
        shutil.copy2(ORIGINAL/name,pnp.PACKET/name)
    resolved=copy.deepcopy(spec)
    for rows in resolved['splits'].values():
        for r in rows:r['root']=mapping[r['root']]
    resolved['dataset_dirs']=[mapping[x] for x in spec['dataset_dirs']]
    resolved['held_out_roots']=[mapping[x] for x in spec['held_out_roots']]
    pnp.write(pnp.PACKET/'selection.json',resolved)
    manifest=pnp.load(ORIGINAL/'manifest.json')
    manifest['data_staging']=dict(root=str(STAGED),original_packet=str(ORIGINAL),
        selection_unchanged=True,all_files_byte_equal=True)
    pnp.write(pnp.PACKET/'manifest.json',manifest)
    pnp.write(pnp.PACKET/'staging_report.json',report)
    assert (pnp.PACKET/'configs/train.yaml').read_bytes()==(ORIGINAL/'configs/train.yaml').read_bytes()
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':stage()
