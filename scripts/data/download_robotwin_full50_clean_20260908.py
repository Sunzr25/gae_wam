"""Network-host prerequisite for the offline retained-GPU teacher job; no assets or GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_TASK_NAMES, OFFICIAL_HF_REPO_ID, OFFICIAL_HF_REVISION, _archive_relative_path)
from scripts.setup.prepare_robotwin2_day10_assets import (
    _remote_specs, _download_one, _inspect_clean_archive, _write_json_atomic)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (a.output / '.download.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prep = Path('/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared')
    cache = prep / '.cache/full50_teacher_network_20260908/hub'
    os.environ.update(HF_HOME=str(cache.parent), HF_HUB_CACHE=str(cache),
                      HF_XET_CACHE=str(cache.parent/'xet'), HF_HUB_DISABLE_XET='1',
                      HF_HUB_DOWNLOAD_TIMEOUT='60', HF_HUB_ETAG_TIMEOUT='30')
    stamp = lambda: datetime.now(timezone.utc).isoformat()
    state = dict(status='running', started_at=stamp(), repo_id=OFFICIAL_HF_REPO_ID,
                 revision=OFFICIAL_HF_REVISION, tasks=50, workers=3, files={}, gpu_used=False)
    state_path = a.output / 'download_status.json'
    _write_json_atomic(state_path, state)
    receipts_path = a.output / 'receipts.json'
    receipts = json.loads(receipts_path.read_text()) if receipts_path.is_file() else {}
    specs = _remote_specs([_archive_relative_path(t, 'clean', 50) for t in OFFICIAL_TASK_NAMES])
    missing_bytes = sum(s.size for task in OFFICIAL_TASK_NAMES
                        if not (prep/'official_raw_clean'/task/'aloha-agilex_clean_50.zip').is_file()
                        for s in [specs[_archive_relative_path(task, 'clean', 50)]])
    assert shutil.disk_usage(prep).free > missing_bytes + 30*2**30
    state['missing_bytes_at_start'] = missing_bytes
    _write_json_atomic(state_path, state)

    def one(task):
        target = prep / 'official_raw_clean' / task / 'aloha-agilex_clean_50.zip'
        spec = specs[_archive_relative_path(task, 'clean', 50)]
        local_receipts = dict(receipts)
        for attempt in range(3):
            try:
                result = _download_one(target, spec, cache_dir=cache, receipts=local_receipts)
                details = _inspect_clean_archive(target)
                return task, dict(status='verified', result=result, local_path=str(target),
                                  **asdict(spec), **details), local_receipts[str(target.resolve())]
            except Exception as error:
                print(f'[raw-download] {task} attempt={attempt+1}: {type(error).__name__}: {error}', flush=True)
                if attempt == 2 or target.exists():
                    raise
                time.sleep(5)

    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(one, task): task for task in OFFICIAL_TASK_NAMES}
        for future in as_completed(futures):
            task = futures[future]
            try:
                _, row, receipt = future.result()
                state['files'][task] = row
                receipts[str(Path(row['local_path']).resolve())] = receipt
                _write_json_atomic(receipts_path, receipts)
            except Exception as error:
                state['files'][task] = dict(status='failed', error=f'{type(error).__name__}: {error}')
                errors.append(task)
            state['updated_at'] = stamp()
            _write_json_atomic(state_path, state)
            print(f'[raw-download] finished={len(state["files"])}/50 failed={len(errors)}', flush=True)
    state.update(status='failed' if errors else 'complete', failed_tasks=errors, completed_at=stamp())
    _write_json_atomic(state_path, state)
    if errors:
        raise SystemExit('Incomplete clean archives: ' + ', '.join(errors))
    print('[raw-download] COMPLETE: all 50 pinned clean archives verified', flush=True)


if __name__ == '__main__':
    main()
