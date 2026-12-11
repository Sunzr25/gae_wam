"""Repair the one interrupted official HDF5 using bounded, checked HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

import requests

ROOT = Path('/data/user/mask3dimagewam/maskimagewam/artifacts/libero_gt_displacement_full_20260911_r3/raw')
SOURCE = ROOT / 'libero_10__03.hdf5'
URL = 'https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main/libero_10/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_demo.hdf5'
EXPECTED_BYTES = 2061429892
CHUNK_BYTES = 8 * 1024**2


def fetch(bounds):
    start, end = bounds
    path = ROOT / f'moka_tail_{start}_{end}.part'
    assert not path.exists(), f'Preserve existing part: {path}'
    for attempt in range(4):
        try:
            with requests.get(URL, headers={'Range': f'bytes={start}-{end}'},
                              stream=True, timeout=(15, 45)) as response:
                response.raise_for_status()
                assert response.status_code == 206, 'Server must honor the exact byte range'
                assert response.headers['Content-Range'] == f'bytes {start}-{end}/{EXPECTED_BYTES}'
                data = bytearray()
                for piece in response.iter_content(1024**2):
                    data.extend(piece)
                    assert len(data) <= end - start + 1
                assert len(data) == end - start + 1
            with path.open('xb') as handle:
                handle.write(data)
            print(f'Range READY {start}-{end}: {len(data)} bytes', flush=True)
            return bounds, path
        except (requests.RequestException, AssertionError) as error:
            print(f'Range {start}-{end}, attempt {attempt+1}: {type(error).__name__}', flush=True)
            if attempt == 3:
                raise
            time.sleep(2)


def main():
    initial = SOURCE.stat().st_size
    assert 1541077672 <= initial < EXPECTED_BYTES
    bounds = [(start, min(start+CHUNK_BYTES, EXPECTED_BYTES)-1)
              for start in range(initial, EXPECTED_BYTES, CHUNK_BYTES)]
    print(f'Preserve prefix {initial} bytes; fetch {EXPECTED_BYTES-initial} bytes in {len(bounds)} ranges', flush=True)
    ready = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(fetch, b) for b in bounds]):
            b, path = future.result()
            ready[b] = path
    assert SOURCE.stat().st_size == initial, 'Another process changed the source'
    with SOURCE.open('ab') as handle:
        for b in bounds:
            with ready[b].open('rb') as part:
                data = part.read()
            assert len(data) == b[1]-b[0]+1
            handle.write(data)
    assert SOURCE.stat().st_size == EXPECTED_BYTES
    print(f'Source download COMPLETE: {EXPECTED_BYTES} bytes; range parts preserved', flush=True)


if __name__ == '__main__':
    main()
