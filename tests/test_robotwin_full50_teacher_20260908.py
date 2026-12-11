import ast
import json
from pathlib import Path

import numpy as np

from scripts.analysis.robotwin_full50_teacher_20260908 import reuse_pilot, reuse_native
from scripts.geometry.export_robotwin2_official_raw import lerobot_source_episode_order


def test_frozen_raw_mask_export_uses_same_order_as_geometry():

    repo = Path(__file__).resolve().parents[1]
    frozen = repo / 'artifacts/launch_bundles/robotwin_full50_teacher_20260908/code'
    source = (frozen / 'scripts/mask/generate_robotwin2_sam3_masks.py').read_text()
    tree = ast.parse(source)
    assignment = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'source_episode' for t in n.targets))
    members = {i: f'task/data/episode{i}.hdf5' for i in range(50)}
    context = dict(members=members, local_episode=2, lerobot_source_episode_order=lerobot_source_episode_order)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment], type_ignores=[])), '<mapping>', 'exec'), context)
    assert context['source_episode'] == 10
    assert 'members[source_episode]' in source
    assert '"raw_episode_order": "lexicographic_source_filename"' in source


def write_store(root, selected, processed):
    root.mkdir()
    starts = np.arange(27500)
    values = dict(selected_episode_indices=selected, source_frame_indices=selected,
                  selected_stored_starts=np.arange(len(selected)),
                  episode_starts=starts, episode_ends=starts+1,
                  masks=np.zeros((len(selected), 3, 1, 1), dtype=np.uint8),
                  valid=np.full((len(selected), 3), processed, dtype=bool),
                  confidence=np.full((len(selected), 3), .9 if processed else 0, dtype=np.float16),
                  processed=np.full((len(selected), 3), processed, dtype=bool))
    if processed:
        values['masks'][:, :, 0, 0] = np.arange(1, len(selected)+1)[:, None]
    for name, value in values.items():
        np.save(root / f'{name}.npy', value)
    manifest = dict(status='complete' if processed else 'incomplete',
                    source='official_raw_hdf5_rgb_sam3_training_only',
                    raw_episode_order='lexicographic_source_filename',
                    height=1, width=1, camera_names=['head','left_wrist','right_wrist'],
                    observation_offsets=[0,16], files={k:f'{k}.npy' for k in values})
    (root / 'manifest.json').write_text(json.dumps(manifest))


def test_reuse_pilot_copies_exact_rows_and_preserves_unprocessed(tmp_path):
    pilot, full = tmp_path / 'pilot', tmp_path / 'full'
    write_store(pilot, np.arange(50)*550, True)
    write_store(full, np.array([t*550+i for t in range(50) for i in range(50)]), False)
    reuse_pilot(pilot, full)
    processed = np.load(full / 'processed.npy')
    assert processed.sum() == 150
    assert processed[::50].all() and not processed[1::50].any()
    np.testing.assert_array_equal(np.load(full / 'masks.npy')[::50], np.load(pilot / 'masks.npy'))
    reuse_pilot(pilot, full)
    assert np.load(full / 'processed.npy').sum() == 150


def test_wrapper_never_trains_or_overwrites():
    path = Path(__file__).resolve().parents[1] / 'scripts/data/run_robotwin_full50_teacher_20260908_8gpu.sh'
    shell = path.read_text()
    assert 'scripts/train.py' not in shell and 'accelerate.commands.launch' not in shell
    assert '--sam-version sam3 ' in shell
    assert '--overwrite' not in shell and '--discard-downloaded' not in shell
    assert '--one-episode-per-task' in shell and 'pilot-gate' in shell
    assert 'sidecar_audit.json' in shell


def test_reuse_certified_native15_keeps_indices_and_labels(tmp_path):
    native, pilot = tmp_path / 'native', tmp_path / 'pilot'
    selected = np.array([t*550+i for t in range(15) for i in range(50)])
    write_store(native, selected, True)
    write_store(pilot, np.arange(50)*550, False)
    path = native / 'manifest.json'
    m = json.loads(path.read_text())
    m['source'] = 'robotwin_simulator_native_target_actor_segmentation'
    path.write_text(json.dumps(m))
    cert = tmp_path / 'certificate.json'
    cert.write_text(json.dumps(dict(status='PASS', episodes=750, task_indices=list(range(15)), mask_root=str(native))))
    reuse_native(native, pilot, cert)
    done = np.load(pilot / 'processed.npy')
    assert done.sum() == 45 and done[:15].all() and not done[15:].any()
    np.testing.assert_array_equal(np.load(pilot/'masks.npy')[:15], np.load(native/'masks.npy')[::50])
    m = json.loads((pilot/'manifest.json').read_text())
    assert m['source'] == 'robotwin_native_and_lerobot_v3_sam3_training_only'
    assert m['native_task_indices'] == list(range(15))
    assert m['sam3_task_indices'] == list(range(15,50))


def test_r2_remains_offline_and_quality_gates_unchanged():
    repo = Path(__file__).resolve().parents[1]
    shell = (repo/'scripts/data/run_robotwin_full50_teacher_20260908_r2_8gpu.sh').read_text()
    assert 'HF_HUB_OFFLINE=1' in shell
    assert '--download-missing' not in shell and 'scripts/train.py' not in shell
    parent = json.loads((repo/'configs/eval/robotwin_geoeffect_full50_clean_epoch5_v1.json').read_text())
    child = json.loads((repo/'configs/eval/robotwin_full50_teacher_native_sam3_20260908.json').read_text())
    assert parent['geometry_teacher']['quality_gate'] == child['geometry_teacher']['quality_gate']
    assert parent['dataset'] == child['dataset']
    assert len(child['mask_source_policy']['native_task_indices']) == 15
    assert len(child['mask_source_policy']['sam3_task_indices']) == 35
