import copy
import json

import pytest
from hydra.utils import instantiate

from scripts.analysis.prepare_robotwin_effectwam_paper_20260914 import (
    DATA_REVISION, paper_configs, teacher_manifest_errors, validate_pair,
)


def test_paper_eight_gpu_budget_and_full_dataset():
    pair = paper_configs()
    validate_pair(pair)
    for c in pair.values():
        assert 8*c['batch_size']*c['gradient_accumulation_steps'] == 384
        assert c['max_steps'] == 30000 and c['warmup_steps'] == 1500
        assert c['save_every'] == 5000 and c['keep_latest_state_only']
        assert c['resume'] is None and c['target_component_resume'] is None
        assert c['mixed_precision'] == 'bf16' and c['learning_rate'] == 1e-4
        assert c['model']['qwen_context_len'] == 128
        assert not c['model']['mask_enabled']
        assert c['model']['loss'] == dict(lambda_video=.5, lambda_action=1.)
        for phase in ('train', 'val'):
            d = c['data'][phase]
            assert d['episode_index_filter'] is None
            assert d['num_frames'] == 17 and d['video_size'] == [288, 256]
            assert d['val_set_proportion'] == .01 and d['val_split_level'] == 'episode'
    geo = pair['geoeffect']['model']['geometric_effect']
    assert geo['teacher']['enable_3d'] and geo['teacher_3d']['version'] == 'v1'
    assert geo['alignment']['edit_weight'] == geo['alignment']['action_weight'] == 1.
    assert geo['alignment']['agreement_weight'] == .5 and geo['loss_weight'] == .02
    for phase in ('train', 'val'):
        processor = instantiate(pair['geoeffect']['data'][phase]['processor'])
        assert processor._teacher_dataset_revision == DATA_REVISION


@pytest.mark.parametrize('key,value', [('max_steps', 5000), ('resume', 'imagewam.pt'),
                                     ('gradient_accumulation_steps', 2), ('save_every', 2500)])
def test_reject_even_common_arm_drift(key, value):
    pair = paper_configs()
    for c in pair.values(): c[key] = value
    with pytest.raises(ValueError, match='drift'): validate_pair(pair)


def test_reject_clean_fallback_and_3d_disabling():
    pair = paper_configs()
    pair['geoeffect']['data']['train']['episode_index_filter'] = dict(mode='periodic_prefix', period=550, keep_first=50)
    with pytest.raises(ValueError, match='drift'): validate_pair(pair)
    pair = paper_configs()
    pair['geoeffect']['model']['geometric_effect']['teacher']['enable_3d'] = False
    with pytest.raises(ValueError, match='drift'): validate_pair(pair)


def test_teacher_requires_actual_release_provenance(tmp_path):
    path = tmp_path/'masks'/'manifest.json'; path.parent.mkdir()
    assert teacher_manifest_errors(path)
    path.write_text(json.dumps(dict(status='complete', num_frames=6075103, num_cameras=3, files={})))
    errors = teacher_manifest_errors(path)
    assert any('coordinate system' in e for e in errors)
    assert any('files.masks' in e for e in errors)


def test_generation_is_deterministic_and_independent():
    a = paper_configs(); b = paper_configs()
    assert a == b
    a['geoeffect']['data']['train']['video_augmentation']['p'] = 0.
    assert b['geoeffect']['data']['train']['video_augmentation']['p'] == .5
    assert a['imagewam']['data']['train']['video_augmentation']['p'] == .5
