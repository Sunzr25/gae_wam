"""Run these tests against the frozen packet's PYTHONPATH, not the shared tree."""
import copy
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from hydra.utils import instantiate

from gae_wam.models.backbones.flux2_video_expert import Flux2VideoExpert
from scripts.analysis.libero_mask_imagewam_seed42_20260913 import BUNDLE, PARENT, EFFECT, training_config
from tests.test_mask_imagewam import _FakeTransformer


def test_common_init_and_rgb_slice_exactly_preserved():
    torch.manual_seed(42)
    transformer = _FakeTransformer()
    original = copy.deepcopy(transformer.state_dict())
    state = torch.get_rng_state().clone()
    expected_proprio = nn.Linear(8, 16)
    torch.set_rng_state(state)
    expert = Flux2VideoExpert(transformer, variant='test')
    expert.enable_mask_joint_latents()
    assert torch.equal(state, torch.get_rng_state())
    actual_proprio = nn.Linear(8, 16)
    assert torch.equal(actual_proprio.weight, expected_proprio.weight)
    assert torch.equal(actual_proprio.bias, expected_proprio.bias)
    assert torch.equal(transformer.img_in.weight[:, :4], original['img_in.weight'])
    assert torch.equal(transformer.final_layer.linear.weight[:4], original['final_layer.linear.weight'])
    assert not torch.count_nonzero(transformer.img_in.weight[:, 4:])
    assert not torch.count_nonzero(transformer.final_layer.linear.weight[4:])


def test_formal_configuration_and_no_release_resume():
    p = yaml.safe_load((PARENT/'config.yaml').read_text())
    e = yaml.safe_load((EFFECT/'config.yaml').read_text())
    c = training_config(p, e)
    assert c['resume'] is None and c['seed'] == 42
    assert 'geometric_effect' not in c['model']
    assert c['data']['train']['val_set_proportion'] == 0
    assert c['save_every'] == 1000 and c['keep_latest_state_only']


def test_aligned_mask_path_keeps_identical_rgb_and_rng():
    p = yaml.safe_load((PARENT/'config.yaml').read_text())
    e = yaml.safe_load((EFFECT/'config.yaml').read_text())
    base = instantiate(p['data']['train']['video_augmentation'])
    mask = instantiate(training_config(p, e)['data']['train']['video_augmentation'])
    frames = torch.linspace(0, 1, 2*2*3*32*32).reshape(2, 2, 3, 32, 32)
    masks = torch.zeros(2, 2, 1, 32, 32)
    masks[..., 8:24, 8:24] = 1

    for seed in range(12):
        torch.manual_seed(seed)
        rgb = base(frames.clone())
        after = torch.get_rng_state()
        torch.manual_seed(seed)
        aligned = mask.forward_geometry_aligned(frames.clone(), masks=masks.clone())
        torch.testing.assert_close(rgb, aligned['frames'], rtol=0, atol=0)
        assert torch.equal(after, torch.get_rng_state())
