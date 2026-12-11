from pathlib import Path

import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir

from gae_wam.models.backbones.imagewam import ImageWAM
from gae_wam.models.backbones.mot import MoT


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _mask_builder() -> ImageWAM:
    model = object.__new__(ImageWAM)
    nn.Module.__init__(model)
    return model


def _attention_only_mot() -> MoT:
    mot = object.__new__(MoT)
    nn.Module.__init__(mot)
    mot.num_heads = 1
    mot.num_kv_heads = 1
    mot.attn_head_dim = 4
    mot.gqa_implementation = "repeat"
    mot.force_flash_attention = False
    mot.mot_checkpoint_mixed_attn = False
    mot.eval()
    return mot


def test_directed_mask_exposes_clean_action_only_to_edit_queries():
    model = _mask_builder()
    mask = model._build_mot_attention_mask_flux2(
        batch_size=1,
        txt_len=2,
        cond_len=2,
        target_len=3,
        action_len=2,
        clean_action_len=3,
        clean_action_validity=torch.tensor([[True, False, True]]),
        text_attention_mask=torch.tensor([[True, False]]),
        device=torch.device("cpu"),
    )["single"][0]

    stable = slice(0, 4)
    target = slice(4, 7)
    noisy_action = slice(7, 9)
    clean_action = slice(9, 12)

    assert mask.shape == (12, 12)
    assert mask[stable, 4:].sum() == 0
    assert mask[target, noisy_action].sum() == 0
    assert mask[target, clean_action][:, [0, 2]].all()
    assert not mask[target, 10].any()
    assert mask[noisy_action, target].sum() == 0
    assert mask[noisy_action, clean_action].sum() == 0
    assert mask[clean_action, target].sum() == 0
    assert mask[clean_action, noisy_action].sum() == 0
    assert mask[clean_action, clean_action][:, [0, 2]].all()
    assert not mask[:, 1].any()
    assert not mask[:, 10].any()


def test_clean_action_perturbation_cannot_change_noisy_action_attention():
    torch.manual_seed(17)
    model = _mask_builder()
    mot = _attention_only_mot()
    lengths = dict(txt_len=1, cond_len=1, target_len=2, action_len=2)
    clean_len = 2
    mask = model._build_mot_attention_mask_flux2(
        batch_size=1,
        clean_action_len=clean_len,
        device=torch.device("cpu"),
        **lengths,
    )["single"]
    total = sum(lengths.values()) + clean_len
    q = torch.randn(1, total, 4)
    k = torch.randn(1, total, 4)
    v = torch.randn(1, total, 4)
    baseline = mot._mixed_attention(q, k, v, mask)

    clean_start = sum(lengths.values())
    target = slice(lengths["txt_len"] + lengths["cond_len"], 4)
    noisy_action = slice(4, 6)
    changed_k = k.clone()
    changed_v = v.clone()
    changed_k[:, clean_start:] += 7.0
    changed_v[:, clean_start:] -= 5.0
    changed = mot._mixed_attention(q, changed_k, changed_v, mask)

    assert not torch.allclose(changed[:, target], baseline[:, target])
    torch.testing.assert_close(
        changed[:, noisy_action], baseline[:, noisy_action], atol=0.0, rtol=0.0
    )


def test_edit_loss_has_gradient_to_clean_action_but_action_loss_does_not():
    torch.manual_seed(23)
    model = _mask_builder()
    mot = _attention_only_mot()
    mask = model._build_mot_attention_mask_flux2(
        batch_size=1,
        txt_len=1,
        cond_len=1,
        target_len=2,
        action_len=2,
        clean_action_len=2,
        device=torch.device("cpu"),
    )["single"]
    q = torch.randn(1, 8, 4)
    k = torch.randn(1, 8, 4, requires_grad=True)
    v = torch.randn(1, 8, 4, requires_grad=True)
    edit_out = mot._mixed_attention(q, k, v, mask)
    edit_out[:, 2:4].square().sum().backward()
    assert float(v.grad[:, 6:].abs().sum()) > 0.0

    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    action_out = mot._mixed_attention(q, k2, v2, mask)
    action_out[:, 4:6].square().sum().backward()
    assert float(k2.grad[:, 6:].abs().sum()) == 0.0
    assert float(v2.grad[:, 6:].abs().sum()) == 0.0


def test_robotwin_action_conditioned_config_is_a_pure_imagewam_control():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(
            config_name="train",
            overrides=[
                "task=robotwin_flux2_klein_4b_action_conditioned_clean_imagewam"
            ],
        )
    assert cfg.model.action_conditioned_edit.enabled is True
    assert (
        cfg.model.action_conditioned_edit.architecture_version
        == "clean_action_kv_v1"
    )
    assert cfg.model.action_conditioned_edit.clean_action_timestep == 0.0
    assert cfg.model.get("mask_enabled", False) is False
    assert "target_module" not in cfg.model or not cfg.model.target_module.get(
        "enabled", False
    )
