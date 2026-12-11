from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch
import torch.nn as nn

from gae_wam.models.backbones.full_state_alignment import (
    ActionConditionedFullStatePredictor,
    FullStateAlignment,
    _pool_spatial_sequence,
    _pool_sequence,
)
from gae_wam.models.backbones.imagewam import ImageWAM
from gae_wam.trainer import Wan22Trainer


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_pool_sequence_retains_channel_width_and_requested_spatial_grid():
    tokens = torch.arange(2 * 20 * 7, dtype=torch.float32).reshape(2, 20, 7)
    pooled = _pool_sequence(tokens, 8)
    assert pooled.shape == (2, 8, 7)
    assert torch.isfinite(pooled).all()


def test_spatial_pool_preserves_two_dimensional_layout():
    tokens = torch.arange(4 * 8, dtype=torch.float32).reshape(1, 4 * 8, 1)
    pooled = _pool_spatial_sequence(
        tokens,
        input_grid=(4, 8),
        output_grid=(2, 4),
    )
    expected = torch.nn.functional.adaptive_avg_pool2d(
        tokens.transpose(1, 2).reshape(1, 1, 4, 8), (2, 4)
    ).flatten(2).transpose(1, 2)
    torch.testing.assert_close(pooled, expected)


def test_action_predictor_has_exact_copy_current_null_contract():
    torch.manual_seed(3)
    predictor = ActionConditionedFullStatePredictor(
        latent_dim=8,
        action_dim=3,
        state_grid=(2, 3),
        hidden_dim=16,
        num_heads=4,
        num_layers=1,
    )
    with torch.no_grad():
        predictor.output_projection.weight.normal_(std=0.02)
        predictor.output_projection.bias.normal_(std=0.02)
    current = torch.randn(2, 12, 8)
    null_action = torch.zeros(2, 4, 3)
    output = predictor(current, null_action, input_grid=(3, 4))
    torch.testing.assert_close(
        output,
        _pool_spatial_sequence(
            current,
            input_grid=(3, 4),
            output_grid=(2, 3),
        ),
        atol=1.0e-6,
        rtol=1.0e-6,
    )


def test_action_predictor_accepts_bfloat16_training_inputs_with_fp32_parameters():
    """Match the DeepSpeed path: BF16 expert outputs, FP32 auxiliary head."""

    torch.manual_seed(5)
    predictor = ActionConditionedFullStatePredictor(
        latent_dim=8,
        action_dim=3,
        state_grid=(2, 3),
        hidden_dim=16,
        num_heads=4,
        num_layers=1,
    )
    with torch.no_grad():
        predictor.output_projection.weight.normal_(std=0.02)
    current = torch.randn(2, 12, 8, dtype=torch.bfloat16, requires_grad=True)
    action = torch.randn(2, 4, 3, dtype=torch.bfloat16, requires_grad=True)
    output = predictor(current, action, input_grid=(3, 4))
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    output.float().square().mean().backward()
    assert current.grad is not None and torch.isfinite(current.grad).all()
    assert action.grad is not None and torch.isfinite(action.grad).all()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in predictor.parameters()
    )


def test_full_state_alignment_trains_edit_action_and_auxiliary_predictor():
    torch.manual_seed(11)
    module = FullStateAlignment(
        latent_dim=8,
        action_dim=3,
        state_grid=(2, 3),
        hidden_dim=16,
        num_heads=4,
        num_layers=1,
        global_reduction_enabled=False,
    )
    with torch.no_grad():
        module.action_predictor.output_projection.weight.normal_(std=0.02)
    context = torch.randn(3, 12, 8, requires_grad=True)
    edit = torch.randn(3, 12, 8, requires_grad=True)
    action = torch.randn(3, 4, 3, requires_grad=True)
    target = torch.randn(3, 12, 8, requires_grad=True)
    output = module(
        context_tokens=context,
        edit_endpoint_tokens=edit,
        action_tokens=action,
        target_endpoint_tokens=target,
        spatial_shape=(3, 4),
        action_validity=torch.ones(3, 4, dtype=torch.bool),
        sample_weight=torch.tensor([1.0, 0.5, 1.0]),
    )
    assert output.total_loss.requires_grad
    assert torch.isfinite(output.total_loss)
    assert output.edit_state.shape == (3, 6, 8)
    assert output.action_state.shape == (3, 6, 8)
    assert output.target_state.shape == (3, 6, 8)
    assert {
        "loss/edit_to_full_state",
        "loss/action_to_full_state",
        "true_vs_shuffled_action_gap",
        "copy_current_error",
    }.issubset(output.metrics)

    output.total_loss.backward()
    assert edit.grad is not None and float(edit.grad.abs().sum()) > 0.0
    assert action.grad is not None and float(action.grad.abs().sum()) > 0.0
    assert context.grad is not None and float(context.grad.abs().sum()) > 0.0
    assert target.grad is None
    assert any(
        parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0
        for parameter in module.action_predictor.parameters()
    )


def _full_state_only_imagewam():
    model = object.__new__(ImageWAM)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.full_state_alignment_enabled = True
    model.full_state_alignment_config = {
        "enabled": True,
        "loss_weight": 0.02,
        "min_training_sigma": 0.05,
        "max_training_sigma": 0.90,
        "noise_weight_mode": "uniform_in_band",
    }
    model.full_state_alignment_module = FullStateAlignment(
        latent_dim=8,
        action_dim=3,
        state_grid=(2, 3),
        hidden_dim=16,
        num_heads=4,
        num_layers=1,
        global_reduction_enabled=False,
    )
    with torch.no_grad():
        model.full_state_alignment_module.action_predictor.output_projection.weight.normal_(
            std=0.02
        )
    model.train_video_scheduler = SimpleNamespace(num_train_timesteps=1000)
    model.train_action_scheduler = SimpleNamespace(num_train_timesteps=1000)
    return model


def test_imagewam_full_state_loss_uses_predicted_clean_outputs_and_fixed_target():
    torch.manual_seed(19)
    model = _full_state_only_imagewam()
    batch, tokens, horizon = 2, 12, 4
    pred_video = torch.randn(batch, tokens, 8, requires_grad=True)
    pred_action = torch.randn(batch, horizon, 3, requires_grad=True)
    target = torch.randn(batch, tokens, 8, requires_grad=True)
    image_ids = torch.zeros(batch, tokens, 4)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(3), torch.arange(4), indexing="ij"
    )
    image_ids[:, :, 1] = grid_y.flatten().float()
    image_ids[:, :, 2] = grid_x.flatten().float()
    loss, metrics = model._full_state_alignment_training_loss(
        pred_video=pred_video,
        pred_action=pred_action,
        noisy_latent=torch.randn(batch, tokens, 8),
        noisy_action=torch.randn(batch, horizon, 3),
        timestep_video=torch.full((batch,), 500.0),
        timestep_action=torch.full((batch,), 500.0),
        inputs={
            "ref_image_latents": torch.randn(batch, tokens, 8),
            "target_latent": target,
            "target_img_ids": image_ids,
            "action_is_pad": torch.zeros(batch, horizon, dtype=torch.bool),
            "action_dim_is_pad": torch.zeros(batch, 3, dtype=torch.bool),
        },
        sample={"image_is_pad": torch.zeros(batch, 2, dtype=torch.bool)},
    )
    assert loss.requires_grad and torch.isfinite(loss) and float(loss) > 0.0
    assert metrics["full_state_alignment/loss_weight"] == 0.02
    assert metrics["full_state_alignment/noise_band_valid_fraction"] == 1.0
    loss.backward()
    assert pred_video.grad is not None and float(pred_video.grad.abs().sum()) > 0
    assert pred_action.grad is not None and float(pred_action.grad.abs().sum()) > 0
    assert target.grad is None


def test_libero_screen_config_is_mask_and_sidecar_free():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(
            config_name="train",
            overrides=[
                "task=libero_flux2_klein_4b_full_state_alignment_screen_imagewam"
            ],
        )

    full_state = cfg.model.full_state_alignment
    processor = cfg.data.train.processor
    assert full_state.enabled is True
    assert full_state.target_space == "flux2_vae_latent"
    assert list(full_state.state_grid) == [8, 16]
    assert cfg.model.get("mask_enabled", False) is False
    assert not cfg.model.get("geometric_effect", {}).get("enabled", False)
    assert processor.get("mask_sidecar_dir") is None
    assert processor.get("geometry_sidecar_dir") is None
    assert cfg.max_steps == 2500
    assert cfg.resume is None


def test_base_imagewam_config_keeps_full_state_alignment_disabled():
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(
            config_name="train",
            overrides=["task=libero_flux2_klein_4b_base_imagewam"],
        )
    assert not cfg.model.get("full_state_alignment", {}).get("enabled", False)


def test_full_state_module_gets_its_explicit_optimizer_group():
    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.video_expert = nn.Linear(3, 3)
            self.action_expert = nn.Linear(3, 3)
            self.full_state_alignment_module = nn.Linear(3, 3)
            self.target_geometry_module = None
            self.target_kv_adapter = None
            self.joint_target3d_stream = None
            self.target_action_residual_expert = None
            self.target_action_xyz_adapter = None
            self.geometry_alignment_module = None
            self.cross_view_fusion_module = None
            self.geometric_effect_module = None
            self.proprio_encoder = None

    model = _ToyModel()
    cfg = OmegaConf.create(
        {
            "action_learning_rate": None,
            "video_learning_rate": None,
            "full_state_alignment_learning_rate": 3.0e-4,
        }
    )
    groups = Wan22Trainer._build_optimizer_parameter_groups(
        model,
        cfg,
        base_learning_rate=1.0e-4,
    )
    by_name = {group["name"]: group for group in groups}
    assert by_name["full_state_alignment"]["lr"] == 3.0e-4
    assert {
        id(parameter)
        for parameter in by_name["full_state_alignment"]["params"]
    } == {
        id(parameter)
        for parameter in model.full_state_alignment_module.parameters()
    }
