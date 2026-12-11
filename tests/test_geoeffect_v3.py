import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from gae_wam.models.backbones.geometric_effect_alignment import (
    GeometricEffectAlignment,
    GeometryEffectTargets,
)
from gae_wam.models.backbones.geometric_effect_v2 import (
    FastTargetGeometryEffectTeacherV2,
    RelativeTranslationSearchV2,
)
from gae_wam.models.backbones.geometric_effect_v3 import (
    FastTargetGeometryEffectTeacherV3,
    compute_3d_informativeness,
    couple_geometric_effect_gradient,
    resolve_geo_schedule,
    resolve_shared_prefix_checkpoint_spec,
    route_geometric_effect_inputs,
)
from gae_wam.models.backbones.imagewam import ImageWAM
from gae_wam.models.backbones.target_geometry import project_world_to_views
from gae_wam.trainer import Wan22Trainer


REPO_ROOT = Path(__file__).resolve().parents[1]


def _targets(batch: int = 2, effect_dim: int = 6) -> GeometryEffectTargets:
    values = torch.stack(
        (
            torch.linspace(0.1, 0.6, effect_dim),
            torch.linspace(-0.6, -0.1, effect_dim),
        )
    )[:batch]
    return GeometryEffectTargets(
        values=values,
        weights=torch.ones_like(values),
        validity=torch.ones_like(values, dtype=torch.bool),
        two_d_dim=3,
    )


def _alignment_module(**overrides) -> GeometricEffectAlignment:
    kwargs = dict(
        context_dim=8,
        edit_dim=8,
        action_dim=7,
        effect_dim=6,
        hidden_dim=16,
        edit_weight=1.0,
        action_weight=1.0,
        agreement_weight=0.5,
        shuffled_action_weight=0.0,
        detach_context=True,
        global_reduction_enabled=False,
    )
    kwargs.update(overrides)
    return GeometricEffectAlignment(**kwargs)


def test_v1_numerical_regression_remains_exact():
    torch.manual_seed(20260825)
    module = _alignment_module()
    output = module(
        context_tokens=torch.randn(2, 5, 8),
        edit_delta_tokens=torch.randn(2, 5, 8),
        action_tokens=torch.randn(2, 4, 7),
        targets=_targets(),
        sample_weight=torch.tensor([1.0, 0.7]),
        geo_loss_mode="current",
        alignment_mode="current_symmetric",
    )
    expected = {
        "edit_teacher": 0.3130785822868347,
        "action_teacher": 0.30662357807159424,
        "edit_action_agreement": 0.009213492274284363,
        "shuffled_action_ranking": 0.06631312519311905,
        "geometric_effect_total": 0.6243088841438293,
    }
    for name, value in expected.items():
        torch.testing.assert_close(
            output.losses[name], torch.tensor(value), atol=1.0e-8, rtol=0
        )


def test_full_grounded_alignment_owns_exactly_one_pair_term():
    torch.manual_seed(31)
    module = _alignment_module()
    output = module(
        context_tokens=torch.randn(1, 5, 8),
        edit_delta_tokens=torch.randn(1, 5, 8),
        action_tokens=torch.randn(1, 4, 7),
        targets=_targets(batch=1),
        geo_loss_mode="full_grounded_alignment",
        alignment_mode="none",
    )
    expected = (
        output.losses["edit_teacher"]
        + output.losses["action_teacher"]
        + 0.5 * output.losses["edit_action_agreement"]
    )
    torch.testing.assert_close(output.total_loss, expected)
    assert float(output.losses["edit_action_agreement"]) > 0.0
    assert float(
        output.metrics["geo_loss_full_grounded_alignment_active"]
    ) == 1.0


def test_shared_prefix_schedule_boundaries_and_checkpoint_name():
    cases = (
        (0, 0.0, 1),
        (19, 0.0, 1),
        (20, 0.0, 2),
        (30, 0.5, 2),
        (39, 0.95, 2),
        (40, 1.0, 3),
        (99, 1.0, 3),
    )
    for step, multiplier, stage in cases:
        decision = resolve_geo_schedule(
            mode="shared_prefix_staged",
            step=step,
            total_steps=100,
            stage1_ratio=0.20,
            geo_ramp_ratio=0.20,
        )
        assert decision.multiplier == multiplier
        assert decision.stage == stage
    spec = resolve_shared_prefix_checkpoint_spec(
        mode="shared_prefix_staged",
        total_steps=34720,
        stage1_ratio=0.20,
        enabled=True,
    )
    assert spec is not None
    assert spec.step == 6944
    assert spec.tag == "geoeffect_v3_shared_prefix_step006944"


def test_v31_gradient_coupling_schedule_and_prefix_contract():
    cases = (
        (0, 1.0, 0.0, 1),
        (9, 1.0, 0.0, 1),
        (10, 1.0, 0.0, 2),
        (15, 1.0, 0.5, 2),
        (19, 1.0, 0.9, 2),
        (20, 1.0, 1.0, 3),
        (99, 1.0, 1.0, 3),
    )
    for step, multiplier, alpha, stage in cases:
        decision = resolve_geo_schedule(
            mode="gradient_coupling_staged",
            step=step,
            total_steps=100,
            stage1_ratio=0.10,
            coupling_ramp_ratio=0.10,
        )
        assert decision.multiplier == multiplier
        assert decision.backbone_coupling_alpha == alpha
        assert decision.stage == stage

    control = resolve_geo_schedule(
        mode="gradient_coupling_staged",
        step=10,
        total_steps=100,
        stage1_ratio=0.10,
        coupling_ramp_ratio=0.10,
        control_after_shared_prefix=True,
    )
    assert control.multiplier == 0.0
    assert control.backbone_coupling_alpha == 0.0
    assert control.stage == 4

    spec = resolve_shared_prefix_checkpoint_spec(
        mode="gradient_coupling_staged",
        total_steps=34720,
        stage1_ratio=0.10,
        enabled=True,
    )
    assert spec is not None
    assert spec.step == 3472
    assert spec.tag == "geoeffect_v3_1_heads_prefix_step003472"
    assert spec.kind == "geoeffect_v3_1_heads_prefix"


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_v31_stop_gradient_interpolation_scales_only_upstream_gradient(alpha):
    torch.manual_seed(20260831)
    source = torch.randn(3, 5, requires_grad=True)
    head = torch.nn.Linear(5, 2, bias=False)
    routed = couple_geometric_effect_gradient(source, alpha)
    torch.testing.assert_close(routed, source, atol=0.0, rtol=0.0)
    head(routed).square().mean().backward()
    source_gradient = source.grad.detach().clone()
    head_gradient = head.weight.grad.detach().clone()

    reference_source = source.detach().clone().requires_grad_(True)
    reference_head = torch.nn.Linear(5, 2, bias=False)
    reference_head.load_state_dict(head.state_dict())
    reference_head(reference_source).square().mean().backward()
    torch.testing.assert_close(
        source_gradient,
        reference_source.grad * alpha,
        atol=1.0e-7,
        rtol=1.0e-6,
    )
    torch.testing.assert_close(
        head_gradient,
        reference_head.weight.grad,
        atol=1.0e-7,
        rtol=1.0e-6,
    )


def test_v31_main_loss_gradient_is_independent_of_coupling_alpha():
    torch.manual_seed(20260831)
    source = torch.randn(4, 3)
    expected = None
    for alpha in (0.0, 0.5, 1.0):
        backbone = torch.nn.Linear(3, 4)
        if expected is None:
            state = {
                name: value.detach().clone()
                for name, value in backbone.state_dict().items()
            }
        else:
            backbone.load_state_dict(state)
        hidden = backbone(source)
        main_loss = hidden.square().mean()


        couple_geometric_effect_gradient(hidden, alpha).abs().mean()
        gradient = torch.autograd.grad(main_loss, backbone.weight)[0]
        if expected is None:
            expected = gradient
        else:
            torch.testing.assert_close(gradient, expected, atol=0.0, rtol=0.0)


def test_v31_head_forward_does_not_consume_global_rng():
    torch.manual_seed(1234)
    module = _alignment_module()
    context = torch.randn(1, 5, 8)
    edit = torch.randn(1, 5, 8)
    action = torch.randn(1, 4, 7)
    before = torch.get_rng_state().clone()
    module(
        context_tokens=context.detach(),
        edit_delta_tokens=edit.detach(),
        action_tokens=action.detach(),
        targets=_targets(batch=1),
        geo_loss_mode="full_grounded_alignment",
        alignment_mode="none",
    )
    assert torch.equal(torch.get_rng_state(), before)


def test_stage1_is_imagewam_only_and_requires_no_teacher_payload():
    model = object.__new__(ImageWAM)
    torch.nn.Module.__init__(model)
    model.geometric_effect_enabled = True
    model.geometric_effect_module = torch.nn.Identity()
    model.geometric_effect_config = {"loss_weight": 0.02}
    model.geometric_effect_geo_schedule = "shared_prefix_staged"
    model.geometric_effect_geo_stage1_ratio = 0.20
    model.geometric_effect_geo_ramp_ratio = 0.20
    model._training_step = 5
    model._training_total_steps = 100
    pred_video = torch.randn(1, 3, 4, requires_grad=True)
    loss, metrics = model._geometric_effect_training_loss(
        pred_video=pred_video,
        pred_action=torch.randn(1, 2, 3, requires_grad=True),
        noisy_latent=torch.randn(1, 3, 4),
        noisy_action=torch.randn(1, 2, 3),
        timestep_video=torch.ones(1),
        timestep_action=torch.ones(1),
        inputs={},
        sample={},
    )
    assert float(loss) == 0.0
    assert metrics["geometric_effect/stage1_imagewam_only"] == 1.0


class _StaticEffectTeacher(torch.nn.Module):
    enable_3d = False
    effect_dim = 6

    def forward(self, **kwargs):
        return _targets(batch=int(kwargs["current_masks"].shape[0]))


def _minimal_v3_loss_model(loss_weight: float) -> ImageWAM:
    model = object.__new__(ImageWAM)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.geometric_effect_enabled = True
    model.geometric_effect_supervision_mode = "geometry_teacher"
    model.geometric_effect_teacher_3d_version = "fast_v3"
    model.geometric_effect_geo_loss_mode = "full_grounded_alignment"
    model.geometric_effect_alignment_mode = "none"
    model.geometric_effect_coupling_schedule = "joint"
    model.geometric_effect_stage_ratios = (0.2, 0.3, 0.5)
    model.geometric_effect_geo_schedule = "shared_prefix_staged"
    model.geometric_effect_geo_stage1_ratio = 0.20
    model.geometric_effect_geo_ramp_ratio = 0.20
    model.geometric_effect_gradient_routing_mode = "full"
    model.geometric_effect_config = {
        "enabled": True,
        "min_views": 2,
        "loss_weight": float(loss_weight),
        "min_training_sigma": 0.05,
        "max_training_sigma": 0.90,
        "noise_weight_mode": "uniform_in_band",
    }
    model.geometric_effect_teacher = _StaticEffectTeacher()
    model.geometric_effect_module = GeometricEffectAlignment(
        context_dim=8,
        edit_dim=8,
        action_dim=7,
        effect_dim=6,
        hidden_dim=16,
        global_reduction_enabled=False,
    )
    model.train_video_scheduler = SimpleNamespace(num_train_timesteps=1000)
    model.train_action_scheduler = SimpleNamespace(num_train_timesteps=1000)
    model._training_step = 50
    model._training_total_steps = 100
    return model


def test_v3_branch_adds_only_geoeffect_after_shared_prefix():
    control = _minimal_v3_loss_model(loss_weight=0.0)
    method = _minimal_v3_loss_model(loss_weight=0.02)
    method.geometric_effect_module.load_state_dict(
        control.geometric_effect_module.state_dict(), strict=True
    )
    batch, views, steps = 1, 2, 2
    common = dict(
        pred_video=torch.randn(batch, 5, 8, requires_grad=True),
        pred_action=torch.randn(batch, 4, 7, requires_grad=True),
        noisy_latent=torch.randn(batch, 5, 8),
        noisy_action=torch.randn(batch, 4, 7),
        timestep_video=torch.full((batch,), 500.0),
        timestep_action=torch.full((batch,), 500.0),
        inputs={
            "ref_image_latents": torch.randn(batch, 5, 8),
            "action_is_pad": torch.zeros(batch, 4, dtype=torch.bool),
            "action_dim_is_pad": torch.zeros(batch, 7, dtype=torch.bool),
        },
        sample={
            "target_masks": torch.ones(batch, views, steps, 1, 8, 8),
            "target_mask_valid": torch.ones(
                batch, views, steps, dtype=torch.bool
            ),
            "target_mask_confidence": torch.ones(batch, views, steps),
            "image_is_pad": torch.zeros(batch, steps, dtype=torch.bool),
        },
    )
    control_loss, _ = control._geometric_effect_training_loss(**common)
    method_loss, metrics = method._geometric_effect_training_loss(**common)
    assert float(control_loss) == 0.0
    assert float(method_loss) > 0.0
    assert metrics["geometric_effect/loss_weight"] == 0.02
    assert metrics["geometric_effect/full_grounded_alignment_active"] == 1.0


def test_v31_stage1_trains_effect_heads_but_not_predicted_backbone_outputs():
    model = _minimal_v3_loss_model(loss_weight=0.02)
    model.geometric_effect_geo_schedule = "gradient_coupling_staged"
    model.geometric_effect_geo_stage1_ratio = 0.10
    model.geometric_effect_geo_coupling_ramp_ratio = 0.10
    model.geometric_effect_control_after_shared_prefix = False
    model._training_step = 5
    pred_video = torch.randn(1, 5, 8, requires_grad=True)
    pred_action = torch.randn(1, 4, 7, requires_grad=True)
    context = torch.randn(1, 5, 8, requires_grad=True)
    loss, metrics = model._geometric_effect_training_loss(
        pred_video=pred_video,
        pred_action=pred_action,
        noisy_latent=torch.randn(1, 5, 8),
        noisy_action=torch.randn(1, 4, 7),
        timestep_video=torch.full((1,), 500.0),
        timestep_action=torch.full((1,), 500.0),
        inputs={
            "ref_image_latents": context,
            "action_is_pad": torch.zeros(1, 4, dtype=torch.bool),
            "action_dim_is_pad": torch.zeros(1, 7, dtype=torch.bool),
        },
        sample={
            "target_masks": torch.ones(1, 2, 2, 1, 8, 8),
            "target_mask_valid": torch.ones(1, 2, 2, dtype=torch.bool),
            "target_mask_confidence": torch.ones(1, 2, 2),
            "image_is_pad": torch.zeros(1, 2, dtype=torch.bool),
        },
    )
    loss.backward()
    for value in (pred_video, pred_action, context):
        assert value.grad is None or float(value.grad.abs().sum()) == 0.0
    assert (
        model.geometric_effect_module.edit_head.predictor[-1].weight.grad
        is not None
    )
    assert (
        model.geometric_effect_module.action_head.predictor[-1].weight.grad
        is not None
    )
    assert metrics["geometric_effect/geo_loss_weight"] == 0.02
    assert metrics["geometric_effect/geo_backbone_coupling_alpha"] == 0.0
    assert metrics["geometric_effect/stage1_effect_heads_only"] == 1.0


def test_3d_informativeness_rejects_noise_dominated_motion():
    score = compute_3d_informativeness(
        torch.tensor(
            [[0.0, 0.0, 0.0], [0.002, 0.0, 0.0], [0.20, 0.0, 0.0]]
        ),
        validity=torch.tensor([False, True, True]),
        motion_scale=0.20,
    )
    torch.testing.assert_close(score, torch.tensor([0.0, 0.01, 1.0]))


def test_fast_v3_reuses_relative_translation_and_weights_information(monkeypatch):
    values = torch.tensor(
        [[0.0, 0.0, 0.0, 0.01, 0.0, 0.0],
         [0.0, 0.0, 0.0, 1.00, 0.0, 0.0]]
    )
    base_targets = GeometryEffectTargets(
        values=values,
        weights=torch.tensor(
            [[1.0, 1.0, 1.0, 0.8, 0.8, 0.8],
             [1.0, 1.0, 1.0, 0.8, 0.8, 0.8]]
        ),
        validity=torch.ones(2, 6, dtype=torch.bool),
        two_d_dim=3,
    )
    monkeypatch.setattr(
        FastTargetGeometryEffectTeacherV2,
        "forward",
        lambda self, **kwargs: base_targets,
    )
    teacher = FastTargetGeometryEffectTeacherV3(
        max_views=1,
        xyz_scale=(0.20, 0.20, 0.20),
        informativeness_motion_scale=0.20,
    )
    output = teacher()
    assert isinstance(teacher.translation_search, RelativeTranslationSearchV2)
    torch.testing.assert_close(
        output.weights[:, 3], torch.tensor([0.008, 0.8])
    )
    assert float(output.metrics["3d_valid_ratio"]) == 1.0
    assert float(output.metrics["3d_teacher_confidence_mean"]) > 0.79


def test_fast_v3_relative_translation_retains_six_axis_regression():
    size = 192
    points = torch.tensor([[[0.0, 0.0, 0.8], [0.002, 0.002, 0.8]]])
    intrinsics = (
        torch.tensor(
            [[180.0, 0.0, 95.5], [0.0, 180.0, 95.5], [0.0, 0.0, 1.0]]
        )
        .view(1, 1, 3, 3)
        .expand(1, 3, -1, -1)
        .clone()
    )
    extrinsics = torch.eye(4).view(1, 1, 4, 4).expand(1, 3, -1, -1).clone()
    extrinsics[:, 1, 0, 3] = -0.20
    extrinsics[:, 2, 1, 3] = -0.20
    sizes = torch.full((1, 3, 2), size, dtype=torch.int64)
    teacher = FastTargetGeometryEffectTeacherV3(
        max_views=3,
        translation_range_m=(0.10, 0.10, 0.10),
        translation_coarse_steps=11,
        translation_fine_steps=5,
        translation_distance_map_size=128,
        translation_boundary_samples=256,
        translation_max_reprojection_error=0.35,
    )
    view_valid = torch.ones(1, 3, dtype=torch.bool)
    for expected in (
        (-0.04, 0.0, 0.0),
        (0.04, 0.0, 0.0),
        (0.0, -0.04, 0.0),
        (0.0, 0.04, 0.0),
        (0.0, 0.0, -0.06),
        (0.0, 0.0, 0.06),
    ):
        pixel, _, _ = project_world_to_views(
            points[:, :1] + torch.tensor(expected).view(1, 1, 3),
            intrinsics,
            extrinsics,
            sizes,
        )
        endpoint_masks = torch.zeros(1, 3, 1, size, size)
        for view in range(3):
            x = int(round(float(pixel[0, view, 0, 0])))
            y = int(round(float(pixel[0, view, 0, 1])))
            endpoint_masks[0, view, 0, y - 2 : y + 3, x - 2 : x + 3] = 1.0
        output = teacher.translation_search(
            current_points=points,
            point_validity=torch.ones(1, 2, dtype=torch.bool),
            point_confidence=torch.ones(1, 2),
            endpoint_masks=endpoint_masks,
            endpoint_mask_validity=view_valid,
            endpoint_mask_confidence=torch.ones(1, 3),
            endpoint_intrinsics=intrinsics,
            endpoint_world_to_camera=extrinsics,
            endpoint_image_sizes=sizes,
            endpoint_view_validity=view_valid,
            current_mask_quality=torch.ones(1),
        )
        axis = next(index for index, value in enumerate(expected) if value)
        assert bool(output.validity[0])
        assert float(output.translation_world[0, axis]) * expected[axis] > 0.0
        torch.testing.assert_close(
            output.translation_world[0, axis],
            torch.tensor(expected[axis]),
            atol=0.011,
            rtol=0.0,
        )


def test_effect_heads_only_routes_only_geo_gradient_away_from_backbone():
    torch.manual_seed(41)
    backbone = torch.nn.Linear(4, 8)
    module = _alignment_module()
    source = torch.randn(1, 5, 4)
    edit = backbone(source)
    action_source = torch.randn(1, 4, 4)
    action_projection = torch.nn.Linear(8, 7)
    action = action_projection(backbone(action_source))
    context, routed_edit, routed_action = route_geometric_effect_inputs(
        mode="effect_heads_only",
        context_tokens=edit,
        edit_delta_tokens=edit,
        action_tokens=action,
    )
    output = module(
        context_tokens=context,
        edit_delta_tokens=routed_edit,
        action_tokens=routed_action,
        targets=_targets(batch=1),
        geo_loss_mode="full_grounded_alignment",
        alignment_mode="none",
    )
    output.total_loss.backward()
    assert backbone.weight.grad is None
    assert module.edit_head.predictor[-1].weight.grad is not None
    assert module.action_head.predictor[-1].weight.grad is not None

    backbone.zero_grad(set_to_none=True)
    main_loss = backbone(source).square().mean()
    main_loss.backward()
    assert backbone.weight.grad is not None
    assert float(backbone.weight.grad.abs().sum()) > 0.0


def test_full_routing_allows_geo_gradient_into_backbone():
    torch.manual_seed(43)
    backbone = torch.nn.Linear(4, 8)
    action_projection = torch.nn.Linear(8, 7)
    source = torch.randn(1, 5, 4)
    action_source = torch.randn(1, 4, 4)
    edit = backbone(source)
    action = action_projection(backbone(action_source))
    context, routed_edit, routed_action = route_geometric_effect_inputs(
        mode="full",
        context_tokens=edit,
        edit_delta_tokens=edit,
        action_tokens=action,
    )
    output = _alignment_module()(
        context_tokens=context,
        edit_delta_tokens=routed_edit,
        action_tokens=routed_action,
        targets=_targets(batch=1),
        geo_loss_mode="full_grounded_alignment",
        alignment_mode="none",
    )
    output.total_loss.backward()
    assert backbone.weight.grad is not None
    assert float(backbone.weight.grad.abs().sum()) > 0.0


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)

    def save_checkpoint(self, path, optimizer=None, step=None):
        torch.save({"model": self.state_dict(), "step": step}, path)


class _Sampler:
    def __init__(self):
        self.epoch = None
        self.batch = None

    def set_epoch_offset(self, value):
        self.epoch = int(value)

    def set_resume_batch_offset(self, value):
        self.batch = int(value)

    def clear_resume_batch_offset(self):
        self.batch = 0


class _StateAccelerator:
    def __init__(self, model, optimizer, scheduler):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.is_main_process = True
        self.num_processes = 1

    def unwrap_model(self, model):
        return model

    def wait_for_everyone(self):
        return None

    def save_state(self, output_dir):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "rng": torch.get_rng_state(),
            },
            Path(output_dir) / "lightweight_state.pt",
        )

    def load_state(self, input_dir):
        payload = torch.load(
            Path(input_dir) / "lightweight_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        self.model.load_state_dict(payload["model"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        torch.set_rng_state(payload["rng"])


def _checkpoint_harness(root: Path):
    model = _TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: 1.0 - 0.01 * step
    )
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.model = model
    trainer.optimizer = optimizer
    trainer.scheduler = scheduler
    trainer.accelerator = _StateAccelerator(model, optimizer, scheduler)
    trainer.global_step = 20
    trainer.epoch = 1
    trainer.batch_in_epoch = 7
    trainer.max_steps = 100
    trainer.batch_size = 1
    trainer.gradient_accumulation_steps = 1
    trainer.seed = 42
    trainer.train_dataset = [0, 1, 2]
    trainer.keep_latest_state_only = False
    trainer.save_training_state = True
    trainer.weights_dir = str(root / "weights")
    trainer.state_dir = str(root / "state")
    trainer.train_sampler = _Sampler()
    Path(trainer.weights_dir).mkdir(parents=True, exist_ok=True)
    Path(trainer.state_dir).mkdir(parents=True, exist_ok=True)
    return trainer


def _optimizer_update(trainer, value):
    trainer.optimizer.zero_grad(set_to_none=True)
    loss = trainer.model.linear(value).square().mean()
    loss.backward()
    trainer.optimizer.step()
    trainer.scheduler.step()


def test_shared_prefix_checkpoint_restores_complete_training_state(tmp_path):
    trainer = _checkpoint_harness(tmp_path / "source")
    _optimizer_update(trainer, torch.tensor([[1.0, -1.0]]))
    trainer.global_step = 21
    saved_rng = torch.get_rng_state().clone()
    info = trainer.save_checkpoint(
        step_tag="geoeffect_v3_shared_prefix_step000021",
        checkpoint_kind="geoeffect_v3_shared_prefix",
    )
    saved_model = {
        name: value.detach().clone()
        for name, value in trainer.model.state_dict().items()
    }
    saved_lr = trainer.optimizer.param_groups[0]["lr"]
    saved_scheduler_epoch = trainer.scheduler.last_epoch

    with torch.no_grad():
        trainer.model.linear.weight.add_(10.0)
    trainer.optimizer.param_groups[0]["lr"] = 0.5
    trainer.scheduler.last_epoch = 99
    trainer.global_step = 0
    trainer.epoch = 0
    trainer.batch_in_epoch = 0
    torch.rand(8)
    trainer.load_training_state(info["state_path"])

    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, saved_model[name])
    assert trainer.global_step == 21
    assert trainer.epoch == 1
    assert trainer.batch_in_epoch == 7
    assert trainer.scheduler.last_epoch == saved_scheduler_epoch
    assert trainer.optimizer.param_groups[0]["lr"] == saved_lr
    assert torch.equal(torch.get_rng_state(), saved_rng)


def test_two_control_branches_resume_equivalently(tmp_path):
    source = _checkpoint_harness(tmp_path / "source")
    _optimizer_update(source, torch.tensor([[0.5, -0.25]]))
    info = source.save_checkpoint(
        step_tag="geoeffect_v3_shared_prefix_step000020",
        checkpoint_kind="geoeffect_v3_shared_prefix",
    )
    branches = []
    for name in ("a", "b"):
        branch = _checkpoint_harness(tmp_path / name)
        branch.load_training_state(info["state_path"])
        _optimizer_update(branch, torch.tensor([[0.25, 0.75]]))
        branches.append(branch)
    for (name_a, value_a), (name_b, value_b) in zip(
        branches[0].model.state_dict().items(),
        branches[1].model.state_dict().items(),
    ):
        assert name_a == name_b
        torch.testing.assert_close(value_a, value_b, atol=0.0, rtol=0.0)
    assert branches[0].scheduler.last_epoch == branches[1].scheduler.last_epoch


def test_v31_heads_only_prefix_preserves_preclip_backbone_trajectory():
    class TinyPath(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(3, 4)
            self.effect_head = torch.nn.Linear(4, 2)

    torch.manual_seed(91)
    imagewam_only = TinyPath()
    heads_only = TinyPath()
    heads_only.load_state_dict(imagewam_only.state_dict())
    optimizers = [
        torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": 1.0e-3},
                {"params": model.effect_head.parameters(), "lr": 1.0e-3},
            ]
        )
        for model in (imagewam_only, heads_only)
    ]
    batches = [torch.randn(5, 3) for _ in range(3)]
    targets = [torch.randn(5, 2) for _ in range(3)]
    initial_head = {
        name: value.detach().clone()
        for name, value in heads_only.effect_head.state_dict().items()
    }
    for batch, target in zip(batches, targets):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        control_hidden = imagewam_only.backbone(batch)
        method_hidden = heads_only.backbone(batch)
        control_hidden.square().mean().backward()
        (
            method_hidden.square().mean()
            + heads_only.effect_head(
                couple_geometric_effect_gradient(method_hidden, 0.0)
            ).sub(target).square().mean()
        ).backward()
        for control_parameter, method_parameter in zip(
            imagewam_only.backbone.parameters(),
            heads_only.backbone.parameters(),
        ):
            torch.testing.assert_close(
                control_parameter.grad,
                method_parameter.grad,
                atol=0.0,
                rtol=0.0,
            )
        for optimizer in optimizers:
            optimizer.step()

    for control_parameter, method_parameter in zip(
        imagewam_only.backbone.parameters(), heads_only.backbone.parameters()
    ):
        torch.testing.assert_close(
            control_parameter, method_parameter, atol=0.0, rtol=0.0
        )
    assert any(
        not torch.equal(value, initial_head[name])
        for name, value in heads_only.effect_head.state_dict().items()
    )


def test_v31_exposure_accumulators_distinguish_heads_and_backbone():
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.geoeffect_nominal_exposure = 0.0
    trainer.geoeffect_lr_weighted_head_exposure = 0.0
    trainer.geoeffect_lr_weighted_backbone_exposure = 0.0
    metrics = {
        "geometric_effect/geo_loss_weight": 0.02,
        "geometric_effect/geo_backbone_coupling_alpha": 0.5,
        "geometric_effect/global_lr": 1.0e-4,
        "geometric_effect/effect_head_lr": 1.0e-4,
    }
    trainer._update_geoeffect_exposure(metrics)
    assert trainer.geoeffect_nominal_exposure == pytest.approx(0.02)
    assert trainer.geoeffect_lr_weighted_head_exposure == pytest.approx(2.0e-6)
    assert trainer.geoeffect_lr_weighted_backbone_exposure == pytest.approx(1.0e-6)
    assert metrics["geometric_effect/geo_nominal_exposure"] == pytest.approx(0.02)


def test_v31_checkpoint_restores_exposure_and_full_state(tmp_path):
    trainer = _checkpoint_harness(tmp_path / "v31")
    trainer.geoeffect_nominal_exposure = 12.5
    trainer.geoeffect_lr_weighted_head_exposure = 0.012
    trainer.geoeffect_lr_weighted_backbone_exposure = 0.004
    _optimizer_update(trainer, torch.tensor([[0.2, -0.4]]))
    info = trainer.save_checkpoint(
        step_tag="geoeffect_v3_1_heads_prefix_step000020",
        checkpoint_kind="geoeffect_v3_1_heads_prefix",
    )
    trainer.geoeffect_nominal_exposure = 0.0
    trainer.geoeffect_lr_weighted_head_exposure = 0.0
    trainer.geoeffect_lr_weighted_backbone_exposure = 0.0
    trainer.load_training_state(info["state_path"])
    assert trainer.geoeffect_nominal_exposure == pytest.approx(12.5)
    assert trainer.geoeffect_lr_weighted_head_exposure == pytest.approx(0.012)
    assert trainer.geoeffect_lr_weighted_backbone_exposure == pytest.approx(0.004)


def test_v3_and_v2_configs_are_opt_in_and_inference_graph_is_unchanged():
    v1 = OmegaConf.load(
        REPO_ROOT / "configs/model/geoeffect_imagewam_flux2_klein_4b.yaml"
    )
    v2 = OmegaConf.load(
        REPO_ROOT
        / "configs/model/geoeffect_v2_preimplementation_imagewam_flux2_klein_4b.yaml"
    )
    v3 = OmegaConf.load(
        REPO_ROOT
        / "configs/model/geoeffect_v3_preimplementation_imagewam_flux2_klein_4b.yaml"
    )
    assert v1.geometric_effect.geo_loss.mode == "current"
    assert v1.geometric_effect.teacher_3d.version == "v1"
    assert v2.geometric_effect.geo_loss.mode == "shared_anchor"
    assert v2.geometric_effect.teacher_3d.version == "fast_v2"
    assert v3.geometric_effect.geo_loss.mode == "full_grounded_alignment"
    assert v3.geometric_effect.teacher_3d.version == "fast_v3"
    assert v3.geometric_effect.training.geo_schedule == "shared_prefix_staged"
    assert v3.geometric_effect.gradient_routing.mode == "full"


    activation = "geoeffect_v3_preimplementation_imagewam_flux2_klein_4b"
    assert not any(
        activation in path.read_text(encoding="utf-8")
        for path in (REPO_ROOT / "configs/task").glob("*.yaml")
    )
    assert not any(
        activation in path.read_text(encoding="utf-8")
        for path in (REPO_ROOT / "scripts").rglob("*.sh")
    )
    for method in (ImageWAM.infer, ImageWAM.infer_action_flux2):
        source = inspect.getsource(method)
        assert "geometric_effect_v3" not in source
        assert "geometric_effect_module" not in source


def test_v3_model_and_data_configs_compose_only_when_selected():
    GlobalHydra.instance().clear()
    overrides = [
        "task=libero_flux2_klein_4b_base_imagewam",
        "model=geoeffect_v3_preimplementation_imagewam_flux2_klein_4b",
        "data=libero_geoeffect_v3_preimplementation_pair",
        "data.train.dataset_dirs=[/tmp/libero]",
        "data.train.qwen_text_cache_dir=/tmp/qwen",
        "data.train.processor.mask_sidecar_dir=/tmp/masks",
        "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
        "model.flux2_model_path=/tmp/flux.safetensors",
        "model.ae_model_path=/tmp/ae.safetensors",
        "model.qwen3_model_spec=/tmp/qwen-model",
        "model.action_dit_pretrained_path=/tmp/action-init.pt",
    ]
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "configs"), version_base="1.3"
    ):
        cfg = compose(config_name="train", overrides=overrides)
    assert cfg.model.geometric_effect.geo_loss.mode == "full_grounded_alignment"
    assert cfg.model.geometric_effect.teacher_3d.version == "fast_v3"
    assert cfg.model.geometric_effect.training.stage1_ratio == 0.20
    assert cfg.model.geometric_effect.training.geo_ramp_ratio == 0.20
    assert cfg.data.train.processor.mask_temporal_radius == 2
    assert not bool(cfg.stop_after_shared_prefix)


def test_v3_branch_configs_preserve_one_shared_architecture():
    GlobalHydra.instance().clear()
    base_overrides = [
        "task=libero_flux2_klein_4b_base_imagewam",
        "data=libero_geoeffect_v3_preimplementation_pair",
        "data.train.dataset_dirs=[/tmp/libero]",
        "data.train.qwen_text_cache_dir=/tmp/qwen",
        "data.train.processor.mask_sidecar_dir=/tmp/masks",
        "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
        "model.flux2_model_path=/tmp/flux.safetensors",
        "model.ae_model_path=/tmp/ae.safetensors",
        "model.qwen3_model_spec=/tmp/qwen-model",
        "model.action_dit_pretrained_path=/tmp/action-init.pt",
    ]
    model_names = {
        "geoeffect_v3_preimplementation_control_imagewam_flux2_klein_4b": (
            0.0,
            "full_grounded_alignment",
            "full",
        ),
        "geoeffect_v3_preimplementation_shared_anchor_imagewam_flux2_klein_4b": (
            0.02,
            "shared_anchor",
            "full",
        ),
        "geoeffect_v3_preimplementation_heads_only_imagewam_flux2_klein_4b": (
            0.02,
            "full_grounded_alignment",
            "effect_heads_only",
        ),
    }
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "configs"), version_base="1.3"
    ):
        for name, expected in model_names.items():
            cfg = compose(
                config_name="train",
                overrides=[f"model={name}", *base_overrides],
            )
            assert float(cfg.model.geometric_effect.loss_weight) == expected[0]
            assert cfg.model.geometric_effect.geo_loss.mode == expected[1]
            assert cfg.model.geometric_effect.gradient_routing.mode == expected[2]
            assert cfg.model.geometric_effect.teacher_3d.version == "fast_v3"
            assert (
                cfg.model.geometric_effect.training.geo_schedule
                == "shared_prefix_staged"
            )


@pytest.mark.parametrize(
    ("task_name", "expected_schedule", "save_shared_prefix"),
    [
        (
            "libero_flux2_klein_4b_geoeffect_v3_fast_from_start_imagewam",
            "from_start",
            False,
        ),
        (
            "libero_flux2_klein_4b_geoeffect_v3_fast_staged_imagewam",
            "shared_prefix_staged",
            True,
        ),
    ],
)
def test_fast_v3_formal_training_tasks_are_paper_matched(
    task_name, expected_schedule, save_shared_prefix
):
    GlobalHydra.instance().clear()
    overrides = [
        f"task={task_name}",
        "data.train.dataset_dirs=[/tmp/libero]",
        "data.train.qwen_text_cache_dir=/tmp/qwen",
        "data.train.processor.mask_sidecar_dir=/tmp/masks",
        "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
        "model.flux2_model_path=/tmp/flux.safetensors",
        "model.ae_model_path=/tmp/ae.safetensors",
        "model.qwen3_model_spec=/tmp/qwen-model",
        "model.action_dit_pretrained_path=/tmp/action-init.pt",
    ]
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "configs"), version_base="1.3"
    ):
        cfg = compose(config_name="train", overrides=overrides)

    effect = cfg.model.geometric_effect
    assert effect.enabled is True
    assert float(effect.loss_weight) == 0.02
    assert effect.geo_loss.mode == "full_grounded_alignment"
    assert effect.teacher_3d.version == "fast_v3"
    assert effect.teacher_3d.informativeness.enabled is True
    assert effect.teacher_3d.informativeness.motion_scale is None
    assert effect.alignment.mode == "none"
    assert effect.gradient_routing.mode == "full"
    assert effect.training.geo_schedule == expected_schedule
    assert effect.training.save_shared_prefix_checkpoint is save_shared_prefix
    assert float(effect.training.stage1_ratio) == 0.20
    assert float(effect.training.geo_ramp_ratio) == 0.20
    assert cfg.data.train.processor.mask_temporal_radius == 2
    assert cfg.data.train.video_augmentation.geometry_consistent_spatial is True
    assert cfg.data.train.context_len == 128
    assert cfg.model.mask_enabled is False
    assert cfg.resume is None


@pytest.mark.parametrize(
    ("task_name", "is_control"),
    [
        (
            "libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_imagewam",
            False,
        ),
        (
            "libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_control_imagewam",
            True,
        ),
    ],
)
def test_v31_configs_keep_v1_teacher_and_only_change_coupling_schedule(
    task_name, is_control
):
    GlobalHydra.instance().clear()
    overrides = [
        f"task={task_name}",
        "data.train.dataset_dirs=[/tmp/libero]",
        "data.train.qwen_text_cache_dir=/tmp/qwen",
        "data.train.processor.mask_sidecar_dir=/tmp/masks",
        "data.train.processor.geometry_sidecar_dir=/tmp/geometry",
        "model.flux2_model_path=/tmp/flux.safetensors",
        "model.ae_model_path=/tmp/ae.safetensors",
        "model.qwen3_model_spec=/tmp/qwen-model",
        "model.action_dit_pretrained_path=/tmp/action-init.pt",
    ]
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "configs"), version_base="1.3"
    ):
        cfg = compose(config_name="train", overrides=overrides)

    effect = cfg.model.geometric_effect
    assert effect.teacher_3d.version == "v1"
    assert effect.geo_loss.mode == "full_grounded_alignment"
    assert effect.alignment.mode == "none"
    assert effect.gradient_routing.mode == "full"
    assert effect.training.geo_schedule == "gradient_coupling_staged"
    assert float(effect.training.stage1_ratio) == 0.10
    assert float(effect.training.coupling_ramp_ratio) == 0.10
    assert bool(effect.training.control_after_shared_prefix) is is_control
    assert float(effect.loss_weight) == 0.02
    assert cfg.data.train.video_augmentation.geometry_consistent_spatial is True
    assert cfg.data.train.context_len == 128
    assert cfg.model.mask_enabled is False
    assert cfg.resume is None


    task_token = "geoeffect_v3_1_gradient_coupling"
    assert not any(
        task_token in path.read_text(encoding="utf-8")
        for path in (REPO_ROOT / "scripts/flux2").glob("*.sh")
    )
