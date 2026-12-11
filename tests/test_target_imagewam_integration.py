import copy
import math
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import pytest
from omegaconf import OmegaConf

from gae_wam.models.backbones.imagewam import ImageWAM
from gae_wam.models.backbones.action_dit_flux2 import Flux2ActionHead
from gae_wam.models.backbones.target_geometry import TargetModuleOutput
from gae_wam.trainer import Wan22Trainer


class _Expert(nn.Module):
    def __init__(self, hidden_dim=16):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.hidden_dim = hidden_dim
        self.action_dim = 7
        self.double_layers = 0
        self.single_layers = 0
        self.blocks = nn.ModuleList()
        self.head = Flux2ActionHead(hidden_dim, self.action_dim)

    def adapt_checkpoint_state_for_mask(self, state, *, prefix):
        del prefix
        return state

    def post_dit(self, tokens, pre_state):
        return self.head(tokens, pre_state["t_mod"]["vec"])


class _Mot(nn.Module):
    block_protocol = "flux2"

    def __init__(self):
        super().__init__()
        self.mixtures = nn.ModuleDict(
            {"video": _Expert(), "action": _Expert()}
        )
        self.num_kv_heads = 2
        self.attn_head_dim = 8


def _model(
    enabled=True,
    target_kv_layer_stride=1,
    freeze_video_backbone=True,
    joint_stream=False,
    action_residual=False,
    freeze_base=False,
    action_mode="current",
    utility_runtime_gate=False,
    conditional_minus_null=False,
    geometry_contrast=None,
    residual_math_version=None,
    detach_target_condition=False,
    global_masked_mean=False,
    freeze_target_condition=False,
    require_triangulated_reference=False,
    xyz_adapter=False,
    xyz_reference_frame="agent_relative_world_xyz",
):
    mot = _Mot()
    return ImageWAM(
        video_expert=mot.mixtures["video"],
        action_expert=mot.mixtures["action"],
        mot=mot,
        vae=nn.Identity(),
        text_dim=12,
        stack="flux2",
        target_module_config={
            "enabled": enabled,
            "mode": "target_3d",
            "token_dim": 32,
            "num_tokens": 8,
            "num_refine_layers": 1,
            "samples_per_view": 2,
            "freeze_video_backbone": freeze_video_backbone,
            "target_kv_layer_stride": target_kv_layer_stride,
            "predict_future_tokens": False,
            "joint_target3d_stream_enabled": joint_stream,
            "joint_stream_num_layers": 1,
            "joint_stream_num_heads": 4,
            "max_views": 3,
            "target_action_residual_enabled": action_residual,
            "target_action_interface": (
                "explicit_xyz_late_adapter_v1" if xyz_adapter else None
            ),
            "target_action_xyz_adapter_enabled": xyz_adapter,
            "target_action_xyz_use_target_tokens": False,
            "target_action_xyz_reference_frame": (
                xyz_reference_frame if xyz_adapter else None
            ),
            "target_action_xyz_adapter_dim": 16,
            "target_action_xyz_num_heads": 4,
            "target_action_xyz_workspace_scale": [0.5, 0.5, 0.5],
            "target_action_xyz_continuous_quality_enabled": xyz_adapter,
            "target_action_xyz_quality_floor": 0.25,
            "target_action_xyz_global_weighted_mean_enabled": False,
            "target_action_supervision_scope": (
                "geometry_valid" if xyz_adapter else "high_teacher"
            ),
            "target_action_shuffled_every": 0 if xyz_adapter else 2,
            "target_action_mode": action_mode,
            "target_kv_enabled": not (action_residual or xyz_adapter),
            "target_film_enabled": False,
            "target_action_residual_hidden_dim": 16,
            "target_action_residual_num_layers": 1,
            "target_action_residual_num_heads": 4,
            "target_action_conditional_minus_null_enabled": conditional_minus_null,
            **(
                {}
                if geometry_contrast is None
                else {
                    "target_action_geometry_contrast_enabled": bool(
                        geometry_contrast
                    )
                }
            ),
            **(
                {}
                if residual_math_version is None
                else {
                    "target_action_residual_math_version": str(
                        residual_math_version
                    )
                }
            ),
            "target_action_detach_target_condition": detach_target_condition,
            "target_action_global_masked_mean_enabled": global_masked_mean,
            "target_action_require_triangulated_reference": (
                require_triangulated_reference
            ),
            "target_action_freeze_base": freeze_base,
            "target_action_freeze_target_condition": freeze_target_condition,
            "target_action_utility_enabled": not xyz_adapter,
            "target_action_utility_runtime_gate_enabled": utility_runtime_gate,
        },
    )


def _target_output_with_future(batch: int = 2) -> TargetModuleOutput:
    return TargetModuleOutput(
        current_tokens=torch.randn(batch, 8, 32),
        current_reference=torch.randn(batch, 8, 3),
        current_uncertainty=torch.full((batch, 8, 3), 0.10),
        current_visibility=torch.ones(batch, 8),
        future_tokens=torch.randn(batch, 8, 32),
        future_reference=torch.randn(batch, 8, 3),
        future_uncertainty=torch.full((batch, 8, 3), 0.20),
        future_visibility=torch.ones(batch, 8),
        future_geometry_confidence=torch.full((batch, 8), 0.40),
        auxiliary={
            "target_kv_confidence": torch.full((batch, 8), 0.80),
            "semantic_reliability_routed_score": torch.full((batch, 1), 0.01),
        },
    )


@pytest.mark.parametrize(
    ("mode", "expected_current", "expected_future"),
    (("current", 8, 0), ("future", 0, 8), ("current_future", 8, 8)),
)
def test_legacy_target_action_mode_filters_real_kv_segments(
    mode: str, expected_current: int, expected_future: int
):
    model = _model(enabled=True, action_mode=mode)
    model.target_kv_adapter.pad_missing_future = False
    output = _target_output_with_future()
    cache = model._build_target_kv_cache(output)
    assert cache["current_len"] == expected_current
    assert cache["future_len"] == expected_future
    assert cache["num_tokens"] == expected_current + expected_future
    assert bool(output.auxiliary["target_action_mode_current"].all()) == (
        expected_current > 0
    )
    assert bool(output.auxiliary["target_action_mode_future"].all()) == (
        expected_future > 0
    )


def test_legacy_future_only_gate_uses_future_geometry_not_current_semantics():
    model = _model(enabled=True, action_mode="future")
    model.target_kv_adapter.reliability_gate_enabled = True
    model.target_kv_adapter.semantic_reliability_enabled = True
    model.target_kv_adapter.reliability_score_mode = (
        "semantic_with_geometry_bypass"
    )
    model.target_kv_adapter.reliability_low = 0.20
    model.target_kv_adapter.reliability_high = 0.60
    output = _target_output_with_future(batch=1)
    cache = model._build_target_kv_cache(output)
    expected_future_geometry = 0.40 * torch.exp(torch.tensor([[-0.20]]))
    torch.testing.assert_close(
        cache["geometry_reliability_score"], expected_future_geometry
    )
    torch.testing.assert_close(
        cache["semantic_reliability_score"], torch.ones(1, 1)
    )
    torch.testing.assert_close(
        cache["reliability_score"], expected_future_geometry
    )
    assert bool(output.auxiliary["legacy_future_gate_geometry_only"].all())


def test_legacy_action_mode_off_is_exactly_no_target_cache():
    model = _model(enabled=True, action_mode="off")
    assert model._build_target_kv_cache(_target_output_with_future()) is None


def test_legacy_future_modes_require_future_owned_metadata():
    model = _model(enabled=True, action_mode="future")
    output = _target_output_with_future()
    output.future_geometry_confidence = None
    with pytest.raises(RuntimeError, match="future_geometry_confidence"):
        model._build_target_kv_cache(output)


@pytest.mark.parametrize("mode", ("future", "current_future"))
def test_v51_constructor_rejects_future_action_modes(mode: str):
    with pytest.raises(ValueError, match="Future3D remains auxiliary-only"):
        _model(enabled=True, action_residual=True, action_mode=mode)


def test_v51_constructor_requires_explicit_utility_runtime_unlock_for_routed():
    with pytest.raises(ValueError, match="explicit"):
        _model(enabled=True, action_residual=True, action_mode="routed")
    model = _model(
        enabled=True,
        action_residual=True,
        action_mode="routed",
        utility_runtime_gate=True,
    )
    assert model.target_action_residual_expert is not None


def test_target_modules_are_registered_trainable_and_checkpointed():
    model = _model(enabled=True)
    model.requires_grad_(False)
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()

    assert model.target_geometry_module is not None
    assert model.target_kv_adapter is not None
    assert not any(p.requires_grad for p in model.video_expert.parameters())
    assert all(p.requires_grad for p in model.action_expert.parameters())
    assert all(p.requires_grad for p in model.target_geometry_module.parameters())
    assert all(p.requires_grad for p in model.target_kv_adapter.parameters())
    assert list(model.extra_trainable_parameters())

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "target.pt"
        model.save_checkpoint(path, step=7)
        payload = torch.load(path, map_location="cpu")
        assert "target_geometry_module" in payload
        assert "target_kv_adapter" in payload
        assert payload["target_module_config"]["enabled"] is True
        restored = _model(enabled=True)
        loaded = restored.load_checkpoint(path)
        assert loaded["step"] == 7


def test_disabled_target_path_keeps_legacy_checkpoint_compatible():
    model = _model(enabled=False)
    assert model.target_geometry_module is None
    assert model.target_kv_adapter is None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "legacy.pt"
        torch.save({"mot": model.mot.state_dict(), "step": 3}, path)
        assert model.load_checkpoint(path)["step"] == 3


def test_joint_target3d_stream_is_registered_trainable_and_checkpointed():
    model = _model(enabled=True, joint_stream=True)
    model.requires_grad_(False)
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()

    assert model.joint_target3d_stream is not None
    assert all(
        parameter.requires_grad
        for parameter in model.joint_target3d_stream.parameters()
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "joint_target3d.pt"
        model.save_checkpoint(path, step=13)
        payload = torch.load(path, map_location="cpu")
        assert "joint_target3d_stream" in payload
        restored = _model(enabled=True, joint_stream=True)
        assert restored.load_checkpoint(path)["step"] == 13


def test_target_kv_layer_stride_is_forwarded_and_validated():
    model = _model(enabled=True, target_kv_layer_stride=4)
    assert model.target_kv_adapter.layer_stride == 4

    for invalid in (0, -1, True, 1.5):
        try:
            _model(enabled=True, target_kv_layer_stride=invalid)
        except ValueError as exc:
            assert "positive integer" in str(exc)
        else:
            raise AssertionError(f"Expected invalid stride to fail: {invalid!r}")


def test_current_camera_time_selection_and_text_pooling():
    matrices = torch.randn(2, 3, 4, 3, 3)
    selected = ImageWAM._current_camera_value(matrices, trailing_dims=2)
    torch.testing.assert_close(selected, matrices[:, :, 0])

    text = torch.tensor([[[1.0, 3.0], [5.0, 7.0], [100.0, 100.0]]])
    mask = torch.tensor([[True, True, False]])
    pooled = ImageWAM._pool_target_text_context(text, mask)
    torch.testing.assert_close(pooled, torch.tensor([[3.0, 5.0]]))

    future = ImageWAM._camera_value_at(
        matrices, time_index=-1, trailing_dims=2
    )
    torch.testing.assert_close(future, matrices[:, :, -1])


def test_imagewam_joint_stream_consumes_future_endpoint_sidecars():
    torch.manual_seed(5)
    model = _model(enabled=True, joint_stream=True)
    batch, views, times, height, width = 1, 2, 2, 32, 32
    masks = torch.zeros(batch, views, times, 1, height, width)
    masks[:, :, 0, :, 10:21, 9:20] = 1.0
    masks[:, :, 1, :, 10:21, 12:23] = 1.0
    intrinsics = torch.tensor(
        [[30.0, 0.0, 16.0], [0.0, 30.0, 16.0], [0.0, 0.0, 1.0]]
    ).view(1, 1, 1, 3, 3).expand(batch, views, times, 3, 3).clone()
    extrinsics = torch.eye(4).view(1, 1, 1, 4, 4).expand(
        batch, views, times, 4, 4
    ).clone()
    extrinsics[:, 0, :, 0, 3] = 0.08
    extrinsics[:, 1, :, 0, 3] = -0.08


    extrinsics[:, 1, 1, 1, 3] = 0.03
    sample = {
        "target_masks": masks,
        "target_mask_valid": torch.ones(batch, views, times, dtype=torch.bool),
        "target_mask_confidence": torch.ones(batch, views, times),
        "camera_intrinsics_cv": intrinsics,
        "world_to_camera_cv": extrinsics,
        "view_valid": torch.ones(batch, views, times, dtype=torch.bool),
        "camera_image_size": torch.tensor([height, width]).view(
            1, 1, 1, 2
        ).expand(batch, views, times, 2),
    }
    target_output = TargetModuleOutput(
        current_tokens=torch.randn(batch, 8, 32),
        current_reference=torch.tensor([0.0, 0.0, 0.7]).view(
            1, 1, 3
        ).expand(batch, 8, 3),
        current_uncertainty=torch.full((batch, 8, 3), 0.2),
        current_visibility=torch.ones(batch, 8),
    )
    output = model._apply_joint_target3d_training(
        target_output=target_output,
        sample=sample,
        text_hidden_states=torch.randn(batch, 4, 12),
        text_attention_mask=torch.ones(batch, 4, dtype=torch.bool),
        flow_timestep=torch.full((batch,), 0.5),
    )
    assert output.future_tokens.shape == (batch, 8, 32)
    assert output.future_reference.shape == (batch, 8, 3)
    assert output.future_visibility.shape == (batch, 8)
    assert "joint_stream_loss/joint_flow" in output.auxiliary
    assert "joint_future_teacher_reference" in output.auxiliary
    assert torch.isfinite(output.future_reference).all()


def test_counterfactual_target_cache_permutes_only_batch_payloads():
    cache = {
        "version": 1,
        "double": [
            {
                "k": torch.tensor([[[1.0]], [[2.0]]]),
                "v": torch.tensor([[[3.0]], [[4.0]]]),
                "valid": torch.ones(2, 1, dtype=torch.bool),
                "gate": torch.tensor(0.2),
                "film_strength": 0.05,
            }
        ],
        "single": [None],
    }
    shuffled = ImageWAM._permute_target_kv_cache(
        cache, torch.tensor([1, 0])
    )
    torch.testing.assert_close(
        shuffled["double"][0]["k"], torch.tensor([[[2.0]], [[1.0]]])
    )
    torch.testing.assert_close(
        shuffled["double"][0]["v"], torch.tensor([[[4.0]], [[3.0]]])
    )
    torch.testing.assert_close(
        shuffled["double"][0]["gate"], cache["double"][0]["gate"]
    )
    assert cache["double"][0]["k"][0, 0, 0] == 1.0


def test_counterfactual_target_cache_can_select_a_smaller_batch():
    cache = {
        "version": 1,
        "double": [
            {
                "k": torch.arange(4.0).view(4, 1, 1),
                "v": (10.0 + torch.arange(4.0)).view(4, 1, 1),
                "valid": torch.ones(4, 1, dtype=torch.bool),
                "confidence": torch.ones(4, 1),
                "gate": torch.tensor(0.0),
                "film_scale": torch.arange(8.0).view(4, 2),
                "film_shift": torch.zeros(4, 2),
            }
        ],
        "single": [],
    }
    selected = ImageWAM._permute_target_kv_cache(
        cache,
        torch.tensor([3, 1]),
        source_batch_size=4,
    )
    assert selected["double"][0]["k"].shape[0] == 2
    torch.testing.assert_close(
        selected["double"][0]["k"].flatten(), torch.tensor([3.0, 1.0])
    )
    torch.testing.assert_close(
        selected["double"][0]["film_scale"],
        torch.tensor([[6.0, 7.0], [2.0, 3.0]]),
    )


def test_causal_cache_removes_reliability_gain_without_mutating_source():
    gain = torch.tensor([[0.1], [0.8]])
    cache = {
        "version": 1,
        "double": [
            {
                "k": torch.ones(2, 1, 1),
                "v": torch.ones(2, 1, 1),
                "kv_reliability_gain": gain,
                "film_reliability_gain": gain,
                "_diag_kv_calls": 2,
            }
        ],
        "single": [None],
    }
    ungated = ImageWAM._without_target_reliability_gain(cache)

    assert "kv_reliability_gain" not in ungated["double"][0]
    assert "film_reliability_gain" not in ungated["double"][0]
    assert "_diag_kv_calls" not in ungated["double"][0]
    assert "kv_reliability_gain" in cache["double"][0]
    torch.testing.assert_close(ungated["double"][0]["k"], cache["double"][0]["k"])


def test_farthest_reference_negative_is_valid_and_not_self():
    references = torch.tensor(
        [
            [[0.0, 0.0, 0.0]],
            [[0.2, 0.0, 0.0]],
            [[1.0, 0.0, 0.0]],
            [[3.0, 0.0, 0.0]],
        ]
    )
    indices, distance, pair_active = ImageWAM._farthest_reference_indices(
        references,
        torch.tensor([0, 2]),
        torch.tensor([True, True, True, False]),
    )

    torch.testing.assert_close(indices, torch.tensor([2, 0]))
    torch.testing.assert_close(distance, torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(pair_active, torch.tensor([True, True]))


def test_farthest_reference_masks_rows_without_a_distinct_valid_negative():
    references = torch.tensor(
        [
            [[0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0]],
            [[2.0, 0.0, 0.0]],
        ]
    )
    indices, distance, pair_active = ImageWAM._farthest_reference_indices(
        references,
        torch.tensor([0, 2]),
        torch.tensor([True, True, False]),
    )

    torch.testing.assert_close(indices, torch.tensor([1, 2]))
    torch.testing.assert_close(distance, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(pair_active, torch.tensor([True, False]))

    _, only_self_distance, only_self_active = (
        ImageWAM._farthest_reference_indices(
            references,
            torch.tensor([0]),
            torch.tensor([True, False, False]),
        )
    )
    torch.testing.assert_close(only_self_distance, torch.zeros(1))
    torch.testing.assert_close(only_self_active, torch.tensor([False]))


def test_select_batch_tree_only_slices_source_batch_axes():
    tree = {
        "batched": torch.arange(12).view(4, 3),
        "nested": (torch.arange(4), [torch.ones(2, 5)]),
        "scalar": torch.tensor(2.0),
    }
    selected = ImageWAM._select_batch_tree(
        tree,
        torch.tensor([2, 0]),
        source_batch_size=4,
    )
    torch.testing.assert_close(
        selected["batched"], torch.tensor([[6, 7, 8], [0, 1, 2]])
    )
    torch.testing.assert_close(selected["nested"][0], torch.tensor([2, 0]))
    assert selected["nested"][1][0].shape == (2, 5)
    assert selected["scalar"].item() == 2.0


def test_counterfactual_selection_keeps_fixed_shape_without_candidates():
    selected, active = ImageWAM._fixed_counterfactual_indices(
        torch.empty(0, dtype=torch.long),
        branch_size=2,
        source_batch_size=4,
        offset=3,
    )

    torch.testing.assert_close(selected, torch.tensor([3, 0]))
    torch.testing.assert_close(active, torch.zeros(2))


def test_counterfactual_selection_cycles_candidates_and_masks_dummy_gradient():
    selected, active = ImageWAM._fixed_counterfactual_indices(
        torch.tensor([3]),
        branch_size=2,
        source_batch_size=4,
        offset=7,
    )
    torch.testing.assert_close(selected, torch.tensor([3, 3]))
    torch.testing.assert_close(active, torch.ones(2))

    dummy_values = torch.tensor([2.0, 4.0], requires_grad=True)
    dummy_mean = ImageWAM._masked_counterfactual_mean(
        dummy_values, torch.zeros(2)
    )
    dummy_mean.backward()
    assert dummy_mean.item() == 0.0
    torch.testing.assert_close(dummy_values.grad, torch.zeros(2))


class _SchemaAccelerator:
    def __init__(self, *, mismatch: bool = False):
        self.num_processes = 2
        self.mismatch = mismatch

    def gather(self, local):
        other = local.clone()
        if self.mismatch:
            other[0] += 1
        return torch.cat((local, other))


def test_trainer_metric_schema_is_sorted_and_fails_fast_on_rank_mismatch():
    trainer = object.__new__(Wan22Trainer)
    trainer.accelerator = _SchemaAccelerator()
    assert trainer._validate_loss_metric_schema(
        {"z": 1.0, "a": 2.0}, torch.device("cpu")
    ) == ("a", "z")

    trainer.accelerator = _SchemaAccelerator(mismatch=True)
    with pytest.raises(RuntimeError, match="schema differs across ranks"):
        trainer._validate_loss_metric_schema(
            {"a": 1.0}, torch.device("cpu")
        )


def test_joint_optimizer_groups_are_disjoint_and_use_configured_lrs():
    model = _model(enabled=True, freeze_video_backbone=False)
    model.requires_grad_(False)
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()
    cfg = OmegaConf.create(
        {
            "action_learning_rate": 5e-5,
            "video_learning_rate": 1e-5,
            "target_learning_rate": 1e-4,
            "proprio_learning_rate": None,
        }
    )
    groups = Wan22Trainer._build_optimizer_parameter_groups(
        model, cfg, base_learning_rate=2e-4
    )
    by_name = {group["name"]: group for group in groups}
    assert by_name["action"]["lr"] == 5e-5
    assert by_name["video"]["lr"] == 1e-5
    assert by_name["target"]["lr"] == 1e-4
    parameter_ids = [id(param) for group in groups for param in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids))
    assert set(parameter_ids) == {
        id(param) for param in model.parameters() if param.requires_grad
    }


def test_v51_residual_is_checkpointed_and_has_a_separate_optimizer_group():
    model = _model(enabled=True, action_residual=True)
    model.requires_grad_(False)
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()

    assert model.target_action_residual_expert is not None
    assert not any(
        parameter.requires_grad
        for parameter in model.target_kv_adapter.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model.target_action_residual_expert.parameters()
    )
    cfg = OmegaConf.create(
        {
            "action_learning_rate": 5e-5,
            "target_action_learning_rate": 4e-5,
            "target_learning_rate": 1e-4,
            "video_learning_rate": 1e-5,
            "proprio_learning_rate": None,
        }
    )
    groups = Wan22Trainer._build_optimizer_parameter_groups(
        model, cfg, base_learning_rate=2e-4
    )
    by_name = {group["name"]: group for group in groups}
    assert by_name["target_action"]["lr"] == 4e-5
    residual_ids = {
        id(parameter)
        for parameter in model.target_action_residual_expert.parameters()
        if parameter.requires_grad
    }
    assert {id(parameter) for parameter in by_name["target_action"]["params"]} == residual_ids

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v51.pt"
        model.save_checkpoint(path, step=11)
        payload = torch.load(path, map_location="cpu")
        assert "target_action_residual_expert" in payload
        restored = _model(enabled=True, action_residual=True)
        assert restored.load_checkpoint(path)["step"] == 11


def _v55_target_output(batch: int = 2) -> TargetModuleOutput:
    reference = torch.tensor([0.20, -0.05, 0.40]).view(1, 1, 3).expand(
        batch, 8, 3
    ).clone()
    return TargetModuleOutput(
        current_tokens=torch.randn(batch, 8, 32),
        current_reference=reference,
        current_uncertainty=torch.full((batch, 8, 3), 0.10),
        current_visibility=torch.ones(batch, 8),
        auxiliary={
            "target_kv_confidence": torch.full((batch, 8), 0.80),
            "current_reference_geometry_valid": torch.ones(
                batch, 8, dtype=torch.bool
            ),
            "semantic_reliability_target": torch.full((batch,), 0.80),
            "semantic_reliability_target_valid": torch.ones(
                batch, dtype=torch.bool
            ),
            "semantic_reliability_routed_score": torch.ones(batch, 1),
            "agent_position_world": torch.zeros(batch, 3),
            "agent_position_valid": torch.ones(batch, dtype=torch.bool),
        },
    )


def test_v55_xyz_adapter_is_separate_trainable_and_checkpointed():
    model = _model(enabled=True, xyz_adapter=True)
    model.requires_grad_(False)
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()

    assert model.target_action_residual_expert is None
    assert model.target_action_xyz_adapter is not None
    assert not any(
        parameter.requires_grad
        for parameter in model.target_kv_adapter.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model.target_action_xyz_adapter.parameters()
    )
    cfg = OmegaConf.create(
        {
            "action_learning_rate": 5e-5,
            "target_action_learning_rate": 4e-5,
            "target_learning_rate": 1e-4,
            "video_learning_rate": 1e-5,
            "proprio_learning_rate": None,
        }
    )
    groups = Wan22Trainer._build_optimizer_parameter_groups(
        model, cfg, base_learning_rate=2e-4
    )
    by_name = {group["name"]: group for group in groups}
    adapter_ids = {
        id(parameter)
        for parameter in model.target_action_xyz_adapter.parameters()
        if parameter.requires_grad
    }
    assert {
        id(parameter) for parameter in by_name["target_action"]["params"]
    } == adapter_ids

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v55.pt"
        model.save_checkpoint(path, step=5)
        payload = torch.load(path, map_location="cpu")
        assert "target_action_xyz_adapter" in payload
        assert "target_action_residual_expert" not in payload
        restored = _model(enabled=True, xyz_adapter=True)
        assert restored.load_checkpoint(
            path, strict_target_components=True
        )["step"] == 5


def test_v55_xyz_adapter_rejects_an_ambiguous_coordinate_frame():
    with pytest.raises(ValueError, match="agent_relative_world_xyz"):
        _model(
            enabled=True,
            xyz_adapter=True,
            xyz_reference_frame="camera_xyz",
        )


def test_v55_xyz_zero_init_is_exact_base_and_first_step_has_adapter_gradient():
    torch.manual_seed(73)
    model = _model(enabled=True, xyz_adapter=True)
    batch, horizon = 2, 4
    base_hidden = torch.randn(batch, horizon, 16)
    base_action = torch.randn(batch, horizon, 7)
    target_action = base_action + 0.25 * torch.randn_like(base_action)
    target_output = _v55_target_output(batch)
    action_pre = {"t_mod": {"vec": torch.randn(batch, 16)}}
    action_is_pad = torch.zeros(batch, horizon, dtype=torch.bool)

    output = model._apply_target_action_residual(
        base_action_hidden=base_hidden,
        base_action=base_action,
        target_output=target_output,
        timestep=torch.zeros(batch),
        action_pre_state=action_pre,
        gate_override=torch.ones(batch),
        action_valid_mask=torch.ones_like(base_action, dtype=torch.bool),
    )
    assert torch.equal(output.action, base_action)
    assert torch.equal(
        output.residual_raw, torch.zeros_like(output.residual_raw)
    )

    base_loss = model._compute_action_loss_per_sample(
        pred_action=base_action,
        target_action=target_action,
        action_is_pad=action_is_pad,
    )
    loss, metrics = model._target_action_residual_training_loss(
        base_action_hidden=base_hidden,
        base_action=base_action,
        base_action_loss_per_sample=base_loss,
        target_action=target_action,
        target_output=target_output,
        timestep_action=torch.zeros(batch),
        action_pre_state=action_pre,
        action_weight=torch.ones(batch),
        action_is_pad=action_is_pad,
        action_dim_is_pad=None,
    )
    loss.backward()

    gradient = model.target_action_xyz_adapter.hidden_projection.weight.grad
    assert gradient is not None
    assert bool(torch.isfinite(gradient).all())
    assert float(gradient.abs().sum()) > 0.0
    assert metrics["target/action_xyz_interface_active"] == 1.0
    assert metrics["target/action_xyz_uses_target_tokens"] == 0.0


def test_v55_xyz_counterfactual_and_local_training_are_finite():
    torch.manual_seed(79)
    model = _model(enabled=True, xyz_adapter=True)
    model.target_module_config.update(
        {
            "target_action_shuffled_every": 1,
            "target_action_xyz_pair_ranking_enabled": True,
            "target_action_xyz_pair_ranking_wrong_stop_gradient": True,
            "target_action_xyz_local_reference_training_enabled": True,
            "target_action_xyz_local_reference_offsets_m": [0.01, 0.02, 0.05],
        }
    )
    batch, horizon = 2, 3
    base_hidden = torch.randn(batch, horizon, 16)
    base_action = torch.randn(batch, horizon, 7)
    target_action = base_action + 0.20 * torch.randn_like(base_action)
    target_output = _v55_target_output(batch)
    target_output.current_reference[1, :, 0] = -0.20
    action_pre = {"t_mod": {"vec": torch.randn(batch, 16)}}
    action_is_pad = torch.zeros(batch, horizon, dtype=torch.bool)
    base_loss = model._compute_action_loss_per_sample(
        pred_action=base_action,
        target_action=target_action,
        action_is_pad=action_is_pad,
    )

    loss, metrics = model._target_action_residual_training_loss(
        base_action_hidden=base_hidden,
        base_action=base_action,
        base_action_loss_per_sample=base_loss,
        target_action=target_action,
        target_output=target_output,
        timestep_action=torch.zeros(batch),
        action_pre_state=action_pre,
        action_weight=torch.ones(batch),
        action_is_pad=action_is_pad,
        action_dim_is_pad=None,
    )
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert metrics["target/action_shuffled_valid_fraction"] == 1.0
    assert metrics["target/action_local_reference_1cm_active_count"] == 2.0
    assert metrics["target/action_local_reference_2cm_active_count"] == 2.0
    assert metrics["target/action_local_reference_5cm_active_count"] == 2.0
    gradient = model.target_action_xyz_adapter.hidden_projection.weight.grad
    assert gradient is not None
    assert bool(torch.isfinite(gradient).all())


def test_residual_checkpoint_rejects_conditional_behavior_mismatch():
    source = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=True,
    )
    restored = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=False,
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "conditional.pt"
        source.save_checkpoint(path, step=1)
        with pytest.raises(
            RuntimeError,
            match="target_action_conditional_minus_null_enabled",
        ):
            restored.load_checkpoint(path)


def test_residual_checkpoint_rejects_geometry_contrast_behavior_mismatch():
    source = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=True,
        geometry_contrast=True,
        residual_math_version="fp32_delta_v2",
    )
    restored = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=True,
        geometry_contrast=False,
        residual_math_version="fp32_delta_v2",
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "geometry-contrast.pt"
        source.save_checkpoint(path, step=1)
        with pytest.raises(
            RuntimeError,
            match="target_action_geometry_contrast_enabled",
        ):
            restored.load_checkpoint(path)


def test_residual_checkpoint_rejects_geometry_validity_contract_mismatch():
    source = _model(enabled=True, action_residual=True)
    restored = _model(
        enabled=True,
        action_residual=True,
        require_triangulated_reference=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "geometry-validity-contract.pt"
        source.save_checkpoint(path, step=1)
        with pytest.raises(
            RuntimeError,
            match="target_action_require_triangulated_reference",
        ):
            restored.load_checkpoint(path)


def test_residual_checkpoint_rejects_agent_anchor_contract_mismatch():
    source = _model(enabled=True, action_residual=True)
    restored = _model(enabled=True, action_residual=True)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bimanual-contract.pt"
        source.save_checkpoint(path, step=1)
        payload = torch.load(path, map_location="cpu")
        payload["target_module_config"]["num_agent_anchors"] = 2
        payload["target_module_config"]["require_agent_position"] = True
        torch.save(payload, path)
        with pytest.raises(RuntimeError, match="num_agent_anchors"):
            restored.load_checkpoint(path)


def test_residual_checkpoint_rejects_trust_radius_contract_mismatch():
    source = _model(enabled=True, action_residual=True)
    restored = _model(enabled=True, action_residual=True)
    source.target_module_config["total_trust_radius"] = 0.015
    restored.target_module_config["total_trust_radius"] = 0.05

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trust-radius-contract.pt"
        source.save_checkpoint(path, step=1)
        with pytest.raises(RuntimeError, match="total_trust_radius"):
            restored.load_checkpoint(path)


def test_residual_checkpoint_accepts_explicit_legacy_defaults():
    source = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=True,
    )
    restored = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=True,
    )
    restored.target_module_config.update(
        {
            "target_action_residual_math_version": "legacy_v1",
            "target_action_geometry_contrast_enabled": False,
            "target_action_require_triangulated_reference": False,
            "refinement_input_normalization_enabled": False,
            "num_agent_anchors": 1,
            "require_agent_position": False,
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "legacy-defaults.pt"
        source.save_checkpoint(path, step=1)
        payload = torch.load(path, map_location="cpu")
        payload["target_module_config"].pop(
            "target_action_residual_math_version", None
        )
        payload["target_module_config"].pop(
            "target_action_geometry_contrast_enabled", None
        )
        payload["target_module_config"].pop(
            "target_action_require_triangulated_reference", None
        )
        payload["target_module_config"].pop(
            "refinement_input_normalization_enabled", None
        )
        torch.save(payload, path)
        assert restored.load_checkpoint(path)["step"] == 1


def test_residual_checkpoint_rejects_nonlegacy_refinement_math():
    source = _model(enabled=True, action_residual=True)
    restored = _model(enabled=True, action_residual=True)
    restored.target_module_config.update(
        {
            "target_action_residual_math_version": "fp32_delta_v2",
            "refinement_input_normalization_enabled": True,
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "new-math.pt"
        source.save_checkpoint(path, step=1)
        with pytest.raises(RuntimeError, match="behavior contract mismatch"):
            restored.load_checkpoint(path)


@pytest.mark.parametrize(
    "missing_component",
    ("target_geometry_module", "target_action_residual_expert"),
)
def test_formal_residual_eval_rejects_missing_required_component(
    missing_component: str,
):
    source = _model(enabled=True, action_residual=True)
    restored = _model(enabled=True, action_residual=True)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "missing-component.pt"
        source.save_checkpoint(path, step=1)
        payload = torch.load(path, map_location="cpu")
        payload.pop(missing_component)
        torch.save(payload, path)

        with pytest.raises(
            RuntimeError,
            match=rf"missing required component .*{missing_component}",
        ):
            restored.load_checkpoint(path, strict_target_components=True)


@pytest.mark.parametrize(
    "empty_component",
    ("target_geometry_module", "target_action_residual_expert"),
)
def test_formal_residual_eval_rejects_empty_required_component(
    empty_component: str,
):
    source = _model(enabled=True, action_residual=True)
    restored = _model(enabled=True, action_residual=True)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "empty-component.pt"
        source.save_checkpoint(path, step=1)
        payload = torch.load(path, map_location="cpu")
        payload[empty_component] = {}
        torch.save(payload, path)

        with pytest.raises(
            RuntimeError,
            match=rf"unexpectedly empty.*{empty_component}",
        ):
            restored.load_checkpoint(path, strict_target_components=True)


@pytest.mark.parametrize(
    "partial_component",
    ("target_geometry_module", "target_action_residual_expert"),
)
def test_formal_residual_eval_rejects_partial_required_state(
    partial_component: str,
):
    source = _model(enabled=True, action_residual=True)
    restored = _model(enabled=True, action_residual=True)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "partial-target.pt"
        source.save_checkpoint(path, step=1)
        payload = torch.load(path, map_location="cpu")
        key = next(iter(payload[partial_component]))
        payload[partial_component].pop(key)
        torch.save(payload, path)
        if partial_component == "target_geometry_module":


            restored.target_module_config[
                "checkpoint_allowed_missing_prefixes"
            ] = [key]

        with pytest.raises(
            RuntimeError,
            match=rf"failed to load every required key.*{partial_component}",
        ):
            restored.load_checkpoint(path, strict_target_components=True)


def test_training_warmstart_still_accepts_baseline_without_target_components():
    baseline = _model(enabled=False)
    training_model = _model(enabled=True, action_residual=True)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "baseline.pt"
        baseline.save_checkpoint(path, step=30_000)
        assert training_model.load_checkpoint(path)["step"] == 30_000


def test_strict_loading_does_not_reject_disabled_target_baseline():
    baseline = _model(enabled=False)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "baseline.pt"
        baseline.save_checkpoint(path, step=30_000)
        assert baseline.load_checkpoint(
            path, strict_target_components=True
        )["step"] == 30_000


def test_v51_target_component_warm_start_never_overwrites_base_or_residual():
    torch.manual_seed(23)
    source = _model(enabled=True, joint_stream=True)
    with torch.no_grad():
        for parameter in source.target_geometry_module.parameters():
            parameter.fill_(0.125)
        for parameter in source.joint_target3d_stream.parameters():
            parameter.fill_(-0.25)

    target = _model(enabled=True, joint_stream=True, action_residual=True)
    base_before = {
        name: value.detach().clone() for name, value in target.mot.state_dict().items()
    }
    residual_before = {
        name: value.detach().clone()
        for name, value in target.target_action_residual_expert.state_dict().items()
    }

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v5-source.pt"
        source.save_checkpoint(path, step=30_000)
        provenance = target.load_target_components(path)

    assert provenance["source_step"] == 30_000
    assert provenance["loaded_components"] == [
        "target_geometry_module",
        "joint_target3d_stream",
    ]
    for name, value in source.target_geometry_module.state_dict().items():
        torch.testing.assert_close(target.target_geometry_module.state_dict()[name], value)
    for name, value in source.joint_target3d_stream.state_dict().items():
        torch.testing.assert_close(target.joint_target3d_stream.state_dict()[name], value)
    for name, value in base_before.items():
        torch.testing.assert_close(target.mot.state_dict()[name], value)
    for name, value in residual_before.items():
        torch.testing.assert_close(
            target.target_action_residual_expert.state_dict()[name], value
        )


def test_v55_target_component_warm_start_loads_geometry_without_future_stream():
    source = _model(enabled=True, joint_stream=True)
    target = _model(enabled=True, xyz_adapter=True)
    adapter_before = {
        name: value.detach().clone()
        for name, value in target.target_action_xyz_adapter.state_dict().items()
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v5-source.pt"
        source.save_checkpoint(path, step=30_000)
        provenance = target.load_target_components(path)

    assert provenance["loaded_components"] == ["target_geometry_module"]
    for name, value in source.target_geometry_module.state_dict().items():
        torch.testing.assert_close(
            target.target_geometry_module.state_dict()[name], value
        )
    for name, value in adapter_before.items():
        torch.testing.assert_close(
            target.target_action_xyz_adapter.state_dict()[name], value
        )


def test_v51_proof_policy_freezes_base_and_keeps_target_modules_trainable():
    model = _model(
        enabled=True,
        action_residual=True,
        freeze_video_backbone=False,
        freeze_base=True,
    )
    model.requires_grad_(False)
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()

    assert not any(parameter.requires_grad for parameter in model.video_expert.parameters())
    assert not any(parameter.requires_grad for parameter in model.action_expert.parameters())
    assert all(
        parameter.requires_grad
        for parameter in model.target_action_residual_expert.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model.target_geometry_module.parameters()
    )


def test_residual_mechanism_policy_can_freeze_target_condition():
    model = _model(
        enabled=True,
        joint_stream=True,
        action_residual=True,
        freeze_base=True,
        freeze_target_condition=True,
    )
    model.requires_grad_(False)
    model.dit.requires_grad_(True)
    model.apply_trainable_policy()

    assert not model.target_geometry_module.training
    assert not model.joint_target3d_stream.training
    assert not any(
        parameter.requires_grad
        for parameter in model.target_geometry_module.parameters()
    )
    assert not any(
        parameter.requires_grad
        for parameter in model.joint_target3d_stream.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model.target_action_residual_expert.parameters()
    )


def test_v51_target_action_loss_does_not_backpropagate_into_base_outputs():
    torch.manual_seed(19)
    model = _model(enabled=True, action_residual=True)


    model.target_kv_adapter.reliability_gate_enabled = True
    with torch.no_grad():
        model.target_action_residual_expert.residual_head.weight.normal_(std=0.02)
    batch, horizon = 3, 4
    base_hidden = torch.randn(batch, horizon, 16, requires_grad=True)
    base_action = torch.randn(batch, horizon, 7, requires_grad=True)
    current_tokens = torch.randn(batch, 8, 32, requires_grad=True)
    target_output = TargetModuleOutput(
        current_tokens=current_tokens,
        current_reference=torch.randn(batch, 8, 3),
        current_uncertainty=torch.full((batch, 8, 3), 0.1),
        current_visibility=torch.ones(batch, 8),
        auxiliary={
            "target_kv_confidence": torch.zeros(batch, 8),
            "semantic_reliability_routed_score": torch.ones(batch, 1),
            "semantic_reliability_target": torch.ones(batch, 1),
            "semantic_reliability_target_valid": torch.ones(
                batch, 1, dtype=torch.bool
            ),
            "agent_position_world": torch.zeros(batch, 3),
            "agent_position_valid": torch.ones(batch, dtype=torch.bool),
        },
    )
    loss, metrics = model._target_action_residual_training_loss(
        base_action_hidden=base_hidden,
        base_action=base_action,
        base_action_loss_per_sample=torch.full((batch,), 0.2),
        target_action=torch.randn(batch, horizon, 7),
        target_output=target_output,
        timestep_action=torch.full((batch,), 500.0),
        action_weight=torch.ones(batch),
        action_is_pad=torch.zeros(batch, horizon, dtype=torch.bool),
        action_dim_is_pad=None,
    )
    loss.backward()

    assert base_hidden.grad is None
    assert base_action.grad is None
    assert current_tokens.grad is not None
    assert torch.isfinite(current_tokens.grad).all()
    assert float(current_tokens.grad.abs().sum()) > 0.0
    assert "target/action_advantage_mean" in metrics


def test_target_action_reliability_rejects_nonfinite_visible_conditions():
    model = _model(enabled=True, action_residual=True)
    batch, tokens = 2, 8
    current_tokens = torch.randn(batch, tokens, 32)
    current_reference = torch.randn(batch, tokens, 3)
    current_tokens[0, 2, 0] = torch.nan
    current_reference[0, 3, 1] = torch.inf
    current_reference[1] = torch.nan
    target_output = TargetModuleOutput(
        current_tokens=current_tokens,
        current_reference=current_reference,
        current_uncertainty=torch.full((batch, tokens, 3), 0.1),
        current_visibility=torch.ones(batch, tokens),
        auxiliary={
            "target_kv_confidence": torch.ones(batch, tokens),
            "semantic_reliability_routed_score": torch.ones(batch, 1),
        },
    )

    valid, gain, _ = model._target_action_reliability(target_output)

    assert valid[0].sum().item() == tokens - 2
    assert not valid[0, 2]
    assert not valid[0, 3]
    assert not valid[1].any()
    assert float(gain[1].item()) == 0.0


def test_target_action_reliability_rejects_workspace_fallback_tokens():
    model = _model(
        enabled=True,
        action_residual=True,
        require_triangulated_reference=True,
    )
    batch, tokens = 2, 8
    reconstructed = torch.tensor(
        [
            [True, True, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False],
        ]
    )
    target_output = TargetModuleOutput(
        current_tokens=torch.randn(batch, tokens, 32),
        current_reference=torch.randn(batch, tokens, 3),
        current_uncertainty=torch.full((batch, tokens, 3), 0.1),


        current_visibility=torch.ones(batch, tokens),
        auxiliary={
            "current_reference_geometry_valid": reconstructed,
            "target_kv_confidence": torch.ones(batch, tokens),
            "semantic_reliability_routed_score": torch.ones(batch, 1),
        },
    )

    valid, gain, diagnostics = model._target_action_reliability(target_output)

    torch.testing.assert_close(valid, reconstructed)
    assert float(gain[0].item()) > 0.0
    assert float(gain[1].item()) == 0.0
    torch.testing.assert_close(
        diagnostics["target_action_reference_geometry_valid_fraction"],
        torch.tensor([0.25, 0.0]),
    )


def test_target_action_triangulation_contract_fails_closed_without_validity():
    model = _model(
        enabled=True,
        action_residual=True,
        require_triangulated_reference=True,
    )
    target_output = TargetModuleOutput(
        current_tokens=torch.randn(1, 8, 32),
        current_reference=torch.randn(1, 8, 3),
        current_uncertainty=torch.full((1, 8, 3), 0.1),
        current_visibility=torch.ones(1, 8),
        auxiliary={},
    )

    with pytest.raises(RuntimeError, match="current_reference_geometry_valid"):
        model._target_action_reliability(target_output)


def test_v52_target_action_condition_stop_gradient_preserves_expert_training():
    torch.manual_seed(29)
    model = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=True,
        detach_target_condition=True,
    )
    with torch.no_grad():
        model.target_action_residual_expert.residual_head.weight.normal_(std=0.02)
    batch, horizon = 3, 4
    base_hidden = torch.randn(batch, horizon, 16, requires_grad=True)
    base_action = torch.randn(batch, horizon, 7, requires_grad=True)
    current_tokens = torch.randn(batch, 8, 32, requires_grad=True)
    current_reference = torch.randn(batch, 8, 3, requires_grad=True)
    target_output = TargetModuleOutput(
        current_tokens=current_tokens,
        current_reference=current_reference,
        current_uncertainty=torch.full((batch, 8, 3), 0.1),
        current_visibility=torch.ones(batch, 8),
        auxiliary={
            "target_kv_confidence": torch.ones(batch, 8),
            "semantic_reliability_routed_score": torch.ones(batch, 1),
            "semantic_reliability_target": torch.ones(batch, 1),
            "semantic_reliability_target_valid": torch.ones(
                batch, 1, dtype=torch.bool
            ),
            "agent_position_world": torch.zeros(batch, 3),
            "agent_position_valid": torch.ones(batch, dtype=torch.bool),
        },
    )
    loss, metrics = model._target_action_residual_training_loss(
        base_action_hidden=base_hidden,
        base_action=base_action,
        base_action_loss_per_sample=torch.full((batch,), 0.2),
        target_action=torch.randn(batch, horizon, 7),
        target_output=target_output,
        timestep_action=torch.full((batch,), 500.0),
        action_weight=torch.ones(batch),
        action_is_pad=torch.zeros(batch, horizon, dtype=torch.bool),
        action_dim_is_pad=None,
    )
    loss.backward()

    assert base_hidden.grad is None
    assert base_action.grad is None
    assert current_tokens.grad is None
    assert current_reference.grad is None
    target_projection_grad = (
        model.target_action_residual_expert.target_projection[1].weight.grad
    )
    assert target_projection_grad is not None
    assert float(target_projection_grad.abs().sum()) > 0.0
    assert metrics["target/action_conditional_minus_null_enabled"] == 1.0
    assert metrics["target/action_target_condition_detached"] == 1.0


def test_v53_target_action_loss_reports_global_masked_mean_contract():
    model = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=True,
        detach_target_condition=True,
        global_masked_mean=True,
    )
    with torch.no_grad():
        model.target_action_residual_expert.residual_head.weight.normal_(std=0.02)
    model.target_module_config.update(
        {
            "target_action_shuffled_every": 1,
            "target_action_shuffled_batch_size": 1,
            "target_action_counterfactual_decomposition_enabled": True,
            "target_action_local_reference_probe_enabled": True,
        }
    )
    batch, horizon = 3, 4
    target_output = TargetModuleOutput(
        current_tokens=torch.randn(batch, 8, 32),
        current_reference=torch.randn(batch, 8, 3),
        current_uncertainty=torch.full((batch, 8, 3), 0.1),
        current_visibility=torch.ones(batch, 8),
        auxiliary={
            "target_kv_confidence": torch.ones(batch, 8),
            "semantic_reliability_routed_score": torch.ones(batch, 1),
            "semantic_reliability_target": torch.ones(batch, 1),
            "semantic_reliability_target_valid": torch.ones(
                batch, 1, dtype=torch.bool
            ),
            "agent_position_world": torch.zeros(batch, 3),
            "agent_position_valid": torch.ones(batch, dtype=torch.bool),
        },
    )
    loss, metrics = model._target_action_residual_training_loss(
        base_action_hidden=torch.randn(batch, horizon, 16),
        base_action=torch.randn(batch, horizon, 7),
        base_action_loss_per_sample=torch.full((batch,), 0.2),
        target_action=torch.randn(batch, horizon, 7),
        target_output=target_output,
        timestep_action=torch.full((batch,), 500.0),
        action_weight=torch.ones(batch),
        action_is_pad=torch.zeros(batch, horizon, dtype=torch.bool),
        action_dim_is_pad=None,
    )
    loss.backward()

    assert metrics["target/action_global_masked_mean_enabled"] == 1.0
    assert metrics[
        "target/action_counterfactual_decomposition_enabled"
    ] == 1.0
    for name in (
        "target/action_shuffled_reference_only_gap",
        "target/action_shuffled_reference_only_positive_fraction",
        "target/action_shuffled_token_only_gap",
        "target/action_shuffled_token_only_positive_fraction",
        "target/action_local_reference_1cm_gap",
        "target/action_local_reference_1cm_positive_fraction",
        "target/action_local_reference_2cm_gap",
        "target/action_local_reference_2cm_positive_fraction",
        "target/action_local_reference_5cm_gap",
        "target/action_local_reference_5cm_positive_fraction",
    ):
        assert math.isfinite(metrics[name]), name
    assert metrics["target/action_local_reference_probe_enabled"] == 1.0
    assert metrics["target/action_local_reference_1cm_active_count"] == 2.0
    assert torch.isfinite(loss)


def test_local_reference_probe_is_exact_agent_relative_and_masks_padding():
    references = torch.tensor(
        [
            [[10.0, 0.0, 0.0], [10.0, 2.0, 0.0], [99.0, 99.0, 99.0]],
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        ],
        requires_grad=True,
    )
    target_valid = torch.tensor(
        [[True, True, False], [True, True, True]]
    )
    agents = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [9.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        ]
    )
    agent_valid = torch.tensor([[True, True], [False, False]])

    perturbed, active = ImageWAM._local_reference_perturbations(
        references=references,
        target_valid=target_valid,
        agent_position_world=agents,
        agent_position_valid=agent_valid,
        distances_m=(0.01, 0.02, 0.05),
    )

    assert perturbed.shape == (6, 2, 3, 3)
    assert active.tolist() == [True, False]
    assert not perturbed.requires_grad
    nearest_anchor = agents[0, 1]
    for index, expected_distance in enumerate(
        (0.01, 0.01, 0.02, 0.02, 0.05, 0.05)
    ):
        relative_delta = (
            (perturbed[index, 0, :2] - nearest_anchor)
            - (references.detach()[0, :2] - nearest_anchor)
        )
        torch.testing.assert_close(
            relative_delta.norm(dim=-1),
            torch.full((2,), expected_distance),
            atol=1e-6,
            rtol=1e-5,
        )


    torch.testing.assert_close(
        perturbed[:, 0, 2], references.detach()[0, 2].expand(6, -1)
    )
    torch.testing.assert_close(
        perturbed[:, 1], references.detach()[1].expand(6, -1, -1)
    )


def test_local_reference_probe_requires_counterfactual_decomposition():
    model = _model(enabled=True, action_residual=True)
    model.target_module_config.update(
        {
            "target_action_local_reference_probe_enabled": True,
            "target_action_counterfactual_decomposition_enabled": False,
        }
    )
    batch, horizon = 2, 4
    target_output = TargetModuleOutput(
        current_tokens=torch.randn(batch, 8, 32),
        current_reference=torch.randn(batch, 8, 3),
        current_uncertainty=torch.full((batch, 8, 3), 0.1),
        current_visibility=torch.ones(batch, 8),
        auxiliary={
            "target_kv_confidence": torch.ones(batch, 8),
            "semantic_reliability_routed_score": torch.ones(batch, 1),
        },
    )
    with pytest.raises(ValueError, match="requires.*decomposition"):
        model._target_action_residual_training_loss(
            base_action_hidden=torch.randn(batch, horizon, 16),
            base_action=torch.randn(batch, horizon, 7),
            base_action_loss_per_sample=torch.full((batch,), 0.2),
            target_action=torch.randn(batch, horizon, 7),
            target_output=target_output,
            timestep_action=torch.full((batch,), 500.0),
            action_weight=torch.ones(batch),
            action_is_pad=torch.zeros(batch, horizon, dtype=torch.bool),
            action_dim_is_pad=None,
        )


def test_local_reference_probe_does_not_change_loss_or_parameter_gradients():
    torch.manual_seed(41)
    control = _model(
        enabled=True,
        action_residual=True,
        conditional_minus_null=True,
        detach_target_condition=True,
    )
    probe = copy.deepcopy(control)
    common_config = {
        "target_action_shuffled_every": 1,
        "target_action_shuffled_batch_size": 1,
        "target_action_counterfactual_decomposition_enabled": True,
    }
    control.target_module_config.update(
        {**common_config, "target_action_local_reference_probe_enabled": False}
    )
    probe.target_module_config.update(
        {**common_config, "target_action_local_reference_probe_enabled": True}
    )
    batch, horizon = 3, 4
    target_output = TargetModuleOutput(
        current_tokens=torch.randn(batch, 8, 32),
        current_reference=torch.randn(batch, 8, 3),
        current_uncertainty=torch.full((batch, 8, 3), 0.1),
        current_visibility=torch.ones(batch, 8),
        auxiliary={
            "target_kv_confidence": torch.ones(batch, 8),
            "semantic_reliability_routed_score": torch.ones(batch, 1),
            "semantic_reliability_target": torch.ones(batch, 1),
            "semantic_reliability_target_valid": torch.ones(
                batch, 1, dtype=torch.bool
            ),
            "agent_position_world": torch.zeros(batch, 3),
            "agent_position_valid": torch.ones(batch, dtype=torch.bool),
        },
    )
    inputs = {
        "base_action_hidden": torch.randn(batch, horizon, 16),
        "base_action": torch.randn(batch, horizon, 7),
        "base_action_loss_per_sample": torch.full((batch,), 0.2),
        "target_action": torch.randn(batch, horizon, 7),
        "target_output": target_output,
        "timestep_action": torch.full((batch,), 500.0),
        "action_weight": torch.ones(batch),
        "action_is_pad": torch.zeros(batch, horizon, dtype=torch.bool),
        "action_dim_is_pad": None,
    }

    control_loss, _ = control._target_action_residual_training_loss(**inputs)
    probe_loss, probe_metrics = probe._target_action_residual_training_loss(
        **inputs
    )
    torch.testing.assert_close(probe_loss, control_loss, rtol=0.0, atol=0.0)
    control_loss.backward()
    probe_loss.backward()

    for (control_name, control_parameter), (probe_name, probe_parameter) in zip(
        control.named_parameters(), probe.named_parameters(), strict=True
    ):
        assert control_name == probe_name
        if control_parameter.grad is None or probe_parameter.grad is None:
            assert control_parameter.grad is probe_parameter.grad
        else:
            torch.testing.assert_close(
                probe_parameter.grad,
                control_parameter.grad,
                rtol=0.0,
                atol=0.0,
            )
    assert probe_metrics["target/action_local_reference_probe_enabled"] == 1.0
