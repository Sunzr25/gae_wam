import sys
import types
import unittest
from unittest import mock
import logging

import torch
import torch.nn as nn


_wan_stub = types.ModuleType("gae_wam.models.backbones.wan_video_dit")
_wan_stub.modulate = lambda x, shift, scale: x * (1 + scale) + shift
_wan_stub.rope_apply = lambda x, freqs, num_heads: x
_wan_stub.DiTBlock = nn.Module
_wan_stub.WanVideoDiT = nn.Module
_wan_stub.sinusoidal_embedding_1d = lambda *args, **kwargs: None
_wan_stub.precompute_freqs_cis = lambda *args, **kwargs: None
_logging_stub = types.ModuleType("gae_wam.utils.logging_config")
_logging_stub.get_logger = logging.getLogger
_logging_stub.setup_logging = lambda *args, **kwargs: None
sys.modules.setdefault("gae_wam.models.backbones.wan_video_dit", _wan_stub)
sys.modules.setdefault("gae_wam.utils.logging_config", _logging_stub)

from gae_wam.models.backbones.mot import MoT
from gae_wam.models.backbones.target_kv_adapter import GatedTargetKVAdapter


class _FakePE(nn.Module):
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            ids.shape[0],
            1,
            ids.shape[1],
            1,
            device=ids.device,
            dtype=ids.dtype,
        )


class _FakeActionBlock(nn.Module):
    def prepare_qkv(self, x: torch.Tensor, pe: torch.Tensor, mod) -> dict:
        del pe, mod
        return {"q": x, "k": x, "v": x, "residual_x": x}

    @staticmethod
    def apply_post(attn: torch.Tensor, state: dict) -> torch.Tensor:
        return state["residual_x"] + attn


class _FakeVideoDoubleBlock(nn.Module):
    @staticmethod
    def _prepare_qkv(img, txt, img_pe, txt_pe, img_mod, txt_mod):
        del img_pe, txt_pe, img_mod, txt_mod
        stream = torch.cat([txt, img], dim=1)
        qkv = stream.unsqueeze(1)
        return qkv, qkv, qkv, torch.empty(0), txt.shape[1], None

    @staticmethod
    def _apply_residuals(img, txt, img_attn, txt_attn, mods):
        del mods
        return img + img_attn, txt + txt_attn


class _FakeVideoSingleBlock(nn.Module):
    @staticmethod
    def _qkv(x, mod):
        del mod
        qkv = x.unsqueeze(1)
        return qkv, qkv, qkv, torch.zeros_like(x), torch.ones_like(x)

    @staticmethod
    def _out(residual_x, attn, mlp, gate):
        del mlp, gate
        return residual_x + attn


class _FakeExpert(nn.Module):
    block_protocol = "flux2"
    num_heads = 1
    num_kv_heads = 1
    attn_head_dim = 4

    def __init__(self, *, action: bool):
        super().__init__()
        self.double_layers = 1
        self.single_layers = 1
        if action:
            self.double_blocks = nn.ModuleList([_FakeActionBlock()])
            self.single_blocks = nn.ModuleList([_FakeActionBlock()])
        else:
            self.double_blocks = nn.ModuleList([_FakeVideoDoubleBlock()])
            self.single_blocks = nn.ModuleList([_FakeVideoSingleBlock()])
            self.transformer = nn.Module()
            self.transformer.pe_embedder = _FakePE()

    @property
    def blocks(self):
        return list(self.double_blocks) + list(self.single_blocks)


class _FakeCapture:
    def __init__(self):
        self.records = []

    @staticmethod
    def should_capture(layer_idx: int) -> bool:
        return True

    def update(self, attn_probs: torch.Tensor, **metadata) -> None:
        self.records.append((attn_probs, metadata))


def _make_mot() -> MoT:
    return MoT(
        {"video": _FakeExpert(action=False), "action": _FakeExpert(action=True)},
        mot_checkpoint_mixed_attn=False,
    )


def _video_cache(batch_size: int = 2, prefix_len: int = 2) -> dict:
    layer = {
        "k": torch.randn(batch_size, prefix_len, 4),
        "v": torch.randn(batch_size, prefix_len, 4),
    }
    return {"double": [layer], "single": [layer]}


def _attention_masks(action_len: int = 3, prefix_len: int = 2) -> dict:
    size = action_len + prefix_len
    mask = torch.ones(size, size, dtype=torch.bool)
    return {"double_joint": mask, "single": mask}


class TargetKVAdapterTest(unittest.TestCase):
    def test_cache_layout_types_visibility_and_uncertainty(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=2,
        )
        current = torch.randn(2, 3, 4)
        future = torch.randn(2, 3, 4)
        visibility = torch.tensor([[1.0, 0.0, 0.5], [1.0, 1.0, 1.0]])
        uncertainty = torch.zeros(2, 3, 3)
        uncertainty[1, 2] = float("inf")

        cache = adapter(
            current,
            future_tokens=future,
            current_visibility=visibility,
            current_uncertainty=uncertainty,
        )

        self.assertEqual(cache["version"], 1)
        self.assertEqual(len(cache["double"]), 1)
        self.assertEqual(len(cache["single"]), 2)
        self.assertEqual(cache["current_len"], 3)
        self.assertEqual(cache["future_len"], 3)
        self.assertEqual(cache["num_tokens"], 6)
        layer = cache["double"][0]
        self.assertEqual(layer["k"].shape, (2, 6, 4))
        self.assertEqual(layer["v"].shape, (2, 6, 4))
        self.assertFalse(layer["valid"][0, 1])
        self.assertFalse(layer["valid"][1, 2])
        self.assertTrue(torch.all(layer["valid"][:, 3:]))
        self.assertEqual(float(layer["gate"]), 0.0)

    def test_missing_future_is_fixed_width_and_invalid(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=0,
        )
        cache = adapter(torch.randn(1, 3, 4))
        self.assertEqual(cache["num_tokens"], 6)
        self.assertEqual(cache["future_len"], 3)
        self.assertTrue(cache["double"][0]["valid"][0, :3].all())
        self.assertFalse(cache["double"][0]["valid"][0, 3:].any())

    def test_geometry_confidence_scales_token_confidence(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=0,
            pad_missing_future=False,
        )
        tokens = torch.randn(1, 3, 4)
        geometry_confidence = torch.tensor([[1.0, 0.25, 0.0]])
        cache = adapter(
            tokens,
            current_visibility=torch.ones(1, 3),
            current_uncertainty=torch.zeros(1, 3, 3),
            current_geometry_confidence=geometry_confidence,
        )
        layer = cache["double"][0]
        torch.testing.assert_close(
            layer["confidence"],
            geometry_confidence,
        )
        self.assertTrue(layer["valid"][0, :2].all())
        self.assertFalse(layer["valid"][0, 2])

    def test_reliability_score_uses_current_tokens_and_maps_to_bounded_gain(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=0,
            pad_missing_future=False,
            reliability_gate_enabled=True,
            reliability_low=0.20,
            reliability_high=0.65,
            reliability_floor=0.0,
        )
        geometry_confidence = torch.tensor(
            [[0.20, 0.20, 0.20], [0.65, 0.65, 0.65]]
        )
        cache = adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.ones(2, 3),
            current_uncertainty=torch.zeros(2, 3),
            current_geometry_confidence=geometry_confidence,
        )

        torch.testing.assert_close(
            cache["reliability_score"], torch.tensor([[0.20], [0.65]])
        )
        torch.testing.assert_close(
            cache["reliability_gain"], torch.tensor([[0.0], [1.0]])
        )
        layer = cache["double"][0]
        torch.testing.assert_close(
            layer["kv_reliability_gain"], cache["reliability_gain"]
        )

    def test_future_typed_primary_uses_future_geometry_without_current_semantics(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=0,
            pad_missing_future=False,
            reliability_gate_enabled=True,
            semantic_reliability_enabled=True,
            reliability_score_mode="semantic_with_geometry_bypass",
            reliability_low=0.20,
            reliability_high=0.60,
        )
        future = torch.randn(1, 3, 4)
        future_confidence = torch.full((1, 3), 0.40)
        typed, _, _, _, _ = adapter._typed_tokens(
            future,
            None,
            torch.ones(1, 3),
            None,
            torch.zeros(1, 3),
            None,
            future_confidence,
            None,
            "future",
        )
        torch.testing.assert_close(
            typed,
            adapter.input_norm(future + adapter.type_embedding[1][None, None]),
        )

        cache = adapter(
            future,
            current_visibility=torch.ones(1, 3),
            current_uncertainty=torch.zeros(1, 3),
            current_geometry_confidence=future_confidence,
            current_semantic_reliability=None,
            current_token_type="future",
            semantic_reliability_enabled_override=False,
        )
        assert cache["current_len"] == 0
        assert cache["future_len"] == 3
        assert cache["num_tokens"] == 3
        torch.testing.assert_close(
            cache["geometry_reliability_score"], torch.tensor([[0.40]])
        )
        torch.testing.assert_close(
            cache["semantic_reliability_score"], torch.ones(1, 1)
        )
        torch.testing.assert_close(
            cache["reliability_score"], torch.tensor([[0.40]])
        )
        torch.testing.assert_close(
            cache["reliability_gain"], torch.tensor([[0.50]])
        )

    def test_semantic_reliability_conservatively_multiplies_geometry(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=0,
            pad_missing_future=False,
            reliability_gate_enabled=True,
            semantic_reliability_enabled=True,
            reliability_low=0.10,
            reliability_high=0.50,
        )
        cache = adapter(
            torch.randn(1, 3, 4),
            current_visibility=torch.ones(1, 3),
            current_uncertainty=torch.zeros(1, 3),
            current_geometry_confidence=torch.full((1, 3), 0.8),
            current_semantic_reliability=torch.tensor([[0.25]]),
        )
        torch.testing.assert_close(
            cache["geometry_reliability_score"], torch.tensor([[0.8]])
        )
        torch.testing.assert_close(
            cache["semantic_reliability_score"], torch.tensor([[0.25]])
        )
        torch.testing.assert_close(
            cache["reliability_score"], torch.tensor([[0.2]])
        )
        torch.testing.assert_close(
            cache["reliability_gain"], torch.tensor([[0.25]])
        )

    def test_semantic_reliability_can_use_geometry_as_hard_bypass_only(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=0,
            pad_missing_future=False,
            reliability_gate_enabled=True,
            semantic_reliability_enabled=True,
            reliability_score_mode="semantic_with_geometry_bypass",
            reliability_low=0.25,
            reliability_high=0.60,
        )
        cache = adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.tensor(
                [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]
            ),
            current_uncertainty=torch.zeros(2, 3),
            current_geometry_confidence=torch.full((2, 3), 0.2),
            current_semantic_reliability=torch.tensor([[0.50], [0.90]]),
        )
        torch.testing.assert_close(
            cache["geometry_reliability_score"], torch.tensor([[0.2], [0.0]])
        )
        torch.testing.assert_close(
            cache["reliability_score"], torch.tensor([[0.50], [0.90]])
        )
        torch.testing.assert_close(
            cache["reliability_gain"], torch.tensor([[5.0 / 7.0], [0.0]])
        )

    def test_reliability_configuration_validation(self):
        kwargs = {
            "token_dim": 4,
            "num_kv_heads": 1,
            "attn_head_dim": 4,
            "num_double_layers": 1,
            "num_single_layers": 0,
        }
        with self.assertRaisesRegex(ValueError, "reliability thresholds"):
            GatedTargetKVAdapter(
                **kwargs,
                reliability_low=0.7,
                reliability_high=0.6,
            )
        with self.assertRaisesRegex(ValueError, "reliability_floor"):
            GatedTargetKVAdapter(**kwargs, reliability_floor=1.1)
        with self.assertRaisesRegex(ValueError, "reliability_score_mode"):
            GatedTargetKVAdapter(**kwargs, reliability_score_mode="unknown")

    def test_bfloat16_cache(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=1,
        ).to(dtype=torch.bfloat16)
        cache = adapter(torch.randn(2, 3, 4, dtype=torch.bfloat16))
        self.assertEqual(cache["double"][0]["k"].dtype, torch.bfloat16)
        self.assertEqual(cache["single"][0]["v"].dtype, torch.bfloat16)

    def test_from_mot_uses_exact_layer_layout(self):
        adapter = GatedTargetKVAdapter.from_mot(_make_mot(), token_dim=4)
        self.assertEqual(adapter.num_double_layers, 1)
        self.assertEqual(adapter.num_single_layers, 1)
        self.assertEqual(adapter.attn_dim, 4)

    def test_global_layer_stride_preserves_layout_with_none_entries(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=2,
            layer_stride=2,
        )
        cache = adapter(torch.randn(1, 3, 4))

        self.assertEqual(cache["layer_stride"], 2)
        self.assertIsNotNone(cache["double"][0])  
        self.assertIsNone(cache["single"][0])  
        self.assertIsNotNone(cache["single"][1])  

    def test_explicit_active_layers_override_stride_and_initialize_gate(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=2,
            num_single_layers=3,
            layer_stride=4,
            active_layer_indices=[1, 3],
            initial_gate=0.03,
            normalize_residual=True,
        )
        cache = adapter(torch.randn(1, 3, 4))
        layers = cache["double"] + cache["single"]
        self.assertEqual(
            [index for index, layer in enumerate(layers) if layer is not None],
            [1, 3],
        )
        for index in (1, 3):
            self.assertAlmostEqual(
                float(torch.tanh(layers[index]["gate"])),
                0.03,
                places=6,
            )
            self.assertTrue(layers[index]["normalize_residual"])

    def test_bounded_gate_has_positive_floor_and_film_payload(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=1,
            action_hidden_dim=4,
            initial_gate=0.05,
            bounded_gate_min=0.03,
            bounded_gate_max=0.08,
            film_enabled=True,
            film_strength=0.05,
        )
        with torch.no_grad():
            adapter.layer_gates.fill_(-100.0)
        effective = adapter.effective_layer_gates()
        torch.testing.assert_close(effective, torch.full_like(effective, 0.03))
        cache = adapter(torch.randn(2, 3, 4))
        layer = cache["double"][0]
        self.assertEqual(tuple(layer["film_scale"].shape), (2, 4))
        self.assertEqual(tuple(layer["film_shift"].shape), (2, 4))
        self.assertEqual(float(layer["film_strength"]), 0.05)

    def test_utilization_decoder_reads_final_action_hidden(self):
        adapter = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=0,
            action_hidden_dim=4,
            utilization_decoder_enabled=True,
        )
        decoded = adapter.decode_action_geometry(torch.randn(2, 5, 4))
        self.assertEqual(tuple(decoded.shape), (2, 3))

    def test_stride_does_not_change_checkpoint_state_dict_shapes(self):
        dense = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=2,
            layer_stride=1,
        )
        sparse = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=2,
            layer_stride=4,
        )

        self.assertEqual(dense.state_dict().keys(), sparse.state_dict().keys())
        for key in dense.state_dict():
            self.assertEqual(dense.state_dict()[key].shape, sparse.state_dict()[key].shape)
        sparse.load_state_dict(dense.state_dict(), strict=True)

    def test_layer_stride_must_be_positive_integer(self):
        kwargs = {
            "token_dim": 4,
            "num_kv_heads": 1,
            "attn_head_dim": 4,
            "num_double_layers": 1,
            "num_single_layers": 1,
        }
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    GatedTargetKVAdapter(**kwargs, layer_stride=invalid)

    def test_disabled_adapter_skips_projection_without_changing_state_dict(self):
        enabled = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=1,
        )
        disabled = GatedTargetKVAdapter(
            token_dim=4,
            num_kv_heads=1,
            attn_head_dim=4,
            num_double_layers=1,
            num_single_layers=1,
            enabled=False,
        )
        self.assertEqual(set(enabled.state_dict()), set(disabled.state_dict()))
        cache = disabled(torch.randn(2, 3, 4))
        self.assertEqual(cache["num_tokens"], 0)
        self.assertTrue(all(layer is None for layer in cache["double"]))
        self.assertTrue(all(layer is None for layer in cache["single"]))


class TargetKVFusionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.mot = _make_mot()
        self.adapter = GatedTargetKVAdapter.from_mot(self.mot, token_dim=4)
        self.action = torch.randn(2, 3, 4)
        self.action_ids = torch.zeros(2, 3, 1)
        self.video_cache = _video_cache()
        self.masks = _attention_masks()
        self.action_mod = {"double_img": None, "single": None}

    def _cached_forward(self, target_cache=None):
        return self.mot.forward_flux2_action_with_video_cache(
            action_tokens=self.action,
            action_ids=self.action_ids,
            action_t_mod=self.action_mod,
            video_kv_cache=self.video_cache,
            attention_mask=self.masks,
            video_seq_len=2,
            target_kv_cache=target_cache,
        )

    def test_none_and_zero_gate_are_numerically_identical(self):
        baseline = self._cached_forward()
        cache = self.adapter(torch.randn(2, 3, 4))
        with_target = self._cached_forward(cache)
        torch.testing.assert_close(with_target, baseline, atol=1e-6, rtol=0)

    def test_nonzero_gate_changes_action(self):
        cache = self.adapter(torch.randn(2, 3, 4))
        with torch.no_grad():
            self.adapter.layer_gates.fill_(1.0)
        changed = self._cached_forward(cache)
        baseline = self._cached_forward()
        self.assertFalse(torch.allclose(changed, baseline))

    def test_v2_bounded_kv_and_film_change_action_but_invalid_is_noop(self):
        adapter = GatedTargetKVAdapter.from_mot(
            self.mot,
            token_dim=4,
            pad_missing_future=False,
            initial_gate=0.05,
            bounded_gate_min=0.03,
            bounded_gate_max=0.08,
            film_enabled=True,
            film_strength=0.05,
        )
        valid_cache = adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.ones(2, 3),
        )
        self.assertFalse(
            torch.allclose(self._cached_forward(valid_cache), self._cached_forward())
        )
        invalid_cache = adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.zeros(2, 3),
        )
        torch.testing.assert_close(
            self._cached_forward(invalid_cache),
            self._cached_forward(),
            atol=1e-6,
            rtol=0,
        )

    def test_zero_reliability_is_noop_even_when_geometry_is_valid(self):
        adapter = GatedTargetKVAdapter.from_mot(
            self.mot,
            token_dim=4,
            pad_missing_future=False,
            initial_gate=0.05,
            bounded_gate_min=0.03,
            bounded_gate_max=0.08,
            normalize_residual=True,
            film_enabled=True,
            film_strength=0.05,
            reliability_gate_enabled=True,
            reliability_low=0.20,
            reliability_high=0.65,
        )
        cache = adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.ones(2, 3),
            current_uncertainty=torch.zeros(2, 3),
            current_geometry_confidence=torch.full((2, 3), 0.20),
        )
        self.assertTrue(bool((cache["reliability_gain"] == 0).all()))
        torch.testing.assert_close(
            self._cached_forward(cache),
            self._cached_forward(),
            atol=1e-6,
            rtol=0,
        )

    def test_unit_reliability_matches_original_v2_path(self):
        adapter = GatedTargetKVAdapter.from_mot(
            self.mot,
            token_dim=4,
            pad_missing_future=False,
            initial_gate=0.05,
            bounded_gate_min=0.03,
            bounded_gate_max=0.08,
            normalize_residual=True,
            film_enabled=True,
            film_strength=0.05,
            reliability_gate_enabled=True,
            reliability_low=0.20,
            reliability_high=0.65,
        )
        cache = adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.ones(2, 3),
            current_uncertainty=torch.zeros(2, 3),
            current_geometry_confidence=torch.full((2, 3), 0.65),
        )
        legacy_cache = {
            key: value for key, value in cache.items() if key not in {"double", "single"}
        }
        for block_name in ("double", "single"):
            legacy_cache[block_name] = []
            for layer in cache[block_name]:
                legacy_layer = None if layer is None else dict(layer)
                if legacy_layer is not None:
                    legacy_layer.pop("kv_reliability_gain", None)
                    legacy_layer.pop("film_reliability_gain", None)
                legacy_cache[block_name].append(legacy_layer)
        torch.testing.assert_close(
            self._cached_forward(cache),
            self._cached_forward(legacy_cache),
            atol=1e-6,
            rtol=0,
        )

    def test_reliability_scales_kv_and_film_after_normalization(self):
        adapter = GatedTargetKVAdapter.from_mot(
            self.mot,
            token_dim=4,
            pad_missing_future=False,
            initial_gate=0.05,
            bounded_gate_min=0.03,
            bounded_gate_max=0.08,
            normalize_residual=True,
            film_enabled=True,
            film_strength=0.05,
            reliability_gate_enabled=True,
            reliability_low=0.20,
            reliability_high=0.65,
        )
        cache = adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.ones(2, 3),
            current_uncertainty=torch.zeros(2, 3),
            current_geometry_confidence=torch.full((2, 3), 0.425),
        )
        self._cached_forward(cache)
        layer = cache["double"][0]
        self.assertEqual(layer["_diag_kv_calls"], 1)
        self.assertEqual(layer["_diag_film_calls"], 1)
        torch.testing.assert_close(
            layer["_diag_kv_rms_after_sum"],
            0.5 * layer["_diag_kv_rms_before_sum"],
            atol=1e-6,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            layer["_diag_film_rms_after_sum"],
            0.5 * layer["_diag_film_rms_before_sum"],
            atol=1e-6,
            rtol=1e-5,
        )

    def test_zero_initialized_gate_receives_gradient(self):
        cache = self.adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.ones(2, 3),
        )
        output = self._cached_forward(cache)
        output.square().mean().backward()
        self.assertIsNotNone(self.adapter.layer_gates.grad)
        self.assertGreater(float(self.adapter.layer_gates.grad.abs().sum()), 0.0)

    def test_all_invalid_target_is_zero_residual(self):
        cache = self.adapter(
            torch.randn(2, 3, 4),
            current_visibility=torch.zeros(2, 3),
        )
        with torch.no_grad():
            self.adapter.layer_gates.fill_(1.0)
        torch.testing.assert_close(self._cached_forward(cache), self._cached_forward())

    def test_cache_is_built_once_and_reused(self):
        calls = 0

        def count_calls(module, args, output):
            nonlocal calls
            calls += 1

        handle = self.adapter.register_forward_hook(count_calls)
        cache = self.adapter(torch.randn(2, 3, 4))
        self._cached_forward(cache)
        self._cached_forward(cache)
        handle.remove()
        self.assertEqual(calls, 1)

    def test_invalid_layer_count_fails_early(self):
        cache = self.adapter(torch.randn(2, 3, 4))
        cache["single"] = []
        with self.assertRaisesRegex(ValueError, "must contain 1 layers"):
            self._cached_forward(cache)

    def test_none_layer_is_valid_and_skips_target_attention_kernel(self):
        sparse_adapter = GatedTargetKVAdapter.from_mot(
            self.mot,
            token_dim=4,
            layer_stride=4,
        )
        cache = sparse_adapter(torch.randn(2, 3, 4))
        self.assertIsNotNone(cache["double"][0])
        self.assertIsNone(cache["single"][0])

        with mock.patch.object(
            self.mot,
            "_mixed_attention",
            wraps=self.mot._mixed_attention,
        ) as attention:
            self._cached_forward(cache)


        self.assertEqual(attention.call_count, 3)

    def test_non_dict_non_none_layer_fails_early(self):
        cache = self.adapter(torch.randn(2, 3, 4))
        cache["single"][0] = "invalid"
        with self.assertRaisesRegex(TypeError, "must be a dict or None"):
            self._cached_forward(cache)

    def test_wrapper_accepts_target_cache_in_action_context(self):
        cache = self.adapter(torch.randn(2, 3, 4))
        baseline = self.mot.forward_action_with_video_cache(
            action_tokens=self.action,
            action_freqs=None,
            action_t_mod=self.action_mod,
            action_context_payload={"ids": self.action_ids},
            video_kv_cache=self.video_cache,
            attention_mask=self.masks,
            video_seq_len=2,
        )
        with_target = self.mot.forward_action_with_video_cache(
            action_tokens=self.action,
            action_freqs=None,
            action_t_mod=self.action_mod,
            action_context_payload={"ids": self.action_ids, "target_kv_cache": cache},
            video_kv_cache=self.video_cache,
            attention_mask=self.masks,
            video_seq_len=2,
        )
        torch.testing.assert_close(with_target, baseline, atol=1e-6, rtol=0)

    def test_attention_capture_keeps_edit_prefix_semantics(self):
        capture = _FakeCapture()
        self.mot.action_attention_capture = capture
        cache = self.adapter(torch.randn(2, 3, 4))
        self._cached_forward(cache)
        self.assertEqual(len(capture.records), 2)
        for probs, metadata in capture.records:
            self.assertEqual(metadata["prefix_len"], 2)
            self.assertEqual(metadata["action_len"], 3)
            self.assertEqual(probs.shape[-1], 5)

    def test_target_attention_capture_reports_target_token_boundaries(self):
        capture = _FakeCapture()
        self.mot.target_attention_capture = capture
        cache = self.adapter(
            torch.randn(2, 3, 4),
            future_tokens=torch.randn(2, 2, 4),
        )
        self._cached_forward(cache)
        self.assertEqual(len(capture.records), 2)
        for probs, metadata in capture.records:
            self.assertEqual(metadata["current_len"], 3)
            self.assertEqual(metadata["future_len"], 2)
            self.assertEqual(probs.shape[-1], 5)
            self.assertIn(metadata["layer_idx"], (0, 1))
            self.assertTrue(torch.isfinite(metadata["injected_to_edit_rms"]).all())

    def test_joint_training_path_uses_same_gated_residual(self):
        flux2_module = types.ModuleType("flux2")
        flux2_model = types.ModuleType("flux2.model")
        flux2_model.apply_rope = lambda q, k, pe: (q, k)
        flux2_module.model = flux2_model
        target_cache = self.adapter(torch.randn(2, 3, 4))

        embeds = {
            "video": {"txt": torch.randn(2, 1, 4), "img": torch.randn(2, 1, 4)},
            "action": torch.randn(2, 2, 4),
        }
        masks = {
            "double_joint": torch.ones(4, 4, dtype=torch.bool),
            "single": torch.ones(4, 4, dtype=torch.bool),
        }
        freqs = {
            "video": {"txt": torch.zeros(2, 1, 1), "img": torch.zeros(2, 1, 1)}
        }
        t_mod = {
            "video": {"double_img": None, "double_txt": None, "single": None},
            "action": {"double_img": None, "single": None},
        }
        context = {"action": {"ids": torch.zeros(2, 2, 1)}}
        context_with_target = {
            "action": {"ids": torch.zeros(2, 2, 1), "target_kv_cache": target_cache}
        }

        with mock.patch.dict(
            sys.modules,
            {"flux2": flux2_module, "flux2.model": flux2_model},
        ):
            baseline = self.mot._forward_flux2(embeds, masks, freqs, context, t_mod)["action"]
            zero_gate = self.mot._forward_flux2(
                embeds,
                masks,
                freqs,
                context_with_target,
                t_mod,
            )["action"]
            torch.testing.assert_close(zero_gate, baseline, atol=1e-6, rtol=0)
            with torch.no_grad():
                self.adapter.layer_gates.fill_(1.0)
            changed = self.mot._forward_flux2(
                embeds,
                masks,
                freqs,
                context_with_target,
                t_mod,
            )["action"]
            self.assertFalse(torch.allclose(changed, baseline))

    def test_clean_action_stream_changes_video_but_not_policy_action(self):
        flux2_module = types.ModuleType("flux2")
        flux2_model = types.ModuleType("flux2.model")
        flux2_model.apply_rope = lambda q, k, pe: (q, k)
        flux2_module.model = flux2_model
        video = {
            "txt": torch.randn(2, 1, 4),
            "img": torch.randn(2, 1, 4),
        }
        noisy_action = torch.randn(2, 2, 4)
        clean_action = torch.randn(2, 2, 4)
        embeds = {
            "video": video,
            "action": noisy_action,
            "clean_action": clean_action,
        }

        directed = torch.zeros(2, 6, 6, dtype=torch.bool)
        directed[:, 0, 0] = True
        directed[:, 1, [0, 1, 4, 5]] = True
        directed[:, 2:4, 0] = True
        directed[:, 2:4, 2:4] = True
        directed[:, 4:6, 0] = True
        directed[:, 4:6, 4:6] = True
        masks = {"double_joint": directed, "single": directed.clone()}
        freqs = {
            "video": {
                "txt": torch.zeros(2, 1, 1),
                "img": torch.zeros(2, 1, 1),
            }
        }
        t_mod = {
            "video": {"double_img": None, "double_txt": None, "single": None},
            "action": {"double_img": None, "single": None},
            "clean_action": {"double_img": None, "single": None},
        }
        context = {
            "video": None,
            "action": {"ids": torch.zeros(2, 2, 1)},
            "clean_action": {"ids": torch.zeros(2, 2, 1)},
        }
        changed_embeds = dict(embeds)
        changed_embeds["clean_action"] = clean_action + 3.0

        with mock.patch.dict(
            sys.modules,
            {"flux2": flux2_module, "flux2.model": flux2_model},
        ):
            baseline = self.mot._forward_flux2(
                embeds, masks, freqs, context, t_mod
            )
            changed = self.mot._forward_flux2(
                changed_embeds, masks, freqs, context, t_mod
            )
        self.assertFalse(
            torch.allclose(changed["video"]["img"], baseline["video"]["img"])
        )
        torch.testing.assert_close(
            changed["action"], baseline["action"], atol=0.0, rtol=0.0
        )

    def test_joint_training_geometry_capture_is_observational_only(self):
        flux2_module = types.ModuleType("flux2")
        flux2_model = types.ModuleType("flux2.model")
        flux2_model.apply_rope = lambda q, k, pe: (q, k)
        flux2_module.model = flux2_model
        embeds = {
            "video": {
                "txt": torch.randn(2, 1, 4),
                "img": torch.randn(2, 2, 4, requires_grad=True),
            },
            "action": torch.randn(2, 2, 4),
        }
        masks = {
            "double_joint": torch.ones(5, 5, dtype=torch.bool),
            "single": torch.ones(5, 5, dtype=torch.bool),
        }
        freqs = {
            "video": {
                "txt": torch.zeros(2, 1, 1, 1),
                "img": torch.zeros(2, 1, 2, 1),
            }
        }
        t_mod = {
            "video": {"double_img": None, "double_txt": None, "single": None},
            "action": {"double_img": None, "single": None},
        }
        baseline_context = {"video": None, "action": {"ids": torch.zeros(2, 2, 1)}}
        capture_context = {
            "video": {
                "geometry_capture": {"block_type": "single", "layer": 0}
            },
            "action": {"ids": torch.zeros(2, 2, 1)},
        }
        with mock.patch.dict(
            sys.modules,
            {"flux2": flux2_module, "flux2.model": flux2_model},
        ):
            baseline = self.mot._forward_flux2(
                embeds, masks, freqs, baseline_context, t_mod
            )
            captured = self.mot._forward_flux2(
                embeds, masks, freqs, capture_context, t_mod
            )
            torch.testing.assert_close(
                captured["video"]["img"], baseline["video"]["img"]
            )
            torch.testing.assert_close(captured["action"], baseline["action"])
            self.assertEqual(captured["geometry_hidden"].shape, (2, 2, 4))
            captured["geometry_hidden"].sum().backward()
            self.assertIsNotNone(embeds["video"]["img"].grad)

            bad_context = {
                "video": {
                    "geometry_capture": {"block_type": "single", "layer": 1}
                },
                "action": {"ids": torch.zeros(2, 2, 1)},
            }
            with self.assertRaisesRegex(ValueError, "outside single block range"):
                self.mot._forward_flux2(
                    embeds, masks, freqs, bad_context, t_mod
                )


if __name__ == "__main__":
    unittest.main()
