import unittest

import torch

from gae_wam.models.backbones.target_geometry import (
    Future3DTokenPredictor,
    TargetGeometryLoss,
    TargetGeometryModule,
    TargetModuleOutput,
    project_world_to_views,
    triangulate_rays,
)


def _cameras(batch=1, views=2, height=80, width=100):
    intrinsic = torch.tensor(
        [[80.0, 0.0, width / 2], [0.0, 80.0, height / 2], [0.0, 0.0, 1.0]]
    )
    intrinsic = intrinsic.view(1, 1, 3, 3).expand(batch, views, -1, -1).clone()
    world_to_camera = torch.eye(4).view(1, 1, 4, 4).expand(batch, views, -1, -1).clone()
    camera_x = torch.linspace(-0.1, 0.1, views)
    world_to_camera[:, :, 0, 3] = -camera_x
    image_size = torch.tensor((height, width)).view(1, 1, 2).expand(batch, views, -1).clone()
    return intrinsic, world_to_camera, image_size


def _module(mode="target_3d", input_dim=16, text_dim=12):
    return TargetGeometryModule(
        input_dim,
        text_dim,
        {
            "mode": mode,
            "num_tokens": 8,
            "token_dim": 32,
            "num_refine_layers": 2,
            "samples_per_view": 4,
            "mask_projection_size": (8, 10),
            "predict_future_tokens": True,
            "mask_projection_aux": True,
        },
    )


class CameraGeometryTest(unittest.TestCase):
    def test_projection_and_triangulation(self):
        intrinsic, transform, size = _cameras()
        point = torch.tensor([[[0.0, 0.0, 1.0]]])
        pixels, grid, depth = project_world_to_views(point, intrinsic, transform, size)
        torch.testing.assert_close(depth, torch.ones_like(depth))
        torch.testing.assert_close(pixels[..., 1], torch.full_like(pixels[..., 1], 40.0))

        recovered, support = triangulate_rays(
            pixels,
            torch.ones(1, 2, 1),
            intrinsic,
            transform,
            fallback_center=torch.tensor([0.0, 0.0, 0.5]),
            fallback_depth=0.7,
        )
        torch.testing.assert_close(recovered, point, atol=2e-3, rtol=0)
        torch.testing.assert_close(support, torch.full_like(support, 2.0))


class TargetGeometryModuleTest(unittest.TestCase):
    def _inputs(self, views=2, batch=2):
        features = torch.randn(batch, views, 6, 8, 16)
        text = torch.randn(batch, 12)
        intrinsic, transform, size = _cameras(batch=batch, views=views)
        valid = torch.ones(batch, views, dtype=torch.bool)
        return features, text, intrinsic, transform, valid, size

    def test_geometry_global_weighted_mean_single_rank_and_empty_mask(self):
        loss_module = TargetGeometryLoss(global_masked_mean_enabled=True)
        values = torch.tensor([1.0, 5.0, 9.0], requires_grad=True)
        weights = torch.tensor([1.0, 0.5, 0.0])
        loss = loss_module._weighted_mean(values, weights)
        torch.testing.assert_close(loss, torch.tensor(7.0 / 3.0))
        loss.backward()
        torch.testing.assert_close(
            values.grad, torch.tensor([2.0 / 3.0, 1.0 / 3.0, 0.0])
        )

        empty_values = torch.tensor([3.0, 7.0], requires_grad=True)
        empty = loss_module._weighted_mean(
            empty_values, torch.zeros_like(empty_values)
        )
        assert empty.requires_grad
        empty.backward()
        torch.testing.assert_close(empty_values.grad, torch.zeros(2))

    def _build_visual_hull_teacher(self, *, multi_point_enabled):
        config = {
            "mode": "target_3d",
            "num_tokens": 4,
            "token_dim": 32,
            "num_refine_layers": 0,
            "predict_future_tokens": False,
            "mask_projection_aux": False,
            "teacher_reference_method": "visual_hull",
            "teacher_depth_min": 0.8,
            "teacher_depth_max": 1.2,
            "teacher_depth_candidates": 32,
            "teacher_ray_seeds": 8,
            "teacher_mask_support_threshold": 0.1,
        }
        if multi_point_enabled is not None:
            config["teacher_visual_hull_multi_point_enabled"] = (
                multi_point_enabled
            )
        module = TargetGeometryModule(16, 12, config)
        intrinsic, transform, size = _cameras(batch=1, views=2)
        valid = torch.ones(1, 2, dtype=torch.bool)


        masks = torch.zeros(1, 2, 1, 80, 100)
        masks[:, :, :, 8:72, 8:92] = 1.0
        teacher, teacher_valid, teacher_2d = (
            module.build_mask_teacher_reference(
                target_masks=masks,
                target_mask_valid=valid,
                target_mask_confidence=torch.ones(1, 2),
                camera_intrinsics_cv=intrinsic,
                world_to_camera_cv=transform,
                camera_image_size=size,
                view_valid=valid,
            )
        )
        return (
            teacher,
            teacher_valid,
            teacher_2d,
            masks,
            intrinsic,
            transform,
            size,
        )

    def test_2d_and_3d_shapes_match(self):
        inputs = self._inputs()
        output_3d = _module("target_3d")(*inputs)
        output_2d = _module("target_2d")(
            inputs[0],
            inputs[1],
            view_valid=inputs[4],
            camera_image_size=inputs[5],
        )
        for output in (output_2d, output_3d):
            self.assertEqual(tuple(output.current_tokens.shape), (2, 8, 32))
            self.assertEqual(tuple(output.current_reference.shape), (2, 8, 3))
            self.assertEqual(tuple(output.current_uncertainty.shape), (2, 8, 3))
            self.assertEqual(tuple(output.future_tokens.shape), (2, 8, 32))
            self.assertEqual(tuple(output.projected_masks["current"].shape), (2, 2, 1, 8, 10))

    def test_view_permutation_is_invariant(self):
        torch.manual_seed(3)
        module = _module("target_3d").eval()
        inputs = self._inputs(views=3, batch=1)
        output = module(*inputs)
        permutation = torch.tensor([2, 0, 1])
        permuted_inputs = tuple(
            value[:, permutation] if index in (0, 2, 3, 4, 5) else value
            for index, value in enumerate(inputs)
        )
        permuted = module(*permuted_inputs)
        torch.testing.assert_close(output.current_tokens, permuted.current_tokens, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(
            output.current_reference, permuted.current_reference, atol=2e-5, rtol=2e-5
        )

    def test_invalid_view_does_not_change_result(self):
        torch.manual_seed(4)
        module = _module("target_3d").eval()
        two = self._inputs(views=2, batch=1)
        output_two = module(*two)
        third_feature = torch.randn(1, 1, 6, 8, 16) * 100
        features = torch.cat((two[0], third_feature), dim=1)
        intrinsic, transform, size = _cameras(batch=1, views=3)

        intrinsic[:, :2] = two[2]
        transform[:, :2] = two[3]
        size[:, :2] = two[5]
        valid = torch.tensor([[True, True, False]])
        output_three = module(features, two[1], intrinsic, transform, valid, size)
        torch.testing.assert_close(output_two.current_tokens, output_three.current_tokens, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(
            output_two.current_reference, output_three.current_reference, atol=2e-5, rtol=2e-5
        )

    def test_empty_mask_and_all_invalid_are_finite(self):
        module = _module("target_3d")
        inputs = list(self._inputs(batch=1))
        inputs[4] = torch.zeros_like(inputs[4])
        empty_mask = torch.zeros(1, 2, 1, 24, 32)
        output = module(*inputs, initial_target_mask=empty_mask)
        self.assertTrue(torch.isfinite(output.current_tokens).all())
        self.assertTrue(torch.isfinite(output.current_reference).all())
        torch.testing.assert_close(output.current_visibility, torch.zeros_like(output.current_visibility))
        torch.testing.assert_close(output.current_uncertainty, torch.ones_like(output.current_uncertainty))

    def test_invisible_initial_triangulation_uses_visible_workspace_anchors(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 0,
                "workspace_center": (0.0, 0.0, 1.0),
                "workspace_anchor_radius": 0.02,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
            },
        )
        inputs = self._inputs(batch=1)

        def invalid_triangulation(*args, **kwargs):
            return (
                torch.full((1, 8, 3), -100.0),
                torch.full((1, 8), 2.0),
            )

        module._initial_3d_reference = invalid_triangulation
        output = module(*inputs)
        self.assertTrue(output.auxiliary["triangulation_fallback"].all())
        self.assertFalse(
            output.auxiliary["current_reference_geometry_valid"].any()
        )
        self.assertTrue(output.auxiliary["projected_visible"].all())
        self.assertLess(
            float(
                (
                    output.current_reference
                    - torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3)
                ).norm(dim=-1).max()
            ),
            0.021,
        )

    def test_reference_updates_are_bounded(self):
        module = _module("target_3d")
        for layer in module.layers:
            torch.nn.init.zeros_(layer.reference_delta.weight)
            torch.nn.init.constant_(layer.reference_delta.bias, 100.0)
        inputs = self._inputs(batch=1)
        previous = torch.zeros(1, 8, 3)
        output = module(*inputs, previous_target_state=previous)
        displacement = (output.current_reference - previous).norm(dim=-1)
        self.assertLessEqual(
            float(displacement.max()),
            module.total_trust_radius + 1e-5,
        )
        torch.testing.assert_close(
            output.auxiliary["reference_offset"],
            output.current_reference - previous,
        )
        regularization = TargetGeometryLoss()(output)[
            "reference_regularization"
        ]
        self.assertGreater(float(regularization), 0.1)

    def test_normalized_refinement_predictors_do_not_saturate_on_large_features(self):
        torch.manual_seed(17)
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 1,
                "samples_per_view": 2,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "refinement_input_normalization_enabled": True,
            },
        )
        layer = module.layers[0]
        with torch.no_grad():
            layer.reference_delta.weight.normal_(mean=0.0, std=1e-3)
            layer.reference_delta.bias.zero_()
            layer.uncertainty.weight.normal_(mean=0.0, std=1e-3)
            layer.uncertainty.bias.zero_()
        inputs = list(self._inputs(batch=1))

        inputs[0] = inputs[0] * 1e4
        output = module(*inputs)
        loss = TargetGeometryLoss()(output)["reference_regularization"]
        loss.backward()

        assert layer.reference_delta.weight.grad is not None
        assert torch.isfinite(layer.reference_delta.weight.grad).all()
        assert float(layer.reference_delta.weight.grad.abs().sum()) > 0.0
        assert layer.uncertainty.weight.grad is not None
        assert torch.isfinite(layer.uncertainty.weight.grad).all()
        assert float(layer.uncertainty.weight.grad.abs().sum()) > 0.0

    def test_temporal_fusion_retriangulates_and_caps_history_weight(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "temporal_reference_mode": "fuse",
                "temporal_previous_max_weight": 0.35,
            },
        ).eval()
        inputs = self._inputs(batch=1)
        observed = torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(1, 8, 3)

        def fixed_triangulation(*args, **kwargs):
            return observed.clone(), torch.full((1, 8), 2.0)

        module._initial_3d_reference = fixed_triangulation
        previous = observed + torch.tensor([0.02, 0.0, 0.0])
        output = module(*inputs, previous_target_state=previous)
        weight = output.auxiliary["temporal_previous_weight"]
        self.assertTrue(output.auxiliary["current_triangulation_valid"].all())
        self.assertTrue(output.auxiliary["temporal_previous_valid"].all())
        self.assertGreater(float(weight.max()), 0.0)
        self.assertLessEqual(float(weight.max()), 0.35 + 1e-6)
        expected = observed + weight[..., None] * (previous - observed)
        torch.testing.assert_close(
            output.auxiliary["initial_reference"], expected, atol=1e-6, rtol=0
        )
        self.assertTrue(
            output.auxiliary["current_reference_geometry_valid"].all()
        )

    def test_temporal_history_bridges_only_explicitly_valid_geometry(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "temporal_reference_mode": "fuse",
            },
        ).eval()
        inputs = self._inputs(batch=1)
        module._initial_3d_reference = lambda *args, **kwargs: (
            torch.full((1, 8, 3), -100.0),
            torch.full((1, 8), 2.0),
        )
        previous_reference = torch.tensor([0.0, 0.0, 1.0]).view(
            1, 1, 3
        ).expand(1, 8, 3).clone()
        previous_valid = torch.tensor(
            [[True, True, True, True, False, False, False, False]]
        )
        previous = TargetModuleOutput(
            current_tokens=torch.zeros(1, 8, 32),
            current_reference=previous_reference,
            current_uncertainty=torch.ones(1, 8, 3),
            current_visibility=torch.ones(1, 8),
            auxiliary={
                "current_reference_geometry_valid": previous_valid,
            },
        )

        output = module(*inputs, previous_target_state=previous)

        self.assertFalse(output.auxiliary["current_triangulation_valid"].any())
        torch.testing.assert_close(
            output.auxiliary["temporal_previous_valid"], previous_valid
        )
        torch.testing.assert_close(
            output.auxiliary["current_reference_geometry_valid"],
            previous_valid,
        )

    def test_synthetic_temporal_state_never_promotes_workspace_fallback(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "temporal_reference_mode": "fuse",
                "temporal_state_augmentation_prob": 1.0,
            },
        ).train()
        inputs = self._inputs(batch=1)
        module._initial_3d_reference = lambda *args, **kwargs: (
            torch.full((1, 8, 3), -100.0),
            torch.full((1, 8), 2.0),
        )

        output = module(*inputs, simulate_previous_state=True)

        self.assertFalse(output.auxiliary["current_triangulation_valid"].any())
        self.assertFalse(output.auxiliary["temporal_previous_valid"].any())
        self.assertFalse(
            output.auxiliary["current_reference_geometry_valid"].any()
        )

    def test_current_temporal_ablation_ignores_previous(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "temporal_reference_mode": "current",
            },
        ).eval()
        inputs = self._inputs(batch=1)
        observed = torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(1, 8, 3)
        module._initial_3d_reference = lambda *args, **kwargs: (
            observed.clone(),
            torch.full((1, 8), 2.0),
        )
        previous = observed + 0.05
        output = module(*inputs, previous_target_state=previous)
        torch.testing.assert_close(output.current_reference, observed)
        torch.testing.assert_close(
            output.auxiliary["temporal_previous_weight"],
            torch.zeros(1, 8),
        )

    def test_backward_and_losses(self):
        module = _module("target_3d")
        inputs = self._inputs(batch=1)
        inputs = (inputs[0].requires_grad_(),) + inputs[1:]
        output = module(*inputs)
        losses = TargetGeometryLoss()(output, target_masks=torch.rand(1, 2, 1, 20, 20))
        self.assertEqual(
            set(losses),
            {
                "attention_mask_alignment",
                "teacher_reference",
                "teacher_reference_set_matching",
                "semantic_reliability_calibration",
                "semantic_reliability_ranking",
                "teacher_projection_correspondence",
                "current_mask_projection",
                "future_mask_projection",
                "current_reference_to_mask",
                "future_reference_to_mask",
                "cross_view_consistency",
                "current_reference_frustum",
                "future_reference_frustum",
                "pseudo_depth_prior",
                "token_repulsion",
                "reference_regularization",
                "uncertainty_calibration",
            },
        )
        sum(losses.values()).backward()
        self.assertIsNotNone(inputs[0].grad)
        self.assertTrue(torch.isfinite(inputs[0].grad).all())

    def test_mask_teacher_triangulates_and_geometry_is_encoded(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 0,
                "samples_per_view": 2,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "attention_token_offset_scale": 0.0,
                "teacher_reference_enabled": True,
                "teacher_reference_method": "visual_hull",
                "teacher_depth_candidates": 96,
                "teacher_ray_seeds": 4,
                "teacher_forcing_start_step": 0,
                "teacher_forcing_end_step": 100,
                "teacher_forcing_start_ratio": 1.0,
                "teacher_forcing_end_ratio": 0.0,
                "geometry_embedding_enabled": True,
            },
        )
        features, text, intrinsic, transform, valid, size = self._inputs(
            batch=1
        )
        point = torch.tensor([[[0.0, 0.0, 1.0]]])
        pixels, _, _ = project_world_to_views(
            point, intrinsic, transform, size
        )
        masks = torch.zeros(1, 2, 1, 80, 100)
        for view in range(2):
            x = int(round(float(pixels[0, view, 0, 0])))
            y = int(round(float(pixels[0, view, 0, 1])))
            masks[0, view, 0, y - 1 : y + 2, x - 1 : x + 2] = 1.0

        output = module(
            features,
            text,
            intrinsic,
            transform,
            valid,
            size,
            target_masks=masks,
            target_mask_valid=valid,
            target_mask_confidence=torch.ones(1, 2),
            simulate_previous_state=True,
            training_step=0,
        )
        self.assertIn("teacher_reference", output.auxiliary)
        self.assertTrue(output.auxiliary["teacher_reference_valid"].all())
        torch.testing.assert_close(
            output.auxiliary["teacher_reference"],
            point.expand(1, 8, 3),
            atol=2e-2,
            rtol=0,
        )
        torch.testing.assert_close(
            output.auxiliary["current_triangulated_reference"],
            output.auxiliary["teacher_reference"],
        )
        self.assertGreater(
            float(output.auxiliary["geometry_embedding_norm"].mean()),
            0.0,
        )
        self.assertEqual(
            float(output.auxiliary["teacher_forcing_ratio"].mean()), 1.0
        )
        teacher_loss = TargetGeometryLoss()(output)["teacher_reference"]
        teacher_loss.backward()
        attention_gradient = sum(
            float(parameter.grad.abs().sum())
            for parameter in module.attention_head.parameters()
            if parameter.grad is not None
        )
        self.assertGreater(attention_gradient, 0.0)

    def test_visual_hull_multi_point_teacher_does_not_collapse(self):
        teacher, teacher_valid, _, _, _, _, _ = (
            self._build_visual_hull_teacher(multi_point_enabled=True)
        )

        self.assertTrue(bool(teacher_valid.all()))
        pairwise_distance = torch.pdist(teacher[0])


        self.assertGreater(float(pairwise_distance.min()), 0.02)
        self.assertGreater(float(pairwise_distance.max()), 0.10)

    def test_visual_hull_multi_point_teacher_has_token_aligned_mask_projections(self):
        (
            teacher,
            teacher_valid,
            teacher_2d,
            masks,
            intrinsic,
            transform,
            size,
        ) = self._build_visual_hull_teacher(multi_point_enabled=True)

        _, projected_grid, _ = project_world_to_views(
            teacher, intrinsic, transform, size
        )
        projected_2d = (projected_grid + 1.0) * 0.5
        torch.testing.assert_close(
            teacher_2d,
            projected_2d,
            atol=1e-6,
            rtol=0,
        )
        sampled_mask = torch.nn.functional.grid_sample(
            masks.reshape(2, 1, 80, 100),
            projected_grid.reshape(2, 4, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(1, 2, 4)
        supported = sampled_mask[:, :, teacher_valid[0]]
        self.assertTrue(bool((supported > 0.99).all()))

    def test_visual_hull_legacy_teacher_still_repeats_one_point(self):
        teacher, teacher_valid, teacher_2d, _, _, _, _ = (

            self._build_visual_hull_teacher(multi_point_enabled=None)
        )

        self.assertTrue(bool(teacher_valid.all()))
        torch.testing.assert_close(
            teacher[:, 1:],
            teacher[:, :1].expand(-1, 3, -1),
        )
        torch.testing.assert_close(
            teacher_2d[:, :, 1:],
            teacher_2d[:, :, :1].expand(-1, -1, 3, -1),
        )

    def test_multi_point_teacher_splits_centroid_and_final_set_supervision(self):
        teacher = torch.tensor(
            [[
                [-0.03, -0.02, 1.0],
                [-0.03, 0.02, 1.0],
                [0.03, -0.02, 1.0],
                [0.03, 0.02, 1.0],
            ]],
            dtype=torch.float32,
        )
        teacher_valid = torch.ones(1, 4, dtype=torch.bool)
        centroid = teacher.mean(dim=1, keepdim=True)
        raw_reference = centroid.expand(-1, 4, -1).clone().requires_grad_()
        final_reference = (teacher + torch.tensor([0.004, -0.003, 0.002])).clone()
        final_reference.requires_grad_()

        def make_output(
            value,
            labels,
            *,
            predicted_valid=None,
            label_valid=None,
        ):
            if predicted_valid is None:
                predicted_valid = torch.ones(1, 4, dtype=torch.bool)
            if label_valid is None:
                label_valid = teacher_valid
            return TargetModuleOutput(
                current_tokens=torch.zeros(1, 4, 8, requires_grad=True),
                current_reference=value,
                current_uncertainty=torch.ones(1, 4, 3),
                current_visibility=torch.ones(1, 4),
                auxiliary={
                    "predicted_triangulated_reference": raw_reference,
                    "teacher_reference": labels,
                    "teacher_reference_valid": label_valid,
                    "current_reference_geometry_valid": predicted_valid,
                    "projected_visible": torch.ones(
                        1, 2, 4, dtype=torch.bool
                    ),
                    "view_valid": torch.ones(1, 2, dtype=torch.bool),
                    "initial_reference": centroid.expand(-1, 4, -1),
                    "total_trust_radius_m": torch.tensor([0.015]),
                    "teacher_reference_set_matching_enabled": torch.ones(
                        1, dtype=torch.bool
                    ),
                },
            )

        loss_module = TargetGeometryLoss()
        aligned = loss_module(make_output(final_reference, teacher))


        torch.testing.assert_close(
            aligned["teacher_reference"],
            torch.zeros_like(aligned["teacher_reference"]),
            atol=1e-7,
            rtol=0,
        )
        permutation = torch.tensor([2, 0, 3, 1])
        permuted = loss_module(
            make_output(final_reference, teacher[:, permutation])
        )["teacher_reference_set_matching"]
        torch.testing.assert_close(
            aligned["teacher_reference_set_matching"],
            permuted,
            atol=1e-7,
            rtol=0,
        )
        diagnostics = loss_module.diagnostics(
            make_output(final_reference, teacher)
        )
        permuted_diagnostics = loss_module.diagnostics(
            make_output(final_reference, teacher[:, permutation])
        )
        torch.testing.assert_close(
            diagnostics["teacher_reference_error_m"],
            torch.zeros_like(diagnostics["teacher_reference_error_m"]),
            atol=1e-7,
            rtol=0,
        )
        for name in (
            "teacher_reference_set_chamfer_m",
            "teacher_reference_set_radius_mean_m",
            "teacher_reference_set_radius_max_m",
        ):
            torch.testing.assert_close(
                diagnostics[name],
                permuted_diagnostics[name],
                atol=1e-7,
                rtol=0,
            )
        torch.testing.assert_close(
            diagnostics["teacher_reference_set_within_trust_fraction"],
            torch.zeros_like(
                diagnostics["teacher_reference_set_within_trust_fraction"]
            ),
        )
        torch.testing.assert_close(
            diagnostics["teacher_reference_set_valid_fraction"],
            torch.ones_like(
                diagnostics["teacher_reference_set_valid_fraction"]
            ),
        )
        collapsed_reference = centroid.expand(-1, 4, -1).clone()
        collapsed_reference.requires_grad_()
        collapsed = loss_module(make_output(collapsed_reference, teacher))[
            "teacher_reference_set_matching"
        ]
        self.assertGreater(
            float(collapsed),
            float(aligned["teacher_reference_set_matching"]),
        )
        collapsed.backward()
        collapsed_gradient = collapsed_reference.grad.detach().clone()
        self.assertTrue(bool(torch.isfinite(collapsed_gradient).all()))
        self.assertTrue(
            bool((collapsed_gradient.norm(dim=-1) > 0).all()),
            msg=f"collapsed gradients={collapsed_gradient}",
        )

        permuted_collapsed_reference = centroid.expand(-1, 4, -1).clone()
        permuted_collapsed_reference.requires_grad_()
        permuted_collapsed = loss_module(
            make_output(
                permuted_collapsed_reference,
                teacher[:, permutation],
            )
        )["teacher_reference_set_matching"]
        permuted_collapsed.backward()
        torch.testing.assert_close(
            collapsed,
            permuted_collapsed,
            atol=1e-7,
            rtol=0,
        )
        torch.testing.assert_close(
            collapsed_gradient,
            permuted_collapsed_reference.grad,
            atol=1e-7,
            rtol=0,
        )

        mismatched_reference = centroid.expand(-1, 4, -1).clone()
        mismatched_reference.requires_grad_()
        mismatched_teacher = teacher.clone()
        mismatched_teacher[:, 2:] = float("nan")
        mismatch_loss = loss_module(
            make_output(
                mismatched_reference,
                mismatched_teacher,
                predicted_valid=torch.tensor(
                    [[True, True, True, False]]
                ),
                label_valid=torch.tensor(
                    [[True, True, False, False]]
                ),
            )
        )["teacher_reference_set_matching"]
        mismatch_loss.backward()
        self.assertTrue(bool(torch.isfinite(mismatch_loss)))
        self.assertTrue(
            bool(torch.isfinite(mismatched_reference.grad).all())
        )
        torch.testing.assert_close(
            mismatched_reference.grad[:, 3],
            torch.zeros_like(mismatched_reference.grad[:, 3]),
        )
        aligned["teacher_reference_set_matching"].backward()
        self.assertIsNotNone(final_reference.grad)
        self.assertTrue(bool(torch.isfinite(final_reference.grad).all()))
        self.assertGreater(float(final_reference.grad.abs().sum()), 0.0)

    def test_multi_point_teacher_forcing_uses_shared_centroid(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 4,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "attention_token_offset_scale": 0.0,
                "teacher_reference_enabled": True,
                "teacher_reference_method": "visual_hull",
                "teacher_visual_hull_multi_point_enabled": True,
                "teacher_forcing_start_step": 0,
                "teacher_forcing_end_step": 1,
                "teacher_forcing_start_ratio": 1.0,
                "teacher_forcing_end_ratio": 0.0,
            },
        )
        teacher = torch.tensor(
            [[
                [-0.03, -0.02, 1.0],
                [-0.03, 0.02, 1.0],
                [0.03, -0.02, 1.0],
                [0.03, 0.02, 1.0],
            ]]
        )
        teacher_valid = torch.ones(1, 4, dtype=torch.bool)
        teacher_2d = torch.full((1, 2, 4, 2), 0.5)

        def fixed_teacher(*args, **kwargs):
            del args, kwargs
            return teacher, teacher_valid, teacher_2d

        module._visual_hull_teacher_reference = fixed_teacher
        inputs = self._inputs(batch=1)
        output = module(
            *inputs,
            target_masks=torch.ones(1, 2, 1, 20, 20),
            target_mask_valid=torch.ones(1, 2, dtype=torch.bool),
            target_mask_confidence=torch.ones(1, 2),
            simulate_previous_state=True,
            training_step=0,
        )
        expected = teacher.mean(dim=1, keepdim=True).expand_as(teacher)
        torch.testing.assert_close(
            output.auxiliary["current_triangulated_reference"],
            expected,
        )
        self.assertIn(
            "teacher_reference_set_matching_enabled",
            output.auxiliary,
        )

    def test_multi_point_projection_supervises_only_shared_centroid(self):
        teacher = torch.tensor(
            [[
                [[0.20, 0.45], [0.40, 0.55]],
                [[0.60, 0.45], [0.80, 0.55]],
            ]]
        )
        teacher_valid = torch.ones(1, 2, dtype=torch.bool)
        center = teacher.mean(dim=2, keepdim=True)

        def make_output(predicted, labels):
            height = width = 16
            y = torch.linspace(0.0, 1.0, height)
            x = torch.linspace(0.0, 1.0, width)
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            pixels = torch.stack((xx, yy), dim=-1)
            predicted_center = predicted.mean(dim=2)
            distance = (
                pixels.view(1, 1, height, width, 2)
                - predicted_center[:, :, None, None]
            ).square().sum(dim=-1)
            probabilities = torch.exp(-distance / 0.01)
            probabilities = probabilities / probabilities.sum(
                dim=(-2, -1), keepdim=True
            )
            return TargetModuleOutput(
                current_tokens=torch.zeros(1, 2, 4, requires_grad=True),
                current_reference=torch.zeros(1, 2, 3),
                current_uncertainty=torch.ones(1, 2, 3),
                current_visibility=torch.ones(1, 2),
                auxiliary={
                    "predicted_reference_2d": predicted,
                    "teacher_reference_2d": labels,
                    "teacher_reference_valid": teacher_valid,
                    "teacher_reference_set_matching_enabled": torch.ones(
                        1, dtype=torch.bool
                    ),
                    "attention_probabilities": probabilities,
                    "view_valid": torch.ones(1, 2, dtype=torch.bool),
                },
            )

        predicted = center.expand_as(teacher).clone()
        loss_module = TargetGeometryLoss()
        aligned = loss_module(make_output(predicted, teacher))[
            "teacher_projection_correspondence"
        ]
        permuted = loss_module(
            make_output(predicted, teacher[:, :, torch.tensor([1, 0])])
        )["teacher_projection_correspondence"]
        torch.testing.assert_close(aligned, permuted, atol=1e-7, rtol=0)
        shifted = loss_module(make_output(predicted + 0.15, teacher))[
            "teacher_projection_correspondence"
        ]
        self.assertLess(float(aligned), float(shifted))

    def test_v2_action_gradient_cannot_move_geometry(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 1,
                "samples_per_view": 2,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "rebuild_action_tokens": True,
                "detach_action_geometry": True,
                "action_geometry_embedding_enabled": True,
                "relative_geometry_enabled": True,
                "require_agent_position": True,
            },
        )
        inputs = self._inputs(batch=1)
        output = module(
            *inputs,
            agent_position_world=torch.tensor([[-0.1, 0.0, 0.5]]),
        )
        output.current_tokens.square().mean().backward()

        self.assertIsNotNone(module.action_visual_projection.weight.grad)
        self.assertGreater(
            float(module.action_visual_projection.weight.grad.abs().sum()), 0.0
        )
        self.assertIsNotNone(module.action_token_embedding.grad)


        self.assertIsNone(module.token_embedding.grad)
        self.assertTrue(
            all(parameter.grad is None for parameter in module.attention_head.parameters())
        )
        self.assertIsNone(module.layers[0].reference_delta.weight.grad)

    def test_bimanual_relative_geometry_uses_two_metric_anchors(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "rebuild_action_tokens": True,
                "action_geometry_embedding_enabled": True,
                "relative_geometry_enabled": True,
                "require_agent_position": True,
                "num_agent_anchors": 2,
            },
        ).eval()
        inputs = self._inputs(views=3, batch=1)
        anchors = torch.tensor(
            [[[-0.25, -0.20, 0.90], [0.25, -0.20, 0.90]]]
        )
        first = module(
            *inputs,
            agent_position_world=anchors,
            agent_position_valid=torch.tensor([[True, True]]),
        )
        moved = anchors.clone()
        moved[:, 1, 0] += 0.20
        second = module(
            *inputs,
            agent_position_world=moved,
            agent_position_valid=torch.tensor([[True, True]]),
        )
        self.assertEqual(
            module.action_geometry_encoder[0].in_features,
            23,
        )
        self.assertEqual(
            tuple(first.auxiliary["agent_position_world"].shape),
            (1, 2, 3),
        )
        self.assertFalse(
            torch.allclose(first.current_tokens, second.current_tokens)
        )

    def test_semantic_teacher_scores_mask_supported_metric_accuracy(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 2,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "semantic_reliability_enabled": True,
                "semantic_reliability_target_sigma": 0.025,
            },
        )
        masks = torch.ones(1, 2, 1, 16, 16)
        teacher = torch.zeros(1, 2, 3)
        routed_grid = torch.zeros(1, 2, 2, 2)
        routed_visible = torch.ones(1, 2, 2, dtype=torch.bool)
        valid = torch.ones(1, 2, dtype=torch.bool)
        near, near_valid = module._semantic_teacher_target(
            routed_reference=teacher + 0.005,
            routed_reference_grid=routed_grid,
            routed_reference_visible=routed_visible,
            teacher_reference=teacher,
            teacher_reference_valid=torch.ones(1, 2, dtype=torch.bool),
            target_masks=masks,
            target_mask_valid=valid,
            target_mask_confidence=torch.ones(1, 2),
            view_valid=valid,
        )
        far, far_valid = module._semantic_teacher_target(
            routed_reference=teacher + 0.10,
            routed_reference_grid=routed_grid,
            routed_reference_visible=routed_visible,
            teacher_reference=teacher,
            teacher_reference_valid=torch.ones(1, 2, dtype=torch.bool),
            target_masks=masks,
            target_mask_valid=valid,
            target_mask_confidence=torch.ones(1, 2),
            view_valid=valid,
        )
        self.assertTrue(bool(near_valid.all() and far_valid.all()))
        self.assertGreater(float(near), float(far))
        self.assertGreater(float(near), 0.8)
        self.assertLess(float(far), 1e-4)

        invisible, invisible_valid = module._semantic_teacher_target(
            routed_reference=teacher,
            routed_reference_grid=routed_grid,
            routed_reference_visible=torch.zeros_like(routed_visible),
            teacher_reference=teacher,
            teacher_reference_valid=torch.ones(1, 2, dtype=torch.bool),
            target_masks=masks,
            target_mask_valid=valid,
            target_mask_confidence=torch.ones(1, 2),
            view_valid=valid,
        )
        self.assertTrue(bool(invisible_valid.all()))
        torch.testing.assert_close(invisible, torch.zeros_like(invisible))

    def test_semantic_teacher_multi_point_target_is_set_invariant(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 2,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "teacher_reference_method": "visual_hull",
                "teacher_visual_hull_multi_point_enabled": True,
                "semantic_reliability_enabled": True,
                "semantic_reliability_target_sigma": 0.025,
            },
        )
        teacher = torch.tensor(
            [[[-0.02, 0.0, 1.0], [0.02, 0.0, 1.0]]]
        )
        routed = teacher[:, torch.tensor([1, 0])]
        masks = torch.ones(1, 2, 1, 16, 16)
        routed_grid = torch.zeros(1, 2, 2, 2)
        routed_visible = torch.ones(1, 2, 2, dtype=torch.bool)
        valid = torch.ones(1, 2, dtype=torch.bool)

        def score(labels):
            return module._semantic_teacher_target(
                routed_reference=routed,
                routed_reference_grid=routed_grid,
                routed_reference_visible=routed_visible,
                teacher_reference=labels,
                teacher_reference_valid=torch.ones(1, 2, dtype=torch.bool),
                target_masks=masks,
                target_mask_valid=valid,
                target_mask_confidence=torch.ones(1, 2),
                view_valid=valid,
            )

        ordered, ordered_valid = score(teacher)
        permuted, permuted_valid = score(teacher[:, torch.tensor([1, 0])])
        self.assertTrue(bool(ordered_valid.all() and permuted_valid.all()))
        torch.testing.assert_close(ordered, permuted, atol=1e-7, rtol=0)
        self.assertGreater(float(ordered), 0.99)

        collapsed, collapsed_valid = module._semantic_teacher_target(
            routed_reference=torch.tensor(
                [[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]
            ),
            routed_reference_grid=routed_grid,
            routed_reference_visible=routed_visible,
            teacher_reference=teacher,
            teacher_reference_valid=torch.ones(1, 2, dtype=torch.bool),
            target_masks=masks,
            target_mask_valid=valid,
            target_mask_confidence=torch.ones(1, 2),
            view_valid=valid,
        )
        self.assertTrue(bool(collapsed_valid.all()))
        self.assertLess(float(collapsed), float(ordered))

    def test_semantic_teacher_masks_nonfinite_invalid_tokens(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 2,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "semantic_reliability_enabled": True,
            },
        )
        teacher = torch.zeros(1, 2, 3)
        teacher[:, 1] = float("nan")
        target, valid = module._semantic_teacher_target(
            routed_reference=torch.zeros(1, 2, 3),
            routed_reference_grid=torch.zeros(1, 2, 2, 2),
            routed_reference_visible=torch.ones(
                1, 2, 2, dtype=torch.bool
            ),
            teacher_reference=teacher,
            teacher_reference_valid=torch.tensor([[True, False]]),
            target_masks=torch.ones(1, 2, 1, 16, 16),
            target_mask_valid=torch.ones(1, 2, dtype=torch.bool),
            target_mask_confidence=torch.ones(1, 2),
            view_valid=torch.ones(1, 2, dtype=torch.bool),
        )

        self.assertTrue(bool(torch.isfinite(target).all()))
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(target, torch.ones_like(target))

    def test_semantic_teacher_evaluates_final_routed_reference(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 2,
                "token_dim": 32,
                "num_refine_layers": 1,
                "samples_per_view": 2,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "semantic_reliability_enabled": True,
            },
        ).eval()
        captured = {}

        def capture_teacher(**kwargs):
            captured.update(kwargs)
            return None, None

        module._semantic_teacher_target = capture_teacher
        output = module(*self._inputs(batch=1))

        torch.testing.assert_close(
            captured["routed_reference"], output.current_reference
        )
        torch.testing.assert_close(
            captured["routed_reference_grid"],
            output.auxiliary["projected_grid"],
        )
        torch.testing.assert_close(
            captured["routed_reference_visible"],
            output.auxiliary["projected_visible"],
        )

    def test_v2_semantic_reliability_features_are_finite_and_differentiable(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 2,
                "token_dim": 32,
                "num_refine_layers": 1,
                "samples_per_view": 2,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "semantic_reliability_enabled": True,
                "semantic_reliability_feature_version": "v2",
                "semantic_reliability_detach_features": False,
            },
        )
        inputs = self._inputs(batch=2)
        features = inputs[0].requires_grad_()
        output = module(features, *inputs[1:])
        score = output.auxiliary["semantic_reliability_score"]

        self.assertEqual(module.semantic_reliability_head[0].normalized_shape, (46,))
        self.assertTrue(bool(torch.isfinite(score).all()))
        score.sum().backward()
        self.assertIsNotNone(features.grad)
        self.assertGreater(float(features.grad.abs().sum()), 0.0)

    def test_v2_semantic_reliability_identical_descriptors_have_finite_gradients(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 2,
                "token_dim": 32,
                "num_refine_layers": 1,
                "samples_per_view": 2,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "semantic_reliability_enabled": True,
                "semantic_reliability_feature_version": "v2",
                "semantic_reliability_detach_features": False,
            },
        )
        inputs = self._inputs(batch=2)


        features = torch.zeros_like(inputs[0], requires_grad=True)
        output = module(features, *inputs[1:])

        output.auxiliary["semantic_reliability_score"].sum().backward()

        self.assertIsNotNone(features.grad)
        self.assertTrue(bool(torch.isfinite(features.grad).all()))
        for parameter in module.semantic_reliability_head.parameters():
            if parameter.grad is not None:
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))

    def test_semantic_reliability_fp32_head_rejects_nonfinite_rows(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 2,
                "token_dim": 32,
                "num_refine_layers": 0,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "semantic_reliability_enabled": True,
                "semantic_reliability_feature_version": "v2",
            },
        ).to(dtype=torch.bfloat16)
        features = torch.zeros(2, 46, dtype=torch.bfloat16)
        features[1, 0] = float("nan")
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            score, valid = module._semantic_reliability_forward_float32(
                features
            )

        self.assertEqual(score.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(score).all()))
        self.assertTrue(bool(valid[0]))
        self.assertFalse(bool(valid[1]))
        self.assertEqual(float(score[1]), 0.0)
        score[0].sum().backward()
        gradient = module.semantic_reliability_head[1].weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(bool(torch.isfinite(gradient.float()).all()))

    def test_semantic_reliability_loss_ignores_nonfinite_invalid_rows(self):
        score = torch.tensor([[0.8], [float("nan")]], requires_grad=True)
        output = TargetModuleOutput(
            current_tokens=torch.zeros(2, 1, 4, requires_grad=True),
            current_reference=torch.zeros(2, 1, 3),
            current_uncertainty=torch.ones(2, 1, 3),
            current_visibility=torch.ones(2, 1),
            auxiliary={
                "semantic_reliability_score": score,
                "semantic_reliability_target": torch.tensor(
                    [[0.9], [float("nan")]]
                ),
                "semantic_reliability_target_valid": torch.tensor(
                    [[True], [False]]
                ),
            },
        )
        loss = TargetGeometryLoss()(output)[
            "semantic_reliability_calibration"
        ]

        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(score.grad).all()))
        self.assertEqual(float(score.grad[1]), 0.0)

    def test_semantic_reliability_ranking_rejects_mean_collapse(self):
        targets = torch.tensor([[0.10], [0.50], [0.90]])
        valid = torch.ones(3, 1, dtype=torch.bool)

        def make_output(scores):
            return TargetModuleOutput(
                current_tokens=torch.zeros(3, 1, 4, requires_grad=True),
                current_reference=torch.zeros(3, 1, 3),
                current_uncertainty=torch.ones(3, 1, 3),
                current_visibility=torch.ones(3, 1),
                auxiliary={
                    "semantic_reliability_score": scores,
                    "semantic_reliability_target": targets,
                    "semantic_reliability_target_valid": valid,
                },
            )

        loss_module = TargetGeometryLoss(
            semantic_reliability_ranking_margin=0.15,
            semantic_reliability_ranking_min_delta=0.25,
        )
        ordered = loss_module(
            make_output(torch.tensor([[0.10], [0.50], [0.90]]))
        )["semantic_reliability_ranking"]
        collapsed = loss_module(
            make_output(torch.full((3, 1), 0.50))
        )["semantic_reliability_ranking"]

        self.assertEqual(float(ordered), 0.0)
        self.assertGreater(float(collapsed), 0.0)

    def test_teacher_projection_supervises_shared_correspondence(self):
        teacher = torch.tensor(
            [[[[0.25, 0.50]], [[0.75, 0.50]]]], dtype=torch.float32
        )

        def make_output(predicted):
            height = width = 16
            y = torch.linspace(0.0, 1.0, height)
            x = torch.linspace(0.0, 1.0, width)
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            pixels = torch.stack((xx, yy), dim=-1)
            distance = (
                pixels.view(1, 1, height, width, 2)
                - predicted[:, :, 0, None, None]
            ).square().sum(dim=-1)
            probabilities = torch.exp(-distance / 0.01)
            probabilities = probabilities / probabilities.sum(
                dim=(-2, -1), keepdim=True
            )
            return TargetModuleOutput(
                current_tokens=torch.zeros(1, 1, 4, requires_grad=True),
                current_reference=torch.zeros(1, 1, 3),
                current_uncertainty=torch.ones(1, 1, 3),
                current_visibility=torch.ones(1, 1),
                auxiliary={
                    "predicted_reference_2d": predicted,
                    "teacher_reference_2d": teacher,
                    "teacher_reference_valid": torch.ones(
                        1, 1, dtype=torch.bool
                    ),
                    "attention_probabilities": probabilities,
                    "view_valid": torch.ones(1, 2, dtype=torch.bool),
                },
            )

        loss_module = TargetGeometryLoss()
        aligned = loss_module(make_output(teacher.clone()))[
            "teacher_projection_correspondence"
        ]
        shifted_prediction = (teacher + torch.tensor([0.2, 0.0])).clamp(0, 1)
        shifted = loss_module(make_output(shifted_prediction))[
            "teacher_projection_correspondence"
        ]
        self.assertLess(float(aligned), float(shifted))

    def test_teacher_forcing_curriculum_releases_mask_reference(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 0,
                "samples_per_view": 2,
                "predict_future_tokens": False,
                "mask_projection_aux": False,
                "teacher_reference_enabled": True,
                "teacher_forcing_start_step": 10,
                "teacher_forcing_end_step": 30,
                "teacher_forcing_start_ratio": 1.0,
                "teacher_forcing_end_ratio": 0.0,
            },
        )
        self.assertEqual(module._teacher_forcing_ratio(0), 1.0)
        self.assertEqual(module._teacher_forcing_ratio(10), 1.0)
        self.assertAlmostEqual(module._teacher_forcing_ratio(20), 0.5)
        self.assertEqual(module._teacher_forcing_ratio(30), 0.0)
        self.assertEqual(module._teacher_forcing_ratio(100), 0.0)

    def test_attention_alignment_prefers_target_foreground(self):
        logits = torch.full((1, 1, 4, 4), -4.0)
        target = torch.zeros(1, 1, 1, 4, 4)
        target[..., 1:3, 1:3] = 1.0

        def output_for(value):
            probability = value.flatten(2).softmax(dim=-1).view_as(value)
            return TargetModuleOutput(
                current_tokens=torch.zeros(1, 1, 2, requires_grad=True),
                current_reference=torch.zeros(1, 1, 3),
                current_uncertainty=torch.zeros(1, 1, 3),
                current_visibility=torch.ones(1, 1),
                future_tokens=None,
                future_reference=None,
                projected_masks=None,
                auxiliary={
                    "attention_logits": value,
                    "attention_probabilities": probability,
                    "view_valid": torch.ones(1, 1, dtype=torch.bool),
                },
            )

        aligned = logits.clone()
        aligned[..., 1:3, 1:3] = 4.0
        inverted = -aligned
        loss = TargetGeometryLoss()
        aligned_loss = loss(
            output_for(aligned), target_masks=target
        )["attention_mask_alignment"]
        inverted_loss = loss(
            output_for(inverted), target_masks=target
        )["attention_mask_alignment"]
        self.assertLess(float(aligned_loss), float(inverted_loss))

    def test_reference_to_mask_distance_has_inward_gradient(self):
        grid = torch.tensor(
            [[[[0.8, 0.0]], [[0.8, 0.0]]]],
            requires_grad=True,
        )
        masks = torch.zeros(1, 2, 1, 32, 32)
        masks[:, :, :, 12:20, 12:20] = 1.0
        output = TargetModuleOutput(
            current_tokens=torch.zeros(1, 1, 32),
            current_reference=torch.zeros(1, 1, 3),
            current_uncertainty=torch.ones(1, 1, 3),
            current_visibility=torch.ones(1, 1),
            auxiliary={
                "projected_grid": grid,
                "view_valid": torch.ones(1, 2, dtype=torch.bool),
            },
        )
        loss = TargetGeometryLoss()(
            output,
            target_masks=masks,
            target_mask_valid=torch.ones(1, 2, dtype=torch.bool),
        )["current_reference_to_mask"]
        loss.backward()
        self.assertGreater(float(loss), 0.0)


        self.assertGreater(float(grid.grad[..., 0].mean()), 0.0)

    def test_refinement_samples_the_returned_reference(self):
        inputs = self._inputs(batch=1)
        for mode in ("target_2d", "target_3d"):
            module = _module(mode).eval()
            for layer in module.layers:
                torch.nn.init.zeros_(layer.reference_delta.weight)
                torch.nn.init.constant_(layer.reference_delta.bias, 0.5)
            kwargs = {
                "view_valid": inputs[4],
                "camera_image_size": inputs[5],
            }
            if mode == "target_3d":
                kwargs.update(
                    camera_intrinsics_cv=inputs[2],
                    world_to_camera_cv=inputs[3],
                )
            output = module(inputs[0], inputs[1], **kwargs)
            torch.testing.assert_close(
                output.auxiliary["sampled_grid"],
                output.auxiliary["projected_grid"],
            )
            torch.testing.assert_close(
                output.auxiliary["sampled_view_visible"],
                output.auxiliary["projected_visible"],
            )

    def test_frustum_loss_pulls_outside_references_inward(self):
        current_grid = torch.tensor(
            [[[[2.0, 0.0]], [[2.0, 0.0]]]],
            requires_grad=True,
        )
        future_grid = torch.tensor(
            [[[[-2.0, 0.0]], [[-2.0, 0.0]]]],
            requires_grad=True,
        )
        output = TargetModuleOutput(
            current_tokens=torch.zeros(1, 1, 32),
            current_reference=torch.zeros(1, 1, 3),
            current_uncertainty=torch.ones(1, 1, 3),
            current_visibility=torch.zeros(1, 1),
            future_tokens=torch.zeros(1, 1, 32),
            future_reference=torch.zeros(1, 1, 3),
            auxiliary={
                "projected_grid": current_grid,
                "projected_depth": torch.ones(1, 2, 1),
                "future_projected_grid": future_grid,
                "future_projected_depth": torch.ones(1, 2, 1),
                "view_valid": torch.ones(1, 2, dtype=torch.bool),
            },
        )
        valid = torch.ones(1, 2, dtype=torch.bool)
        losses = TargetGeometryLoss()(
            output,
            target_mask_valid=valid,
            future_mask_valid=valid,
        )
        total = (
            losses["current_reference_frustum"]
            + losses["future_reference_frustum"]
        )
        total.backward()
        self.assertGreater(float(total), 0.0)
        self.assertGreater(float(current_grid.grad[..., 0].mean()), 0.0)
        self.assertLess(float(future_grid.grad[..., 0].mean()), 0.0)

    def test_geometry_diagnostics_report_visibility_fractions(self):
        final_visible = torch.tensor(
            [[[True, True, False, True], [True, False, False, True]]]
        )
        sampled_visible = torch.ones(1, 2, 4, dtype=torch.bool)
        output = TargetModuleOutput(
            current_tokens=torch.zeros(1, 4, 32),
            current_reference=torch.zeros(1, 4, 3),
            current_uncertainty=torch.ones(1, 4, 3),
            current_visibility=final_visible.float().mean(dim=1),
            auxiliary={
                "projected_grid": torch.zeros(1, 2, 4, 2),
                "projected_visible": final_visible,
                "sampled_view_visible": sampled_visible,
                "view_valid": torch.ones(1, 2, dtype=torch.bool),
                "reference_delta": torch.zeros(1, 2, 4, 3),
                "triangulation_fallback": torch.zeros(
                    1,
                    4,
                    dtype=torch.bool,
                ),
            },
        )
        metrics = TargetGeometryLoss().diagnostics(output)
        torch.testing.assert_close(
            metrics["final_any_view_fraction"],
            torch.tensor(0.75),
        )
        torch.testing.assert_close(
            metrics["final_zero_view_fraction"],
            torch.tensor(0.25),
        )
        torch.testing.assert_close(
            metrics["final_multi_view_fraction"],
            torch.tensor(0.5),
        )
        torch.testing.assert_close(
            metrics["sampled_multi_view_fraction"],
            torch.tensor(1.0),
        )

    def test_geometry_diagnostics_report_valid_reference_spread(self):
        final_visible = torch.tensor(
            [[[True, True, True, False], [True, True, False, False]]]
        )
        reference = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.05, 0.0, 0.0], [9.0, 0.0, 0.0]]]
        )
        output = TargetModuleOutput(
            current_tokens=torch.zeros(1, 4, 32),
            current_reference=reference,
            current_uncertainty=torch.ones(1, 4, 3),
            current_visibility=final_visible.float().mean(dim=1),
            auxiliary={
                "projected_grid": torch.zeros(1, 2, 4, 2),
                "projected_visible": final_visible,
                "view_valid": torch.ones(1, 2, dtype=torch.bool),
            },
        )

        metrics = TargetGeometryLoss().diagnostics(output)

        torch.testing.assert_close(
            metrics["reference_pair_distance_mean_m"], torch.tensor(1.0 / 30.0)
        )
        torch.testing.assert_close(
            metrics["reference_pair_distance_min_m"], torch.tensor(0.02)
        )
        torch.testing.assert_close(
            metrics["reference_pair_distance_max_m"], torch.tensor(0.05)
        )
        torch.testing.assert_close(
            metrics["reference_pair_below_5mm_fraction"], torch.tensor(0.0)
        )
        torch.testing.assert_close(
            metrics["reference_pair_below_1cm_fraction"], torch.tensor(0.0)
        )

    def test_geometry_diagnostics_exclude_visible_workspace_fallbacks(self):
        reference = torch.tensor(
            [[
                [0.0, 0.0, 1.0],
                [0.02, 0.0, 1.0],
                [0.60, 0.0, 1.0],
                [0.80, 0.0, 1.0],
            ]]
        )
        output = TargetModuleOutput(
            current_tokens=torch.zeros(1, 4, 32),
            current_reference=reference,
            current_uncertainty=torch.ones(1, 4, 3),
            current_visibility=torch.ones(1, 4),
            auxiliary={
                "projected_grid": torch.zeros(1, 2, 4, 2),


                "projected_visible": torch.ones(
                    1, 2, 4, dtype=torch.bool
                ),
                "view_valid": torch.ones(1, 2, dtype=torch.bool),
                "current_reference_geometry_valid": torch.tensor(
                    [[True, True, False, False]]
                ),
            },
        )
        metrics = TargetGeometryLoss().diagnostics(output)
        torch.testing.assert_close(
            metrics["reference_pair_distance_mean_m"],
            torch.tensor(0.02),
        )
        torch.testing.assert_close(
            metrics["reference_pair_distance_min_m"],
            torch.tensor(0.02),
        )
        torch.testing.assert_close(
            metrics["reference_pair_distance_max_m"],
            torch.tensor(0.02),
        )

    def test_shared_visual_projection_preserves_outputs_and_gradients(self):
        module = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 1,
                "samples_per_view": 4,
                "predict_future_tokens": True,
                "mask_projection_aux": True,
                "mask_projection_size": (8, 10),
                "share_visual_projection": True,
            },
        )
        original_keys = set(module.state_dict())
        inputs = self._inputs(batch=1)
        output = module(*inputs)
        loss = output.current_tokens.square().mean()
        loss.backward()

        self.assertEqual(tuple(output.current_tokens.shape), (1, 8, 32))
        self.assertIsNotNone(module.input_projection.weight.grad)
        self.assertTrue(torch.isfinite(module.input_projection.weight.grad).all())
        self.assertIsNone(module.attention_head.visual.weight.grad)

        module.share_visual_projection = False
        self.assertEqual(original_keys, set(module.state_dict()))

    def test_runtime_skips_preserve_checkpoint_structure(self):
        regular = _module("target_3d")
        efficient = TargetGeometryModule(
            16,
            12,
            {
                "mode": "target_3d",
                "num_tokens": 8,
                "token_dim": 32,
                "num_refine_layers": 2,
                "runtime_refine_layers": 0,
                "samples_per_view": 4,
                "predict_future_tokens": True,
                "runtime_predict_future_tokens": False,
                "mask_projection_aux": True,
                "mask_projection_size": (8, 10),
            },
        )
        self.assertEqual(set(regular.state_dict()), set(efficient.state_dict()))
        efficient.load_state_dict(regular.state_dict(), strict=True)
        output = efficient(*self._inputs(batch=1))
        self.assertIsNone(output.future_tokens)
        self.assertEqual(output.auxiliary["reference_delta"].shape[1], 0)

    def test_cross_view_loss_is_zero_for_single_valid_view(self):
        module = _module("target_3d")
        inputs = list(self._inputs(batch=1))
        inputs[4] = torch.tensor([[True, False]])
        output = module(*inputs)
        loss = TargetGeometryLoss()(output)["cross_view_consistency"]
        torch.testing.assert_close(loss, torch.zeros_like(loss))

    def test_cross_view_loss_is_invariant_to_feature_scale(self):
        module = _module("target_3d")
        output = module(*self._inputs(batch=1))
        loss_module = TargetGeometryLoss()
        first = loss_module(output)["cross_view_consistency"]
        output.auxiliary["sampled_view_features"] *= 100.0
        second = loss_module(output)["cross_view_consistency"]
        torch.testing.assert_close(first, second, atol=5e-5, rtol=2e-4)

    def test_cross_view_loss_ignores_background_references(self):
        features = torch.tensor(
            [[[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]]]
        )
        grid = torch.tensor([[[[0.9, 0.9]], [[0.9, 0.9]]]])
        output = TargetModuleOutput(
            current_tokens=torch.zeros(1, 1, 4),
            current_reference=torch.zeros(1, 1, 3),
            current_uncertainty=torch.ones(1, 1, 3),
            current_visibility=torch.ones(1, 1),
            auxiliary={
                "sampled_view_features": features,
                "sampled_view_visible": torch.ones(
                    1, 2, 1, dtype=torch.bool
                ),
                "sampled_grid": grid,
                "view_valid": torch.ones(1, 2, dtype=torch.bool),
            },
        )
        masks = torch.zeros(1, 2, 1, 32, 32)
        masks[:, :, :, 14:18, 14:18] = 1.0
        loss_module = TargetGeometryLoss(cross_view_mask_radius=0.2)
        background = loss_module(
            output,
            target_masks=masks,
            target_mask_valid=torch.ones(1, 2, dtype=torch.bool),
        )["cross_view_consistency"]
        output.auxiliary["sampled_grid"] = torch.zeros_like(grid)
        target = loss_module(
            output,
            target_masks=masks,
            target_mask_valid=torch.ones(1, 2, dtype=torch.bool),
        )["cross_view_consistency"]
        torch.testing.assert_close(background, torch.zeros_like(background))
        self.assertGreater(float(target), 0.0)

    def test_negative_depth_oriented_relative_score_is_valid_supervision(self):
        module = _module("target_3d")
        output = module(*self._inputs(batch=1))
        relative_score = -torch.linspace(
            0.25, 4.0, steps=2 * 20 * 20
        ).reshape(1, 2, 20, 20)
        loss_module = TargetGeometryLoss()
        valid = torch.ones(1, 2, dtype=torch.bool)
        loss = loss_module(
            output,
            pseudo_depth=relative_score,
            pseudo_depth_valid=valid,
        )["pseudo_depth_prior"]
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)
        independently_rescaled = relative_score.clone()
        independently_rescaled[:, 0] = independently_rescaled[:, 0] * 2.5 + 7.0
        independently_rescaled[:, 1] = independently_rescaled[:, 1] * 0.4 - 3.0
        rescaled_loss = loss_module(
            output,
            pseudo_depth=independently_rescaled,
            pseudo_depth_valid=valid,
        )["pseudo_depth_prior"]
        torch.testing.assert_close(loss, rescaled_loss, atol=2e-4, rtol=2e-4)

    def test_constant_predicted_depth_has_finite_backward(self):
        num_tokens = 8
        reference = torch.zeros(1, num_tokens, 3, requires_grad=True)
        reference.data[..., 2] = 1.0
        output = TargetModuleOutput(
            current_tokens=torch.zeros(1, num_tokens, 32),
            current_reference=reference,
            current_uncertainty=torch.ones(1, num_tokens, 3),
            current_visibility=torch.ones(1, num_tokens),
            auxiliary={
                "world_to_camera_cv": torch.eye(4).view(1, 1, 4, 4),
                "projected_grid": torch.zeros(1, 1, num_tokens, 2),
                "projected_visible": torch.ones(
                    1, 1, num_tokens, dtype=torch.bool
                ),
            },
        )
        pseudo_depth = torch.linspace(
            -2.0, -0.5, steps=16
        ).reshape(1, 1, 1, 4, 4)
        loss = TargetGeometryLoss()(
            output,
            pseudo_depth=pseudo_depth,
            pseudo_depth_valid=torch.ones(1, 1, dtype=torch.bool),
        )["pseudo_depth_prior"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(reference.grad)
        self.assertTrue(torch.isfinite(reference.grad).all())

    def test_zero_refine_layer_coarse_ablations_still_sample_visual_features(self):
        inputs = self._inputs(batch=1)
        for mode in ("target_2d", "target_3d"):
            module = TargetGeometryModule(
                16,
                12,
                {
                    "mode": mode,
                    "num_tokens": 8,
                    "token_dim": 32,
                    "num_refine_layers": 0,
                    "samples_per_view": 4,
                    "predict_future_tokens": False,
                    "mask_projection_aux": False,
                },
            ).eval()
            kwargs = {
                "view_valid": inputs[4],
                "camera_image_size": inputs[5],
            }
            if mode == "target_3d":
                kwargs.update(
                    camera_intrinsics_cv=inputs[2],
                    world_to_camera_cv=inputs[3],
                )
            first = module(inputs[0], inputs[1], **kwargs)
            second = module(inputs[0] + 1.0, inputs[1], **kwargs)
            if mode == "target_2d":
                self.assertGreater(int((first.current_visibility > 0).sum()), 0)
            self.assertFalse(torch.allclose(first.current_tokens, second.current_tokens))

    def test_repulsion_penalizes_collapsed_references(self):
        loss_module = TargetGeometryLoss(repulsion_distance=0.1)
        tokens = torch.randn(1, 8, 32)
        collapsed = TargetModuleOutput(
            tokens, torch.zeros(1, 8, 3), torch.ones(1, 8, 3), torch.ones(1, 8)
        )
        spread = TargetModuleOutput(
            tokens,
            torch.arange(8.0).view(1, 8, 1).expand(-1, -1, 3),
            torch.ones(1, 8, 3),
            torch.ones(1, 8),
        )
        self.assertGreater(
            float(loss_module(collapsed)["token_repulsion"]),
            float(loss_module(spread)["token_repulsion"]),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA bf16 grid_sample is required")
    def test_bfloat16_cuda(self):
        module = _module("target_3d").cuda().to(torch.bfloat16)
        inputs = self._inputs(batch=1)
        features = inputs[0].cuda().to(torch.bfloat16)
        text = inputs[1].cuda().to(torch.bfloat16)
        output = module(
            features,
            text,
            inputs[2].cuda(),
            inputs[3].cuda(),
            inputs[4].cuda(),
            inputs[5].cuda(),
        )
        self.assertEqual(output.current_tokens.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output.current_tokens).all())


class FuturePredictorTest(unittest.TestCase):
    def test_depends_only_on_current_inputs(self):
        predictor = Future3DTokenPredictor(32, 12)
        tokens = torch.randn(2, 8, 32)
        references = torch.randn(2, 8, 3)
        text = torch.randn(2, 12)
        first = predictor(tokens, references, text)
        second = predictor(tokens, references, text)
        torch.testing.assert_close(first[0], second[0])
        torch.testing.assert_close(first[1], second[1])


if __name__ == "__main__":
    unittest.main()
