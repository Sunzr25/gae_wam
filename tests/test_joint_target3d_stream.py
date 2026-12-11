import torch

from gae_wam.models.backbones.joint_target3d_stream import JointTarget3DStream


def _stream(max_views=3, *, global_masked_mean=False):
    return JointTarget3DStream(
        token_dim=32,
        text_dim=12,
        num_tokens=4,
        max_views=max_views,
        num_layers=1,
        num_heads=4,
        workspace_center=(0.0, 0.0, 0.5),
        workspace_scale=(0.5, 0.5, 0.5),
        global_masked_mean_enabled=global_masked_mean,
    )


def _masks(batch, views, *, shift=0):
    masks = torch.zeros(batch, views, 1, 24, 32)
    masks[:, :, :, 7:17, 9 + shift : 21 + shift] = 1.0
    return masks


def _targets(module, *, views, shift=0):
    batch = 2
    masks = _masks(batch, views, shift=shift)
    valid = torch.ones(batch, views, dtype=torch.bool)
    confidence = torch.full((batch, views), 0.9)
    teacher = torch.tensor([0.1 + 0.02 * shift, -0.1, 0.6]).view(
        1, 1, 3
    ).expand(batch, module.num_tokens, 3)
    teacher_valid = torch.ones(batch, module.num_tokens, dtype=torch.bool)
    targets = module.build_targets(
        future_masks=masks,
        future_mask_valid=valid,
        future_mask_confidence=confidence,
        future_view_valid=valid,
        teacher_reference=teacher,
        teacher_reference_valid=teacher_valid,
    )
    return masks, valid, confidence, targets


def test_structured_targets_pad_two_views_and_accept_three_views():
    module = _stream(max_views=3)
    for views in (2, 3):
        _, _, _, targets = _targets(module, views=views)
        assert targets.state.shape == (2, 4, 15)
        assert targets.state_valid.shape == targets.state.shape
        assert targets.reference.shape == (2, 4, 3)
        assert torch.isfinite(targets.state).all()
        if views == 2:

            assert not targets.state_valid[..., -4:].any()
        else:
            assert targets.state_valid[..., -4:].any()


def test_causal_policy_output_does_not_read_future_teacher_labels():
    torch.manual_seed(11)
    module = _stream(max_views=3).eval()
    current_tokens = torch.randn(2, 4, 32)
    current_reference = torch.randn(2, 4, 3) * 0.02
    current_reference[..., 2] += 0.5
    current_visibility = torch.ones(2, 4)
    text = torch.randn(2, 12)
    masks_a, valid_a, confidence_a, targets_a = _targets(
        module, views=2, shift=0
    )
    masks_b, valid_b, confidence_b, targets_b = _targets(
        module, views=2, shift=3
    )

    torch.manual_seed(123)
    output_a = module.forward_train(
        current_tokens=current_tokens,
        current_reference=current_reference,
        current_visibility=current_visibility,
        text_context=text,
        targets=targets_a,
        future_masks=masks_a,
        future_mask_valid=valid_a,
        future_mask_confidence=confidence_a,
        future_view_valid=valid_a,
    )
    torch.manual_seed(123)
    output_b = module.forward_train(
        current_tokens=current_tokens,
        current_reference=current_reference,
        current_visibility=current_visibility,
        text_context=text,
        targets=targets_b,
        future_masks=masks_b,
        future_mask_valid=valid_b,
        future_mask_confidence=confidence_b,
        future_view_valid=valid_b,
    )

    torch.testing.assert_close(output_a.future_tokens, output_b.future_tokens)
    torch.testing.assert_close(output_a.future_reference, output_b.future_reference)
    assert not torch.allclose(
        output_a.losses["joint_causal_state"],
        output_b.losses["joint_causal_state"],
    )


def test_joint_stream_losses_are_finite_and_train_all_parameters():
    torch.manual_seed(7)
    module = _stream(max_views=3)
    masks, valid, confidence, targets = _targets(module, views=3)
    output = module.forward_train(
        current_tokens=torch.randn(2, 4, 32),
        current_reference=torch.tensor([0.0, 0.0, 0.5]).view(1, 1, 3).expand(2, 4, 3),
        current_visibility=torch.ones(2, 4),
        text_context=torch.randn(2, 12),
        targets=targets,
        future_masks=masks,
        future_mask_valid=valid,
        future_mask_confidence=confidence,
        future_view_valid=valid,
    )
    loss = sum(output.losses.values())
    assert torch.isfinite(loss)
    loss.backward()
    assert module.flow_head.weight.grad is not None
    assert module.future_token_head[0].weight.grad is not None


    assert module.token_state_decoder.weight.grad is not None
    assert output.future_tokens.requires_grad
    assert output.future_visibility.shape == (2, 4)
    assert output.future_uncertainty.shape == (2, 4, 3)


def test_global_masked_mean_single_rank_handles_empty_joint_state_masks():
    torch.manual_seed(17)
    module = _stream(max_views=2, global_masked_mean=True)
    masks, valid, confidence, targets = _targets(module, views=2)
    targets.state_valid.zero_()
    output = module.forward_train(
        current_tokens=torch.randn(2, 4, 32),
        current_reference=torch.tensor([0.0, 0.0, 0.5])
        .view(1, 1, 3)
        .expand(2, 4, 3),
        current_visibility=torch.ones(2, 4),
        text_context=torch.randn(2, 12),
        targets=targets,
        future_masks=masks,
        future_mask_valid=valid,
        future_mask_confidence=confidence,
        future_view_valid=valid,
    )
    for name in ("joint_flow", "joint_causal_state", "joint_token_state"):
        loss = output.losses[name]
        assert loss.requires_grad
        torch.testing.assert_close(loss, torch.zeros_like(loss))


def _projection_fixture(*, views=1):
    height = width = 64
    intrinsics = torch.tensor(
        [[80.0, 0.0, 32.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3).expand(1, views, 3, 3).clone()
    extrinsics = (
        torch.eye(4).view(1, 1, 4, 4).expand(1, views, 4, 4).clone()
    )
    image_size = torch.tensor(
        [[[height, width]]], dtype=torch.float32
    ).expand(1, views, 2).clone()
    valid = torch.ones(1, views, dtype=torch.bool)
    return height, width, intrinsics, extrinsics, image_size, valid


def test_projection_loss_pulls_in_frame_background_reference_toward_mask():
    (
        height,
        width,
        intrinsics,
        extrinsics,
        image_size,
        valid,
    ) = _projection_fixture()
    masks = torch.zeros(1, 1, 1, height, width)
    masks[:, :, :, 29:35, 29:35] = 1.0

    reference = torch.tensor([[[0.20, 0.0, 1.0]]], requires_grad=True)

    loss, distance, support, frustum = JointTarget3DStream._projection_loss(
        future_reference=reference,
        future_masks=masks,
        future_mask_valid=valid,
        future_mask_confidence=torch.ones(1, 1),
        camera_intrinsics_cv=intrinsics,
        world_to_camera_cv=extrinsics,
        camera_image_size=image_size,
        future_view_valid=valid,
    )
    loss.backward()

    assert float(support) == 0.0
    assert float(distance) > 0.0
    assert float(frustum) == 1.0
    assert reference.grad is not None
    assert torch.isfinite(reference.grad).all()
    assert float(reference.grad.norm()) > 0.0


    assert float(reference.grad[..., 0]) > 0.0


def test_projection_loss_uses_robust_frustum_barrier_near_camera_plane():
    (
        height,
        width,
        intrinsics,
        extrinsics,
        image_size,
        valid,
    ) = _projection_fixture()
    masks = torch.zeros(1, 1, 1, height, width)
    masks[:, :, :, 29:35, 29:35] = 1.0


    healthy = torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(1, 47, 3)
    near_plane = torch.tensor([[[0.20, 0.0, 1e-4]]])
    reference = torch.cat((healthy, near_plane), dim=1).clone().requires_grad_(True)

    loss, distance, support, frustum = JointTarget3DStream._projection_loss(
        future_reference=reference,
        future_masks=masks,
        future_mask_valid=valid,
        future_mask_confidence=torch.ones(1, 1),
        camera_intrinsics_cv=intrinsics,
        world_to_camera_cv=extrinsics,
        camera_image_size=image_size,
        future_view_valid=valid,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert reference.grad is not None
    assert torch.isfinite(reference.grad).all()


    assert float(loss) < float(distance) / 0.20 + 1.0


    assert float(reference.grad[0, -1].abs().max()) < 1.0
    assert float(reference.grad[0, :-1].abs().max()) < 1.0
    assert 0.0 <= float(support) <= 1.0
    assert 0.0 <= float(frustum) <= 1.0


def test_projection_loss_uses_mask_confidence_as_a_real_view_weight():
    (
        height,
        width,
        intrinsics,
        extrinsics,
        image_size,
        valid,
    ) = _projection_fixture(views=2)
    masks = torch.zeros(1, 2, 1, height, width)


    masks[:, 0, :, 45:52, 45:52] = 1.0
    masks[:, 1, :, 29:35, 13:20] = 1.0

    def projection_loss(confidence):
        loss, _, _, _ = JointTarget3DStream._projection_loss(
            future_reference=torch.tensor([[[0.20, 0.20, 1.0]]]),
            future_masks=masks,
            future_mask_valid=valid,
            future_mask_confidence=torch.tensor([confidence]),
            camera_intrinsics_cv=intrinsics,
            world_to_camera_cv=extrinsics,
            camera_image_size=image_size,
            future_view_valid=valid,
        )
        return loss

    supported_view_only = projection_loss([1.0, 0.0])
    conflicting_view_only = projection_loss([0.0, 1.0])

    assert float(supported_view_only) < float(conflicting_view_only)


def test_projection_loss_empty_mask_is_a_finite_differentiable_zero():
    (
        height,
        width,
        intrinsics,
        extrinsics,
        image_size,
        valid,
    ) = _projection_fixture()
    reference = torch.tensor([[[0.20, 0.0, 1.0]]], requires_grad=True)

    loss, distance, support, frustum = JointTarget3DStream._projection_loss(
        future_reference=reference,
        future_masks=torch.zeros(1, 1, 1, height, width),
        future_mask_valid=valid,
        future_mask_confidence=torch.ones(1, 1),
        camera_intrinsics_cv=intrinsics,
        world_to_camera_cv=extrinsics,
        camera_image_size=image_size,
        future_view_valid=valid,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.zeros_like(loss))
    torch.testing.assert_close(distance, torch.zeros_like(distance))
    torch.testing.assert_close(support, torch.zeros_like(support))
    torch.testing.assert_close(frustum, torch.zeros_like(frustum))
    assert reference.grad is not None
    assert torch.isfinite(reference.grad).all()
    torch.testing.assert_close(reference.grad, torch.zeros_like(reference.grad))
