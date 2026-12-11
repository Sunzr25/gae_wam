"""Two-rank Gloo proof for Target3D's sparse global masked mean."""

from __future__ import annotations

from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from gae_wam.models.backbones.distributed_reduction import (
    ddp_global_masked_mean,
    ddp_global_weighted_mean,
)
from gae_wam.models.backbones.joint_target3d_stream import _masked_mean
from gae_wam.models.backbones.target_geometry import TargetGeometryLoss


class _TinyLoss(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.7))

    def forward(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        return (self.weight * inputs - targets).square()


def _gather_scalar(value: torch.Tensor) -> list[torch.Tensor]:
    gathered = [torch.zeros_like(value) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, value.detach())
    return gathered


def main() -> None:
    dist.init_process_group("gloo", timeout=timedelta(seconds=15))
    errors: list[str] = []
    try:
        rank = dist.get_rank()
        model = DistributedDataParallel(_TinyLoss())
        if rank == 0:
            inputs = torch.tensor([-1.0, 2.0])
            targets = torch.tensor([0.5, -0.25])


            mask = torch.tensor([True, False])
        else:
            inputs = torch.tensor([1.5, -0.75])
            targets = torch.tensor([0.2, -1.0])
            mask = torch.tensor([True, True])

        per_row = model(inputs, targets)
        loss = ddp_global_masked_mean(per_row, mask, enabled=True)
        loss.backward()
        distributed_grad = model.module.weight.grad.detach().clone()

        reference_weight = torch.tensor(0.7, requires_grad=True)
        all_inputs = torch.tensor([-1.0, 2.0, 1.5, -0.75])
        all_targets = torch.tensor([0.5, -0.25, 0.2, -1.0])
        all_mask = torch.tensor([True, False, True, True])
        reference_rows = (reference_weight * all_inputs - all_targets).square()
        reference_loss = reference_rows[all_mask].mean()
        reference_loss.backward()

        gathered_losses = _gather_scalar(loss)
        gathered_grads = _gather_scalar(distributed_grad)
        if any(
            not torch.allclose(value, reference_loss.detach(), atol=1e-7, rtol=1e-6)
            for value in gathered_losses
        ):
            errors.append(
                f"rank={rank} forward mismatch: {gathered_losses} vs {reference_loss}"
            )
        if any(
            not torch.allclose(
                value, reference_weight.grad, atol=1e-7, rtol=1e-6
            )
            for value in gathered_grads
        ):
            errors.append(
                f"rank={rank} gradient mismatch: {gathered_grads} "
                f"vs {reference_weight.grad}"
            )


        model.zero_grad(set_to_none=True)
        geometry_rows = model(inputs, targets)
        geometry_weights = (
            torch.tensor([0.25, 0.0])
            if rank == 0
            else torch.tensor([1.0, 0.5])
        )
        geometry_loss = TargetGeometryLoss(
            global_masked_mean_enabled=True
        )._weighted_mean(geometry_rows, geometry_weights)
        geometry_loss.backward()
        geometry_grad = model.module.weight.grad.detach().clone()

        geometry_reference_weight = torch.tensor(0.7, requires_grad=True)
        geometry_reference_rows = (
            geometry_reference_weight * all_inputs - all_targets
        ).square()
        all_geometry_weights = torch.tensor([0.25, 0.0, 1.0, 0.5])
        geometry_reference_loss = (
            geometry_reference_rows * all_geometry_weights
        ).sum() / all_geometry_weights.sum()
        geometry_reference_loss.backward()
        for value in _gather_scalar(geometry_loss):
            if not torch.allclose(
                value, geometry_reference_loss.detach(), atol=1e-7, rtol=1e-6
            ):
                errors.append(
                    f"rank={rank} geometry forward mismatch: {value} vs "
                    f"{geometry_reference_loss}"
                )
        for value in _gather_scalar(geometry_grad):
            if not torch.allclose(
                value,
                geometry_reference_weight.grad,
                atol=1e-7,
                rtol=1e-6,
            ):
                errors.append(
                    f"rank={rank} geometry gradient mismatch: {value} vs "
                    f"{geometry_reference_weight.grad}"
                )


        model.zero_grad(set_to_none=True)
        quality_rows = model(inputs, targets)
        quality_loss, quality_stats = ddp_global_weighted_mean(
            quality_rows,
            geometry_weights,
            enabled=True,
            return_stats=True,
        )
        quality_loss.backward()
        quality_grad = model.module.weight.grad.detach().clone()
        expected_numerator = (
            geometry_reference_rows.detach() * all_geometry_weights
        ).sum()
        expected_weight = all_geometry_weights.sum()
        for value in _gather_scalar(quality_loss):
            if not torch.allclose(
                value, geometry_reference_loss.detach(), atol=1e-7, rtol=1e-6
            ):
                errors.append(
                    f"rank={rank} quality forward mismatch: {value} vs "
                    f"{geometry_reference_loss}"
                )
        for value in _gather_scalar(quality_grad):
            if not torch.allclose(
                value,
                geometry_reference_weight.grad,
                atol=1e-7,
                rtol=1e-6,
            ):
                errors.append(
                    f"rank={rank} quality gradient mismatch: {value} vs "
                    f"{geometry_reference_weight.grad}"
                )
        for value in _gather_scalar(quality_stats.global_numerator):
            if not torch.allclose(
                value, expected_numerator, atol=1e-7, rtol=1e-6
            ):
                errors.append(
                    f"rank={rank} global numerator mismatch: {value} vs "
                    f"{expected_numerator}"
                )
        for value in _gather_scalar(quality_stats.global_weight):
            if not torch.allclose(
                value, expected_weight, atol=1e-7, rtol=1e-6
            ):
                errors.append(
                    f"rank={rank} global weight mismatch: {value} vs "
                    f"{expected_weight}"
                )


        model.zero_grad(set_to_none=True)
        joint_rows = model(inputs, targets)
        joint_loss = _masked_mean(
            joint_rows,
            mask,
            global_masked_mean_enabled=True,
        )
        joint_loss.backward()
        joint_grad = model.module.weight.grad.detach().clone()
        for value in _gather_scalar(joint_loss):
            if not torch.allclose(
                value, reference_loss.detach(), atol=1e-7, rtol=1e-6
            ):
                errors.append(
                    f"rank={rank} joint forward mismatch: {value} vs "
                    f"{reference_loss}"
                )
        for value in _gather_scalar(joint_grad):
            if not torch.allclose(
                value, reference_weight.grad, atol=1e-7, rtol=1e-6
            ):
                errors.append(
                    f"rank={rank} joint gradient mismatch: {value} vs "
                    f"{reference_weight.grad}"
                )

        model.zero_grad(set_to_none=True)
        empty_rows = model(inputs, targets)
        empty_loss, empty_stats = ddp_global_weighted_mean(
            empty_rows,
            torch.zeros_like(empty_rows),
            enabled=True,
            return_stats=True,
        )
        empty_requires_grad = empty_loss.requires_grad and empty_loss.grad_fn is not None
        empty_loss.backward()
        empty_grad = model.module.weight.grad
        gathered_empty_losses = _gather_scalar(empty_loss)
        gathered_empty_grads = _gather_scalar(empty_grad)
        if not empty_requires_grad:
            errors.append(f"rank={rank} all-empty loss lost its autograd graph")
        if any(value.item() != 0.0 for value in gathered_empty_losses):
            errors.append(
                f"rank={rank} all-empty forward is nonzero: {gathered_empty_losses}"
            )
        if (
            empty_stats.global_numerator.item() != 0.0
            or empty_stats.global_weight.item() != 0.0
        ):
            errors.append(
                f"rank={rank} all-empty global stats are nonzero: "
                f"{empty_stats}"
            )
        if any(
            not torch.isfinite(value).all() or value.item() != 0.0
            for value in gathered_empty_grads
        ):
            errors.append(
                f"rank={rank} all-empty gradient is invalid: {gathered_empty_grads}"
            )

        gathered_errors: list[list[str] | None] = [
            None for _ in range(dist.get_world_size())
        ]
        dist.all_gather_object(gathered_errors, errors)
    finally:
        dist.destroy_process_group()

    flattened = [item for group in gathered_errors for item in (group or [])]
    if flattened:
        raise AssertionError("; ".join(flattened))
    if rank == 0:
        print("TARGET3D_GLOBAL_MASKED_MEAN_OK", flush=True)


if __name__ == "__main__":
    main()
