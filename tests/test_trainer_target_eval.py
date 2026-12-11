from types import SimpleNamespace

import pytest
import torch

from gae_wam.trainer import Wan22Trainer, _TrainingLogWindow


def test_trainer_close_attempts_distributed_cleanup_after_logging_failure():
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    calls = []

    def fail_tensorboard():
        calls.append("tensorboard")
        raise OSError(28, "No space left on device")

    trainer._finish_tensorboard = fail_tensorboard
    trainer._finish_wandb = lambda: calls.append("wandb")
    trainer.accelerator = SimpleNamespace(
        end_training=lambda: calls.append("accelerate")
    )

    with pytest.raises(OSError, match="No space left on device"):
        trainer.close()

    assert calls == ["tensorboard", "wandb", "accelerate"]


def test_tensorboard_cleanup_attempts_close_and_preserves_flush_error():
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    calls = []

    class BrokenWriter:
        def flush(self):
            calls.append("flush")
            raise OSError(28, "flush disk full")

        def close(self):
            calls.append("close")
            raise RuntimeError("close also failed")

    trainer.tensorboard_writer = BrokenWriter()

    with pytest.raises(OSError, match="flush disk full"):
        trainer._finish_tensorboard()

    assert calls == ["flush", "close"]
    assert trainer.tensorboard_writer is None


@pytest.mark.parametrize(
    ("deepspeed_plugin", "expected"),
    [(None, True), (object(), False)],
)
def test_group_gradient_logging_is_omitted_after_deepspeed_step(
    deepspeed_plugin, expected
):
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.accelerator = SimpleNamespace(
        state=SimpleNamespace(deepspeed_plugin=deepspeed_plugin)
    )

    assert trainer._can_capture_optimizer_group_grad_norms() is expected


def test_deepspeed_numerics_contract_accepts_matching_guards():
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.accelerator = SimpleNamespace(
        state=SimpleNamespace(deepspeed_plugin=object())
    )
    trainer.max_grad_norm = 1.0
    trainer.mixed_precision = "bf16"
    trainer.model = SimpleNamespace(
        gradient_clipping=lambda: 1.0,
        _config=SimpleNamespace(
            bfloat16_config=SimpleNamespace(check_grad_overflow=True)
        ),
    )

    trainer._validate_deepspeed_numerics_contract()


@pytest.mark.parametrize(
    ("clip", "overflow", "match"),
    [(0.5, True, "gradient clipping"), (1.0, False, "gradient-overflow")],
)
def test_deepspeed_numerics_contract_rejects_missing_guards(
    clip, overflow, match
):
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.accelerator = SimpleNamespace(
        state=SimpleNamespace(deepspeed_plugin=object())
    )
    trainer.max_grad_norm = 1.0
    trainer.mixed_precision = "bf16"
    trainer.model = SimpleNamespace(
        gradient_clipping=lambda: clip,
        _config=SimpleNamespace(
            bfloat16_config=SimpleNamespace(check_grad_overflow=overflow)
        ),
    )

    with pytest.raises(RuntimeError, match=match):
        trainer._validate_deepspeed_numerics_contract()


def test_training_log_window_averages_every_optimizer_step_and_resets():
    window = _TrainingLogWindow()
    window.update(
        loss=1.0,
        metrics={"loss_action": 0.4, "target/action_advantage_sum": 2.0},
        grad_clip_active=False,
    )
    window.update(
        loss=3.0,
        metrics={"loss_action": 0.8, "target/action_advantage_sum": 4.0},
        grad_clip_active=True,
    )

    loss, metrics, steps, clip_fraction = window.pop()

    assert loss == 2.0
    assert metrics["loss_action"] == pytest.approx(0.6)
    assert metrics["target/action_advantage_sum"] == pytest.approx(3.0)
    assert steps == 2
    assert clip_fraction == 0.5
    assert window.steps == 0


def test_training_log_window_rejects_metric_schema_changes():
    window = _TrainingLogWindow()
    window.update(
        loss=1.0,
        metrics={"loss_action": 0.4},
        grad_clip_active=False,
    )

    try:
        window.update(
            loss=1.0,
            metrics={"loss_video": 0.4},
            grad_clip_active=False,
        )
    except RuntimeError as error:
        assert "schema changed" in str(error)
    else:
        raise AssertionError("Expected an in-window metric schema error.")


def test_eval_batching_preserves_target_geometry_and_masks():
    sample = {
        "video": torch.randn(3, 2, 8, 16),
        "prompt": "move the target",
        "mask_video": torch.randn(3, 2, 8, 16),
        "target_masks": torch.ones(2, 2, 1, 8, 8),
        "target_mask_valid": torch.ones(2, 2, dtype=torch.bool),
        "camera_intrinsics_cv": torch.eye(3).view(1, 1, 3, 3).expand(2, 2, -1, -1),
        "world_to_camera_cv": torch.eye(4).view(1, 1, 4, 4).expand(2, 2, -1, -1),
        "view_valid": torch.ones(2, 2, dtype=torch.bool),
        "camera_image_size": torch.tensor([[[512, 512], [512, 512]]] * 2),
    }

    batched = Wan22Trainer._to_batched_eval_sample(sample)

    assert batched["mask_video"].shape == (1, 3, 2, 8, 16)
    assert batched["target_masks"].shape == (1, 2, 2, 1, 8, 8)
    assert batched["target_mask_valid"].shape == (1, 2, 2)
    assert batched["camera_intrinsics_cv"].shape == (1, 2, 2, 3, 3)
    assert batched["world_to_camera_cv"].shape == (1, 2, 2, 4, 4)
    assert batched["view_valid"].shape == (1, 2, 2)
    assert batched["camera_image_size"].shape == (1, 2, 2, 2)


def test_eval_batching_preserves_dual_arm_agent_anchors():
    sample = {
        "video": torch.randn(3, 2, 8, 16),
        "prompt": "move the target",
        "agent_position_world": torch.tensor(
            [[0.1, 0.2, 0.3], [-0.1, 0.4, 0.5]]
        ),
        "agent_position_valid": torch.tensor([True, False]),
    }

    batched = Wan22Trainer._to_batched_eval_sample(sample)

    assert batched["agent_position_world"].shape == (1, 2, 3)
    assert batched["agent_position_valid"].shape == (1, 2)
    assert torch.equal(
        batched["agent_position_world"][0], sample["agent_position_world"]
    )
