import torch

from gae_wam.models.backbones.target_rng import (
    derive_target_seed,
    isolated_target_rng,
)


def test_target_seed_is_stable_and_keyed_by_rank_step_microstep():
    seed = derive_target_seed(
        42, rank=3, global_step=17, microstep=2, stream=0
    )
    assert seed == derive_target_seed(
        42, rank=3, global_step=17, microstep=2, stream=0
    )
    assert len(
        {
            derive_target_seed(
                42,
                rank=rank,
                global_step=step,
                microstep=microstep,
                stream=stream,
            )
            for rank, step, microstep, stream in (
                (3, 17, 2, 0),
                (4, 17, 2, 0),
                (3, 18, 2, 0),
                (3, 17, 3, 0),
                (3, 17, 2, 1),
            )
        }
    ) == 5


def test_isolated_target_rng_repeats_target_draws_without_advancing_main_rng():
    torch.manual_seed(9)
    expected_before = torch.randn(4)
    expected_after = torch.randn(4)

    torch.manual_seed(9)
    actual_before = torch.randn(4)
    with isolated_target_rng(1234, device="cpu"):
        target_first = torch.randn(8)
    with isolated_target_rng(1234, device="cpu"):
        target_second = torch.randn(8)
    actual_after = torch.randn(4)

    torch.testing.assert_close(actual_before, expected_before)
    torch.testing.assert_close(actual_after, expected_after)
    torch.testing.assert_close(target_first, target_second)


def test_isolated_target_rng_restores_state_when_target_branch_raises():
    torch.manual_seed(12)
    state = torch.get_rng_state().clone()
    try:
        with isolated_target_rng(77, device="cpu"):
            _ = torch.randn(3)
            raise RuntimeError("target failure")
    except RuntimeError as error:
        assert str(error) == "target failure"
    torch.testing.assert_close(torch.get_rng_state(), state)
