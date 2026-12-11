import torch

from gae_wam.trainer import Wan22Trainer


def test_disabled_budget_does_not_add_distributed_work():
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.max_wall_time_seconds = None
    assert trainer._wall_time_budget_expired() is False


def test_any_rank_reaching_budget_stops_all_ranks(monkeypatch):
    monkeypatch.setattr('gae_wam.trainer.time.monotonic', lambda: 102.0)
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.wall_budget_started_at = 100.0
    trainer.max_wall_time_seconds = 32.0

    class Accelerator:
        device = torch.device('cpu')

        def gather(self, local):
            assert local.item() == 2.0
            return torch.tensor([2.0, 32.0])

    trainer.accelerator = Accelerator()
    assert trainer._wall_time_budget_expired() is True


def test_budget_not_reached(monkeypatch):
    monkeypatch.setattr('gae_wam.trainer.time.monotonic', lambda: 102.0)
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.wall_budget_started_at = 100.0
    trainer.max_wall_time_seconds = 32.0

    class Accelerator:
        device = torch.device('cpu')

        def gather(self, local):
            return torch.tensor([local.item(), 31.0])

    trainer.accelerator = Accelerator()
    assert trainer._wall_time_budget_expired() is False
