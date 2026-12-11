from gae_wam.trainer import Wan22Trainer


class _Model:
    def __init__(self):
        self.saved = []

    def save_checkpoint(self, path, optimizer=None, step=None):
        self.saved.append((path, optimizer, step))


class _Accelerator:
    is_main_process = True

    def __init__(self, model):
        self.model = model
        self.waits = 0
        self.state_saves = 0

    def wait_for_everyone(self):
        self.waits += 1

    def unwrap_model(self, model):
        assert model is self.model
        return model

    def save_state(self, output_dir):
        self.state_saves += 1


def test_short_proof_checkpoint_can_skip_resumable_optimizer_state(tmp_path):
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.model = _Model()
    trainer.accelerator = _Accelerator(trainer.model)
    trainer.weights_dir = str(tmp_path / "weights")
    trainer.state_dir = str(tmp_path / "state")
    trainer.global_step = 500
    trainer.save_training_state = False

    result = trainer.save_checkpoint()

    assert result["weights_path"].endswith("weights/step_000500.pt")
    assert result["state_path"] is None
    assert trainer.model.saved == [(result["weights_path"], None, 500)]
    assert trainer.accelerator.state_saves == 0
    assert trainer.accelerator.waits == 2
    assert not (tmp_path / "state").exists()
