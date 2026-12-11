"""30k towel initialization ablation; inherited training/validation, final weights only."""
import json
from pathlib import Path

import hydra

import gae_wam.runtime as runtime
from scripts.flux2.train_astribot_basketball import BasketballTrainer
from scripts.flux2.train_astribot_four_30k import FourTask30kTrainer


class TowelFluxInitTrainer(BasketballTrainer):

    _to_batched_eval_sample = staticmethod(FourTask30kTrainer._to_batched_eval_sample)

    def save_checkpoint(self, **kwargs):
        if self.global_step != 30000 or self.save_training_state:
            raise ValueError('This experiment saves only final step030000 weights, without optimizer state')
        return super().save_checkpoint(**kwargs)

    def train(self):
        super().train()
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            final = Path(self.weights_dir) / 'step_030000.pt'
            if self.global_step != 30000 or not final.is_file():
                raise RuntimeError('30k training did not complete')
            (Path(self.output_dir) / 'completed_30000.json').write_text(json.dumps({
                'step': 30000, 'final_weights': str(final),
                'save_training_state': False, 'completed_run_resumable': False,
                'initialization': 'FLUX.2 visual-to-action copy/interpolation; fresh 34D IO',
            }, indent=2))
        self.accelerator.wait_for_everyone()


def validate_config(cfg):
    if (int(cfg.max_steps) != 30000 or cfg.stop_after_steps is not None
            or cfg.resume is not None or cfg.max_wall_time_seconds is not None):
        raise ValueError('Full 30k training from foundation only; no resume/early-stop')
    if cfg.save_training_state or int(cfg.save_every) != 0:
        raise ValueError('Final-only retention requires save_every=0 and save_training_state=false')
    if not cfg.model.action_dit_pretrained_path or cfg.model.action_dit_config.action_dim != 34:
        raise ValueError('Verified FLUX.2 initialization and 34D action interface required')


@hydra.main(config_path=None, config_name='train', version_base='1.3')
def main(cfg):
    validate_config(cfg)
    runtime.Wan22Trainer = TowelFluxInitTrainer
    runtime.run_training(cfg)


if __name__ == '__main__':
    main()
