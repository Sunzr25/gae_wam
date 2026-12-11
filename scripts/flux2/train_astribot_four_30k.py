"""Four-task fixed-budget entry; shared pilot training/evaluation implementation."""
import json
import logging
from pathlib import Path
import re
import shutil

import hydra

import gae_wam.runtime as runtime
from scripts.flux2.train_astribot_basketball import BasketballTrainer


def prune_weights(root):
    paths = sorted((p for p in Path(root).iterdir() if re.fullmatch(r'step_\d+\.pt', p.name)),
                   key=lambda p: int(p.stem.split('_')[1]))
    for path in paths[:-2]:
        path.unlink()
        logging.getLogger(__name__).info('Removed this new run\'s superseded weights: %s', path)


class FourTask30kTrainer(BasketballTrainer):
    @staticmethod
    def _to_batched_eval_sample(sample):
        batched = BasketballTrainer._to_batched_eval_sample(sample)
        for key in ('cached_effect_values', 'cached_effect_weights', 'cached_effect_validity'):
            if key in sample:
                value = sample[key]
                batched[key] = value.unsqueeze(0) if value.ndim == 1 else value
        return batched

    def save_checkpoint(self, **kwargs):
        result = super().save_checkpoint(**kwargs)
        if self.accelerator.is_main_process:
            prune_weights(self.weights_dir)
        self.accelerator.wait_for_everyone()
        return result

    def train(self):
        super().train()
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process and self.global_step == 30000:
            final = Path(self.weights_dir) / 'step_030000.pt'
            if not final.is_file():
                raise RuntimeError('Final weights missing; retaining full optimizer state')
            state = Path(self.state_dir)
            expected = Path(self.output_dir) / 'checkpoints' / 'state'
            if state != expected:
                raise ValueError('Refuse cleanup outside this run\'s checkpoint state')


            shutil.rmtree(state)
            logging.getLogger(__name__).info('Completed 30k: retained final/latest-two weights; released this run\'s optimizer state: %s', state)
            (Path(self.output_dir) / 'completed_30000.json').write_text(json.dumps(
                dict(step=30000, final_weights=str(final), optimizer_state_released=True,
                     completed_run_resumable=False), indent=2))
        self.accelerator.wait_for_everyone()


@hydra.main(config_path='../../configs', config_name='train', version_base='1.3')
def main(cfg):
    if int(cfg.max_steps) != 30000:
        raise ValueError('This entry fixes the budget at 30,000 optimizer steps')
    runtime.Wan22Trainer = FourTask30kTrainer
    runtime.run_training(cfg)


if __name__ == '__main__':
    main()
