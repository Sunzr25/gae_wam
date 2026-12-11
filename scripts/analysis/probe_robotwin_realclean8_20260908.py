"""Bounded real clean-v3 ImageWAM throughput probe; not a paper reproduction."""
import argparse
import json
import logging
import os
from pathlib import Path
import statistics
import time

from omegaconf import OmegaConf

from prepare_robotwin_fastwam_16gpu_20260907 import configs, differences


def make_config(stage, output):
    parent = configs('clean')['imagewam']
    cfg = OmegaConf.create(parent)
    cfg.update(output_dir=str(output), gradient_accumulation_steps=4,
               num_workers=4, max_steps=30000, stop_after_steps=128,
               max_wall_time_seconds=900, save_every=0, eval_every=0,
               save_training_state=False, log_every=1, rank_timer_every=0,
               qwen_cache_batch_size=16, qwen_cache_compact=False)
    cfg.tensorboard.enabled = False
    cfg.wandb.name = 'robotwin_v3_clean_real_resource_probe_8gpu_20260908'
    cfg.hydra.run.dir = str(output/'hydra')
    for phase in ('train', 'val'):
        d = cfg.data[phase]
        d.update(_target_='gae_wam.datasets.robotwin_full50.RobotwinFull50Dataset',
                 dataset_dirs=[str(stage/'robotwin_unified')], lerobot_backend='v3',
                 lerobot_v3_init_num_workers=1, lerobot_v3_video_backend='pyav',
                 lerobot_tolerance_s=.04, lerobot_v3_index_cache=None,
                 nonidle_filter_path=None, qwen_text_cache_dir=str(stage/'qwen128'),
                 pretrained_norm_stats='/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared/dataset_stats_clean.json')
    return cfg, differences(parent, OmegaConf.to_container(cfg, resolve=True))


def train(config_path):
    import torch
    from hydra.utils import instantiate
    from gae_wam.trainer import Wan22Trainer
    from gae_wam.utils import misc
    from gae_wam.utils.logging_config import setup_logging

    class TimedTrainer(Wan22Trainer):
        def __init__(self, *args, **kwargs):
            self.intervals = []
            self.previous_time = None
            super().__init__(*args, **kwargs)

        def _estimate_eta(self):
            torch.cuda.synchronize()
            now = time.perf_counter()
            if self.previous_time is not None:
                row = dict(step=self.global_step, seconds=now-self.previous_time)
                self.intervals.append(row)
                with (Path(self.output_dir)/'optimizer_intervals.jsonl').open('a') as handle:
                    handle.write(json.dumps(row)+'\n')
            self.previous_time = now
            return super()._estimate_eta()

        def save_checkpoint(self, *args, **kwargs):
            return dict(weights_path='<resource-probe-no-checkpoint>', state_path='<resource-probe-no-checkpoint>')

    cfg = OmegaConf.load(config_path)
    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 8
    assert cfg.batch_size == 12 and cfg.gradient_accumulation_steps == 4
    assert cfg.model.qwen_context_len == 128 and cfg.max_steps == 30000
    assert cfg.stop_after_steps == 128 and cfg.max_wall_time_seconds == 900
    output = Path(cfg.output_dir)
    torch.cuda.set_device(local_rank)
    setup_logging(log_level=logging.INFO, is_main_process=rank == 0,
                  rich_handler_kwargs=dict(show_path=False))
    misc.register_work_dir(output)
    trainer = None
    result = dict(rank=rank, device=torch.cuda.get_device_name(), synthetic_only=False,
                  dataset='existing unified-v3 clean 2500; not FastWAM v2.1',
                  storage='node-local staged MP4, parquet and Qwen128',
                  nonidle_filter=False, geoeffect_teacher_tested=False,
                  status='dataset_initializing', step_intervals=[])
    started = time.perf_counter()
    try:
        dataset = instantiate(cfg.data.train)
        assert len(dataset) == 545062, f'Unexpected clean-train windows: {len(dataset)}'
        result['dataset_initialization_seconds'] = time.perf_counter()-started
        result['train_windows'] = len(dataset)
        result['status'] = 'model_initializing'
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=f'cuda:{local_rank}')
        trainer = TimedTrainer(model, dataset, cfg=cfg)
        result['initialization_seconds'] = time.perf_counter()-started
        result['startup_peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
        torch.cuda.reset_peak_memory_stats()
        result['status'] = 'training'
        started = time.perf_counter()
        trainer.train()
        torch.cuda.synchronize()
        result.update(status='passed', completed_steps=trainer.global_step,
                      training_seconds=time.perf_counter()-started, step_intervals=trainer.intervals,
                      stop_reason='step_limit' if trainer.global_step >= 128 else 'wall_time_limit')
        steady = [r['seconds'] for r in trainer.intervals if r['step'] > 10]
        if steady:
            mean = statistics.mean(steady)
            result.update(mean_step_seconds=mean, median_step_seconds=statistics.median(steady),
                          samples_per_second=384/mean, estimated_30000_steps_hours=mean*30000/3600,
                          timed_steps=len(steady))
    except BaseException as error:
        result.update(failure_phase=result['status'], status='failed', error_type=type(error).__name__,
                      error=str(error), completed_steps=trainer.global_step if trainer else 0)
        raise
    finally:
        result.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        (output/f'rank_{rank}.json').write_text(json.dumps(result, indent=2))
        try:
            if trainer is not None:

                iterator = getattr(getattr(trainer, 'train_loader', None), '_iterator', None)
                if iterator is not None:
                    iterator._shutdown_workers()
                trainer.close()
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('mode', choices=['prepare', 'train'])
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    if args.mode == 'train':
        train(args.config)
        return
    cfg, diff = make_config(args.stage, args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, args.output/'config.yaml')
    (args.output/'config_diff.json').write_text(json.dumps(diff, indent=2))
    (args.output/'protocol.json').write_text(json.dumps(dict(
        actual_training=True, formal_training=False, selected_clean_episodes=2500,
        train_episodes=2475, val_episodes=25, dataset_format='v3.0', fps=30,
        batch_per_gpu=12, gradient_accumulation=4, world_size=8, global_batch=384,
        model_context=128, scheduler_horizon=30000, optimizer_step_limit=128,
        trainer_wall_limit_seconds=900, geoeffect_teacher_tested=False,
        differences_from_paper=['Existing v3 30FPS data, not released v2.1 50FPS',
          'Clean-only instead of clean+random', 'No nonidle filtering: unsupported by existing v3 loader',
          'Existing clean normalization statistics', '4 loader workers/rank instead of published 24',
          'Node-local staging; no checkpoint or offline evaluation in bounded probe'],
        source='/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified'), indent=2))


if __name__ == '__main__':
    main()
