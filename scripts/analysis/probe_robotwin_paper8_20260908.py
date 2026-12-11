"""Bounded synthetic-input resource probe; NOT a dataset/quality validation run."""
import argparse
import json
import logging
import os
from pathlib import Path
import statistics
import time

import torch
from torch.utils.data import Dataset


def synthetic_sample(geoeffect=True):
    rng = torch.Generator().manual_seed(42)
    sample = {
        'video': torch.rand(3, 2, 288, 256, generator=rng) * 2 - 1,
        'text_hidden_states': torch.randn(128, 7680, generator=rng, dtype=torch.bfloat16),
        'text_attention_mask': torch.ones(128, dtype=torch.bool),
        'action': torch.randn(16, 14, generator=rng),
        'proprio': torch.randn(17, 14, generator=rng),
        'action_is_pad': torch.zeros(16, dtype=torch.bool),
        'action_dim_is_pad': torch.zeros(14, dtype=torch.bool),
        'image_is_pad': torch.zeros(2, dtype=torch.bool),
        'prompt': 'Synthetic resource probe; not a recorded demonstration.',
    }
    if not geoeffect:
        return sample
    masks = torch.zeros(3, 2, 1, 240, 320)
    intrinsics = torch.tensor([[300., 0., 160.], [0., 300., 120.], [0., 0., 1.]])
    extrinsics = torch.eye(4).repeat(3, 2, 1, 1)
    for view, camera_x in enumerate((-.08, 0., .08)):
        extrinsics[view, :, 0, 3] = -camera_x
        for endpoint, (world_x, world_y) in enumerate(((0., 0.), (.02, .01))):
            u = round(300 * (world_x - camera_x) / .6 + 160)
            v = round(300 * world_y / .6 + 120)
            masks[view, endpoint, 0, v-25:v+25, u-25:u+25] = 1
    sample.update(
        target_masks=masks,
        target_mask_valid=torch.ones(3, 2, dtype=torch.bool),
        target_mask_confidence=torch.full((3, 2), .95),
        camera_intrinsics_cv=intrinsics.repeat(3, 2, 1, 1),
        world_to_camera_cv=extrinsics,
        view_valid=torch.ones(3, 2, dtype=torch.bool),
        camera_image_size=torch.tensor([240, 320]).repeat(3, 2, 1),
    )
    return sample


def check_synthetic_teacher():
    from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher
    sample = synthetic_sample()
    mapping = dict(masks='target_masks', mask_validity='target_mask_valid',
                   mask_confidence='target_mask_confidence', intrinsics='camera_intrinsics_cv',
                   world_to_camera='world_to_camera_cv', image_sizes='camera_image_size',
                   view_validity='view_valid')
    kwargs = {f'{name}_{key}': sample[field][:, index].unsqueeze(0)
              for index, name in enumerate(('current', 'endpoint')) for key, field in mapping.items()}
    teacher = TargetGeometryEffectTeacher()
    targets = teacher(**kwargs)
    assert targets.validity.all(), targets.validity
    assert torch.isfinite(targets.values).all() and torch.isfinite(targets.weights).all()
    valid = targets.validity.tolist()
    for phase in ('current', 'endpoint'):
        kwargs[f'{phase}_mask_validity'] = torch.zeros(1, 3, dtype=torch.bool)
    invalid = teacher(**kwargs)
    assert not invalid.validity.any()
    assert torch.isfinite(invalid.values).all() and torch.isfinite(invalid.weights).all()
    return dict(test='synthetic_only', shapes={k: list(v.shape) for k, v in sample.items()
                                             if isinstance(v, torch.Tensor)},
                all_valid=valid, values=targets.values.tolist(), weights=targets.weights.tolist(),
                all_invalid_finite=True, real_teacher_quality='NOT_TESTED')


class SyntheticDataset(Dataset):
    def __init__(self, geoeffect, steps):
        self.sample = synthetic_sample(geoeffect)
        self.length = 384 * steps

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return self.sample


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--method', choices=['imagewam', 'geoeffect'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--steps', type=int, default=32)
    args = parser.parse_args()
    if args.check_only:
        print(json.dumps(check_synthetic_teacher(), indent=2))
        return
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from gae_wam.trainer import Wan22Trainer
    from gae_wam.utils import misc
    from gae_wam.utils.logging_config import setup_logging
    from prepare_robotwin_fastwam_16gpu_20260907 import configs

    class ProbeTrainer(Wan22Trainer):
        def __init__(self, *a, **kw):
            self.probe_steps = []
            self.probe_previous_time = None
            super().__init__(*a, **kw)

        def _estimate_eta(self):
            torch.cuda.synchronize()
            now = time.perf_counter()
            if self.probe_previous_time is not None:
                self.probe_steps.append(dict(step=self.global_step, seconds=now-self.probe_previous_time))
            self.probe_previous_time = now
            return super()._estimate_eta()

        def save_checkpoint(self, *a, **kw):

            return dict(weights_path='<probe-no-checkpoint>', state_path='<probe-no-checkpoint>')

    assert args.method and args.output and 8 <= args.steps <= 128
    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 8
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.create(configs('all')[args.method])
    cfg.update(output_dir=str(args.output), gradient_accumulation_steps=4,
               num_workers=0, persistent_workers=False, max_steps=30000,
               stop_after_steps=args.steps, save_every=0, eval_every=0,
               save_training_state=False, log_every=1, rank_timer_every=0)
    cfg.tensorboard.enabled = False
    assert cfg.batch_size * cfg.gradient_accumulation_steps * 8 == 384
    assert cfg.model.qwen_context_len == 128 and not cfg.model.mask_enabled
    if rank == 0:
        OmegaConf.save(cfg, args.output / 'probe_config.yaml')
        (args.output / 'synthetic_teacher_cpu.json').write_text(json.dumps(check_synthetic_teacher(), indent=2))
    setup_logging(log_level=logging.INFO, is_main_process=rank == 0)
    misc.register_work_dir(args.output)
    torch.cuda.set_device(local_rank)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    trainer = None
    result = dict(method=args.method, rank=rank, device=torch.cuda.get_device_name(),
                  synthetic_only=True, real_dataset_and_teacher_quality_validated=False,
                  micro_batch=12, accumulation=4, global_batch=384, context=128,
                  steps_requested=args.steps, scheduler_horizon=30000,
                  status='initializing', step_intervals=[])
    started = time.perf_counter()
    try:
        model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=f'cuda:{local_rank}')
        trainer = ProbeTrainer(model, SyntheticDataset(args.method == 'geoeffect', args.steps), cfg=cfg)
        result['initialization_seconds'] = time.perf_counter() - started
        result['startup_peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
        result['status'] = 'training'
        started = time.perf_counter()
        trainer.train()
        torch.cuda.synchronize()
        result.update(status='passed', completed_steps=trainer.global_step,
                      training_seconds=time.perf_counter()-started,
                      step_intervals=trainer.probe_steps)
        steady = [row['seconds'] for row in trainer.probe_steps if row['step'] > 8]
        if steady:
            result.update(steady_step_median_seconds=statistics.median(steady),
                          steady_step_mean_seconds=statistics.mean(steady),
                          compute_only_30000_steps_hours=statistics.mean(steady)*30000/3600)
    except BaseException as exc:
        result.update(status='failed', failure_phase=result['status'], error_type=type(exc).__name__,
                      error=str(exc), completed_steps=trainer.global_step if trainer else 0)
        raise
    finally:
        result.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        (args.output / f'rank_{rank}.json').write_text(json.dumps(result, indent=2))
        try:
            if trainer is not None:
                trainer.close()
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
