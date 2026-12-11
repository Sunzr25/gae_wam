"""Formal clean-v3 recipes derived from the successful 128-step real-data probe."""
import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from prepare_robotwin_fastwam_16gpu_20260907 import differences

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / 'configs/standalone/robotwin_v3_clean_30k_8gpu_20260908'
DATA = Path('/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified')
PREP = DATA.parent / 'imagewam_prepared'


def make_config(arm, stage, output):
    if arm not in ('imagewam', 'geoeffect'):
        raise ValueError(arm)
    cfg = OmegaConf.load(CONFIG_DIR / 'probe_parent.yaml')
    cfg.update(output_dir=str(output), stop_after_steps=None, max_wall_time_seconds=None,
               save_every=5000, save_training_state=True, keep_latest_state_only=False)
    cfg.hydra.run.dir = str(output / 'hydra')
    cfg.wandb.name = f'robotwin_v3_clean_{arm}_30k_8gpu_seed42_20260908'
    for phase in ('train', 'val'):
        cfg.data[phase].dataset_dirs = [str(stage / 'robotwin_unified')]
        cfg.data[phase].qwen_text_cache_dir = str(stage / 'qwen128')
    if arm == 'geoeffect':
        cfg.model.geometric_effect = OmegaConf.load(
            REPO / 'configs/standalone/robotwin_fastwam_20260907/geoeffect_v1.yaml'
        ).geometric_effect
        cfg.geometric_effect_learning_rate = cfg.learning_rate
        for phase in ('train', 'val'):

            cfg.data[phase].processor.update(
                mask_sidecar_dir=str(PREP / 'robotwin_target_masks_geoeffect_full50_clean_v1'),
                geometry_sidecar_dir=str(PREP / 'robotwin_target_geometry_geoeffect_full50_clean_v1'),
                mask_required=True, geometry_required=True,
                mask_sidecar_format='packed_frames_subset_v1', sidecar_index_key='index')
    return cfg


def audit_inputs(cfg, arm):
    from scripts.data.stage_lerobot_v3_subset import _build_plan
    from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
    from prepare_robotwin_full50_pair_20260907 import sidecar_blockers

    plan, episodes, views = _build_plan(DATA, 'robotwin_unified', list(range(50)), 550, 50, [])
    assert len(episodes) == 2500 and len(views) == 3
    for key in ('flux2_model_path', 'ae_model_path', 'action_dit_pretrained_path'):
        assert Path(cfg.model[key]).is_file(), key
    assert Path(cfg.data.train.pretrained_norm_stats).is_file()
    geo = make_config('geoeffect', Path('/tmp/not-used'), Path('/tmp/not-used'))
    blockers = sidecar_blockers(OmegaConf.to_container(geo, resolve=True))
    raw_tasks = [name for name in OFFICIAL_TASK_NAMES
                 if (PREP / 'official_raw_clean' / name / 'aloha-agilex_clean_50.zip').is_file()]
    return dict(arm=arm, imagewam_input_ready=True, geoeffect_blockers=blockers,
                requested_arm_ready=arm == 'imagewam' or not blockers,
                selected_tasks=50, selected_clean_episodes=len(episodes),
                train_episodes=2475, val_episodes=25, train_windows=545062,
                val_windows=4725, staged_files=len(plan),
                staged_GiB=sum(p.size_bytes for p in plan)/2**30,
                raw_clean_archives=len(raw_tasks), missing_raw_clean_tasks=[
                    name for name in OFFICIAL_TASK_NAMES if name not in raw_tasks],
                max_steps=30000, save_every=5000, retained_steps=list(range(5000, 30001, 5000)),
                keep_all_weights_and_states=True, global_batch=384, world_size=8,
                qwen_context=128, gpu_used=False, training_started=False,
                qwen_cache='Generated/validated on the assigned node before training',
                data_scope='Existing unified-v3 30FPS clean-only; NOT downloaded FastWAM v2.1',
                nonidle_filter=False, epoch_note='max_steps takes precedence; native trainer loops until step 30000',
                original_probe='/data/user/mask3dimagewam/runs/robotwin-realclean8-probe-20260908-r3')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=['imagewam', 'geoeffect'], required=True)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--require-ready', action='store_true')
    a = p.parse_args()
    cfg = make_config(a.arm, a.stage, a.run)
    result = audit_inputs(cfg, a.arm)
    parent = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / 'probe_parent.yaml'), resolve=True)
    a.output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, a.output / 'config.yaml')
    (a.output / 'probe_to_formal_diff.json').write_text(json.dumps(
        differences(parent, OmegaConf.to_container(cfg, resolve=True)), indent=2) + '\n')
    (a.output / 'readiness.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    if a.require_ready and not result['requested_arm_ready']:
        raise SystemExit('BLOCKED: full-50 real teacher is not ready; no GPU training started.')


if __name__ == '__main__':
    main()
