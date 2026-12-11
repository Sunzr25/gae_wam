from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"
TASK_INDICES = "0,1,3,6,8,17,19,25,26,28,35,37,41,44,46"


def _compose(task: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(
            config_name="train",
            overrides=[
                f"task={task}",
                "data.train.dataset_dirs=[/tmp/robotwin]",
                "data.val.dataset_dirs=[/tmp/robotwin]",
                "data.train.qwen_text_cache_dir=/tmp/qwen",
                "data.val.qwen_text_cache_dir=/tmp/qwen",
                "data.train.pretrained_norm_stats=/tmp/stats.json",
                "data.val.pretrained_norm_stats=/tmp/stats.json",
                "model.flux2_model_path=/tmp/flux.safetensors",
                "model.ae_model_path=/tmp/ae.safetensors",
                "model.action_dit_pretrained_path=/tmp/action_init.pt",
                f"++data.train.episode_index_filter={{mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[{TASK_INDICES}]}}",
                f"++data.val.episode_index_filter={{mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[{TASK_INDICES}]}}",
            ],
        )


def test_primary_pair_is_matched_except_for_training_only_geoeffect():
    baseline = _compose(
        "robotwin_flux2_klein_4b_from_init_scaleup15_s15000_imagewam"
    )
    method = _compose(
        "robotwin_flux2_klein_4b_geoeffect_from_init_scaleup15_s15000_imagewam"
    )
    shared = (
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "action_learning_rate",
        "video_learning_rate",
        "proprio_learning_rate",
        "lr_scheduler_type",
        "warmup_steps",
        "num_epochs",
        "max_steps",
        "save_every",
        "seed",
        "data.train.episode_index_filter",
        "data.train.val_set_proportion",
        "data.train.val_split_level",
        "data.train.video_augmentation",
        "data.val.episode_index_filter",
        "data.val.val_set_proportion",
        "data.val.val_split_level",
        "model.action_dit_config",
        "model.loss.lambda_video",
        "model.loss.lambda_action",
    )
    for dotted in shared:
        assert OmegaConf.select(baseline, dotted) == OmegaConf.select(
            method, dotted
        ), dotted

    assert baseline.resume is None and method.resume is None
    assert baseline.max_steps == method.max_steps == 15000
    assert baseline.batch_size == method.batch_size == 6
    assert baseline.gradient_accumulation_steps == 8
    assert method.model.get("mask_enabled", False) is False
    assert "lambda_mask" not in method.model.loss
    assert method.model.geometric_effect.enabled is True
    assert method.model.geometric_effect.teacher.enable_3d is True
    assert method.model.geometric_effect.teacher.max_views == 3
    assert baseline.model.get("geometric_effect", {}).get("enabled", False) is False


def test_primary_launcher_cannot_load_released_imagewam_policy():
    launcher = (
        REPO_ROOT
        / "scripts/flux2/run_robotwin_geoeffect_primary_from_init_scaleup15_15k_8gpu.sh"
    ).read_text(encoding="utf-8")
    assert "FINAL_STEP=15000" in launcher
    assert '"resume=null"' in launcher
    assert "imagewam_release/robotwin/flux2_klein_4b/model.pt" not in launcher
    assert "action_dit_flux2_4b_robotwin_init.pt" in launcher
