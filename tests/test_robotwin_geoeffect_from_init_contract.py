from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"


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
                "++data.train.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[0,1,3,6,8,17,19,25,26,28,35,37,41,44,46]}",
                "++data.val.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[0,1,3,6,8,17,19,25,26,28,35,37,41,44,46]}",
            ],
        )


def test_from_init_fourway_has_identical_shared_training_contract():
    control = _compose("robotwin_flux2_klein_4b_from_init_scaleup15_imagewam")
    variants = {
        "mask": _compose(
            "robotwin_flux2_klein_4b_mask_from_init_scaleup15_imagewam"
        ),
        "geoeffect": _compose(
            "robotwin_flux2_klein_4b_mask_geoeffect_from_init_scaleup15_imagewam"
        ),
        "selfwam_style": _compose(
            "robotwin_flux2_klein_4b_selfwam_style_from_init_scaleup15_imagewam"
        ),
    }

    shared = (
        "batch_size",
        "num_workers",
        "prefetch_factor",
        "persistent_workers",
        "gradient_accumulation_steps",
        "learning_rate",
        "action_learning_rate",
        "video_learning_rate",
        "proprio_learning_rate",
        "lr_scheduler_type",
        "warmup_steps",
        "num_epochs",
        "max_steps",
        "stop_after_steps",
        "save_every",
        "weight_decay",
        "mixed_precision",
        "seed",
        "max_grad_norm",
        "data.train.episode_index_filter",
        "data.train.val_set_proportion",
        "data.train.val_split_level",
        "data.train.video_augmentation",
        "data.val.episode_index_filter",
        "data.val.val_set_proportion",
        "data.val.val_split_level",
        "model.action_dit_config",
        "model.video_scheduler",
        "model.action_scheduler",
        "model.loss.lambda_video",
        "model.loss.lambda_action",
    )
    for name, candidate in variants.items():
        for dotted in shared:
            assert OmegaConf.select(control, dotted) == OmegaConf.select(
                candidate, dotted
            ), (name, dotted)

    assert control.resume is None
    assert control.target_component_resume is None
    assert control.batch_size * 8 * control.gradient_accumulation_steps == 384
    for candidate in variants.values():
        assert candidate.resume is None
        assert candidate.target_component_resume is None
        assert candidate.num_epochs == 100
        assert candidate.max_steps == 30000
        assert candidate.save_every == 5000
        assert candidate.learning_rate == 1.0e-4

    mask = variants["mask"]
    method = variants["geoeffect"]
    selfwam = variants["selfwam_style"]
    assert mask.model.mask_enabled is True
    assert OmegaConf.select(mask, "model.geometric_effect.enabled") is None
    assert OmegaConf.select(mask, "model.action_conditioned_edit.enabled") is None
    assert method.geometric_effect_learning_rate == 1.0e-4
    assert method.model.mask_enabled is True
    assert method.model.geometric_effect.enabled is True
    assert selfwam.model.action_conditioned_edit.enabled is True
    assert selfwam.model.action_conditioned_edit.architecture_version == "clean_action_kv_v1"
    assert OmegaConf.select(selfwam, "model.mask_enabled", default=False) is False
    assert OmegaConf.select(selfwam, "model.geometric_effect.enabled") is None
    assert OmegaConf.select(control, "model.mask_enabled") is None
    assert OmegaConf.select(control, "model.geometric_effect.enabled") is None

    augmentation = method.data.train.video_augmentation
    assert augmentation.geometry_consistent_spatial is True
    assert list(augmentation.random_resized_crop.scale) == [0.95, 1.0]
    assert augmentation.random_resized_crop.ratio == "preserve"
    assert augmentation.rotate is None


def test_launcher_cannot_silently_load_released_imagewam_policy():
    launcher = (
        REPO_ROOT
        / "scripts"
        / "flux2"
        / "run_robotwin_geoeffect_from_init_scaleup15_epoch5_8gpu.sh"
    ).read_text(encoding="utf-8")
    assert "FINAL_STEP=30000" in launcher
    assert '"resume=null"' in launcher
    assert "imagewam_release/robotwin/flux2_klein_4b/model.pt" not in launcher
    assert "action_dit_flux2_4b_robotwin_init.pt" in launcher
    assert "mask_imagewam|selfwam_style" in launcher
