from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"


def _compose(task: str, *, geoeffect: bool = False, geometry: bool = True):
    GlobalHydra.instance().clear()
    overrides = [
        f"task={task}",
        "data.train.dataset_dirs=[/tmp/libero_spatial,/tmp/libero_object,/tmp/libero_goal,/tmp/libero_10]",
        "data.train.qwen_text_cache_dir=/tmp/qwen",
        "model.flux2_model_path=/tmp/flux.safetensors",
        "model.ae_model_path=/tmp/ae.safetensors",
        "model.qwen3_model_spec=/tmp/qwen-model",
        "model.action_dit_pretrained_path=/tmp/action-init.pt",
    ]
    if geoeffect:
        overrides.append("data.train.processor.mask_sidecar_dir=/tmp/masks")
        if geometry:
            overrides.append(
                "data.train.processor.geometry_sidecar_dir=/tmp/geometry"
            )
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(
            config_name="train",
            overrides=overrides,
        )


def test_geoeffect_matches_published_imagewam_training_recipe():
    control = _compose("libero_flux2_klein_4b_base_imagewam")
    method = _compose(
        "libero_flux2_klein_4b_geoeffect_paper_matched_imagewam", geoeffect=True
    )

    shared = (
        "batch_size",
        "num_workers",
        "prefetch_factor",
        "persistent_workers",
        "lr_scheduler_type",
        "learning_rate",
        "warmup_steps",
        "num_epochs",
        "max_steps",
        "gradient_accumulation_steps",
        "mixed_precision",
        "seed",
        "max_grad_norm",
        "weight_decay",
        "data.train.num_frames",
        "data.train.video_size",
        "data.train.qwen_context_len",
        "data.train.context_len",
        "data.train.processor.shape_meta",
        "data.train.processor.train_transforms",
        "model.action_dit_config",
        "model.video_scheduler",
        "model.action_scheduler",
        "model.loss.lambda_video",
        "model.loss.lambda_action",
    )
    for dotted in shared:
        assert OmegaConf.select(control, dotted) == OmegaConf.select(method, dotted), dotted

    control_aug = OmegaConf.to_container(control.data.train.video_augmentation, resolve=True)
    method_aug = OmegaConf.to_container(method.data.train.video_augmentation, resolve=True)
    method_aug.pop("geometry_consistent_spatial")
    assert method_aug == control_aug
    assert method.resume is None
    assert method.batch_size == 10
    assert method.gradient_accumulation_steps == 1
    assert method.num_epochs == 10
    assert method.max_steps is None
    assert method.learning_rate == 1.0e-4
    assert method.model.get("mask_enabled", False) is False
    assert "lambda_mask" not in method.model.loss
    assert method.model.geometric_effect.enabled is True
    assert method.model.geometric_effect.teacher.enable_3d is True
    assert method.model.geometric_effect.loss_weight == 0.02
    assert method.data.train.video_augmentation.geometry_consistent_spatial is True
    assert list(method.data.train.video_augmentation.random_resized_crop.scale) == [0.92, 1.0]
    assert method.data.train.video_augmentation.rotate.degrees == 8.0


def test_paper_matched_launcher_uses_raw_init_not_released_policy():
    launcher = (
        REPO_ROOT / "scripts/flux2/run_libero_geoeffect_paper_matched_10epoch_8gpu.sh"
    ).read_text(encoding="utf-8")

    assert "NUM_EPOCHS=10" in launcher
    assert "EXPECTED_STEPS=34720" in launcher
    assert '"batch_size=10"' in launcher
    assert '"max_steps=null"' in launcher
    assert '"resume=null"' in launcher
    assert "action_dit_flux2_4b_libero_init.pt" in launcher
    assert "resume=${RELEASE_MODEL}" not in launcher


def test_2d_attribution_arm_keeps_the_paper_recipe_and_parameter_width():
    control = _compose("libero_flux2_klein_4b_base_imagewam")
    method = _compose(
        "libero_flux2_klein_4b_geoeffect_2d_paper_matched_imagewam",
        geoeffect=True,
        geometry=False,
    )
    for dotted in (
        "batch_size",
        "num_epochs",
        "max_steps",
        "learning_rate",
        "gradient_accumulation_steps",
        "data.train.context_len",
        "data.train.qwen_context_len",
        "data.train.num_frames",
        "model.action_dit_config",
    ):
        assert OmegaConf.select(control, dotted) == OmegaConf.select(method, dotted), dotted
    control_aug = OmegaConf.to_container(control.data.train.video_augmentation, resolve=True)
    method_aug = OmegaConf.to_container(method.data.train.video_augmentation, resolve=True)
    method_aug.pop("geometry_consistent_spatial")
    assert method_aug == control_aug
    assert method.model.geometric_effect.teacher.enable_3d is False
    assert method.model.geometric_effect.alignment.hidden_dim == 256
    assert method.data.train.processor.geometry_required is False
    assert method.data.train.processor.geometry_sidecar_dir is None
    assert method.resume is None


def test_teacher_free_arm_keeps_exact_paper_data_and_optimizer_recipe():
    control = _compose("libero_flux2_klein_4b_base_imagewam")
    method = _compose(
        "libero_flux2_klein_4b_geoeffect_direct_paper_matched_imagewam"
    )
    for dotted in (
        "batch_size",
        "num_workers",
        "num_epochs",
        "max_steps",
        "learning_rate",
        "gradient_accumulation_steps",
        "data.train.context_len",
        "data.train.qwen_context_len",
        "data.train.num_frames",
        "data.train.video_augmentation",
        "data.train.processor.train_transforms",
        "model.action_dit_config",
    ):
        assert OmegaConf.select(control, dotted) == OmegaConf.select(method, dotted), dotted
    effect = method.model.geometric_effect
    assert effect.supervision_mode == "direct_alignment"
    assert effect.effect_dim == 12
    assert "teacher" not in effect
    assert effect.alignment.edit_weight == 0.0
    assert effect.alignment.action_weight == 0.0
    assert effect.alignment.agreement_weight == 0.5
    assert method.data.train.processor.get("mask_sidecar_dir") is None
    assert method.data.train.processor.get("geometry_sidecar_dir") is None
    assert method.resume is None
