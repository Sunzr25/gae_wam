import os
from pathlib import Path
import subprocess
import uuid

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    REPO_ROOT
    / "scripts/flux2/run_target3d_v55_fixed_batch_diagnostic.sh"
)
V55_TASK = (
    "libero_flux2_klein_4b_target3d_v55_xyz_adapter_"
    "warmstart_smoke_imagewam"
)


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def _fixture(tmp_path: Path):
    argument_log = tmp_path / "python-arguments.txt"
    fake_python = tmp_path / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$@\" > \"${ARGUMENT_LOG}\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    flux2 = tmp_path / "flux2"
    flux2.mkdir()
    data = tmp_path / "data"
    for relative in (
        "flux2_qwen3_cache_4b_len512",
        "libero_sam3_masks_v2_3_final/merged",
        "libero_target_geometry_v1_pseudo",
        "libero_spatial_no_noops_lerobot",
        "libero_object_no_noops_lerobot",
        "libero_goal_no_noops_lerobot",
        "libero_10_no_noops_lerobot",
    ):
        (data / relative).mkdir(parents=True)

    models = tmp_path / "models"
    (models / "qwen/Qwen3-4B").mkdir(parents=True)
    _touch(
        models
        / "flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors"
    )
    _touch(models / "flux2/FLUX.2-dev/ae.safetensors")
    _touch(models / "action_dit_flux2_4b_libero_init.pt")

    runs = tmp_path / "runs"
    _touch(
        runs
        / "warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json"
    )
    base_checkpoint = _touch(tmp_path / "base.pt")
    target_checkpoint = _touch(tmp_path / "target.pt")
    output = Path(
        "/tmp"
    ) / f"target3d-v55-pytest-{uuid.uuid4().hex}"

    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "ARGUMENT_LOG": str(argument_log),
        "FLUX2_SRC": str(flux2),
        "DATA_ROOT": str(data),
        "MODEL_ROOT": str(models),
        "RUN_ROOT": str(runs),
        "BASE_CKPT": str(base_checkpoint),
        "TARGET_COMPONENT_CKPT": str(target_checkpoint),
        "DIAG_OUTPUT": str(output),
        "DIAG_PLAN_ONLY": "true",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    for key in (
        "WORLD_SIZE",
        "LOCAL_RANK",
        "RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        env.pop(key, None)
    return env, argument_log, output


def _run(env, **updates):
    resolved = {
        **env,
        **{key: str(value) for key, value in updates.items()},
    }
    return subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=REPO_ROOT,
        env=resolved,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def test_plan_composes_full_v55_fixed_batch_contract_without_training(
    tmp_path: Path,
) -> None:
    env, argument_log, output = _fixture(tmp_path)

    result = _run(env)

    assert result.returncode == 0, result.stdout
    assert "Hydra composition validated; no training was started" in result.stdout
    assert "deepspeed=disabled" in result.stdout
    assert not output.exists()
    arguments = argument_log.read_text(encoding="utf-8").splitlines()
    assert arguments[:4] == ["scripts/train.py", "--cfg", "job", "--resolve"]
    assert f"task={V55_TASK}" in arguments
    assert "max_steps=20" in arguments
    assert "save_every=0" in arguments
    assert "eval_every=0" in arguments
    assert "model.target_module.target_action_interface=explicit_xyz_late_adapter_v1" in arguments
    assert "model.target_module.target_action_supervision_scope=geometry_valid" in arguments
    assert "model.target_module.target_action_require_triangulated_reference=true" in arguments
    assert "model.target_module.target_action_xyz_continuous_quality_enabled=true" in arguments
    assert "model.target_module.target_action_shuffled_every=1" in arguments
    assert "model.target_module.target_action_xyz_pair_ranking_enabled=true" in arguments
    assert "model.target_module.target_action_xyz_local_reference_training_enabled=true" in arguments
    assert "model.target_module.teacher_reference_enabled=true" in arguments
    assert "model.target_module.semantic_reliability_enabled=true" in arguments
    assert "model.target_module.target_geometry_global_masked_mean_enabled=true" in arguments
    assert "model.target_module.temporal_reference_mode=fuse" in arguments
    assert "model.target_module.temporal_bridge_curriculum_enabled=true" in arguments
    assert "model.target_module.temporal_curriculum_current_only_fraction=0.15" in arguments
    assert "model.target_module.temporal_curriculum_both_valid_fraction=0.20" in arguments
    assert "model.target_module.temporal_curriculum_bridge_fraction=0.65" in arguments
    assert "model.target_module.temporal_history_confidence_enabled=true" in arguments
    assert "model.target_module.predict_future_tokens=false" in arguments
    assert not any("accelerate" in argument.lower() for argument in arguments)
    assert not any("deepspeed" in argument.lower() for argument in arguments)


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        (
            {"DIAG_TASK": "libero_flux2_klein_4b_target3d_v54_imagewam"},
            "must remain the audited V5.5 task",
        ),
        (
            {"DIAG_OUTPUT": "/tmp/target3d-v55-safe/../../escaped"},
            "must resolve under /tmp/target3d-v55-*",
        ),
        (
            {"DIAG_BATCH_SIZE": "1"},
            "so shuffled supervision is active",
        ),
        (
            {"DIAG_STEPS": "201"},
            "must be an integer in [1,200]",
        ),
        (
            {
                "DIAG_TEMPORAL_CURRENT_ONLY_FRACTION": "0.1",
                "DIAG_TEMPORAL_BOTH_VALID_FRACTION": "0.1",
                "DIAG_TEMPORAL_BRIDGE_FRACTION": "0.7",
            },
            "temporal curriculum fractions must sum to one",
        ),
        (
            {"DIAG_XYZ_PAIR_RANKING_WEIGHT": "0"},
            "DIAG_XYZ_PAIR_RANKING_WEIGHT must be a positive finite number",
        ),
        (
            {"WORLD_SIZE": "8"},
            "WORLD_SIZE must be 1",
        ),
        (
            {"BASE_CKPT": "/does/not/exist/base.pt"},
            "missing required file",
        ),
    ),
)
def test_preflight_fails_closed_before_python(
    tmp_path: Path,
    updates,
    message: str,
) -> None:
    env, argument_log, _ = _fixture(tmp_path)

    result = _run(env, **updates)

    assert result.returncode == 2, result.stdout
    assert message in result.stdout
    assert not argument_log.exists()


def test_script_hard_disables_checkpoints_and_distributed_launcher() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert "export IMAGEWAM_DEBUG_REPEAT_FIRST_BATCH=1" in text
    assert "export IMAGEWAM_DEBUG_FIXED_RNG_KEEP_TARGET_STEP=1" in text
    assert "export IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT=1" in text
    assert '"save_every=0"' in text
    assert "exec \"${RUN_ENV[@]}\" \"${PYTHON_BIN}\" scripts/train.py" in text
    assert "accelerate launch" not in text
    assert "torchrun" not in text
