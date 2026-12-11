import json
from pathlib import Path

from scripts.data.audit_robotwin_geoeffect_scaleup_readiness import (
    EXISTING_SIDECAR_TASKS,
    TARGET_POLICY,
    _protocol_tasks,
    _static_target_contract,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_scaleup_protocol_task_indices_names_and_partition_are_frozen():
    protocol = json.loads(
        (
            REPOSITORY_ROOT
            / "configs/eval/robotwin_geoeffect_scaleup_v1.json"
        ).read_text(encoding="utf-8")
    )
    indices, names, new_indices = _protocol_tasks(protocol)
    assert len(indices) == len(names) == 15
    assert set(indices) - new_indices == EXISTING_SIDECAR_TASKS
    assert len(new_indices) == 10


def test_every_scaleup_task_has_target_only_actor_semantics():
    protocol = json.loads(
        (
            REPOSITORY_ROOT
            / "configs/eval/robotwin_geoeffect_scaleup_v1.json"
        ).read_text(encoding="utf-8")
    )
    _, names, _ = _protocol_tasks(protocol)
    for name in names:
        contract = _static_target_contract(name)
        assert contract["status"] == "PASS"
        assert contract["policy"] == TARGET_POLICY
        assert contract["actor_attributes"]
        assert contract["excludes_robot_and_gripper_by_renderer_id_construction"]


def test_scaleup_training_exposure_and_scheduler_are_fixed():
    protocol = json.loads(
        (
            REPOSITORY_ROOT
            / "configs/eval/robotwin_geoeffect_scaleup_v1.json"
        ).read_text(encoding="utf-8")
    )
    training = protocol["training"]
    assert training["development_total_optimizer_steps"] == 5 * training[
        "development_optimizer_steps_per_epoch"
    ]
    assert training["development_checkpoint_steps"] == [454, 908, 1362, 1816, 2270]
    assert training["primary_checkpoint_step"] == 2270
    assert training["development_warmup_steps"] == int(2270 * 0.05)
    assert training["full_clean_warmup_steps"] == int(6440 * 0.05)
    assert protocol["evaluation"]["development"]["phases"] == ["clean", "random"]
    assert protocol["evaluation"]["final"]["phases"] == ["clean", "random"]


def test_scaleup_full_sidecar_protocol_matches_parent_task_set():
    parent = json.loads(
        (
            REPOSITORY_ROOT
            / "configs/eval/robotwin_geoeffect_scaleup_v1.json"
        ).read_text(encoding="utf-8")
    )
    sidecars = json.loads(
        (
            REPOSITORY_ROOT
            / "configs/eval/robotwin_geoeffect_scaleup15_sidecars_v1.json"
        ).read_text(encoding="utf-8")
    )
    assert sidecars["format"] == "robotwin_geoeffect_scaleup_sidecars_v1"
    assert sidecars["dataset"]["task_indices"] == parent["development_15"][
        "task_indices"
    ]
    assert sidecars["dataset"]["task_names"] == parent["development_15"][
        "task_names"
    ]
    assert sidecars["dataset"]["expected_episodes"] == 15 * 50


def test_scheduler_compatibility_job_never_downloads_archives():
    compatibility = (
        REPOSITORY_ROOT
        / "scripts/data/run_robotwin_geoeffect_scaleup_compatibility_8gpu.sh"
    ).read_text(encoding="utf-8")
    downloader = (
        REPOSITORY_ROOT
        / "scripts/data/download_robotwin_geoeffect_scaleup_archives.sh"
    ).read_text(encoding="utf-8")
    assert "--download-missing" not in compatibility
    assert "--download-missing" in downloader
