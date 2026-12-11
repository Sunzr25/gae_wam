import hashlib
import json
from pathlib import Path

from scripts.analysis.compare_robotwin_geoeffect_scaleup15_step2500 import compare


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def test_real_protocol_is_bound_to_the_preregistered_scaleup_panel():
    protocol_path = (
        REPOSITORY_ROOT
        / "configs/eval/robotwin_geoeffect_step2500_scaleup15_closed_loop_v1.json"
    )
    parent_path = REPOSITORY_ROOT / "configs/eval/robotwin_geoeffect_scaleup_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    parent = json.loads(parent_path.read_text(encoding="utf-8"))

    assert protocol["status"] == "preregistered_before_run"
    assert protocol["parent_scaleup_protocol_sha256"] == hashlib.sha256(
        parent_path.read_bytes()
    ).hexdigest()
    assert protocol["task_panel"]["all_15"] == parent["development_15"][
        "task_names"
    ]
    assert set(protocol["task_panel"]["trained_5"]).isdisjoint(
        protocol["task_panel"]["zero_shot_10"]
    )
    assert set(protocol["task_panel"]["trained_5"]) | set(
        protocol["task_panel"]["zero_shot_10"]
    ) == set(protocol["task_panel"]["all_15"])


def test_comparator_requires_and_reports_exact_matched_seeds(tmp_path: Path):
    tasks = [f"task_{index}" for index in range(15)]
    trained = tasks[:5]
    zero_shot = tasks[5:]
    episodes_per_task = 2
    parent_path = tmp_path / "parent.json"
    _write_json(parent_path, {"development_15": {"task_names": tasks}})

    image_checkpoint = (tmp_path / "image.pt").resolve()
    geoeffect_checkpoint = (tmp_path / "geoeffect.pt").resolve()
    protocol_path = tmp_path / "protocol.json"
    protocol = {
        "format": "robotwin_geoeffect_step2500_scaleup15_closed_loop_v1",
        "status": "preregistered_before_run",
        "parent_scaleup_protocol": str(parent_path),
        "parent_scaleup_protocol_sha256": hashlib.sha256(
            parent_path.read_bytes()
        ).hexdigest(),
        "checkpoint_source": {
            "optimizer_step": 2500,
            "training_task_names": trained,
            "arms": {
                "imagewam": {"path": str(image_checkpoint)},
                "geoeffect_imagewam": {"path": str(geoeffect_checkpoint)},
            },
        },
        "task_panel": {
            "all_15": tasks,
            "trained_5": trained,
            "zero_shot_10": zero_shot,
        },
        "seed_selection": {"reads_policy_outputs": False},
        "replay_contract": {"required_exact_seed_fraction": 1.0},
        "evaluation_contract": {
            "episodes_per_task": episodes_per_task,
            "model_seed": 42,
            "action_horizon": 16,
            "replan_steps": 16,
            "num_inference_steps": 10,
            "camera_layout": "compact_288x256",
        },
    }
    _write_json(protocol_path, protocol)

    seed_manifest_path = tmp_path / "seeds.json"
    seed_tasks = {}
    for index, task in enumerate(tasks):
        seeds = [1000 + 10 * index, 1001 + 10 * index]
        seed_tasks[task] = {
            "accepted": [
                {"seed": seed, "instructions": {"unseen": f"instruction {seed}"}}
                for seed in seeds
            ]
        }
    _write_json(
        seed_manifest_path,
        {
            "format": "robotwin_expert_eval_seed_manifest_v1",
            "status": "frozen",
            "selection_reads_policy_outputs": False,
            "task_config": "demo_clean",
            "episodes_per_task": episodes_per_task,
            "task_order": tasks,
            "tasks": seed_tasks,
        },
    )
    seed_sha = hashlib.sha256(seed_manifest_path.read_bytes()).hexdigest()

    summary_paths = {}
    for arm, checkpoint in (
        ("imagewam", image_checkpoint),
        ("geoeffect_imagewam", geoeffect_checkpoint),
    ):
        summary_path = tmp_path / arm / "summary.json"
        per_task = []
        for task_index, task in enumerate(tasks):
            seeds = [record["seed"] for record in seed_tasks[task]["accepted"]]
            successes = [True, arm == "geoeffect_imagewam" and task_index == 0]
            receipt = summary_path.parent / task / "episode_end_states.jsonl"
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(
                "".join(
                    json.dumps({"seed": seed, "success": success}) + "\n"
                    for seed, success in zip(seeds, successes, strict=True)
                ),
                encoding="utf-8",
            )
            per_task.append(
                {
                    "task_name": task,
                    "clean_success_rate": sum(successes) / len(successes),
                    "random_success_rate": None,
                }
            )
        _write_json(
            summary_path,
            {
                "contract": {
                    "checkpoint": str(checkpoint),
                    "seed": 42,
                    "eval_num_episodes": episodes_per_task,
                    "instruction_type": "unseen",
                    "action_horizon": 16,
                    "replan_steps": 16,
                    "num_inference_steps": 10,
                    "robotwin_camera_layout": "compact_288x256",
                    "eval_seed_manifest": str(seed_manifest_path.resolve()),
                    "eval_seed_manifest_sha256": seed_sha,
                    "task_configs": {"clean": "demo_clean"},
                },
                "phases": ["clean"],
                "per_task": per_task,
                "overall": {},
            },
        )
        summary_paths[arm] = summary_path

    report = compare(
        protocol_path=protocol_path,
        seed_manifest_path=seed_manifest_path,
        summary_paths=summary_paths,
    )
    assert report["status"] == "COMPLETE"
    assert report["all_15"]["episode_count_per_arm"] == 30
    assert report["all_15"]["imagewam_successes"] == 15
    assert report["all_15"]["geoeffect_successes"] == 16
    assert report["all_15"]["paired_micro_success_delta"] == 1 / 30
    assert report["trained_5"]["geoeffect_wins"] == 1
    assert report["zero_shot_10"]["geoeffect_wins"] == 0
    assert report["per_task"][tasks[0]]["partition"] == "trained_5"
    assert report["per_task"][tasks[-1]]["partition"] == "zero_shot_10"
