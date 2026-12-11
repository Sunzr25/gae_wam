import importlib.util
import hashlib
import json
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "compare_robotwin_geoeffect_image_dual.py"
)
SPEC = importlib.util.spec_from_file_location("compare_robotwin_dual", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

TASKS = [
    "adjust_bottle",
    "beat_block_hammer",
    "handover_block",
    "open_microwave",
    "scan_object",
]


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _protocol(path: Path) -> None:
    _write(
        path,
        {
            "format": "robotwin_geoeffect_threeway_checkpoint_gate_v1",
            "training": {"steps": 30000, "stop_after_steps": 2500},
            "closed_loop_evaluation": {
                "episodes_per_task": 20,
                "seed": 42,
                "action_horizon": 16,
                "replan_steps": 16,
                "num_inference_steps": 10,
                "camera_layout": "compact_288x256",
                "minimum_matched_fraction_per_task": 0.75,
            },
        },
    )


def _endpoint(path: Path, offset: float) -> None:
    _write(
        path,
        {
            "selection_strategy": "geometry_eligible_mask_visual_hull",
            "mask_provider": "none",
            "num_samples": 128,
            "heldout_indices": list(range(128)),
            "selection_seed": 42,
            "num_inference_steps": 10,
            "calibrated_geometry": "required",
            "metrics": {"rgb_psnr": 30.0 + offset, "rgb_ssim": 0.90 + offset},
        },
    )


def _summary(
    path: Path,
    flip_index: int | None = None,
    *,
    seed_manifest: Path | None = None,
    changed_task_seed: tuple[str, int] | None = None,
) -> None:
    manifest_sha256 = (
        None
        if seed_manifest is None
        else hashlib.sha256(seed_manifest.read_bytes()).hexdigest()
    )
    _write(
        path,
        {
            "contract": {
                "checkpoint": f"/tmp/{path.parent.name}.pt",
                "seed": 42,
                "eval_num_episodes": 20,
                "instruction_type": "unseen",
                "action_horizon": 16,
                "replan_steps": 16,
                "num_inference_steps": 10,
                "robotwin_camera_layout": "compact_288x256",
                "eval_seed_manifest": (
                    None if seed_manifest is None else str(seed_manifest.resolve())
                ),
                "eval_seed_manifest_sha256": manifest_sha256,
                "task_configs": {"clean": "demo_clean"},
            },
            "phases": ["clean"],
            "per_task": [
                {"task_name": task, "clean_success_rate": 0.5} for task in TASKS
            ],
        },
    )
    for task in TASKS:
        rows = []
        for index in range(20):
            success = index % 2 == 0
            if flip_index is not None and index == flip_index:
                success = not success
            seed = 4300000 + index
            if changed_task_seed == (task, index):
                seed += 1000
            rows.append(json.dumps({"seed": seed, "success": success}))
        episode_path = path.parent / task / "episode_end_states.jsonl"
        episode_path.parent.mkdir(parents=True, exist_ok=True)
        episode_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_dual_comparison_uses_exact_seed_pairs(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    image_endpoint = tmp_path / "image" / "endpoint.json"
    effect_endpoint = tmp_path / "effect" / "endpoint.json"
    image_summary = tmp_path / "image" / "summary.json"
    effect_summary = tmp_path / "effect" / "summary.json"
    _protocol(protocol)
    _endpoint(image_endpoint, 0.0)
    _endpoint(effect_endpoint, 0.01)
    _summary(image_summary)
    _summary(effect_summary, flip_index=1)

    report = MODULE.compare(
        protocol,
        {"imagewam": image_endpoint, "geoeffect_imagewam": effect_endpoint},
        {"imagewam": image_summary, "geoeffect_imagewam": effect_summary},
    )
    assert report["endpoint"]["geoeffect_minus_imagewam"]["rgb_psnr"] \
        == pytest.approx(0.01)
    closed_loop = report["closed_loop"]
    assert closed_loop["matched_count"] == 100
    assert closed_loop["geoeffect_wins"] == 5
    assert closed_loop["geoeffect_losses"] == 0
    assert closed_loop["paired_success_delta"] == pytest.approx(0.05)


def test_dual_comparison_rejects_endpoint_selection_drift(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    image_endpoint = tmp_path / "image" / "endpoint.json"
    effect_endpoint = tmp_path / "effect" / "endpoint.json"
    image_summary = tmp_path / "image" / "summary.json"
    effect_summary = tmp_path / "effect" / "summary.json"
    _protocol(protocol)
    _endpoint(image_endpoint, 0.0)
    _endpoint(effect_endpoint, 0.01)
    changed = json.loads(effect_endpoint.read_text(encoding="utf-8"))
    changed["heldout_indices"][-1] = 999
    _write(effect_endpoint, changed)
    _summary(image_summary)
    _summary(effect_summary)
    with pytest.raises(ValueError, match="Endpoint contract drift"):
        MODULE.compare(
            protocol,
            {"imagewam": image_endpoint, "geoeffect_imagewam": effect_endpoint},
            {"imagewam": image_summary, "geoeffect_imagewam": effect_summary},
        )


def _seed_manifest(path: Path) -> None:
    _write(
        path,
        {
            "format": "robotwin_expert_eval_seed_manifest_v1",
            "status": "frozen",
            "task_config": "demo_clean",
            "episodes_per_task": 20,
            "task_order": TASKS,
            "tasks": {
                task: {
                    "accepted": [
                        {
                            "episode_idx": index,
                            "seed": 4300000 + index,
                            "instructions": {"unseen": f"instruction {index}"},
                        }
                        for index in range(20)
                    ]
                }
                for task in TASKS
            },
        },
    )


def test_dual_comparison_enforces_frozen_seed_manifest(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    manifest = tmp_path / "seeds.json"
    image_endpoint = tmp_path / "image" / "endpoint.json"
    effect_endpoint = tmp_path / "effect" / "endpoint.json"
    image_summary = tmp_path / "image" / "summary.json"
    effect_summary = tmp_path / "effect" / "summary.json"
    _protocol(protocol)
    _seed_manifest(manifest)
    _endpoint(image_endpoint, 0.0)
    _endpoint(effect_endpoint, 0.01)
    _summary(image_summary, seed_manifest=manifest)
    _summary(effect_summary, flip_index=1, seed_manifest=manifest)

    report = MODULE.compare(
        protocol,
        {"imagewam": image_endpoint, "geoeffect_imagewam": effect_endpoint},
        {"imagewam": image_summary, "geoeffect_imagewam": effect_summary},
        seed_manifest_path=manifest,
    )
    assert report["closed_loop"]["matched_count"] == 100
    assert report["closed_loop"]["frozen_seed_manifest"]["sha256"] \
        == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert all(
        row["matched_fraction"] == 1.0
        for row in report["closed_loop"]["per_task"].values()
    )


def test_dual_comparison_rejects_frozen_seed_substitution(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    manifest = tmp_path / "seeds.json"
    image_endpoint = tmp_path / "image" / "endpoint.json"
    effect_endpoint = tmp_path / "effect" / "endpoint.json"
    image_summary = tmp_path / "image" / "summary.json"
    effect_summary = tmp_path / "effect" / "summary.json"
    _protocol(protocol)
    _seed_manifest(manifest)
    _endpoint(image_endpoint, 0.0)
    _endpoint(effect_endpoint, 0.01)
    _summary(image_summary, seed_manifest=manifest)
    _summary(
        effect_summary,
        seed_manifest=manifest,
        changed_task_seed=("open_microwave", 0),
    )

    with pytest.raises(ValueError, match="exact frozen seeds"):
        MODULE.compare(
            protocol,
            {"imagewam": image_endpoint, "geoeffect_imagewam": effect_endpoint},
            {"imagewam": image_summary, "geoeffect_imagewam": effect_summary},
            seed_manifest_path=manifest,
        )
