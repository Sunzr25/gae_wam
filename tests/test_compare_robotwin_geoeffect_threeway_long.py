import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "compare_robotwin_geoeffect_threeway_long.py"
)
SPEC = importlib.util.spec_from_file_location("compare_robotwin_long", MODULE_PATH)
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


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _protocol(path: Path) -> None:
    _write_json(
        path,
        {
            "format": "robotwin_geoeffect_threeway_long_v1",
            "closed_loop_evaluation": {
                "minimum_matched_fraction_per_task": 0.75
            },
        },
    )


def _endpoint(path: Path, *, offset: float) -> None:
    _write_json(
        path,
        {
            "selection_strategy": "geometry_eligible_mask_visual_hull",
            "mask_provider": "none",
            "num_samples": 128,
            "heldout_indices": list(range(128)),
            "selection_seed": 42,
            "num_inference_steps": 10,
            "calibrated_geometry": "required",
            "metrics": {"rgb_psnr": 30.0 + offset, "rgb_ssim": 0.9 + offset},
        },
    )


def _summary(path: Path, *, seed_offset: int = 0, flip_seed: int | None = None) -> None:
    _write_json(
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
            seed = 4300000 + index + seed_offset
            success = index % 2 == 0
            if flip_seed is not None and index == flip_seed:
                success = not success
            rows.append(json.dumps({"seed": seed, "success": success}))
        episode_path = path.parent / task / "episode_end_states.jsonl"
        episode_path.parent.mkdir(parents=True, exist_ok=True)
        episode_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _inputs(tmp_path: Path) -> tuple[Path, dict[str, Path], dict[str, Path]]:
    protocol = tmp_path / "protocol.json"
    _protocol(protocol)
    endpoints = {}
    summaries = {}
    for index, name in enumerate(MODULE.ARM_NAMES):
        endpoints[name] = tmp_path / name / "endpoint.json"
        summaries[name] = tmp_path / name / "summary.json"
        _endpoint(endpoints[name], offset=index * 0.01)
        _summary(
            summaries[name],
            flip_seed=1 if name == "geoeffect_imagewam" else None,
        )
    return protocol, endpoints, summaries


def test_threeway_comparison_uses_exact_seed_pairs(tmp_path: Path) -> None:
    protocol, endpoints, summaries = _inputs(tmp_path)
    report = MODULE.compare(
        protocol_path=protocol,
        endpoint_paths=endpoints,
        summary_paths=summaries,
    )
    primary = report["closed_loop"]["primary_geoeffect_minus_mask"]
    assert primary["matched_count"] == 100
    assert primary["candidate_wins"] == 5
    assert primary["candidate_losses"] == 0
    assert primary["paired_success_delta"] == pytest.approx(0.05)
    assert report["endpoint"]["deltas"]["geoeffect_minus_mask"]["rgb_psnr"] \
        == pytest.approx(0.01)


def test_threeway_comparison_rejects_low_seed_overlap(tmp_path: Path) -> None:
    protocol, endpoints, summaries = _inputs(tmp_path)
    _summary(summaries["geoeffect_imagewam"], seed_offset=10)
    with pytest.raises(ValueError, match="Matched seed fraction"):
        MODULE.compare(
            protocol_path=protocol,
            endpoint_paths=endpoints,
            summary_paths=summaries,
        )


def test_threeway_comparison_rejects_endpoint_index_drift(tmp_path: Path) -> None:
    protocol, endpoints, summaries = _inputs(tmp_path)
    report = json.loads(endpoints["mask_imagewam"].read_text(encoding="utf-8"))
    report["heldout_indices"][-1] = 999
    _write_json(endpoints["mask_imagewam"], report)
    with pytest.raises(ValueError, match="heldout_indices"):
        MODULE.compare(
            protocol_path=protocol,
            endpoint_paths=endpoints,
            summary_paths=summaries,
        )
