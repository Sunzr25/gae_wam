from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.analysis.compare_target3d_paired_eval import _exact_mcnemar_p, compare_pair
from scripts.analysis.compare_target3d_reliability_eval import (
    compare_triplet,
    render_markdown as render_triplet_markdown,
)
from scripts.analysis.compare_target3d_threshold_sweep import (
    Candidate,
    compare_sweep,
    render_markdown as render_sweep_markdown,
)


def _write_run(
    root: Path,
    *,
    enabled: bool,
    successes: list[int],
    fingerprints: list[str],
    trial_start: int = 0,
) -> None:
    root.mkdir(parents=True)
    (root / "model_overrides.yaml").write_text(
        yaml.safe_dump(
            {
                "hidden_size": 64,
                "target_module": {"enabled": enabled, "mode": "target_3d"},
            }
        ),
        encoding="utf-8",
    )
    (root / "summary.json").write_text(
        json.dumps({"ckpt": "/tmp/shared/step_008000.pt"}), encoding="utf-8"
    )
    suite_dir = root / "libero_spatial"
    suite_dir.mkdir()
    trial_ids = list(range(trial_start, trial_start + len(fingerprints)))
    failures = sorted(set(trial_ids) - set(successes))
    result = {
        "task_suite": "libero_spatial",
        "task_id": 0,
        "task_description": "pick the target",
        "successes": len(successes),
        "total_episodes": len(fingerprints),
        "trial_start": trial_start,
        "trial_ids": trial_ids,
        "success_episodes": successes,
        "failure_episodes": failures,
        "evaluation_seed": 42,
        "initial_state_fingerprints": fingerprints,
        "duration": 10.0,
        "replan_latency": {"total_seen": 4, "measured": 2, "mean_ms": 3.0},
    }
    if enabled:
        result["target3d_diagnostics"] = {"replans": 4}
        result["episode_target3d_diagnostics"] = [
            {
                "replans": 2,
                "triangulation_fallback_fraction": {
                    "mean": 0.25,
                    "p50": 0.25,
                    "p95": 0.25,
                },
            }
            for _ in fingerprints
        ]
    (suite_dir / "gpu0_task0_results.json").write_text(
        json.dumps(result), encoding="utf-8"
    )


def test_compare_pair_validates_protocol_and_counts_discordant_trials(tmp_path):
    on_dir = tmp_path / "on"
    off_dir = tmp_path / "off"
    fingerprints = ["state-a", "state-b"]
    _write_run(on_dir, enabled=True, successes=[0, 1], fingerprints=fingerprints)
    _write_run(off_dir, enabled=False, successes=[0], fingerprints=fingerprints)
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("libero_spatial,0\n", encoding="utf-8")

    report = compare_pair(
        on_dir=on_dir,
        off_dir=off_dir,
        expected_task_file=task_file,
        expected_trials=2,
        bootstrap_samples=100,
    )

    assert report["status"] == "PASS"
    assert report["overall"]["on_success_rate"] == 1.0
    assert report["overall"]["off_success_rate"] == 0.5
    assert report["overall"]["on_only_success"] == 1
    assert report["overall"]["off_only_success"] == 0
    assert report["target3d_on_diagnostics"]["all"]["replans"] == 4


def test_exact_mcnemar_supports_large_discordant_counts_without_overflow():


    value = _exact_mcnemar_p(569, 574)
    assert 0.90 < value < 0.91


def test_compare_pair_supports_nonzero_absolute_trial_start(tmp_path):
    on_dir = tmp_path / "on"
    off_dir = tmp_path / "off"
    fingerprints = ["state-d", "state-e"]
    _write_run(
        on_dir,
        enabled=True,
        successes=[3, 4],
        fingerprints=fingerprints,
        trial_start=3,
    )
    _write_run(
        off_dir,
        enabled=False,
        successes=[3],
        fingerprints=fingerprints,
        trial_start=3,
    )
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("libero_spatial,0\n", encoding="utf-8")

    report = compare_pair(
        on_dir=on_dir,
        off_dir=off_dir,
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=3,
        bootstrap_samples=100,
    )

    assert report["protocol"]["trial_ids"] == [3, 4]
    assert [record["trial"] for record in report["trials"]] == [3, 4]


def _write_triplet_run(
    root: Path,
    *,
    target_enabled: bool,
    reliability_enabled: bool,
    successes: list[int],
    fingerprints: list[str],
    reliability_low: float = 0.20,
    reliability_high: float = 0.65,
) -> None:
    root.mkdir(parents=True)
    (root / "model_overrides.yaml").write_text(
        yaml.safe_dump(
            {
                "hidden_size": 64,
                "target_module": {
                    "enabled": target_enabled,
                    "mode": "target_3d",
                    "target_reliability_gate_enabled": reliability_enabled,
                    "target_reliability_low": reliability_low,
                    "target_reliability_high": reliability_high,
                    "target_reliability_floor": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "summary.json").write_text(
        json.dumps({"ckpt": "/tmp/shared/step_008000.pt"}), encoding="utf-8"
    )
    suite_dir = root / "libero_spatial"
    suite_dir.mkdir()
    trial_ids = [3, 4]
    result = {
        "task_suite": "libero_spatial",
        "task_id": 0,
        "task_description": "pick the target",
        "successes": len(successes),
        "total_episodes": 2,
        "trial_start": 3,
        "trial_ids": trial_ids,
        "success_episodes": successes,
        "failure_episodes": sorted(set(trial_ids) - set(successes)),
        "evaluation_seed": 42,
        "initial_state_fingerprints": fingerprints,
        "duration": 10.0,
        "replan_latency": {"total_seen": 4, "measured": 2, "mean_ms": 3.0},
    }
    if target_enabled:
        result["target3d_diagnostics"] = {"replans": 4}
        result["episode_target3d_diagnostics"] = [
            {
                "replans": 2,
                "target_reliability_gain_mean": {
                    "mean": 0.5 if reliability_enabled else 1.0,
                    "p50": 0.5 if reliability_enabled else 1.0,
                    "p95": 0.5 if reliability_enabled else 1.0,
                },
            }
            for _ in fingerprints
        ]
    (suite_dir / "gpu0_task0_results.json").write_text(
        json.dumps(result), encoding="utf-8"
    )


def test_compare_reliability_triplet_validates_switches_and_heldout_states(tmp_path):
    fingerprints = ["state-d", "state-e"]
    off_dir = tmp_path / "off"
    v2_dir = tmp_path / "v2"
    rg_dir = tmp_path / "rg"
    _write_triplet_run(
        off_dir,
        target_enabled=False,
        reliability_enabled=False,
        successes=[3],
        fingerprints=fingerprints,
    )
    _write_triplet_run(
        v2_dir,
        target_enabled=True,
        reliability_enabled=False,
        successes=[3],
        fingerprints=fingerprints,
    )
    _write_triplet_run(
        rg_dir,
        target_enabled=True,
        reliability_enabled=True,
        successes=[3, 4],
        fingerprints=fingerprints,
    )
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("libero_spatial,0\n", encoding="utf-8")

    report = compare_triplet(
        off_dir=off_dir,
        v2_dir=v2_dir,
        rg_dir=rg_dir,
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=3,
        bootstrap_samples=100,
    )

    assert report["status"] == "PASS"
    assert report["protocol"]["trial_ids"] == [3, 4]
    assert report["comparisons"]["rg_vs_v2"]["left_only_success"] == 1
    assert report["comparisons"]["rg_vs_off"]["delta_percentage_points"] == 50.0
    assert report["diagnostics"]["rg"][
        "target_reliability_gain_mean_replan_weighted_mean"
    ] == 0.5


def test_compare_reliability_triplet_supports_v3_display_labels(tmp_path):
    fingerprints = ["state-d", "state-e"]
    off_dir = tmp_path / "off"
    v2_dir = tmp_path / "ungated"
    rg_dir = tmp_path / "v3"
    _write_triplet_run(
        off_dir,
        target_enabled=False,
        reliability_enabled=False,
        successes=[3],
        fingerprints=fingerprints,
    )
    _write_triplet_run(
        v2_dir,
        target_enabled=True,
        reliability_enabled=False,
        successes=[3],
        fingerprints=fingerprints,
    )
    _write_triplet_run(
        rg_dir,
        target_enabled=True,
        reliability_enabled=True,
        successes=[3, 4],
        fingerprints=fingerprints,
    )
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("libero_spatial,0\n", encoding="utf-8")

    report = compare_triplet(
        off_dir=off_dir,
        v2_dir=v2_dir,
        rg_dir=rg_dir,
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=3,
        bootstrap_samples=100,
        display_labels={
            "off": "Target3D off",
            "v2": "V3 ungated",
            "rg": "V3 reliability-routed",
        },
        report_title="Target3D-v3 held-out evaluation",
    )
    markdown = render_triplet_markdown(report)

    assert markdown.startswith("# Target3D-v3 held-out evaluation")
    assert "V3 reliability-routed vs V3 ungated" in markdown
    assert report["comparisons"]["rg_vs_v2"]["left"] == "rg"


def test_compare_threshold_sweep_validates_only_registered_model_differences(tmp_path):
    fingerprints = ["state-d", "state-e"]
    off_dir = tmp_path / "off"
    aggressive_dir = tmp_path / "aggressive"
    default_dir = tmp_path / "default"
    conservative_dir = tmp_path / "conservative"
    _write_triplet_run(
        off_dir,
        target_enabled=False,
        reliability_enabled=False,
        successes=[3],
        fingerprints=fingerprints,
        reliability_low=0.25,
        reliability_high=0.60,
    )
    _write_triplet_run(
        aggressive_dir,
        target_enabled=True,
        reliability_enabled=True,
        successes=[3, 4],
        fingerprints=fingerprints,
        reliability_low=0.20,
        reliability_high=0.55,
    )
    _write_triplet_run(
        default_dir,
        target_enabled=True,
        reliability_enabled=True,
        successes=[3],
        fingerprints=fingerprints,
        reliability_low=0.25,
        reliability_high=0.60,
    )
    _write_triplet_run(
        conservative_dir,
        target_enabled=True,
        reliability_enabled=True,
        successes=[],
        fingerprints=fingerprints,
        reliability_low=0.30,
        reliability_high=0.65,
    )
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("libero_spatial,0\n", encoding="utf-8")

    report = compare_sweep(
        off_dir=off_dir,
        candidates=[
            Candidate("aggressive", 0.20, 0.55, aggressive_dir),
            Candidate("default", 0.25, 0.60, default_dir),
            Candidate("conservative", 0.30, 0.65, conservative_dir),
        ],
        default_label="default",
        expected_task_file=task_file,
        expected_trials=2,
        expected_trial_start=3,
        bootstrap_samples=100,
    )
    markdown = render_sweep_markdown(report)

    assert report["status"] == "PASS"
    assert report["protocol"]["episodes_per_mode"] == 2
    assert report["candidates"]["aggressive"]["vs_off"][
        "delta_percentage_points"
    ] == 50.0
    assert report["pairwise_vs_default"]["conservative"][
        "delta_percentage_points"
    ] == -50.0
    assert "not a final held-out success-rate claim" in markdown
