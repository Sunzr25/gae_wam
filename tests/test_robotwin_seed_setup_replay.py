from __future__ import annotations

from pathlib import Path

from scripts.analysis.build_robotwin_expert_seed_manifest import (
    _is_fatal_infrastructure_exception,
    _run_setup_replay_checks,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class _UnstableScene(RuntimeError):
    pass


class _FakeTask:
    def __init__(self, *, unstable_on_call: int | None = None) -> None:
        self.unstable_on_call = unstable_on_call
        self.setup_calls: list[dict[str, object]] = []
        self.close_calls = 0

    def setup_demo(self, **kwargs: object) -> None:
        self.setup_calls.append(kwargs)
        if len(self.setup_calls) == self.unstable_on_call:
            raise _UnstableScene("synthetic unstable reset")

    def close_env(self) -> None:
        self.close_calls += 1


def test_setup_replay_accepts_only_after_all_exact_seed_setups() -> None:
    task = _FakeTask()

    failure = _run_setup_replay_checks(
        task=task,
        task_args={"task_config": "demo_randomized"},
        episode_idx=7,
        seed=7_100_002,
        checks=2,
        unstable_error_type=_UnstableScene,
    )

    assert failure is None
    assert task.close_calls == 2
    assert [call["seed"] for call in task.setup_calls] == [7_100_002, 7_100_002]
    assert [call["now_ep_num"] for call in task.setup_calls] == [7, 7]


def test_setup_replay_rejects_seed_on_later_unstable_reset() -> None:
    task = _FakeTask(unstable_on_call=2)

    failure = _run_setup_replay_checks(
        task=task,
        task_args={},
        episode_idx=1,
        seed=7_100_002,
        checks=2,
        unstable_error_type=_UnstableScene,
    )

    assert failure is not None
    assert failure["category"] == "setup_replay_unstable"
    assert failure["setup_replay_index"] == 2
    assert failure["seed"] == 7_100_002
    assert task.close_calls == 2


def test_planner_initialization_failures_are_fatal_infrastructure() -> None:
    assert _is_fatal_infrastructure_exception(
        RuntimeError("CUDA kernel build failed with error code 6"),
        "Warp NVRTC compilation error 6: NVRTC_ERROR_COMPILATION",
    )
    assert _is_fatal_infrastructure_exception(
        AttributeError("'Robot' object has no attribute 'left_planner'"),
        "",
    )
    assert not _is_fatal_infrastructure_exception(
        RuntimeError("target_pose cannot be None for move action."),
        "",
    )


def test_seed_selector_launcher_isolates_warp_cache_per_gpu() -> None:
    launcher = (
        REPO_ROOT
        / "scripts/data/prepare_robotwin_geoeffect_nomask_continuation_100ep_seeds_8gpu.sh"
    ).read_text(encoding="utf-8")
    assert 'warp_cache="${WARP_CACHE_ROOT}/${phase}/gpu-${GPU_IDS[offset]}"' in launcher
    assert 'WARP_CACHE_PATH="${warp_cache}"' in launcher
