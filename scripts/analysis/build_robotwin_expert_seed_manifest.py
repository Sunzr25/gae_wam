#!/usr/bin/env python3
"""Freeze policy-independent, expert-solvable RoboTwin evaluation seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROBOTWIN_ROOT = PROJECT_ROOT / "third_party" / "RoboTwin"
_FATAL_INFRASTRUCTURE_MARKERS = (
    "CUDA kernel build failed",
    "NVRTC_ERROR_COMPILATION",
    "'Robot' object has no attribute 'left_planner'",
    "'Robot' object has no attribute 'right_planner'",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _is_fatal_infrastructure_exception(exc: BaseException, traceback_text: str) -> bool:
    """Return whether continuing would only reuse a broken planner instance."""

    diagnostic = f"{type(exc).__name__}: {exc}\n{traceback_text}"
    return any(marker in diagnostic for marker in _FATAL_INFRASTRUCTURE_MARKERS)


def _configure_imports(robotwin_root: Path) -> None:
    root = robotwin_root.resolve()
    for path in (root, root / "script", root / "description" / "utils"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    os.chdir(root)


def _prepare_task_args(*, task_name: str, task_config: str) -> tuple[Any, dict[str, Any]]:
    from envs import CONFIGS_PATH
    from eval_policy import class_decorator, get_embodiment_config

    config_path = Path("task_config") / f"{task_config}.yml"
    args = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(args, dict):
        raise ValueError(f"Invalid RoboTwin task config: {config_path}")
    args["task_name"] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = "expert_seed_manifest"
    args["policy_name"] = "expert_seed_selector"
    args["eval_mode"] = True
    args["render_freq"] = 0
    args["eval_video_log"] = False

    embodiment_type = args.get("embodiment")
    with Path(CONFIGS_PATH, "_embodiment_config.yml").open(
        "r", encoding="utf-8"
    ) as handle:
        embodiment_types = yaml.safe_load(handle)
    with Path(CONFIGS_PATH, "_camera_config.yml").open(
        "r", encoding="utf-8"
    ) as handle:
        camera_config = yaml.safe_load(handle)

    def embodiment_file(name: str) -> str:
        value = embodiment_types[name]["file_path"]
        if value is None:
            raise ValueError(f"Embodiment {name!r} has no file_path.")
        return str(value)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = camera_config[head_camera_type]["h"]
    args["head_camera_w"] = camera_config[head_camera_type]["w"]
    if len(embodiment_type) == 1:
        args["left_robot_file"] = embodiment_file(embodiment_type[0])
        args["right_robot_file"] = embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = embodiment_file(embodiment_type[0])
        args["right_robot_file"] = embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError(f"Unexpected embodiment spec: {embodiment_type!r}")
    args["left_embodiment_config"] = get_embodiment_config(
        args["left_robot_file"]
    )
    args["right_embodiment_config"] = get_embodiment_config(
        args["right_robot_file"]
    )
    return class_decorator(task_name), args


def _close_env(task: Any) -> str | None:
    try:
        task.close_env()
    except Exception as exc:
        return repr(exc)
    return None


def _run_setup_replay_checks(
    *,
    task: Any,
    task_args: dict[str, Any],
    episode_idx: int,
    seed: int,
    checks: int,
    unstable_error_type: type[BaseException],
) -> dict[str, Any] | None:
    """Reject seeds whose scene cannot be initialized repeatedly."""

    for replay_index in range(1, checks + 1):
        failure: dict[str, Any] | None = None
        try:
            task.setup_demo(
                now_ep_num=episode_idx,
                seed=seed,
                is_test=True,
                **task_args,
            )
        except unstable_error_type as exc:
            failure = {
                "seed": seed,
                "category": "setup_replay_unstable",
                "setup_replay_index": replay_index,
                "exception": type(exc).__name__,
                "message": str(exc),
            }
        except Exception as exc:
            failure = {
                "seed": seed,
                "category": "setup_replay_exception",
                "setup_replay_index": replay_index,
                "exception": type(exc).__name__,
                "message": str(exc),
                "traceback_tail": traceback.format_exc().splitlines()[-12:],
            }

        cleanup_error = _close_env(task)
        if cleanup_error is not None:
            if failure is None:
                failure = {
                    "seed": seed,
                    "category": "setup_replay_cleanup_failure",
                    "setup_replay_index": replay_index,
                }
            failure["cleanup_error"] = cleanup_error
        if failure is not None:
            return failure
    return None


def _instructions_for_episode(
    *,
    task_name: str,
    episode_info: dict[str, Any],
    seed: int,
    instruction_seed: int,
) -> dict[str, str]:
    from generate_episode_instructions import generate_episode_descriptions

    deterministic_seed = (instruction_seed << 32) ^ seed
    random_state = random.getstate()
    random.seed(deterministic_seed)
    try:
        generated = generate_episode_descriptions(
            task_name, [episode_info["info"]], 1
        )[0]
    finally:
        random.setstate(random_state)
    if not isinstance(generated, dict):
        raise ValueError("RoboTwin instruction generator returned a non-mapping.")
    rng = random.Random(deterministic_seed)
    selected: dict[str, str] = {}
    for instruction_type, raw_choices in sorted(generated.items()):
        if not isinstance(raw_choices, (list, tuple)):
            continue
        choices = [str(value) for value in raw_choices if str(value).strip()]
        if not choices:
            continue
        selected[str(instruction_type)] = choices[rng.randrange(len(choices))]
    if "unseen" not in selected:
        raise ValueError("RoboTwin did not generate an unseen instruction.")
    return selected


def select(args: argparse.Namespace) -> int:
    robotwin_root = args.robotwin_root.expanduser().resolve()
    _configure_imports(robotwin_root)
    from envs.utils.create_actor import UnStableError

    task, task_args = _prepare_task_args(
        task_name=args.task_name,
        task_config=args.task_config,
    )
    accepted: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    candidate = int(args.candidate_start)
    candidate_limit = candidate + int(args.max_candidates)

    while len(accepted) < args.episodes and candidate < candidate_limit:
        episode_idx = len(accepted)
        failure: dict[str, Any] | None = None
        episode_info: dict[str, Any] | None = None
        try:
            task.setup_demo(
                now_ep_num=episode_idx,
                seed=candidate,
                is_test=True,
                **task_args,
            )
            episode_info = task.play_once()
            if not bool(getattr(task, "plan_success", False)):
                failure = {
                    "seed": candidate,
                    "category": "expert_plan_unsuccessful",
                }
            elif not bool(task.check_success()):
                failure = {
                    "seed": candidate,
                    "category": "expert_execution_unsuccessful",
                }
        except UnStableError as exc:
            failure = {
                "seed": candidate,
                "category": "unstable_scene",
                "exception": type(exc).__name__,
                "message": str(exc),
            }
        except Exception as exc:
            traceback_text = traceback.format_exc()
            if _is_fatal_infrastructure_exception(exc, traceback_text):
                cleanup_error = _close_env(task)
                cleanup_suffix = (
                    f" cleanup_error={cleanup_error}" if cleanup_error else ""
                )
                raise RuntimeError(
                    "RoboTwin expert infrastructure failed before a valid "
                    f"candidate decision for task={args.task_name} "
                    f"seed={candidate}; refusing to count later seeds using "
                    f"the poisoned Robot instance.{cleanup_suffix}"
                ) from exc
            failure = {
                "seed": candidate,
                "category": "expert_exception",
                "exception": type(exc).__name__,
                "message": str(exc),
                "traceback_tail": traceback_text.splitlines()[-12:],
            }

        cleanup_error = _close_env(task)
        if cleanup_error is not None:
            if failure is None:
                failure = {
                    "seed": candidate,
                    "category": "cleanup_failure",
                }
            failure["cleanup_error"] = cleanup_error

        if failure is None and args.setup_replay_checks:
            failure = _run_setup_replay_checks(
                task=task,
                task_args=task_args,
                episode_idx=episode_idx,
                seed=candidate,
                checks=args.setup_replay_checks,
                unstable_error_type=UnStableError,
            )

        if failure is None:
            if not isinstance(episode_info, dict) or "info" not in episode_info:
                failure = {
                    "seed": candidate,
                    "category": "missing_episode_info",
                }
            else:
                try:
                    instructions = _instructions_for_episode(
                        task_name=args.task_name,
                        episode_info=episode_info,
                        seed=candidate,
                        instruction_seed=args.instruction_seed,
                    )
                except Exception as exc:
                    failure = {
                        "seed": candidate,
                        "category": "instruction_generation_failure",
                        "exception": type(exc).__name__,
                        "message": str(exc),
                    }
                else:
                    accepted.append(
                        {
                            "episode_idx": episode_idx,
                            "seed": candidate,
                            "instructions": instructions,
                        }
                    )
                    print(
                        f"[seed-select] task={args.task_name} accepted="
                        f"{len(accepted)}/{args.episodes} seed={candidate}",
                        flush=True,
                    )
        if failure is not None:
            failures.append(failure)
            detail = failure.get("message", "")
            print(
                f"[seed-select] task={args.task_name} rejected seed={candidate} "
                f"category={failure['category']} detail={detail}",
                flush=True,
            )
        candidate += 1

    if len(accepted) != args.episodes:
        partial_payload = {
            "format": "robotwin_expert_eval_seed_shard_v1",
            "status": "incomplete",
            "created_at": _utc_now(),
            "robotwin_root": str(robotwin_root),
            "task_name": args.task_name,
            "task_config": args.task_config,
            "episodes_per_task": args.episodes,
            "candidate_start": args.candidate_start,
            "candidate_end_exclusive": candidate,
            "candidate_denominator": candidate - args.candidate_start,
            "instruction_seed": args.instruction_seed,
            "setup_replay_checks": args.setup_replay_checks,
            "selection_method": "official_expert_play_once",
            "policy_checkpoint": None,
            "accepted": accepted,
            "failures": failures,
        }
        _atomic_json(args.output.expanduser().resolve(), partial_payload)
        raise RuntimeError(
            f"Task {args.task_name!r} found {len(accepted)}/{args.episodes} "
            f"eligible seeds in {args.max_candidates} candidates."
        )

    payload = {
        "format": "robotwin_expert_eval_seed_shard_v1",
        "status": "complete",
        "created_at": _utc_now(),
        "robotwin_root": str(robotwin_root),
        "task_name": args.task_name,
        "task_config": args.task_config,
        "episodes_per_task": args.episodes,
        "candidate_start": args.candidate_start,
        "candidate_end_exclusive": candidate,
        "candidate_denominator": candidate - args.candidate_start,
        "instruction_seed": args.instruction_seed,
        "setup_replay_checks": args.setup_replay_checks,
        "selection_method": "official_expert_play_once",
        "policy_checkpoint": None,
        "accepted": accepted,
        "failures": failures,
    }
    _atomic_json(args.output.expanduser().resolve(), payload)
    print(
        f"[seed-select:done] task={args.task_name} accepted={len(accepted)} "
        f"denominator={payload['candidate_denominator']} output={args.output}",
        flush=True,
    )
    return 0


def merge(args: argparse.Namespace) -> int:
    shards: dict[str, tuple[Path, dict[str, Any]]] = {}
    for raw_path in args.shard:
        path = raw_path.expanduser().resolve()
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("format") != "robotwin_expert_eval_seed_shard_v1":
            raise ValueError(f"Unexpected shard format: {path}")
        if value.get("status") != "complete":
            raise ValueError(f"Incomplete seed shard: {path}")
        task_name = str(value["task_name"])
        if task_name in shards:
            raise ValueError(f"Duplicate seed shard for task {task_name!r}.")
        if str(value["task_config"]) != args.task_config:
            raise ValueError(f"Task-config drift in seed shard: {path}")
        if int(value["episodes_per_task"]) != args.episodes:
            raise ValueError(f"Episode-count drift in seed shard: {path}")
        if int(value.get("setup_replay_checks", 0)) != args.setup_replay_checks:
            raise ValueError(f"Setup-replay contract drift in seed shard: {path}")
        accepted = value.get("accepted")
        if not isinstance(accepted, list) or len(accepted) != args.episodes:
            raise ValueError(f"Invalid accepted records in seed shard: {path}")
        seeds = [int(record["seed"]) for record in accepted]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate accepted seed in shard: {path}")
        shards[task_name] = (path, value)

    expected_tasks = list(args.expected_task)
    if set(shards) != set(expected_tasks):
        raise ValueError(
            f"Seed shard task set {sorted(shards)} does not match "
            f"expected {sorted(expected_tasks)}."
        )
    task_payload: dict[str, Any] = {}
    provenance: list[dict[str, Any]] = []
    for task_name in expected_tasks:
        path, shard = shards[task_name]
        task_payload[task_name] = {
            "candidate_start": int(shard["candidate_start"]),
            "candidate_end_exclusive": int(shard["candidate_end_exclusive"]),
            "candidate_denominator": int(shard["candidate_denominator"]),
            "accepted": shard["accepted"],
            "failures": shard["failures"],
        }
        provenance.append(
            {
                "task_name": task_name,
                "path": str(path),
                "sha256": _sha256(path),
            }
        )

    payload = {
        "format": "robotwin_expert_eval_seed_manifest_v1",
        "status": "frozen",
        "created_at": _utc_now(),
        "task_config": args.task_config,
        "episodes_per_task": args.episodes,
        "instruction_seed": args.instruction_seed,
        "setup_replay_checks": args.setup_replay_checks,
        "task_order": expected_tasks,
        "selection_method": "official_expert_play_once",
        "selection_reads_policy_outputs": False,
        "replay_contract": {
            "rerun_expert_check": False,
            "setup_replays_during_seed_selection": args.setup_replay_checks,
            "on_fixed_seed_setup_failure": "fail_closed",
            "require_exact_seed_equality_across_arms": True,
        },
        "tasks": task_payload,
        "source_shards": provenance,
    }
    output = args.output.expanduser().resolve()
    _atomic_json(output, payload)
    print(
        f"[seed-merge:done] tasks={len(expected_tasks)} episodes="
        f"{len(expected_tasks) * args.episodes} output={output} "
        f"sha256={_sha256(output)}",
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    select_parser = subparsers.add_parser("select")
    select_parser.add_argument(
        "--robotwin-root", type=Path, default=DEFAULT_ROBOTWIN_ROOT
    )
    select_parser.add_argument("--task-name", required=True)
    select_parser.add_argument("--task-config", default="demo_clean")
    select_parser.add_argument("--episodes", type=int, default=20)
    select_parser.add_argument("--candidate-start", type=int, default=4_400_000)
    select_parser.add_argument("--max-candidates", type=int, default=400)
    select_parser.add_argument("--instruction-seed", type=int, default=42)
    select_parser.add_argument(
        "--setup-replay-checks",
        type=int,
        default=0,
        help="Additional exact-seed setup-only checks after expert success.",
    )
    select_parser.add_argument("--output", type=Path, required=True)
    select_parser.set_defaults(func=select)

    merge_parser = subparsers.add_parser("merge")
    merge_parser.add_argument("--shard", type=Path, action="append", required=True)
    merge_parser.add_argument(
        "--expected-task", action="append", required=True
    )
    merge_parser.add_argument("--task-config", default="demo_clean")
    merge_parser.add_argument("--episodes", type=int, default=20)
    merge_parser.add_argument("--instruction-seed", type=int, default=42)
    merge_parser.add_argument("--setup-replay-checks", type=int, default=0)
    merge_parser.add_argument("--output", type=Path, required=True)
    merge_parser.set_defaults(func=merge)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")
    if args.setup_replay_checks < 0:
        raise ValueError("--setup-replay-checks must be non-negative.")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
