#!/usr/bin/env python3
"""Create and step one official LIBERO-Plus task from each perturbation axis."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _local_path in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_local_path) not in sys.path:
        sys.path.insert(0, str(_local_path))

from experiments.libero.benchmark_backend import get_benchmark_dict
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification-file", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=64)
    args = parser.parse_args()
    classification = json.loads(args.classification_file.read_text(encoding="utf-8"))
    chosen: dict[str, tuple[str, int, str]] = {}
    for suite, rows in classification.items():
        for row in rows:
            category = str(row["category"])
            chosen.setdefault(
                category,
                (str(suite), int(row["id"]) - 1, str(row["name"])),
            )
    if len(chosen) != 7:
        raise SystemExit(f"expected seven perturbation axes, found {sorted(chosen)}")

    benchmarks = get_benchmark_dict()
    suites = {}
    for category, (suite_name, task_id, expected_name) in sorted(chosen.items()):
        if suite_name not in suites:
            with contextlib.redirect_stdout(io.StringIO()):
                suites[suite_name] = benchmarks[suite_name]()
        suite = suites[suite_name]
        task = suite.get_task(task_id)
        if task.name != expected_name:
            raise RuntimeError(
                f"task identity mismatch for {suite_name}/{task_id}: "
                f"{task.name!r} != {expected_name!r}"
            )
        states = suite.get_task_init_states(task_id)
        env = None
        try:
            env, _ = get_libero_env(task, resolution=args.resolution, seed=42)
            env.reset()
            observation = env.set_init_state(states[0])
            observation, _, _, _ = env.step(get_libero_dummy_action())
            for key in ("agentview_image", "robot0_eye_in_hand_image"):
                if key not in observation:
                    raise RuntimeError(f"{category} observation omits {key}")
            print(
                f"[libero-plus-smoke] PASS category={category!r} "
                f"task={suite_name}/{task_id}"
            )
        finally:
            if env is not None:
                env.close()


if __name__ == "__main__":
    main()
