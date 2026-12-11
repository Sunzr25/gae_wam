"""Select the standard LIBERO or LIBERO-Pro benchmark/runtime backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, NamedTuple

import torch


_PRO_SUFFIXES = ("_lan", "_object", "_swap", "_task", "_env")
_BASE_SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def backend_name() -> str:
    raw = os.environ.get("LIBERO_BENCHMARK_PROVIDER", "libero").strip().lower()
    aliases = {
        "libero": "libero",
        "standard": "libero",
        "liberopro": "liberopro",
        "libero_pro": "liberopro",
        "libero-pro": "liberopro",
    }
    if raw not in aliases:
        raise ValueError(
            "LIBERO_BENCHMARK_PROVIDER must be one of "
            f"{sorted(aliases)}, got {raw!r}"
        )
    return aliases[raw]


def is_libero_pro() -> bool:
    return backend_name() == "liberopro"


def get_libero_path(query_key: str) -> str:
    if is_libero_pro():
        from liberopro.liberopro import get_libero_path as resolver
    else:
        from libero.libero import get_libero_path as resolver
    return str(resolver(query_key))


def get_env_classes():
    if is_libero_pro():
        from liberopro.liberopro.envs import (
            OffScreenRenderEnv,
            SegmentationRenderEnv,
            SubprocVectorEnv,
        )
    else:
        from libero.libero.envs import (
            OffScreenRenderEnv,
            SegmentationRenderEnv,
            SubprocVectorEnv,
        )
    return OffScreenRenderEnv, SegmentationRenderEnv, SubprocVectorEnv


class _DirectoryTask(NamedTuple):
    name: str
    language: str
    problem: str
    problem_folder: str
    bddl_file: str
    init_states_file: str


def _read_bddl_language(path: Path) -> str:
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.lower().startswith("(:language"):
            continue
        language = line[len("(:language") :].strip()
        if language.endswith(")"):
            language = language[:-1].rstrip()
        if language:
            return language
    raise ValueError(f"BDDL file has no non-empty :language field: {path}")


def _base_suite_name(suite_name: str) -> str:
    for suffix in _PRO_SUFFIXES:
        if suite_name.endswith(suffix):
            return suite_name[: -len(suffix)]
    return suite_name


class _DirectoryBenchmark:
    """LIBERO-compatible task suite backed by one pre-generated directory."""

    def __init__(self, suite_name: str, native_benchmarks: dict[str, Callable]):
        self.name = suite_name
        bddl_dir = Path(get_libero_path("bddl_files")) / suite_name
        init_dir = Path(get_libero_path("init_states")) / suite_name
        if not bddl_dir.is_dir():
            raise FileNotFoundError(f"LIBERO-Pro BDDL suite is missing: {bddl_dir}")
        if not init_dir.is_dir():
            raise FileNotFoundError(
                f"LIBERO-Pro init-state suite is missing: {init_dir}"
            )

        bddl_by_name = {path.stem: path for path in bddl_dir.glob("*.bddl")}
        base_name = _base_suite_name(suite_name)
        base_tasks = {}
        if base_name in native_benchmarks:
            native_benchmark = native_benchmarks[base_name]()
            base_order = list(native_benchmark.get_task_names())
            base_tasks = {
                task.name: task
                for task in (
                    native_benchmark.get_task(index)
                    for index in range(native_benchmark.n_tasks)
                )
            }
            missing = [name for name in base_order if name not in bddl_by_name]
            if missing:
                raise ValueError(
                    f"LIBERO-Pro suite {suite_name} is missing base tasks: {missing}"
                )
            ordered_names = base_order
        else:
            ordered_names = sorted(bddl_by_name)

        self.tasks = []
        command_from_bddl = suite_name.endswith(("_lan", "_task"))
        for name in ordered_names:
            bddl_path = bddl_by_name[name]
            init_filename = f"{name}.pruned_init"
            if not (init_dir / init_filename).is_file():
                raise FileNotFoundError(
                    f"LIBERO-Pro init state is missing: {init_dir / init_filename}"
                )
            self.tasks.append(
                _DirectoryTask(
                    name=name,
                    language=(
                        _read_bddl_language(bddl_path)
                        if command_from_bddl or name not in base_tasks
                        else base_tasks[name].language
                    ),
                    problem="Libero",
                    problem_folder=suite_name,
                    bddl_file=bddl_path.name,
                    init_states_file=init_filename,
                )
            )
        self.n_tasks = len(self.tasks)

    def get_num_tasks(self) -> int:
        return self.n_tasks

    def get_task_names(self) -> list[str]:
        return [task.name for task in self.tasks]

    def get_task(self, task_id: int) -> _DirectoryTask:
        return self.tasks[task_id]

    def get_task_init_states(self, task_id: int):
        task = self.tasks[task_id]
        path = (
            Path(get_libero_path("init_states"))
            / task.problem_folder
            / task.init_states_file
        )
        return torch.load(path, weights_only=False)


def get_benchmark_dict() -> dict[str, Callable]:
    if not is_libero_pro():
        from libero.libero import benchmark

        return benchmark.get_benchmark_dict()

    from liberopro.liberopro import benchmark

    native = dict(benchmark.get_benchmark_dict())
    bddl_root = Path(get_libero_path("bddl_files"))
    output = dict(native)
    for base_suite in _BASE_SUITES:
        for suffix in _PRO_SUFFIXES:
            suite_name = f"{base_suite}{suffix}"
            if not (bddl_root / suite_name).is_dir():
                continue

            def factory(
                suite_name: str = suite_name,
                native: dict[str, Callable] = native,
            ) -> _DirectoryBenchmark:
                return _DirectoryBenchmark(suite_name, native)

            output[suite_name] = factory
    return output
