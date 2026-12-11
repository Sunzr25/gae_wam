#!/usr/bin/env python3
"""Materialize the official LIBERO-Pro environment perturbation axis."""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import os
import pickle
import random
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml


BASE_SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


@dataclass(frozen=True)
class InitJob:
    suite: str
    task_index: int
    bddl_path: str
    output_path: str
    num_inits: int
    seed: int
    height: int
    width: int


def _load_states(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _valid_init_file(path: Path, expected_count: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        states = _load_states(path)
    except Exception:
        return False
    return len(states) == expected_count


def _save_pruned_init(path: Path, states: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(states)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("archive/data.pkl", pickle.dumps(array))
            archive.writestr("archive/version", b"1")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _generate_init_job(job: InitJob) -> tuple[str, int]:


    from liberopro.liberopro.envs import OffScreenRenderEnv

    output_path = Path(job.output_path)
    if _valid_init_file(output_path, job.num_inits):
        return f"{job.suite}/{Path(job.bddl_path).stem}", job.num_inits

    states: list[np.ndarray] = []
    for trial in range(job.num_inits):
        trial_seed = job.seed + job.task_index * 1000 + trial
        random.seed(trial_seed)
        np.random.seed(trial_seed)
        env = None
        try:
            env = OffScreenRenderEnv(
                bddl_file_name=job.bddl_path,
                camera_heights=job.height,
                camera_widths=job.width,
            )
            states.append(np.asarray(env.get_sim_state()).copy())
        finally:
            if env is not None:
                env.close()

    if len(states) != job.num_inits:
        raise RuntimeError(
            f"Generated {len(states)}/{job.num_inits} states for {job.bddl_path}"
        )
    _save_pruned_init(output_path, states)
    return f"{job.suite}/{Path(job.bddl_path).stem}", len(states)


def _generate_bddl(
    *, package_root: Path, data_root: Path, official_repo: Path, seed: int
) -> tuple[int, int]:
    if str(official_repo) not in sys.path:
        sys.path.insert(0, str(official_repo))
    from perturbation import BDDLParser, EnvironmentReplacePerturbator

    config_path = official_repo / "libero_ood" / "ood_environment.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        environment_config = yaml.safe_load(handle) or {}

    changed_count = 0
    noop_count = 0
    for suite in BASE_SUITES:
        source_dir = package_root / "bddl_files" / suite
        target_dir = data_root / "bddl_files" / f"{suite}_env"
        target_dir.mkdir(parents=True, exist_ok=True)
        source_files = sorted(source_dir.glob("*.bddl"))
        if len(source_files) != 10:
            raise RuntimeError(f"Expected 10 base BDDL files in {source_dir}")

        suite_config = environment_config.get(suite, {})
        for source_path in source_files:
            task_name = source_path.stem
            if task_name not in suite_config:
                raise RuntimeError(
                    f"Environment config has no entry for {suite}/{task_name}"
                )
            original = source_path.read_text(encoding="utf-8")
            perturbator = EnvironmentReplacePerturbator(
                BDDLParser(original), str(config_path)
            )
            perturbed = perturbator.perturb(suite, task_name, seed=seed)
            (target_dir / source_path.name).write_text(perturbed, encoding="utf-8")
            if perturbed == original:
                noop_count += 1
                print(f"[libero-pro-env:no-op] {suite}/{task_name}")
            else:
                changed_count += 1

    return changed_count, noop_count


def _build_jobs(
    *, data_root: Path, num_inits: int, seed: int, height: int, width: int
) -> list[InitJob]:
    jobs = []
    global_task_index = 0
    for suite in BASE_SUITES:
        env_suite = f"{suite}_env"
        bddl_dir = data_root / "bddl_files" / env_suite
        output_dir = data_root / "init_files" / env_suite
        bddl_files = sorted(bddl_dir.glob("*.bddl"))
        if len(bddl_files) != 10:
            raise RuntimeError(f"Expected 10 generated BDDL files in {bddl_dir}")
        for bddl_path in bddl_files:
            jobs.append(
                InitJob(
                    suite=env_suite,
                    task_index=global_task_index,
                    bddl_path=str(bddl_path),
                    output_path=str(output_dir / f"{bddl_path.stem}.pruned_init"),
                    num_inits=num_inits,
                    seed=seed,
                    height=height,
                    width=width,
                )
            )
            global_task_index += 1
    return jobs


def _generate_inits(jobs: list[InitJob], workers: int) -> None:
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=context
    ) as executor:
        futures = {
            executor.submit(_generate_init_job, job): job for job in jobs
        }
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                name, count = future.result()
            except Exception as error:
                raise RuntimeError(f"Init generation failed: {job.bddl_path}") from error
            completed += 1
            print(
                f"[libero-pro-env:init] {completed}/{len(jobs)} "
                f"task={name} states={count}",
                flush=True,
            )


def _audit(data_root: Path, expected_inits: int) -> None:
    bddl_count = 0
    init_count = 0
    for suite in BASE_SUITES:
        env_suite = f"{suite}_env"
        bddl_dir = data_root / "bddl_files" / env_suite
        init_dir = data_root / "init_files" / env_suite
        bddl_files = sorted(bddl_dir.glob("*.bddl"))
        if len(bddl_files) != 10:
            raise RuntimeError(f"Expected 10 BDDL files in {bddl_dir}")
        bddl_count += len(bddl_files)
        for bddl_path in bddl_files:
            init_path = init_dir / f"{bddl_path.stem}.pruned_init"
            if not _valid_init_file(init_path, expected_inits):
                raise RuntimeError(
                    f"Invalid init file (expected {expected_inits} states): {init_path}"
                )
            init_count += 1
    print(
        f"[libero-pro-env:audit] PASS suites=4 tasks={bddl_count} "
        f"init_files={init_count} states_per_task={expected_inits}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-repo", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("all", "bddl", "init", "audit"), default="all"
    )
    parser.add_argument("--num-inits", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.num_inits <= 0 or args.workers <= 0:
        raise ValueError("--num-inits and --workers must be positive")
    for path in (args.official_repo, args.package_root, args.data_root):
        path.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "bddl"):
        changed, noops = _generate_bddl(
            package_root=args.package_root,
            data_root=args.data_root,
            official_repo=args.official_repo,
            seed=args.seed,
        )
        print(
            f"[libero-pro-env:bddl] tasks=40 changed={changed} "
            f"upstream_noop={noops}"
        )

    if args.stage in ("all", "init"):
        jobs = _build_jobs(
            data_root=args.data_root,
            num_inits=args.num_inits,
            seed=args.seed,
            height=args.height,
            width=args.width,
        )
        _generate_inits(jobs, args.workers)

    if args.stage in ("all", "audit"):
        _audit(args.data_root, args.num_inits)


if __name__ == "__main__":
    main()
