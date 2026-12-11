#!/usr/bin/env python3
"""Compute an exact episode-split/fixed-epoch budget for a RoboTwin task panel."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from scripts.geometry.export_robotwin2_official_raw import _episode_bounds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-proportion", type=float, default=0.1)
    parser.add_argument("--global-batch", type=int, default=384)
    parser.add_argument("--data-epochs", type=int, default=5)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    dataset = protocol["dataset"]
    task_indices = [int(value) for value in dataset["task_indices"]]
    task_names = [str(value) for value in dataset["task_names"]]
    stride = int(dataset["task_stride"])
    count = int(dataset["episodes_per_task"])
    if len(task_indices) != len(task_names) or len(set(task_indices)) != len(task_indices):
        raise ValueError("Protocol task indices/names are not unique and aligned")
    episodes = [
        task_index * stride + local_episode
        for task_index in task_indices
        for local_episode in range(count)
    ]
    split_index = int(len(episodes) * (1.0 - args.val_proportion))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(episodes)
    train = np.asarray(episodes[:split_index], dtype=np.int64)
    val = np.asarray(episodes[split_index:], dtype=np.int64)
    starts, ends = _episode_bounds(args.dataset_root.resolve(), None)

    def windows(selection: np.ndarray) -> int:
        return int((ends[selection] - starts[selection]).sum())

    train_windows = windows(train)
    val_windows = windows(val)
    steps_per_epoch = math.ceil(train_windows / args.global_batch)
    total_steps = steps_per_epoch * args.data_epochs
    warmup_steps = int(total_steps * args.warmup_fraction)
    checkpoints = [steps_per_epoch * epoch for epoch in range(1, args.data_epochs + 1)]
    per_task = {}
    for task_index, task_name in zip(task_indices, task_names, strict=True):
        train_rows = train[train // stride == task_index]
        val_rows = val[val // stride == task_index]
        per_task[task_name] = {
            "task_index": task_index,
            "train_episodes": int(len(train_rows)),
            "val_episodes": int(len(val_rows)),
            "train_windows": windows(train_rows),
            "val_windows": windows(val_rows),
        }
    report = {
        "format": "robotwin_fixed_epoch_budget_v1",
        "status": "PASS",
        "protocol": str(args.protocol.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "split": {
            "level": "episode",
            "seed": args.seed,
            "val_proportion": args.val_proportion,
            "train_episodes": int(len(train)),
            "val_episodes": int(len(val)),
            "train_episode_indices": train.tolist(),
            "val_episode_indices": val.tolist(),
        },
        "budget": {
            "train_windows": train_windows,
            "val_windows": val_windows,
            "effective_global_batch": args.global_batch,
            "optimizer_steps_per_epoch": steps_per_epoch,
            "data_epochs": args.data_epochs,
            "total_optimizer_steps": total_steps,
            "checkpoint_steps": checkpoints,
            "warmup_fraction": args.warmup_fraction,
            "warmup_steps": warmup_steps,
        },
        "tasks": per_task,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(report["budget"], indent=2))


if __name__ == "__main__":
    main()
