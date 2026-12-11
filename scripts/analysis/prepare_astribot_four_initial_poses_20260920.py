#!/usr/bin/env python3
"""Copy four recorded episode starts; does not connect to a robot or load models."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


PROFILES = ("basketball", "fold_towel", "penholder", "pack_gift")
JOINT_KEY = "joints_dict.joints_position_command"


def prepare(run_root: Path, output: Path):
    archive = output.with_suffix(".tar.gz")
    if output.exists() or archive.exists():
        raise FileExistsError(f"Refusing to overwrite {output} or {archive}")
    selected = []
    for profile in PROFILES:
        manifests = {
            method: run_root / f"{profile}-{method}-s30000-seed42-r2/assets/validation.json"
            for method in ("imagewam", "geoeffect")
        }
        records = json.loads(manifests["imagewam"].read_text())
        record = min(records, key=lambda r: (r["root_index"], r["episode_index"]))
        controls = json.loads(manifests["geoeffect"].read_text())
        shared_keys = ("root", "original_root", "episode_index", "root_index", "task")
        if not any(all(r[k] == record[k] for k in shared_keys) for r in controls):
            raise ValueError(f"{profile}: episode not shared by both validation manifests")
        episode = record["episode_index"]
        relative = Path(f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet")
        original = Path(record["original_root"]) / relative
        staged = Path(record["root"]) / relative
        columns = [JOINT_KEY, "frame_index", "episode_index", "timestamp", "prompt"]
        first = next(pq.ParquetFile(original).iter_batches(batch_size=1, columns=columns)).to_pylist()[0]
        staged_first = next(pq.ParquetFile(staged).iter_batches(batch_size=1, columns=columns)).to_pylist()[0]
        if first != staged_first:
            raise ValueError(f"{profile}: staged and original first rows differ")
        value = np.asarray(first[JOINT_KEY], dtype=np.float64)
        if value.shape != (25,) or not np.isfinite(value).all():
            raise ValueError(f"{profile}: not a finite 25D joint command")
        if first["frame_index"] != 0 or first["episode_index"] != episode:
            raise ValueError(f"{profile}: first-row identity mismatch")

        if bytes(first["prompt"]).decode("utf-8").strip() != record["task"]:
            raise ValueError(f"{profile}: first-row instruction mismatch")
        info = json.loads((Path(record["original_root"]) / "meta/info.json").read_text())
        selected.append((profile, record, original, staged, first, value, info, manifests))

    output.mkdir(mode=0o755)
    index = {
        "selection_rule": "Lowest (root_index, episode_index) in each frozen validation manifest; row 0 only. Not selected by model performance.",
        "historical_designated_initial_pose_found_in_checked_configs": False,
        "status": "recorded_first_frame_candidate_not_onsite_reviewed",
        "physical_execution_cleared": False,
        "robot_commands_sent": False,
        "entries": [],
    }
    rows = []
    for profile, record, original, staged, first, value, info, manifests in selected:
        episode = record["episode_index"]
        stem = f"{profile}_root{record['root_index']:03d}_episode{episode:06d}"
        parquet = output / f"{stem}.parquet"
        npy = output / f"{profile}_first_frame_joints.npy"
        shutil.copyfile(original, parquet)
        np.save(npy, value, allow_pickle=False)

        from_parquet = np.asarray(pd.read_parquet(parquet, columns=[JOINT_KEY]).iloc[0, 0], float)
        from_npy = np.load(npy, allow_pickle=False)
        assert np.array_equal(value, from_parquet)
        assert np.array_equal(value, from_npy)
        assert original.read_bytes() == parquet.read_bytes()
        entry = {
            "profile": profile,
            "instruction": record["task"],
            "original_source": str(original),
            "training_staged_source": str(staged),
            "validation_manifests": {k: str(v) for k, v in manifests.items()},
            "root_index": record["root_index"],
            "episode_index": episode,
            "frame_index": first["frame_index"],
            "timestamp": first["timestamp"],
            "robot_type": info.get("robot_type"),
            "fps": info.get("fps"),
            "joint_column": JOINT_KEY,
            "joint_feature": info["features"][JOINT_KEY],
            "joint_command": value.tolist(),
            "parquet": parquet.name,
            "first_frame_npy": npy.name,
            "checks": {"finite_25d": True, "shared_episode_both_methods": True,
                       "original_staged_first_row_equal": True, "byte_identical_parquet_copy": True,
                       "eval_loader_reads_equal": True},
        }
        index["entries"].append(entry)
        rows.append(f"| {profile} | root-{record['root_index']:03d} / {episode} / 0 | `{npy.name}` | `{parquet.name}` |")
    (output / "source_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
    readme = """# 四个真机任务：记录中的首帧关节姿态

这些是实际训练数据来源中的首帧候选，不是另行找到的、已经现场验收的初始位姿。
每个任务固定选其冻结验证集中 `(root_index, episode_index)` 最小的一条，取 frame 0。
同一条轨迹同时存在于 ImageWAM 和 EffectWAM 的验证清单中，未按模型效果选取。

| 任务 | root / episode / frame | 首帧关节文件 | 完整原始轨迹副本 |
|---|---|---|---|
""" + "\n".join(rows) + """

`.npy` 是 float64、shape=(25,) 的 `joints_dict.joints_position_command`，没有归一化、限幅或修改数值。
`.parquet` 是完整源文件的逐字节副本；当前 `astribot_eval/script/imagewam_robot.py` 只读取其第 0 行关节指令作为初态，不回放整条轨迹。
这不是 34 维笛卡尔模型输入，也不是 RGB 首帧图。源数据还保留了不同的 measured joint state，不能混用。
维度顺序来自数据 meta/info.json：底盘3、躯干4、左臂7、左夹爪1、右臂7、右夹爪1、头2；完整 names 见 source_index.json。

当前 loader 支持上述 `.npy` 和 `.parquet` 两种格式。现场复核后可将选择的文件绝对路径设为 `ASTRIBOT_INITIAL_POSE`。
例如仅设置变量（不会连接或驱动机器人）：

```bash
export ASTRIBOT_INITIAL_POSE=/你的解压目录/basketball_first_frame_joints.npy
```

注意：loader 初始化时不移动底盘。现场需要核对机器人型号、关节顺序、底盘/桌面/物体布局和从当前姿态到目标姿态的碰撞风险。
收纳笔本次选择的是 `put the brushes and pens into the good luck pen holder`；不能自动认定它适配另一条 prompt 或另一个采集场景。
这些文件不替代现场初态审查，也不解除此前连续推理时延/控制器检查等部署阻塞。
本次没有修改任何机器人启动配置，没有连接 SDK、启动模型或发送运动指令。

验证：四条均为 frame 0、有限 25D；原始数据与训练 staged 数据首帧完全一致；Parquet 副本逐字节相同；按现有 evaluator 的读取方式得到的 Parquet/NPY 关节数值完全一致。
来源、精确 episode、指令和验证记录在 `source_index.json`。
"""
    (output / "README.md").write_text(readme)
    for path in output.iterdir():
        path.chmod(0o644)
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output, arcname=output.name)
    archive.chmod(0o644)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                assert tar.extractfile(member).read() == (output.parent / member.name).read_bytes()
    print(json.dumps({"output": str(output), "archive": str(archive),
                      "archive_bytes": archive.stat().st_size, "tasks": list(PROFILES),
                      "checks_passed": True, "physical_execution_cleared": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.run_root, args.output)
