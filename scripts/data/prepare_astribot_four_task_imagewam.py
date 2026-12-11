"""Full four-task ImageWAM selection/cache."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil

REPO = Path(__file__).resolve().parents[2]
PLAN = REPO / "artifacts/astribot_four_task_imagewam_20260910_r1/selection.json"
PROFILES = ("basketball", "fold_towel", "penholder", "pack_gift")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def episode_key(row):
    return (Path(row.get("original_root", row["root"])).name, row["episode_index"])


def build_plan(full_plan, historical):
    result = dict(selection_seed=20260910, global_batch=64,
                  selection_rule="All source episodes except 50 whole-episode validation trajectories per task; preserve historical validation membership",
                  success_status="Unlabelled demonstrations; not certified all-success",
                  profiles={})
    for index, profile in enumerate(PROFILES):
        spec = full_plan["profiles"][profile]
        rows = [dict(r, original_root=r["root"], root=spec["staged_roots"][r["root_index"]])
                for r in spec["episodes"]]
        lookup = {episode_key(r): r for r in rows}
        if len(lookup) != len(rows):
            raise ValueError("Duplicate source episode")
        old_val = {episode_key(r) for r in historical[profile]["validation"]}
        old_train = {episode_key(r) for r in historical[profile]["train"]}
        if old_val - lookup.keys() or old_val & old_train:
            raise ValueError("Historical validation mapping is missing or overlapping")
        validation = set(old_val)
        rng = random.Random(result["selection_seed"] + index)
        candidates = [r for r in rows if episode_key(r) not in old_train | old_val]
        rng.shuffle(candidates)

        counts = Counter(lookup[k]["root_index"] for k in validation)
        while len(validation) < 50:
            if not candidates:
                raise ValueError("Not enough independent validation episodes")
            root = min({r["root_index"] for r in candidates}, key=lambda i: (counts[i], i))
            pos = next(i for i, r in enumerate(candidates) if r["root_index"] == root)
            row = candidates.pop(pos)
            validation.add(episode_key(row))
            counts[root] += 1
        splits = {s: [r for r in rows if (episode_key(r) in validation) == (s == "validation")]
                  for s in ("train", "validation")}
        frames = {s: sum(r["frames"] for r in rs) for s, rs in splits.items()}
        result["profiles"][profile] = dict(
            splits=splits, frames=frames, episodes={s: len(rs) for s, rs in splits.items()},
            steps_per_epoch=(frames["train"] + 63) // 64,
            source_episodes=len(rows), source_frames=sum(frames.values()),
            dataset_dirs=spec["staged_roots"],
            prompts=sorted({r["task"] for r in rows}))
    return result


def prepare_cache(spec, output, workers):
    import cv2
    from scripts.data.prepare_astribot_basketball_pilot import prepare_one, prepare_stats
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    needed = spec["source_frames"] * 288 * 320 * 3 + 2 * 1024**3
    if not (output / "preparation_summary.json").exists() and shutil.disk_usage(output).free < needed:
        raise RuntimeError(f"Local RGB cache needs about {needed / 1024**3:.1f} GiB; set ASTRIBOT_CACHE_BASE to a larger node-local disk")
    for split in spec["splits"]:
        (output / split).mkdir(exist_ok=True)
    jobs = [(r, split, output) for split, rows in spec["splits"].items() for r in rows]
    done = {s: [] for s in spec["splits"]}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(prepare_one, jobs), 1):
            done[row["split"]].append(row)
            if i % 25 == 0 or i == len(jobs):
                print(f"[imagewam-cache] {i}/{len(jobs)} episodes", flush=True)
    for split, rows in done.items():
        (output / f"{split}.json").write_text(json.dumps(rows, indent=2))
    prepare_stats(done["train"], output)
    summary = {k: spec[k] for k in ("episodes", "frames", "steps_per_epoch", "prompts")}
    summary.update(action_dim=34, horizon=16, action_fps=30,
                   video_size=[288, 320], mask_used=False, teacher_used=False,
                   normalization="Train-only valid relative action targets; q01/q99")
    (output / "preparation_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def preflight(spec):
    """Only metadata/readability checks; no full decoding, no GPU/model loading."""
    import numpy as np
    import pyarrow.parquet as pq
    from gae_wam.datasets.astribot_basketball import encode_actions, decode_actions
    checked = []
    for root in spec["dataset_dirs"]:
        row = next(r for rs in spec["splits"].values() for r in rs if r["root"] == root)
        ep = row["episode_index"]
        p = Path(root) / f"data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet"
        table = pq.read_table(p, columns=["cartesian_so3_dict.cartesian_pose_state",
                                         "cartesian_so3_dict.cartesian_pose_command", "timestamp"])
        state, command = (np.asarray(table.column(i).to_pylist()) for i in (0, 1))
        times = np.asarray(table.column(2).to_pylist()).reshape(-1)
        if state.shape != (row["frames"], 34) or command.shape != state.shape:
            raise ValueError(f"Incompatible S1 action dimensions: {p}")
        if not np.allclose(np.diff(times), 1/30, atol=2e-5):
            raise ValueError(f"Non-30Hz trajectory: {p}")
        restored = decode_actions(encode_actions(command, state[0]), state[0])
        error = float(np.max(np.abs(restored - command)))
        if error >= 2e-4:
            raise ValueError(f"S1 codec mismatch: {p}: {error}")
        for view in ("head", "left", "right"):
            video = Path(root) / f"videos/chunk-{ep//1000:03d}/images_dict.{view}.rgb/episode_{ep:06d}.mp4"
            with video.open("rb") as handle:
                if not handle.read(16):
                    raise ValueError(f"Empty video: {video}")
        checked.append(dict(root=root, example_episode=ep, frames=len(state), codec_error=error))
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "preflight", "prepare"))
    p.add_argument("--profile", choices=PROFILES)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.mode == "plan":
        full = json.loads((REPO / "artifacts/astribot_four_tasks_full_v1/plan.json").read_text())
        history = {name: {s: read_rows(REPO / f"artifacts/astribot_real_masks/selection_budget_1700_v4/{name}_{s}.jsonl")
                          for s in ("train", "validation")} for name in PROFILES}
        result = build_plan(full, history)
        PLAN.parent.mkdir(parents=True, exist_ok=True)
        if PLAN.exists() and json.loads(PLAN.read_text()) != result:
            raise ValueError("Selection already exists and differs; do not overwrite")
        PLAN.write_text(json.dumps(result, indent=2))
        print(json.dumps({k: {x: v[x] for x in ("episodes", "frames", "steps_per_epoch")}
                          for k, v in result["profiles"].items()}, indent=2))
        return
    if a.profile is None:
        p.error("--profile is required")
    spec = json.loads(PLAN.read_text())["profiles"][a.profile]
    if a.mode == "preflight":
        result = dict(profile=a.profile, checked_roots=preflight(spec), **{k: spec[k] for k in ("episodes", "frames", "steps_per_epoch")})
        print(json.dumps(result, indent=2))
    else:
        if a.output is None:
            p.error("--output is required")
        print(json.dumps(prepare_cache(spec, a.output, a.workers), indent=2))


if __name__ == "__main__":
    main()
