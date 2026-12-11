"""Freeze full four-task preprocessing inputs; optionally stage them for a GPU pod."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from scripts.mask.generate_astribot_sam3_masks import build_collection_index, discover_dataset_roots

REPO = Path(__file__).resolve().parents[2]
PROFILES = {
    "basketball": ("big_basketball", ["target"], 144, 256),
    "fold_towel": ("fold_towel", ["target"], 144, 256),
    "penholder": ("penholder", ["target"], 288, 512),
    "pack_gift": ("pack_gift", ["target", "container"], 144, 256),
}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_frozen(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing plan differs; use a NEW output directory: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as handle:
            handle.write(text)


def build_plan(source, stage_dir, bindings_path):
    bindings = json.loads(bindings_path.read_text())["bindings"]
    plan = dict(version=1, endpoint_offset=16, window_stride=1,
                scope="All source episodes; NOT a training selection or a new train/validation split",
                stage_dir=str(stage_dir), calibration_verified=False,
                three_d_training_admission="HOLD", profiles={})
    for profile, (directory, roles, height, width) in PROFILES.items():
        roots = discover_dataset_roots(source / directory)
        episodes, root_info = build_collection_index(roots)
        rows = []
        for episode in episodes:
            root = roots[episode.root_index]
            rows.append(dict(profile=profile, root=str(root), episode_index=episode.local_episode,
                             global_episode=episode.global_episode, frames=episode.length,
                             task=episode.task, root_index=episode.root_index))
        reuses = []
        for binding in bindings:
            if binding["profile"] != profile or binding["role"] not in roles:
                continue
            by_name = {root.name: str(root) for root in roots}
            mappings = []
            for row in read_rows(REPO / binding["selection"]):
                original = Path(row["original_root"])
                if original.name in by_name:
                    mappings.append(dict(source_root=row["root"],
                                         original_root=str(original),
                                         destination_root=by_name[original.name],
                                         episode_index=row["episode_index"]))
            reuses.append(dict(mask_store=binding["mask_store"], role=binding["role"],
                               historical_split=binding["split"], episodes=mappings))
        frames = sum(e.length for e in episodes)
        plan["profiles"][profile] = dict(
            source_root=str(source / directory), roots=root_info,
            staged_roots=[str(stage_dir / profile / f"root-{i:03d}") for i in range(len(roots))],
            roles=roles, height=height, width=width, episodes=rows,
            num_episodes=len(rows), num_frames=frames,
            windows=frames, non_clamped_windows=sum(max(e.length - 16, 0) for e in episodes),
            reuse_candidates=reuses,
            reuse_rule="Candidate only: compare source Parquet AND all three videos byte-for-byte before copying masks",
            target_semantics={"basketball": "ball, not hoop", "fold_towel": "deformable towel foreground",
                              "penholder": "pen/brush union, NOT one tracked rigid instance",
                              "pack_gift": "gift and box in separate stores"}[profile])
    return plan


def stage(plan, workers):
    from scripts.data.stage_astribot_selection import copy_file, stage_episode


    asset_root = Path(plan["stage_dir"]).parent
    asset_root.mkdir(parents=True, exist_ok=True)
    asset_root.chmod(0o777)
    for profile, spec in plan["profiles"].items():
        mapping = {r["path"]: Path(s) for r, s in zip(spec["roots"], spec["staged_roots"])}
        for original, destination in mapping.items():
            for source in (Path(original) / "meta").iterdir():
                if source.is_file():
                    copy_file(source, destination / "meta" / source.name)
                    (destination / "meta" / source.name).chmod(0o644)
        def stage_one(row):
            destination = mapping[row["root"]]
            result = stage_episode(row, destination)
            info = json.loads((destination / "meta/info.json").read_text())
            fmt = dict(episode_index=row["episode_index"],
                       episode_chunk=row["episode_index"] // int(info.get("chunks_size", 1000)))
            from scripts.mask.generate_astribot_sam3_masks import CAMERA_KEYS
            relatives = [info["data_path"].format(**fmt)] + [
                info["video_path"].format(**fmt, video_key=key) for key in CAMERA_KEYS]
            for relative in relatives:
                (destination / relative).chmod(0o644)
            return result
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(stage_one, spec["episodes"]), 1):
                if i % 50 == 0 or i == spec["num_episodes"]:
                    print(f"[stage] {profile}: {i}/{spec['num_episodes']}", flush=True)
        write_frozen(Path(plan["stage_dir"]) / f"{profile}_ready.json",
                     dict(profile=profile, episodes=spec["num_episodes"], frames=spec["num_frames"],
                          full_video_decode="deferred to mask generation", staged=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("/data/user/lumo1-sft"))
    p.add_argument("--plan", type=Path, default=REPO / "artifacts/astribot_four_tasks_full_v1/plan.json")
    p.add_argument("--stage-dir", type=Path, default=Path("/data/user/mask3dimagewam/data/astribot_four_tasks_full_v1/sources"))
    p.add_argument("--bindings", type=Path, default=REPO / "artifacts/reports/astribot_mask_budget_v4_20260907/mask_store_bindings.json")
    p.add_argument("--stage", action="store_true", help="Copy/validate source files. Does not run SAM or teachers.")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    plan = build_plan(args.source, args.stage_dir, args.bindings)
    write_frozen(args.plan, plan)
    for name, spec in plan["profiles"].items():
        print(name, {k: spec[k] for k in ("num_episodes", "num_frames", "windows", "roles")})
    if args.stage:
        stage(plan, args.workers)
    else:
        print("METADATA ONLY: no media copied, no masks/teachers/jobs generated")


if __name__ == "__main__":
    main()
