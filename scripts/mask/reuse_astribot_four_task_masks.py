"""Copy compatible, byte-verified completed episode masks into a NEW full store."""
import argparse
import filecmp
import json
from pathlib import Path

import numpy as np

from scripts.data.prepare_astribot_four_task_assets import REPO, read_rows
from scripts.mask.generate_astribot_sam3_masks import CAMERA_KEYS


def load_store(path, mode="r"):
    manifest = json.loads((path / "manifest.json").read_text())
    arrays = {key: np.load(path / value, mmap_mode=mode, allow_pickle=False)
              for key, value in manifest["files"].items() if value.endswith(".npy")}
    records = read_rows(path / manifest["files"]["episodes"])
    lookup = {}
    for position, gid in enumerate(arrays["selected_episode_indices"]):
        record = records[int(gid)]
        key = (str(Path(manifest["roots"][record["root_index"]]["path"]).resolve()), record["local_episode"])
        if key in lookup:
            raise ValueError(f"Duplicate episode identity: {key}")
        lookup[key] = (position, int(arrays["selected_stored_starts"][position]), record)
    return manifest, arrays, lookup


def compatible(a, b):
    keys = ("profile", "target_role", "target_policy", "checkpoint_sha256", "sam_version",
            "height", "width", "observation_offsets", "confidence_threshold", "min_area_ratio",
            "max_area_ratio", "window_size", "window_overlap", "pnp_box_priors")
    return all(a["generation_config"].get(k) == b["generation_config"].get(k) for k in keys)


def same_episode(a_root, b_root, episode):
    """Names/lengths alone are not enough for the Mycroft-to-Lumo copied data."""
    filecmp.clear_cache()
    infos = [json.loads((root / "meta/info.json").read_text()) for root in (a_root, b_root)]
    for kind, camera in [("data_path", None)] + [("video_path", key) for key in CAMERA_KEYS]:
        paths = []
        for root, info in zip((a_root, b_root), infos):
            fmt = dict(episode_index=episode, episode_chunk=episode // int(info.get("chunks_size", 1000)),
                       video_key=camera)
            paths.append(root / info[kind].format(**fmt))
        if not all(path.is_file() for path in paths) or not filecmp.cmp(*paths, shallow=False):
            return False
    return True


def reuse(plan, profile, role, destination):
    admission = json.loads((REPO / "artifacts/reports/astribot_mask_budget_v4_20260907/cache_admission.json").read_text())
    if not admission["cache_only_admitted"] or admission["semantic_changes"]:
        raise ValueError("Existing v6/v7 cache-only equivalence was not admitted")
    spec = plan["profiles"][profile]
    mappings = dict(zip([r["path"] for r in spec["roots"]], spec["staged_roots"]))
    dst, arrays, lookup = load_store(destination, "r+")
    if dst["profile"] != profile or dst["generation_config"]["target_role"] != role:
        raise ValueError("Destination role/profile mismatch")
    report = dict(copied_episode_cameras=0, incompatible_stores=[], source_mismatches=[], unavailable_stores=[],
                  rule="Three videos and Parquet compared byte-for-byte; no success-dependent selection")
    provenance = destination / "reuse_provenance.jsonl"
    for candidate in spec["reuse_candidates"]:
        if candidate["role"] != role:
            continue
        source = Path(candidate["mask_store"])
        if source.resolve() == destination.resolve():
            raise ValueError("Cannot reuse a store into itself")
        import os
        if not os.access(source / "manifest.json", os.R_OK):
            report["unavailable_stores"].append(str(source))
            print(f"[reuse] not readable under this UID; regenerate instead: {source}", flush=True)
            continue
        src, old, old_lookup = load_store(source)
        if src["status"] != "complete" or not old["processed"].all():
            raise ValueError(f"Do not read active/incomplete source store: {source}")
        if not compatible(src, dst):
            report["incompatible_stores"].append(str(source))
            continue
        for row in candidate["episodes"]:
            ep = row["episode_index"]
            a_key = (str(Path(row["source_root"]).resolve()), ep)
            b_key = (str(Path(mappings[row["destination_root"]]).resolve()), ep)
            a_pos, a_start, a_record = old_lookup[a_key]
            b_pos, b_start, b_record = lookup[b_key]
            if arrays["processed"][b_pos].all():
                continue
            if a_record["length"] != b_record["length"] or a_record["task"] != b_record["task"]:
                report["source_mismatches"].append([str(source), ep, "metadata mismatch"])
                continue
            if not same_episode(Path(a_key[0]), Path(b_key[0]), ep):
                report["source_mismatches"].append([str(source), ep, "media mismatch; regenerate"])
                continue
            length = b_record["length"]
            for camera in range(3):
                if arrays["processed"][b_pos, camera]:
                    continue
                for name in ("masks", "valid", "confidence", "area_ratio"):
                    arrays[name][b_start:b_start + length, camera] = old[name][a_start:a_start + length, camera]
                    arrays[name].flush()
                with provenance.open("a") as handle:
                    handle.write(json.dumps(dict(source_store=str(source),
                        source_generation_signature=src["generation_signature"],
                        destination_global_episode=b_record["global_episode"], camera=camera,
                        source_root=a_key[0], episode_index=ep, media_identity="byte-identical")) + "\n")
                arrays["processed"][b_pos, camera] = True
                arrays["processed"].flush()
                report["copied_episode_cameras"] += 1
    from scripts.mask.generate_robotwin2_sam3_masks import _finalize_status
    _finalize_status(destination)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--profile", required=True)
    p.add_argument("--role", required=True)
    p.add_argument("--destination", type=Path, required=True)
    args = p.parse_args()
    reuse(json.loads(args.plan.read_text()), args.profile, args.role, args.destination)


if __name__ == "__main__":
    main()
