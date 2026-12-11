"""CPU preparation of frozen basketball manifests; never reads/writes masks."""
import argparse
import concurrent.futures
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from gae_wam.datasets.astribot_basketball import compose_rgb, encode_actions, decode_actions, HORIZON, TASK


def prepare_one(item):
    row, split, output = item
    root = Path(row["root"])
    ep = row["episode_index"]
    stem = f"{split}/root{row['root_index']:03d}_episode{ep:06d}"
    rel_rgb, rel_state = stem + "_rgb.npy", stem + "_state_action.npz"
    marker = output / (stem + "_complete.json")
    if marker.exists():
        return json.loads(marker.read_text())
    p = root / f"data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet"
    table = pq.read_table(p, columns=["cartesian_so3_dict.cartesian_pose_state",
                                     "cartesian_so3_dict.cartesian_pose_command", "timestamp"])
    state = np.array(table.column(0).to_pylist(), dtype=np.float64)
    command = np.array(table.column(1).to_pylist(), dtype=np.float64)
    times = np.array(table.column(2).to_pylist()).reshape(-1)
    n = len(state)
    assert state.shape == command.shape == (row["frames"], 34), (p, state.shape, command.shape)
    assert np.isfinite(state).all() and np.isfinite(command).all()
    assert np.allclose(np.diff(times), 1/30, atol=2e-5), (p, "timestamps not 30Hz")

    at = min(30, n-1)
    decoded = decode_actions(encode_actions(command[at:at+16], state[at]), state[at])
    error = float(np.max(np.abs(decoded-command[at:at+16])))
    assert error < 2e-4, (p, "roundtrip", error)
    caps = [cv2.VideoCapture(str(root / f"videos/chunk-{ep//1000:03d}/images_dict.{v}.rgb/episode_{ep:06d}.mp4"),
                            cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            for v in ("head", "left", "right")]
    if not all(c.isOpened() for c in caps):
        raise RuntimeError(f"Cannot open all cameras for {p}")
    rgb = np.lib.format.open_memmap(output / rel_rgb, mode="w+", dtype=np.uint8, shape=(n,288,320,3))
    try:
        for i in range(n):
            frames = []
            for c in caps:
                ok, f = c.read()
                if not ok:
                    raise RuntimeError(f"Camera shorter than states: {p}, frame {i}")
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            rgb[i] = compose_rgb(*frames)
        if any(c.read()[0] for c in caps):
            raise RuntimeError(f"Camera longer than states: {p}")
        rgb.flush()
    finally:
        for c in caps:
            c.release()
        del rgb
    np.savez(output / rel_state, state=state.astype(np.float32), command=command.astype(np.float32))
    rec = dict(row, split=split, rgb_file=rel_rgb, state_action_file=rel_state,
               roundtrip_max_abs=error)
    marker.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    return rec


def prepare_stats(records, output):
    actions, states = [], []
    for r in records:
        with np.load(output / r["state_action_file"]) as z:
            state, command = z["state"], z["command"]

        for dt in range(HORIZON):
            actions.append(encode_actions(command[dt:], state[:len(state)-dt]))
        states.append(state)
    stats = {}
    for name, parts in (("action", actions), ("state", states)):
        x = np.concatenate(parts)
        assert np.isfinite(x).all()
        stats[name] = {"default": {
            "global_min": x.min(0).tolist(), "global_max": x.max(0).tolist(),
            "global_mean": x.mean(0).tolist(), "global_std": x.std(0).tolist(),
            "global_q01": np.quantile(x, .01, axis=0).tolist(),
            "global_q99": np.quantile(x, .99, axis=0).tolist()}}
    (output / "dataset_stats.json").write_text(json.dumps(stats, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    records = {}
    for split in ("train", "validation"):
        records[split] = [json.loads(s) for s in (a.selection / f"basketball_{split}.jsonl").read_text().splitlines() if s]
        (a.output / split).mkdir(parents=True, exist_ok=True)
        assert len(records[split]) == {"train":500,"validation":50}[split]
        assert all(r["profile"] == "basketball" and r["task"] == TASK for r in records[split])
        keys = [(r["original_root"],r["episode_index"]) for r in records[split]]
        assert len(set(keys)) == len(keys)
    assert not ({r["original_root"] for r in records["train"]} & {r["original_root"] for r in records["validation"]})
    jobs = [(r,s,a.output) for s,rs in records.items() for r in rs]
    done = {"train":[], "validation":[]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:

        for i,r in enumerate(pool.map(prepare_one, jobs), 1):
            done[r["split"]].append(r)
            if i % 10 == 0:
                print(f"prepared {i}/{len(jobs)} episodes", flush=True)
    for split, rs in done.items():
        (a.output / f"{split}.json").write_text(json.dumps(rs, ensure_ascii=False, indent=2))
    prepare_stats(done["train"], a.output)
    summary = {s:{"episodes":len(rs), "frames":sum(r["frames"] for r in rs)} for s,rs in done.items()}
    summary.update(horizon=16, source_fps=30, action_fps=30, global_batch=64,
                   steps_per_epoch=(summary["train"]["frames"]+63)//64,
                   planned_epochs=10, planned_steps=((summary["train"]["frames"]+63)//64)*10,
                   mask_used=False, teacher_used=False,
                   success_status="source selection contains unlabelled trajectories; not certified all-success",
                   normalization="train-only valid 16-step relative targets; no validation statistics")
    (a.output / "preparation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
