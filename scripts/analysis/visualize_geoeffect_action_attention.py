#!/usr/bin/env python3
"""Offline, observational Action->RGB attention for the formal V1 checkpoints."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
import types
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
REPLAY = ROOT / "artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3"
DEFAULT_OUT = ROOT / "artifacts/reports/geoeffect_action_attention_20260909"
DATA = Path("/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2")
MASKS = DATA / "libero_sam3_masks_v2_3_final/merged"
FFMPEG = Path("/data/user/mask3dimagewam/.target3d_venv/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
LAYERS = (0, 4, 9, 14, 19, 24)
PHASES = ("no_effect_approach", "contact_onset", "active_manipulation", "placement_late_effect")
ARMS = ("imagewam", "geoeffect")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


class Capture:
    def __init__(self):
        self.rows = []
        self.step = -1

    def configure(self, *, condition_slice, condition_grid, prefix_len, action_len, metadata):
        self.start, self.stop = condition_slice
        self.grid = tuple(condition_grid)
        self.prefix_len = int(prefix_len)
        self.metadata = metadata
        assert self.stop - self.start == np.prod(self.grid)

    def start_step(self, step_idx):
        self.step = int(step_idx)

    def should_capture(self, layer_idx):
        return layer_idx in LAYERS

    def update(self, probs, **metadata):

        value = probs.detach().float().mean(dim=(0, 1))
        assert bool(torch.isfinite(value).all())
        assert torch.allclose(value.sum(-1), torch.ones_like(value[:, 0]), atol=2e-6)
        image = value[:, self.start:self.stop].reshape(-1, *self.grid)
        self.rows.append({
            "step": self.step, "layer": int(metadata["layer_idx"]),
            "map": image.cpu().numpy(),
            "text_proprio_mass": value[:, :self.start].sum(-1).cpu().numpy(),
            "action_self_mass": value[:, self.prefix_len:].sum(-1).cpu().numpy(),
        })


def observational_attention(mot):
    """Install a process-local observer; the returned action attention is SDPA."""
    original = mot._mixed_attention

    def observed(self, q_cat, k_cat, v_cat, attention_mask, return_attn_probs=False):
        output = original(q_cat, k_cat, v_cat, attention_mask, return_attn_probs=False)
        if not return_attn_probs:
            return output
        b, nq, _ = q_cat.shape
        nk = k_cat.shape[1]
        h, hk, d = self.num_heads, self.num_kv_heads, self.attn_head_dim
        q = q_cat.view(b, nq, h, d).transpose(1, 2).float()
        k = k_cat.view(b, nk, hk, d).transpose(1, 2).float()
        if hk != h:
            k = k.repeat_interleave(h // hk, dim=1)
        mask = self._format_attention_mask(attention_mask, b, nq, nk, q.device)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (d ** -0.5)
        probs = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=-1)
        return output, probs

    mot._mixed_attention = types.MethodType(observed, mot)
    return original


def self_test():
    from gae_wam.models.backbones.mot import MoT
    torch.manual_seed(42)
    for hk in (2, 4):
        mot = MoT.__new__(MoT)
        torch.nn.Module.__init__(mot)
        mot.num_heads, mot.num_kv_heads, mot.attn_head_dim = 4, hk, 8
        mot.force_flash_attention = False
        mot.gqa_implementation = "repeat"
        mot.mot_checkpoint_mixed_attn = False
        mot.eval()
        q, k, v = torch.randn(1, 3, 32), torch.randn(1, 10, hk * 8), torch.randn(1, 10, hk * 8)
        mask = torch.ones(3, 10, dtype=torch.bool)
        mask[:, 0] = False
        normal = mot._mixed_attention(q, k, v, mask)
        observational_attention(mot)
        captured, probs = mot._mixed_attention(q, k, v, mask, return_attn_probs=True)
        assert torch.equal(normal, captured)
        assert not probs[..., 0].any()
        assert torch.allclose(probs.sum(-1), torch.ones_like(probs[..., 0]), atol=1e-6)
        cap = Capture()
        cap.configure(condition_slice=(2, 8), condition_grid=(2, 3), prefix_len=8, action_len=3, metadata={})
        cap.start_step(0)
        cap.update(probs, layer_idx=0)
        row = cap.rows[0]
        assert row["map"].shape == (3, 2, 3)
        assert np.allclose(row["map"].sum((1, 2)) + row["text_proprio_mass"] + row["action_self_mass"], 1)
    print("PASS CPU tests: exact output invariance, GQA, masked keys, spatial mapping, token-mass conservation", flush=True)


def model_config(cfg):
    result = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    overrides_path = cfg.get("model_overrides_path")
    if overrides_path not in (None, "", "null"):
        result = OmegaConf.merge(result, OmegaConf.load(overrides_path))
    if cfg.get("model_overrides") is not None:
        result = OmegaConf.merge(result, cfg.model_overrides)
    result.load_text_encoder = False
    assert int(result.qwen_context_len) == 512
    assert not result.get("mask_enabled", False)
    for name in ("target_module", "geometric_effect", "cross_view_fusion", "full_state_alignment"):
        assert not result.get(name, {}).get("enabled", False), name
    return result


def read_frame(video, frame):
    proc = subprocess.run([
        str(FFMPEG), "-v", "error", "-threads", "2", "-i", str(video),
        "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ], capture_output=True, check=True)
    return Image.open(BytesIO(proc.stdout)).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)


def load_text(prompt, cache):

    path = cache / f"{hashlib.sha256(prompt.encode()).hexdigest()}.qwen3_flux2_len512.pt"
    data = torch.load(path, map_location="cpu", weights_only=False)
    context, mask = data["text_hidden_states"], data["text_attention_mask"].bool()
    if "text_token_indices" in data:
        indices = torch.as_tensor(data["text_token_indices"], dtype=torch.long)
        expanded = torch.zeros(512, context.shape[1], dtype=context.dtype)
        expanded_mask = torch.zeros(512, dtype=torch.bool)
        expanded[indices], expanded_mask[indices] = context, mask
        context, mask = expanded, expanded_mask
    assert context.shape[0] == mask.shape[0] == 512
    return context, mask, str(path)


def prepare(out):
    import pyarrow.parquet as pq
    from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    if (out / "source_manifest.json").exists():
        raise FileExistsError("Inputs already prepared; use infer/report without overwriting them.")
    records = json.loads((REPLAY / "replay_index.json").read_text())["records"]
    parents = {arm: next(r for r in records if r["arm"] == arm) for arm in ARMS}
    cfgs = {arm: OmegaConf.load(r["config_path"]) for arm, r in parents.items()}
    assert OmegaConf.to_container(model_config(cfgs["imagewam"])) == OmegaConf.to_container(model_config(cfgs["geoeffect"]))
    for key in ("action_horizon", "num_inference_steps", "sigma_shift", "rand_device"):
        assert cfgs["imagewam"].EVALUATION.get(key) == cfgs["geoeffect"].EVALUATION.get(key)
    processors = {}
    for arm in ARMS:
        p = instantiate(cfgs[arm].data.train.processor).eval()
        p.set_normalizer_from_stats(load_dataset_stats_from_json(parents[arm]["dataset_stats"]))
        processors[arm] = p
    mask_manifest = json.loads((MASKS / "manifest.json").read_text())
    assert mask_manifest["status"] == "complete"
    offsets = {x["name"]: x["start"] for x in mask_manifest["dataset_roots"]}
    packed = np.load(MASKS / "masks.npy", mmap_mode="r")
    mask_valid = np.load(MASKS / "valid.npy", mmap_mode="r")
    confidence = np.load(MASKS / "confidence.npy", mmap_mode="r")
    selected = sorted([r for r in records if r["arm"] == "imagewam" and r["identity"]["phase_slot"] == 1], key=lambda r: r["identity"]["identity_id"])
    assert len(selected) == 160
    cache = DATA / "flux2_qwen3_cache_4b_len512"
    samples, tables = [], {}
    for ordinal, record in enumerate(selected):
        ident = record["identity"]
        sid = ident["identity_id"]
        ds = DATA / f"{ident['base_suite']}_no_noops_lerobot"
        ep, frame = int(ident["demo_episode_index"]), int(ident["demo_frame_index"])
        table_path = ds / f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"
        if table_path not in tables:
            tables[table_path] = pq.read_table(table_path)
        row = tables[table_path].slice(frame, 1).to_pylist()[0]
        assert row["episode_index"] == ep and row["frame_index"] == frame
        state = torch.tensor(row["observation.state"], dtype=torch.float32)[None]
        normalized = []
        for arm in ARMS:
            p = processors[arm]
            batch = p.action_state_transform({"state": {"default": state.clone()}})
            normalized.append(p.normalizer.forward(batch)["state"]["default"])
        assert torch.equal(*normalized), "Effective proprio normalization differs"
        images = [np.asarray(read_frame(ds / f"videos/chunk-{ep // 1000:03d}/{key}/episode_{ep:06d}.mp4", frame)) for key in mask_manifest["camera_keys"]]
        rgb = np.concatenate(images, axis=1)
        global_idx = offsets[ds.name] + int(row["index"])
        masks = np.unpackbits(np.asarray(packed[global_idx]), axis=-1, count=224, bitorder="big")
        valid = np.asarray(mask_valid[global_idx]).copy()
        mask = np.concatenate(list(masks), axis=1)
        prompt = DEFAULT_PROMPT.format(task=record["base_language"])
        _, _, text_path = load_text(prompt, cache)
        dest = out / "inputs" / sid
        dest.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(dest / "rgb.png")
        np.savez_compressed(dest / "input.npz", rgb=rgb, proprio=normalized[0].numpy(), raw_state=state.numpy(), mask=mask, mask_valid=valid, mask_confidence=confidence[global_idx])
        samples.append({"identity_id": sid, "suite": ident["base_suite"], "task_id": ident["base_task_index"], "phase": ident["phase"], "episode": ep, "frame": frame, "global_frame": global_idx, "language": record["base_language"], "prompt": prompt, "qwen_cache": text_path, "data_root": str(ds), "mask_valid": valid.tolist()})
        if ordinal % 10 == 0:
            print(f"prepare {ordinal + 1}/160 {sid}", flush=True)
    manifest = {
        "source": "Original Fast-WAM LIBERO demonstration video + same-frame proprio; NOT simulator replay RGB",
        "selection": "Frozen full320_r3 manifest; phase_slot=1 for every original task and all four phases, no model-outcome filtering",
        "selection_manifest": str(REPLAY / "replay_index.json"),
        "arms": {arm: {k: parents[arm][k] for k in ("checkpoint", "config_path", "dataset_stats")} for arm in ARMS},
        "training_seed": 42, "inference_noise_seed": 42, "bootstrap_seed": 20260909,
        "layers_zero_indexed": LAYERS, "num_inference_steps": int(cfgs["imagewam"].EVALUATION.num_inference_steps),
        "action_horizon": 16, "mask_role": "SAM3 training annotations used only after inference; no mask input; not ground truth segmentation",
        "mask_source": str(MASKS), "effective_proprio_normalization_exact_equal": True,
        "text": "existing shared Qwen3 512-token cache, no online text encoder",
        "attention": "FP32 softmax(QK^T/sqrt(d)+mask), post-RoPE; original SDPA outputs returned unchanged; mean over all 24 heads; retain 16 queries, 10 denoise steps and 6 fixed layers",
        "samples": samples,
    }
    write_json(out / "source_manifest.json", manifest)
    print(f"Prepared {len(samples)} paired observations / 40 tasks", flush=True)


def infer(out, arm):
    manifest = json.loads((out / "source_manifest.json").read_text())
    cfg = OmegaConf.load(manifest["arms"][arm]["config_path"])
    config = model_config(cfg)
    print(f"Loading {arm} on local {torch.cuda.get_device_name(0)}", flush=True)
    torch.set_num_threads(4)
    model = instantiate(config, model_dtype=torch.bfloat16, device="cuda:0")
    model.load_checkpoint(manifest["arms"][arm]["checkpoint"])
    model = model.to("cuda:0").eval()
    assert not model.geometric_effect_enabled and not model.target_module_enabled
    audit = model.last_checkpoint_load_audit
    assert audit["source"] == "mot" and not audit["missing_keys"] and not audit["unexpected_keys"]
    assert audit["proprio_encoder"] == "loaded_strict"
    print("checkpoint audit", audit, flush=True)
    write_json(out / arm / "effective_model_config.json", OmegaConf.to_container(config, resolve=True))
    original = observational_attention(model.mot)
    checks, checked_phases, contexts = [], set(), {}
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i, sample in enumerate(manifest["samples"]):
        sid = sample["identity_id"]
        path = out / arm / f"{sid}.npz"
        if path.exists():
            raise FileExistsError(path)
        inp = np.load(out / "inputs" / sid / "input.npz")
        if sample["prompt"] not in contexts:
            contexts[sample["prompt"]] = load_text(sample["prompt"], DATA / "flux2_qwen3_cache_4b_len512")[:2]
        context, context_mask = contexts[sample["prompt"]]
        image = torch.from_numpy(inp["rgb"].copy()).permute(2, 0, 1)[None].to("cuda:0", dtype=torch.bfloat16)
        image = image * (2.0 / 255.0) - 1.0
        kwargs = dict(prompt=None, input_image=image, proprio=torch.from_numpy(inp["proprio"]), context=context, context_mask=context_mask, action_horizon=16, num_inference_steps=manifest["num_inference_steps"], sigma_shift=cfg.EVALUATION.get("sigma_shift"), seed=42, rand_device="cpu")
        normal = None
        if sample["phase"] not in checked_phases:

            model.mot._mixed_attention = original
            with torch.no_grad():
                normal = model.infer_action_flux2(**kwargs)["action"]
            observational_attention(model.mot)
        capture = Capture()
        model.mot.action_attention_capture = capture
        with torch.no_grad():
            action = model.infer_action_flux2(**kwargs)["action"]
        delattr(model.mot, "action_attention_capture")
        assert bool(torch.isfinite(action).all())
        if normal is not None:
            error = float((normal - action).abs().max())
            checks.append({"identity_id": sid, "phase": sample["phase"], "max_abs_action_error": error, "exact_equal": torch.equal(normal, action)})
            print("equivalence", checks[-1], flush=True)
            if error != 0:
                raise RuntimeError("Observer changed action output; stop before further analysis")
            checked_phases.add(sample["phase"])
        rows = sorted(capture.rows, key=lambda r: (r["layer"], r["step"]))
        assert len(rows) == len(LAYERS) * manifest["num_inference_steps"]
        shape = (len(LAYERS), manifest["num_inference_steps"])
        maps = np.stack([r["map"] for r in rows]).reshape(*shape, 16, *capture.grid)
        masses = {key: np.stack([r[key] for r in rows]).reshape(*shape, 16) for key in ("text_proprio_mass", "action_self_mass")}
        np.savez_compressed(path, maps=maps, action=action.numpy(), **masses)
        if i % 10 == 0:
            print(f"{arm} {i+1}/160 elapsed={time.monotonic()-started:.1f}s", flush=True)
    write_json(out / arm / "inference_audit.json", {"checkpoint": manifest["arms"][arm]["checkpoint"], "checkpoint_load_audit": audit, "equivalence_checks": checks, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30, "elapsed_seconds": time.monotonic()-started, "samples": 160})
    model.mot._mixed_attention = original
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished {arm}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("self-test", "prepare", "infer"))
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    if args.stage == "self-test":
        self_test()
    elif args.stage == "prepare":
        prepare(args.output_dir)
    else:
        if args.arm is None:
            p.error("infer requires --arm")
        infer(args.output_dir, args.arm)


if __name__ == "__main__":
    main()
