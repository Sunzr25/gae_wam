#!/usr/bin/env python3
"""Validate prompt coverage and tensor shapes for an ImageWAM Qwen3 cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _dataset_prompts(dataset_root: Path) -> list[str]:
    tasks_jsonl = dataset_root / "meta" / "tasks.jsonl"
    tasks_parquet = dataset_root / "meta" / "tasks.parquet"
    tasks: list[str] = []
    if tasks_jsonl.is_file():
        for line in tasks_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if "task" not in record:
                raise KeyError(f"Missing `task` in {tasks_jsonl}")
            tasks.append(str(record["task"]))
    elif tasks_parquet.is_file():
        import pyarrow.parquet as pq

        table = pq.read_table(tasks_parquet)
        for key in ("task", "name", "__index_level_0__"):
            if key in table.column_names:
                tasks = [str(value) for value in table[key].to_pylist()]
                break
        else:
            raise KeyError(f"No task text column found in {tasks_parquet}")
    else:
        raise FileNotFoundError(f"Missing task metadata under {dataset_root / 'meta'}")
    return [DEFAULT_PROMPT.format(task=task) for task in tasks if task.strip()]


def _manifest_prompts(path: Path, context_len: int) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("qwen_context_len", -1)) != context_len:
        raise ValueError(
            f"Prompt manifest context length is {payload.get('qwen_context_len')}, expected {context_len}"
        )
    return [str(record["prompt"]) for record in payload.get("prompts", [])]


def _validate_payload(path: Path, context_len: int, hidden_dim: int) -> str:
    payload: dict[str, Any] = torch.load(path, map_location="cpu")
    hidden = payload["text_hidden_states"]
    mask = payload["text_attention_mask"]
    if hidden.ndim != 2 or hidden.shape[1] != hidden_dim:
        raise ValueError(f"{path}: expected hidden [L,{hidden_dim}], got {tuple(hidden.shape)}")
    if mask.ndim != 1 or mask.shape[0] != hidden.shape[0]:
        raise ValueError(
            f"{path}: mask shape {tuple(mask.shape)} does not match hidden {tuple(hidden.shape)}"
        )
    token_indices = payload.get("text_token_indices")
    if token_indices is None:
        if hidden.shape[0] != context_len:
            raise ValueError(f"{path}: expected dense length {context_len}, got {hidden.shape[0]}")
        return "dense"
    token_indices = torch.as_tensor(token_indices)
    if token_indices.ndim != 1 or token_indices.shape[0] != hidden.shape[0]:
        raise ValueError(f"{path}: invalid compact token indices {tuple(token_indices.shape)}")
    if int(payload.get("qwen_context_len", -1)) != context_len:
        raise ValueError(
            f"{path}: compact context length {payload.get('qwen_context_len')} != {context_len}"
        )
    if token_indices.numel() and (
        int(token_indices.min()) < 0 or int(token_indices.max()) >= context_len
    ):
        raise ValueError(f"{path}: compact token index is outside [0,{context_len})")
    return "compact"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, action="append", default=[])
    parser.add_argument("--prompt-manifest", type=Path)
    parser.add_argument("--context-len", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=7680)
    parser.add_argument(
        "--validate-payloads",
        type=int,
        default=8,
        help="Number of evenly spaced payloads to load; -1 validates all, 0 checks names only.",
    )
    args = parser.parse_args()

    if not args.dataset_root and args.prompt_manifest is None:
        parser.error("Provide --dataset-root and/or --prompt-manifest.")
    prompts: list[str] = []
    if args.prompt_manifest is not None:
        prompts.extend(_manifest_prompts(args.prompt_manifest.expanduser(), args.context_len))
    for root in args.dataset_root:
        prompts.extend(_dataset_prompts(root.expanduser()))
    prompts = list(dict.fromkeys(prompts))

    cache_dir = args.cache_dir.expanduser()
    required = []
    for prompt in prompts:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        required.append(cache_dir / f"{digest}.qwen3_flux2_len{args.context_len}.pt")
    missing = [path for path in required if not path.is_file()]
    if missing:
        print(
            json.dumps(
                {
                    "status": "missing",
                    "required_prompts": len(required),
                    "missing_files": len(missing),
                    "first_missing": [str(path) for path in missing[:10]],
                },
                indent=2,
            )
        )
        raise SystemExit(3)

    validate_count = args.validate_payloads
    if validate_count < 0 or validate_count >= len(required):
        sample_paths = required
    elif validate_count == 0 or not required:
        sample_paths = []
    else:
        indices = {
            round(index * (len(required) - 1) / max(validate_count - 1, 1))
            for index in range(validate_count)
        }
        sample_paths = [required[index] for index in sorted(indices)]
    formats: dict[str, int] = {}
    for path in sample_paths:
        cache_format = _validate_payload(path, args.context_len, args.hidden_dim)
        formats[cache_format] = formats.get(cache_format, 0) + 1

    total_bytes = sum(path.stat().st_size for path in required)
    print(
        json.dumps(
            {
                "status": "ready",
                "cache_dir": str(cache_dir.resolve()),
                "required_prompts": len(required),
                "validated_payloads": len(sample_paths),
                "validated_formats": formats,
                "required_cache_bytes": total_bytes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
