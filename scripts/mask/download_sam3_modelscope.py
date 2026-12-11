#!/usr/bin/env python3
"""Download SAM 3 from ModelScope and verify it against the Hugging Face LFS hash."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

from huggingface_hub import HfApi
import requests


REPO_ID = "facebook/sam3"
FILENAME = "sam3.pt"
MODELSCOPE_URL = f"https://www.modelscope.cn/models/{REPO_ID}/resolve/master/{FILENAME}"


def official_metadata() -> tuple[int, str]:
    for entry in HfApi().list_repo_tree(REPO_ID, recursive=False, expand=True):
        if entry.path == FILENAME:
            lfs = getattr(entry, "lfs", None)
            digest = getattr(lfs, "sha256", None)
            if not digest:
                raise RuntimeError(f"Hugging Face did not expose the LFS hash for {REPO_ID}/{FILENAME}.")
            return int(entry.size), str(digest)
    raise FileNotFoundError(f"Hugging Face metadata does not contain {REPO_ID}/{FILENAME}.")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--accept-modelscope-revision",
        action="store_true",
        help="Accept the pinned ModelScope object when it differs from Hugging Face current main.",
    )
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16:
        raise ValueError("--workers must be between 1 and 16.")

    expected_size, expected_sha256 = official_metadata()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size == expected_size:
        actual_sha256 = sha256(output)
    else:
        os.environ["MODELSCOPE_DOWNLOAD_PARALLEL_WORKERS"] = str(args.workers)
        try:
            from modelscope_hub._download import _parallel_download
        except ImportError as exc:
            raise SystemExit("Install ModelScope first: `python -m pip install modelscope`.") from exc
        actual_sha256 = _parallel_download(
            MODELSCOPE_URL,
            output,
            expected_size,
            headers=None,
            cookies=None,
        )

    if output.stat().st_size != expected_size:
        raise RuntimeError(
            f"Size mismatch: expected {expected_size}, got {output.stat().st_size}."
        )
    hf_current_match = actual_sha256 == expected_sha256
    modelscope_etag_match = False
    if not hf_current_match and args.accept_modelscope_revision:
        response = requests.head(MODELSCOPE_URL, timeout=30)
        response.raise_for_status()
        linked_etag = response.headers.get("X-Linked-Etag", "").strip('"')
        modelscope_etag_match = linked_etag == actual_sha256
    if not hf_current_match and not modelscope_etag_match:
        raise RuntimeError(
            "SHA-256 mismatch against Hugging Face current main. Pass "
            "--accept-modelscope-revision only when the ModelScope revision is intentional."
        )
    print(
        f"CHECKPOINT_OK path={output} size={expected_size} "
        f"hf_current_match={str(hf_current_match).lower()} "
        f"modelscope_etag_match={str(modelscope_etag_match).lower()}"
    )


if __name__ == "__main__":
    main()
