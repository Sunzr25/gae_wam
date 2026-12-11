#!/usr/bin/env python3
"""Verify that the active Hugging Face identity can download SAM 3 files."""

from __future__ import annotations

import argparse

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam-version", choices=("sam3", "sam3.1"), default="sam3.1")
    args = parser.parse_args()

    repo_id = f"facebook/{args.sam_version}"
    try:
        identity = HfApi().whoami()
    except Exception as exc:
        raise SystemExit("NO_TOKEN: run `hf auth login` in the SAM 3 environment first.") from exc
    username = identity.get("name") or identity.get("fullname") or "unknown"
    try:
        path = hf_hub_download(repo_id=repo_id, filename="config.json")
    except GatedRepoError as exc:
        raise SystemExit(
            f"DENIED: Hugging Face user {username!r} cannot download {repo_id}. "
            f"Request access at https://huggingface.co/{repo_id} and rerun this check."
        ) from exc
    print(f"ACCESS_OK user={username} repo={repo_id} config={path}")


if __name__ == "__main__":
    main()
