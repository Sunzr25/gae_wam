#!/usr/bin/env python3
"""Write the fixed arm-neutral instruction manifest for matched GeoBind pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.data.produce_geobind_frozen_cache import (
    DEFAULT_PAIR_MANIFEST_NAME,
    write_instruction_manifest_from_pairs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument(
        "--pair-manifest-name",
        default=DEFAULT_PAIR_MANIFEST_NAME,
        help=(
            "Exact manifest basename to consume. Alternate rebuilt files are "
            "never selected unless named explicitly."
        ),
    )
    parser.add_argument(
        "--collection-manifest",
        type=Path,
        help=(
            "Canonical collection_manifest.json binding the exact pair set; "
            "required unless development legacy mode is explicit"
        ),
    )
    parser.add_argument(
        "--allow-development-legacy-pairs",
        action="store_true",
        help=(
            "Permit legacy/rebuilt or non-READY inputs and mark the generated "
            "instruction manifest non-scientific"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = write_instruction_manifest_from_pairs(
            pair_root=args.pair_root,
            output=args.output,
            pair_manifest_name=args.pair_manifest_name,
            collection_manifest_path=args.collection_manifest,
            allow_development_legacy_pairs=args.allow_development_legacy_pairs,
        )
    except Exception as error:
        report = {
            "schema_version": 1,
            "status": "FAIL",
            "error_type": type(error).__name__,
            "error": str(error),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
