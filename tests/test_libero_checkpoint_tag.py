from pathlib import Path

import pytest

from experiments.libero.eval_libero_single import (
    _resolve_ckpt_tag as resolve_single_worker_tag,
)
from experiments.libero.run_libero_manager import (
    _resolve_ckpt_tag as resolve_manager_tag,
)


@pytest.mark.parametrize("resolver", [resolve_manager_tag, resolve_single_worker_tag])
def test_resolve_ckpt_tag_accepts_single_run_directory(resolver) -> None:
    checkpoint = Path(
        "/tmp/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/"
        "checkpoints/weights/step_034720.pt"
    )

    assert resolver(checkpoint) == "libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1"


@pytest.mark.parametrize("resolver", [resolve_manager_tag, resolve_single_worker_tag])
def test_resolve_ckpt_tag_preserves_nested_run_layout(resolver) -> None:
    checkpoint = Path(
        "/tmp/runs/target3d/libero/example-run/checkpoints/weights/step_001000.pt"
    )

    assert resolver(checkpoint) == "target3d_libero_example-run"
