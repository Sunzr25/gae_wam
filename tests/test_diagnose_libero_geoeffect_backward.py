from __future__ import annotations

import os

from scripts.analysis.diagnose_libero_geoeffect_backward import (
    _sanitize_single_process_environment,
)


def test_single_process_backward_diagnostic_clears_inherited_rendezvous(
    monkeypatch,
) -> None:
    inherited = {
        "RANK": "0",
        "WORLD_SIZE": "8",
        "LOCAL_RANK": "0",
        "LOCAL_WORLD_SIZE": "8",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29500",
        "TORCHELASTIC_RUN_ID": "stale-job",
    }
    for name, value in inherited.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    removed = _sanitize_single_process_environment()

    assert removed == inherited
    assert all(name not in os.environ for name in inherited)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
