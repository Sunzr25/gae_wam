from pathlib import Path
import sys

from scripts.analysis.compare_libero_plus_geoeffect_pair import (
    _bootstrap_task_delta,
    _classification,
)
from scripts.analysis.prepare_libero_plus_manifest import build
from scripts.analysis.prepare_libero_plus_manifest import main as prepare_main


ROOT = Path(__file__).resolve().parents[1]
PLUS_ROOT = ROOT / "third_party" / "LIBERO-plus"
CLASSIFICATION = PLUS_ROOT / "libero" / "libero" / "benchmark" / "task_classification.json"


def test_official_libero_plus_protocol_has_all_tasks_and_axes():
    lines, protocol = build(PLUS_ROOT)
    assert len(lines) == 10_030
    assert len(set(lines)) == 10_030
    assert sum(protocol["tasks_by_suite"].values()) == 10_030
    assert len(protocol["tasks_by_category"]) == 7
    assert sum(protocol["tasks_by_category"].values()) == 10_030
    assert lines[0] == "libero_10,0"
    assert lines[-1] == "libero_object,2517"


def test_plus_classification_is_zero_based_and_bootstrap_is_deterministic():
    labels = _classification(CLASSIFICATION)
    assert len(labels) == 10_030
    assert labels[("libero_spatial", 0)]["name"].endswith("_table_1")
    records = [
        {
            "task_suite": "suite",
            "task_id": task_id,
            "on_success": task_id % 2 == 0,
            "off_success": task_id % 3 == 0,
        }
        for task_id in range(100)
    ]
    first = _bootstrap_task_delta(records, samples=200, seed=42)
    second = _bootstrap_task_delta(records, samples=200, seed=42)
    assert first == second
    assert first[0] <= first[1]


def test_prepared_protocol_is_validated_without_rewriting(monkeypatch, tmp_path):
    task_file = tmp_path / "tasks.list"
    protocol_file = tmp_path / "protocol.json"
    monkeypatch.setattr(sys, "argv", [
        "prepare_libero_plus_manifest.py", "--libero-plus-root", str(PLUS_ROOT),
        "--task-file", str(task_file), "--protocol-json", str(protocol_file),
    ])
    prepare_main()
    before = [path.stat().st_mtime_ns for path in (task_file, protocol_file)]

    def reject_write(*args, **kwargs):
        raise PermissionError("prepared inputs belong to the preparation user")

    monkeypatch.setattr(Path, "write_text", reject_write)
    prepare_main()
    assert [path.stat().st_mtime_ns for path in (task_file, protocol_file)] == before
