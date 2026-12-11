from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from scripts.setup.audit_robotwin2_day10_gate import (
    EXPECTED_VENDOR_COMMIT,
    _parse_args,
    inspect_batch_gas,
    inspect_eval_episodes,
    inspect_vendor_pin,
)
from scripts.setup.prepare_robotwin2_day10_assets import (
    INTERVENTION_PILOT_TASKS,
    PRIORITY_CLEAN_TASKS,
    REPLAY_AUDIT_TASKS,
    PreparationError,
    _extract_missing,
    _install_cached_file,
    _safe_member_path,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_priority_tasks_are_the_stable_union_of_pilot_and_replay_tasks() -> None:
    expected = tuple(
        dict.fromkeys(INTERVENTION_PILOT_TASKS + REPLAY_AUDIT_TASKS)
    )
    assert PRIORITY_CLEAN_TASKS == expected
    assert len(PRIORITY_CLEAN_TASKS) == 9
    assert "place_cans_plasticbox" in INTERVENTION_PILOT_TASKS
    assert "scan_object" not in INTERVENTION_PILOT_TASKS
    assert "scan_object" in REPLAY_AUDIT_TASKS


def test_day10_protocol_contracts_match_checked_in_wrappers() -> None:
    batch = inspect_batch_gas(REPO_ROOT)
    evaluation = inspect_eval_episodes(REPO_ROOT)
    vendor = inspect_vendor_pin(REPO_ROOT / "third_party" / "RoboTwin")
    assert batch["global_batch"] == 384
    assert evaluation["episodes_per_task_phase"] == 100
    assert vendor["base_commit"] == EXPECTED_VENDOR_COMMIT


def test_gate_defaults_to_fail_closed_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["audit_robotwin2_day10_gate.py"])
    assert _parse_args().require == ["base"]


def test_zip_member_path_rejects_traversal() -> None:
    with pytest.raises(PreparationError, match="Unsafe ZIP member"):
        _safe_member_path("../outside.txt")


def test_missing_only_extraction_never_overwrites_conflict(tmp_path: Path) -> None:
    archive = tmp_path / "objects.zip"
    asset_root = tmp_path / "assets"
    destination = asset_root / "objects" / "001_bottle" / "model.txt"
    destination.parent.mkdir(parents=True)
    destination.write_text("user-owned-longer", encoding="utf-8")
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("objects/001_bottle/model.txt", "upstream")
    with pytest.raises(PreparationError, match="Refusing to overwrite"):
        _extract_missing(archive, asset_root)
    assert destination.read_text(encoding="utf-8") == "user-owned-longer"


def test_missing_only_extraction_rejects_same_size_crc_conflict(tmp_path: Path) -> None:
    archive = tmp_path / "objects.zip"
    asset_root = tmp_path / "assets"
    destination = asset_root / "objects" / "001_bottle" / "model.txt"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"XXXXXXXX")
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("objects/001_bottle/model.txt", b"upstream")
    assert destination.stat().st_size == len(b"upstream")
    with pytest.raises(PreparationError, match="Refusing to overwrite"):
        _extract_missing(archive, asset_root)
    assert destination.read_bytes() == b"XXXXXXXX"


def test_extracted_and_reused_files_are_crc_validated(tmp_path: Path) -> None:
    archive = tmp_path / "objects.zip"
    asset_root = tmp_path / "assets"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("objects/001_bottle/model.txt", b"upstream")
    first = _extract_missing(archive, asset_root)
    second = _extract_missing(archive, asset_root)
    assert first["created_files"] == first["crc_validated_files"] == 1
    assert second["reused_files"] == second["crc_validated_files"] == 1


def test_cached_relative_symlink_is_installed_as_blob_not_broken_link(
    tmp_path: Path,
) -> None:
    blob = tmp_path / "cache" / "blobs" / "sha"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"payload")
    snapshot = tmp_path / "cache" / "snapshots" / "revision" / "objects.zip"
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(Path("../../blobs/sha"))
    target = tmp_path / "assets" / "objects.zip"
    _install_cached_file(snapshot, target)
    assert target.is_file()
    assert not target.is_symlink()
    assert target.read_bytes() == b"payload"
