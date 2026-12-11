import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "scripts/data/run_geobind_real_cache_dev_smoke.sh"


def _write(path: Path, content: bytes = b"fixture") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _fixture(tmp_path: Path) -> tuple[dict[str, str], Path]:
    pair_root = tmp_path / "pairs"
    _write(
        pair_root
        / "beat_block_hammer"
        / "seed_000001"
        / "pair_manifest.rebuilt_v2.json",
        b"{}",
    )
    assets = tmp_path / "assets"
    checkpoint = _write(assets / "model.pt")
    stats = _write(assets / "dataset_stats.json")
    config = _write(assets / "config.yaml")
    flux = _write(assets / "flux.safetensors")
    ae = _write(assets / "ae.safetensors")
    flux_src = assets / "flux2"
    qwen = assets / "Qwen3-4B"
    flux_src.mkdir()
    qwen.mkdir()
    invocation_log = tmp_path / "invocations.jsonl"
    fake_python = tmp_path / "fake_python.py"
    fake_python.write_text(
        """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

import numpy as np

args = sys.argv[1:]
with Path(os.environ["FAKE_INVOCATION_LOG"]).open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(args) + "\\n")

script = Path(args[0]).name
stage = script
if script == "produce_geobind_frozen_cache.py":
    stage = "producer_preflight" if "--preflight-only" in args else "frozen_cache"
if os.environ.get("FAKE_FAIL_STAGE") == stage:
    raise SystemExit(17)
def value(flag):
    return args[args.index(flag) + 1]
def write_json(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload), encoding="utf-8")

if script == "write_geobind_matched_instruction_manifest.py":
    write_json(value("--output"), {
        "provenance": "robotwin_matched_arm_neutral_instruction_v1",
        "pair_manifest_name": value("--pair-manifest-name"),
        "scientific_canonical": False,
    })
elif script == "produce_geobind_frozen_cache.py":
    report = value("--report")
    if "--preflight-only" in args:
        write_json(report, {
            "status": "PASS", "mode": "preflight", "model_loaded": False,
            "pair_manifest_name": value("--pair-manifest-name"),
            "scientific_canonical": False,
            "allow_development_legacy_pairs": (
                "--allow-development-legacy-pairs" in args
            ),
        })
    else:
        development = "--development-max-rows" in args
        np.savez(
            value("--output"),
            schema_version=np.asarray(2, dtype=np.int64),
            provenance=np.asarray(
                "frozen_imagewam_aligned_cache_development_v2"
            ),
            scientific_canonical=np.asarray(False, dtype=np.bool_),
        )
        write_json(report, {
            "status": "PASS", "mode": "produce",
            "cache_row_count": 1 if development else 38,
            "development": True,
            "exporter_compatible": False,
            "cache_provenance": "frozen_imagewam_aligned_cache_development_v2",
            "scientific_canonical": False,
        })
elif script == "export_geobind_oracle_archive.py":
    np.savez(
        value("--output"),
        schema_version=np.asarray(3, dtype=np.int64),
        provenance=np.asarray("robotwin_expert_replanned_development_v3"),
        scientific_canonical=np.asarray(False, dtype=np.bool_),
    )
    write_json(value("--report"), {
        "status": "PASS", "scientific": False,
        "pair_manifest_name": value("--pair-manifest-name"),
    })
elif script == "run_geobind_oracle_gate.py":
    write_json(value("--output"), {
        "contract": {"status": "PASS"}, "decision": "CONTRACT_ONLY",
    })
else:
    raise SystemExit(f"unexpected script: {script}")
""",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "CONTROL_PYTHON_BIN": sys.executable,
        "PAIR_ROOT": str(pair_root),
        "PAIR_MANIFEST_NAME": "pair_manifest.rebuilt_v2.json",
        "CHECKPOINT": str(checkpoint),
        "DATASET_STATS": str(stats),
        "RELEASE_CONFIG": str(config),
        "FLUX2_MODEL_PATH": str(flux),
        "AE_MODEL_PATH": str(ae),
        "FLUX2_SRC_PATH": str(flux_src),
        "QWEN3_MODEL_PATH": str(qwen),
        "FAKE_INVOCATION_LOG": str(invocation_log),
    }
    return env, invocation_log


def _run(tmp_path: Path, *, scope: str, **updates: str):
    env, invocation_log = _fixture(tmp_path)
    output_dir = tmp_path / f"output-{scope}"
    env.update({"OUTPUT_DIR": str(output_dir), "CACHE_SCOPE": scope})
    env.update(updates)
    result = subprocess.run(
        ["bash", str(WRAPPER)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    invocations = [
        json.loads(line)
        for line in invocation_log.read_text(encoding="utf-8").splitlines()
    ]
    return result, output_dir, invocations


def test_shell_syntax():
    result = subprocess.run(
        ["bash", "-n", str(WRAPPER)],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    assert result.returncode == 0, result.stdout


def test_default_one_row_cache_is_never_exported_or_scientific(tmp_path):
    result, output_dir, invocations = _run(tmp_path, scope="one_row")
    assert result.returncode == 0, result.stdout
    producer_calls = [
        args for args in invocations if Path(args[0]).name == "produce_geobind_frozen_cache.py"
    ]
    assert len(producer_calls) == 2
    assert "--preflight-only" in producer_calls[0]
    assert all(
        "--allow-development-legacy-pairs" in args
        for args in producer_calls
    )
    assert producer_calls[1][-2:] == ["--development-max-rows", "1"]
    instruction = next(
        args
        for args in invocations
        if Path(args[0]).name
        == "write_geobind_matched_instruction_manifest.py"
    )
    assert "--allow-development-legacy-pairs" in instruction
    invoked_scripts = {Path(args[0]).name for args in invocations}
    assert "export_geobind_oracle_archive.py" not in invoked_scripts
    assert "run_geobind_oracle_gate.py" not in invoked_scripts
    status = (output_dir / "pipeline_status.txt").read_text(encoding="utf-8")
    assert "state=completed" in status
    assert "scientific=false" in status
    assert "archive=SKIPPED_ONE_ROW_CACHE_CANNOT_COVER_COMPLETE_PAIR_MANIFEST" in status
    assert "decision=DEVELOPMENT_REAL_MODEL_SMOKE_ONLY" in status
    with np.load(output_dir / "frozen_imagewam_cache.npz") as archive:
        assert int(archive["schema_version"].item()) == 2
        assert archive["provenance"].item() == (
            "frozen_imagewam_aligned_cache_development_v2"
        )
        assert not bool(archive["scientific_canonical"].item())


def test_full_cache_exports_and_gates_only_as_non_scientific(tmp_path):
    result, output_dir, invocations = _run(tmp_path, scope="full")
    assert result.returncode == 0, result.stdout
    producer_calls = [
        args for args in invocations if Path(args[0]).name == "produce_geobind_frozen_cache.py"
    ]
    assert len(producer_calls) == 2
    assert "--development-max-rows" not in producer_calls[1]
    assert all(
        "--allow-development-legacy-pairs" in args
        for args in producer_calls
    )
    exporter = next(
        args for args in invocations if Path(args[0]).name == "export_geobind_oracle_archive.py"
    )
    assert "--allow-development-legacy" in exporter
    assert "--allow-development-small" not in exporter
    gate = next(
        args for args in invocations if Path(args[0]).name == "run_geobind_oracle_gate.py"
    )
    assert "--allow-noncanonical-provenance" in gate
    assert "--contract-only" in gate
    status = (output_dir / "pipeline_status.txt").read_text(encoding="utf-8")
    assert "state=completed" in status
    assert "scientific=false" in status
    assert "archive=PASS_DEVELOPMENT_ONLY" in status
    assert "gate=PASS_NON_SCIENTIFIC_CONTRACT_ONLY" in status
    with np.load(output_dir / "frozen_imagewam_cache.npz") as cache:
        assert int(cache["schema_version"].item()) == 2
        assert cache["provenance"].item() == (
            "frozen_imagewam_aligned_cache_development_v2"
        )
    with np.load(
        output_dir / "geobind_oracle_development_v3.npz"
    ) as oracle:
        assert int(oracle["schema_version"].item()) == 3
        assert oracle["provenance"].item() == (
            "robotwin_expert_replanned_development_v3"
        )
        assert not bool(oracle["scientific_canonical"].item())


def test_failed_stage_is_nonzero_and_cannot_leave_a_completed_status(tmp_path):
    result, output_dir, invocations = _run(
        tmp_path,
        scope="one_row",
        FAKE_FAIL_STAGE="producer_preflight",
    )
    assert result.returncode == 17, result.stdout
    assert Path(invocations[-1][0]).name == "produce_geobind_frozen_cache.py"
    status = (output_dir / "pipeline_status.txt").read_text(encoding="utf-8")
    assert "state=failed" in status
    assert "scientific=false" in status
    assert "failed_stage=producer_preflight" in status
    assert "exit_code=17" in status
    assert "state=completed" not in status
