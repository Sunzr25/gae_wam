#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE_PATH = Path(__file__).with_name("audit_target3d_readiness.py")
SPEC = importlib.util.spec_from_file_location("target3d_readiness", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class ReadinessAuditTest(unittest.TestCase):
    def test_simple_env_does_not_execute_shell(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                "GOOD=/tmp/value\n# ignored\nBAD LINE=x\nCOMMAND=$(touch /tmp/never)\n",
                encoding="utf-8",
            )
            values = AUDIT.read_simple_env(path)
            self.assertEqual(values["GOOD"], "/tmp/value")
            self.assertNotIn("BAD LINE", values)
            self.assertEqual(values["COMMAND"], "$(touch /tmp/never)")

    def test_manifest_gate_checks_contract_and_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("masks", "valid"):
                (root / f"{name}.npy").touch()
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "format": "packed_frames_v1",
                        "status": "complete",
                        "num_frames": 5,
                        "num_cameras": 2,
                        "files": {"masks": "masks.npy", "valid": "valid.npy"},
                    }
                ),
                encoding="utf-8",
            )
            passed = AUDIT.manifest_gate(
                root,
                expected_format="packed_frames_v1",
                expected_cameras=2,
                required_files=("masks", "valid"),
            )
            self.assertEqual(passed["status"], "pass")
            failed = AUDIT.manifest_gate(
                root,
                expected_format="packed_frames_v1",
                expected_cameras=3,
                required_files=("masks", "valid", "confidence"),
            )
            self.assertEqual(failed["status"], "fail")
            self.assertEqual(failed["missing_file_keys"], ["confidence"])

    def test_qwen_cache_minimum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(2):
                (root / f"{index}.qwen3_flux2_len512.pt").touch()
            self.assertEqual(AUDIT.qwen_cache_gate(root, 2)["status"], "pass")
            self.assertEqual(AUDIT.qwen_cache_gate(root, 3)["status"], "fail")


if __name__ == "__main__":
    unittest.main()
