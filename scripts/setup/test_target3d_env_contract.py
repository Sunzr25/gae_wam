#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]


class Target3DEnvironmentContractTest(unittest.TestCase):
    def test_lock_never_installs_torch(self):
        text = (
            ROOT / "scripts/setup/requirements-target3d-no-torch.lock"
        ).read_text(encoding="utf-8")
        forbidden = re.compile(
            r"^\s*(torch|torchvision)(?:[=<>!~ ]|$)",
            flags=re.IGNORECASE | re.MULTILINE,
        )
        self.assertIsNone(forbidden.search(text))

    def test_setup_is_explicit_and_no_deps(self):
        text = (ROOT / "scripts/setup/setup_target3d_env.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('TARGET3D_SETUP_INSTALL="${TARGET3D_SETUP_INSTALL:-false}"', text)
        self.assertIn("-m venv --system-site-packages", text)
        self.assertIn("-m pip install --no-deps --requirement", text)
        self.assertNotIn("rm -rf", text)

    def test_zero_launchers_use_python_bin(self):
        expected = '"${PYTHON_BIN}" -m accelerate.commands.launch'
        for name in ("train_zero1.sh", "train_zero2.sh"):
            text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
