"""Every script in examples/ runs offline and exits cleanly, so the examples cannot go stale."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted(p for p in (ROOT / "examples").glob("*.py") if p.name != "scripted.py")


def test_examples_are_found():
    assert {p.stem for p in EXAMPLES} >= {"basic", "memory", "federation", "compiled"}


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(path, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    # From a temporary directory, so an example cannot leave files in the repository
    out = subprocess.run([sys.executable, str(path)], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip()
    assert list(tmp_path.iterdir()) == []
