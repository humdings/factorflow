"""Docstring coverage, and the README listings stay runnable."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHORT_EXAMPLES = ("factors.py", "bars.py")


def test_readme_embeds_short_examples_and_their_output():
    readme = (ROOT / "README.md").read_text()
    for name in SHORT_EXAMPLES:
        script = (ROOT / "examples" / name).read_text().strip()
        assert script in readme, name
        proc = subprocess.run(
            [sys.executable, str(ROOT / "examples" / name)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() in readme, proc.stdout


def test_quickstart_runs():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "quickstart.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for line in (
        "sealed live row matches batch, including the custom factor",
        "volume bars: 4 sealed, no open bar",
        "clock bars: first minute traded, later minutes forward-filled the close",
        "XNYS 1min bars: early close 210, regular session 390, holiday 0",
    ):
        assert line in proc.stdout


def test_public_docstring_coverage():
    proc = subprocess.run(
        [sys.executable, "-m", "interrogate", "src/factorflow"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
