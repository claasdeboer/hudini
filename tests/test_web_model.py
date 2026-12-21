"""Runs the JavaScript tests of the viewer's timeline model.

The model is plain JavaScript with no build step, so its tests run
under Node's own test runner. They are skipped when Node is not
installed.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).parent / "js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_timeline_model_passes_its_javascript_tests():
    result = subprocess.run(
        ["node", "--test", str(TESTS)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
