"""T4b pilot analysis on the stored artifacts (orion-testbed only; skips where runs_t4b/ is absent)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "runs_t4b" / "SHA256SUMS.txt").exists(), reason="no runs_t4b/")


def test_analysis_reproduces_the_stored_summary(tmp_path):
    for f in (ROOT / "runs_t4b").glob("*.zip"):
        shutil.copy(f, tmp_path)
    shutil.copy(ROOT / "runs_t4b" / "SHA256SUMS.txt", tmp_path)
    out = subprocess.run([sys.executable, "testbed/t4b_analyze.py", str(tmp_path)], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    stored = ROOT / "runs_t4b" / "analysis"
    assert out == (stored / "t4b_pilot_summary.txt").read_text()
    assert (tmp_path / "analysis" / "t4b_pilot_summary.json").read_text() == \
        (stored / "t4b_pilot_summary.json").read_text()
    s = json.loads((stored / "t4b_pilot_summary.json").read_text())
    assert s["counts"]["episodes"] == 68 and s["counts"]["valid"] == 68 and s["snapshots"]["late"] == 0
