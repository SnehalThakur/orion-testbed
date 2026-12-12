"""T4 pilot analysis on the stored artifacts (orion-testbed only; skips where runs_t4/ is absent)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "runs_t4" / "SHA256SUMS.txt").exists(), reason="no runs_t4/")


def test_analysis_reproduces_the_stored_summary(tmp_path):
    import shutil
    for f in (ROOT / "runs_t4").glob("*.zip"):
        shutil.copy(f, tmp_path)
    shutil.copy(ROOT / "runs_t4" / "SHA256SUMS.txt", tmp_path)
    out = subprocess.run([sys.executable, "testbed/t4_analyze.py", str(tmp_path)], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    stored = ROOT / "runs_t4" / "analysis"
    assert out == (stored / "t4_pilot_summary.txt").read_text()
    assert (tmp_path / "analysis" / "t4_pilot_summary.json").read_text() == (stored / "t4_pilot_summary.json").read_text()
    assert (tmp_path / "analysis" / "t4_episodes.csv").read_text() == (stored / "t4_episodes.csv").read_text()
    s = json.loads((stored / "t4_pilot_summary.json").read_text())
    assert s["counts"]["episodes"] == 174 and s["counts"]["valid"] == 174 and s["counts"]["sessions"] == 15
