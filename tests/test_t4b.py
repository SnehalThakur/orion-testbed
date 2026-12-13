"""Tests for the T4b pilot draft (no cluster)."""
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from orion_pilot import p2_episode as E

ROOT = Path(__file__).resolve().parents[1]
T4B, SHA = E.load_protocol(ROOT / "protocol_t4b.yaml")
T3B = yaml.safe_load((ROOT / "protocol_t3b.yaml").read_text())
T4, T4SHA = E.load_protocol(ROOT / "protocol_t4.yaml")
needs_testbed = pytest.mark.skipif(not (ROOT / "testbed" / "t4_session.py").exists(), reason="orion-testbed only")


def test_classes_and_sentinels_are_copied_unchanged():
    for k in ("PFL", "PFB", "PFT", "NPF", "DBF"):
        assert T4B["runs"][k] == T3B["runs"][k], k
    for k in ("S1", "RPK"):
        assert T4B["runs"][k] == T4["runs"][k], k
    assert set(T4B["runs"]) == {"PFL", "PFB", "PFT", "NPF", "DBF", "S1", "RPK"}


def test_sli_timing_reset_follow_t3b_and_t4():
    assert T4B["sli"] == T4["sli"] and T4B["timing"] == T3B["timing"]
    r, r4 = dict(T4B["reset"]), dict(T4["reset"])
    assert r.pop("golden_dir") == "golden_t4b" and r4.pop("golden_dir") == "golden_t4" and r == r4


def test_database_is_never_scaled():
    assert not any(p["run"] == "DBF" and "replicas" in p["design"] for p in T4B["design"]["other_points"])
    for p in T4B["design"]["other_points"]:
        assert set(p["design"]) <= {"replicas", "load_users"}


def test_schedule_size_balance_and_fixed_duration():
    s = E.make_schedule(T4B, SHA)
    eps = [e for se in s["sessions"] for e in se["episodes"]]
    study = [e for e in eps if e["role"] == "study"]
    assert len(s["sessions"]) == 6 and len(study) == 56 and len(eps) == 68
    c = collections.Counter((e["cell"], e["arm"]) for e in study)
    assert len(c) == 28 and set(c.values()) == {2}
    for e in eps:
        transient = "__DURATION__" in (T4B["runs"][e["run"]].get("chaos_manifest") or "")
        assert e.get("fault_duration_s") == (300 if transient else None), e["episode_id"]
    for se in s["sessions"]:
        pairs = collections.Counter((e["cell"], e["rep"]) for e in se["episodes"] if e["role"] == "study")
        assert set(pairs.values()) == {2}
        assert {se["episodes"][0]["run"], se["episodes"][-1]["run"]} == {"S1", "RPK"}


def test_committed_schedules_match_and_t4_is_unchanged():
    assert E.check_schedule(T4B, SHA, json.loads((ROOT / "schedule_t4b.json").read_text())) == []
    assert E.check_schedule(T4, T4SHA, json.loads((ROOT / "schedule_t4.json").read_text())) == []
    assert all("fault_duration_s" not in e for se in E.make_schedule(T4, T4SHA)["sessions"] for e in se["episodes"])


def test_dry_episode_uses_300_s_and_design_point():
    ep = next(e for se in E.make_schedule(T4B, SHA)["sessions"] for e in se["episodes"]
              if e["run"] == "PFB" and e["design"] == {"replicas": 2} and e["arm"] == "action")
    r = E.run_episode(T4B, ep, dry=True)
    assert r["valid"] and r["action_taken"] and 'duration: "300s"' in r["chaos_manifest_applied"]
    assert ["scale", "deployment/balancereader", "--replicas=2", "-n", "boa"] in \
        [e["cmd"] for e in r["events"] if e["event"] == "design"]


@needs_testbed
def test_driver_dry_run_all_sessions(tmp_path):
    env = {**os.environ, "OUT": str(tmp_path)}
    for n in range(1, 7):
        r = subprocess.run([sys.executable, "testbed/t4_session.py", "--protocol", "protocol_t4b.yaml", "--schedule",
                            "schedule_t4b.json", "--session", str(n), "--golden", "golden_store/run-47894359784",
                            "--dry-run"], cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        rec = json.loads((tmp_path / f"t4bs{n:02d}" / f"session_{n:02d}.json").read_text())
        assert rec["completed"] and rec["protocol_sha256"] == SHA
    assert not (ROOT / "golden_t4b").exists()
