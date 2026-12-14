"""Tests for the Paper 2 main-study draft (no cluster): protocol, schedule, timed actions, action cost,
and the snapshot scrub on every stored pilot snapshot."""
import collections
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from orion_pilot import p2_episode as E
from orion_pilot.p2_scrub import leaks, scrub

ROOT = Path(__file__).resolve().parents[1]
P2, SHA = E.load_protocol(ROOT / "protocol_p2.yaml")
T4B, T4BSHA = E.load_protocol(ROOT / "protocol_t4b.yaml")
T4, T4SHA = E.load_protocol(ROOT / "protocol_t4.yaml")
needs_testbed = pytest.mark.skipif(not (ROOT / "testbed" / "t4_session.py").exists(), reason="orion-testbed only")


def test_classes_sli_timing_and_reset_are_t4b_unchanged():
    assert P2["runs"] == T4B["runs"] and P2["sli"] == T4B["sli"] and P2["timing"] == T4B["timing"]
    r, rb = dict(P2["reset"]), dict(T4B["reset"])
    assert r.pop("golden_dir") == "golden_p2" and rb.pop("golden_dir") == "golden_t4b" and r == rb
    assert P2["design"]["classes"] == ["PFL", "PFB", "PFT", "NPF", "DBF"]


def test_schedule_balance_durations_and_waves():
    s = E.make_schedule(P2, SHA)
    eps = [e for se in s["sessions"] for e in se["episodes"]]
    study = [e for e in eps if e["role"] == "study"]
    assert len(s["sessions"]) == 38 and len(study) == 600 and len(eps) == 676
    c = collections.Counter((e["run"], e["action_at_s"]) for e in study)
    assert len(c) == 40 and set(c.values()) == {15}
    assert {e["action_at_s"] for e in study} == {60, 120, 180, 240, 300, 360, 420, None}
    assert all(90 <= e["fault_duration_s"] <= 510 and isinstance(e["fault_duration_s"], int) for e in study)
    assert [se["wave"] for se in s["sessions"]] == [1] * 19 + [2] * 19
    for se in s["sessions"]:
        assert len(se["episodes"]) <= 18
        assert {se["episodes"][0]["run"], se["episodes"][-1]["run"]} == {"S1", "RPK"}
        assert all("action_at_s" not in e for e in se["episodes"] if e["role"] == "sentinel")
    worst = max(len(se["episodes"]) for se in s["sessions"]) * 830 + 75     # T4b: longest episode 830 s
    assert worst + P2["timing"]["episode_estimate_s"] <= P2["timing"]["session_budget_s"] + 900


def test_committed_schedules_match_and_pilots_are_unchanged():
    assert E.check_schedule(P2, SHA, json.loads((ROOT / "schedule_p2.json").read_text())) == []
    assert E.check_schedule(T4B, T4BSHA, json.loads((ROOT / "schedule_t4b.json").read_text())) == []
    assert E.check_schedule(T4, T4SHA, json.loads((ROOT / "schedule_t4.json").read_text())) == []


def _episode(run, at):
    return next(e for se in E.make_schedule(P2, SHA)["sessions"] for e in se["episodes"]
                if e["role"] == "study" and e["run"] == run and e["action_at_s"] == at)


@pytest.mark.parametrize("at", [60, 300, None])
def test_dry_timed_episode(at):
    ep = _episode("PFL", at)
    r = E.run_episode(P2, ep, dry=True)
    assert r["valid"] and f'duration: "{ep["fault_duration_s"]}s"' in r["chaos_manifest_applied"]
    names = [e["event"] for e in r["events"]]
    if at is None:
        assert not r["action_taken"] and "action" not in names
        assert any(e.get("reason") == "assigned never" for e in r["events"])
    else:
        assert r["action_taken"] and names.count("action") == 1
        assert ("action_scheduled" in names) == (at > 60)
    assert r["pods_end"] == [] and r["features"] is not None and "snapshot" in r


def test_legacy_t4b_episode_has_no_timed_fields():
    ep = next(e for se in E.make_schedule(T4B, T4BSHA)["sessions"] for e in se["episodes"]
              if e["role"] == "study" and e["arm"] == "action")
    r = E.run_episode(T4B, ep, dry=True)
    assert r["action_taken"] and "pods_end" not in r and "action_scheduled" not in [e["event"] for e in r["events"]]


@needs_testbed
def test_driver_dry_run_both_waves(tmp_path):
    env = {**os.environ, "OUT": str(tmp_path)}
    for n in (1, 19, 20, 38):
        r = subprocess.run([sys.executable, "testbed/t4_session.py", "--protocol", "protocol_p2.yaml", "--schedule",
                            "schedule_p2.json", "--session", str(n), "--golden", "golden_store/run-47894359784",
                            "--dry-run"], cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        rec = json.loads((tmp_path / f"p2s{n:02d}" / f"session_{n:02d}.json").read_text())
        assert rec["completed"] and all("action_at_s" in e for e in rec["episodes"])


def test_workflow_points_at_the_main_protocol():
    w = yaml.safe_load((ROOT / ".github" / "workflows" / "p2_main.yml").read_text())
    text = (ROOT / ".github" / "workflows" / "p2_main.yml").read_text()
    assert "--protocol protocol_p2.yaml --schedule schedule_p2.json" in text and "1 <= x <= 38" in text
    assert w["jobs"]["main"]["timeout-minutes"] <= 360


def _stored_episodes(folder):
    sums = folder / "SHA256SUMS.txt"
    if not sums.exists():
        return
    for line in sums.read_text().splitlines():
        name = line.split()[-1]
        z = zipfile.ZipFile(io.BytesIO((folder / name).read_bytes()))
        for n in z.namelist():
            base = n.rsplit("/", 1)[-1]
            if base.startswith("s") and "-" in base and base.endswith(".json") and not base.startswith("session"):
                r = json.loads(z.read(n))
                if (r.get("snapshot") or {}).get("items"):
                    yield name, base, r


@pytest.mark.skipif(not (ROOT / "runs_t4b" / "SHA256SUMS.txt").exists(), reason="no stored pilot snapshots")
def test_scrub_removes_every_injection_trace_and_keeps_the_symptom():
    sys.path.insert(0, str(ROOT / "testbed"))
    from t4b_symptoms import symptom
    n, removed = 0, collections.Counter()
    for folder in ("runs_t4b", "runs_t3b"):
        for zname, base, r in _stored_episodes(ROOT / folder):
            raw = r["snapshot"]
            assert "chaos" in json.dumps(raw["items"]).lower() or r["run"] == "S1"   # the raw input does leak
            sc = scrub(raw, r["t0_wall"])
            assert leaks(sc) == [], (folder, zname, base)
            assert symptom(json.dumps({"items": sc["objects"]})) == symptom(raw["items"]["objects"]["out"])
            assert len(sc["objects"]) == len(json.loads(raw["items"]["objects"]["out"])["items"])
            assert sc["removed"]["describe_pods"] == 1 and "describe_pods" not in sc
            removed.update(sc["removed"])
            n += 1
    assert n >= 68 and removed["events_injector"] > 0 and removed["pause_images"] > 0
