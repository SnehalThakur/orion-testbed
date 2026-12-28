"""End-to-end demonstration: protocol, schedule, view, guard, parser, frozen gate, dry runs. No cluster needed."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))

from orion_pilot import e2e, p2_episode as E  # noqa: E402
from orion_pilot.p2_scrub import scrub  # noqa: E402


def test_schedule_matches_protocol():
    cfg, sha = E.load_protocol(ROOT / "protocol_e2e.yaml")
    sched = json.loads((ROOT / "schedule_e2e.json").read_text())
    assert sched == e2e.make_schedule(cfg, sha)
    incs = [i for s in sched["sessions"] for i in s["incidents"]]
    assert len(incs) == 40 and all(90 <= i["fault_duration_s"] <= 510 for i in incs)
    assert sorted({i["run"] for i in incs}) == sorted(cfg["e2e"]["classes"])


def test_testbed_is_study2s():
    a = yaml.safe_load((ROOT / "protocol_s2.yaml").read_text())
    b = yaml.safe_load((ROOT / "protocol_e2e.yaml").read_text())
    for k in ("namespace", "sli", "timing", "reset", "testbed", "live_preflight"):
        assert a[k] == b[k], k
    for c in b["e2e"]["classes"]:
        assert a["runs"][c] == b["runs"][c], c
    assert b["e2e"]["model_digest"].startswith("845dbda0")


def test_menu_has_no_stateful_restart():
    assert not any("mongodb" in m or "redis" in m or "memcached" in m for m in e2e.MENU)
    assert e2e.MENU[-1] == "escalate"


@pytest.mark.parametrize("txt,ok", [
    ('{"component": "x", "action": "restart deployment/nginx-thrift", "reason": "r"}', True),
    ('<think>a</think> {"component": "x", "action": "escalate", "reason": "r"}', True),
    ('{"component": "x", "action": "restart deployment/post-storage-mongodb", "reason": "r"}', False),
    ("not json", False)])
def test_parse(txt, ok):
    assert e2e.parse(txt)[1] is ok


def test_guard():
    seen = {"post-storage-service", "nginx-thrift"}
    mk = lambda a: {"component": "c", "action": a, "reason": ""}  # noqa: E731
    assert e2e.guard(mk("restart deployment/post-storage-service"), seen) == ("post-storage-service", "passed")
    assert e2e.guard(mk("restart deployment/user-service"), seen)[0] is None
    assert e2e.guard(mk("escalate"), seen)[0] is None
    assert e2e.guard(None, seen) == (None, "invalid answer")


def test_gate_wait():
    g = {"choice": {"all_ready": {"240": 180}, "not_ready:x": {"240": None}}}
    assert e2e.gate_wait(g, "all_ready", 240) == 180
    assert e2e.gate_wait(g, "not_ready:x", 240) is None
    assert e2e.gate_wait(g, "never seen", 240) == 60


def _pilot_records():
    for z in sorted((ROOT / "runs_s2p").glob("*.zip")):
        zz = zipfile.ZipFile(io.BytesIO(z.read_bytes()))
        for n in zz.namelist():
            b = n.rsplit("/", 1)[-1]
            if b.startswith("s0") and b.endswith(".json"):
                yield json.loads(zz.read(n))


def test_view_on_pilot_snapshots_is_compact_and_shows_the_runbook_target():
    cfg = yaml.safe_load((ROOT / "protocol_e2e.yaml").read_text())
    n = 0
    for r in _pilot_records():
        if r["run"] not in cfg["e2e"]["classes"]:
            continue
        text, seen = e2e.view(scrub(r["snapshot"], r["t0_wall"]), ["x"], 40.0)
        assert len(text) < 6000
        assert cfg["runs"][r["run"]]["action"][2].split("/")[1] in seen
        assert "chaos" not in text.lower() and "s2-p" not in text and "s2-n" not in text and "s2-dbf" not in text
        n += 1
    assert n == 10


def test_fit_gate_runs_on_study2_shaped_records():
    import p2_analyze as A
    import e2e_fit_gate as F
    T = A.table(A.load(ROOT / "runs_s2p"))
    ch = F.fit(T, b_gate=20)
    assert set(ch) and all(set(v) == {"135", "240", "480"} for v in ch.values())


def test_dry_incident(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg, _ = E.load_protocol(ROOT / "protocol_e2e.yaml")
    inc = {"incident_id": "e01-01", "session": 1, "index": 1, "run": "NPC", "fault_duration_s": 200}
    rec = e2e.run_incident(cfg, inc, {"choice": {}}, "http://localhost:9", 3, dry=True)
    assert rec["valid"] and rec["runbook_action"][2] == "deployment/nginx-thrift"


def test_dry_session():
    env = dict(os.environ, OUT=str(ROOT / ".pytest_out_e2e"))
    r = subprocess.run([sys.executable, "testbed/e2e_session.py", "--protocol", "protocol_e2e.yaml", "--schedule",
                        "schedule_e2e.json", "--session", "1", "--pilot", "3", "--dry-run"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "session_done" in r.stdout


def test_demonstration_refuses_without_frozen_gate():
    env = dict(os.environ, OUT=str(ROOT / ".pytest_out_e2e"))
    r = subprocess.run([sys.executable, "testbed/e2e_session.py", "--protocol", "protocol_e2e.yaml", "--schedule",
                        "schedule_e2e.json", "--session", "1", "--dry-run"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "gate file" in r.stdout
