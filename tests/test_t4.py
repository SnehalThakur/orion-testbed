"""Unit tests for the T4 pilot draft (pure parts and dry runs only; no cluster)."""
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
T4, SHA = E.load_protocol(ROOT / "protocol_t4.yaml")
T3 = yaml.safe_load((ROOT / "protocol_t3.yaml").read_text())
P1 = yaml.safe_load((ROOT / "protocol_p1.yaml").read_text())
# The driver and the T3 session lists live in orion-testbed only; their tests skip in orion-pilot.
needs_testbed = pytest.mark.skipif(not (ROOT / "testbed" / "t4_session.py").exists(),
                                   reason="testbed/ exists in orion-testbed only")
SPEC_KEYS = ("class", "target", "strategy", "inject", "action", "chaos_manifest", "cleanup")


def ok_codes(n=9):
    return ["200"] * n


def bad_codes(n=9):
    return ["000"] * n


def test_class_specs_are_copied_unchanged_from_t3():
    assert set(T4["runs"]) == set(T4["design"]["default_instances"])
    for name, spec in T4["runs"].items():
        assert {k: spec.get(k) for k in SPEC_KEYS} == {k: T3["runs"][name].get(k) for k in SPEC_KEYS}, name


def test_sli_and_timing_follow_t3_and_paper1():
    for k in ("probe_interval_s", "request_timeout_s", "round_timeout_s", "expected_codes", "cookie_name",
              "token", "p1_targets", "targets"):
        assert T4["sli"][k] == T3["sli"][k], k
    for k in ("baseline_s", "debounce_k", "manifest_window_s", "min_bad_rounds", "t_action_s"):
        assert T4["timing"][k] == T3["timing"][k], k
    for k in ("t_max_s", "window_w_s", "max_gap_s"):
        assert T4["timing"][k] == P1["timing"][k], k
    assert T4["timing"]["horizons_s"] == P1["analysis"]["horizons_s"]
    assert T4["sli"]["primary"] == "p2"


@needs_testbed
def test_other_points_are_the_session_e_points():
    sys.path.insert(0, str(ROOT / "testbed"))
    import t3_session_b
    e1 = [(r, d) for r, _a, d in t3_session_b.SESSIONS["e1"]]
    assert [(p["run"], p["design"]) for p in T4["design"]["other_points"]] == e1


def test_schedule_size_and_balance():
    s = E.make_schedule(T4, SHA)
    eps = [e for se in s["sessions"] for e in se["episodes"]]
    study = [e for e in eps if e["role"] == "study"]
    assert len(s["sessions"]) == 15 and len(eps) == 174 and len(study) == 144
    per_cell = collections.Counter((e["cell"], e["arm"]) for e in study)
    assert len({c for c, _ in per_cell}) == 26
    for (cell, _arm), n in per_cell.items():
        assert n == (4 if "@" not in cell else 2), cell
    # both arms of a replicate share a session; replicates of a cell never share one
    by_cell = collections.defaultdict(list)
    for se in s["sessions"]:
        arms = collections.Counter((e["cell"], e["rep"]) for e in se["episodes"] if e["role"] == "study")
        assert set(arms.values()) == {2}
        for cell, rep in arms:
            by_cell[cell].append((se["session"], se["wave"]))
    for cell, v in by_cell.items():
        assert len({x[0] for x in v}) == len(v), cell
        assert len({x[1] for x in v}) == min(len(v), 3), cell
    waves = collections.Counter(se["wave"] for se in s["sessions"] for e in se["episodes"] if e["role"] == "study")
    assert set(waves.values()) == {48}


def test_sentinels_open_and_close_every_session_alternating():
    s = E.make_schedule(T4, SHA)
    for se in s["sessions"]:
        first, last = se["episodes"][0], se["episodes"][-1]
        assert first["role"] == last["role"] == "sentinel" and first["arm"] == last["arm"] == "action"
        assert {first["run"], last["run"]} == {"S1", "RPK"}
        assert first["run"] == ("S1" if se["session"] % 2 == 1 else "RPK")
        assert [e["index"] for e in se["episodes"]] == list(range(1, len(se["episodes"]) + 1))
        assert all(e["episode_id"] == f"s{se['session']:02d}-{e['index']:02d}" for e in se["episodes"])


def test_schedule_is_deterministic_and_the_committed_file_matches():
    assert E.make_schedule(T4, SHA) == E.make_schedule(T4, SHA)
    stored = json.loads((ROOT / "schedule_t4.json").read_text())
    assert E.check_schedule(T4, SHA, stored) == []


def test_check_schedule_refuses_a_changed_protocol():
    stored = E.make_schedule(T4, SHA)
    changed = json.loads(json.dumps(T4))
    changed["design"]["seed"] += 1
    probs = E.check_schedule(changed, "0" * 64, stored)
    assert len(probs) == 2


def test_sli_up_rule():
    exp = [200]
    s = [[t, True, ok_codes()] for t in (54, 56, 58)]
    assert E.sli_up(s, 3, exp)
    s[-1] = [58, False, bad_codes()]
    assert not E.sli_up(s, 3, exp)
    assert not E.sli_up(s[:2], 3, exp)        # too few rounds: not up
    s[-1] = [58, False, ok_codes(8) + ["200 body"]]
    assert not E.sli_up(s, 3, exp) and E.sli_up(s, 3, exp, subset=8)


def series(bad_until, step=2.0, t_end=600.0, only_body=False):
    out, t = [], 0.5
    while t <= t_end:
        bad = t < bad_until
        codes = (ok_codes(8) + ["200 body"]) if (bad and only_body) else (bad_codes() if bad else ok_codes())
        out.append([round(t, 2), not bad, codes])
        t += step
    return out


def test_summarise_recovery_and_censoring():
    s = E.summarise(T4, series(100.0))
    assert s["p2"]["manifest"]["manifested"] and s["p2"]["recovery_start_s"] == 100.5
    assert s["p2"]["recovered_by"] == {"135": True, "240": True, "480": True}
    c = E.summarise(T4, series(1000.0))       # never recovers: censored
    assert c["p2"]["recovery_start_s"] is None and not any(c["p2"]["recovered_by"].values())
    late = E.summarise(T4, series(500.0))     # recovers after 480: no full 120 s window, censored
    assert late["p2"]["recovery_start_s"] is None
    b = E.summarise(T4, series(100.0, only_body=True))   # B1-like: only the Phase 2 SLI sees it
    assert b["p2"]["manifest"]["manifested"] and not b["p1"]["manifest"]["manifested"]
    assert b["p1"]["recovery_start_s"] is None and b["p1"]["first_bad_debounced_s"] is None


def test_dry_episodes_follow_the_arm(monkeypatch):
    sched = E.make_schedule(T4, SHA)
    eps = [e for e in sched["sessions"][0]["episodes"] if e["role"] == "study"]
    act = next(e for e in eps if e["arm"] == "action")
    no = next(e for e in eps if e["arm"] == "no_action")
    # in a dry run no rounds exist, so D1 says "not up" and an action episode acts
    r = E.run_episode(T4, act, dry=True)
    assert r["valid"] and r["action_taken"] and r["features"]["up_at_decision_p2"] is False
    assert [e["event"] for e in r["events"]].count("action") == 1
    r = E.run_episode(T4, no, dry=True)
    assert r["valid"] and not r["action_taken"]
    assert next(e for e in r["events"] if e["event"] == "no_action")["reason"] == "assigned no_action"


def test_dry_episode_at_a_design_point_sets_it():
    ep = {"run": "C2", "design": {"replicas": 2, "load_users": 0}, "arm": "no_action", "role": "study"}
    r = E.run_episode(T4, ep, dry=True)
    cmds = [e["cmd"] for e in r["events"] if e["event"] == "design"]
    assert ["scale", "deployment/balancereader", "--replicas=2", "-n", "boa"] in cmds
    assert ["scale", "deployment/loadgenerator", "--replicas=0", "-n", "boa"] in cmds


@needs_testbed
def test_session_driver_dry_run(tmp_path):
    env = {**os.environ, "OUT": str(tmp_path)}
    stored = sorted((ROOT / "runs_t4").rglob("*")) if (ROOT / "runs_t4").exists() else []
    r = subprocess.run([sys.executable, "testbed/t4_session.py", "--session", "13", "--golden",
                        "golden_store/run-47894359784", "--dry-run"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rec = json.loads((tmp_path / "t4s13" / "session_13.json").read_text())
    assert rec["completed"] and len(rec["episodes"]) == 10 and rec["protocol_sha256"] == SHA
    # a dry run writes nothing into the repo: no golden copy, no change to stored pilot records
    assert not (ROOT / "golden_t4").exists()
    assert (sorted((ROOT / "runs_t4").rglob("*")) if (ROOT / "runs_t4").exists() else []) == stored


class FakeCluster:
    """Fake clock, kubectl and probe for run_episode (no cluster). The SLI is bad from injection until
    `bad_until` seconds after it, or until `fix_after` seconds after an action, whichever is first."""

    def __init__(self, bad_until=1e9, fix_after=None, inject_rc=0):
        self.now, self.t0, self.acted_at = 1000.0, None, None
        self.bad_until, self.fix_after, self.inject_rc, self.calls = bad_until, fix_after, inject_rc, []

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += s

    def kubectl(self, args, stdin=None, check=True, dry=False, timeout=None):
        import subprocess as sp
        self.now += 0.3
        self.calls.append((round(self.now - (self.t0 or self.now), 1), list(args)))
        out, rc = "", 0
        if args[:2] in (["patch", "deployment"], ["set", "env"], ["set", "resources"], ["apply", "-f"]) \
                or args[:2] == ["patch", "service"] and "misconfigured" in args[-1]:
            if self.t0 is None and args[:2] != ["patch", "deployment"] or "--type=json" in args:
                self.t0, rc = self.now, self.inject_rc
        if args[:2] in (["rollout", "undo"], ["rollout", "restart"]) or \
                args[:2] == ["patch", "service"] and "misconfigured" not in args[-1] and self.t0:
            self.acted_at = self.now - self.t0
        if "jsonpath={.metadata.annotations.deployment\\.kubernetes\\.io/revision}" in args:
            out = "3"
        elif args[0] == "get" and "-o" in args and args[args.index("-o") + 1] == "json":
            out = json.dumps({"items": [], "spec": {"strategy": {"type": "Recreate"}, "replicas": 1},
                              "status": {"replicas": 1}, "metadata": {"annotations": {}}})
        return sp.CompletedProcess(args, rc, out, "")

    def probe(self, cfg, dry):
        self.now += 0.5
        t = self.now - self.t0 if self.t0 else -1
        fixed = self.acted_at is not None and self.fix_after is not None and t >= self.acted_at + self.fix_after
        bad = 0 <= t < self.bad_until and not fixed
        codes = ["000"] * 9 if bad else ["200"] * 9
        return not bad, codes


def fake_episode(monkeypatch, ep, **kw):
    from orion_pilot import p2_smoke
    f = FakeCluster(**kw)
    monkeypatch.setattr(E.time, "time", f.time)
    monkeypatch.setattr(E.time, "sleep", f.sleep)
    for mod in (E, p2_smoke):
        monkeypatch.setattr(mod, "kubectl", f.kubectl)
    monkeypatch.setattr(E.p2_probe, "probe_round", f.probe)
    monkeypatch.setattr(E.p2_reset, "check", lambda cfg, g, dry=False: {"db_diff": [], "deploy_diff": [], "service_diff": []})
    monkeypatch.setattr(E.p2_reset, "reset", lambda cfg, dry=False: {"ok": True, "steps": [], "duration_s": 73.0})
    monkeypatch.setattr(E.p2_reset, "golden_dir", lambda cfg: ROOT / "golden_store" / "run-47894359784")
    monkeypatch.setattr(E, "obtain_token", lambda cfg, dry: {"code": "200", "token_bytes": 500})
    return E.run_episode(T4, ep, dry=False), f


@needs_testbed
def test_fake_cluster_action_episode(monkeypatch):
    ep = {"run": "C2", "design": {}, "arm": "action", "role": "study", "episode_id": "x"}
    r, f = fake_episode(monkeypatch, ep, fix_after=64.0)
    act = next(e for e in r["events"] if e["event"] == "action")
    assert act["cmd"][-1] == "--to-revision=3" and 60 <= act["t"] < 66
    assert r["features"]["t"] >= 60 and r["features"]["t_done"] <= act["t"]   # D2: features before the action
    assert r["features"]["up_at_decision_p2"] is False and r["action_taken"]
    rs = r["summary"]["p2"]["recovery_start_s"]
    assert act["t"] + 64 <= rs < act["t"] + 68
    assert r["summary"]["p2"]["recovered_by"] == {"135": True, "240": True, "480": True}
    assert r["samples"][-1][0] > 597 and r["valid"]   # rounds run to t_max


@needs_testbed
def test_fake_cluster_no_action_episode_is_censored(monkeypatch):
    ep = {"run": "C2", "design": {}, "arm": "no_action", "role": "study", "episode_id": "x"}
    r, f = fake_episode(monkeypatch, ep)
    assert not r["action_taken"] and f.acted_at is None
    assert r["features"] is not None and r["summary"]["p2"]["recovery_start_s"] is None


@needs_testbed
def test_fake_cluster_up_at_decision_skips_the_action(monkeypatch):
    ep = {"run": "RPK", "design": {}, "arm": "action", "role": "sentinel", "episode_id": "x"}
    r, f = fake_episode(monkeypatch, ep, bad_until=40.0)
    assert not r["action_taken"] and f.acted_at is None
    assert next(e for e in r["events"] if e["event"] == "no_action")["reason"] == "sli_up_at_decision"
    assert 40 <= r["summary"]["p2"]["recovery_start_s"] < 44


@needs_testbed
def test_fake_cluster_rejected_injection_stops_the_session(monkeypatch):
    ep = {"run": "M1", "design": {}, "arm": "action", "role": "study", "episode_id": "x"}
    r, f = fake_episode(monkeypatch, ep, inject_rc=1)
    assert r["valid"] is False and r["invalid_reason"] == "inject_failed" and r["stop_session"]
    assert not r["samples"]
