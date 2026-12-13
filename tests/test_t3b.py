"""Tests for the T3b smoke draft: protocol, transient-fault templating, raw snapshot, driver (no cluster)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from orion_pilot import p2_episode as E, p2_snapshot as SN

ROOT = Path(__file__).resolve().parents[1]
T3B, SHA = E.load_protocol(ROOT / "protocol_t3b.yaml")
T4 = yaml.safe_load((ROOT / "protocol_t4.yaml").read_text())
P1 = yaml.safe_load((ROOT / "protocol_p1.yaml").read_text())
needs_testbed = pytest.mark.skipif(not (ROOT / "testbed" / "t3b_session.py").exists(),
                                   reason="testbed/ exists in orion-testbed only")


def manifest(name, d=120):
    return yaml.safe_load(T3B["runs"][name]["chaos_manifest"].replace("__DURATION__", f"{d}s"))


def test_every_class_is_a_transient_chaos_fault_with_matching_cleanup():
    assert set(T3B["runs"]) == {"PFL", "PFB", "PFT", "DBF", "NPF", "NPB", "PFB1", "PFL1"}
    for name, spec in T3B["runs"].items():
        m = manifest(name)
        assert m["spec"]["duration"] == "120s" and m["metadata"]["namespace"] == "boa"
        assert m["kind"] in ("PodChaos", "NetworkChaos")
        assert spec["cleanup"][:3] == ["delete", m["kind"].lower(), m["metadata"]["name"]]
        assert spec["action"][:2] == ["rollout", "restart"] and spec["action"][-2:] == ["-n", "boa"]
        assert "__DURATION__" in spec["chaos_manifest"]


def test_pfl_is_paper1_pod_failure_with_a_variable_duration():
    p1 = P1["fault_classes"]["pod_failure_ledgerwriter_300s"]
    a = yaml.safe_load(p1["chaos_manifest"])
    b = manifest("PFL", 300)
    assert a["spec"] == b["spec"] and a["kind"] == b["kind"]
    assert T3B["runs"]["PFL"]["action"] == p1["action"]


def test_sli_timing_and_reset_follow_t4():
    assert T3B["sli"] == T4["sli"]
    for k, v in T4["timing"].items():
        if k not in ("episode_estimate_s",):
            assert T3B["timing"][k] == v, k
    assert T3B["timing"]["snapshot_at_s"] + T3B["timing"]["snapshot_wait_s"] <= T3B["timing"]["t_action_s"] + 20
    r3, r4 = dict(T3B["reset"]), dict(T4["reset"])
    assert r3.pop("golden_dir") == "golden_t3b" and r4.pop("golden_dir") == "golden_t4" and r3 == r4
    assert "snapshot_at_s" not in T4["timing"]        # the T4 protocol is unchanged


@needs_testbed
def test_parts_cover_every_class_once():
    sys.path.insert(0, str(ROOT / "testbed"))
    import t3b_session
    seen = []
    for part, runs in T3B["smoke"]["parts"].items():
        eps = t3b_session.plan(T3B, part)
        assert len(eps) == len(runs) * 4 and len({e["episode_id"] for e in eps}) == len(eps)
        assert all(e["design"] == T3B["smoke"].get("part_design", {}).get(part, {}) for e in eps)
        assert {(e["run"], e["fault_duration_s"], e["arm"]) for e in eps} == \
            {(r, d, a) for r in runs for d in (120, 360) for a in ("no_action", "action")}
        seen += runs
    assert sorted(seen) == sorted(T3B["runs"])


def test_dry_episode_applies_the_duration_and_snapshots_before_acting():
    ep = {"run": "PFB", "arm": "action", "role": "smoke", "design": {}, "fault_duration_s": 360, "episode_id": "x"}
    r = E.run_episode(T3B, ep, dry=True)
    assert r["valid"] and r["action_taken"]
    assert 'duration: "360s"' in r["chaos_manifest_applied"] and "__DURATION__" not in r["chaos_manifest_applied"]
    names = [e["event"] for e in r["events"]]
    assert names.index("snapshot_start") < names.index("snapshot_done") < names.index("action")
    assert r["snapshot"]["dry"] is True


def test_missing_duration_is_invalid_before_any_injection():
    ep = {"run": "PFB", "arm": "action", "role": "smoke", "design": {}, "episode_id": "x"}
    r = E.run_episode(T3B, ep, dry=True)
    assert r["valid"] is False and r["invalid_reason"] == "no_fault_duration"
    assert "inject" not in [e["event"] for e in r["events"]]


def test_capture_reads_objects_events_describe_and_logs_but_no_secrets(monkeypatch):
    calls = []
    pod = {"kind": "Pod", "metadata": {"name": "balancereader-1"},
           "status": {"containerStatuses": [{"name": "balancereader", "restartCount": 2}]}}
    probe = {"kind": "Pod", "metadata": {"name": "sli-probe"}, "status": {"containerStatuses": [{"name": "c"}]}}

    def fake(args, stdin=None, check=True, dry=False, timeout=None):
        calls.append(args)
        out = json.dumps({"items": [pod, probe]}) if args[:2] == ["get", SN.KINDS] else "x"
        return subprocess.CompletedProcess(args, 0, out, "")
    monkeypatch.setattr(SN, "kubectl", fake)
    s = SN.capture(T3B)
    assert set(s["items"]) == {"objects", "events", "describe_pods", "logs"}
    assert set(s["items"]["logs"]) == {"balancereader-1/balancereader", "balancereader-1/balancereader/previous"}
    assert s["calls"] == 5 and s["failed_calls"] == []
    assert not any("secret" in " ".join(c) for c in calls)
    assert "secrets" not in SN.KINDS and "chaos" not in SN.KINDS


def test_fake_cluster_transient_episode(monkeypatch):
    from test_t4 import FakeCluster
    from orion_pilot import p2_smoke
    f = FakeCluster(bad_until=1e9, fix_after=30.0)
    monkeypatch.setattr(E.time, "time", f.time)
    monkeypatch.setattr(E.time, "sleep", f.sleep)
    for mod in (E, p2_smoke, SN):
        monkeypatch.setattr(mod, "kubectl", f.kubectl)
    monkeypatch.setattr(E.p2_probe, "probe_round", f.probe)
    monkeypatch.setattr(E.p2_reset, "check", lambda cfg, g, dry=False: {"db_diff": [], "deploy_diff": [], "service_diff": []})
    monkeypatch.setattr(E.p2_reset, "reset", lambda cfg, dry=False: {"ok": True, "steps": [], "duration_s": 73.0})
    monkeypatch.setattr(E.p2_reset, "golden_dir", lambda cfg: ROOT / "golden_store" / "run-47894359784")
    monkeypatch.setattr(E, "obtain_token", lambda cfg, dry: {"code": "200", "token_bytes": 500})
    ep = {"run": "DBF", "arm": "action", "role": "smoke", "design": {}, "fault_duration_s": 120, "episode_id": "x"}
    r = E.run_episode(T3B, ep, dry=False)
    ev = {e["event"]: e for e in r["events"]}
    assert r["valid"] and r["action_taken"] and r["snapshot"] is not None
    assert 40 <= ev["snapshot_start"]["t"] < ev["snapshot_done"]["t"] <= ev["action"]["t"]
    assert ev["action"]["t"] >= 60 and "cleanup" in ev
    assert ev["cleanup"]["rc"] == 0 and r["summary"]["p2"]["recovery_start_s"] is not None


@needs_testbed
def test_driver_dry_run(tmp_path):
    env = {**os.environ, "OUT": str(tmp_path)}
    r = subprocess.run([sys.executable, "testbed/t3b_session.py", "--part", "g3", "--golden",
                        "golden_store/run-47894359784", "--dry-run"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rec = json.loads((tmp_path / "t3bg3" / "part_g3.json").read_text())
    assert rec["completed"] and len(rec["episodes"]) == 8 and rec["protocol_sha256"] == SHA
    assert not (ROOT / "golden_t3b").exists()


def test_partial_failure_classes_differ_from_full_only_in_mode():
    for one, full in (("PFB1", "PFB"), ("PFL1", "PFL")):
        a, b = manifest(one), manifest(full)
        assert a["spec"]["mode"] == "one" and b["spec"]["mode"] == "all"
        a["spec"]["mode"] = "all"
        assert a["spec"] == b["spec"] and T3B["runs"][one]["action"] == T3B["runs"][full]["action"]
    assert T3B["smoke"]["part_design"] == {"g4": {"replicas": 2}}


def test_dry_partial_failure_episode_scales_to_two_first():
    ep = {"run": "PFB1", "arm": "no_action", "role": "smoke", "design": {"replicas": 2}, "fault_duration_s": 120,
          "episode_id": "x"}
    r = E.run_episode(T3B, ep, dry=True)
    names = [e["event"] for e in r["events"]]
    cmds = [e["cmd"] for e in r["events"] if e["event"] == "design"]
    assert ["scale", "deployment/balancereader", "--replicas=2", "-n", "boa"] in cmds
    assert names.index("design") < names.index("inject") and 'mode: one' in r["chaos_manifest_applied"]
