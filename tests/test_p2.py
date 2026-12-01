"""Unit tests for the Phase 2 T3 draft code (pure parts and dry runs only; no cluster)."""
import json
from pathlib import Path

import yaml

from orion_pilot import p2_probe, p2_reset, p2_smoke

ROOT = Path(__file__).resolve().parents[1]
T3 = yaml.safe_load((ROOT / "protocol_t3.yaml").read_text())
P1 = yaml.safe_load((ROOT / "protocol_p1.yaml").read_text())


def test_first_targets_are_exactly_the_p1_sli():
    n = T3["sli"]["p1_targets"]
    assert n == 8
    assert T3["sli"]["targets"][:n] == P1["sli"]["targets"]
    for k in ("probe_interval_s", "request_timeout_s", "round_timeout_s", "expected_codes", "token"):
        assert T3["sli"][k] == P1["sli"][k]
    for k in ("baseline_s", "debounce_k", "manifest_window_s", "min_bad_rounds", "t_action_s"):
        assert T3["timing"][k] == P1["timing"][k]


def test_plain_and_auth_targets_unchanged_from_runner():
    from orion_pilot import runner
    cfg = {"sli": {**P1["sli"]}}
    assert p2_probe.probe_script(cfg) == runner.probe_script(cfg)


def test_body_target_command():
    cmd = p2_probe.target_cmd({"url": "http://frontend:80/home", "cookie": True, "body_must_not_contain": "$---"},
                              2, "/tmp/orion_token")
    assert cmd.startswith("rm -f /tmp/orion_body; curl")
    assert '-b "token=$(cat /tmp/orion_token 2>/dev/null)"' in cmd
    assert "grep -qF -e '$---' /tmp/orion_body" in cmd
    assert cmd.endswith("echo")


def test_body_marker_with_quote_is_refused():
    try:
        p2_probe.target_cmd({"url": "u", "body_must_not_contain": "a'b"}, 2, "/t")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_round_ok_body_flag_and_subset():
    codes = ["200"] * 8 + ["200 body"]
    assert not p2_probe.round_ok(codes, [200])
    assert p2_probe.round_ok(codes, [200], subset=8)
    assert not p2_probe.round_ok(["000"] + ["200"] * 8, [200], subset=8)


def _dep(template_cmd=None, strategy="RollingUpdate", replicas=1, rv="1"):
    c = {"name": "x", "image": "img"}
    if template_cmd:
        c["command"] = template_cmd
    return {"apiVersion": "apps/v1", "kind": "Deployment",
            "metadata": {"name": "x", "namespace": "boa", "resourceVersion": rv, "uid": "u", "generation": 3,
                         "creationTimestamp": "t", "managedFields": [],
                         "annotations": {"deployment.kubernetes.io/revision": rv}},
            "spec": {"replicas": replicas, "strategy": {"type": strategy},
                     "template": {"metadata": {"labels": {"app": "x"}}, "spec": {"containers": [c]}}},
            "status": {"readyReplicas": 1}}


def test_spec_hash_sees_faults_and_design_points_only():
    base = p2_reset.spec_hash(_dep())
    assert p2_reset.spec_hash(_dep(rv="9")) == base                       # runtime metadata ignored
    assert p2_reset.spec_hash(_dep(template_cmd=["/orion-missing"])) != base
    assert p2_reset.spec_hash(_dep(strategy="Recreate")) != base
    assert p2_reset.spec_hash(_dep(replicas=0)) != base
    assert p2_reset.spec_hash(_dep(replicas=0), with_replicas=False) == p2_reset.spec_hash(_dep(), with_replicas=False)


def test_clean_for_replace():
    d = p2_reset.clean_for_replace(_dep())
    assert "status" not in d
    for k in ("resourceVersion", "uid", "generation", "creationTimestamp", "managedFields", "annotations"):
        assert k not in d["metadata"]
    assert d["spec"] == _dep()["spec"]


def test_restore_script_is_one_transaction():
    s = p2_reset.restore_script("TRUNCATE transactions RESTART IDENTITY;", b"COPY x FROM stdin;\n1\n\\.\n")
    assert s.startswith(b"BEGIN;\nTRUNCATE transactions RESTART IDENTITY;\n")
    assert s.endswith(b"\nCOMMIT;\n")
    assert b"\r" not in s


def test_compare():
    assert p2_reset.compare({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 0}) == ["b", "c"]
    assert p2_reset.compare({"a": 1}, {"a": 1}) == []


def test_new_ready_pod():
    def pod(name, ready, deleting=False):
        md = {"name": name, **({"deletionTimestamp": "t"} if deleting else {})}
        return {"metadata": md, "status": {"conditions": [{"type": "Ready", "status": "True" if ready else "False"}]}}
    assert not p2_reset.new_ready_pod({"items": [pod("old", True)]}, ["old"])
    assert not p2_reset.new_ready_pod({"items": [pod("old", True, True), pod("new", False)]}, ["old"])
    assert p2_reset.new_ready_pod({"items": [pod("new", True)]}, ["old"])


def test_manifest_summary_rule():
    s = [[2.0, True, ["200"] * 9], [4.0, False, ["000"] + ["200"] * 8], [6.0, False, ["000"] + ["200"] * 8],
         [8.0, False, ["000"] + ["200"] * 8], [70.0, False, ["000"] + ["200"] * 8]]
    r = p2_smoke.manifest_summary(s, 60, 3, 3, None, [200])
    assert r == {"rounds": 4, "bad_rounds": 3, "longest_bad_run": 3, "manifested": True}
    body_only = [[t, False, ["200"] * 8 + ["200 body"]] for t in (2.0, 4.0, 6.0)]
    assert not p2_smoke.manifest_summary(body_only, 60, 3, 3, 8, [200])["manifested"]
    assert p2_smoke.manifest_summary(body_only, 60, 3, 3, None, [200])["manifested"]


def test_failing_targets():
    tg = ["a", {"url": "b", "auth": True}]
    f = p2_smoke.failing_targets([[1, False, ["200", "500"]], [2, False, ["000", "500"]]], tg, [200])
    assert f == {"a": 1, "b": 2}


def test_strategy_patch():
    assert json.loads(p2_smoke.strategy_patch("Recreate")) == {"spec": {"strategy": {"type": "Recreate", "rollingUpdate": None}}}


def test_every_enabled_run_is_well_formed():
    for rid, r in T3["runs"].items():
        assert isinstance(r["action"], list), rid
        if r.get("enabled", True):
            assert r["inject"] and all(isinstance(x, str) for x in r["inject"]), rid
            assert "boa" in r["inject"] and "boa" in r["action"], rid
            assert r.get("strategy") in (None, "RollingUpdate", "Recreate"), rid


def test_dry_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "protocol_t3.yaml").write_text((ROOT / "protocol_t3.yaml").read_text())
    assert p2_reset.main(["--protocol", "protocol_t3.yaml", "--dry-run", "reset"]) == 0
    assert p2_smoke.main(["--protocol", "protocol_t3.yaml", "--run", "C2", "--dry-run"]) == 0
    assert not (tmp_path / "runs_t3").exists() and not (tmp_path / "golden_t3").exists()
