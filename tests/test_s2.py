"""Study 2 (Social Network replication): protocol, schedule, application layer, manifest deviations, dry runs.
None of these need a cluster."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))

from orion_pilot import p2_agent, p2_episode as E, p2_probe, s2_agent, s2_sn  # noqa: E402
import sn_manifests  # noqa: E402

# Study 1 files registered with P2-main-1 (OSF); Study 2 must not change them.
FROZEN = {"protocol_p2.yaml": "e60077b346e9", "testbed/p2_analyze.py": "2ae01df1029a",
          "orion_pilot/p2_policy.py": "51973c7e2341", "orion_pilot/p2_agent.py": "90c9a99f9d12",
          "orion_pilot/p2_scrub.py": "ebdaec55", "orion_pilot/p2_episode.py": "70a28162"}


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def test_study1_files_unchanged():
    for p, prefix in FROZEN.items():
        assert sha(p).startswith(prefix), p


@pytest.mark.parametrize("proto,sched", [("protocol_s2.yaml", "schedule_s2.json"),
                                         ("protocol_s2_pilot.yaml", "schedule_s2_pilot.json")])
def test_schedule_matches_protocol(proto, sched):
    cfg, h = E.load_protocol(ROOT / proto)
    assert E.check_schedule(cfg, h, json.loads((ROOT / sched).read_text())) == []


def test_main_design_equals_study1_design():
    s1 = yaml.safe_load((ROOT / "protocol_p2.yaml").read_text())
    s2 = yaml.safe_load((ROOT / "protocol_s2.yaml").read_text())
    for k in ("action_times_s", "reps_per_class_and_time", "fault_duration_s", "sessions", "waves"):
        assert s1["design"][k] == s2["design"][k], k
    assert len(s1["design"]["classes"]) == len(s2["design"]["classes"]) == 5
    assert s1["timing"] == s2["timing"]
    for k in ("probe_interval_s", "request_timeout_s", "round_timeout_s", "expected_codes", "primary"):
        assert s1["sli"][k] == s2["sli"][k], k
    assert s2["design"]["seed"] != s1["design"]["seed"]


def test_pilot_differs_from_main_only_where_stated():
    m = yaml.safe_load((ROOT / "protocol_s2.yaml").read_text())
    p = yaml.safe_load((ROOT / "protocol_s2_pilot.yaml").read_text())
    for k in set(m) | set(p):
        if k == "testbed":
            pinned = {x for x in m[k] if x.endswith("_sha256")}
            assert {x: v for x, v in m[k].items() if x not in pinned} == p[k]
        elif k not in ("protocol_version", "out_dir", "out_prefix", "design"):
            assert m.get(k) == p.get(k), k
    assert p["design"]["classes"] == m["design"]["classes"]


def test_runs_are_in_namespace_sn_and_shared_symptom_pair():
    cfg = yaml.safe_load((ROOT / "protocol_s2.yaml").read_text())
    for name in cfg["design"]["classes"]:
        r = cfg["runs"][name]
        assert "__DURATION__" in r["chaos_manifest"] and "namespace: sn" in r["chaos_manifest"]
        assert r["action"][-2:] == ["-n", "sn"] and r["cleanup"][-3:-1] == ["-n", "sn"]
    kinds = {n: yaml.safe_load(cfg["runs"][n]["chaos_manifest"].replace("__DURATION__", "1s"))["kind"]
             for n in cfg["design"]["classes"]}
    assert [n for n, k in kinds.items() if k == "NetworkChaos"] == ["NPC", "NPH"]


def test_probe_commands_are_quoted():
    get = s2_sn.target_cmd("http://h:8080/a?x=1&y=2", 2)
    assert "'http://h:8080/a?x=1&y=2'" in get and get.endswith("; echo")
    post = s2_sn.target_cmd({"url": "http://h:8080/c", "method": "POST", "data": "a=1&b=[]"}, 2)
    assert "-X POST --data 'a=1&b=[]'" in post
    cfg = yaml.safe_load((ROOT / "protocol_s2.yaml").read_text())
    assert s2_sn.probe_script(cfg).count("curl ") == 3
    assert s2_sn.round_ok is p2_probe.round_ok
    with pytest.raises(ValueError):
        s2_sn.target_cmd({"url": "x", "method": "PUT"}, 2)


def test_install_points_the_unchanged_runner_at_s2():
    s2_sn.install()
    assert E.p2_reset is s2_sn and E.p2_probe is s2_sn
    for f in ("golden_dir", "check", "reset", "rollout_ok", "wait_no_pods", "round_ok", "probe_round"):
        assert callable(getattr(s2_sn, f))


@pytest.mark.parametrize("run", ["PFS", "PFT", "DBF", "NPC", "NPH", "S1", "RPK"])
def test_dry_episode(run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s2_sn.install()
    cfg, _ = E.load_protocol(ROOT / "protocol_s2.yaml")
    ep = {"episode_id": "s01-02", "session": 1, "index": 2, "role": "study", "run": run, "design": {},
          "cell": run, "point": "default", "rep": 1, "arm": "at120", "action_at_s": 120, "fault_duration_s": 200}
    rec = E.run_episode(cfg, ep, dry=True)
    assert rec["valid"] and rec["reset"]["ok"]


def test_dry_session():
    env = dict(os.environ, OUT=str(ROOT / ".pytest_out_s2"))
    r = subprocess.run([sys.executable, "testbed/s2_session.py", "--protocol", "protocol_s2_pilot.yaml",
                        "--schedule", "schedule_s2_pilot.json", "--session", "1", "--dry-run"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "session_01_done" in r.stdout


def test_agent_prompt_names_social_network_only():
    old = p2_agent.SYSTEM
    try:
        s2_agent.install()
        assert "Social Network" in p2_agent.SYSTEM and "Bank of Anthos" not in p2_agent.SYSTEM
        assert p2_agent.SYSTEM.split("namespace sn.")[1] == old.split("namespace boa.")[1]
    finally:
        p2_agent.SYSTEM = old


def _rendered():
    vols = [{"name": "nginx-thrift-config", "configMap": {"name": "nginx-thrift"}}] + \
           [{"name": n, "emptyDir": {}} for n in ("lua-scripts", "pages", "gen-lua", "lua-thrift", "keys")]
    dep = lambda name, img, port, **spec: {  # noqa: E731
        "apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": name},
        "spec": {"template": {"metadata": {"labels": {"app": name, "service": name}},
                              "spec": {"containers": [{"name": name, "image": img,
                                                       "ports": [{"containerPort": port}],
                                                       "resources": {"limits": {"cpu": "100m"}}}], **spec}}}}
    return [
        {"apiVersion": "v1", "kind": "Service", "metadata": {"name": "jaeger"}},
        dep("jaeger", "docker.io/jaegertracing/all-in-one:latest", 5775),
        dep("media-frontend", "docker.io/yg397/media-frontend:xenial", 8081),
        dep("nginx-thrift", "docker.io/yg397/openresty-thrift:xenial", 8080, volumes=vols,
            initContainers=[{"name": "alpine-container", "image": "docker.io/alpine/git:latest"}]),
        dep("post-storage-mongodb", "docker.io/library/mongo:4.4.6", 27017),
        dep("home-timeline-redis", "docker.io/library/redis:6.2.4", 6379),
        dep("post-storage-service", "docker.io/deathstarbench/social-network-microservices:latest", 9090),
        {"apiVersion": "v1", "kind": "Service", "metadata": {"name": "post-storage-service"}},
        None,
    ]


def test_manifest_deviations():
    out, log = sn_manifests.patch(_rendered(), {})
    names = [(o["kind"], o["metadata"]["name"]) for o in out]
    assert ("Deployment", "jaeger") not in names and ("Service", "jaeger") not in names
    assert ("Deployment", "media-frontend") not in names
    d = {o["metadata"]["name"]: o for o in out if o["kind"] == "Deployment"}
    ng = d["nginx-thrift"]["spec"]["template"]["spec"]
    assert "initContainers" not in ng
    hp = {v["name"]: v["hostPath"]["path"] for v in ng["volumes"] if "hostPath" in v}
    assert hp == sn_manifests.HOSTPATHS
    for name, o in d.items():
        c = o["spec"]["template"]["spec"]["containers"][0]
        assert c["readinessProbe"]["tcpSocket"]["port"] == c["ports"][0]["containerPort"]
    mg = d["post-storage-mongodb"]["spec"]["template"]["spec"]
    assert {"name": "post-storage-mongodb-data", "mountPath": "/data/db"} in mg["containers"][0]["volumeMounts"]
    assert mg["containers"][0]["resources"]["limits"]["memory"] == "512Mi"
    rd = d["home-timeline-redis"]["spec"]["template"]["spec"]["containers"][0]
    assert {"name": "home-timeline-redis-data", "mountPath": "/data"} in rd["volumeMounts"]
    assert any(l.startswith("D1 dropped Deployment/jaeger") for l in log)


def test_manifest_pins_required_for_every_image():
    pins = {"docker.io/yg397/openresty-thrift:xenial": "docker.io/yg397/openresty-thrift:xenial@sha256:" + "a" * 64}
    with pytest.raises(SystemExit):
        sn_manifests.patch(_rendered(), pins)


def test_pinned_files_match_protocol():
    cfg = yaml.safe_load((ROOT / "protocol_s2.yaml").read_text())
    assert hashlib.sha256((ROOT / "testbed/sn_image_pins.txt").read_bytes()).hexdigest() == cfg["testbed"]["image_pins_sha256"]
    assert hashlib.sha256((ROOT / cfg["reset"]["reference"]).read_bytes()).hexdigest() == cfg["testbed"]["reference_sha256"]
    pins = sn_manifests.load_pins(str(ROOT / "testbed/sn_image_pins.txt"))
    assert len(pins) == 5 and all(b.startswith(a + "@sha256:") for a, b in pins.items())
    ref = json.loads((ROOT / cfg["reset"]["reference"]).read_text())
    assert len(ref) == 26 and "loadgenerator" in ref and "nginx-thrift" in ref


def test_pilot_schedule_and_records_unchanged():
    # the pilot ran with these exact files (run 52064601664)
    assert sha("protocol_s2_pilot.yaml").startswith("da9a155bdf03")
    sched = json.loads((ROOT / "schedule_s2_pilot.json").read_text())
    assert sched["protocol_sha256"].startswith("da9a155bdf03")
