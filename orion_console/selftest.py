"""Self-test of the console without a cluster: python -m orion_console selftest

1. parsing of the testbed's log formats (C++ services, nginx, Thrift, MongoDB, Redis) and of the kubectl stream;
2. the live mirror: a stand-in for run_incident builds its record step by step in another thread, exactly as the
   real loop does; every sample, event and loop field must reach the JSON-lines file, in order, and the ingest must
   rebuild the incident from them;
3. the API answers on the store that test 2 made.
"""
from __future__ import annotations

import json
import tempfile
import threading
import time
from pathlib import Path


def _check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    return bool(cond)


def run() -> int:
    from . import analytics as A
    from .collector import Live, OrionIngest
    from . import live_hooks
    from .store import Store, connect
    ok = True

    # 1. parsing --------------------------------------------------------------------------
    lines = {
        "cpp": "[2026-Dec-31 06:19:02.894084] <error>: (ClientPool.h:114:Pop) Failed to connect user-timeline-client",
        "thrift": "Thrift: Thu Dec 31 06:19:02 2026 TSocket::open() connect() <Host: user-timeline-service Port: 9090>: Connection refused",
        "nginx": "2026/12/31 06:38:49 [error] 14#14: *7474 [lua] compose.lua:65: ComposePost(): compost_post failure",
        "mongo": '{"t":{"$date":"2026-12-31T06:58:48.017+00:00"},"s":"I",  "c":"NETWORK",  "id":22943, "msg":"Connection accepted"}',
        "redis": "1:C 31 Dec 2026 06:11:37.485 # Configuration loaded",
    }
    ok &= _check("level: C++ <error>", A.level_of(lines["cpp"]) == "error")
    ok &= _check("level: nginx [error]", A.level_of(lines["nginx"]) == "error")
    ok &= _check("level: MongoDB s:I", A.level_of(lines["mongo"]) == "info")
    ok &= _check("level: Thrift 'refused' counts as error (ORION's rule)", A.level_of(lines["thrift"]) == "error")
    t_cpp = A.line_time(lines["cpp"])
    ok &= _check("time: C++ with microseconds", t_cpp is not None and abs(t_cpp - 1798697942.894084) < 1e-3, t_cpp)
    ok &= _check("time: Thrift", A.line_time(lines["thrift"]) == 1798697942.0, A.line_time(lines["thrift"]))
    ok &= _check("time: nginx", A.line_time(lines["nginx"]) == 1798699129.0)
    ok &= _check("time: MongoDB", abs((A.line_time(lines["mongo"]) or 0) - 1798700328.017) < 1e-3)
    ok &= _check("time: Redis", abs((A.line_time(lines["redis"]) or 0) - 1798697497.485) < 1e-3)
    ok &= _check("mentions: client name and Host:", A.mentions(lines["cpp"]) == {"user-timeline-service"} and
                 A.mentions(lines["thrift"]) == {"user-timeline-service"})
    t1, _ = A.template(lines["cpp"])
    t2, _ = A.template(lines["cpp"].replace("114", "120").replace("06:19:02.894084", "07:00:00.1"))
    ok &= _check("template masks times and numbers", t1 == t2, (t1, t2))
    ok &= _check("service of a deployment pod", A.service_of_pod("post-storage-service-79c7445848-7bqqc") == "post-storage-service")
    r = Live.parse_stream_line("[pod/nginx-thrift-6457bd4fd6-tvzvn/nginx-thrift] 2026-12-31T06:38:49.123456789Z " + lines["nginx"])
    ok &= _check("kubectl stream line", r is not None and r[1] == "nginx-thrift" and abs(r[0] - 1798699129.123457) < 1e-3, r)
    ok &= _check("kubectl stream: other lines ignored", Live.parse_stream_line("error: something") is None)

    # 2. the live mirror ------------------------------------------------------------------
    tmp = Path(tempfile.mkdtemp(prefix="orion-console-selftest-"))
    hooks = tmp / "orion_events.jsonl"

    def fake_run_incident(cfg, inc, gate, url, num_thread, dry=False):       # the shape of e2e.run_incident
        rec = {**inc, "events": [], "samples": [], "loop": {}, "action_taken": False}

        def event(name, **kw):                     # a closure over rec, as in the real loop
            rec["events"].append({"wall": time.time(), "event": name, **kw})

        rec["t0_wall"] = time.time()
        event("inject", rc=0)
        loop = rec["loop"]
        for i in range(12):
            rec["samples"].append([round(i * 0.1, 2), i not in (2, 3, 4, 5), ["200", "200", "000" if i in (2, 3, 4, 5) else "200"]])
            if i == 4:
                loop["t_alert"] = 0.4
                event("alert", t=0.4)
            if i == 6:
                loop.update(symptom="all_ready", view="text", evidence=["nginx-thrift"], t_snapshot=0.6)
                event("proposal_requested", t=0.6, symptom="all_ready")
            if i == 8:
                loop["proposer"] = {"valid": True, "proposal": {"component": "nginx-thrift", "action":
                                    "restart deployment/nginx-thrift", "reason": "r"}, "seconds": 0.2}
                loop.update(t_proposal=0.8, guard="passed", gate_wait_s=180, planned_s=180.0, deployment="nginx-thrift")
                event("planned", t=0.8, at=180.0, deployment="nginx-thrift")
            time.sleep(0.12)
        loop["verified_at_deadline"] = True
        rec["summary"] = {"p2": {"recovery_start_s": 0.6, "recovered_by": {"135": True, "240": True, "480": True}}}
        rec["valid"] = True
        time.sleep(0.6)
        return rec

    m = live_hooks._Mirror(hooks, fake_run_incident.__code__)
    inc = {"incident_id": "t01-01", "run": "NPC", "fault_duration_s": 60}
    m.begin(inc)
    th = threading.Thread(target=lambda: m.end(fake_run_incident({}, inc, {}, "", 1)))
    th.start()
    th.join(10)
    time.sleep(0.2)
    evs = [json.loads(l) for l in hooks.read_text().splitlines()]
    kinds = [e["kind"] for e in evs]
    ok &= _check("mirror: 12 samples, in order", [e["t"] for e in evs if e["kind"] == "sample"] ==
                 [round(i * 0.1, 2) for i in range(12)], kinds)
    ok &= _check("mirror: 4 loop events", [e["event"] for e in evs if e["kind"] == "event"] ==
                 ["inject", "alert", "proposal_requested", "planned"])
    keys = {e["key"] for e in evs if e["kind"] == "loop"}
    ok &= _check("mirror: every loop field", {"t_alert", "symptom", "view", "evidence", "t_snapshot", "proposer",
                                               "t_proposal", "guard", "gate_wait_s", "planned_s", "deployment",
                                               "verified_at_deadline"} <= keys, keys)
    ok &= _check("mirror: start first, done last", kinds[0] == "incident_start" and kinds[-1] == "incident_done")
    t_done = evs[-1]["ts"]
    early = sum(1 for e in evs if e["kind"] == "sample" and e["ts"] < t_done - 0.5)
    ok &= _check("mirror: samples arrive while the loop runs, not only at the end", early >= 8, early)
    # 2b. under load: the reader polls 2000 times a second while the loop appends fast; nothing lost or doubled
    def busy_run_incident(cfg, inc, gate, url, num_thread, dry=False):
        rec = {**inc, "events": [], "samples": [], "loop": {}}
        rec["t0_wall"] = time.time()
        for i in range(5000):
            rec["samples"].append([i, True, ["200", "200", "200"]])
            if i % 500 == 0:
                rec["events"].append({"wall": time.time(), "event": "tick", "i": i})
            sum(j * j for j in range(30))
        return rec
    old_poll = live_hooks.POLL_S
    live_hooks.POLL_S = 0.0005
    busy = tmp / "busy.jsonl"
    mb = live_hooks._Mirror(busy, busy_run_incident.__code__)
    for k in range(2):
        inc = {"incident_id": f"b{k}", "run": "X", "fault_duration_s": 1}
        mb.begin(inc)
        mb.end(busy_run_incident({}, inc, {}, "", 1))
    mb.stop.set()
    live_hooks.POLL_S = old_poll
    time.sleep(0.2)
    bev = [json.loads(l) for l in busy.read_text().splitlines()]
    for k in range(2):
        got = [e["t"] for e in bev if e["kind"] == "sample" and e["incident"] == f"b{k}"]
        nev = sum(1 for e in bev if e["kind"] == "event" and e["incident"] == f"b{k}")
        ok &= _check(f"mirror under load, incident {k + 1}: 5000 samples exactly once, in order; 10 events",
                     got == list(range(5000)) and nev == 10, (len(got), nev))
    m.stop.set()

    db = tmp / "console.db"
    st = Store(db)
    ing = OrionIngest(st)
    for e in evs:
        ing.handle(e)
    st.close()
    con = connect(db)
    d = json.loads(con.execute("SELECT data FROM incidents WHERE id = 't01-01'").fetchone()[0])
    ok &= _check("ingest: incident rebuilt", d["status"] == "done" and d["loop"]["guard"] == "passed" and
                 len(d["events"]) == 4, d.get("status"))
    ok &= _check("ingest: probes stored", con.execute("SELECT COUNT(*) FROM probes").fetchone()[0] == 12)
    con.close()

    # 3. API -------------------------------------------------------------------------------
    try:
        from fastapi.testclient import TestClient
        from . import server
        server.CFG.db, server.CFG.mode = db, "recording"
        c = TestClient(server.app)
        for u in ("/api/status", "/api/overview", "/api/incidents", "/api/incidents/t01-01", "/api/logs?q=level:error",
                  "/api/logs/histogram", "/api/metrics?from=0", "/api/topology", "/api/gate", "/"):
            ok &= _check(f"API {u}", c.get(u).status_code == 200)
        ok &= _check("API: bad query answers 400, not 500",
                     c.get('/api/logs?q=%22unclosed').status_code in (200, 400))
        b = c.get("/api/incidents/t01-01").json()["brief"]
        ok &= _check("API: stage of the finished incident", b["stage"]["label"] == "resolved", b["stage"])
    except (ImportError, RuntimeError) as e:          # starlette's test client needs httpx
        print(f"SKIP API tests ({e})")
    print("ALL PASS" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1
