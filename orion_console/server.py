"""The console's HTTP API and web UI (FastAPI). Read-only: no endpoint changes the cluster or ORION.

    python -m orion_console serve --db out/console/console.db --live ...      (see __main__.py)
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import analytics as A
from . import topology
from .store import connect

WEB = Path(__file__).resolve().parent / "web"

# the injected faults, from protocol_e2e.yaml (runs: chaos_manifest). The harness knows them; ORION does not.
FAULTS = {
    "PFS": {"what": "pod failure", "target": "post-storage-service", "runbook": "restart deployment/post-storage-service"},
    "PFT": {"what": "pod failure", "target": "user-timeline-service", "runbook": "restart deployment/user-timeline-service"},
    "DBF": {"what": "pod failure of a database", "target": "post-storage-mongodb", "runbook": "none: a database restart would lose data"},
    "NPC": {"what": "network partition", "target": "nginx-thrift -> compose-post-service", "runbook": "restart deployment/nginx-thrift"},
    "NPH": {"what": "network partition", "target": "home-timeline-service -> home-timeline-redis", "runbook": "restart deployment/home-timeline-service"},
}


class Config:
    db: Path = Path("console.db")
    mode: str = "live"                 # live | recording
    gate: dict | None = None
    gate_path: str = ""
    gate_sha256: str = ""
    live = None                        # collector.Live in live mode
    protocol: dict | None = None
    deadline_s: int = 240
    targets: list = []


CFG = Config()
app = FastAPI(title="ORION operations console", docs_url="/api/docs", redoc_url=None)


def db():
    return connect(CFG.db, readonly=CFG.mode == "recording")


def meta(con) -> dict:
    out = {}
    for k, v in con.execute("SELECT key, value FROM meta"):
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def _now(con) -> float:
    """Live: the clock. Recording: the last moment the recording holds."""
    if CFG.mode == "live":
        return time.time()
    r = con.execute("SELECT MAX(m) FROM (SELECT MAX(ts) m FROM probes UNION ALL SELECT MAX(ts) FROM logs "
                    "UNION ALL SELECT MAX(ts) FROM pods)").fetchone()[0]
    return float(r or time.time())


def _first(con) -> float | None:
    r = con.execute("SELECT MIN(m) FROM (SELECT MIN(ts) m FROM probes UNION ALL SELECT MIN(ts) FROM logs "
                    "UNION ALL SELECT MIN(ts) FROM host)").fetchone()[0]
    return float(r) if r is not None else None


def _range(con, frm: float | None, to: float | None, default_s: float = 900) -> tuple[float, float]:
    """from = 0 (or any time before the data) means: from the first stored record."""
    t1 = to or _now(con)
    t0 = frm if frm is not None else t1 - default_s
    if frm is not None and frm < 1e9:
        t0 = _first(con) or (t1 - default_s)
    return t0, t1


def _has_stream(con) -> bool:
    return con.execute("SELECT 1 FROM logs WHERE src = 'stream' LIMIT 1").fetchone() is not None


def incidents(con) -> list:
    out = []
    for r in con.execute("SELECT data FROM incidents ORDER BY json_extract(data, '$.started')"):
        out.append(json.loads(r[0]))
    return out


def stage(d: dict) -> dict:
    """Where an incident stands in ORION's loop, from its live state."""
    lp, ev = d.get("loop") or {}, [e.get("event") for e in d.get("events") or []]
    if d.get("status") == "done":
        rec = d.get("record") or {}
        esc = lp.get("escalated")
        if not rec.get("valid", True):
            s = "invalid"
        elif "t_alert" not in lp:
            s = "no alert: the SLI never failed 3 rounds in a row"
        elif esc:
            s = f"escalated ({esc.get('by')})"
        elif lp.get("verified_at_deadline"):
            s = "resolved"
        else:
            s = "closed"
        return {"code": "done", "label": s}
    if "verified_at_deadline" in lp:
        return {"code": "L7", "label": "verified at deadline" if lp["verified_at_deadline"] else "deadline missed"}
    if "action" in ev:
        return {"code": "L6", "label": "remediation applied, watching"}
    if "no_action" in ev:
        return {"code": "L6", "label": "recovered before action (D1)"}
    if "escalate" in ev:
        return {"code": "ESC", "label": "escalated to on-call"}
    if "planned" in ev:
        return {"code": "L5", "label": f"gate: act at {lp.get('planned_s')} s if still failing"}
    if "gate_never" in ev:
        return {"code": "L5", "label": "gate: never act"}
    if "proposal_requested" in ev:
        return {"code": "L3", "label": "LLM diagnosing"}
    if "alert" in ev:
        return {"code": "L2", "label": "alert; snapshot"}
    if "inject" in ev:
        return {"code": "L1", "label": "fault injected; watching SLI"}
    return {"code": "L0", "label": "baseline check"}


def brief(d: dict) -> dict:
    lp, rec = d.get("loop") or {}, d.get("record") or {}
    pr = (lp.get("proposer") or {}).get("proposal") or {}
    p2 = ((rec.get("summary") or {}).get("p2") or {})
    t0 = d.get("t0_wall")
    act = next((e for e in d.get("events") or [] if e.get("event") == "action"), None)
    return {"id": d["id"], "run": d.get("run"), "fault": FAULTS.get(d.get("run"), {}), "status": d.get("status"),
            "stage": stage(d), "t0_wall": t0, "started": d.get("started"), "ended": d.get("ended"),
            "fault_duration_s": d.get("fault_duration_s"), "t_alert": lp.get("t_alert"),
            "symptom": lp.get("symptom"), "t_proposal": lp.get("t_proposal"), "proposed": pr.get("action"),
            "component": pr.get("component"), "guard": lp.get("guard"), "gate_wait_s": lp.get("gate_wait_s"),
            "t_action": lp.get("t_action"), "action": " ".join(act["cmd"]) if act else None,
            "escalated": lp.get("escalated"), "verified": lp.get("verified_at_deadline"),
            "recovery_start_s": p2.get("recovery_start_s"), "recovered_by": p2.get("recovered_by"),
            "correct_action": rec.get("correct_action"), "valid": rec.get("valid"),
            "samples": d.get("samples"), "last_ok": d.get("last_ok"), "last_t": d.get("last_t"),
            "no_action": any(e.get("event") == "no_action" for e in d.get("events") or []),
            "gate_never": any(e.get("event") == "gate_never" for e in d.get("events") or []),
            "planned_s": lp.get("planned_s"), "llm_seconds": (lp.get("proposer") or {}).get("seconds")}


# ---------------------------------------------------------------- endpoints

@app.get("/api/version")
def version():
    con = db()
    try:
        r = con.execute("SELECT (SELECT MAX(id) FROM logs), (SELECT MAX(ts) FROM probes), (SELECT MAX(id) FROM orion), "
                        "(SELECT MAX(ts) FROM pods), (SELECT MAX(updated) FROM incidents)").fetchone()
        return {"v": [x for x in r], "now": _now(con), "mode": CFG.mode}
    finally:
        con.close()


@app.get("/api/status")
def status():
    con = db()
    try:
        m = meta(con)
        incs = [brief(d) for d in incidents(con)]
        cur = next((i for i in incs if i["status"] == "running"), None)
        counts = con.execute("SELECT (SELECT COUNT(*) FROM logs), (SELECT COUNT(*) FROM probes), "
                             "(SELECT COUNT(*) FROM k8s_events), (SELECT COUNT(*) FROM orion)").fetchone()
        return {"mode": CFG.mode, "meta": m, "now": _now(con), "current": cur,
                "collectors": (CFG.live.health if CFG.live else {}),
                "counts": dict(zip(("logs", "probes", "events", "orion"), counts)),
                "gate": {"path": CFG.gate_path, "sha256": CFG.gate_sha256 or ((m.get("showcase") or {}).get("gate_sha256"))}}
    finally:
        con.close()


@app.get("/api/overview")
def overview():
    con = db()
    try:
        now = _now(con)
        incs = [brief(d) for d in incidents(con)]
        last = con.execute("SELECT ts, ok, codes, incident, t FROM probes ORDER BY ts DESC LIMIT 1").fetchone()
        win = con.execute("SELECT COUNT(*), SUM(ok) FROM probes WHERE ts > ?", (now - 900,)).fetchone()
        allp = con.execute("SELECT COUNT(*), SUM(ok) FROM probes").fetchone()
        health = A.app_health(con, now)
        anom = A.anomaly_scores(con, now)
        eps = A.endpoints_at(con, now)
        svcs = []
        for n in topology.NODES:
            h = health.get(n, {})
            a = anom.get(n, {})
            svcs.append({"name": n, "kind": topology.kind(n), "pods": h.get("pods", 0), "ready": h.get("ready", 0),
                         "restarts": h.get("restarts", 0), "reasons": sorted(set(h.get("reasons", []))),
                         "endpoints": eps.get(n), "err_per_min": a.get("now_per_min", 0.0),
                         "anomaly": a.get("score", 0.0)})
        done = [i for i in incs if i["status"] == "done" and i.get("valid") is not False]
        feed = [dict(r) | {"data": json.loads(r["data"])} for r in
                con.execute("SELECT ts, incident, kind, data FROM orion WHERE kind IN ('event','done') "
                            "ORDER BY id DESC LIMIT 40")]
        warn = [dict(r) for r in con.execute("SELECT ts, reason, kind, name, message FROM k8s_events "
                                             "WHERE type = 'Warning' ORDER BY ts DESC LIMIT 25")]
        return {
            "now": now,
            "sli": {"last": dict(last) if last else None,
                    "avail_15m": (win[1] / win[0]) if win[0] else None, "rounds_15m": win[0],
                    "avail_all": (allp[1] / allp[0]) if allp[0] else None, "rounds_all": allp[0]},
            "kpi": {"incidents": len(incs), "running": sum(i["status"] == "running" for i in incs),
                    "resolved_by_deadline": sum(bool((i.get("recovered_by") or {}).get("240")) for i in done),
                    "no_alert": sum(i.get("t_alert") is None for i in done),
                    "auto_actions": sum(bool(i.get("action")) for i in incs),
                    "right_action": sum(i.get("correct_action") is True for i in done),
                    "wrong_action": sum(i.get("correct_action") is False for i in done),
                    "escalated": sum(bool(i.get("escalated")) for i in incs),
                    "median_detect_s": statistics.median([i["t_alert"] for i in incs if i.get("t_alert") is not None])
                    if any(i.get("t_alert") is not None for i in incs) else None,
                    "median_llm_s": statistics.median([i["t_proposal"] - i["t_alert"] for i in incs
                                                       if i.get("t_proposal") is not None and i.get("t_alert") is not None])
                    if any(i.get("t_proposal") is not None for i in incs) else None},
            "services": svcs, "incidents": incs, "feed": feed, "warnings": warn}
    finally:
        con.close()


@app.get("/api/incidents")
def list_incidents():
    con = db()
    try:
        return [brief(d) for d in incidents(con)]
    finally:
        con.close()


@app.get("/api/incidents/{iid}")
def incident(iid: str):
    con = db()
    try:
        r = con.execute("SELECT data FROM incidents WHERE id = ?", (iid,)).fetchone()
        if not r:
            raise HTTPException(404, "no such incident")
        d = json.loads(r[0])
        b = brief(d)
        lp = d.get("loop") or {}
        t0 = d.get("t0_wall") or d.get("started")
        probes = [dict(x) for x in con.execute("SELECT ts, ok, codes, t FROM probes WHERE incident = ? ORDER BY ts", (iid,))]
        t_end = (probes[-1]["ts"] if probes else _now(con))
        alert_wall = t0 + lp["t_alert"] if lp.get("t_alert") is not None and t0 else None
        rca = None
        if alert_wall:
            snap_wall = t0 + (lp.get("t_snapshot") or lp["t_alert"])
            rca = {"window": [alert_wall - 60, snap_wall + 2], "ranking": A.rca_ranking(con, alert_wall - 60, snap_wall + 2),
                   "note": A.RCA_NOTE}
        errs = [dict(x) for x in con.execute(
            "SELECT id, ts, service, pod, level, msg, src FROM logs WHERE errorish = 1 AND ts >= ? AND ts <= ? "
            + ("AND src NOT LIKE 'snapshot:%' " if _has_stream(con) else "") +   # the stream has them already
            "ORDER BY ts LIMIT 400", ((t0 or 0) - 30, t_end))]
        evs = [dict(x) for x in con.execute("SELECT ts, type, reason, kind, name, message FROM k8s_events "
                                            "WHERE ts >= ? AND ts <= ? ORDER BY ts LIMIT 300", ((t0 or 0) - 30, t_end))]
        pats = A.new_patterns(con, (t0 or 0) - 5, t_end) if t0 else []
        pr = lp.get("proposer") or {}
        gate_row = (CFG.gate or {}).get("choice", {}).get(lp.get("symptom")) if CFG.gate else None
        return {"brief": b, "loop": {k: v for k, v in lp.items() if k != "proposer"},
                "proposer": {k: pr.get(k) for k in ("valid", "proposal", "response", "prompt_tokens", "output_tokens",
                                                     "error", "seconds")},
                "events": d.get("events") or [], "record": d.get("record") or {}, "probes": probes,
                "targets": CFG.targets, "deadline_s": CFG.deadline_s, "gate_row": gate_row,
                "rca": rca, "error_logs": errs, "k8s_events": evs, "patterns": pats,
                "patterns_note": "Error-ish log patterns in the incident window; 'new' = not seen in the 15 min before. "
                                 + A.ANOMALY_NOTE}
    finally:
        con.close()


_FIELD = re.compile(r'(\w+):("[^"]*"|\S+)')


def _parse_query(q: str):
    """service:x level:error pod:y src:stream plus free text (all words must match; "a phrase" in quotes)."""
    where, args, text = [], [], q or ""
    for m in _FIELD.finditer(q or ""):
        f, v = m.group(1).lower(), m.group(2).strip('"')
        if f in ("service", "pod", "level", "src", "container"):
            neg = v.startswith("!")
            v = v.lstrip("!")
            col = "l." + f
            if "*" in v:
                where.append(f"{col} {'NOT ' if neg else ''}LIKE ?")
                args.append(v.replace("*", "%"))
            else:
                where.append(f"{col} {'!=' if neg else '='} ?")
                args.append(v)
            text = text.replace(m.group(0), " ")
    terms = re.findall(r'"([^"]+)"|(\S+)', text)
    fts = " ".join('"' + (a or b).replace('"', '""') + '"' for a, b in terms if (a or b))
    return where, args, fts


def _log_filter(q, frm, to, errors_only):
    where, args, fts = _parse_query(q)
    where = ["l.ts >= ?", "l.ts <= ?"] + where
    args = [frm, to] + args
    if errors_only:
        where.append("l.errorish = 1")
    join = ""
    if fts:
        join = " JOIN logs_fts f ON f.rowid = l.id "
        where.append("logs_fts MATCH ?")
        args.append(fts)
    return join, " AND ".join(where), args


@app.get("/api/logs")
def logs(q: str = "", frm: float | None = Query(None, alias="from"), to: float | None = None,
         limit: int = 200, errors_only: bool = False, order: str = "desc"):
    con = db()
    try:
        t0, t1 = _range(con, frm, to)
        join, w, args = _log_filter(q, t0, t1, errors_only)
        o = "DESC" if order != "asc" else "ASC"
        try:
            rows = [dict(r) for r in con.execute(
                f"SELECT l.id, l.ts, l.service, l.pod, l.container, l.level, l.errorish, l.msg, l.tkey, l.src FROM logs l "
                f"{join} WHERE {w} ORDER BY l.ts {o}, l.id {o} LIMIT ?", args + [min(limit, 2000)])]
            total = con.execute(f"SELECT COUNT(*) FROM logs l {join} WHERE {w}", args).fetchone()[0]
            facets = [dict(r) for r in con.execute(
                f"SELECT l.service, COUNT(*) n, SUM(l.errorish) e FROM logs l {join} WHERE {w} GROUP BY l.service "
                f"ORDER BY n DESC", args)]
        except Exception as e:
            return JSONResponse({"error": f"query not understood: {e}"}, status_code=400)
        return {"from": t0, "to": t1, "total": total, "rows": rows, "facets": facets}
    finally:
        con.close()


@app.get("/api/logs/histogram")
def histogram(q: str = "", frm: float | None = Query(None, alias="from"), to: float | None = None,
              buckets: int = 60, errors_only: bool = False):
    con = db()
    try:
        t0, t1 = _range(con, frm, to)
        size = max(1.0, (t1 - t0) / max(1, min(buckets, 300)))
        join, w, args = _log_filter(q, t0, t1, errors_only)
        rows = con.execute(f"SELECT CAST((l.ts - ?) / ? AS INTEGER) b, l.level, COUNT(*) FROM logs l {join} WHERE {w} "
                           f"GROUP BY b, l.level", [t0, size] + args).fetchall()
        out = {}
        for b, lv, n in rows:
            out.setdefault(b, {"t": t0 + b * size, "error": 0, "warn": 0, "info": 0})[lv] = n
        return {"from": t0, "to": t1, "size": size, "buckets": [out[k] for k in sorted(out)]}
    finally:
        con.close()


@app.get("/api/logs/patterns")
def patterns(frm: float | None = Query(None, alias="from"), to: float | None = None, service: str = "",
             errors_only: bool = False, limit: int = 50):
    con = db()
    try:
        t0, t1 = _range(con, frm, to)
        w, args = "ts >= ? AND ts <= ?", [t0, t1]
        if service:
            w += " AND service = ?"
            args.append(service)
        if errors_only:
            w += " AND errorish = 1"
        rows = [dict(r) for r in con.execute(
            f"SELECT tkey, template, service, COUNT(*) n, MIN(ts) first, MAX(ts) last, MAX(level) level, MAX(errorish) e "
            f"FROM logs WHERE {w} GROUP BY tkey, service ORDER BY n DESC LIMIT ?", args + [limit])]
        return {"from": t0, "to": t1, "rows": rows}
    finally:
        con.close()


@app.get("/api/metrics")
def metrics(frm: float | None = Query(None, alias="from"), to: float | None = None):
    con = db()
    try:
        t0, t1 = _range(con, frm, to, 3600)
        probes = [[r[0], r[1], json.loads(r[2])] for r in
                  con.execute("SELECT ts, ok, codes FROM probes WHERE ts >= ? AND ts <= ? ORDER BY ts", (t0, t1))]
        host = [list(r) for r in con.execute("SELECT ts, cpu_pct, load1, mem_avail_mb FROM host WHERE ts >= ? AND ts <= ? "
                                             "ORDER BY ts", (t0, t1))]
        size = max(10.0, (t1 - t0) / 120)
        err = {}
        for s, b, n in con.execute("SELECT service, CAST(ts / ? AS INTEGER) b, COUNT(*) FROM logs WHERE errorish = 1 "
                                   "AND ts >= ? AND ts <= ? GROUP BY service, b", (size, t0, t1)):
            err.setdefault(s, {})[b * size] = n
        top = sorted(err, key=lambda s: -sum(err[s].values()))[:8]
        b0, b1 = int(t0 / size), int(t1 / size)
        for s_ in top:                     # a bucket with no error line is a 0, not a gap the chart draws across
            for b in range(b0, b1 + 1):
                err[s_].setdefault(b * size, 0)
        notready = [list(r) for r in con.execute(
            "SELECT CAST(ts / 5 AS INTEGER) * 5 t, SUM(1 - ready) FROM pods WHERE ts >= ? AND ts <= ? AND phase != 'Deleted' "
            "GROUP BY t ORDER BY t", (t0, t1))]
        bands = [{"id": b["id"], "t0": b["t0_wall"], "t1": (b["t0_wall"] or 0) + (b.get("fault_duration_s") or 0),
                  "run": b["run"]} for b in map(brief, incidents(con)) if b.get("t0_wall")]
        return {"from": t0, "to": t1, "targets": CFG.targets, "probes": probes, "host": host, "err_bucket_s": size,
                "errors": {s: sorted(err[s].items()) for s in top}, "not_ready": notready, "incidents": bands}
    finally:
        con.close()


@app.get("/api/events")
def events(frm: float | None = Query(None, alias="from"), to: float | None = None, type: str = "", limit: int = 300):
    con = db()
    try:
        t0, t1 = _range(con, frm, to, 3600)
        w, args = "ts >= ? AND ts <= ?", [t0, t1]
        if type:
            w += " AND type = ?"
            args.append(type)
        return {"rows": [dict(r) for r in con.execute(f"SELECT * FROM k8s_events WHERE {w} ORDER BY ts DESC LIMIT ?",
                                                      args + [limit])]}
    finally:
        con.close()


@app.get("/api/topology")
def topo(at: float | None = None, window: float = 120):
    con = db()
    try:
        t = at or _now(con)
        health = A.app_health(con, t, t - window)
        anom = A.anomaly_scores(con, t)
        eps = A.endpoints_at(con, t)
        cur = next((brief(d) for d in incidents(con) if d.get("status") == "running"), None)
        rca = A.rca_ranking(con, t - window, t)
        nodes = []
        for n in topology.NODES:
            h = health.get(n, {})
            a = anom.get(n, {})
            bad = (h.get("pods", 0) and h.get("ready", 0) < h.get("pods", 0)) or eps.get(n) == 0
            nodes.append({"id": n, "kind": topology.kind(n), "layer": topology.layer(n), "pods": h.get("pods", 0),
                          "ready": h.get("ready", 0), "restarts_window": h.get("restarts_since", 0),
                          "endpoints": eps.get(n), "err_per_min": a.get("now_per_min", 0.0),
                          "anomaly": a.get("score", 0.0),
                          "state": "down" if bad else ("anomalous" if a.get("score", 0) >= 3 else "ok")})
        return {"at": t, "nodes": nodes, "edges": [{"from": a, "to": b} for a, b in topology.EDGES],
                "source": topology.SOURCE, "rca": rca, "rca_note": A.RCA_NOTE, "current": cur}
    finally:
        con.close()


@app.get("/api/service/{name}")
def service(name: str, window: float = 900):
    con = db()
    try:
        t = _now(con)
        pods = [p for p in A.pods_at(con, t).values() if (p["app"] or A.service_of_pod(p["pod"])) == name]
        logs_ = [dict(r) for r in con.execute("SELECT ts, level, msg, pod FROM logs WHERE service = ? ORDER BY ts DESC "
                                              "LIMIT 40", (name,))]
        evs = [dict(r) for r in con.execute("SELECT ts, type, reason, kind, name, message FROM k8s_events WHERE name LIKE ? "
                                            "ORDER BY ts DESC LIMIT 20", (name + "%",))]
        return {"name": name, "kind": topology.kind(name), "callers": topology.callers(name),
                "callees": topology.callees(name), "pods": pods, "logs": logs_, "events": evs,
                "anomaly": A.anomaly_scores(con, t).get(name)}
    finally:
        con.close()


@app.get("/api/gate")
def gate():
    g = CFG.gate or {}
    return {"path": CFG.gate_path, "sha256": CFG.gate_sha256, "choice": g.get("choice"), "kappa": g.get("kappa"), "q_gate": g.get("q_gate"),
            "b_gate": g.get("b_gate"), "n_episodes": g.get("n_episodes"), "n_sessions": g.get("n_sessions"),
            "source": g.get("source"), "unseen_symptom_wait_s": g.get("unseen_symptom_wait_s"),
            "analysis_sha256": g.get("analysis_sha256"), "deadline_s": CFG.deadline_s, "faults": FAULTS,
            "menu_note": "Restarts of the 12 stateless deployments, or escalate (orion_pilot/e2e.py MENU)."}


@app.on_event("shutdown")
def _shutdown():
    """On SIGTERM: stop the collectors and write what is queued, so the saved store is complete."""
    if CFG.live is not None:
        CFG.live.stop.set()
        p = CFG.live._log_proc
        if p and p.poll() is None:
            p.terminate()
        CFG.live.store.close()


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=WEB), name="static")
