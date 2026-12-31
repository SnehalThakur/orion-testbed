"""Build a console store from a run that has finished (the artifact of an "ORION console live" or "E2E showcase"
workflow run). The console then shows that run as it was recorded, under a "RECORDED RUN" banner.

What a recording holds, and what it lacks, compared with live mode:
  * ORION's loop: complete (every probe round, loop event and loop field of every incident);
  * logs: with a console live run, every line streamed during the run (console.db). With an older showcase run, only
    the tail of each container's log at each alert (what ORION's L2 read) and at the end of the run;
  * pods, endpoints and events: live run, every poll; older run, the snapshots taken at each alert and the pod list
    at the end of each incident;
  * host: the runner's sampler (host_samples.csv).
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

from . import analytics as A
from .collector import OrionIngest, endpoint_rows, event_rows, pod_rows
from .store import Store


def _incident_events(r: dict):
    """The events live_hooks would have sent for this incident record, in time order."""
    t0 = r.get("t0_wall")
    yield {"kind": "incident_start", "ts": r.get("started_wall"), "incident": r["incident_id"], "run": r["run"],
           "fault_duration_s": r.get("fault_duration_s")}
    if t0:
        yield {"kind": "t0", "ts": t0, "incident": r["incident_id"], "t0_wall": t0}
    for s in r.get("samples") or []:
        yield {"kind": "sample", "ts": (t0 or 0) + s[0], "incident": r["incident_id"], "t": s[0], "ok": s[1],
               "codes": s[2], "wall": (t0 + s[0]) if t0 else None}
    lp = r.get("loop") or {}
    when = {"t_alert": "t_alert", "symptom": "t_snapshot", "view": "t_snapshot", "evidence": "t_snapshot",
            "t_snapshot": "t_snapshot", "view_chars": "t_snapshot", "t_proposal": "t_proposal",
            "proposer": "t_proposal", "guard": "t_proposal", "gate_wait_s": "t_proposal", "planned_s": "t_proposal",
            "deployment": "t_proposal", "escalated": "t_proposal", "t_action": "t_action"}
    for k, v in lp.items():
        tk = when.get(k)
        tt = lp.get(tk) if tk else None
        if k == "verified_at_deadline":
            tt = r.get("deadline_s")
        yield {"kind": "loop", "ts": (t0 or 0) + float(tt or 0), "incident": r["incident_id"], "key": k, "value": v}
    for e in r.get("events") or []:
        yield {"kind": "event", "ts": e.get("wall"), "incident": r["incident_id"], **e}


def build(bundle: Path, db: Path) -> dict:
    bundle = Path(bundle)
    if db.exists():
        db.unlink()
    st = Store(db)
    ing = OrionIngest(st)
    runner = (bundle / "runner.txt").read_text().splitlines()[0] if (bundle / "runner.txt").exists() else ""
    m = re.search(r"run_id (\d+)", runner)
    sc_path = bundle / "e2e_showcase" / "showcase.json"
    sc = json.loads(sc_path.read_text()) if sc_path.exists() else {}
    st.meta(mode="recording", source=f"GitHub Actions run {m.group(1)}" if m else str(bundle.name),
            run_id=m.group(1) if m else "", started=str(sc.get("started_wall") or ""),
            dsb_commit=(bundle / "dsb_commit.txt").read_text().split()[0] if (bundle / "dsb_commit.txt").exists() else "",
            variant=(bundle / "e2e_showcase" / "VARIANT.txt").read_text().strip()
            if (bundle / "e2e_showcase" / "VARIANT.txt").exists() else "",
            showcase=json.dumps({k: sc.get(k) for k in ("what", "showcase_seed", "protocol_version", "protocol_sha256",
                                                        "git_sha", "gate_sha256", "started_wall", "steps", "stopped",
                                                        "completed")}, default=str))
    n_inc = 0
    for p in sorted((bundle / "e2e_showcase").glob("x*-*.json")):
        r = json.loads(p.read_text())
        n_inc += 1
        evs = list(_incident_events(r))
        for ev in sorted(evs, key=lambda e: (e["kind"] != "incident_start", e.get("ts") or 0)):
            ing.handle(ev)
        snap = r.get("snapshot") or {}
        items = snap.get("items") or {}
        ts = snap.get("t_wall_start") or time.time()
        try:
            objs = json.loads((items.get("objects") or {}).get("out") or "{}").get("items") or []
            st.put("INSERT OR REPLACE INTO pods VALUES (?,?,?,?,?,?,?)", pod_rows(objs, ts))
            st.put("INSERT OR REPLACE INTO endpoints VALUES (?,?,?)", endpoint_rows(objs, ts))
        except ValueError:
            pass
        try:
            evj = json.loads((items.get("events") or {}).get("out") or "{}").get("items") or []
            st.put("INSERT OR IGNORE INTO k8s_events VALUES (?,?,?,?,?,?,?,?)", event_rows(evj))
        except ValueError:
            pass
        t_end = (r.get("t0_wall") or ts) + float(r.get("observe_end_s") or 0)
        st.put("INSERT OR REPLACE INTO pods VALUES (?,?,?,?,?,?,?)",
               [(t_end, x["name"], x.get("app") or "", x.get("phase") or "", int(x.get("ready") == "True"),
                 int(x.get("restarts") or 0), "") for x in r.get("pods_end") or []])
        light = {k: v for k, v in r.items() if k not in ("snapshot", "samples", "events")}
        light["snapshot_logs"] = {k: (v or {}).get("out", "") for k, v in (items.get("logs") or {}).items()}
        ing.handle({"kind": "incident_done", "ts": r.get("started_wall", 0) + float(r.get("episode_s") or 0),
                    "incident": r["incident_id"], "record": light})
    # logs at the end of the run
    n_lines = 0
    for p in sorted((bundle / "logs_end").glob("*.log")):
        txt = p.read_text(errors="replace")
        if txt.startswith("Error from server"):
            continue
        pod = p.name[:-len(".previous.log")] if p.name.endswith(".previous.log") else p.name[:-4]
        rows, last = [], None
        for line in txt.splitlines():
            t = A.line_time(line)
            last = t if t is not None else last
            if last is not None and line.strip():
                rows.append(A.log_row(last, pod, A.service_of_pod(pod), line, "end"))
        st.log_rows(rows)
        n_lines += len(rows)
    # host
    hp = bundle / "host_samples.csv"
    if hp.exists():
        prev, rows = None, []
        for r in csv.DictReader(open(hp)):
            busy = sum(int(r[k]) for k in ("user", "nice", "system", "irq", "softirq", "steal"))
            idle = int(r["idle"]) + int(r["iowait"])
            if prev:
                db_, di = busy - prev[0], idle - prev[1]
                if db_ + di > 0:
                    rows.append((float(r["t_unix"]), round(100 * db_ / (db_ + di), 1), float(r["load1"]),
                                 round(int(r["mem_avail_kb"]) / 1024, 1)))
            prev = (busy, idle)
        st.put("INSERT OR REPLACE INTO host VALUES (?,?,?,?)", rows)
    st.close()
    return {"incidents": n_inc, "end_log_lines": n_lines, "db": str(db)}
