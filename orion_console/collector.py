"""Collectors of the console server (live mode) and the shared ingest of ORION's loop events.

Live mode reads the cluster the way an operator's tooling would, read-only:
  * pods            kubectl get pods -o json, every 5 s
  * endpoints       kubectl get endpointslices -o json, every 10 s
  * events          kubectl get events -o json, every 5 s
  * logs            one `kubectl logs -f --prefix --timestamps -l app --all-containers` stream for all pods,
                    restarted (from the last line seen) when the set of pods or containers changes
  * host            /proc/stat, /proc/loadavg, /proc/meminfo of the machine, every 5 s
  * ORION's loop    the JSON-lines file that orion_console.live_hooks writes inside ORION's process
  * the showcase    $OUT/e2e_showcase/showcase.json (plan, start checks), when it changes

The console sends no request to the application, takes no action on the cluster and never talks to the LLM.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from . import analytics as A
from .store import Store


def kubectl(args: list, timeout: float = 20) -> subprocess.CompletedProcess:
    ctx = os.environ.get("ORION_KUBE_CONTEXT")
    cmd = ["kubectl", *(["--context", ctx] if ctx else []), *args]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return subprocess.CompletedProcess(cmd, 127, "", "kubectl not found")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def _k8s_ts(o: dict) -> float | None:
    for k in ("lastTimestamp", "eventTime", "firstTimestamp"):
        t = A.rfc3339((o.get(k) or "").replace("+00:00", "Z")) if o.get(k) else None
        if t:
            return t
    md = o.get("metadata") or {}
    return A.rfc3339(md.get("creationTimestamp") or "")


def pod_rows(items: list, ts: float) -> list:
    out = []
    for it in items:
        if it.get("kind", "Pod") != "Pod":
            continue
        md, st = it.get("metadata") or {}, it.get("status") or {}
        conds = {c["type"]: c["status"] for c in st.get("conditions") or []}
        css = st.get("containerStatuses") or []
        reason = ""
        for cs in css:
            w = (cs.get("state") or {}).get("waiting") or {}
            lt = (cs.get("lastState") or {}).get("terminated") or {}
            reason = w.get("reason") or reason or (lt.get("reason") and f"last:{lt['reason']}") or ""
        if md.get("deletionTimestamp"):
            reason = "Terminating"
        out.append((ts, md.get("name"), (md.get("labels") or {}).get("app") or "", st.get("phase") or "",
                    int(conds.get("Ready") == "True"), sum(cs.get("restartCount") or 0 for cs in css), reason))
    return out


def endpoint_rows(items: list, ts: float) -> list:
    ready: dict = {}
    for it in items:
        if it.get("kind", "EndpointSlice") != "EndpointSlice":
            continue
        svc = ((it.get("metadata") or {}).get("labels") or {}).get("kubernetes.io/service-name")
        if not svc:
            continue
        ready[svc] = ready.get(svc, 0) + sum(1 for e in it.get("endpoints") or []
                                             if (e.get("conditions") or {}).get("ready"))
    return [(ts, s, n) for s, n in sorted(ready.items())]


def event_rows(items: list) -> list:
    out = []
    for e in items:
        md, io_ = e.get("metadata") or {}, e.get("involvedObject") or {}
        ts = _k8s_ts(e)
        if ts is None:
            continue
        out.append((md.get("uid") or md.get("name"), int(e.get("count") or 1), ts, e.get("type") or "",
                    e.get("reason") or "", io_.get("kind") or "", io_.get("name") or "", (e.get("message") or "")[:1000]))
    return out


# ---------------------------------------------------------------- ORION's loop events -> store

class OrionIngest:
    """Turns live_hooks events into the probes, orion and incidents tables. Recording mode feeds the same events."""

    def __init__(self, store: Store):
        self.store = store
        self.inc: dict = {}
        self.lock = threading.Lock()

    def handle(self, ev: dict):
        k, iid, ts = ev.get("kind"), ev.get("incident"), ev.get("ts") or time.time()
        with self.lock:
            if k == "incident_start":
                self.inc[iid] = {"id": iid, "run": ev.get("run"), "fault_duration_s": ev.get("fault_duration_s"),
                                 "status": "running", "started": ts, "t0_wall": None, "loop": {}, "events": [],
                                 "samples": 0, "bad_samples": 0, "last_ok": None}
            d = self.inc.get(iid)
            if k == "t0" and d:
                d["t0_wall"] = ev["t0_wall"]
            elif k == "sample" and d:
                wall = ev.get("wall") or ts
                self.store.put("INSERT OR IGNORE INTO probes(ts, ok, codes, incident, t) VALUES (?,?,?,?,?)",
                               [(wall, int(bool(ev["ok"])), json.dumps(ev["codes"]), iid, ev["t"])])
                d["samples"] += 1
                d["bad_samples"] += 0 if ev["ok"] else 1
                d["last_ok"] = bool(ev["ok"])
                d["last_t"] = ev["t"]
                if d["samples"] % 15:            # the incident row is rewritten every 15 samples, and on events
                    return
            elif k == "event" and d:
                e = {x: y for x, y in ev.items() if x not in ("kind", "incident", "ts")}
                d["events"].append(e)
                self.store.orion(e.get("wall") or ts, iid, "event", e)
            elif k == "loop" and d:
                d["loop"][ev["key"]] = ev["value"]
                self.store.orion(ts, iid, "loop", {"key": ev["key"], "value": ev["value"]})
            elif k == "incident_done" and d:
                rec = ev.get("record") or {}
                d["status"] = "done"
                d["ended"] = ts
                d["record"] = {x: rec.get(x) for x in ("valid", "invalid_reason", "summary", "correct_action",
                                                         "action_taken", "observe_end_s", "episode_s", "pods_end",
                                                         "runbook_action", "deadline_s", "t0_wall")}
                d["loop"] = rec.get("loop") or d["loop"]
                d["t0_wall"] = d["t0_wall"] or rec.get("t0_wall")
                self._snapshot_logs(rec, iid)
                self.store.orion(ts, iid, "done", {"valid": rec.get("valid")})
            elif k in ("hooks_installed", "mirror_error"):
                self.store.orion(ts, None, k, {x: y for x, y in ev.items() if x not in ("kind", "ts")})
                return
            if d:
                self.store.incident(iid, d)

    def _snapshot_logs(self, rec: dict, iid: str):
        """The tail of each container's log at the alert (what ORION's L2 read), kept as src='snapshot'."""
        rows = []
        for key, txt in (rec.get("snapshot_logs") or {}).items():
            pod, _, cont = key.partition("/")
            last = None
            for line in (txt or "").splitlines():
                t = A.line_time(line)
                last = t if t is not None else last
                if last is not None and line.strip():
                    rows.append(A.log_row(last, pod, cont, line, f"snapshot:{iid}"))
        self.store.log_rows(rows)


# ---------------------------------------------------------------- live collectors

class Live:
    def __init__(self, store: Store, ns: str, hooks_file: Path, showcase_json: Path | None):
        self.store, self.ns = store, ns
        self.hooks_file, self.showcase_json = hooks_file, showcase_json
        self.ingest = OrionIngest(store)
        self.stop = threading.Event()
        self.health: dict = {}
        self._pods_sig: dict = {}
        self._pods_written = 0.0
        self._ep_sig = None
        self._ep_written = 0.0
        self._containers: set = set()
        self._log_proc = None
        self._last_log_ts = None
        self._buf: list = []
        self._buf_lock = threading.Lock()
        self._log_lines = 0
        self._cpu_prev = None

    def start(self):
        for name, fn in (("pods", self._pods_loop), ("events", self._events_loop), ("endpoints", self._ep_loop),
                         ("host", self._host_loop), ("hooks", self._hooks_loop), ("showcase", self._showcase_loop),
                         ("logs", self._logs_loop), ("log-flush", self._flush_loop)):
            threading.Thread(target=self._guard, args=(name, fn), name=f"col-{name}", daemon=True).start()

    def _guard(self, name, fn):
        while not self.stop.is_set():
            try:
                fn()
            except Exception as e:
                self.health[name] = f"error: {e!r}"[:300]
                time.sleep(5)

    def _every(self, s: float):
        self.stop.wait(s)

    # pods
    def _pods_loop(self):
        while not self.stop.is_set():
            r = kubectl(["get", "pods", "-n", self.ns, "-o", "json"])
            now = time.time()
            if r.returncode == 0:
                items = json.loads(r.stdout).get("items") or []
                rows = pod_rows(items, now)
                sig = {row[1]: row[2:] for row in rows}
                force = now - self._pods_written > 30
                changed = [row for row in rows if force or self._pods_sig.get(row[1]) != row[2:]]
                gone = set(self._pods_sig) - set(sig)
                for p in gone:          # a pod that disappeared: one last row, phase Deleted
                    a = self._pods_sig[p]
                    changed.append((now, p, a[0], "Deleted", 0, a[3], "Deleted"))
                self.store.put("INSERT OR REPLACE INTO pods VALUES (?,?,?,?,?,?,?)", changed)
                if force:
                    self._pods_written = now
                self._pods_sig = sig
                cont = set()
                for it in items:
                    for cs in (it.get("status") or {}).get("containerStatuses") or []:
                        cont.add((it["metadata"]["name"], cs.get("name"), cs.get("restartCount"),
                                  bool((cs.get("state") or {}).get("running"))))
                if cont != self._containers:
                    self._containers = cont
                    self._restart_logs()
                self.health["pods"] = f"ok {len(rows)} pods"
            else:
                self.health["pods"] = f"kubectl rc {r.returncode}: {r.stderr[-200:]}"
            self._every(5)

    def _ep_loop(self):
        while not self.stop.is_set():
            r = kubectl(["get", "endpointslices", "-n", self.ns, "-o", "json"])
            now = time.time()
            if r.returncode == 0:
                rows = endpoint_rows(json.loads(r.stdout).get("items") or [], now)
                sig = [x[1:] for x in rows]
                if sig != self._ep_sig or now - self._ep_written > 30:
                    self.store.put("INSERT OR REPLACE INTO endpoints VALUES (?,?,?)", rows)
                    self._ep_sig, self._ep_written = sig, now
                self.health["endpoints"] = f"ok {len(rows)} services"
            else:
                self.health["endpoints"] = f"kubectl rc {r.returncode}"
            self._every(10)

    def _events_loop(self):
        while not self.stop.is_set():
            r = kubectl(["get", "events", "-n", self.ns, "-o", "json"])
            if r.returncode == 0:
                rows = event_rows(json.loads(r.stdout).get("items") or [])
                self.store.put("INSERT OR IGNORE INTO k8s_events VALUES (?,?,?,?,?,?,?,?)", rows)
                self.health["events"] = f"ok {len(rows)} events listed"
            else:
                self.health["events"] = f"kubectl rc {r.returncode}"
            self._every(5)

    # logs
    def _restart_logs(self):
        p = self._log_proc
        if p and p.poll() is None:
            p.terminate()

    def _logs_loop(self):
        while not self.stop.is_set():
            args = ["logs", "-f", "-n", self.ns, "-l", "app", "--all-containers", "--prefix", "--timestamps",
                    "--max-log-requests", "100", "--ignore-errors"]
            if self._last_log_ts:
                args += ["--since-time", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._last_log_ts - 2))]
            else:
                args += ["--since", "10m"]
            ctx = os.environ.get("ORION_KUBE_CONTEXT")
            cmd = ["kubectl", *(["--context", ctx] if ctx else []), *args]
            try:
                self._log_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                                  bufsize=1, errors="replace")
            except FileNotFoundError:
                self.health["logs"] = "kubectl not found"
                self._every(10)
                continue
            started = time.time()
            proc = self._log_proc
            timer = threading.Timer(300, lambda: proc.poll() is None and proc.terminate())  # a fresh stream every 5 min
            timer.daemon = True
            timer.start()
            for line in proc.stdout:
                row = self.parse_stream_line(line.rstrip("\n"))
                if row:
                    with self._buf_lock:
                        self._buf.append(row)
                    self._last_log_ts = max(self._last_log_ts or 0, row[0])
                if self.stop.is_set():
                    break
            timer.cancel()
            if proc.poll() is None:
                proc.terminate()
            self.health["logs"] = f"ok, {self._log_lines} lines so far (stream restarted after {time.time() - started:.0f} s)"
            self._every(1)

    def _flush_loop(self):
        """Writes streamed lines once a second, also when the stream is quiet."""
        while not self.stop.is_set():
            self._every(1)
            with self._buf_lock:
                rows, self._buf = self._buf, []
            if rows:
                self.store.log_rows(rows)
                self._log_lines += len(rows)
                self.health["logs"] = f"ok, {self._log_lines} lines so far"

    @staticmethod
    def parse_stream_line(line: str):
        """[pod/NAME/CONTAINER] 2026-12-31T06:29:52.123456789Z message"""
        if not line.startswith("[pod/"):
            return None
        head, _, rest = line.partition("] ")
        parts = head[1:].split("/")
        if len(parts) < 3:
            return None
        pod, cont = parts[1], parts[2]
        ts_s, _, msg = rest.partition(" ")
        ts = A.rfc3339(ts_s)
        if ts is None or not msg.strip():
            return None
        return A.log_row(ts, pod, cont, msg, "stream")

    # host
    def _host_loop(self):
        while not self.stop.is_set():
            try:
                cpu = [int(x) for x in open("/proc/stat").readline().split()[1:]]
                idle, total = cpu[3] + cpu[4], sum(cpu)
                pct = None
                if self._cpu_prev:
                    di, dt = idle - self._cpu_prev[0], total - self._cpu_prev[1]
                    pct = round(100.0 * (1 - di / dt), 1) if dt else None
                self._cpu_prev = (idle, total)
                load1 = float(open("/proc/loadavg").read().split()[0])
                mem = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
                if pct is not None:
                    self.store.put("INSERT OR REPLACE INTO host VALUES (?,?,?,?)",
                                   [(time.time(), pct, load1, round(mem / 1024, 1))])
                self.health["host"] = "ok"
            except (OSError, StopIteration, ValueError) as e:
                self.health["host"] = f"unavailable: {e!r}"[:200]
            self._every(5)

    # ORION
    def _hooks_loop(self):
        pos = 0
        while not self.stop.is_set():
            if self.hooks_file.exists():
                with open(self.hooks_file) as f:
                    f.seek(pos)
                    while True:
                        line = f.readline()
                        if not line or not line.endswith("\n"):
                            break
                        pos = f.tell()
                        try:
                            self.ingest.handle(json.loads(line))
                        except (ValueError, KeyError) as e:
                            self.health["hooks"] = f"bad line: {e!r}"[:200]
                self.health["hooks"] = f"ok, read {pos} bytes"
            else:
                self.health["hooks"] = "waiting for ORION to start"
            self._every(0.5)

    def _showcase_loop(self):
        mt = None
        while not self.stop.is_set():
            p = self.showcase_json
            if p and p.exists() and p.stat().st_mtime != mt:
                mt = p.stat().st_mtime
                try:
                    d = json.loads(p.read_text())
                    self.store.meta(showcase=json.dumps({k: d.get(k) for k in (
                        "what", "showcase_seed", "protocol_version", "protocol_sha256", "git_sha", "gate_sha256",
                        "started_wall", "steps", "stopped", "completed")}, default=str))
                except ValueError:
                    pass
            self._every(5)
