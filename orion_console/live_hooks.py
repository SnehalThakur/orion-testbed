"""Stream ORION's loop to the console while it runs, without changing ORION.

Runs inside the process that runs orion_pilot.e2e.run_incident. install(path) does two things:

  1. wraps e2e.run_incident so the console learns when an incident starts (its id, fault class, duration) and
     gets the final record when it ends (without the 1-2 MB cluster snapshot);
  2. starts a watcher thread that, twice a second, finds the running run_incident frame and reads its local
     `rec` (the incident record that run_incident builds). New probe samples, new loop events and changed loop
     fields are appended to a JSON-lines file, which the console server tails.

Nothing is written into `rec` and no function of the loop is replaced (run_incident itself runs unchanged inside the
wrapper), so ORION's decisions are exactly those of orion_pilot/e2e.py. The watcher only reads. Its cost is one
dictionary walk every 0.5 s.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

POLL_S = 0.5
_SKIP_LOOP = {"proposer"}          # sent once, when complete (it holds the raw LLM answer)


class _Mirror:
    def __init__(self, path: Path, code):
        self.path, self.code = path, code
        self.f = open(path, "a", buffering=1)
        self.lock = threading.RLock()     # one lock: emit, begin, poll and end never interleave
        self.cur = None            # incident id being watched
        self.n_samples = self.n_events = 0
        self.loop_sent: dict = {}
        self.t0_sent = False
        self.stop = threading.Event()
        threading.Thread(target=self._run, name="orion-console-mirror", daemon=True).start()

    def emit(self, kind: str, **kw):
        with self.lock:
            self.f.write(json.dumps({"ts": time.time(), "kind": kind, **kw}, default=str) + "\n")

    def begin(self, inc: dict):
        with self.lock:
            self.cur = inc.get("incident_id")
            self.n_samples = self.n_events = 0
            self.loop_sent, self.t0_sent = {}, False
            self.emit("incident_start", incident=self.cur, run=inc.get("run"),
                      fault_duration_s=inc.get("fault_duration_s"))

    def _rec(self):
        for fr in list(sys._current_frames().values()):
            f = fr
            while f is not None:
                if f.f_code is self.code:
                    try:
                        return f.f_locals.get("rec")
                    except Exception:
                        return None
                f = f.f_back
        return None

    def poll(self, rec):
        with self.lock:
            self._poll(rec)

    def _poll(self, rec):
        if not isinstance(rec, dict) or self.cur is None or rec.get("incident_id") != self.cur:
            return                          # no incident running, or a record read just before the last one ended
        iid = self.cur
        if not self.t0_sent and rec.get("t0_wall"):
            self.t0_sent = True
            self.emit("t0", incident=iid, t0_wall=rec["t0_wall"])
        new = list((rec.get("samples") or [])[self.n_samples:])      # one copy: the loop may append meanwhile
        self.n_samples += len(new)
        t0 = rec.get("t0_wall")
        for s in new:
            self.emit("sample", incident=iid, t=s[0], ok=s[1], codes=s[2], wall=(t0 + s[0]) if t0 else None)
        new = list((rec.get("events") or [])[self.n_events:])
        self.n_events += len(new)
        for e in new:
            self.emit("event", incident=iid, **e)
        loop = rec.get("loop") or {}
        for k, v in list(loop.items()):
            if k in _SKIP_LOOP:
                continue
            j = json.dumps(v, default=str, sort_keys=True)
            if self.loop_sent.get(k) != j:
                self.loop_sent[k] = j
                self.emit("loop", incident=iid, key=k, value=v)
        pr = loop.get("proposer")
        if pr is not None and "proposer" not in self.loop_sent:
            self.loop_sent["proposer"] = "sent"
            self.emit("loop", incident=iid, key="proposer", value=pr)

    def _run(self):
        while not self.stop.is_set():
            try:
                self.poll(self._rec())     # the frame is found outside the lock; it is read inside
            except Exception as e:          # the console must never disturb the loop
                self.emit("mirror_error", error=repr(e)[:300])
            time.sleep(POLL_S)

    def end(self, rec: dict):
        with self.lock:
            try:
                self._poll(rec)             # catch what changed since the last poll
            except Exception:
                pass
            self._end(rec)

    def _end(self, rec: dict):
        light = {k: v for k, v in rec.items() if k not in ("snapshot", "samples", "events")}
        snap = rec.get("snapshot") or {}
        light["snapshot_logs"] = {k: (v or {}).get("out", "")
                                  for k, v in ((snap.get("items") or {}).get("logs") or {}).items()}
        self.emit("incident_done", incident=self.cur, record=light)
        self.cur = None


_mirror: _Mirror | None = None


def install(path: str | Path) -> None:
    """Call once, before the first incident, in the process that runs the loop."""
    global _mirror
    from orion_pilot import e2e
    if getattr(e2e.run_incident, "_orion_console", False):
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    original = e2e.run_incident
    _mirror = _Mirror(p, original.__code__)

    def run_incident(cfg, inc, gate, url, num_thread, dry=False):
        _mirror.begin(inc)
        rec = original(cfg, inc, gate, url, num_thread, dry)
        _mirror.end(rec)
        return rec

    run_incident._orion_console = True
    e2e.run_incident = run_incident
    _mirror.emit("hooks_installed", poll_s=POLL_S)
