"""The console's store: one SQLite file (WAL mode) holds every signal the console shows.

Tables
  meta        key/value: mode (live | recording), source, cluster, start time
  logs        one row per log line, with full-text search (FTS5) over the message
  probes      ORION's own SLI rounds (the probe of the studies; the console sends no probe of its own)
  pods        pod state over time (a row when a pod changes, and every 30 s)
  endpoints   ready endpoints per Service over time
  k8s_events  Kubernetes events, one row per (uid, count)
  host        the runner's CPU, load and memory
  orion       ORION's loop, as it happens: samples, events and loop fields of each incident
  incidents   one row per incident, its latest state as JSON

All times are Unix seconds (UTC). Only one thread writes (Store.writer); readers open their own connection.
"""
from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY, ts REAL, service TEXT, pod TEXT, container TEXT,
    level TEXT, errorish INTEGER, msg TEXT, template TEXT, tkey TEXT, src TEXT);
CREATE INDEX IF NOT EXISTS logs_ts ON logs(ts);
CREATE INDEX IF NOT EXISTS logs_svc_ts ON logs(service, ts);
CREATE UNIQUE INDEX IF NOT EXISTS logs_dedupe ON logs(pod, container, ts, msg);
CREATE VIRTUAL TABLE IF NOT EXISTS logs_fts USING fts5(msg, content='logs', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS logs_ai AFTER INSERT ON logs BEGIN
    INSERT INTO logs_fts(rowid, msg) VALUES (new.id, new.msg); END;
CREATE TABLE IF NOT EXISTS probes(ts REAL PRIMARY KEY, ok INTEGER, codes TEXT, incident TEXT, t REAL);
CREATE TABLE IF NOT EXISTS pods(ts REAL, pod TEXT, app TEXT, phase TEXT, ready INTEGER, restarts INTEGER,
    reason TEXT, PRIMARY KEY(ts, pod));
CREATE INDEX IF NOT EXISTS pods_app ON pods(app, ts);
CREATE TABLE IF NOT EXISTS endpoints(ts REAL, service TEXT, ready INTEGER, PRIMARY KEY(ts, service));
CREATE TABLE IF NOT EXISTS k8s_events(uid TEXT, count INTEGER, ts REAL, type TEXT, reason TEXT, kind TEXT,
    name TEXT, message TEXT, PRIMARY KEY(uid, count));
CREATE INDEX IF NOT EXISTS ev_ts ON k8s_events(ts);
CREATE TABLE IF NOT EXISTS host(ts REAL PRIMARY KEY, cpu_pct REAL, load1 REAL, mem_avail_mb REAL);
CREATE TABLE IF NOT EXISTS orion(id INTEGER PRIMARY KEY, ts REAL, incident TEXT, kind TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS orion_inc ON orion(incident, id);
CREATE TABLE IF NOT EXISTS incidents(id TEXT PRIMARY KEY, data TEXT, updated REAL);
"""


def connect(path: str | Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False, timeout=10)
    else:
        con = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
    con.row_factory = sqlite3.Row
    return con


class Store:
    """Writes go through one queue and one thread, so collectors never block each other."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = connect(self.path)
        con.executescript(SCHEMA)
        con.commit()
        con.close()
        self.q: queue.Queue = queue.Queue(maxsize=200000)
        self.writes = 0
        self._stop = threading.Event()
        self.writer = threading.Thread(target=self._run, name="store-writer", daemon=True)
        self.writer.start()

    # ------------------------------------------------------------------ writes
    def put(self, sql: str, rows: list):
        if rows:
            self.q.put((sql, rows))

    def meta(self, **kw):
        self.put("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                 [(k, v if isinstance(v, str) else json.dumps(v)) for k, v in kw.items()])

    def log_rows(self, rows: list):
        """rows: (ts, service, pod, container, level, errorish, msg, template, tkey, src)"""
        self.put("INSERT OR IGNORE INTO logs(ts, service, pod, container, level, errorish, msg, template, tkey, src) "
                 "VALUES (?,?,?,?,?,?,?,?,?,?)", rows)

    def incident(self, iid: str, data: dict):
        self.put("INSERT OR REPLACE INTO incidents(id, data, updated) VALUES (?,?,?)",
                 [(iid, json.dumps(data, default=str), time.time())])

    def orion(self, ts: float, incident: str | None, kind: str, data: dict):
        self.put("INSERT INTO orion(ts, incident, kind, data) VALUES (?,?,?,?)",
                 [(ts, incident, kind, json.dumps(data, default=str))])

    def _run(self):
        con = connect(self.path)
        while not self._stop.is_set() or not self.q.empty():
            try:
                sql, rows = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            batch = [(sql, rows)]
            while len(batch) < 500:                       # group what is waiting into one transaction
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            try:
                with con:
                    for s, r in batch:
                        con.executemany(s, r)
                self.writes += sum(len(r) for _, r in batch)
            except sqlite3.Error as e:                    # one bad batch must not stop the console
                print(f"[store] write failed: {e!r}", flush=True)
        con.close()

    def flush(self, timeout: float = 30):
        t = time.time()
        while not self.q.empty() and time.time() - t < timeout:
            time.sleep(0.05)
        time.sleep(0.2)

    def close(self):
        self.flush()
        self._stop.set()
        self.writer.join(10)
