"""ORION operations console.

  python -m orion_console serve --live --db out/console/console.db \\
      --hooks-file out/console/orion_events.jsonl --showcase-json out/e2e_showcase/showcase.json \\
      --gate gate_e2e.json --protocol protocol_e2e.yaml --port 8080
        live: collects from the cluster (kubectl, read-only) and from ORION's loop as it runs

  python -m orion_console serve --recorded --db runs_console/<run>/console/console.db --gate gate_e2e.json
        a finished live run, under a "RECORDED RUN" banner

  python -m orion_console record --bundle <unzipped showcase artifact> --db rec.db
        builds a store from an older showcase run (no console in it), to be served with --recorded

  python -m orion_console selftest
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _protocol(path: str | None):
    if not path or not Path(path).exists():
        return None
    try:
        import yaml
        return yaml.safe_load(Path(path).read_text())
    except Exception:
        return None


def serve(a) -> int:
    import uvicorn
    from . import analytics, server
    from .store import Store
    cfg = server.CFG
    cfg.db = Path(a.db)
    cfg.mode = "recording" if a.recorded else "live"
    if a.gate and Path(a.gate).exists():
        import hashlib
        raw = Path(a.gate).read_bytes()
        cfg.gate, cfg.gate_path, cfg.gate_sha256 = json.loads(raw), a.gate, hashlib.sha256(raw).hexdigest()
    p = _protocol(a.protocol)
    if p:
        cfg.protocol = p
        cfg.deadline_s = int((p.get("e2e") or {}).get("deadline_s") or 240)
        cfg.targets = [t if isinstance(t, str) else t.get("url") for t in (p.get("sli") or {}).get("targets") or []]
    if not cfg.targets:
        cfg.targets = ["home-timeline/read", "user-timeline/read", "post/compose"]
    if a.recorded:
        if not cfg.db.exists():
            print(f"no such store: {cfg.db}", file=sys.stderr)
            return 2
        from .store import connect
        con = connect(cfg.db, readonly=True)
        row = con.execute("SELECT value FROM meta WHERE key = 'mode'").fetchone()
        con.close()
        # built by `record` from an older run: pods are full listings at the snapshots. A recorded live run keeps
        # the live rules (a row for every pod every 30 s, and a row at each change).
        analytics.POD_LISTINGS = bool(row and row[0] == "recording")
    else:
        from .collector import Live
        st = Store(cfg.db)
        st.meta(mode="live", source=a.source or "live cluster", started=str(time.time()), namespace=a.ns)
        live = Live(st, a.ns, Path(a.hooks_file), Path(a.showcase_json) if a.showcase_json else None)
        live.start()
        cfg.live = live
    uvicorn.run(server.app, host=a.host, port=a.port, log_level="warning")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="orion_console")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--db", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--live", action="store_true")
    g.add_argument("--recorded", action="store_true")
    s.add_argument("--ns", default="sn")
    s.add_argument("--hooks-file", default="out/console/orion_events.jsonl")
    s.add_argument("--showcase-json", default=None)
    s.add_argument("--gate", default="gate_e2e.json")
    s.add_argument("--protocol", default="protocol_e2e.yaml")
    s.add_argument("--source", default="")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    r = sub.add_parser("record")
    r.add_argument("--bundle", required=True)
    r.add_argument("--db", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        return serve(a)
    if a.cmd == "record":
        from .recording import build
        print(json.dumps(build(Path(a.bundle), Path(a.db))))
        return 0
    from .selftest import run
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
