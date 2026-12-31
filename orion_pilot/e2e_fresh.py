"""Fresh evidence for the end-to-end loop (new file, 31 Dec 2026; used by testbed/e2e_showcase_v2.py).

Found in the first showcase (run 52826563045): pod logs outlive an incident, so the L2 view showed error lines
written during an EARLIER incident and at start-up. In both network-partition incidents the LLM followed those
stale "post-storage-service: connection refused" lines and proposed the wrong restart.

This module keeps only log lines and Kubernetes events written after the incident began (with a small margin for clock skew between the
pods and the runner). A line with no timestamp of its own (a continuation) takes the time of the line before it in
the same log; lines before the first timestamp are dropped. Nothing about the fault type is used. Everything else in
the loop (snapshot, scrub, view, menu, guard, gate, D1, deadline) is orion_pilot/e2e.py unchanged.

    from orion_pilot import e2e, e2e_fresh
    e2e_fresh.install()          # e2e.scrub now returns fresh logs only
"""
from __future__ import annotations

import calendar
import re
import time

from . import e2e

MARGIN_S = 5.0
_PAT = [   # (regex, strptime format); every service of the testbed writes UTC
    (re.compile(r"\[(\d{4}-[A-Z][a-z]{2}-\d{2} \d{2}:\d{2}:\d{2})"), "%Y-%b-%d %H:%M:%S"),      # C++ services
    (re.compile(r"(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})"), "%Y/%m/%d %H:%M:%S"),               # nginx
    (re.compile(r"([A-Z][a-z]{2} [A-Z][a-z]{2} +\d{1,2} \d{2}:\d{2}:\d{2} \d{4})"), "%a %b %d %H:%M:%S %Y"),  # Thrift
    (re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})"), "%Y-%m-%dT%H:%M:%S"),               # ISO (MongoDB)
    (re.compile(r"(\d{1,2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}:\d{2})"), "%d %b %Y %H:%M:%S"),     # Redis
]


def line_time(line: str) -> float | None:
    for rx, fmt in _PAT:
        m = rx.search(line)
        if m:
            try:
                return float(calendar.timegm(time.strptime(re.sub(r" +", " ", m.group(1)), fmt)))
            except ValueError:
                continue
    return None


def fresh_text(txt: str, t0_wall: float, margin: float = MARGIN_S) -> tuple[str, int, int]:
    keep, last, dropped = [], None, 0
    for l in (txt or "").splitlines():
        t = line_time(l)
        if t is not None:
            last = t
        if last is not None and last >= t0_wall - margin:
            keep.append(l)
        elif l.strip():
            dropped += 1
    return "\n".join(keep), len(keep), dropped


_orig_scrub = e2e.scrub


def scrub_fresh(snap: dict, t0: float) -> dict:
    sc = _orig_scrub(snap, t0)
    kept = dropped = 0
    logs = {}
    for k, txt in (sc.get("logs") or {}).items():
        t, nk, nd = fresh_text(txt, t0)
        logs[k] = t
        kept, dropped = kept + nk, dropped + nd
    sc["logs"] = logs
    ev_keep = []
    for e in sc.get("events") or []:
        ts = e.get("lastTimestamp") or e.get("eventTime") or e.get("firstTimestamp") or ""
        t = line_time(str(ts))
        if t is not None and t >= t0 - MARGIN_S:
            ev_keep.append(e)
    sc["fresh_logs"] = {"kept_lines": kept, "dropped_lines": dropped, "kept_events": len(ev_keep),
                        "dropped_events": len(sc.get("events") or []) - len(ev_keep), "margin_s": MARGIN_S}
    sc["events"] = ev_keep
    return sc


def install() -> None:
    e2e.scrub = scrub_fresh
