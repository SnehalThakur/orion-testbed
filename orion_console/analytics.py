"""Log parsing and the console's own analytics.

Two kinds of code live here, and the console keeps them apart on screen:

  * Parsing (levels, timestamps, service names, templates). Plain bookkeeping.
  * Supporting signals: the error-rate anomaly score, new log patterns, and the evidence ranking of likely root
    causes. These are this console's heuristics. They were NOT part of Study 1 or Study 2, were never evaluated, and
    never feed ORION's decisions. ORION's own diagnosis is the LLM proposal checked by the L4 guard
    (orion_pilot/e2e.py). The weights below are my choice, written down here so anyone can check them.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import re
import statistics
import time

from . import topology

# ---------------------------------------------------------------- parsing

# ORION's own rule for "a log line that reports an error" (orion_pilot/e2e.py, ERRORISH), so the console and the
# L2 evidence view agree on which lines are errors.
ERRORISH = re.compile(r"error|fail|timed? ?out|exception|refused|unavailable|could not|cannot", re.I)

_LEVEL_PATTERNS = [
    (re.compile(r"<(error|fatal)>|\[(error|crit|alert|emerg)\]|\"s\":\"[EF]\"", re.I), "error"),
    (re.compile(r"<warn(ing)?>|\[warn\]|\"s\":\"W\"", re.I), "warn"),
    (re.compile(r"<(info|debug|trace)>|\[(notice|info|debug)\]|\"s\":\"[ID]\d?\"", re.I), "info"),
]

# timestamps written by the services themselves (as orion_pilot/e2e_fresh.py, all UTC)
_TS = [
    (re.compile(r"\[(\d{4}-[A-Z][a-z]{2}-\d{2} \d{2}:\d{2}:\d{2})(\.\d+)?"), "%Y-%b-%d %H:%M:%S"),
    (re.compile(r"(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})"), "%Y/%m/%d %H:%M:%S"),
    (re.compile(r"([A-Z][a-z]{2} [A-Z][a-z]{2} +\d{1,2} \d{2}:\d{2}:\d{2} \d{4})"), "%a %b %d %H:%M:%S %Y"),
    (re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?"), "%Y-%m-%dT%H:%M:%S"),
    (re.compile(r"(\d{1,2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}:\d{2})(\.\d+)?"), "%d %b %Y %H:%M:%S"),
]


def level_of(msg: str) -> str:
    for rx, lv in _LEVEL_PATTERNS:
        if rx.search(msg):
            return lv
    return "error" if ERRORISH.search(msg) else "info"


def line_time(line: str) -> float | None:
    """The time a service wrote into its own line, or None (a continuation line)."""
    for rx, fmt in _TS:
        m = rx.search(line)
        if m:
            try:
                t = float(calendar.timegm(time.strptime(re.sub(r" +", " ", m.group(1)), fmt)))
            except ValueError:
                continue
            frac = m.group(2) if m.lastindex and m.lastindex >= 2 else None
            return t + (float(frac) if frac else 0.0)
    return None


def rfc3339(ts: str) -> float | None:
    """Kubelet / Kubernetes timestamps: 2026-12-31T06:29:52.123456789Z"""
    m = re.match(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?Z", ts or "")
    if not m:
        return None
    return calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")) + (float(m.group(2)[:10]) if m.group(2) else 0)


_POD = re.compile(r"^(.+?)-[a-z0-9]{8,10}-[a-z0-9]{5}$")


def service_of_pod(pod: str) -> str:
    """deployment pods are <deployment>-<replicaset hash>-<pod hash>"""
    m = _POD.match(pod)
    return m.group(1) if m else pod


_MASKS = [
    (re.compile(r"^\s*\{\"t\":\{\"\$date\":\"[^\"]+\"\},"), "{"),                 # MongoDB JSON time
    (re.compile(r"\[\d{4}-[A-Z][a-z]{2}-\d{2} [\d:.]+\]\s*"), ""),
    (re.compile(r"^\d{4}/\d{2}/\d{2} [\d:]+\s*"), ""),
    (re.compile(r"[A-Z][a-z]{2} [A-Z][a-z]{2} +\d{1,2} [\d:]+ \d{4}\s*"), ""),
    (re.compile(r"^\d+:[A-Z] \d{1,2} [A-Z][a-z]{2} \d{4} [\d:.]+\s*"), ""),          # Redis
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<uuid>"),
    (re.compile(r"\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b"), "<ip>"),
    (re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{16,}\b", re.I), "<hex>"),
    (re.compile(r"\b\d+(\.\d+)?\b"), "<n>"),
    (re.compile(r"\s+"), " "),
]


def template(msg: str) -> tuple[str, str]:
    """A log pattern: the line with times, ids, addresses and numbers masked (a light version of Drain's first
    step). Returns (pattern, short key)."""
    t = msg
    for rx, rep in _MASKS:
        t = rx.sub(rep, t)
    t = t.strip()[:200]
    return t, hashlib.sha1(t.encode()).hexdigest()[:10]


def mentions(msg: str) -> set:
    """Components a log line names: "Host: post-storage-service", "Failed to connect user-timeline-client"."""
    out = set()
    for m in re.finditer(r"Host: ([a-z][a-z-]+)", msg):
        out.add(m.group(1))
    for m in re.finditer(r"\b([a-z][a-z-]+)-client\b", msg):
        out.add(m.group(1) + "-service")
    for n in topology.NODES:
        if n in msg:
            out.add(n)
    return {n for n in out if n in topology.NODES}


def log_row(ts: float, pod: str, container: str, msg: str, src: str) -> tuple:
    tpl, key = template(msg)
    lv = level_of(msg)
    return (ts, service_of_pod(pod), pod, container, lv, int(bool(ERRORISH.search(msg)) or lv == "error"),
            msg[:4000], tpl, key, src)


# ---------------------------------------------------------------- supporting signals (not evaluated)

ANOMALY_NOTE = ("Console heuristic, not evaluated in Studies 1 and 2, and not used by ORION's decisions.")


def error_counts(con, t_from: float, t_to: float, bucket: float = 10.0) -> dict:
    """{service: {bucket_start: error lines}}"""
    rows = con.execute("SELECT service, CAST(ts / ? AS INTEGER) * ? AS b, COUNT(*) FROM logs "
                       "WHERE errorish = 1 AND ts >= ? AND ts < ? GROUP BY service, b",
                       (bucket, bucket, t_from, t_to)).fetchall()
    out: dict = {}
    for s, b, n in rows:
        out.setdefault(s, {})[b] = n
    return out


def anomaly_scores(con, t: float, window: float = 60.0, baseline: float = 600.0, bucket: float = 10.0) -> dict:
    """Robust z-score of each service's error lines in the last `window` seconds, against the `baseline` seconds
    before it: (now - median) / (1.4826 * MAD + 1). The +1 keeps a quiet service from scoring high on one line.
    Returns {service: {"score", "now_per_min", "base_per_min"}}."""
    t0 = t - window - baseline
    counts = error_counts(con, t0, t, bucket)
    nb = int(baseline / bucket)
    out = {}
    for s, bk in counts.items():
        start = int((t - window) / bucket) * bucket
        now = sum(n for b, n in bk.items() if b >= start)
        base = [bk.get(int((t - window - baseline) / bucket) * bucket + i * bucket, 0) for i in range(nb)]
        per_bucket_now = now / (window / bucket)
        med = statistics.median(base) if base else 0.0
        mad = statistics.median([abs(x - med) for x in base]) if base else 0.0
        score = (per_bucket_now - med) / (1.4826 * mad + 1.0)
        out[s] = {"score": round(score, 2), "now_per_min": round(now * 60 / window, 1),
                  "base_per_min": round(med * 60 / bucket, 1)}
    return out


def new_patterns(con, t_from: float, t_to: float, lookback: float = 900.0, limit: int = 20) -> list:
    """Error-ish log patterns seen in [t_from, t_to) that did not appear in the `lookback` seconds before t_from."""
    rows = con.execute(
        "SELECT tkey, template, service, COUNT(*) AS n, MIN(ts) AS first, MAX(msg) AS sample FROM logs "
        "WHERE errorish = 1 AND ts >= ? AND ts < ? GROUP BY tkey, service ORDER BY first", (t_from, t_to)).fetchall()
    old = {r[0] for r in con.execute("SELECT DISTINCT tkey FROM logs WHERE ts >= ? AND ts < ?",
                                     (t_from - lookback, t_from)).fetchall()}
    out = [dict(r) | {"new": r["tkey"] not in old} for r in rows]
    out.sort(key=lambda r: (not r["new"], r["first"]))
    return out[:limit]


POD_MAX_AGE = 90.0      # live mode writes every pod every 30 s (and each change at once)
POD_LISTINGS = False    # a recording holds full pod listings at a few moments (the snapshots): use the latest one


def pods_at(con, t: float) -> dict:
    """Latest known state of each pod at time t: {pod: row}. Live: deleted pods, and pods with no row in the last
    POD_MAX_AGE seconds, are left out. Recording: the latest full listing at or before t."""
    if POD_LISTINGS:
        m = con.execute("SELECT MAX(ts) FROM pods WHERE ts <= ?", (t,)).fetchone()[0]
        if m is None:
            return {}
        rows = con.execute("SELECT * FROM pods WHERE ts = ?", (m,)).fetchall()
        return {r["pod"]: dict(r) for r in rows if r["phase"] != "Deleted"}
    rows = con.execute("SELECT p.* FROM pods p JOIN (SELECT pod, MAX(ts) AS m FROM pods WHERE ts <= ? AND ts > ? "
                       "GROUP BY pod) q ON p.pod = q.pod AND p.ts = q.m", (t, t - POD_MAX_AGE)).fetchall()
    return {r["pod"]: dict(r) for r in rows if r["phase"] != "Deleted"}


def app_health(con, t: float, t_since: float | None = None) -> dict:
    """{app: {pods, ready, restarts, restarts_since, reasons}} at time t (restarts_since: increase since t_since)."""
    now, out = pods_at(con, t), {}
    before = pods_at(con, t_since) if t_since else {}
    for p in now.values():
        a = p["app"] or service_of_pod(p["pod"])
        o = out.setdefault(a, {"pods": 0, "ready": 0, "restarts": 0, "restarts_since": 0, "reasons": []})
        o["pods"] += 1
        o["ready"] += int(bool(p["ready"]))
        o["restarts"] += p["restarts"] or 0
        if p["reason"]:
            o["reasons"].append(p["reason"])
    if t_since:
        b = {}
        for p in before.values():
            a = p["app"] or service_of_pod(p["pod"])
            b[a] = b.get(a, 0) + (p["restarts"] or 0)
        for a, o in out.items():
            o["restarts_since"] = max(0, o["restarts"] - b.get(a, o["restarts"]))
    return out


def endpoints_at(con, t: float) -> dict:
    if POD_LISTINGS:      # a recording: only the endpoints listed together with the latest pod listing
        m = con.execute("SELECT MAX(ts) FROM pods WHERE ts <= ?", (t,)).fetchone()[0]
        return {r[0]: r[1] for r in con.execute("SELECT service, ready FROM endpoints WHERE ts = ?", (m,))} if m else {}
    rows = con.execute("SELECT e.service, e.ready FROM endpoints e JOIN (SELECT service, MAX(ts) AS m FROM endpoints "
                       "WHERE ts <= ? GROUP BY service) q ON e.service = q.service AND e.ts = q.m", (t,)).fetchall()
    return {r[0]: r[1] for r in rows}


# weights of the evidence ranking: my choice, stated, not tuned on any outcome
RCA_WEIGHTS = {"not_ready": 3.0, "no_endpoint": 2.5, "restarted": 2.0, "named_in_errors": 1.5, "error_anomaly": 1.0,
               "deepest": 0.75}
RCA_NOTE = ("Evidence ranking by the console: a weighted count of hard signals (pods not ready, no ready endpoint, "
            "restarts), how often other components' error lines name it, its own error-rate anomaly, and whether it is "
            "the deepest anomalous component in the call graph. Weights " + json.dumps(RCA_WEIGHTS) + ". " + ANOMALY_NOTE)


def rca_ranking(con, t_from: float, t_to: float, top: int = 5) -> list:
    """Rank components as likely root causes for the window [t_from, t_to). Returns a list of
    {component, score, signals: [text], kind}."""
    health = app_health(con, t_to, t_from)
    eps = endpoints_at(con, t_to)
    anom = anomaly_scores(con, t_to, window=max(30.0, t_to - t_from))
    named: dict = {}
    examples: dict = {}
    for r in con.execute("SELECT service, msg FROM logs WHERE errorish = 1 AND ts >= ? AND ts < ? LIMIT 20000",
                         (t_from, t_to)):
        for m in mentions(r["msg"]):
            if m != r["service"]:
                named[m] = named.get(m, 0) + 1
                examples.setdefault(m, (r["service"], r["msg"][:220]))
    anomalous = {s for s, a in anom.items() if a["score"] >= 3}
    out = []
    for n in topology.NODES:
        sig, sc = [], 0.0
        h = health.get(n)
        if h and h["ready"] < h["pods"]:
            sc += RCA_WEIGHTS["not_ready"]
            sig.append(f"{h['pods'] - h['ready']} of {h['pods']} pods not ready" +
                       (f" ({', '.join(sorted(set(h['reasons'])))})" if h["reasons"] else ""))
        if n in eps and eps[n] == 0:
            sc += RCA_WEIGHTS["no_endpoint"]
            sig.append("Service has no ready endpoint")
        if h and h["restarts_since"] > 0:
            sc += RCA_WEIGHTS["restarted"]
            sig.append(f"{h['restarts_since']} container restart(s) in the window")
        if named.get(n):
            k = min(1.0, named[n] / 20)
            sc += RCA_WEIGHTS["named_in_errors"] * k
            src, msg = examples[n]
            sig.append(f"named in {named[n]} error line(s) of other components, e.g. {src}: {msg}")
        if n in anomalous:
            sc += RCA_WEIGHTS["error_anomaly"]
            a = anom[n]
            sig.append(f"own error rate {a['now_per_min']}/min against a baseline of {a['base_per_min']}/min "
                       f"(score {a['score']})")
        if sc > 0 and (n in anomalous or named.get(n) or (h and h["ready"] < h["pods"])):
            if not any(c in anomalous or (health.get(c) and health[c]["ready"] < health[c]["pods"])
                       for c in topology.downstream(n)):
                sc += RCA_WEIGHTS["deepest"]
                sig.append("no component it depends on shows a problem (deepest in the call graph)")
        if sc > 0:
            out.append({"component": n, "score": round(sc, 2), "signals": sig, "kind": topology.kind(n)})
    out.sort(key=lambda r: -r["score"])
    return out[:top]
