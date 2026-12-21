"""Dry-run check of the Paper 2 runner against the protocol (pre-freeze; run on one or two sessions first).

    python testbed/p2_dryrun_check.py <folder with session zips and SHA256SUMS.txt> [schedule_p2.json]

It reads the stored records only and checks, for every study episode of the sessions found:
  1. retention: every scheduled episode of the session is stored (or the session record says it stopped),
     and invalid episodes are stored with a reason;
  2. assignment: the stored action time and fault duration equal the seeded schedule;
  3. eligibility and dispatch: an action runs only while the service is still down (D1), never in the never
     arm, and no earlier than its assigned time; its lag after the assigned time is reported;
  4. outcome ascertainment: probing ran to the end of observation (600 s) without long gaps, so recovery by
     135, 240 and 480 s is known;
  5. the decision snapshot exists, so the symptom can be read.
Nothing here changes a record. Exit code 1 if any check fails.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))

T_MAX = 600.0
OBSERVED_TO_S = T_MAX - 10.0
MAX_GAP_S = 12.0              # protocol timing.max_gap_s: a round may take its 8 s timeout plus the 2 s interval
MAX_LAG_S = 30.0              # assigned time to executed action (the 60 s decision waits up to 20 s for the snapshot)


def records(folder: Path) -> list:
    import hashlib
    import io
    import zipfile
    sums = dict(reversed(l.split()) for l in (folder / "SHA256SUMS.txt").read_text().splitlines() if l.strip())
    out = []
    for name, digest in sorted(sums.items()):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"checksum mismatch: {name}")
        z = zipfile.ZipFile(io.BytesIO(raw))
        for n in z.namelist():
            base = n.rsplit("/", 1)[-1]
            if base.startswith("s") and "-" in base and base.endswith(".json") and not base.startswith("session"):
                out.append(json.loads(z.read(n)))
    return out


def check(recs: list, schedule: dict) -> dict:
    sched = {e["episode_id"]: e for s in schedule["sessions"] for e in s["episodes"]}
    sessions = sorted({r["session"] for r in recs})
    stored = {r["episode_id"]: r for r in recs}
    fails, notes, lags = [], [], []
    for s in sessions:
        want = [e for e in sched.values() if e["session"] == s]
        stopped_at = min((r["index"] for r in recs if r["session"] == s and r.get("stop_session")), default=None)
        for e in want:
            if e["episode_id"] not in stored and (stopped_at is None or e["index"] <= stopped_at):
                fails.append(f"{e['episode_id']}: scheduled but not stored")
    for r in recs:
        if r.get("role") != "study":
            continue
        eid = r["episode_id"]
        e = sched.get(eid)
        if e is None:
            fails.append(f"{eid}: not in the schedule")
            continue
        if not r.get("valid") and not r.get("invalid_reason"):
            fails.append(f"{eid}: invalid without a reason")
        if r.get("action_at_s") != e.get("action_at_s") or r.get("fault_duration_s") != e.get("fault_duration_s"):
            fails.append(f"{eid}: assignment differs from the schedule")
        acts = [x for x in r.get("events", []) if x["event"] == "action"]
        at = e.get("action_at_s")
        if at is None and acts:
            fails.append(f"{eid}: never arm but an action ran")
        if len(acts) > 1:
            fails.append(f"{eid}: more than one action")
        if acts and at is not None:
            lag = acts[0]["t"] - float(at)
            lags.append(lag)
            if lag < -1.0:
                fails.append(f"{eid}: action at {acts[0]['t']} s, before its assigned {at} s")
            if lag > MAX_LAG_S:
                fails.append(f"{eid}: action {lag:.1f} s after its assigned time")
        if acts and r.get("up_at_action") is True:
            fails.append(f"{eid}: action ran while the service was up (D1)")
        if at is not None and not acts and r.get("valid") and r.get("up_at_action") is False:
            fails.append(f"{eid}: service down at its action time but no action ran")
        if r.get("valid") or r.get("invalid_reason") == "reset_failed":
            end = r.get("observe_end_s") or 0.0
            ts = [x[0] for x in r.get("samples", [])]
            gap = max((b - a for a, b in zip(ts, ts[1:])), default=0.0)
            if end < OBSERVED_TO_S:
                fails.append(f"{eid}: observation ended at {end} s")
            if gap > MAX_GAP_S:
                fails.append(f"{eid}: probe gap of {gap:.1f} s")
            if not ((r.get("snapshot") or {}).get("items")):
                fails.append(f"{eid}: no decision snapshot")
        if r.get("invalid_reason"):
            notes.append(f"{eid}: invalid ({r['invalid_reason']}), stored")
    lags_sorted = sorted(lags)
    return {"sessions": sessions, "study_records": sum(1 for r in recs if r.get("role") == "study"),
            "failures": fails, "notes": notes,
            "dispatch_lag_s": None if not lags else {"n": len(lags), "min": lags_sorted[0],
                                                     "median": lags_sorted[len(lags) // 2], "max": lags_sorted[-1]}}


def main() -> int:
    folder = Path(sys.argv[1])
    sch = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "schedule_p2.json"
    res = check(records(folder), json.loads(sch.read_text()))
    print(f"sessions {res['sessions']}, study records {res['study_records']}, dispatch lag {res['dispatch_lag_s']}")
    for n in res["notes"]:
        print("note:", n)
    for f in res["failures"]:
        print("FAIL:", f)
    print("PASS" if not res["failures"] else f"{len(res['failures'])} failure(s)")
    return 0 if not res["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
