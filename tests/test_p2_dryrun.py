import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "testbed"))
import p2_dryrun_check as C  # noqa: E402


def _ep(eid, idx, at, d=300):
    return {"role": "study", "episode_id": eid, "session": 1, "index": idx, "action_at_s": at, "fault_duration_s": d}


def _rec(e, acts=(), up=False, end=600.2, valid=True, reason=None, snap=True, gap=2.0):
    ts = [0.0]
    while ts[-1] < end - gap:
        ts.append(round(ts[-1] + gap, 2))
    return {**e, "valid": valid, "invalid_reason": reason, "up_at_action": up, "observe_end_s": end,
            "events": [{"event": "action", "t": t} for t in acts], "samples": [[t, True, []] for t in ts],
            "snapshot": {"items": [1]} if snap else {}}


SCHED = {"sessions": [{"session": 1, "episodes": [_ep("s01-01", 1, 60), _ep("s01-02", 2, None), _ep("s01-03", 3, 180),
                                                    _ep("s01-04", 4, 240)]}]}


def test_clean_session_passes():
    e = SCHED["sessions"][0]["episodes"]
    recs = [_rec(e[0], [61.5]), _rec(e[1]), _rec(e[2], [181.0]), _rec(e[3], [], up=True)]
    r = C.check(recs, SCHED)
    assert r["failures"] == [] and r["dispatch_lag_s"]["n"] == 2


def test_each_fault_is_caught():
    e = SCHED["sessions"][0]["episodes"]
    recs = [_rec(e[0], [61.5], up=True),                                  # D1 broken
            _rec(e[1], [70.0]),                                           # never arm acted
            _rec({**e[2], "action_at_s": 120}, [121.0], end=400.0)]       # wrong arm, observation cut short
    r = C.check(recs, SCHED)
    f = " | ".join(r["failures"])
    assert "D1" in f and "never arm" in f and "assignment" in f and "observation ended" in f
    assert "s01-04: scheduled but not stored" in f


def test_failed_reset_is_kept_and_checked():
    e = SCHED["sessions"][0]["episodes"]
    recs = [_rec(e[0], [61.5]), _rec(e[1]), _rec(e[2], [181.0], valid=False, reason="reset_failed"),
            {**_rec(e[3], [], up=True), "stop_session": True}]
    r = C.check(recs, SCHED)
    assert r["failures"] == [] and any("reset_failed" in n for n in r["notes"])


def test_gap_rule_follows_the_protocol():
    e = SCHED["sessions"][0]["episodes"]
    ok = [_rec(e[0], [61.5], gap=10.1), _rec(e[1], gap=10.1), _rec(e[2], [181.0]), _rec(e[3], [], up=True)]
    assert C.check(ok, SCHED)["failures"] == []                     # an 8 s round timeout plus 2 s is allowed
    bad = [_rec(e[0], [61.5], gap=13.0), _rec(e[1]), _rec(e[2], [181.0]), _rec(e[3], [], up=True)]
    assert any("probe gap" in f for f in C.check(bad, SCHED)["failures"])
