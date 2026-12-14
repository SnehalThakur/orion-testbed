"""T4 pilot session on a GitHub runner: cross-run restore check (X0, as in T3), then one session's episodes.

DRAFT, 10 Dec 2026. Not yet run. Follows the T4 tab (Revision 3) and protocol_t4.yaml.
Pilot episodes set design values for T5 only; they are never analysed as evidence for RQ1 to RQ4.

Before anything runs, the committed schedule (schedule_t4.json) must equal the schedule that the
committed protocol and its seed produce, and must name the protocol's SHA-256. Otherwise: exit 2.

Stopping rules (protocol_t4.yaml, "stopping"): a failed X0 starts no episode; a rejected injection or a
failed verified reset stops the session; two invalid episodes in a row stop the session; no episode starts
if it could end after the session time budget. --start-at resumes a stopped session once, on a fresh
runner, from its first episode not run (logged in the session record).

    python testbed/t4_session.py --session 1 --golden golden_store/run-47894359784
    python testbed/t4_session.py --session 1 --golden golden_store/run-47894359784 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion_pilot import p2_episode as E, p2_reset as R  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_t4.yaml")
    ap.add_argument("--schedule", default="schedule_t4.json")
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--golden", required=True, help="stored golden folder from an earlier run")
    ap.add_argument("--start-at", type=int, default=1, help="first episode index to run (resume only)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg, sha = E.load_protocol(a.protocol)
    sched = json.loads(Path(a.schedule).read_text())
    problems = E.check_schedule(cfg, sha, sched)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    sess = next((s for s in sched["sessions"] if s["session"] == a.session), None)
    if sess is None:
        raise SystemExit(f"no session {a.session} in {a.schedule}")
    episodes = [e for e in sess["episodes"] if e["index"] >= a.start_at]
    tm = cfg["timing"]

    out = Path(os.environ.get("OUT", "out")) / f"{cfg.get('out_prefix', 't4s')}{a.session:02d}"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"protocol_version": cfg["protocol_version"], "protocol_sha256": sha,
           "git_sha": os.environ.get("GITHUB_SHA"), "session": a.session, "wave": sess["wave"],
           "start_at": a.start_at, "golden_source": a.golden, "dry_run": a.dry_run,
           "started_wall": time.time(), "criteria": {}, "steps": [], "episodes": []}

    def save():
        (out / f"session_{a.session:02d}.json").write_text(json.dumps(rec, indent=1, default=str))

    def note(label, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - rec["started_wall"], 1), **kw})
        print(f"[{rec['steps'][-1]['t']:7.1f}s] {label} " + json.dumps(kw, default=str)[:300], flush=True)
        save()

    note("schedule_ok", protocol_sha256=sha, episodes=[e["episode_id"] for e in episodes])
    R.pin_context(cfg, a.dry_run)

    # X0, the same three steps as T3 (testbed/t3_session_b.py)
    if not a.dry_run:
        gd = R.golden_dir(cfg)
        if gd.exists():
            raise SystemExit(f"{gd} already exists; a session must use the stored golden state only")
        shutil.copytree(a.golden, gd)
        golden = json.loads((gd / "golden.json").read_text())
        note("golden_copied", source=a.golden, fingerprints=golden["fingerprints"], balance=golden["balance_api"])
        before = R.check(cfg, golden)
        x0a = not before["deploy_diff"] and not before["service_diff"]
        note("X0a_check_fresh_cluster", db_diff=before["db_diff"], deploy_diff=before["deploy_diff"],
             service_diff=before["service_diff"], passed=x0a)
        res = R.reset(cfg, False)
        (out / "X0_reset.json").write_text(json.dumps(res, indent=1, default=str))
        note("X0b_reset", ok=res.get("ok"), duration_s=res.get("duration_s"),
             failed=[s for s in res["steps"] if not s["ok"]])
        after = R.check(cfg, golden)
        x0c = not after["deploy_diff"] and not after["service_diff"]
        note("X0c_check_after_restore", deploy_diff=after["deploy_diff"], service_diff=after["service_diff"],
             db_diff_with_load_back_on=after["db_diff"], passed=x0c)
        rec["criteria"]["X0"] = {"X0a": x0a, "X0b": bool(res.get("ok")), "X0c": x0c}
        if not (x0a and res.get("ok") and x0c):
            note("stopped", reason="cross-run restore failed; no episode is started")
            rec["stopped"] = "X0"
            save()
            return 1

    invalid_run = 0
    for ep in episodes:
        elapsed = time.time() - rec["started_wall"]
        if elapsed + tm["episode_estimate_s"] > tm["session_budget_s"]:
            note("stopped", reason="session time budget", next_episode=ep["episode_id"])
            rec["stopped"] = "budget"
            save()
            return 1
        note(f"{ep['episode_id']}_start", run=ep["run"], cell=ep["cell"], arm=ep["arm"], role=ep["role"])
        r = E.run_episode(cfg, ep, a.dry_run)
        r["protocol_sha256"], r["git_sha"] = sha, rec["git_sha"]
        if not a.dry_run:
            (out / f"{ep['episode_id']}.json").write_text(json.dumps(r, default=str))
        s = r.get("summary", {})
        brief = {"episode_id": ep["episode_id"], "cell": ep["cell"], "arm": ep["arm"], "role": ep["role"],
                 "action_at_s": ep.get("action_at_s"), "fault_duration_s": ep.get("fault_duration_s"),
                 "valid": r.get("valid"), "invalid_reason": r.get("invalid_reason"),
                 "action_taken": r.get("action_taken"),
                 "up_at_decision_p2": (r.get("features") or {}).get("up_at_decision_p2"),
                 "p2": s.get("p2"), "p1": s.get("p1"), "episode_s": r.get("episode_s"),
                 "reset_s": (r.get("reset") or {}).get("duration_s")}
        rec["episodes"].append(brief)
        note(f"{ep['episode_id']}_done", **{k: v for k, v in brief.items() if k != "episode_id"})
        invalid_run = 0 if r.get("valid") else invalid_run + 1
        if r.get("stop_session"):
            note("stopped", reason=f"{ep['episode_id']}: {r.get('invalid_reason')}")
            rec["stopped"] = r.get("invalid_reason")
            save()
            return 1
        if invalid_run >= 2:
            note("stopped", reason="two invalid episodes in a row")
            rec["stopped"] = "two_invalid"
            save()
            return 1

    rec["completed"] = True
    note(f"session_{a.session:02d}_done", completed=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
