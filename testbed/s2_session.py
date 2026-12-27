"""Study 2 session on a GitHub runner: start check (X0), then one session's episodes. DRAFT, 27 Dec 2026.

The episode loop is Study 1's, unchanged (orion_pilot/p2_episode.run_episode), with the Social Network
application layer from orion_pilot/s2_sn.py. The session rules are those of testbed/t4_session.py:
the committed schedule must equal the one the protocol and its seed produce; a rejected injection or a
failed verified reset stops the session; two invalid episodes in a row stop it; no episode starts if it
could end after the session time budget; --start-at resumes a stopped session once.

X0 differs from Study 1 because no data store is restored (see orion_pilot/s2_sn.py):
  X0a  the golden copy is taken on the fresh cluster, and its Deployment spec hashes must equal the
       reference committed after the pilot (protocol reset.reference). In a pilot protocol without a
       reference file, the hashes are written to out/ for review instead;
  X0b  a verified reset passes on the fresh cluster;
  X0c  the cluster still matches the golden copy afterwards.

    python testbed/s2_session.py --protocol protocol_s2.yaml --schedule schedule_s2.json --session 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion_pilot import p2_episode as E, s2_sn as A  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--start-at", type=int, default=1, help="first episode index to run (resume only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--x0-only", action="store_true", help="run the start check X0 on the real cluster, then stop")
    a = ap.parse_args()

    A.install()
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
    pilot = str(cfg["protocol_version"]).startswith("S2-pilot")

    out = Path(os.environ.get("OUT", "out")) / f"{cfg.get('out_prefix', 's2s')}{a.session:02d}"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"protocol_version": cfg["protocol_version"], "protocol_sha256": sha,
           "git_sha": os.environ.get("GITHUB_SHA"), "session": a.session, "wave": sess["wave"],
           "start_at": a.start_at, "dry_run": a.dry_run, "app": A.APP_NAME,
           "started_wall": time.time(), "criteria": {}, "steps": [], "episodes": []}

    def save():
        (out / f"session_{a.session:02d}.json").write_text(json.dumps(rec, indent=1, default=str))

    def note(label, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - rec["started_wall"], 1), **kw})
        print(f"[{rec['steps'][-1]['t']:7.1f}s] {label} " + json.dumps(kw, default=str)[:300], flush=True)
        save()

    note("schedule_ok", protocol_sha256=sha, episodes=[e["episode_id"] for e in episodes])
    pinned = {k: v for k, v in (cfg.get("testbed") or {}).items() if k.endswith("_sha256")}
    files = {"image_pins_sha256": "testbed/sn_image_pins.txt", "reference_sha256": cfg["reset"]["reference"]}
    seen = {k: hashlib.sha256(Path(files[k]).read_bytes()).hexdigest() if Path(files[k]).exists() else None
            for k in pinned}
    if seen != pinned:
        note("stopped", reason="a file the protocol pins by SHA-256 differs", expected=pinned, found=seen)
        rec["stopped"] = "pinned_file"
        save()
        return 2
    A.pin_context(cfg, a.dry_run)

    if not a.dry_run:
        golden = A.capture(cfg)
        hashes = A.reference_hashes(golden)
        (out / "spec_hashes.json").write_text(json.dumps(hashes, indent=1, sort_keys=True) + "\n")
        ref = Path(cfg["reset"]["reference"])
        if ref.exists():
            diff = A.compare_reference(golden, ref)
            x0a = not diff
            note("X0a_golden_vs_reference", reference=str(ref), deploy_diff=diff, passed=x0a,
                 data_counts=golden["data_counts"])
        elif pilot:
            x0a = True
            note("X0a_golden_vs_reference", reference=None, passed=True, pilot_hashes_written="spec_hashes.json",
                 data_counts=golden["data_counts"])
        else:
            x0a = False
            note("X0a_golden_vs_reference", reference=str(ref), passed=False, reason="reference file missing")
        res = A.reset(cfg, False)
        (out / "X0_reset.json").write_text(json.dumps(res, indent=1, default=str))
        note("X0b_reset", ok=res.get("ok"), duration_s=res.get("duration_s"),
             failed=[s for s in res["steps"] if not s["ok"]])
        after = A.check(cfg, golden)
        x0c = not after["deploy_diff"] and not after["service_diff"]
        note("X0c_check_after_reset", deploy_diff=after["deploy_diff"], service_diff=after["service_diff"],
             passed=x0c)
        rec["criteria"]["X0"] = {"X0a": x0a, "X0b": bool(res.get("ok")), "X0c": x0c}
        if not (x0a and res.get("ok") and x0c):
            note("stopped", reason="start check failed; no episode is started")
            rec["stopped"] = "X0"
            save()
            return 1
        if a.x0_only:
            rec["x0_only"] = True
            note("x0_only_done", passed=True)
            return 0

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
                 "reset_s": (r.get("reset") or {}).get("duration_s"),
                 "data_counts": (r.get("reset") or {}).get("data_counts")}
        rec["episodes"].append(brief)
        note(f"{ep['episode_id']}_done", **{k: v for k, v in brief.items() if k not in ("episode_id", "data_counts")})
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
