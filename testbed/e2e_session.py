"""End-to-end demonstration: one session on a GitHub runner. DRAFT, 28 Dec 2026.

    python testbed/e2e_session.py --protocol protocol_e2e.yaml --schedule schedule_e2e.json --session 1
    python testbed/e2e_session.py ... --session 1 --pilot 5      # harness pilot: first 5 incidents, pilot gate

Start check X0 as Study 2 (testbed/s2_session.py): golden copy against the committed reference, a verified reset,
a clean check. Then the Ollama server must report the protocol's version and model digest, and the gate file must
match the protocol's SHA-256. A pilot (--pilot N) uses a gate that acts at 60 s for every symptom, writes to
runs_e2e_pilot, and is never part of the demonstration.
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
from orion_pilot import e2e, p2_agent, p2_episode as E, s2_sn as A  # noqa: E402

PILOT_GATE = {"choice": {}, "unseen_symptom_wait_s": 60, "note": "pilot gate: 60 s for every symptom"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--pilot", type=int, default=0, help="harness pilot: run only the first N incidents")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    A.install()
    cfg, sha = E.load_protocol(a.protocol)
    sched = json.loads(Path(a.schedule).read_text())
    if sched != e2e.make_schedule(cfg, sha):
        print("schedule differs from the one the protocol and its seed give", file=sys.stderr)
        return 2
    sess = next(s for s in sched["sessions"] if s["session"] == a.session)
    incidents = sess["incidents"][:a.pilot] if a.pilot else sess["incidents"]
    ec = cfg["e2e"]
    out = Path(os.environ.get("OUT", "out")) / (f"e2e_pilot{a.session:02d}" if a.pilot else f"e2e{a.session:02d}")
    out.mkdir(parents=True, exist_ok=True)
    rec = {"protocol_version": cfg["protocol_version"], "protocol_sha256": sha, "git_sha": os.environ.get("GITHUB_SHA"),
           "session": a.session, "pilot": a.pilot, "started_wall": time.time(), "steps": [], "incidents": []}

    def save():
        (out / f"session_{a.session:02d}.json").write_text(json.dumps(rec, indent=1, default=str))

    def note(label, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - rec["started_wall"], 1), **kw})
        print(f"[{rec['steps'][-1]['t']:7.1f}s] {label} " + json.dumps(kw, default=str)[:300], flush=True)
        save()

    def stop(reason, **kw):
        note("stopped", reason=reason, **kw)
        rec["stopped"] = reason
        save()
        return 1

    # files the protocol pins by SHA-256 (as testbed/s2_session.py)
    files = {"image_pins_sha256": "testbed/sn_image_pins.txt", "reference_sha256": cfg["reset"]["reference"]}
    for k, want in (cfg.get("testbed") or {}).items():
        if k in files and hashlib.sha256(Path(files[k]).read_bytes()).hexdigest() != want:
            return stop("a file the protocol pins by SHA-256 differs", file=files[k])
    # the gate
    if a.pilot:
        gate = PILOT_GATE
    else:
        gp = Path(ec["gate_file"])
        if not ec.get("gate_sha256") or not gp.exists() or hashlib.sha256(gp.read_bytes()).hexdigest() != ec["gate_sha256"]:
            return stop("the gate file is missing or does not match the protocol's SHA-256")
        gate = json.loads(gp.read_text())
    note("gate", pilot=bool(a.pilot), choice=gate["choice"])
    # the model
    if not a.dry_run:
        info = p2_agent.server_info(a.ollama, ec["model"])
        note("ollama", **info)
        if info.get("model_digest") != ec["model_digest"] or info.get("ollama_version") != ec["ollama_version"]:
            return stop("Ollama version or model digest differs from the protocol")
        t = time.time()                    # load the model once, so the first incident's call does not pay for it
        try:
            p2_agent.call(a.ollama, ec["model"], "Answer briefly.", "Say ok.", None, 512, 900, fresh=False,
                          num_thread=int(ec["num_thread"]))
            note("model_loaded", seconds=round(time.time() - t, 1))
        except Exception as ex:
            return stop("the model could not be loaded", error=repr(ex)[:200])
    # X0, as Study 2
    A.pin_context(cfg, a.dry_run)
    if not a.dry_run:
        golden = A.capture(cfg)
        diff = A.compare_reference(golden, Path(cfg["reset"]["reference"]))
        res = A.reset(cfg, False)
        after = A.check(cfg, golden)
        ok = not diff and res.get("ok") and not after["deploy_diff"] and not after["service_diff"]
        note("X0", deploy_diff_vs_reference=diff, reset_ok=res.get("ok"), passed=bool(ok))
        if not ok:
            return stop("start check failed")
    invalid_run = 0
    for inc in incidents:
        if time.time() - rec["started_wall"] + cfg["timing"]["episode_estimate_s"] > cfg["timing"]["session_budget_s"]:
            return stop("session time budget", next_incident=inc["incident_id"])
        note(f"{inc['incident_id']}_start", run=inc["run"], fault_duration_s=inc["fault_duration_s"])
        r = e2e.run_incident(cfg, inc, gate, a.ollama, int(ec["num_thread"]), a.dry_run)
        r["protocol_sha256"], r["git_sha"], r["pilot"] = sha, rec["git_sha"], bool(a.pilot)
        if not a.dry_run:
            (out / f"{inc['incident_id']}.json").write_text(json.dumps(r, default=str))
        lp = r.get("loop", {})
        brief = {"incident_id": inc["incident_id"], "run": inc["run"], "valid": r.get("valid"),
                 "t_alert": lp.get("t_alert"), "t_proposal": lp.get("t_proposal"), "guard": lp.get("guard"),
                 "gate_wait_s": lp.get("gate_wait_s"), "t_action": lp.get("t_action"),
                 "escalated": lp.get("escalated"), "correct_action": r.get("correct_action")}
        rec["incidents"].append(brief)
        note(f"{inc['incident_id']}_done", **{k: v for k, v in brief.items() if k != "incident_id"})
        invalid_run = 0 if r.get("valid") else invalid_run + 1
        if r.get("stop_session"):
            return stop(f"{inc['incident_id']}: {r.get('invalid_reason')}")
        if invalid_run >= 2:
            return stop("two invalid incidents in a row")
    rec["completed"] = True
    note("session_done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
