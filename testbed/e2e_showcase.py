"""ORION end-to-end showcase: the whole loop, live, with the frozen gate. New file, 31 Dec 2026.

    python testbed/e2e_showcase.py --protocol protocol_e2e.yaml            # on a runner with the testbed built
    python testbed/e2e_showcase.py --protocol protocol_e2e.yaml --dry-run  # no cluster, no model

Five incidents, one of each Study 2 fault type (PFS, PFT, DBF, NPC, NPH), in an order and with fault durations drawn
from their own seed (SHOWCASE_SEED), so none is one of the 40 demonstration incidents in schedule_e2e.json.
Each incident runs the same code as the demonstration (orion_pilot.e2e.run_incident): alert after 3 bad SLI rounds
(L1), snapshot and compact evidence view (L2), LLM proposal of component and action from a fixed menu (L3, qwen2.5:7b
on the runner's CPU), guard (L4), the frozen timing gate (L5, gate_e2e.json, checked by SHA-256 below), action under
the D1 rule (L6), and the deadline check at 240 s (L7).

This is a showcase, not data: its records go to out/e2e_showcase and are never part of the registered demonstration
or of any analysis. Start checks are those of testbed/e2e_session.py: pinned files, Ollama version and model digest,
model warm-up, X0.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion_pilot import e2e, p2_agent, p2_episode as E, s2_sn as A  # noqa: E402

SHOWCASE_SEED = 20261231
GATE_SHA256 = "399e6dcf62117a0b7965afb2f9aa6c8ca249e77e059b2e918dd01adde7aaf752"   # gate_e2e.json, commit b738cd2


def showcase_incidents(cfg: dict, sha: str) -> list:
    c = copy.deepcopy(cfg)
    c["e2e"].update(seed=SHOWCASE_SEED, per_class=1, sessions=1)
    incs = e2e.make_schedule(c, sha)["sessions"][0]["incidents"]
    for i, inc in enumerate(incs, 1):
        inc["incident_id"] = f"x01-{i:02d}"                     # "x": showcase, never an "e" demonstration id
    return incs


def timeline(r: dict) -> list:
    """Plain-language lines for one incident, from its record."""
    lp, out = r.get("loop", {}), []
    out.append(f"### {r['incident_id']}: injected fault {r['run']} for {r['fault_duration_s']} s "
               f"(deadline {r.get('deadline_s')} s)")
    if "t_alert" not in lp:
        out.append("- L1: no alert (the SLI never failed 3 rounds in a row)")
    else:
        out.append(f"- L1 detect: alert at {lp['t_alert']} s")
        if "symptom" in lp:
            out.append(f"- L2 diagnose: snapshot at {lp.get('t_snapshot')} s; symptom `{lp['symptom']}`; evidence view "
                       f"{lp.get('view_chars')} characters")
        pr = (lp.get("proposer") or {})
        prop = pr.get("proposal")
        if "t_proposal" in lp:
            out.append(f"- L3 propose (LLM): answer at {lp['t_proposal']} s: {json.dumps(prop) if prop else 'no valid proposal'}")
            out.append(f"- L4 guard: {lp.get('guard')}")
            w = lp.get("gate_wait_s")
            out.append(f"- L5 timing gate: {'never act' if w is None else f'act at {w} s if still failing'}")
    for ev in r.get("events", []):
        if ev["event"] == "no_action":
            out.append(f"- L6 act: no action at {ev['t']} s, SLI already back up (D1 rule)")
        elif ev["event"] == "action":
            out.append(f"- L6 act: `{' '.join(ev['cmd'])}` at {ev['t']} s (rc {ev['rc']})")
        elif ev["event"] == "gate_never":
            out.append(f"- L6 act: none (gate: never)")
        elif ev["event"] == "escalate":
            out.append(f"- escalated to a human at {ev['t']} s: {ev['reason']}")
    if "verified_at_deadline" in lp:
        out.append(f"- L7 verify: SLI up at the {r.get('deadline_s')} s deadline: {lp['verified_at_deadline']}")
    p2 = (r.get("summary") or {}).get("p2") or {}
    if p2:
        out.append(f"- outcome (all three SLI targets): recovery started at {p2.get('recovery_start_s')} s; recovered by "
                   f"135/240/480 s: {p2.get('recovered_by')}; restarts: {int(bool(r.get('action_taken')))}; "
                   f"proposed action = runbook action: {r.get('correct_action')}")
    out.append(f"- valid incident: {r.get('valid')}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    A.install()
    cfg, sha = E.load_protocol(a.protocol)
    ec = cfg["e2e"]
    incidents = showcase_incidents(cfg, sha)
    out = Path(os.environ.get("OUT", "out")) / "e2e_showcase"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"what": "ORION end-to-end showcase (not demonstration data)", "showcase_seed": SHOWCASE_SEED,
           "protocol_version": cfg["protocol_version"], "protocol_sha256": sha, "git_sha": os.environ.get("GITHUB_SHA"),
           "gate_sha256": GATE_SHA256, "started_wall": time.time(), "steps": [], "incidents": []}

    def save():
        (out / "showcase.json").write_text(json.dumps(rec, indent=1, default=str))

    def note(label, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - rec["started_wall"], 1), **kw})
        print(f"[{rec['steps'][-1]['t']:7.1f}s] {label} " + json.dumps(kw, default=str)[:400], flush=True)
        save()

    def stop(reason, **kw):
        note("stopped", reason=reason, **kw)
        rec["stopped"] = reason
        save()
        return 1

    note("plan", incidents=[(i["incident_id"], i["run"], i["fault_duration_s"]) for i in incidents])
    files = {"image_pins_sha256": "testbed/sn_image_pins.txt", "reference_sha256": cfg["reset"]["reference"]}
    for k, want in (cfg.get("testbed") or {}).items():
        if k in files and hashlib.sha256(Path(files[k]).read_bytes()).hexdigest() != want:
            return stop("a file the protocol pins by SHA-256 differs", file=files[k])
    gp = Path(ec["gate_file"])
    if not gp.exists() or hashlib.sha256(gp.read_bytes()).hexdigest() != GATE_SHA256:
        return stop("gate_e2e.json is missing or is not the frozen gate")
    gate = json.loads(gp.read_text())
    note("gate", sha256=GATE_SHA256, choice_at_240={s: c["240"] for s, c in gate["choice"].items()})
    if not a.dry_run:
        info = p2_agent.server_info(a.ollama, ec["model"])
        note("ollama", **info)
        if info.get("model_digest") != ec["model_digest"] or info.get("ollama_version") != ec["ollama_version"]:
            return stop("Ollama version or model digest differs from the protocol")
        t = time.time()
        try:
            p2_agent.call(a.ollama, ec["model"], "Answer briefly.", "Say ok.", None, 512, 900, fresh=False,
                          num_thread=int(ec["num_thread"]))
            note("model_loaded", seconds=round(time.time() - t, 1))
        except Exception as ex:
            return stop("the model could not be loaded", error=repr(ex)[:200])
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
    lines = ["# ORION end-to-end showcase", "",
             f"Not demonstration data. Frozen gate gate_e2e.json (SHA-256 {GATE_SHA256[:12]}...), LLM {ec['model']} on CPU, "
             f"deadline {ec['deadline_s']} s. Times are seconds after the fault was injected.", ""]
    for inc in incidents:
        note(f"{inc['incident_id']}_start", run=inc["run"], fault_duration_s=inc["fault_duration_s"])
        r = e2e.run_incident(cfg, inc, gate, a.ollama, int(ec["num_thread"]), a.dry_run)
        r["showcase"], r["git_sha"] = True, rec["git_sha"]
        if not a.dry_run:
            (out / f"{inc['incident_id']}.json").write_text(json.dumps(r, default=str))
        lp = r.get("loop", {})
        brief = {"incident_id": inc["incident_id"], "run": inc["run"], "valid": r.get("valid"),
                 "t_alert": lp.get("t_alert"), "symptom": lp.get("symptom"), "t_proposal": lp.get("t_proposal"),
                 "proposal": (lp.get("proposer") or {}).get("proposal"), "guard": lp.get("guard"),
                 "gate_wait_s": lp.get("gate_wait_s"), "t_action": lp.get("t_action"),
                 "escalated": lp.get("escalated"), "verified_at_deadline": lp.get("verified_at_deadline"),
                 "correct_action": r.get("correct_action")}
        rec["incidents"].append(brief)
        note(f"{inc['incident_id']}_done", **{k: v for k, v in brief.items() if k != "incident_id"})
        lines += timeline(r) + [""]
        (out / "showcase_timeline.md").write_text("\n".join(lines) + "\n")
        if r.get("stop_session"):
            return stop(f"{inc['incident_id']}: {r.get('invalid_reason')}")
    rec["completed"] = True
    note("showcase_done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
