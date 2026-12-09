"""T3 Session B on a GitHub runner: cross-run restore check, then the "never Ready" release smoke runs.

Follows the T3 tab of the Phase 2 design doc ("Sessions": B = C1, C2 (+ action run), M1 (+ action run)).
Smoke runs are harness checks only; they are never analysed as outcomes.
The smoke code (orion_pilot/p2_smoke.py), the reset code and protocol_t3.yaml are copies of orion-pilot,
unchanged. This driver only orders the steps and records them.

Step X0 (cross-run restore). Every GitHub session starts on a fresh cluster with new random demo data,
so it must restore a golden state captured in an earlier run. The golden state of Session A run
47894359784 (golden_store/run-47894359784) is copied to golden_t3/ and then:
    X0a  check: Deployments and Service selectors already equal golden (same pinned manifests);
         the databases differ (fresh random data)
    X0b  reset: all seven steps pass; its own step 4 compares both databases with the golden
         fingerprints while writes are stopped, and step 6 checks the golden balance by API
    X0c  check after: Deployments and Service selectors equal golden
No smoke run starts unless X0a-X0c pass.

Smoke runs, in this order: C1 (no action), C2, C2 + action, M1, M1 + action.
Run 47998558775 (8 Dec 2026, T3-draft-1) exposed three harness faults, fixed in T3-draft-2 (see
protocol_t3.yaml): M1 was rejected by the API, a rejected injection still counted as valid, and the
unpinned `rollout undo` restored an earlier run's bad template. A rejected injection now stops the session.
Session pass rule (set before the first run): X0 passes, and every smoke run is valid (its verified
reset passed). The session stops at the first invalid run (T3 stopping rule).
Whether each class is kept is judged afterwards from the records, by the rule in the T3 tab:
at least 3 bad rounds and a run of k = 3 within 60 s of injection in the no-action run
("manifested" in each summary), the action reverts the change, and the reset passes.

Session E (10 Dec 2026, T3-draft-3) uses the same driver and X0 step: --session e1 and --session e2 (see
SESSIONS). Rules, set before the first Session E run:
  - a factor level is kept for a class if its no-action run manifests (same 60 s rule as T3, on the Phase 2
    SLI) and its reset passes; action runs at new levels are not required, because each class's action was
    shown to revert the change at the default point in Sessions B to D;
  - a second-service class (C2T, M1T, S1T) is kept by the full T3 class rule (manifests, action reverts,
    reset passes);
  - a Paper 1 reference class (RPK, RDK) enters if it manifests and its reset passes; its action (rollout
    restart) is Paper 1's and is not required to help, since Paper 1 found it irrelevant or harmful.
Session C uses the same driver and the same X0 step: --session c runs B1, B1 + action, B2R, B2C, B2C + action.
B1 also runs `printenv BALANCES_API_ADDR` in frontend at 30 s (checks_at_30s in protocol_t3.yaml), which
answers whether a Deployment `env` value wins over the shared ConfigMap loaded through `envFrom`.

    python testbed/t3_session_b.py --golden golden_store/run-47894359784              # Session B
    python testbed/t3_session_b.py --golden golden_store/run-47894359784 --session c  # Session C
    python testbed/t3_session_b.py --golden golden_store/run-47894359784 --session d  # Session D (P1, S1)
    python testbed/t3_session_b.py --golden golden_store/run-47894359784 --session e1 # Session E, factor levels
    python testbed/t3_session_b.py --golden golden_store/run-47894359784 --session e2 # Session E, services, Paper 1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion_pilot import p2_reset as R, p2_smoke  # noqa: E402

RUNS = [("C1", False), ("C2", False), ("C2", True), ("M1", False), ("M1", True)]
# Session C (T3 tab, "Sessions"): B1 with an action run; B2 under both strategies, with an action run for
# Recreate (B2R has no action run: under RollingUpdate the code gives no reason to expect a failure).
# Session D: P1 and S1, each with an action run. K1 stays out while its design is open (enabled: false).
# Session E (T3-draft-3, publishability audit items 1 to 4), in two parts that run as parallel jobs:
#   e1 = design-factor levels for each kept class: replicas 2, load 0 users, both (no action), plus B1 under
#        Recreate. The default point (replicas 1, 5 users) was smoke-tested in Sessions B to D.
#   e2 = second service (C2T, M1T, S1T) and Paper 1 reference classes (RPK, RDK), each with an action run.
_KEPT = ["C2", "M1", "B1", "B2C", "S1"]
_LEVELS = [{"replicas": 2}, {"load_users": 0}, {"replicas": 2, "load_users": 0}]
SESSIONS = {"b": RUNS, "c": [("B1", False), ("B1", True), ("B2R", False), ("B2C", False), ("B2C", True)],
            "d": [("P1", False), ("P1", True), ("S1", False), ("S1", True)],
            "e1": [(c, False, d) for c in _KEPT for d in _LEVELS] + [("B1", False, {"strategy": "Recreate"})],
            "e2": [(r, a) for r in ("C2T", "M1T", "S1T", "RPK", "RDK") for a in (False, True)]}


def design_tag(design: dict | None) -> str:
    if not design:
        return ""
    parts = []
    if "strategy" in design:
        parts.append({"Recreate": "rec", "RollingUpdate": "roll"}[design["strategy"]])
    if "replicas" in design:
        parts.append(f"r{design['replicas']}")
    if "load_users" in design:
        parts.append(f"l{design['load_users']}")
    return "@" + "".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_t3.yaml")
    ap.add_argument("--golden", required=True, help="stored golden folder from an earlier run")
    ap.add_argument("--session", default="b", choices=sorted(SESSIONS), help="which T3 session's runs")
    a = ap.parse_args()
    runs = SESSIONS[a.session]
    cfg = yaml.safe_load(Path(a.protocol).read_text())
    out = Path(os.environ.get("OUT", "out")) / f"t3{a.session}"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"protocol_version": cfg["protocol_version"], "session": a.session.upper(), "golden_source": a.golden,
           "started_wall": time.time(),
           "criteria": {}, "steps": [], "runs": []}

    def save():
        (out / f"session_{a.session}.json").write_text(json.dumps(rec, indent=1, default=str))

    def note(label, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - rec["started_wall"], 1), **kw})
        print(f"[{rec['steps'][-1]['t']:7.1f}s] {label} " + json.dumps(kw, default=str)[:300], flush=True)
        save()

    R.pin_context(cfg, False)
    gd = R.golden_dir(cfg)
    if gd.exists():
        raise SystemExit(f"{gd} already exists; Session B must use the stored golden state only")
    shutil.copytree(a.golden, gd)
    golden = json.loads((gd / "golden.json").read_text())
    note("golden_copied", source=a.golden, fingerprints=golden["fingerprints"], balance=golden["balance_api"])

    # X0a
    before = R.check(cfg, golden)
    x0a = not before["deploy_diff"] and not before["service_diff"]
    note("X0a_check_fresh_cluster", db_diff=before["db_diff"], deploy_diff=before["deploy_diff"],
         service_diff=before["service_diff"], passed=x0a)
    # X0b
    res = R.reset(cfg, False)
    (out / "X0_reset.json").write_text(json.dumps(res, indent=1, default=str))
    note("X0b_reset", ok=res.get("ok"), duration_s=res.get("duration_s"),
         failed=[s for s in res["steps"] if not s["ok"]])
    # X0c (databases are judged inside the reset, with writes stopped; see X0b)
    after = R.check(cfg, golden)
    x0c = not after["deploy_diff"] and not after["service_diff"]
    note("X0c_check_after_restore", deploy_diff=after["deploy_diff"], service_diff=after["service_diff"],
         db_diff_with_load_back_on=after["db_diff"], passed=x0c)
    x0 = bool(x0a and res.get("ok") and x0c)
    rec["criteria"]["X0"] = {"X0a": x0a, "X0b": bool(res.get("ok")), "X0c": x0c}
    if not x0:
        note("stopped", reason="cross-run restore failed; no smoke run is started")
        return 1

    for item in runs:
        run_id, with_action = item[0], item[1]
        design = item[2] if len(item) > 2 else None
        label = f"{run_id}{design_tag(design)}{'_action' if with_action else ''}"
        note(f"{label}_start", expected=cfg["runs"][run_id].get("expected_from_code"), design=design)
        r = p2_smoke.run(cfg, run_id, with_action, False, design=design) if design else \
            p2_smoke.run(cfg, run_id, with_action, False)
        (out / f"{label}.json").write_text(json.dumps(r, default=str))
        s = r.get("summary", {})
        rec["runs"].append({"run": label, "valid": r.get("valid"), "summary": s})
        note(f"{label}_done", valid=r.get("valid"), invalid_reason=r.get("invalid_reason"),
             p1_sli=s.get("p1_sli"), p2_sli=s.get("p2_sli"), after_action=s.get("after_action"),
             checks=[{"cmd": e.get("cmd"), "rc": e.get("rc"), "stdout": e.get("stdout")}
                     for e in r.get("events", []) if e.get("event") == "check"],
             reset_s=(r.get("reset") or {}).get("duration_s"))
        if not r.get("valid"):
            note("stopped", reason=f"{label} invalid (T3 stopping rule)")
            rec["passed"] = False
            save()
            return 1

    rec["passed"] = True
    note(f"session_{a.session}_done", passed=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
