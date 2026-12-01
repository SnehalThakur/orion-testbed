"""T3 Session A on a GitHub runner: R1 capture, then R2-R4 verified resets in a row. No fault is injected.

Follows the T3 tab of the Phase 2 design doc. The reset code (orion_pilot/p2_reset.py) and protocol_t3.yaml
are copies of orion-pilot, unchanged. This driver only orders the steps and records them.

Before each reset the testbed is moved away from the golden state, so each reset has real work to do:
    R2  loadgenerator writes only (both databases change)
    R3  writes + a harmless env marker on frontend (new revision -> `kubectl replace` must undo it)
    R4  writes + env marker on balancereader + transactionhistory set to Recreate (strategy restore)
The markers do not break anything; they only make the Deployments differ from golden.

Pass rule for Session A (set before the run):
    P0  probe tools: grep exists in the probe pod and the body check fires on a planted "$---" (positive
        control); fault-free Phase 2 SLI: every target, /home included, answers a clean 200 in >= 95% of
        rounds (200 on /home with the JWT cookie, and no redirect, shows the cookie is accepted)
    P1  R1 capture writes golden.json, two dumps and one file per Deployment
    P2  before each reset, the check shows the intended differences
    P3  each of R2, R3, R4 returns ok (all seven steps pass)
    P4  after each reset, Deployments and Service selectors match golden
    P5  (added 1 Dec 2026, before run 2) every perturbation rollout finishes, so each reset undoes a running
        pod and not a stuck rollout. Run 46640641064 (2 vCPU) failed this: Insufficient cpu for the surge pod
Stops at the first failed reset (T3 stopping rule).

    python testbed/t3_session_a.py --writes-s 180 --probe-rounds 60
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion_pilot import p2_probe, p2_reset as R  # noqa: E402
from orion_pilot.p2_smoke import strategy_patch  # noqa: E402
from orion_pilot.runner import kubectl, obtain_token  # noqa: E402

PERTURB = {
    "R2": {"deployments": [], "cmds": []},
    "R3": {"deployments": ["frontend"],
           "cmds": [["set", "env", "deployment/frontend", "ORION_RESET_TEST=R3"]]},
    "R4": {"deployments": ["balancereader", "transactionhistory"],
           "cmds": [["set", "env", "deployment/balancereader", "ORION_RESET_TEST=R4"],
                    ["patch", "deployment", "transactionhistory", "-p", strategy_patch("Recreate")]]},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_t3.yaml")
    ap.add_argument("--writes-s", type=float, default=180)
    ap.add_argument("--probe-rounds", type=int, default=60)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.protocol).read_text())
    ns = cfg["namespace"]
    out = Path(os.environ.get("OUT", "out")) / "t3a"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"protocol_version": cfg["protocol_version"], "started_wall": time.time(), "writes_s": a.writes_s,
           "criteria": {}, "steps": []}

    def save():
        (out / "session_a.json").write_text(json.dumps(rec, indent=1, default=str))

    def note(label, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - rec["started_wall"], 1), **kw})
        print(f"[{rec['steps'][-1]['t']:7.1f}s] {label} " + json.dumps(kw, default=str)[:300], flush=True)
        save()

    R.pin_context(cfg, False)
    note("context_pinned", context=os.environ.get("ORION_KUBE_CONTEXT"))

    # P0: probe tools, then fault-free Phase 2 SLI (8 P1 targets + /home body check)
    probe_pod = cfg["probe_pod"]
    g = kubectl(["exec", "-n", ns, probe_pod, "--", "sh", "-c",
                 "command -v grep; printf 'x $--- y' > /tmp/orion_ctl; "
                 "grep -qF -e '$---' /tmp/orion_ctl && echo HIT || echo MISS; "
                 "printf 'x ok y' > /tmp/orion_ctl; grep -qF -e '$---' /tmp/orion_ctl && echo HIT || echo MISS"],
                check=False)
    lines = [x.strip() for x in g.stdout.splitlines() if x.strip()]
    tools_ok = len(lines) == 3 and lines[0] != "" and lines[1] == "HIT" and lines[2] == "MISS"
    note("probe_tools", grep_path=lines[0] if lines else None, planted=lines[1:], passed=tools_ok,
         stderr=g.stderr.strip()[-200:])
    tok = obtain_token(cfg, False)
    note("token", code=tok.get("code"), token_bytes=tok.get("token_bytes"))
    names = [t if isinstance(t, str) else t["url"] for t in cfg["sli"]["targets"]]
    samples, t0 = [], time.time()
    for _ in range(a.probe_rounds):
        r0 = time.time()
        ok, codes = p2_probe.probe_round(cfg, False)
        samples.append([round(r0 - t0, 2), ok, codes])
        time.sleep(cfg["sli"]["probe_interval_s"])
    (out / "probe_p2_samples.json").write_text(json.dumps({"targets": names, "samples": samples}))
    bad_per_target = {n: sum(1 for s in samples if s[2][i] != "200") for i, n in enumerate(names)}
    body_hits = sum(1 for s in samples if any("body" in c for c in s[2]))
    n_r = max(1, len(samples))
    p0 = tools_ok and tok.get("code") == "200" and all(v / n_r <= 0.05 for v in bad_per_target.values())
    rec["criteria"]["P0"] = p0
    note("probe_p2", rounds=len(samples), bad_rounds=sum(1 for s in samples if not s[1]),
         body_hits=body_hits, bad_per_target=bad_per_target, passed=p0)

    # R1 capture
    golden = R.capture(cfg, False)
    gd = R.golden_dir(cfg)
    files = sorted(p.name for p in gd.iterdir())
    p1 = (gd / "golden.json").exists() and all((gd / v["file"]).exists() for v in golden["deployments"].values()) \
        and all((gd / v["file"]).exists() for v in golden["dumps"].values())
    rec["criteria"]["P1"] = p1
    note("R1_capture", files=files, fingerprints=golden["fingerprints"], balance_api=golden["balance_api"],
         balance_sql=golden["balance_sql"], passed=p1)
    if not p1:
        return 1

    for run in ("R2", "R3", "R4"):
        pt = PERTURB[run]
        note(f"{run}_writes_start", seconds=a.writes_s)
        time.sleep(a.writes_s)
        for cmd in pt["cmds"]:
            r = kubectl([*cmd, "-n", ns], check=False)
            note(f"{run}_perturb", cmd=" ".join(cmd), rc=r.returncode, stderr=r.stderr.strip()[-200:])
        rolled = []
        for d in pt["deployments"]:
            ok = R.rollout_ok(cfg, d)
            rolled.append(ok)
            note(f"{run}_perturb_rollout", name=d, ok=ok)
        p5 = all(rolled)
        before = R.check(cfg, golden)
        intended = sorted(pt["deployments"])
        p2 = all(d in before["deploy_diff"] for d in intended)
        note(f"{run}_check_before", db_diff=before["db_diff"], deploy_diff=before["deploy_diff"],
             service_diff=before["service_diff"], intended=intended, passed=p2)
        res = R.reset(cfg, False)
        (out / f"{run}_reset.json").write_text(json.dumps(res, indent=1, default=str))
        note(f"{run}_reset", ok=res.get("ok"), duration_s=res.get("duration_s"),
             failed=[s for s in res["steps"] if not s["ok"]])
        after = R.check(cfg, golden)
        p4 = not after["deploy_diff"] and not after["service_diff"]
        note(f"{run}_check_after", deploy_diff=after["deploy_diff"], service_diff=after["service_diff"],
             db_diff_with_load_back_on=after["db_diff"], passed=p4)
        rec["criteria"][run] = {"P2": p2, "P3": bool(res.get("ok")), "P4": p4, "P5": p5}
        save()
        if not res.get("ok"):
            note("stopped", reason=f"{run} reset failed (T3 stopping rule)")
            return 1

    rec["passed"] = bool(rec["criteria"]["P0"] and rec["criteria"]["P1"] and all(
        all(rec["criteria"][r].values()) for r in ("R2", "R3", "R4")))
    note("session_a_done", passed=rec["passed"])
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
