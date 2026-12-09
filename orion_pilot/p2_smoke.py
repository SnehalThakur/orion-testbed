"""Phase 2 smoke runs (T3 draft, 22 Nov 2026; T3-draft-2 amendments 8 Dec 2026; T3-draft-3 additions
10 Dec 2026: design points and Chaos Mesh classes). Harness checks only;
never analysed as outcomes.

One run = verified state -> design point (rollout strategy) -> token -> clean baseline ->
inject -> observe (action at t_action only in an action run) -> verified reset.
Each record keeps every target's code per round, so the Paper 1 SLI (first 8 targets) and
the Phase 2 SLI (all targets) can both be read from it.

    python -m orion_pilot.p2_smoke --protocol protocol_t3.yaml --run C2 --dry-run
    python -m orion_pilot.p2_smoke --protocol protocol_t3.yaml --run C2
    python -m orion_pilot.p2_smoke --protocol protocol_t3.yaml --run C2 --with-action

Not yet run on the cluster. Run only after the T2 stage that covers the session length.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from . import p2_probe, p2_reset
from .runner import kubectl, obtain_token


def manifest_summary(samples: list, window_s: float, k: int, min_bad: int, subset: int | None,
                     expected: list) -> dict:
    """Bad rounds and the longest bad run inside [0, window_s] after injection.
    manifested = at least `min_bad` bad rounds AND a run of at least k consecutive bad rounds."""
    oks = [p2_probe.round_ok(codes, expected, subset) for t, _, codes in samples if t <= window_s]
    best = cur = 0
    for ok in oks:
        cur = 0 if ok else cur + 1
        best = max(best, cur)
    bad = oks.count(False)
    return {"rounds": len(oks), "bad_rounds": bad, "longest_bad_run": best,
            "manifested": bad >= min_bad and best >= k}


def failing_targets(samples: list, targets: list, expected: list) -> dict:
    names = [t if isinstance(t, str) else t["url"] for t in targets]
    out = {n: 0 for n in names}
    for _, _, codes in samples:
        for n, c in zip(names, codes):
            if not (c.isdigit() and int(c) in expected):
                out[n] += 1
    return out


def undo_to_revision(action: list, rev: str | None) -> list:
    """T3-draft-2: `rollout undo` without --to-revision goes back one step in the revision history.
    After resets that history holds earlier runs' bad templates (Session B run 47998558775: the M1
    action restored C2's crashing release). Pin the undo to the revision recorded before injection."""
    if rev and len(action) >= 2 and action[0] == "rollout" and action[1] == "undo" \
            and not any(a.startswith("--to-revision") for a in action):
        return [*action, f"--to-revision={rev}"]
    return list(action)


def stable_recovery(samples: list, t_action: float, expected: list, subset: int | None) -> dict:
    """After the action: bad rounds, and the first round from which every later round is ok."""
    after = [(t, p2_probe.round_ok(codes, expected, subset)) for t, _, codes in samples if t >= t_action]
    rec = None
    for i, (t, _) in enumerate(after):
        if all(ok for _, ok in after[i:]):
            rec = t
            break
    return {"t_action": t_action, "rounds_after_action": len(after),
            "bad_rounds_after_action": sum(1 for _, ok in after if not ok), "stable_from_t": rec}


def target_revision(cfg: dict, name: str) -> str | None:
    r = kubectl(["get", "deployment", name, "-n", cfg["namespace"], "-o",
                 "jsonpath={.metadata.annotations.deployment\\.kubernetes\\.io/revision}"], check=False)
    return r.stdout.strip() or None if r.returncode == 0 else None


def design_commands(cfg: dict, spec: dict, design: dict | None) -> list:
    """T3-draft-3: kubectl steps that set a design point before the clean baseline, and what to wait for.
    Keys: strategy (override of the run's own), replicas (of the target Deployment), load_users (0 stops
    the load generator; any other value sets its USERS). The verified reset restores all of them."""
    ns, lg = cfg["namespace"], cfg["reset"]["loadgenerator"]
    steps = []
    if not design:
        return steps
    if design.get("strategy"):
        steps.append((["patch", "deployment", spec["target"], "-n", ns, "--type=merge", "-p",
                       strategy_patch(design["strategy"])], None))
    if design.get("replicas") is not None:
        steps.append((["scale", f"deployment/{spec['target']}", f"--replicas={int(design['replicas'])}", "-n", ns],
                      ("rollout", spec["target"])))
    if design.get("load_users") is not None:
        u = int(design["load_users"])
        if u == 0:
            steps.append((["scale", f"deployment/{lg}", "--replicas=0", "-n", ns], ("gone", lg)))
        else:
            steps.append((["set", "env", f"deployment/{lg}", f"USERS={u}", "-n", ns], ("rollout", lg)))
    return steps


def strategy_patch(kind: str) -> str:
    if kind == "Recreate":
        return json.dumps({"spec": {"strategy": {"type": "Recreate", "rollingUpdate": None}}})
    if kind == "RollingUpdate":
        return json.dumps({"spec": {"strategy": {"type": "RollingUpdate"}}})
    raise ValueError(kind)


def deploy_state(cfg: dict, name: str) -> dict:
    """Observation only: rollout counters and pod states of the target Deployment."""
    ns = cfg["namespace"]
    r = kubectl(["get", "deployment", name, "-n", ns, "-o", "json"], check=False)
    st = json.loads(r.stdout).get("status", {}) if r.returncode == 0 else {"error": r.stderr[-200:]}
    p = kubectl(["get", "pods", "-n", ns, "-l", f"app={name}", "-o", "json"], check=False)
    pods = []
    if p.returncode == 0:
        for it in json.loads(p.stdout).get("items", []):
            cs = (it.get("status", {}).get("containerStatuses") or [{}])[0]
            pods.append({"name": it["metadata"]["name"], "ready": cs.get("ready"),
                         "restarts": cs.get("restartCount"), "state": cs.get("state"),
                         "last": cs.get("lastState")})
    keys = ("replicas", "updatedReplicas", "readyReplicas", "availableReplicas", "unavailableReplicas")
    return {"status": {k: st.get(k) for k in keys}, "pods": pods}


def run(cfg: dict, run_id: str, with_action: bool, dry: bool, design: dict | None = None) -> dict:
    spec = cfg["runs"][run_id]
    ns, tm = cfg["namespace"], cfg["timing"]
    golden = {} if dry else json.loads((p2_reset.golden_dir(cfg) / "golden.json").read_text())
    rec = {"run": run_id, "protocol_version": cfg["protocol_version"], "with_action": with_action,
           "design": design or {}, "spec": spec, "events": [], "samples": [], "observations": []}

    def event(name, **kw):
        rec["events"].append({"wall": time.time(), "event": name, **kw})

    # 0. start from the golden state
    st = {"db_diff": [], "deploy_diff": [], "service_diff": []} if dry else p2_reset.check(cfg, golden)
    if st["db_diff"] or st["deploy_diff"] or st["service_diff"]:
        event("not_golden_resetting", **{k: st[k] for k in ("db_diff", "deploy_diff", "service_diff")})
        rr = p2_reset.reset(cfg, dry)
        event("pre_reset", ok=rr["ok"], steps=rr["steps"])
        if not rr["ok"]:
            rec["valid"] = False
            return rec
    # 1. design point (strategy is not part of the fault; reset restores it)
    if spec.get("strategy"):
        r = kubectl(["patch", "deployment", spec["target"], "-n", ns, "--type=merge", "-p",
                     strategy_patch(spec["strategy"])], check=False, dry=dry)
        event("strategy", kind=spec["strategy"], rc=r.returncode, stderr=r.stderr[-200:])
    # 1b. other design settings (T3-draft-3); a failed step makes the run invalid
    for cmd, wait in design_commands(cfg, spec, design):
        r = kubectl(cmd, check=False, dry=dry)
        ok_wait = True
        if not dry and r.returncode == 0 and wait:
            ok_wait = p2_reset.rollout_ok(cfg, wait[1]) if wait[0] == "rollout" else \
                p2_reset.wait_no_pods(cfg, f"app={wait[1]}")
        event("design", cmd=cmd, rc=r.returncode, waited=wait, wait_ok=ok_wait, stderr=r.stderr[-200:])
        if r.returncode != 0 or not ok_wait:
            rec["valid"] = False
            rec["invalid_reason"] = "design_failed"
            rec["reset"] = p2_reset.reset(cfg, dry)
            return rec
    # 2. token and clean baseline (same rule as runner.run_episode)
    tok = obtain_token(cfg, dry)
    event("token", **tok)
    k = tm["debounce_k"]
    clean_since, bad_run, deadline = time.time(), 0, time.time() + 300
    while not dry and time.time() - clean_since < tm["baseline_s"]:
        if time.time() > deadline:
            event("preflight_failed", reason="no clean baseline within 300 s")
            rec["valid"] = False
            p2_reset.reset(cfg, dry)
            return rec
        ok, codes = p2_probe.probe_round(cfg, dry)
        bad_run = 0 if ok else bad_run + 1
        if bad_run >= k:
            clean_since, bad_run = time.time(), 0
            event("preflight_reset", codes=codes)
        time.sleep(cfg["sli"]["probe_interval_s"])
    # 3. inject (T3-draft-2: record the revision first; a rejected injection makes the run invalid)
    chaos = spec.get("chaos_manifest")
    inject = ["apply", "-f", "-", "-n", ns] if chaos else spec["inject"]
    pre_rev = None if dry or chaos or inject[:2] == ["patch", "service"] else target_revision(cfg, spec["target"])
    event("pre_inject_revision", revision=pre_rev)
    t0 = time.time()
    r = kubectl(inject, stdin=chaos, check=False, dry=dry) if chaos else kubectl(inject, check=False, dry=dry)
    event("inject", rc=r.returncode, stdout=r.stdout[-300:], stderr=r.stderr[-300:])
    if r.returncode != 0:
        rec["valid"] = False
        rec["invalid_reason"] = "inject_failed"
        rec["reset"] = p2_reset.reset(cfg, dry)
        return rec
    # 4. observe
    horizon = tm["action_run_s"] if with_action else tm["manifest_run_s"]
    obs_at = list(tm["observe_at_s"])
    checks = list(spec.get("checks_at_30s", []))
    acted = False
    while True:
        t = time.time() - t0
        if t >= horizon or dry:
            break
        if obs_at and t >= obs_at[0]:
            obs_at.pop(0)
            rec["observations"].append({"t": round(t, 1), **deploy_state(cfg, spec["target"])})
        if checks and t >= 30:
            for c in checks:
                rc_ = kubectl(c, check=False)
                event("check", cmd=c, rc=rc_.returncode, stdout=rc_.stdout.strip()[-300:])
            checks = []
        if with_action and not acted and t >= tm["t_action_s"]:
            acted = True
            act = undo_to_revision(spec["action"], pre_rev)
            ra = kubectl(act, check=False)
            event("action", t=round(t, 2), cmd=act, rc=ra.returncode, stdout=ra.stdout[-300:], stderr=ra.stderr[-300:])
        ok, codes = p2_probe.probe_round(cfg, dry)
        rec["samples"].append([round(time.time() - t0, 2), ok, codes])
        time.sleep(cfg["sli"]["probe_interval_s"])
    # 4b. remove a Chaos Mesh object before the reset (T3-draft-3; Paper 1 cleanup command)
    if spec.get("cleanup"):
        rc_ = kubectl(spec["cleanup"], check=False, dry=dry)
        event("cleanup", rc=rc_.returncode, stderr=rc_.stderr[-200:])
    # 5. verified reset (restores template, strategy, replicas, load, selectors and both databases)
    rr = p2_reset.reset(cfg, dry)
    rec["reset"] = rr
    rec["valid"] = bool(rr["ok"])
    exp = cfg["sli"]["expected_codes"]
    n_p1 = cfg["sli"]["p1_targets"]
    w, mb = tm["manifest_window_s"], tm["min_bad_rounds"]
    rec["summary"] = {
        "p1_sli": manifest_summary(rec["samples"], w, k, mb, n_p1, exp),
        "p2_sli": manifest_summary(rec["samples"], w, k, mb, None, exp),
        "failing_rounds_per_target": failing_targets(rec["samples"], cfg["sli"]["targets"], exp),
    }
    acts = [e for e in rec["events"] if e["event"] == "action"]
    if acts:
        ta = acts[0]["t"]
        rec["summary"]["after_action"] = {"p1_sli": stable_recovery(rec["samples"], ta, exp, n_p1),
                                          "p2_sli": stable_recovery(rec["samples"], ta, exp, None)}
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_t3.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--with-action", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.protocol).read_text())
    if not cfg["runs"][a.run].get("enabled", True):
        raise SystemExit(f"run {a.run} is disabled in the protocol (see its note)")
    p2_reset.pin_context(cfg, a.dry_run)
    rec = run(cfg, a.run, a.with_action, a.dry_run)
    if not a.dry_run:
        out = Path(cfg.get("out_dir", "runs_t3"))
        out.mkdir(parents=True, exist_ok=True)
        f = out / f"{a.run}{'_action' if a.with_action else ''}_{int(time.time())}.json"
        f.write_text(json.dumps(rec))
        print("saved", f)
    print(json.dumps({"run": a.run, "valid": rec.get("valid"), **rec.get("summary", {})}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
