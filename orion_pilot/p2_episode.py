"""Phase 2 pilot (T4) episodes and schedule. DRAFT, 10 Dec 2026. Not yet run on a cluster.

One pilot episode = verified start state -> design point -> token -> 30 s clean baseline -> change at t = 0
-> at t_action: decision-time features (both arms), then the assigned action unless the SLI is up (D1)
-> observe to t_max -> chaos cleanup -> verified reset. Rules and decisions D1 to D5: protocol_t4.yaml.

Reuses the T3 harness unchanged (p2_smoke helpers, p2_probe, p2_reset, runner.kubectl) and Paper 1's
outcome definition (outcome.py). Pilot episodes set design values for T5 only; never analysed as evidence.

    python -m orion_pilot.p2_episode --protocol protocol_t4.yaml --write-schedule schedule_t4.json
    python -m orion_pilot.p2_episode --protocol protocol_t4.yaml --check-schedule schedule_t4.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import p2_probe, p2_reset, p2_snapshot
from .outcome import OutcomeSpec, debounce, recovery_start
from .p2_smoke import (design_commands, failing_targets, manifest_summary, strategy_patch, target_revision,
                       undo_to_revision)
from .runner import kubectl, obtain_token


# ---------------------------------------------------------------- schedule (pure)

def cell_label(run: str, design: dict | None) -> str:
    """Same tags as testbed/t3_session_b.design_tag: C2@r2l0, B1@rec, C2 for the default point."""
    if not design:
        return run
    parts = []
    if "strategy" in design:
        parts.append({"Recreate": "rec", "RollingUpdate": "roll"}[design["strategy"]])
    if "replicas" in design:
        parts.append(f"r{design['replicas']}")
    if "load_users" in design:
        parts.append(f"l{design['load_users']}")
    return run + "@" + "".join(parts)


def cell_list(cfg: dict) -> list:
    d = cfg["design"]
    cells = [{"run": r, "design": {}, "reps": int(d["reps_per_arm_default"]), "point": "default"}
             for r in d["default_instances"]]
    cells += [{"run": p["run"], "design": dict(p["design"]), "reps": int(d["reps_per_arm_other"]), "point": "other"}
              for p in d["other_points"]]
    for c in cells:
        c["cell"] = cell_label(c["run"], c["design"])
    return cells


def make_schedule(cfg: dict, protocol_sha256: str) -> dict:
    """D3. A replicate = both arms of one cell, run in the same session (a complete block).
    Cells are shuffled with the seed, then their replicates are dealt round-robin over the sessions,
    so the replicates of a cell fall in different sessions and, with waves = session mod `waves`,
    in different waves. Episode order within a session is shuffled with the same seed.
    D4: sentinels open and close every session; their order alternates by session."""
    d = cfg["design"]
    if "action_times_s" in d:
        return make_schedule_timed(cfg, protocol_sha256)
    rng = random.Random(int(d["seed"]))
    cells = cell_list(cfg)
    rng.shuffle(cells)
    n_s, n_w = int(d["sessions"]), int(d["waves"])
    pairs = [(c, rep) for c in cells for rep in range(1, c["reps"] + 1)]
    if max(c["reps"] for c in cells) > n_s:
        raise ValueError("more replicates of a cell than sessions")
    slots = [[] for _ in range(n_s)]
    for i, p in enumerate(pairs):
        slots[i % n_s].append(p)
    sessions = []
    for si, plist in enumerate(slots):
        study = [{"role": "study", "run": c["run"], "design": c["design"], "cell": c["cell"], "point": c["point"],
                  "rep": rep, "arm": arm} for c, rep in plist for arm in d["arms"]]
        rng.shuffle(study)
        sen = list(d["sentinels"]) if si % 2 == 0 else list(reversed(d["sentinels"]))
        first = {"role": "sentinel", "run": sen[0]["run"], "design": {}, "cell": sen[0]["run"], "point": "sentinel",
                 "rep": 0, "arm": sen[0]["arm"], "position": "start"}
        last = {"role": "sentinel", "run": sen[1]["run"], "design": {}, "cell": sen[1]["run"], "point": "sentinel",
                "rep": 0, "arm": sen[1]["arm"], "position": "end"}
        eps = [first, *study, last]
        if d.get("fault_duration_s"):          # T4b: fixed fault duration for transient classes
            for e in eps:
                if "__DURATION__" in (cfg["runs"][e["run"]].get("chaos_manifest") or ""):
                    e["fault_duration_s"] = int(d["fault_duration_s"])
        for j, e in enumerate(eps, start=1):
            e["episode_id"] = f"s{si + 1:02d}-{j:02d}"
            e["session"] = si + 1
            e["index"] = j
        sessions.append({"session": si + 1, "wave": si % n_w + 1, "episodes": eps})
    return {"protocol_version": cfg["protocol_version"], "protocol_sha256": protocol_sha256,
            "seed": int(d["seed"]), "sessions": sessions}


def make_schedule_timed(cfg: dict, protocol_sha256: str) -> dict:
    """Main study: the arm is an action time (None = never). Every (class, time, replicate) unit is a single
    episode. Units are shuffled with the seed, each gets its fault duration (uniform whole seconds, drawn
    in shuffled order), and they are dealt round-robin over the sessions; order within a session is shuffled
    with the same seed. Waves are contiguous blocks of sessions. Sentinels as in D4."""
    d = cfg["design"]
    rng = random.Random(int(d["seed"]))
    n_s, n_w = int(d["sessions"]), int(d["waves"])
    lo, hi = int(d["fault_duration_s"]["low"]), int(d["fault_duration_s"]["high"])
    units = [(c, at, rep) for c in d["classes"] for at in d["action_times_s"]
             for rep in range(1, int(d["reps_per_class_and_time"]) + 1)]
    rng.shuffle(units)
    durations = [rng.randint(lo, hi) for _ in units]
    slots = [[] for _ in range(n_s)]
    for i, (u, dur) in enumerate(zip(units, durations)):
        slots[i % n_s].append((u, dur))
    sessions = []
    for si, plist in enumerate(slots):
        study = [{"role": "study", "run": c, "design": {}, "cell": c, "point": "default", "rep": rep,
                  "arm": "never" if at is None else f"at{at}", "action_at_s": at, "fault_duration_s": dur}
                 for (c, at, rep), dur in plist]
        rng.shuffle(study)
        sen = list(d["sentinels"]) if si % 2 == 0 else list(reversed(d["sentinels"]))
        first = {"role": "sentinel", "run": sen[0]["run"], "design": {}, "cell": sen[0]["run"], "point": "sentinel",
                 "rep": 0, "arm": sen[0]["arm"], "position": "start"}
        last = {"role": "sentinel", "run": sen[1]["run"], "design": {}, "cell": sen[1]["run"], "point": "sentinel",
                "rep": 0, "arm": sen[1]["arm"], "position": "end"}
        eps = [first, *study, last]
        for j, e in enumerate(eps, start=1):
            e["episode_id"] = f"s{si + 1:02d}-{j:02d}"
            e["session"] = si + 1
            e["index"] = j
        sessions.append({"session": si + 1, "wave": si * n_w // n_s + 1, "episodes": eps})
    return {"protocol_version": cfg["protocol_version"], "protocol_sha256": protocol_sha256,
            "seed": int(d["seed"]), "sessions": sessions}


def load_protocol(path: str | Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()


def check_schedule(cfg: dict, sha: str, stored: dict) -> list:
    """The committed schedule must equal the one the protocol and its seed produce."""
    problems = []
    if stored.get("protocol_sha256") != sha:
        problems.append(f"schedule was made from protocol sha {str(stored.get('protocol_sha256'))[:12]}, now {sha[:12]}")
    if make_schedule(cfg, sha)["sessions"] != stored.get("sessions"):
        problems.append("schedule differs from the one the protocol's seed produces")
    return problems


# ---------------------------------------------------------------- decision rule and outcomes (pure)

def sli_up(samples: list, rounds: int, expected: list, subset: int | None = None) -> bool:
    """D1: the last `rounds` probe rounds are all ok. Fewer rounds than that counts as not up."""
    last = samples[-rounds:] if rounds > 0 else []
    return len(last) == rounds and all(p2_probe.round_ok(codes, expected, subset) for _, _, codes in last)


def outcome_spec(cfg: dict) -> OutcomeSpec:
    tm = cfg["timing"]
    return OutcomeSpec(t_action=tm["t_action_s"], t_max=tm["t_max_s"], window_w=tm["window_w_s"],
                       manifest_window_s=tm["manifest_window_s"], min_bad_rounds=tm["min_bad_rounds"],
                       max_gap_s=tm["max_gap_s"])


def summarise(cfg: dict, samples: list) -> dict:
    """Outcomes for both SLIs from the stored rounds, computed the same way in both arms."""
    tm, sl = cfg["timing"], cfg["sli"]
    k, exp, spec = tm["debounce_k"], sl["expected_codes"], outcome_spec(cfg)
    out = {}
    for name, subset in (("p2", None), ("p1", sl["p1_targets"])):
        raw = sorted((float(t), p2_probe.round_ok(codes, exp, subset)) for t, _, codes in samples)
        deb = debounce(raw, k)
        rs = recovery_start(deb, spec)
        out[name] = {
            "manifest": manifest_summary(samples, tm["manifest_window_s"], k, tm["min_bad_rounds"], subset, exp),
            "first_bad_debounced_s": next((t for t, ok in deb if not ok), None),
            "recovery_start_s": rs,
            "recovered_by": {str(h): rs is not None and rs <= h for h in tm["horizons_s"]},
            "max_gap_s": max((b - a for (a, _), (b, _) in zip(raw, raw[1:])), default=None),
        }
    out["failing_rounds_per_target"] = failing_targets(samples, sl["targets"], exp)
    return out


# ---------------------------------------------------------------- cluster reads at the decision time

def _json(args: list) -> dict | None:
    r = kubectl(args, check=False, timeout=15)
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return None


def _iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def workload_snapshot(cfg: dict, name: str) -> dict:
    """Target workload (Deployment, else StatefulSet) and its pods. Raw values; nothing derived."""
    ns = cfg["namespace"]
    kind, obj = "deployment", _json(["get", "deployment", name, "-n", ns, "-o", "json"])
    if obj is None:
        kind, obj = "statefulset", _json(["get", "statefulset", name, "-n", ns, "-o", "json"])
    snap: dict = {"kind": kind if obj else None}
    if obj:
        sp, st = obj.get("spec", {}), obj.get("status", {})
        snap.update({
            "strategy": (sp.get("strategy") or sp.get("updateStrategy") or {}).get("type"),
            "spec_replicas": sp.get("replicas"),
            "revision": obj.get("metadata", {}).get("annotations", {}).get("deployment.kubernetes.io/revision"),
            "status": {k: st.get(k) for k in ("replicas", "updatedReplicas", "readyReplicas",
                                               "availableReplicas", "unavailableReplicas")},
            "conditions": [{k: c.get(k) for k in ("type", "status", "reason", "lastUpdateTime", "lastTransitionTime")}
                           for c in st.get("conditions", [])],
        })
    pods = _json(["get", "pods", "-n", ns, "-l", f"app={name}", "-o", "json"]) or {}
    snap["pods"] = []
    for it in pods.get("items", []):
        cs = (it.get("status", {}).get("containerStatuses") or [{}])[0]
        st, last = cs.get("state") or {}, cs.get("lastState") or {}
        snap["pods"].append({
            "name": it["metadata"]["name"], "phase": it.get("status", {}).get("phase"),
            "created": it["metadata"].get("creationTimestamp"), "ready": cs.get("ready"),
            "restarts": cs.get("restartCount"),
            "waiting_reason": (st.get("waiting") or {}).get("reason"),
            "last_terminated_reason": (last.get("terminated") or {}).get("reason"),
            "last_exit_code": (last.get("terminated") or {}).get("exitCode")})
    return snap


def service_snapshot(cfg: dict, name: str) -> dict:
    ns = cfg["namespace"]
    svc = _json(["get", "service", name, "-n", ns, "-o", "json"])
    sl = _json(["get", "endpointslices", "-n", ns, "-l", f"kubernetes.io/service-name={name}", "-o", "json"]) or {}
    ready = total = 0
    for it in sl.get("items", []):
        for ep in it.get("endpoints") or []:
            total += 1
            ready += 1 if (ep.get("conditions") or {}).get("ready") else 0
    return {"selector": (svc or {}).get("spec", {}).get("selector"), "endpoints": total, "endpoints_ready": ready}


def warning_events(cfg: dict, since_wall: float) -> list:
    ev = _json(["get", "events", "-n", cfg["namespace"], "--field-selector", "type=Warning", "-o", "json"]) or {}
    out = []
    for it in ev.get("items", []):
        ts = _iso(it.get("lastTimestamp")) or _iso(it.get("eventTime")) or _iso(it.get("metadata", {}).get("creationTimestamp"))
        if ts is not None and ts >= since_wall - 1:   # event times have 1 s resolution
            io = it.get("involvedObject", {})
            out.append({"reason": it.get("reason"), "kind": io.get("kind"), "name": io.get("name"),
                        "count": it.get("count"), "message": (it.get("message") or "")[:200]})
    return out


def pods_brief(cfg: dict) -> list:
    """Every pod in the namespace: app label, creation time, phase, Ready, summed restart count.
    Pods created after the action time, and restarts, are the measured cost of an action."""
    pods = _json(["get", "pods", "-n", cfg["namespace"], "-o", "json"]) or {}
    out = []
    for it in pods.get("items", []):
        md, st = it["metadata"], it.get("status", {})
        conds = {c["type"]: c["status"] for c in st.get("conditions", [])}
        out.append({"name": md["name"], "app": (md.get("labels") or {}).get("app"),
                    "created": md.get("creationTimestamp"), "created_wall": _iso(md.get("creationTimestamp")),
                    "phase": st.get("phase"), "ready": conds.get("Ready"),
                    "restarts": sum((c.get("restartCount") or 0) for c in st.get("containerStatuses") or [])})
    return out


def decision_features(cfg: dict, spec: dict, samples: list, t: float, t0_wall: float, dry: bool) -> dict:
    """D2: recorded at t_action in both arms, before any action. Probe-based parts first, then cluster reads."""
    sl, tm = cfg["sli"], cfg["timing"]
    exp, n_p1, k = sl["expected_codes"], sl["p1_targets"], tm["up_at_decision_rounds"]
    names = [x if isinstance(x, str) else x["url"] for x in sl["targets"]]
    last = samples[-k:]
    f = {"t": round(t, 2), "rounds": len(samples),
         "bad_rounds_p2": sum(1 for *_, c in samples if not p2_probe.round_ok(c, exp)),
         "bad_rounds_p1": sum(1 for *_, c in samples if not p2_probe.round_ok(c, exp, n_p1)),
         "first_bad_t_p2": next((s[0] for s in samples if not p2_probe.round_ok(s[2], exp)), None),
         "failing_in_last_rounds": {n: sum(1 for *_, c in last if not (c[i].isdigit() and int(c[i]) in exp))
                                    for i, n in enumerate(names)},
         "up_at_decision_p2": sli_up(samples, k, exp),
         "up_at_decision_p1": sli_up(samples, k, exp, n_p1)}
    if not dry:
        f["workload"] = workload_snapshot(cfg, spec["target"])
        f["service"] = service_snapshot(cfg, spec["target"])
        f["warning_events_since_inject"] = warning_events(cfg, t0_wall)
    f["t_done"] = round(time.time() - t0_wall, 2)
    return f


# ---------------------------------------------------------------- one episode

def run_episode(cfg: dict, ep: dict, dry: bool = False) -> dict:
    spec = cfg["runs"][ep["run"]]
    design = ep.get("design") or None
    ns, tm, sl = cfg["namespace"], cfg["timing"], cfg["sli"]
    rec = {**ep, "protocol_version": cfg["protocol_version"], "spec": spec, "events": [], "samples": [],
           "observations": [], "features": None, "action_taken": False, "started_wall": time.time()}

    def event(name, **kw):
        rec["events"].append({"wall": time.time(), "event": name, **kw})

    def invalid(reason, do_reset=True):
        rec["valid"], rec["invalid_reason"] = False, reason
        if do_reset:
            rr = p2_reset.reset(cfg, dry)
            rec["reset"] = rr
            if not rr["ok"]:
                rec["invalid_reason"] = f"{reason}+reset_failed"
                rec["stop_session"] = True
        rec["episode_s"] = round(time.time() - rec["started_wall"], 1)
        return rec

    # 0. verified start state (as p2_smoke.run)
    golden = {} if dry else json.loads((p2_reset.golden_dir(cfg) / "golden.json").read_text())
    st = {"db_diff": [], "deploy_diff": [], "service_diff": []} if dry else p2_reset.check(cfg, golden)
    if st["db_diff"] or st["deploy_diff"] or st["service_diff"]:
        event("not_golden_resetting", **{x: st[x] for x in ("db_diff", "deploy_diff", "service_diff")})
        rr = p2_reset.reset(cfg, dry)
        event("pre_reset", ok=rr["ok"], steps=rr["steps"])
        if not rr["ok"]:
            rec["stop_session"] = True
            return invalid("start_reset_failed", do_reset=False)
    # 1. strategy of the class, then the design point (strategy override, replicas, load)
    if spec.get("strategy"):
        r = kubectl(["patch", "deployment", spec["target"], "-n", ns, "--type=merge", "-p",
                     strategy_patch(spec["strategy"])], check=False, dry=dry)
        event("strategy", kind=spec["strategy"], rc=r.returncode, stderr=r.stderr[-200:])
        if r.returncode != 0:
            return invalid("design_failed")
    for cmd, wait in design_commands(cfg, spec, design):
        r = kubectl(cmd, check=False, dry=dry)
        ok_wait = True
        if not dry and r.returncode == 0 and wait:
            ok_wait = p2_reset.rollout_ok(cfg, wait[1]) if wait[0] == "rollout" else \
                p2_reset.wait_no_pods(cfg, f"app={wait[1]}")
        event("design", cmd=cmd, rc=r.returncode, waited=wait, wait_ok=ok_wait, stderr=r.stderr[-200:])
        if r.returncode != 0 or not ok_wait:
            return invalid("design_failed")
    # 2. token and clean baseline (runner.run_episode rules)
    tok = obtain_token(cfg, dry)
    event("token", **tok)
    if not dry and (tok.get("code") != "200" or (tok.get("token_bytes") or 0) < 10):
        return invalid("token_failed")
    k = tm["debounce_k"]
    clean_since, bad_run, deadline = time.time(), 0, time.time() + 300
    while not dry and time.time() - clean_since < tm["baseline_s"]:
        if time.time() > deadline:
            event("preflight_failed", reason="no clean baseline within 300 s")
            return invalid("no_clean_baseline")
        ok, codes = p2_probe.probe_round(cfg, dry)
        bad_run = 0 if ok else bad_run + 1
        if bad_run >= k:
            clean_since, bad_run = time.time(), 0
            event("preflight_reset", codes=codes)
        time.sleep(sl["probe_interval_s"])
    # 3. inject
    chaos = spec.get("chaos_manifest")
    if chaos and "__DURATION__" in chaos:       # T3b: transient fault, duration set per episode
        if not ep.get("fault_duration_s"):
            return invalid("no_fault_duration")
        chaos = chaos.replace("__DURATION__", f"{int(ep['fault_duration_s'])}s")
        rec["chaos_manifest_applied"] = chaos
    inject = ["apply", "-f", "-", "-n", ns] if chaos else spec["inject"]
    pre_rev = None if dry or chaos or inject[:2] == ["patch", "service"] else target_revision(cfg, spec["target"])
    event("pre_inject_revision", revision=pre_rev)
    t0 = time.time()
    rec["t0_wall"] = t0
    r = kubectl(inject, stdin=chaos, check=False, dry=dry) if chaos else kubectl(inject, check=False, dry=dry)
    event("inject", rc=r.returncode, stdout=r.stdout[-300:], stderr=r.stderr[-300:])
    if r.returncode != 0:
        rec["stop_session"] = True
        return invalid("inject_failed")
    # 4. observe to t_max; decision at t_action (D1, D2)
    obs_at = list(tm["observe_at_s"])
    decided = False
    timed = "action_at_s" in ep                  # main study: the arm is an action time (None = never)
    pending = None                               # timed action still to come: its time in s

    def act_now(t_rel, reason_if_up):
        assigned = float(ep["action_at_s"])
        n = tm["up_at_decision_rounds"]
        exp = sl["expected_codes"]
        subset = sl["p1_targets"] if sl.get("primary", "p2") == "p1" else None
        recent = rec["samples"][-n:]
        now = time.time() - t0
        budget = tm["max_gap_s"]  # development proposal: also caps lateness
        age = now - dispatch_probe_start if dispatch_probe_start is not None else None
        audit = dict(assigned_s=assigned, checked_s=now, lag_s=now-assigned,
                     newest_probe_age_upper_s=age, sample_times=[r[0] for r in recent])
        reason = None
        if dry:
            reason = "dry_run"
        elif not (0 <= now-assigned <= budget):
            reason = "outside_dispatch_window"
        elif len(recent) != n or age is None or not (0 <= age <= budget) or any(
                not (0 < b[0]-a[0] <= budget) for a,b in zip(recent,recent[1:])):
            reason = "incomplete_or_stale_probe_window"
        elif any(len(r[2]) != len(sl["targets"]) or any(
                not (str(v).isascii() and str(v).isdigit() and 100 <= int(v) <= 599)
                for v in r[2][:subset]) for r in recent):
            reason = "unresolved_probe"
        else:
            up = sli_up(recent, n, exp, subset)
            rec["up_at_action"] = up
            if up:
                reason = reason_if_up
            elif p2_probe.round_ok(recent[-1][2],exp,subset):
                reason = "possible_recovery"  # do not restart during an improving window
        event("dispatch_check", **audit, reason=reason or "eligible")
        if reason:
            event("no_action", t=round(now, 2), reason=reason)
            return
        act = undo_to_revision(spec["action"], pre_rev)
        ta = time.time() - t0
        ra = kubectl(act, check=False, dry=dry)
        rec["action_taken"], rec["action_wall"] = True, time.time()
        event("action", t=round(ta, 2), cmd=act, rc=ra.returncode, stdout=ra.stdout[-300:], stderr=ra.stderr[-300:])
    snap_at, snap_bg = tm.get("snapshot_at_s"), None    # T3b: raw snapshot before the decision
    while True:
        t = time.time() - t0
        if t >= tm["t_max_s"]:
            break
        if snap_at is not None and snap_bg is None and (t >= snap_at or dry):
            snap_bg = p2_snapshot.Background(cfg, dry)
            event("snapshot_start", t=round(t, 2))
        if obs_at and t >= obs_at[0] and not dry:
            obs_at.pop(0)
            rec["observations"].append({"t": round(t, 1), **workload_snapshot(cfg, spec["target"])})
        if not decided and (t >= tm["t_action_s"] or dry):
            decided = True
            if snap_bg is not None:
                snap = snap_bg.wait(tm.get("snapshot_wait_s", 20))
                rec["snapshot"] = snap
                event("snapshot_done" if snap is not None else "snapshot_late", t=round(time.time() - t0, 2),
                      started_t=round(snap["t_wall_start"] - t0, 2) if snap and "t_wall_start" in snap else None,
                      ended_t=round(snap["t_wall_end"] - t0, 2) if snap and "t_wall_end" in snap else None)
                t = time.time() - t0
            feats = decision_features(cfg, spec, rec["samples"], t, t0, dry)
            rec["features"] = feats
            up = feats[f"up_at_decision_{sl.get('primary', 'p2')}"]
            if timed:
                at = ep["action_at_s"]
                if at is None:
                    event("no_action", t=round(time.time() - t0, 2), reason="assigned never")
                elif at <= tm["t_action_s"]:
                    pending = float(at)
                else:
                    pending = float(at)
                    event("action_scheduled", t=round(time.time() - t0, 2), at=at)
            elif ep["arm"] == "action" and not up:
                act = undo_to_revision(spec["action"], pre_rev)
                ta = time.time() - t0
                ra = kubectl(act, check=False, dry=dry)
                rec["action_taken"] = True
                event("action", t=round(ta, 2), cmd=act, rc=ra.returncode, stdout=ra.stdout[-300:],
                      stderr=ra.stderr[-300:])
            else:
                event("no_action", t=round(time.time() - t0, 2),
                      reason="assigned no_action" if ep["arm"] != "action" else "sli_up_at_decision")
        if dry:
            break
        dispatch_probe_start = time.time() - t0
        ok, codes = p2_probe.probe_round(cfg, dry)
        probe_end = time.time() - t0
        rec["samples"].append([round(probe_end, 2), ok, codes])
        if pending is not None and dispatch_probe_start >= pending:
            act_now(probe_end, "sli_up_at_action_time")
            pending = None
        time.sleep(sl["probe_interval_s"])
    rec["observe_end_s"] = round(time.time() - t0, 2)
    # 4a. cost of the action, measured in every arm: every pod in the namespace at the end of observation
    if timed:
        rec["pods_end"] = [] if dry else pods_brief(cfg)
    # 4b. remove a Chaos Mesh object before the reset
    if spec.get("cleanup"):
        rc_ = kubectl(spec["cleanup"], check=False, dry=dry)
        event("cleanup", rc=rc_.returncode, stderr=rc_.stderr[-200:])
    # 5. verified reset
    rr = p2_reset.reset(cfg, dry)
    rec["reset"] = rr
    rec["valid"] = bool(rr["ok"])
    if not rr["ok"]:
        rec["invalid_reason"] = "reset_failed"
        rec["stop_session"] = True
    rec["summary"] = summarise(cfg, rec["samples"])
    rec["episode_s"] = round(time.time() - rec["started_wall"], 1)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_t4.yaml")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write-schedule", metavar="FILE")
    g.add_argument("--check-schedule", metavar="FILE")
    a = ap.parse_args(argv)
    cfg, sha = load_protocol(a.protocol)
    if a.write_schedule:
        sch = make_schedule(cfg, sha)
        Path(a.write_schedule).write_text(json.dumps(sch, indent=1) + "\n")
        n = sum(len(s["episodes"]) for s in sch["sessions"])
        print(f"wrote {a.write_schedule}: {len(sch['sessions'])} sessions, {n} episodes, protocol sha {sha[:12]}")
        return 0
    problems = check_schedule(cfg, sha, json.loads(Path(a.check_schedule).read_text()))
    print("schedule OK" if not problems else "\n".join(problems))
    return 0 if not problems else 2


if __name__ == "__main__":
    raise SystemExit(main())
