"""T3b smoke part on a GitHub runner: X0 cross-run restore (as in T3 and T4), then the transient-fault runs of
one part of protocol_t3b.yaml (smoke.parts). DRAFT, 13 Dec 2026. Smoke runs are not evidence for any RQ.

Per run: the class's fault with duration d (120 s or 360 s), no action or the runbook action at 60 s,
observation to 600 s, verified reset. A raw snapshot is taken in the background from 40 s (p2_snapshot) and
stored apart from the episode record. A rejected injection skips the rest of that class (the class fails S1)
and the part goes on; a failed verified reset stops the part.

    python testbed/t3b_session.py --part g1 --golden golden_store/run-47894359784
    python testbed/t3b_session.py --part g1 --golden golden_store/run-47894359784 --dry-run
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


def plan(cfg: dict, part: str) -> list:
    sm = cfg["smoke"]
    design = dict(sm.get("part_design", {}).get(part, {}))
    tag = E.cell_label("", design)
    eps, i = [], 0
    for run in sm["parts"][part]:
        for d in sm["durations_s"]:
            for arm in sm["arms"]:
                i += 1
                eps.append({"episode_id": f"{part}-{i:02d}", "session": part, "index": i, "role": "smoke",
                            "run": run, "cell": f"{run}{tag}@{d}s", "point": "smoke", "rep": 1, "arm": arm,
                            "design": dict(design), "fault_duration_s": d})
    return eps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_t3b.yaml")
    ap.add_argument("--part", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg, sha = E.load_protocol(a.protocol)
    if a.part not in cfg["smoke"]["parts"]:
        raise SystemExit(f"no part {a.part} in {a.protocol}")
    episodes = plan(cfg, a.part)
    out = Path(os.environ.get("OUT", "out")) / f"t3b{a.part}"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"protocol_version": cfg["protocol_version"], "protocol_sha256": sha, "git_sha": os.environ.get("GITHUB_SHA"),
           "part": a.part, "golden_source": a.golden, "dry_run": a.dry_run, "started_wall": time.time(),
           "criteria": {}, "steps": [], "episodes": []}

    def save():
        (out / f"part_{a.part}.json").write_text(json.dumps(rec, indent=1, default=str))

    def note(label, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - rec["started_wall"], 1), **kw})
        print(f"[{rec['steps'][-1]['t']:7.1f}s] {label} " + json.dumps(kw, default=str)[:300], flush=True)
        save()

    note("plan", protocol_sha256=sha, episodes=[e["episode_id"] + ":" + e["cell"] + ":" + e["arm"] for e in episodes])
    R.pin_context(cfg, a.dry_run)

    if not a.dry_run:                       # X0, the same three steps as T3 and T4
        gd = R.golden_dir(cfg)
        if gd.exists():
            raise SystemExit(f"{gd} already exists; a part must use the stored golden state only")
        shutil.copytree(a.golden, gd)
        golden = json.loads((gd / "golden.json").read_text())
        note("golden_copied", source=a.golden, fingerprints=golden["fingerprints"], balance=golden["balance_api"])
        before = R.check(cfg, golden)
        x0a = not before["deploy_diff"] and not before["service_diff"]
        note("X0a_check_fresh_cluster", deploy_diff=before["deploy_diff"], service_diff=before["service_diff"], passed=x0a)
        res = R.reset(cfg, False)
        (out / "X0_reset.json").write_text(json.dumps(res, indent=1, default=str))
        note("X0b_reset", ok=res.get("ok"), duration_s=res.get("duration_s"),
             failed=[s for s in res["steps"] if not s["ok"]])
        after = R.check(cfg, golden)
        x0c = not after["deploy_diff"] and not after["service_diff"]
        note("X0c_check_after_restore", deploy_diff=after["deploy_diff"], service_diff=after["service_diff"], passed=x0c)
        rec["criteria"]["X0"] = {"X0a": x0a, "X0b": bool(res.get("ok")), "X0c": x0c}
        if not (x0a and res.get("ok") and x0c):
            note("stopped", reason="cross-run restore failed; no run is started")
            rec["stopped"] = "X0"
            save()
            return 1

    skip_class = set()
    for ep in episodes:
        if ep["run"] in skip_class:
            note(f"{ep['episode_id']}_skipped", run=ep["run"], reason="injection of this class was rejected")
            continue
        note(f"{ep['episode_id']}_start", cell=ep["cell"], arm=ep["arm"])
        r = E.run_episode(cfg, ep, a.dry_run)
        snap = r.pop("snapshot", None)
        r["protocol_sha256"], r["git_sha"] = sha, rec["git_sha"]
        if not a.dry_run:
            (out / f"{ep['episode_id']}.json").write_text(json.dumps(r, default=str))
            if snap is not None:
                (out / f"{ep['episode_id']}.snapshot.json").write_text(json.dumps(snap, default=str))
        s = r.get("summary") or {}
        brief = {"cell": ep["cell"], "arm": ep["arm"], "valid": r.get("valid"), "invalid_reason": r.get("invalid_reason"),
                 "action_taken": r.get("action_taken"),
                 "snapshot": None if snap is None else {"calls": snap.get("calls"), "failed": snap.get("failed_calls"),
                                                        "s": round(snap.get("t_wall_end", 0) - snap.get("t_wall_start", 0), 2)},
                 "p2": s.get("p2"), "p1": s.get("p1"), "episode_s": r.get("episode_s"),
                 "reset_s": (r.get("reset") or {}).get("duration_s")}
        rec["episodes"].append({"episode_id": ep["episode_id"], **brief})
        note(f"{ep['episode_id']}_done", **brief)
        reason = r.get("invalid_reason") or ""
        if "reset_failed" in reason:
            note("stopped", reason=f"{ep['episode_id']}: {reason}")
            rec["stopped"] = reason
            save()
            return 1
        if reason == "inject_failed":
            skip_class.add(ep["run"])
    rec["completed"] = True
    note(f"part_{a.part}_done", completed=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
