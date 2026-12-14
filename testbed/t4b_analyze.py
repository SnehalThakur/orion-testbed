"""T4b pilot analysis: design values for the T5 simulator. Not evidence for any research question.

Reads runs_t4b/*.zip (checked against SHA256SUMS.txt) with the T4 loader and computes the quantities named in
protocol_t4b.yaml (outcomes): per cell, L = recovery start minus the fault duration (no action) and
R = recovery start minus the logged action time (action); their spread; the shift of each design point from
the default; the session effect from the sentinels; episode time; invalid rate; snapshot timing.
Phase 2 SLI (p2) is primary. Run from the repo root:

    python testbed/t4b_analyze.py runs_t4b > runs_t4b/analysis/t4b_pilot_summary.txt
"""
from __future__ import annotations

import io
import json
import math
import statistics as st
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from t4_analyze import load, q, sd_ci, two_way_no_rep  # noqa: E402


def snapshot_times(folder: Path) -> list:
    out = []
    for z in sorted(folder.glob("*.zip")):
        zf = zipfile.ZipFile(io.BytesIO(z.read_bytes()))
        for n in zf.namelist():
            b = n.rsplit("/", 1)[-1]
            if b.startswith("s") and "-" in b and b.endswith(".json") and not b.startswith("session"):
                r = json.loads(zf.read(n))
                ev = {e["event"]: e for e in r["events"]}
                sn = r.get("snapshot") or {}
                if "snapshot_done" in ev:
                    out.append({"episode_id": r["episode_id"], "start": ev["snapshot_done"].get("started_t"),
                                "end": ev["snapshot_done"].get("ended_t"), "failed": len(sn.get("failed_calls") or []),
                                "late": False})
                elif "snapshot_late" in ev:
                    out.append({"episode_id": r["episode_id"], "late": True})
    return out


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "runs_t4b")
    proto = yaml.safe_load((Path(__file__).resolve().parents[1] / "protocol_t4b.yaml").read_text())
    d = proto["design"]["fault_duration_s"]
    eps, sessions = load(folder)
    valid = [r for r in eps if r["valid"]]
    res = {"note": "T4b pilot design values for T5. Not evidence for any research question.",
           "protocol_version": proto["protocol_version"], "fault_duration_s": d,
           "counts": {"sessions": len(sessions), "completed": sum(s["completed"] for s in sessions),
                      "episodes": len(eps), "valid": len(valid),
                      "action_assigned": sum(r["arm"] == "action" for r in eps),
                      "action_taken": sum(r["action_taken"] for r in eps if r["arm"] == "action"),
                      "p2_manifested": sum(1 for r in valid if r["p2_manifested"]),
                      "p1_manifested": sum(1 for r in valid if r["p1_manifested"])},
           "cpu_models": {c: sum(1 for s in sessions if s["cpu"] == c) for c in sorted({s["cpu"] for s in sessions})},
           "times": {"episode_s": q([r["episode_s"] for r in eps]), "reset_s": q([r["reset_s"] for r in eps]),
                     "t_action_s": q([r["t_action"] for r in eps]),
                     "max_probe_gap_s": round(max(r["p2_max_gap_s"] for r in valid), 2),
                     "job_s": q([s["job_s"] for s in sessions]),
                     "runner_hours_total": round(sum(s["job_s"] for s in sessions) / 3600, 2)}}
    snaps = snapshot_times(folder)
    res["snapshots"] = {"n": len(snaps), "late": sum(s["late"] for s in snaps),
                        "failed_calls": sum(s.get("failed", 0) for s in snaps if not s["late"]),
                        "start_s": q([s["start"] for s in snaps if not s["late"]]),
                        "end_s": q([s["end"] for s in snaps if not s["late"]])}
    # L and R per cell (study episodes)
    cells = defaultdict(lambda: {"L": [], "R": [], "rs_action": [], "rs_no_action": []})
    for r in valid:
        if r["role"] != "study" or r["p2_rs"] is None:
            continue
        c = cells[r["cell"]]
        if r["arm"] == "no_action":
            c["L"].append(r["p2_rs"] - d)
            c["rs_no_action"].append(r["p2_rs"])
        else:
            c["R"].append(r["p2_rs"] - r["t_action"])
            c["rs_action"].append(r["p2_rs"])
    censored = sum(1 for r in valid if r["role"] == "study" and r["p2_rs"] is None)
    table = {}
    for cell, c in sorted(cells.items()):
        table[cell] = {"L": q(c["L"]), "R": q(c["R"]), "rs_no_action": q(c["rs_no_action"]), "rs_action": q(c["rs_action"])}
    res["cells"] = table
    res["censored_study_episodes"] = censored

    def pooled(key, positive_only=True):
        ss, df = 0.0, 0
        for c in cells.values():
            v = [x for x in c[key] if (x > 0 or not positive_only)]
            if len(v) > 1:
                y = [math.log(x) for x in v]
                m = sum(y) / len(y)
                ss += sum((a - m) ** 2 for a in y)
                df += len(y) - 1
        s = math.sqrt(ss / df) if df else float("nan")
        return {"pooled_sd_log": round(s, 4), "df": df, "ci95": sd_ci(s, df) if df else None}

    # restart classes only for R (DBF's action does not shorten the fault, its R is not a restart time)
    cells_R = {k: v for k, v in cells.items() if not k.startswith("DBF")}
    keep = cells
    cells = cells_R
    res["spread_log_R_restart_classes"] = pooled("R")
    cells = keep
    # L is near 0 for NPF and DBF, so its spread is given in seconds, not on the log scale
    ss, df = 0.0, 0
    for c in cells.values():
        v = c["L"]
        if len(v) > 1:
            m = sum(v) / len(v)
            ss += sum((a - m) ** 2 for a in v)
            df += len(v) - 1
    sL = math.sqrt(ss / df)
    res["spread_L_seconds"] = {"pooled_sd_s": round(sL, 3), "df": df, "ci95": sd_ci(sL, df)}
    # shift of each design point from its class default (difference of means, seconds)
    shifts = {}
    for cell in sorted(cells):
        if "@" in cell:
            base = cell.split("@")[0]
            if base in cells:
                b, x = cells[base], cells[cell]
                shifts[cell] = {k: round(st.mean(x[k]) - st.mean(b[k]), 2) for k in ("L", "R") if x[k] and b[k]}
    res["design_point_shift_s"] = shifts
    sen = defaultdict(dict)
    for r in valid:
        if r["role"] == "sentinel" and r["p2_rs"] is not None:
            sen[r["session"]][r["run"]] = r["p2_rs"]
    full = sorted(s for s, v in sen.items() if len(v) == 2)
    y = np.array([[math.log(sen[s]["S1"]), math.log(sen[s]["RPK"])] for s in full])
    res["sentinels"] = {"S1_rs_s": q([sen[s]["S1"] for s in full]), "RPK_rs_s": q([sen[s]["RPK"] for s in full]),
                        "two_way_log": two_way_no_rep(y)}
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    (out / "t4b_pilot_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    c = res["counts"]
    print(f"T4b pilot ({res['protocol_version']}), fault duration {d} s: {c['sessions']} sessions, {c['completed']} completed; "
          f"{c['valid']}/{c['episodes']} valid; actions {c['action_taken']}/{c['action_assigned']}; "
          f"manifested p2 {c['p2_manifested']}, p1 {c['p1_manifested']}; censored study episodes {censored}")
    print("CPU models (sessions):", res["cpu_models"])
    print("times:", json.dumps(res["times"]))
    print("snapshots:", json.dumps(res["snapshots"]))
    print("\nPer cell (Phase 2 SLI): L = recovery start - fault duration (no action); R = recovery start - action time")
    for cell, t in table.items():
        print(f"  {cell:8} L {json.dumps(t['L']):60} R {json.dumps(t['R'])}")
    print("\nspread of log R (restart classes):", json.dumps(res["spread_log_R_restart_classes"]))
    print("spread of L in seconds:", json.dumps(res["spread_L_seconds"]))
    print("design-point shift from default (s):", json.dumps(shifts))
    print("sentinels:", json.dumps(res["sentinels"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
