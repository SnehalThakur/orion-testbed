"""T4 pilot analysis: design values for the T5 simulator. Not evidence for RQ1 to RQ4.

Reads the stored session artifacts (runs_t4/*.zip, checked against SHA256SUMS.txt) and computes the
quantities named in protocol_t4.yaml under outcomes.pilot_quantities:
  1. recovery by each horizon per cell and arm (both SLIs; p2 primary), Wilson 95% intervals;
  2. arm contrasts at the default point per class instance (Newcombe 95% intervals);
  3. pooled within-cell spread of log recovery_start (cells where every episode recovered);
  4. session effect: sentinels (session x sentinel, no replication) and study blocks (cell + session);
  5. episode time, reset time, invalid rate and causes; D1 skips; decision times.
Every number in the output comes from the stored episode records. Run from the repo root:

    python testbed/t4_analyze.py runs_t4 > runs_t4/analysis/t4_pilot_summary.txt
writes runs_t4/analysis/t4_pilot_summary.json and t4_episodes.csv.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics as st
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion_pilot.stats import newcombe_diff, wilson  # noqa: E402

HORIZONS = ("135", "240", "480")


def load(folder: Path) -> tuple[list, list]:
    sums = dict(reversed(l.split()) for l in (folder / "SHA256SUMS.txt").read_text().splitlines() if l.strip())
    episodes, sessions = [], []
    for name, digest in sorted(sums.items()):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"checksum mismatch: {name}")
        z = zipfile.ZipFile(io.BytesIO(raw))
        runner = z.read("runner.txt").decode()
        cpu = next(l.split(":", 1)[1].strip() for l in runner.splitlines() if "Model name" in l)
        times = dict(l.split() for l in z.read("setup_times.txt").decode().splitlines() if l.strip())
        sname = next(n for n in z.namelist() if "/session_" in n and n.endswith(".json"))
        S = json.loads(z.read(sname))
        sessions.append({"session": S["session"], "wave": S["wave"], "zip": name, "cpu": cpu,
                         "git_sha": S["git_sha"], "protocol_sha256": S["protocol_sha256"],
                         "X0": S["criteria"].get("X0"), "completed": S.get("completed", False),
                         "stopped": S.get("stopped"), "session_s": S["steps"][-1]["t"],
                         "job_s": int(times["session_end"]) - int(times["start"])})
        for n in z.namelist():
            base = n.rsplit("/", 1)[-1]
            if base.startswith("s") and "-" in base and base.endswith(".json") and not base.startswith("session"):
                r = json.loads(z.read(n))
                act = next((e for e in r["events"] if e["event"] == "action"), None)
                s = r.get("summary") or {}
                row = {"episode_id": r["episode_id"], "session": r["session"], "wave": S["wave"], "cpu": cpu,
                       "index": r["index"], "role": r["role"], "run": r["run"], "cell": r["cell"],
                       "point": r["point"], "rep": r["rep"], "arm": r["arm"], "valid": r["valid"],
                       "invalid_reason": r.get("invalid_reason"), "action_taken": r["action_taken"],
                       "t_action": act["t"] if act else None, "t_features": (r.get("features") or {}).get("t"),
                       "up_at_decision_p2": (r.get("features") or {}).get("up_at_decision_p2"),
                       "episode_s": r["episode_s"], "reset_s": (r.get("reset") or {}).get("duration_s")}
                for sli in ("p2", "p1"):
                    x = s.get(sli, {})
                    row[f"{sli}_manifested"] = x.get("manifest", {}).get("manifested")
                    row[f"{sli}_rs"] = x.get("recovery_start_s")
                    for h in HORIZONS:
                        row[f"{sli}_by{h}"] = x.get("recovered_by", {}).get(h)
                    row[f"{sli}_max_gap_s"] = x.get("max_gap_s")
                episodes.append(row)
    return sorted(episodes, key=lambda r: (r["session"], r["index"])), sorted(sessions, key=lambda s: s["session"])


def q(xs: list) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "min": round(xs[0], 2), "median": round(st.median(xs), 2), "max": round(xs[-1], 2)}


def sd_ci(s: float, df: int) -> list:
    return [round(s * math.sqrt(df / sps.chi2.ppf(0.975, df)), 4), round(s * math.sqrt(df / sps.chi2.ppf(0.025, df)), 4)]


def cell_table(eps: list) -> list:
    groups = defaultdict(list)
    for r in eps:
        if r["role"] == "study" and r["valid"]:
            groups[(r["cell"], r["arm"])].append(r)
    out = []
    for (cell, arm), rs in sorted(groups.items()):
        row = {"cell": cell, "point": rs[0]["point"], "arm": arm, "n": len(rs)}
        for sli in ("p2", "p1"):
            row[f"{sli}_manifested"] = sum(1 for r in rs if r[f"{sli}_manifested"])
            for h in HORIZONS:
                x = sum(1 for r in rs if r[f"{sli}_by{h}"])
                row[f"{sli}_by{h}"] = [x, len(rs), [round(float(v), 3) for v in wilson(x, len(rs))]]
            row[f"{sli}_rs"] = q([r[f"{sli}_rs"] for r in rs])
            row[f"{sli}_censored"] = sum(1 for r in rs if r[f"{sli}_rs"] is None)
        out.append(row)
    return out


def contrasts(cells: list, default_instances: list) -> list:
    idx = {(c["cell"], c["arm"]): c for c in cells}
    out = []
    for inst in default_instances:
        a, b = idx[(inst, "action")], idx[(inst, "no_action")]
        row = {"cell": inst}
        for sli in ("p2", "p1"):
            for h in HORIZONS:
                (x1, n1, _), (x2, n2, _) = a[f"{sli}_by{h}"], b[f"{sli}_by{h}"]
                d, lo, hi = newcombe_diff(x1, n1, x2, n2)
                row[f"{sli}_by{h}"] = {"action": f"{x1}/{n1}", "no_action": f"{x2}/{n2}",
                                       "diff": round(float(d), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}
        out.append(row)
    return out


def pooled_spread(eps: list, key: str, transform) -> dict:
    """Pooled within-cell SD over study cells where every valid episode recovered (no censoring)."""
    groups = defaultdict(list)
    for r in eps:
        if r["role"] == "study" and r["valid"]:
            groups[(r["cell"], r["arm"])].append(r)
    ss, df, used, partly = 0.0, 0, [], []
    for k, rs in sorted(groups.items()):
        vals = [r[key] for r in rs]
        if all(v is not None for v in vals) and len(vals) > 1:
            y = [transform(r, v) for r, v in zip(rs, vals)]
            m = sum(y) / len(y)
            ss += sum((v - m) ** 2 for v in y)
            df += len(y) - 1
            used.append({"cell": k[0], "arm": k[1], "n": len(y), "sd": round(st.stdev(y), 4)})
        elif any(v is not None for v in vals):
            partly.append({"cell": k[0], "arm": k[1], "recovered": sum(v is not None for v in vals), "n": len(vals)})
    s = math.sqrt(ss / df) if df else float("nan")
    return {"pooled_sd": round(s, 4), "df": df, "ci95": sd_ci(s, df) if df else None,
            "cells_used": len(used), "per_cell": used, "partly_censored_cells": partly}


def two_way_no_rep(y: np.ndarray) -> dict:
    """Rows = sessions, columns = sentinel types; one value per cell. Method-of-moments components."""
    r, c = y.shape
    gm = y.mean()
    ms_row = c * ((y.mean(1) - gm) ** 2).sum() / (r - 1)
    ms_col = r * ((y.mean(0) - gm) ** 2).sum() / (c - 1)
    resid = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + gm
    ms_e = (resid ** 2).sum() / ((r - 1) * (c - 1))
    f = ms_row / ms_e
    return {"sessions": r, "ms_session": round(float(ms_row), 6), "ms_type": round(float(ms_col), 6),
            "ms_residual": round(float(ms_e), 6), "df_session": r - 1, "df_residual": (r - 1) * (c - 1),
            "F_session": round(float(f), 3), "p_session": round(float(sps.f.sf(f, r - 1, (r - 1) * (c - 1))), 4),
            "sd_session_mom": round(math.sqrt(max(0.0, (ms_row - ms_e) / c)), 4),
            "sd_residual": round(math.sqrt(ms_e), 4)}


def cell_plus_session(eps: list, key: str) -> dict:
    """Least squares log(rs) ~ cell + session over recovered study episodes; F test for session."""
    rows = [r for r in eps if r["role"] == "study" and r["valid"] and r[key] is not None]
    cells = sorted({(r["cell"], r["arm"]) for r in rows})
    sess = sorted({r["session"] for r in rows})
    y = np.array([math.log(r[key]) for r in rows])

    def design(with_session):
        cols = [[1.0 if (r["cell"], r["arm"]) == c else 0.0 for r in rows] for c in cells]
        if with_session:
            cols += [[1.0 if r["session"] == s else 0.0 for r in rows] for s in sess[1:]]
        return np.array(cols).T

    def rss(X):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(((y - X @ beta) ** 2).sum()), int(np.linalg.matrix_rank(X))

    r0, k0 = rss(design(False))
    r1, k1 = rss(design(True))
    df1, df2 = k1 - k0, len(y) - k1
    f = ((r0 - r1) / df1) / (r1 / df2)
    return {"episodes": len(y), "cells": len(cells), "sessions": len(sess), "df_session": df1, "df_residual": df2,
            "F_session": round(f, 3), "p_session": round(float(sps.f.sf(f, df1, df2)), 4),
            "residual_sd_with_session": round(math.sqrt(r1 / df2), 4),
            "residual_sd_without_session": round(math.sqrt(r0 / (len(y) - k0)), 4)}


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "runs_t4")
    eps, sessions = load(folder)
    import yaml
    proto = yaml.safe_load((Path(__file__).resolve().parents[1] / "protocol_t4.yaml").read_text())
    t_action = proto["timing"]["t_action_s"]
    valid = [r for r in eps if r["valid"]]
    acts = [r for r in eps if r["arm"] == "action"]
    res = {
        "note": "T4 pilot design values for T5. Not evidence for RQ1 to RQ4.",
        "protocol_version": proto["protocol_version"],
        "sessions": sessions,
        "counts": {"sessions": len(sessions), "completed": sum(s["completed"] for s in sessions),
                   "episodes": len(eps), "valid": len(valid),
                   "invalid": len(eps) - len(valid),
                   "invalid_reasons": sorted({r["invalid_reason"] for r in eps if not r["valid"]}),
                   "invalid_rate_wilson95": [round(float(v), 4) for v in wilson(len(eps) - len(valid), len(eps))],
                   "study": sum(r["role"] == "study" for r in eps), "sentinel": sum(r["role"] == "sentinel" for r in eps),
                   "action_assigned": len(acts), "action_taken": sum(r["action_taken"] for r in acts),
                   "d1_skips": sum(1 for r in acts if not r["action_taken"]),
                   "up_at_decision_any_arm": sum(1 for r in eps if r["up_at_decision_p2"]),
                   "p2_manifested": sum(1 for r in valid if r["p2_manifested"]),
                   "p1_manifested": sum(1 for r in valid if r["p1_manifested"])},
        "cpu_models": {c: sum(1 for s in sessions if s["cpu"] == c) for c in sorted({s["cpu"] for s in sessions})},
        "times": {"episode_s": q([r["episode_s"] for r in eps]), "reset_s": q([r["reset_s"] for r in eps]),
                  "t_features_s": q([r["t_features"] for r in eps]),
                  "t_action_s": q([r["t_action"] for r in eps]),
                  "max_probe_gap_s": round(max(r["p2_max_gap_s"] for r in valid), 2),
                  "session_s": q([s["session_s"] for s in sessions]), "job_s": q([s["job_s"] for s in sessions]),
                  "runner_hours_total": round(sum(s["job_s"] for s in sessions) / 3600, 2)},
    }
    cells = cell_table(eps)
    res["cells"] = cells
    res["default_point_contrasts"] = contrasts(cells, proto["design"]["default_instances"])
    log_rs = lambda r, v: math.log(v)
    res["spread_log_recovery_start_p2"] = pooled_spread(eps, "p2_rs", log_rs)
    res["spread_log_recovery_start_p1"] = pooled_spread(eps, "p1_rs", log_rs)
    # secondary, descriptive: time from the action to recovery start (action arms only)
    res["spread_log_time_after_action_p2"] = pooled_spread(
        [r for r in eps if r["action_taken"]], "p2_rs", lambda r, v: math.log(max(v - r["t_action"], 0.01)))
    sen = defaultdict(dict)
    for r in eps:
        if r["role"] == "sentinel" and r["valid"] and r["p2_rs"] is not None:
            sen[r["session"]][r["run"]] = r["p2_rs"]
    full = sorted(s for s, v in sen.items() if len(v) == 2)
    y = np.array([[math.log(sen[s]["S1"]), math.log(sen[s]["RPK"])] for s in full])
    res["sentinels"] = {
        "S1_rs_s": q([sen[s]["S1"] for s in full]), "RPK_rs_s": q([sen[s]["RPK"] for s in full]),
        "S1_after_action_s": q([r["p2_rs"] - r["t_action"] for r in eps if r["role"] == "sentinel" and r["run"] == "S1"]),
        "RPK_after_action_s": q([r["p2_rs"] - r["t_action"] for r in eps if r["role"] == "sentinel" and r["run"] == "RPK"]),
        "two_way_log": two_way_no_rep(y),
        "by_cpu_log_rs_mean": {c: {"n": len(v), "S1": round(float(np.mean([math.log(sen[s]["S1"]) for s in v])), 4),
                                   "RPK": round(float(np.mean([math.log(sen[s]["RPK"]) for s in v])), 4)}
                               for c in sorted({x["cpu"] for x in sessions})
                               for v in [[x["session"] for x in sessions if x["cpu"] == c and x["session"] in full]]},
    }
    res["study_blocks_cell_plus_session_p2"] = cell_plus_session(eps, "p2_rs")
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    (out / "t4_pilot_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    with open(out / "t4_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eps[0]))
        w.writeheader()
        w.writerows(eps)
    # readable text
    c = res["counts"]
    print(f"T4 pilot ({res['protocol_version']}): {c['sessions']} sessions, {c['completed']} completed; "
          f"{c['valid']}/{c['episodes']} valid; invalid rate 95% CI {c['invalid_rate_wilson95']}")
    print(f"action assigned {c['action_assigned']}, taken {c['action_taken']}, D1 skips {c['d1_skips']}; "
          f"up at decision (any arm) {c['up_at_decision_any_arm']}; manifested p2 {c['p2_manifested']}, p1 {c['p1_manifested']}")
    print("CPU models (sessions):", res["cpu_models"])
    print("times:", json.dumps(res["times"]))
    print("\nPer cell and arm, Phase 2 SLI: recovered by 135 / 240 / 480 s; recovery start (s) of recovered")
    for r in cells:
        b = " ".join(f"{r['p2_by' + h][0]}/{r['p2_by' + h][1]}" for h in HORIZONS)
        b1 = " ".join(f"{r['p1_by' + h][0]}/{r['p1_by' + h][1]}" for h in HORIZONS)
        print(f"  {r['cell']:9} {r['arm']:9} p2 {b:13} rs {json.dumps(r['p2_rs']):60} | p1 {b1}")
    print("\nDefault-point contrasts (action - no action), Phase 2 SLI, Newcombe 95% CI")
    for r in res["default_point_contrasts"]:
        print("  " + r["cell"].ljust(5) + "  ".join(
            f"{h}s {r['p2_by' + h]['action']} vs {r['p2_by' + h]['no_action']} d={r['p2_by' + h]['diff']:+.2f} {r['p2_by' + h]['ci95']}"
            for h in HORIZONS))
    for k in ("spread_log_recovery_start_p2", "spread_log_recovery_start_p1", "spread_log_time_after_action_p2"):
        x = res[k]
        print(f"\n{k}: pooled SD {x['pooled_sd']} (df {x['df']}, 95% CI {x['ci95']}), {x['cells_used']} cells; "
              f"partly censored: {x['partly_censored_cells']}")
    print("\nsentinels:", json.dumps(res["sentinels"], indent=1))
    print("\nstudy blocks:", json.dumps(res["study_blocks_cell_plus_session_p2"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
