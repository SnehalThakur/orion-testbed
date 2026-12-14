"""T5 outputs for the plan: design values, exact-knowledge policy values (designs A and B),
and the sizing summary from the stored simulation runs.

  python testbed/t5_plan.py                 # planning tables + summary of runs_t5/t5_sizing_runs.json.gz
  python testbed/t5_plan.py --run-sizing    # also re-runs all 1,800 simulated studies (about 40 min)

Planning only: no number here is evidence for any research question."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import t4_analyze  # noqa: E402
import t5_sizing as t5  # noqa: E402

SEED_PLAN = 20261214
SEED_SIZING = 20261214
RUNS = [("base", m, 200) for m in (5, 8, 10, 15)] + \
       [(sc, 10, 200) for sc in ("lag_plus10", "t3b_lag", "noisy", "late_slow", "lag_bimodal")]
RUNS_EXTRA = [("noisy", 15, 200)]     # added after the first run, with its own seed
SEED_EXTRA = 20261215
SCENARIOS = ["base", "t3b_lag", "lag_plus10", "noisy"]
H_PER_EPISODE = 14.61 / 68            # T4b: runner hours per episode, setup and resets included
SESSION = {"study": 16, "sentinels": 2}


def planning(dv: dict) -> tuple[str, dict]:
    rng = np.random.default_rng(SEED_PLAN)
    lines, js = [], {"design_values": {k: v for k, v in dv.items() if k != "delays"},
                     "delay_s": {"n": len(dv["delays"]), "min": dv["delays"][0],
                                 "median": float(np.median(dv["delays"])), "max": dv["delays"][-1]},
                     "policies": {}}
    lines.append("T5 planning values (exact knowledge of the T4b times; d uniform on 90-510 s). Not results.")
    lines.append(f"muL {json.dumps({c: round(v, 2) for c, v in dv['muL'].items()})}")
    lines.append(f"R_s {json.dumps({c: round(float(np.exp(v)), 2) for c, v in dv['mulogR'].items()})}")
    lines.append(f"sd L by family {json.dumps({k: [round(v[0], 3), v[1]] for k, v in dv['sdL_family'].items()})}"
                 f"  sd log R {dv['sdlogR']:.4f} (df {dv['dflogR']})")
    for sc in SCENARIOS:
        P, A = t5.true_values(t5.scenario(dv, sc), rng)
        pt = t5.policy_truth(P, A, kappa=0.01)
        js["policies"][sc] = {str(h): {k: list(v) for k, v in rows.items()} for h, rows in pt.items()}
        lines.append(f"\n[{sc}] attainment / actions per incident / arm per class {t5.CLASSES}")
        for h, rows in pt.items():
            for name, (att, act, ch) in rows.items():
                lines.append(f"  H={h:<4} {name:7} {att:.3f} / {act:.3f}  {ch}")
    return "\n".join(lines) + "\n", js


def aggregate(res: dict) -> tuple[str, dict]:
    lines = ["T5 sizing: share of 200 simulated main studies meeting each target (design B, 8 arms, equal shares).",
             "RQ3: non-inferior attainment (95% CI lower > -0.05) AND fewer actions (95% CI upper < 0), per H and at all H.",
             "RQ1: all 14 non-boundary labels right (irrelevant: CI in [-0.1, 0.1]; helps: CI lower > 0.1); H1a: tau(135) > tau(480) for all 4 restart-curable types.",
             "RQ2: share of held-out (type, arm, H) cells whose Wilson 95% CI contains the model's prediction."]
    js = {}
    for key, rows in res.items():
        sc, m = key.split("|")
        n, sess = rows[0]["n"], rows[0]["sessions"]
        hours = (n + SESSION["sentinels"] * sess) * H_PER_EPISODE
        e = {"episodes": n, "sessions": sess, "runner_hours": round(hours, 1)}
        for k in ("GvA60_dr", "GvW_dr", "GvA60_hj", "GvW_hj"):
            e[k] = [round(float(np.mean([r[k][i] for r in rows])), 3) for i in range(4)]
        for k in ("GvA60_dr_cov", "GvW_dr_cov"):
            e[k] = [round(float(np.mean([r[k][i] for r in rows])), 3) for i in range(3)]
        for k in ("rq1_dr_all_labels", "rq1_newcombe_all_labels", "h1a_dr", "h1a_newcombe"):
            e[k] = round(float(np.mean([r[k] for r in rows])), 3)
        for k in ("rq1_dr_cov", "rq1_newcombe_cov", "calib_inside", "calib_mae"):
            e[k] = round(float(np.mean([r[k] for r in rows])), 3)
        e["true_dA_GvW"] = [round(float(np.mean([r["GvW_true_dA"][i] for r in rows])), 3) for i in range(3)]
        js[key] = e
        lines.append(f"\n[{sc}, m = {m} per type and arm] {n} study episodes, {sess} sessions, about {e['runner_hours']} runner-hours")
        lines.append(f"  RQ3 gate vs always-act (DR)  H135/240/480/all: {e['GvA60_dr']}   Hajek: {e['GvA60_hj']}")
        lines.append(f"  RQ3 gate vs waiting rule (DR) H135/240/480/all: {e['GvW_dr']}   Hajek: {e['GvW_hj']}")
        lines.append(f"  DR CI coverage (0.01 tolerance) vs always-act {e['GvA60_dr_cov']}, vs waiting rule {e['GvW_dr_cov']}")
        lines.append(f"  RQ1 all labels right: DR {e['rq1_dr_all_labels']}, Newcombe {e['rq1_newcombe_all_labels']};"
                     f" H1a: DR {e['h1a_dr']}, Newcombe {e['h1a_newcombe']}; tau CI coverage DR {e['rq1_dr_cov']}, Newcombe {e['rq1_newcombe_cov']}")
        lines.append(f"  RQ2 cells with prediction inside the CI {e['calib_inside']}; mean |pred - obs| {e['calib_mae']}")
        lines.append(f"  true action difference, gate minus waiting rule: {e['true_dA_GvW']}")
    return "\n".join(lines) + "\n", js


def main() -> int:
    out = HERE.parent / "runs_t5"
    out.mkdir(exist_ok=True)
    eps, _ = t4_analyze.load(HERE.parent / "runs_t4b")
    dv = t5.design_values(eps)
    txt, js = planning(dv)
    (out / "t5_planning.txt").write_text(txt)
    (out / "t5_planning.json").write_text(json.dumps(js, indent=1, sort_keys=True, default=float) + "\n")
    raw, extra = out / "t5_sizing_runs.json.gz", out / "t5_sizing_runs_extra.json.gz"
    if "--run-sizing" in sys.argv:
        for path, runs, seed in ((raw, RUNS, SEED_SIZING), (extra, RUNS_EXTRA, SEED_EXTRA)):
            res, _ = t5.sizing(dv, runs, seed)
            path.write_bytes(gzip.compress(json.dumps(res, sort_keys=True).encode(), mtime=0))
    res = json.loads(gzip.decompress(raw.read_bytes()))
    if extra.exists():
        res.update(json.loads(gzip.decompress(extra.read_bytes())))
    txt2, js2 = aggregate(res)
    (out / "t5_sizing_summary.txt").write_text(txt2)
    (out / "t5_sizing_summary.json").write_text(json.dumps(js2, indent=1, sort_keys=True) + "\n")
    print(txt + "\n" + txt2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
