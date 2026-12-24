"""Protocol v2.1, Section 11: the T5 re-run. Runs the real v2.1 analysis code end to end on simulated studies.

    python testbed/p2v21_t5.py time  --scenario S0 --m 15                 # time one study first (Section 11)
    python testbed/p2v21_t5.py run   --scenario S0 --m 15 --n 200 --out runs_t5v22 [--part k/K] [--b-gate 2000]
    python testbed/p2v21_t5.py rule  --out runs_t5v22 [--out more_folders]  # apply the sample-size rule

Runs on a GitHub runner or in the cloud, never on the laptop (protocol Section 11). One JSON line per study.
Output names carry "v22" (files t5v22_*.jsonl, folder runs_t5v22) so that they never mix with the other Paper 2
line's outputs. On GitHub it is started by .github/workflows/p2v22_t5.yml (branch v21 only).

Per study, both bound forms (perc, basic) are scored from the same fitted models and bootstrap draws
(p2v21_gate.rechoose). Recorded measures (Section 11):
  H3: each of the six claim p-values and the joint claim, per form; under Hajek and B7-based scoring too.
  Coverage and bias: tau_k(240) (session and wild intervals), each H3 contrast, each policy value.
  Bound: joint coverage over candidate times, selected-decision coverage, false certification (G, B5-B7).
  Fit: parameter estimates and Wald intervals, convergence (fallback rule), no-effect rule decisions.
  Natural recovery: Kaplan-Meier (censored by assignment) and never-arm estimates of F0(240) and their gap.
S5 scores a fixed rule calibrated to lie exactly delta below always-act at 240 s (non-inferiority size);
S7 scores G where its true action rate equals always-act's ("fewer actions" size). See p2v21_truthsim.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))
from orion_pilot import p2v21_gate as G           # noqa: E402
from orion_pilot import p2v21_recovery as REC     # noqa: E402
import p2v21_analysis as AN                       # noqa: E402
import p2v21_truthsim as TS                       # noqa: E402

TOL_TRUTH = 1e-3       # Monte Carlo error allowance on the true loss (truth SE about 0.001 at n = 200000)
MS = (15, 20, 30)
RULE_SCEN = ("S0", "S1", "S2", "S3", "S4", "S6")
TAU_METHODS = ("session", "refit", "wild", "cr1t")     # v2.2: T5 picks the tau_k(240) interval method
TAU_KEY = {"session": "cov", "refit": "cov_refit", "wild": "cov_wild", "cr1t": "cov_cr1t"}


def _arms_to_t(ch):
    return [None if not math.isfinite(G.ARMS[i]) else G.ARMS[i] for i in ch]


def _covered(lo, hi, x):
    return bool(lo - 1e-12 <= x <= hi + 1e-12)


def true_params_by_sym(tr):
    out = {}
    for s, ks in tr["sym_types"].items():
        p = tr["params"][ks[0]]
        out[s] = {"mu": p["mu"], "sigma": p["sigma"], "p_eff": p["peff"], "beta": 0.0}
    return out


def run_study(scenario: str, m: int, seed: int, tr: dict, B_gate: int, B_eval: int, n_perm: int,
              sigma_pf: float | None = None) -> dict:
    rng = np.random.default_rng([seed, 11])
    tab = TS.simulate_study(m, seed, scenario, sigma_pf)
    half = np.asarray(tab["half"])
    miss = np.isnan(tab["onset"])
    tr_idx = np.flatnonzero((half == 1) & ~miss)
    t0 = time.time()
    rule = G.fit_all(G.view_of(tab, tr_idx), rng, B_gate, "perc", G.KAPPA, n_perm)
    out = {"scenario": scenario, "m": m, "seed": seed, "fit_s": round(time.time() - t0, 1), "fallback": rule["fallback"]}
    v60 = {s: [0] * len(G.HS) for s in tr["sym_types"]}
    tv60, ta60 = TS.true_value(tr, v60)
    forms = {}
    for form in G.FORMS:
        rf = G.rechoose(rule, form)
        if scenario == "S5":
            rf["choice"]["G"] = TS.s5_rule(tr)
        rec = {}
        for scoring in ("dr", "hajek", "dr_b7"):
            if scoring != "dr" and form != "perc":
                continue
            h = AN.h3_holdout(tab, rng, B_eval=B_eval, rule=rf, scoring=scoring, certify=(scoring == "dr"))
            rec[scoring] = {"claims": h["h3"]["claims"], "joint": h["h3"]["joint"],
                            "joint_by_delta": h["h3"]["joint_by_delta"], "joint_240": h["h3"]["joint_240_only"],
                            "wild_claims": {f"G_vs_{r}@{int(hh)}": h["h3"]["by_delta"][str(AN.DELTA)][f"G_vs_{r}"]["wild_p_claim"][j]
                                            for r in AN.H3_RIVALS for j, hh in enumerate(G.HS)},
                            "h3b": {f"G_vs_{r}": h["h3"]["by_delta"][str(AN.DELTA)][f"G_vs_{r}"]["p_claim"]
                                    for r in AN.H3B_RIVALS}}
            if "missing_bounds" in h["h3"]:
                rec[scoring]["stands_at_both_bounds"] = h["h3"]["stands_at_both_bounds"]
            if scoring == "dr":
                # coverage of policy values and H3 contrasts against the truth of the frozen rules
                cov = {}
                tv = {p: TS.true_value(tr, rf["choice"][p]) for p in G.POLICIES}
                for p in G.POLICIES:
                    est, ci = h["values"][p]["attainment"], h["values"][p]["ci"]
                    cov[p] = {"est": est, "true": tv[p][0].tolist(), "true_rate": tv[p][1].tolist(),
                              "covered": [_covered(ci[0][j], ci[1][j], tv[p][0][j]) for j in range(len(G.HS))]}
                con = {}
                for r in AN.H3_RIVALS:
                    c = h["h3"]["by_delta"][str(AN.DELTA)][f"G_vs_{r}"]
                    dYt = (tv["G"][0] - tv[r][0]).tolist()
                    dAt = (tv["G"][1] - tv[r][1]).tolist()
                    con[r] = {"dY": c["dY"], "dY_true": dYt, "dA": c["dA"], "dA_true": dAt,
                              "covY": [_covered(c["ciY"][0][j], c["ciY"][1][j], dYt[j]) for j in range(len(G.HS))],
                              "covA": [_covered(c["ciA"][0][j], c["ciA"][1][j], dAt[j]) for j in range(len(G.HS))]}
                rec["values"], rec["contrasts"] = cov, con
                rec["certification"] = {p: {k: v for k, v in c.items() if k != "cells"}
                                        for p, c in h["certification"].items()}
        # bound validity against the true loss (Section 9)
        bnd = {}
        for p in ("G", "B5", "B6", "B7"):
            U = G.ucb_table(rule, p, form)
            ch = rf["choice"][p]
            jc, sc, fc, nd = 0, 0, 0, 0
            for s, u in U.items():
                At = tr["A_sym"][s]
                for j in range(len(G.HS)):
                    Lt = At[0, j] - At[:, j]
                    ok = [Lt[i] <= u[i, j] + TOL_TRUTH for i in range(1, G.NA) if np.isfinite(u[i, j])]
                    jc += all(ok)
                    i = ch[s][j]
                    nd += 1
                    sc += (i == 0) or (Lt[i] <= (u[i, j] if np.isfinite(u[i, j]) else 0.0) + TOL_TRUTH)
                    fc += Lt[i] > G.KAPPA + TOL_TRUTH
            bnd[p] = {"joint_cov": jc / nd, "selected_cov": sc / nd, "false_cert": fc / nd, "n": nd}
        rec["bound"] = bnd
        rec["choice_G"] = {s: _arms_to_t(v) for s, v in rf["choice"]["G"].items()}
        forms[form] = rec
    out["forms"] = forms
    # tau_k(240) and H1a, cross-fitted outcome model (Section 6, RQ1)
    q = AN.rq1(tab, rng, B=B_eval)
    qr = AN.rq1(tab, rng, B=B_eval, refit=True)
    tau = {}
    for k, v in q["by_type"].items():
        t_true = float(tr["A"][k][0, 1] - tr["A"][k][G.NEVER, 1])
        lo, hi = v["ci_60"][0][1], v["ci_60"][1][1]
        wl, wh = v["tau_240_wild_ci"]
        tl, th = v["tau_240_cr1t_ci"]
        rl, rh = qr["by_type"][k]["ci_60"][0][1], qr["by_type"][k]["ci_60"][1][1]
        tau[k] = {"est": v["tau_60"][1], "true": t_true, "covered": _covered(lo, hi, t_true),
                  "covered_wild": _covered(wl, wh, t_true), "covered_cr1t": _covered(tl, th, t_true),
                  "covered_refit": _covered(rl, rh, t_true)}
    out["tau240"], out["h1a_holds"] = tau, q["h1a_holds"]
    # parameter recovery, convergence, no-effect rule; Kaplan-Meier versus never arm
    tps = true_params_by_sym(tr)
    if scenario == "S4":
        for s in tps:
            tps[s]["beta"] = 0.1 / 60.0
    fit = {}
    sym = np.asarray(tab["sym"])[tr_idx]
    for s, r in rule["model"]["per_sym"].items():
        f = r["fit"]
        e = {k: float(f["est"][k]) for k in ("mu", "beta", "sigma", "p_eff")}
        rec = {"est": e, "converged": bool(f.get("converged", True)), "boot_converged": r["boot_converged"],
               "peff_zero": bool(f["peff_zero"]), "true": tps.get(s), "no_effect_p": float(f["no_effect_p"])}
        if not f["peff_zero"] and "se_rest" in f:
            th, se = f["theta_rest"], f["se_rest"]
            names = ("mu", "beta", "sigma", "p_eff")
            tr_th = [tps[s]["mu"], tps[s]["beta"], math.log(tps[s]["sigma"]),
                     math.log(max(tps[s]["p_eff"], 1e-9) / max(1 - tps[s]["p_eff"], 1e-9))]
            rec["wald_cov"] = {nm: bool(np.isfinite(se[i]) and abs(th[i] - tr_th[i]) <= 1.96 * se[i])
                               for i, nm in enumerate(names)}
        idx = np.flatnonzero(sym == s)
        T, on = tab["T"][tr_idx][idx], tab["onset"][tr_idx][idx]
        km = REC.km_natural(on, [None if not np.isfinite(t) else t for t in T])
        nev = ~np.isfinite(T)
        rec["F0_240_km"] = float(1.0 - km(240.0))
        rec["F0_240_never"] = float(np.mean(on[nev] <= 240.0)) if nev.any() else float("nan")
        rec["F0_240_model"] = float(1.0 - REC.s0_pw(240.0, f["eta"]))
        rec["F0_240_true"] = float(tr["A_sym"][s][G.NEVER, 1])
        fit[s] = rec
    out["fit"] = fit
    out["total_s"] = round(time.time() - t0, 1)
    return out


def _parse_part(part):
    k, K = (int(x) for x in part.split("/"))
    return k, K


def cmd_run(a):
    sigma_pf = None
    if a.scenario == "S5":
        sigma_pf, gap = TS.calibrate_s5(delta=AN.DELTA)
        print(f"S5: sigma_pf = {sigma_pf:.4f}, fixed-rule gap at 240 s = {gap:.4f}", flush=True)
    tr = TS.truth(a.scenario, sigma_pf=sigma_pf)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k, K = _parse_part(a.part)
    f = out / f"t5v22_{a.scenario}_m{a.m}_part{k}of{K}.jsonl"
    seeds = [a.seed0 + i for i in range(a.n) if i % K == k - 1]
    with f.open("a") as fh:
        for sd in seeds:
            r = run_study(a.scenario, a.m, sd, tr, a.b_gate, a.b_eval, a.n_perm, sigma_pf)
            r.update({"b_gate": a.b_gate, "b_eval": a.b_eval, "n_perm": a.n_perm})
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{a.scenario} m={a.m} seed={sd} joint(perc)={r['forms']['perc']['dr']['joint']} "
                  f"{r['total_s']} s", flush=True)
    return 0


def cmd_time(a):
    sigma_pf = TS.calibrate_s5(delta=AN.DELTA)[0] if a.scenario == "S5" else None
    tr = TS.truth(a.scenario, sigma_pf=sigma_pf)
    t = time.time()
    r = run_study(a.scenario, a.m, a.seed0, tr, a.b_gate, a.b_eval, a.n_perm, sigma_pf)
    el = time.time() - t
    print(f"one study: {el:.0f} s (fit {r['fit_s']} s); B_gate={a.b_gate}, B_eval={a.b_eval}, n_perm={a.n_perm}")
    print(f"200 studies on one core: {200 * el / 3600:.1f} h")
    return 0


def summarise(rows: list) -> dict:
    """Aggregate per scenario and m: the Section 11 measures, with Monte Carlo SEs for shares."""
    def share(xs):
        xs = [bool(x) for x in xs]
        p = float(np.mean(xs)) if xs else float("nan")
        return {"p": p, "se": math.sqrt(p * (1 - p) / len(xs)) if xs else float("nan"), "n": len(xs)}

    out = {}
    for key in sorted({(r["scenario"], r["m"]) for r in rows}):
        rs = [r for r in rows if (r["scenario"], r["m"]) == key]
        s = {}
        for form in G.FORMS:
            dr = [r["forms"][form]["dr"] for r in rs]
            s[form] = {
                "joint_power": share([d["joint"] for d in dr]),
                "claims": {c: share([d["claims"][c] <= AN.ALPHA_H3 for d in dr]) for c in dr[0]["claims"]},
                "joint_240": share([d["joint_240"] for d in dr]),
                "bound": {p: {m_: float(np.mean([r["forms"][form]["bound"][p][m_] for r in rs]))
                              for m_ in ("joint_cov", "selected_cov", "false_cert")} for p in ("G", "B5", "B6", "B7")},
                "contrast_cov": {f"{rv}@{int(h)}": share([r["forms"][form]["contrasts"][rv]["covY"][j] for r in rs])
                                 for rv in AN.H3_RIVALS for j, h in enumerate(G.HS)},
                "value_cov": {p: [share([r["forms"][form]["values"][p]["covered"][j] for r in rs])["p"]
                                  for j in range(len(G.HS))] for p in G.POLICIES},
            }
        perc = [r["forms"]["perc"] for r in rs]
        s["hajek_joint_power"] = share([p["hajek"]["joint"] for p in perc])
        s["b7_scoring_joint_power"] = share([p["dr_b7"]["joint"] for p in perc])
        s["wild_joint_power"] = share([all(v <= AN.ALPHA_H3 for v in p["dr"]["wild_claims"].values()) for p in perc])
        types = sorted(rs[0]["tau240"])
        s["tau240"] = {k: {"cov": share([r["tau240"][k]["covered"] for r in rs]),
                           "cov_wild": share([r["tau240"][k]["covered_wild"] for r in rs]),
                           "cov_cr1t": share([r["tau240"][k]["covered_cr1t"] for r in rs]),
                           "cov_refit": share([r["tau240"][k]["covered_refit"] for r in rs]),
                           "bias": float(np.mean([r["tau240"][k]["est"] - r["tau240"][k]["true"] for r in rs]))}
                       for k in types}
        syms = sorted(rs[0]["fit"])
        s["fit"] = {}
        for sy in syms:
            fs = [r["fit"][sy] for r in rs if sy in r["fit"]]
            d = {"converged": share([f["converged"] for f in fs]), "peff_zero": share([f["peff_zero"] for f in fs]),
                 "km_gap_mean": float(np.mean([f["F0_240_km"] - f["F0_240_never"] for f in fs])),
                 "model_F0_bias": float(np.mean([f["F0_240_model"] - f["F0_240_true"] for f in fs]))}
            w = [f["wald_cov"] for f in fs if "wald_cov" in f]
            if w:
                d["wald_cov"] = {k: share([x[k] for x in w])["p"] for k in w[0]}
            s["fit"][sy] = d
        s["fallback_rate"] = share([bool(r["fallback"]) for r in rs])
        s["mean_study_s"] = float(np.mean([r["total_s"] for r in rs]))
        out[f"{key[0]}_m{key[1]}"] = s
    return out


def tau_method(summ: dict, m: int) -> tuple:
    """v2.2 amendment: the interval method for tau_k(240), chosen from TAU_METHODS before any real data. A method is
    eligible if its coverage is >= 0.93 for every type in every scenario of RULE_SCEN; among eligible methods the one
    whose mean coverage is closest to 0.95 is chosen (ties: the earlier in TAU_METHODS, so the protocol's session
    bootstrap wins a tie). Returns (method or None, {method: (min coverage, mean coverage)})."""
    stats = {}
    for meth in TAU_METHODS:
        covs = []
        for sc in RULE_SCEN:
            s = summ.get(f"{sc}_m{m}")
            if s is None:
                covs = []
                break
            covs += [v[TAU_KEY[meth]]["p"] for v in s["tau240"].values()]
        stats[meth] = (min(covs), float(np.mean(covs))) if covs else (float("nan"), float("nan"))
    ok = [mt for mt in TAU_METHODS if stats[mt][0] >= 0.93]
    if not ok:
        return None, stats
    return min(ok, key=lambda mt: (abs(stats[mt][1] - 0.95), TAU_METHODS.index(mt))), stats


def size_rule(summ: dict) -> dict:
    """Section 11 with the v2.2 amendments: the smallest m in {15, 20, 30} such that in every scenario S0-S4 and S6,
    joint H3 power >= 0.80, coverage of every H3 contrast >= 0.93, joint coverage of the chosen bound form >= 0.90,
    and some tau_k(240) interval method reaches coverage >= 0.93 (tau_method); and in S5 and S7 the type I error is
    <= 0.025 + 2 MC SE. The bound form: joint coverage >= 0.95 and closest to it, else closest to 0.95 (judged on
    S0 at the candidate m). Returns the decision and every check."""
    res = {"checks": {}, "m": None, "form": None, "tau_method": None}
    for m in MS:
        s0 = summ.get(f"S0_m{m}")
        if s0 is None:
            continue
        cov = {f: s0[f]["bound"]["G"]["joint_cov"] for f in G.FORMS}
        ok95 = [f for f in G.FORMS if cov[f] >= 0.95]
        form = min(ok95 or G.FORMS, key=lambda f: abs(cov[f] - 0.95))
        meth, tstats = tau_method(summ, m)
        fails = [] if meth else ["tau240: no interval method reaches 0.93 in every scenario"]
        for sc in RULE_SCEN:
            s = summ.get(f"{sc}_m{m}")
            if s is None:
                fails.append(f"{sc}: not run")
                continue
            if s[form]["joint_power"]["p"] < 0.80:
                fails.append(f"{sc}: joint power {s[form]['joint_power']['p']:.3f}")
            if min(v["p"] for v in s[form]["contrast_cov"].values()) < 0.93:
                fails.append(f"{sc}: contrast coverage")
            if s[form]["bound"]["G"]["joint_cov"] < 0.90:
                fails.append(f"{sc}: bound joint coverage {s[form]['bound']['G']['joint_cov']:.3f}")
        for sc in ("S5", "S7"):
            s = summ.get(f"{sc}_m{m}")
            if s is None:
                fails.append(f"{sc}: not run")
                continue
            t1 = s[form]["joint_power"]
            if t1["p"] > AN.ALPHA_H3 + 2 * t1["se"]:
                fails.append(f"{sc}: type I error {t1['p']:.3f}")
        res["checks"][m] = {"form": form, "bound_cov_S0": cov, "tau_method": meth, "tau_stats": tstats,
                            "fails": fails}
        if not fails and res["m"] is None:
            res["m"], res["form"], res["tau_method"] = m, form, meth
    return res


def cmd_rule(a):
    """Summarise every t5v22_*.jsonl under the given folders (several runs, e.g. m = 15 and m = 20, may be combined;
    a study seen twice, same scenario, m and seed, is counted once)."""
    seen, rows = set(), []
    for folder in a.out_all:
        for f in sorted(Path(folder).rglob("t5v22_*.jsonl")):
            for l in f.read_text().splitlines():
                if not l:
                    continue
                r = json.loads(l)
                key = (r["scenario"], r["m"], r["seed"], r.get("b_gate"), r.get("b_eval"))
                if key not in seen:
                    seen.add(key)
                    rows.append(r)
    summ = summarise(rows)
    dec = size_rule(summ)
    dec["n_studies"] = {k: sum(1 for r in rows if f"{r['scenario']}_m{r['m']}" == k) for k in summ}
    dec["bootstrap_sizes"] = sorted({(r.get("b_gate"), r.get("b_eval"), r.get("n_perm")) for r in rows})
    (Path(a.out_all[0]) / "t5v22_summary.json").write_text(json.dumps({"summary": summ, "rule": dec}, indent=1))
    print(json.dumps(dec, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("time", "run", "rule"))
    ap.add_argument("--scenario", default="S0", choices=TS.SCENARIOS)
    ap.add_argument("--m", type=int, default=15, choices=MS)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--b-gate", dest="b_gate", type=int, default=G.B_GATE)
    ap.add_argument("--b-eval", dest="b_eval", type=int, default=AN.B_EVAL)
    ap.add_argument("--n-perm", dest="n_perm", type=int, default=2000)
    ap.add_argument("--out", action="append", default=None,
                    help="output folder (run); folder(s) to summarise (rule); default runs_t5v22")
    a = ap.parse_args(argv)
    a.out_all = a.out or ["runs_t5v22"]
    a.out = a.out_all[0]
    return {"time": cmd_time, "run": cmd_run, "rule": cmd_rule}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
