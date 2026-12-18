"""Paper 2 main analysis (plan sections 18 to 21). Frozen with protocol_p2.yaml; run once, after all sessions.

    python testbed/p2_analyze.py runs_p2 [--agents agents.json]
writes runs_p2/analysis/p2_summary.txt and p2_summary.json. Every number comes from the stored session
artifacts (checked against SHA256SUMS.txt). Seeds, folds, bootstrap sizes and margins are fixed below.

What a policy may use: the symptom read from the scrubbed snapshot (pods not Ready) and the deadline H.
What the analyst may use: the fault type and the drawn fault duration d (random, pre-treatment, never
shown to a policy), as covariates of the doubly robust estimator only.

  Policies   G (gate), W (best fixed waiting time), A60 (always act at 60 s), N (never act), and any agent
             whose choices are given in --agents: {name: {episode_id: {"135": t, "240": t, "480": t}}},
             t one of 60, 120, ..., 420 or null (never). For each agent also "<name>+guard" (secondary,
             integration test): the agent's choice where the gate's evidence counts it safe (its bootstrap
             95% bound on the loss against acting at 60 s is at most KAPPA), else the gate's choice.
  Fitting    5 folds of sessions; G and W are fitted on 4 folds and applied to the 5th (cross-fitting).
  Scoring    doubly robust with the known propensity 1/8 and a per-type outcome model fitted on the
             other folds; session bootstrap (B_EVAL). Hajek (model-free) as the sensitivity analysis.
  RQ1        tau(type, H) = attainment(act at 60 s) - attainment(never); H1a per type: tau(135) > tau(480),
             one-sided bootstrap p, Holm over types; H1a holds if any type rejects. Labels are descriptive.
  RQ2        held-out (fold, symptom, arm, H) cells: share whose Wilson 95% interval contains the
             prediction; share of the gate's chosen cells whose held-out loss is within its 95% bound.
  RQ3        per H and rival R in {A60, W}: attainment(G) - attainment(R) > -DELTA and actions(G) <
             actions(R); claim p = max of the two one-sided bootstrap p; Holm over the six claims; the
             joint claim (all six) holds if every claim p <= 0.025 (intersection-union test).
  Secondary  time to recovery (censored at T_MAX), action cost (pods created after the action, restarts,
             failing probe rounds in the 120 s after the action), per policy (Hajek).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

H_GRID = np.arange(60, 601, 30)       # descriptive deadline curve only; the tested deadlines stay HS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from orion_pilot.p2_policy import (ARMS, D_HI, D_LO, HS, NEVER, choose, fit_params, model_free, model_hist,  # noqa: E402
                                   model_obs, model_p, model_pd)
from orion_pilot.p2_scrub import scrub, symptom_of  # noqa: E402
from orion_pilot.stats import wilson  # noqa: E402

SEED = 20261216
K = 5
B_GATE = 500
B_EVAL = 2000
KAPPA = 0.02
DELTA = 0.05
ALPHA = 0.05
T_MAX = 600.0
COST_WINDOW_S = 120.0
NA = len(ARMS)


# ---------------------------------------------------------------- loading
def _wall(iso: str | None) -> float | None:
    if not iso:
        return None
    return datetime.strptime(iso[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def episode_row(r: dict) -> dict:
    """One stored episode record -> one row. T4/T4b records (arm action / no_action) map to 60 s / never."""
    if "action_at_s" in r:
        at = r["action_at_s"]
    else:
        at = 60 if r["arm"] == "action" else None
    act = next((e for e in r.get("events", []) if e["event"] == "action"), None)
    s = (r.get("summary") or {}).get("p2") or {}
    snap = (r.get("snapshot") or {}).get("items")
    sym = symptom_of(scrub(r["snapshot"], r["t0_wall"])["objects"]) if snap else None
    pods_new = restarts = bad_after = None
    if act is not None:
        aw = act["wall"]
        if "pods_end" in r:
            pods_new = sum(1 for p in r["pods_end"] if (p.get("created_wall") or _wall(p.get("created")) or 0) > aw)
            restarts = sum(p.get("restarts") or 0 for p in r["pods_end"])
        bad_after = sum(1 for t, ok, _ in r.get("samples", []) if act["t"] <= t < act["t"] + COST_WINDOW_S and not ok)
    rs = s.get("recovery_start_s")
    return {"episode_id": r["episode_id"], "session": r["session"], "role": r["role"], "run": r["run"],
            "valid": bool(r.get("valid")), "action_at_s": at, "d": r.get("fault_duration_s"),
            "acted": bool(r.get("action_taken")), "t_action": act["t"] if act else None,
            "rs": float(rs) if rs is not None else math.inf,
            "by": {h: (s.get("recovered_by") or {}).get(str(h)) for h in HS}, "symptom": sym,
            "pods_new": pods_new, "restarts": restarts, "bad_rounds_after_action": bad_after}


def load(folder: Path) -> list:
    sums = dict(reversed(l.split()) for l in (folder / "SHA256SUMS.txt").read_text().splitlines() if l.strip())
    rows = []
    for name, digest in sorted(sums.items()):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"checksum mismatch: {name}")
        z = zipfile.ZipFile(io.BytesIO(raw))
        for n in z.namelist():
            base = n.rsplit("/", 1)[-1]
            if base.startswith("s") and "-" in base and base.endswith(".json") and not base.startswith("session"):
                rows.append(episode_row(json.loads(z.read(n))))
    return sorted(rows, key=lambda r: r["episode_id"])


def table(rows: list) -> dict:
    """Valid study episodes with an outcome, as arrays."""
    use = [r for r in rows if r["role"] == "study" and r["valid"] and r["d"] is not None
           and all(r["by"][h] is not None for h in HS)]
    arm_of = {a: i for i, a in enumerate(ARMS)}
    types = sorted({r["run"] for r in use})
    return {"episode_id": [r["episode_id"] for r in use],
            "types": types, "cls": np.array([types.index(r["run"]) for r in use], int),
            "symptom": [r["symptom"] or "unknown" for r in use],
            "ai": np.array([arm_of[NEVER if r["action_at_s"] is None else float(r["action_at_s"])] for r in use], int),
            "a": np.array([NEVER if r["action_at_s"] is None else float(r["action_at_s"]) for r in use]),
            "d": np.array([float(r["d"]) for r in use]), "rs": np.array([r["rs"] for r in use]),
            "acted": np.array([r["acted"] for r in use], bool),
            "t": np.array([np.nan if r["t_action"] is None else r["t_action"] for r in use]),
            "Y": np.array([[bool(r["by"][h]) for h in HS] for r in use], float),
            "session": np.array([r["session"] for r in use], int),
            "pods_new": np.array([np.nan if r["pods_new"] is None else r["pods_new"] for r in use]),
            "restarts": np.array([np.nan if r["restarts"] is None else r["restarts"] for r in use]),
            "bad_after": np.array([np.nan if r["bad_rounds_after_action"] is None else r["bad_rounds_after_action"]
                                   for r in use])}


# ---------------------------------------------------------------- analysis
def _rows(T, idx):
    return {"a": T["a"][idx], "d": T["d"][idx], "rs": T["rs"][idx], "acted": T["acted"][idx], "t": T["t"][idx]}


def _holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def analyze(T: dict, seed: int = SEED, agents: dict | None = None, b_gate: int = B_GATE, b_eval: int = B_EVAL,
            dweight: np.ndarray | None = None, primary: str = "hist") -> dict:
    rng = np.random.default_rng(seed)
    n = len(T["d"])
    sess_ids = np.unique(T["session"])
    S = len(sess_ids)
    sidx = np.searchsorted(sess_ids, T["session"])
    fold = rng.permutation(S)[sidx] % K
    present = np.array([np.any(T["ai"] == i) for i in range(NA)])
    syms = sorted(set(T["symptom"]))
    sym = np.array([syms.index(s) for s in T["symptom"]])
    choiceG = np.zeros((K, len(syms), len(HS)), int)
    okG = np.zeros((K, len(syms), len(HS), NA), bool)
    okG[:, :, :, 0] = True                              # acting at 60 s is always allowed
    choiceW = np.zeros((K, len(HS)), int)
    choiceX = {nm: np.zeros((K, len(syms), len(HS)), int) for nm in ("hist", "obs", "design")}
    choiceE = np.zeros((K, len(syms), len(HS)), int)
    tw = np.ones(n) if dweight is None else np.asarray(dweight, float)   # transport weights g(d)/u(d), mean 1
    boundG = np.full((K, len(syms), len(HS)), np.nan)
    mY = np.zeros((n, NA, len(HS)))
    mA = np.zeros((n, NA))
    calib, gate_cells = [], []
    for f in range(K):
        tr = fold != f
        tr_s = np.unique(sidx[tr])
        cnt = rng.multinomial(len(tr_s), np.ones(len(tr_s)) / len(tr_s), b_gate).astype(float)
        pool_P, pool_R = [], []
        for k in range(len(syms)):
            idx = np.where(tr & (sym == k))[0]
            te = np.where((~tr) & (sym == k))[0]
            if len(idx) == 0:
                choiceG[f, k] = choiceE[f, k] = 0               # symptom never seen in training: act at 60 s
                for nm in choiceX:
                    choiceX[nm][f, k] = 0
                continue
            w = cnt[:, np.searchsorted(tr_s, sidx[idx])] * tw[idx][None, :]
            rr, dd, w0 = _rows(T, idx), T["d"][idx], tw[idx][None, :]
            fams = {"hist": (model_hist(fit_params(rr, w), dd, w), model_hist(fit_params(rr, w0), dd, w0)),
                    "obs": (model_obs(rr, w), model_obs(rr, w0)),
                    "design": (model_p(*fit_params(rr, w)), model_p(*fit_params(rr, w0)))}
            (Pb, _), (P0, R0) = fams[primary]
            choiceG[f, k], okG[f, k] = choose(Pb, None, P0[0], R0[0], KAPPA, allowed=present, return_ok=True)
            for nm, (bb, pp) in fams.items():                # the other two gates, reported rows
                choiceX[nm][f, k] = choose(bb[0], None, pp[0][0], pp[1][0], KAPPA, allowed=present)
            # model-free rival E: per symptom, the latest arm whose empirical training attainment is within KAPPA
            # of acting at 60 s (point estimates, no model, no bound)
            Pe, Re = model_free(_rows(T, idx), T["Y"][idx], tw[idx])
            have = present & np.isfinite(Pe[0, :, 0]) & np.isfinite(Re[0])
            choiceE[f, k] = choose(np.nan_to_num(Pe), None, None, np.nan_to_num(Re[0], nan=1.0), KAPPA, q=0.5, allowed=have)
            for j in range(len(HS)):
                i = choiceG[f, k, j]
                boundG[f, k, j] = float(np.quantile(Pb[:, 0, j] - Pb[:, i, j], 0.95)) if i else 0.0
                gate_cells.append((f, k, j, int(i)))
            pool_P.append(Pb); pool_R.append(R0[0])
            for i in range(NA):
                sel = te[T["ai"][te] == i]
                for j in range(len(HS)):
                    if len(sel):
                        calib.append((float(P0[0][i, j]), int(T["Y"][sel, j].sum()), int(len(sel))))
        if pool_P:
            choiceW[f] = choose(np.mean(pool_P, axis=0), None, None, np.mean(pool_R, axis=0), KAPPA, allowed=present)
        for c in range(len(T["types"])):
            idx = np.where(tr & (T["cls"] == c))[0]
            te = np.where((~tr) & (T["cls"] == c))[0]
            if len(te):
                mY[te], mA[te] = model_pd(fit_params(_rows(T, idx)), T["d"][te])

    pol = {"G": choiceG[fold, sym, :], "W": choiceW[fold, :], "A60": np.zeros((n, len(HS)), int),
           "N": np.full((n, len(HS)), NA - 1), "E": choiceE[fold, sym, :]}
    for nm, ch in choiceX.items():
        if nm != primary:
            pol["G_" + nm] = ch[fold, sym, :]
    arm_index = {a: i for i, a in enumerate(ARMS)}
    for name, ch in (agents or {}).items():
        pol[name] = np.array([[arm_index[NEVER if ch[e][str(h)] is None else float(ch[e][str(h)])] for h in HS]
                              for e in T["episode_id"]], int)
        safe = okG[fold[:, None], sym[:, None], np.arange(len(HS))[None, :], pol[name]]
        pol[name + "+guard"] = np.where(safe, pol[name], choiceG[fold, sym, :])
    rows_, hcol = np.arange(n)[:, None], np.arange(len(HS))[None, :]
    ACT = T["acted"].astype(float)[:, None] * np.ones((1, len(HS)))
    cY, cA, mt = {}, {}, {}
    for p, arm in pol.items():
        m_ = (T["ai"][:, None] == arm).astype(float)
        hy, ha = mY[rows_, arm, hcol], mA[rows_, arm]
        cY[p], cA[p], mt[p] = hy + NA * m_ * (T["Y"] - hy), ha + NA * m_ * (ACT - ha), m_

    types = T["types"]
    ntyp = len(types)

    def values(we):
        out = {}
        if any(we[T["cls"] == c].sum() == 0 for c in range(ntyp)):
            nanv = np.full(len(HS), np.nan)
            return {p: (nanv, nanv, nanv, nanv) for p in pol}
        for p in pol:
            vy = np.zeros(len(HS)); va = np.zeros(len(HS)); hy = np.zeros(len(HS)); ha = np.zeros(len(HS))
            for c in range(ntyp):
                wc = (T["cls"] == c)[:, None] * we[:, None]
                vy += (wc * cY[p]).sum(0) / wc.sum(0); va += (wc * cA[p]).sum(0) / wc.sum(0)
                wm = wc * mt[p]
                s = np.maximum(wm.sum(0), 1e-12)
                hy += (wm * T["Y"]).sum(0) / s; ha += (wm * ACT).sum(0) / s
            out[p] = (vy / ntyp, va / ntyp, hy / ntyp, ha / ntyp)
        return out

    est = values(tw)
    bw = rng.multinomial(S, np.ones(S) / S, b_eval).astype(float)[:, sidx] * tw[None, :]
    boots = [values(bw[b]) for b in range(b_eval)]
    res = {"n_episodes": n, "n_sessions": S, "types": types, "symptoms": syms,
           "arms_present": [ARMS[i] if ARMS[i] < NEVER else None for i in range(NA) if present[i]],
           "seed": seed, "b_gate": b_gate, "b_eval": b_eval, "kappa": KAPPA, "delta": DELTA,
           "choice_G": {syms[k]: [[ARMS[i] if ARMS[i] < NEVER else None for i in choiceG[f, k]] for f in range(K)]
                        for k in range(len(syms))},
           "choice_W": [[ARMS[i] if ARMS[i] < NEVER else None for i in choiceW[f]] for f in range(K)],
           "choice_E": {syms[k]: [[ARMS[i] if ARMS[i] < NEVER else None for i in choiceE[f, k]] for f in range(K)]
                        for k in range(len(syms))},
           "primary_gate": primary,
           "choice_other_gates": {nm: {syms[k]: [[ARMS[i] if ARMS[i] < NEVER else None for i in ch[f, k]] for f in range(K)]
                                       for k in range(len(syms))} for nm, ch in choiceX.items() if nm != primary},
           "transport_ess": float(tw.sum() ** 2 / (tw ** 2).sum()),
           "policies": {p: {"attainment_dr": est[p][0].tolist(), "actions_dr": est[p][1].tolist(),
                            "attainment_hajek": est[p][2].tolist(), "actions_hajek": est[p][3].tolist()} for p in pol}}

    def comp(x, y, kind):
        iy, ia = (0, 1) if kind == "dr" else (2, 3)
        dy = np.array([b[x][iy] - b[y][iy] for b in boots]); da = np.array([b[x][ia] - b[y][ia] for b in boots])
        ok = np.isfinite(dy).all(1) & np.isfinite(da).all(1)       # a draw that lost a whole fault type is skipped
        dy, da = dy[ok], da[ok]
        p_ni = (dy <= -DELTA).mean(0); p_few = (da >= 0).mean(0)
        return {"dY": (est[x][iy] - est[y][iy]).tolist(), "ciY": np.quantile(dy, [0.025, 0.975], axis=0).tolist(),
                "dA": (est[x][ia] - est[y][ia]).tolist(), "ciA": np.quantile(da, [0.025, 0.975], axis=0).tolist(),
                "boot_draws_used": int(ok.sum()),
                "p_noninferior": p_ni.tolist(), "p_fewer": p_few.tolist(), "p_claim": np.maximum(p_ni, p_few).tolist()}

    rq3 = {}
    for kind in ("dr", "hajek"):
        rq3[kind] = {f"G_vs_{r}": comp("G", r, kind) for r in pol if r not in ("G", "N")}
        rq3[kind].update({f"{r}_vs_{r[:-6]}": comp(r, r[:-6], kind) for r in pol if r.endswith("+guard")})
    claims = {f"G_vs_{r}@{h}": rq3["dr"][f"G_vs_{r}"]["p_claim"][j] for r in ("A60", "W") for j, h in enumerate(HS)}
    rq3["holm"] = _holm(claims)
    rq3["joint_all_six"] = bool(all(p <= ALPHA / 2 for p in claims.values()))
    res["rq3"] = rq3

    # RQ1
    t60 = mY[:, 0, :] + NA * (T["ai"] == 0)[:, None] * (T["Y"] - mY[:, 0, :])
    tnv = mY[:, -1, :] + NA * (T["ai"] == NA - 1)[:, None] * (T["Y"] - mY[:, -1, :])
    ti = t60 - tnv
    rq1, h1p = {}, {}
    for c, name in enumerate(types):
        mk = T["cls"] == c
        e = (tw[mk][:, None] * ti[mk]).sum(0) / tw[mk].sum()
        bt = np.array([(bw[b][mk][:, None] * ti[mk]).sum(0) / bw[b][mk].sum() for b in range(b_eval) if bw[b][mk].sum() > 0])
        lo, hi = np.quantile(bt, [0.025, 0.975], axis=0)
        lab = ["irrelevant" if (l >= -0.1 and u <= 0.1) else "helps" if l > 0.1 else "undetermined" for l, u in zip(lo, hi)]
        rq1[name] = {"tau": e.tolist(), "ci": [lo.tolist(), hi.tolist()], "label": lab}
        h1p[name] = float((bt[:, 0] - bt[:, -1] <= 0).mean())
    h1 = _holm(h1p)
    res["rq1"] = {"by_type": rq1, "h1a_p": h1p, "h1a_holm": h1, "h1a_holds": bool(any(p <= ALPHA for p in h1.values()))}

    # RQ2
    inside = [wilson(y, m)[0] <= p <= wilson(y, m)[1] for p, y, m in calib]
    within = []
    for f, k, j, i in gate_cells:
        te = (fold == f) & (sym == k)
        if te.sum() and i:
            loss = (t60[te, j] - (mY[te, i, j] + NA * (T["ai"][te] == i) * (T["Y"][te, j] - mY[te, i, j]))).mean()
            within.append(bool(loss <= boundG[f, k, j]))
    lo, hi = wilson(int(sum(inside)), len(inside)) if inside else (None, None)
    res["rq2"] = {"cells": len(inside), "share_inside": float(np.mean(inside)) if inside else None,
                  "share_inside_ci": [lo, hi], "gate_cells_waiting": len(within),
                  "share_loss_within_bound": float(np.mean(within)) if within else None}

    # secondary (Hajek within type, averaged over types)
    sec = {}
    for p in pol:
        row = {}
        for nm, x in (("time_to_recovery_s", np.minimum(T["rs"], T_MAX)), ("pods_new", T["pods_new"]),
                      ("restarts", T["restarts"]), ("bad_rounds_after_action", T["bad_after"])):
            vals = []
            for j in range(len(HS)):
                per = []
                for c in range(ntyp):
                    sel = (T["cls"] == c) & (mt[p][:, j] > 0)
                    xs = x[sel] if nm == "time_to_recovery_s" else np.nan_to_num(x[sel], nan=0.0)  # no action, no cost
                    if len(xs):
                        per.append(float(np.mean(xs)))
                vals.append(float(np.mean(per)) if per else None)
            row[nm] = vals
        sec[p] = row
    res["secondary"] = sec

    # descriptive, not tested: per fault type, the share of each policy's incidents that got an action (DR point),
    # and per arm the weighted share recovered by each deadline on a grid (Hajek), read from recovery times
    res["actions_by_type"] = {p: {types[c]: [float(((T["cls"] == c) * tw * cA[p][:, j]).sum() / ((T["cls"] == c) * tw).sum())
                                             for j in range(len(HS))] for c in range(ntyp)} for p in pol}
    curve = {}
    for c in range(ntyp):
        row = {}
        for i in range(NA):
            sel = (T["cls"] == c) & (T["ai"] == i)
            if sel.sum():
                ww = tw[sel]
                row[str(ARMS[i]) if ARMS[i] < NEVER else "never"] = [float((ww * (T["rs"][sel] <= h)).sum() / ww.sum())
                                                                     for h in H_GRID]
        curve[types[c]] = row
    res["deadline_curve"] = {"H_grid": H_GRID.tolist(), "by_type": curve}
    return res


def report(res: dict) -> str:
    L = [f"Paper 2 main analysis: {res['n_episodes']} study episodes, {res['n_sessions']} sessions, types {res['types']}",
         f"seed {res['seed']}, folds {K}, gate bootstrap {res['b_gate']}, evaluation bootstrap {res['b_eval']}, "
         f"kappa {res['kappa']}, delta {res['delta']}; arms present {res['arms_present']}",
         "", "Policies (DR attainment / actions per incident at H = 135, 240, 480):"]
    for p, v in res["policies"].items():
        L.append(f"  {p:6} att {[round(x, 3) for x in v['attainment_dr']]}  act {[round(x, 3) for x in v['actions_dr']]}"
                 f"   (Hajek att {[round(x, 3) for x in v['attainment_hajek']]})")
    L.append("\nGate's choice per symptom (rows = folds; H = 135, 240, 480):")
    for s, ch in res["choice_G"].items():
        L.append(f"  {s}: {ch}")
    L.append(f"  waiting rule W: {res['choice_W']}")
    L.append(f"  primary gate model: {res['primary_gate']}; transport effective sample size {res['transport_ess']:.1f}")
    for nm, chs in res["choice_other_gates"].items():
        L.append(f"  reported gate G_{nm}: { {s_: c[0] for s_, c in chs.items()} } (fold 1)")
    L.append(f"  model-free rule E: { {s_: c[0] for s_, c in res['choice_E'].items()} } (fold 1)")
    L.append("\nRQ3 (DR): difference G - rival; claim = non-inferior attainment AND fewer actions")
    for k, v in res["rq3"]["dr"].items():
        L.append(f"  {k:12} dY {[round(x, 3) for x in v['dY']]} CI {[[round(x, 3) for x in c] for c in v['ciY']]}"
                 f" | dA {[round(x, 3) for x in v['dA']]} CI {[[round(x, 3) for x in c] for c in v['ciA']]}"
                 f" | claim p {[round(x, 4) for x in v['p_claim']]}")
    L.append(f"  Holm-adjusted claim p: { {k: round(v, 4) for k, v in res['rq3']['holm'].items()} }")
    L.append(f"  joint claim (all six at one-sided 2.5%): {res['rq3']['joint_all_six']}")
    L.append("  Hajek sensitivity:")
    for k, v in res["rq3"]["hajek"].items():
        L.append(f"    {k:12} dY {[round(x, 3) for x in v['dY']]} dA {[round(x, 3) for x in v['dA']]} claim p {[round(x, 4) for x in v['p_claim']]}")
    L.append("\nRQ1: tau = attainment(act at 60 s) - attainment(never), DR, 95% CI; label (descriptive)")
    for t, v in res["rq1"]["by_type"].items():
        L.append(f"  {t:4} " + "  ".join(f"H{h}: {v['tau'][j]:.3f} [{v['ci'][0][j]:.3f}, {v['ci'][1][j]:.3f}] {v['label'][j]}"
                                         for j, h in enumerate(HS)))
    L.append(f"  H1a tau(135) > tau(480): Holm p { {k: round(v, 4) for k, v in res['rq1']['h1a_holm'].items()} }; holds: {res['rq1']['h1a_holds']}")
    r2 = res["rq2"]
    L.append(f"\nRQ2: {r2['cells']} held-out cells, share with the prediction inside the Wilson 95% CI {r2['share_inside']}"
             f" (CI {r2['share_inside_ci']}); gate cells that wait: {r2['gate_cells_waiting']}, share with held-out loss"
             f" within the 95% bound {r2['share_loss_within_bound']}")
    L.append("\nSecondary (Hajek; H = 135, 240, 480):")
    for p, v in res["secondary"].items():
        L.append(f"  {p:6} " + "; ".join(f"{k} {[None if x is None else round(x, 2) for x in xs]}" for k, xs in v.items()))
    L.append("\nActions per incident by fault type (DR; descriptive):")
    for p, v in res["actions_by_type"].items():
        L.append(f"  {p:10} " + "; ".join(f"{t} {[round(x, 2) for x in xs]}" for t, xs in v.items()))
    L.append(f"\nDeadline curve (Hajek share recovered by H, per arm; H grid {res['deadline_curve']['H_grid'][0]}"
             f"..{res['deadline_curve']['H_grid'][-1]} s) is in the JSON output.")
    return "\n".join(L) + "\n"


def transport_weights(d: np.ndarray, edges, mass) -> tuple[np.ndarray, float]:
    """Weights g(d)/u(d), mean 1, that re-weight the study (fault duration d uniform on D_LO..D_HI s by design) to
    a target duration distribution given as a histogram: bin edges in seconds and the mass in each bin. Within a
    bin the target is taken as flat. Mass outside D_LO..D_HI cannot be reached by re-weighting; its share is
    returned so the report can say how much of the target the transported numbers leave out. Valid only if the
    target incidents differ from the study's in their durations alone."""
    edges, mass = np.asarray(edges, float), np.asarray(mass, float)
    if len(edges) != len(mass) + 1 or np.any(np.diff(edges) <= 0) or np.any(mass < 0) or mass.sum() <= 0:
        raise ValueError("edges must rise, one more edge than masses, masses non-negative and not all zero")
    mass = mass / mass.sum()
    lo, hi = np.clip(edges[:-1], D_LO, D_HI), np.clip(edges[1:], D_LO, D_HI)
    inside = mass * (hi - lo) / np.diff(edges)
    outside = float(1.0 - inside.sum())
    if inside.sum() <= 0:
        raise ValueError("the target puts no mass inside the study's duration range")
    dens = np.where(hi > lo, inside / np.maximum(hi - lo, 1e-12), 0.0) / inside.sum()   # target density, renormalised
    b = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(mass) - 1)
    w = dens[b] * (D_HI - D_LO)                                                         # u(d) = 1 / (D_HI - D_LO)
    if w.sum() <= 0:
        raise ValueError("no study episode falls where the target has mass")
    return w / w.mean(), outside


def main() -> int:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ROOT / "runs_p2"
    agents = None
    if "--agents" in sys.argv:
        agents = json.loads(Path(sys.argv[sys.argv.index("--agents") + 1]).read_text())
    T = table(load(folder))
    res = analyze(T, agents=agents)
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    txt = report(res)
    (out / "p2_summary.txt").write_text(txt)
    (out / "p2_summary.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n")
    print(txt)
    if "--transport" in sys.argv:                 # JSON: {"<target name>": {"edges": [...], "mass": [...], "source": "..."}}
        targets = json.loads(Path(sys.argv[sys.argv.index("--transport") + 1]).read_text())
        for name, tg in targets.items():
            w, outside = transport_weights(T["d"], tg["edges"], tg["mass"])
            rt = analyze(T, agents=agents, dweight=w)
            rt["transport"] = {"target": name, "source": tg.get("source"), "mass_outside_study_range": outside}
            tt = (f"TRANSPORTED to target {name} (source: {tg.get('source')}); share of target mass outside "
                  f"{D_LO}-{D_HI} s, not covered: {outside:.3f}\n\n" + report(rt))
            (out / f"p2_transport_{name}.txt").write_text(tt)
            (out / f"p2_transport_{name}.json").write_text(json.dumps(rt, indent=1, sort_keys=True, default=float) + "\n")
            print(tt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
