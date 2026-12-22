"""Paper 2, protocol v2.1: the main analysis (Sections 5-7, 9, 10). Separate from testbed/p2_analyze.py.

Input: an analysis table (dict of column arrays, one row per study episode), from real episode files or
from p2v21_truthsim.simulate_study. Columns:
  episode_id, session, half (1 = training, 2 = evaluation; pre-registered), block, type, sym (symptom),
  T (assigned action time; inf = never), a (executed action time; nan if no action ran), acted,
  onset (recovery onset on the probe grid; inf if none by 480 s; nan if missing), Y (n x 3: onset <= H for
  H = 135, 240, 480 s; nan if missing), d (drawn fault duration; analyst only), manifested, infra, sys_fail.

Targets (Section 7): H3 on frozen policies fitted on half 1 and scored once on half 2 (confirmatory);
cross-fitted values over 5 folds of whole sessions for RQ1, RQ2, RQ4 (secondary).

Every value uses the doubly robust estimator with the known arm probability e = 1/8:
  V(pi) = mean_i [ m(pi(h_i), x_i) + 1{A_i = pi(h_i)} / e * (Y_i - m(A_i, x_i)) ]
averaged within each fault type, then over types with equal weight. The outcome model m is the analyst's
mechanistic two-clock model per type, which may use d (Section 7). It is copied here from this chat's 15 Dec
working copy of p2_policy.py (fit_params, model_pd), so that this module does not depend on the existing
Paper 2 code.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import kendalltau, norm

from orion_pilot import p2v21_gate as G

ARMS, NA, NEVER, HS = G.ARMS, G.NA, G.NEVER, G.HS
E = 1.0 / 8.0
K = 5
B_EVAL = 2000
DELTA = 0.05
DELTAS = (0.02, 0.05, 0.10)
ALPHA_H3 = 0.025
ALPHA = 0.05
SEED_FOLDS = 20261216
D_LO, D_HI = 90, 510
CURE_MARGIN = 5.0
H3_RIVALS = ("B2", "B3")
H3B_RIVALS = ("B4", "B5", "B6", "B7")
ACTING = ("G", "B2", "B3", "B4", "B5", "B6", "B7")


# ---------------------------------------------------------------- outcome-state codes (Section 5)
def outcome_code(manifested: bool, infra: bool, sys_fail: bool, acted: bool, onset: float) -> str:
    """Exactly one code per episode: NM, INF, SYS, R-A, R-NA, F-A, F-NA."""
    if not manifested:
        return "NM"
    if infra:
        return "INF"
    if sys_fail and acted:
        return "SYS"
    rec = onset is not None and math.isfinite(onset) and onset <= 480.0
    return ("R-" if rec else "F-") + ("A" if acted else "NA")


def code_table(tab: dict) -> dict:
    codes = [outcome_code(bool(m), bool(i), bool(s), bool(a), float(o) if o == o else math.nan)
             for m, i, s, a, o in zip(tab["manifested"], tab["infra"], tab["sys_fail"], tab["acted"], tab["onset"])]
    ai = G.arm_index(tab["T"])
    out = {}
    for c in ("NM", "R-NA", "R-A", "F-NA", "F-A", "INF", "SYS"):
        out[c] = [int(np.sum((np.array(codes) == c) & (ai == i))) for i in range(NA)]
    return {"codes": codes, "per_arm": out}


# ---------------------------------------------------------------- analyst outcome model (two-clock, uses d)
def om_fit(T, d, onset, acted, t) -> tuple:
    """Per-type point estimates: lag L after the fault ends (never arm), log restart time (actions that
    recovered before the fault ended), share of actions that cure, action delay. Copied from v1 fit_params
    (15 Dec), with never coded as inf and onset censored at 480 s."""
    T, d, rs, acted, t = (np.asarray(x, float) for x in (T, d, onset, acted, t))
    acted = acted.astype(bool)
    fin = np.isfinite(rs)
    mL = ~np.isfinite(T) & fin
    L = rs[mL] - d[mL]
    mR = acted & fin & (rs < d - CURE_MARGIN)
    lR = np.log(np.maximum(rs[mR] - t[mR], 1e-3))
    mE = acted & (d - np.nan_to_num(t, nan=0.0) > 120)
    cured = fin[mE] & (rs[mE] < d[mE] - CURE_MARGIN)
    dl = t[acted] - T[acted]
    muL = float(np.mean(L)) if len(L) else 0.0
    sdL = max(float(np.std(L, ddof=1)) if len(L) > 1 else 0.0, 1.0)
    mulR = float(np.mean(lR)) if len(lR) else math.log(60.0)
    sdlR = max(float(np.std(lR, ddof=1)) if len(lR) > 1 else 0.0, 0.02)
    pe = float(np.mean(cured)) if len(cured) else 1.0
    dly = float(np.mean(dl)) if len(dl) else 2.0
    sdd = max(float(np.std(dl, ddof=1)) if len(dl) > 1 else 0.0, 0.3)
    return muL, sdL, mulR, sdlR, pe, dly, sdd


def _cure_cdf(x, mulogR, sdlogR, delay, sdd):
    mR = math.exp(mulogR + sdlogR ** 2 / 2)
    vR = (math.exp(sdlogR ** 2) - 1) * math.exp(2 * mulogR + sdlogR ** 2)
    return norm.cdf((x - delay - mR) / math.sqrt(vR + sdd ** 2))


def om_predict(params, d) -> tuple:
    """m(arm, d) for Y_H (n, NA, 3) and for 'action executed' (n, NA). Copied from v1 model_pd (15 Dec)."""
    muL, sdL, mulogR, sdlogR, peff, delay, sdd = params
    d = np.asarray(d, float)
    P = np.zeros((len(d), NA, len(HS)))
    Ra = np.zeros((len(d), NA))
    FH = np.stack([norm.cdf((h - d - muL) / sdL) for h in HS], axis=1)
    for i, a in enumerate(ARMS):
        if not math.isfinite(a):
            P[:, i, :] = FH
            continue
        Ra[:, i] = 1.0 - norm.cdf((a + delay - d - muL) / sdL)
        for j, h in enumerate(HS):
            P[:, i, j] = FH[:, j] + (1.0 - FH[:, j]) * peff * float(_cure_cdf(h - a, mulogR, sdlogR, delay, sdd))
    return P, Ra


def om_fit_predict(tab, tr_idx, te_idx):
    """Fit m per type on tr_idx rows (complete cases), predict for te_idx rows."""
    mY = np.zeros((len(te_idx), NA, len(HS)))
    mA = np.zeros((len(te_idx), NA))
    typ = np.asarray(tab["type"])
    ok = ~np.isnan(tab["onset"])
    for k in np.unique(typ[te_idx]):
        tr = tr_idx[(typ[tr_idx] == k) & ok[tr_idx]]
        te = np.flatnonzero(typ[te_idx] == k)
        par = om_fit(tab["T"][tr], tab["d"][tr], tab["onset"][tr], tab["acted"][tr], tab["a"][tr])
        mY[te], mA[te] = om_predict(par, tab["d"][te_idx[te]])
    return mY, mA


# ---------------------------------------------------------------- doubly robust scores and values
def dr_scores(Y, acted, ai, pol, mY, mA):
    """Per-episode DR contributions for attainment (n, 3) and action rate (n, 3) of a policy whose chosen arm
    indices are pol (n, 3). The correction is non-zero only where the observed arm equals the policy's."""
    n = len(ai)
    r, h = np.arange(n)[:, None], np.arange(len(HS))[None, :]
    match = (ai[:, None] == pol).astype(float)
    hy = mY[r, pol, h]
    hy_obs = mY[r, ai[:, None] * np.ones((1, len(HS)), int), h]
    ha = mA[r, pol]
    ha_obs = mA[np.arange(n), ai][:, None]
    act = np.asarray(acted, float)[:, None]
    cy = hy + match / E * (np.nan_to_num(Y) - hy_obs)
    ca = ha + match / E * (act - ha_obs)
    return cy, ca


def typed_mean(x, typ, w=None):
    """Mean within each type, then over types (equal weight). x: (n, ...); w: (n,) or (B, n) weights."""
    types = np.unique(typ)
    if w is None:
        return np.mean([x[typ == k].mean(0) for k in types], axis=0)
    w = np.atleast_2d(w)
    out = []
    for k in types:
        m = typ == k
        ws = w[:, m]
        out.append(np.tensordot(ws, x[m], axes=(1, 0)) / np.maximum(ws.sum(1), 1e-12).reshape(-1, *([1] * (x.ndim - 1))))
    return np.mean(out, axis=0)


def boot_weights(sessions, rng, B):
    return G.session_boot_weights(sessions, rng, B)


def wild_weights(sessions, rng, B):
    """Rademacher weights per session, mapped to episodes: (B, n)."""
    ids = np.unique(sessions)
    r = rng.choice([-1.0, 1.0], size=(B, len(ids)))
    return r[:, np.searchsorted(ids, sessions)]


# ---------------------------------------------------------------- H3: frozen policies on the evaluation half
def _policy_arms(rule, syms):
    return {p: G.apply_rule(rule, p, syms) for p in G.POLICIES}


def h3_holdout(tab: dict, rng, B_gate=G.B_GATE, B_eval=B_EVAL, form="perc", kappa=G.KAPPA, n_perm=2000,
               b7_ridge=G.B7_RIDGE, rule=None, scoring="dr", certify=True) -> dict:
    """Confirmatory H3 (Sections 6-7). Policies and the outcome model are fitted on half 1, frozen, and scored
    once on half 2 (complete cases). Six claims: G against B2 and B3 at each deadline; each claim's p is the
    larger of p(non-inferior at delta) and p(fewer actions); the joint claim needs all six <= 0.025.
    Missing outcomes: best and worst cases for G (Section 5) are reported beside the complete-case result.
    scoring: "dr" (primary, analyst two-clock model), "dr_b7" (DR with B7's fitted curves as the outcome model)
    or "hajek" (no outcome model: within-type ratio of matched outcomes), the T5 comparisons of Section 11."""
    half = np.asarray(tab["half"])
    tr_all = np.flatnonzero(half == 1)
    miss = np.isnan(tab["onset"])
    tr = tr_all[~miss[tr_all]]
    ev_all = np.flatnonzero(half == 2)
    if rule is None:
        rule = G.fit_all(G.view_of(tab, tr), rng, B_gate, form, kappa, n_perm, b7_ridge)
    syms = np.asarray(tab["sym"])
    res = {"rule": {p: {s: [None if not math.isfinite(ARMS[i]) else ARMS[i] for i in v]
                        for s, v in rule["choice"][p].items()} for p in G.POLICIES},
           "fallback": rule["fallback"], "form": form, "kappa": kappa, "n_train": int(len(tr))}

    def evaluate(ev, Yev):
        ai = G.arm_index(tab["T"][ev])
        typ = np.asarray(tab["type"])[ev]
        arms = _policy_arms(rule, syms[ev])
        if scoring == "hajek":
            # ratio form: score = 1{match} Y / share_matched within type; summing within type gives the Hajek mean
            sc = {}
            for p in arms:
                m = (ai[:, None] == arms[p]).astype(float)
                sy = np.zeros_like(m); sa = np.zeros_like(m)
                for k in np.unique(typ):
                    q = typ == k
                    den = np.maximum(m[q].mean(0), 1e-12)
                    sy[q] = m[q] * np.nan_to_num(Yev[q]) / den
                    sa[q] = m[q] * np.asarray(tab["acted"][ev][q], float)[:, None] / den
                sc[p] = (sy, sa)
            return sc, typ, arms
        if scoring == "dr_b7":
            mY = np.stack([rule["b7"]["per_sym"][s]["A"] if s in rule["b7"]["per_sym"] else np.full((NA, len(HS)), 0.5)
                           for s in syms[ev]])
            mA = np.stack([rule["b7"]["per_sym"][s]["R"] if s in rule["b7"]["per_sym"] else np.full(NA, 0.5)
                           for s in syms[ev]])
        else:
            mY, mA = om_fit_predict(tab, tr, ev)
        sc = {p: dr_scores(Yev, tab["acted"][ev], ai, arms[p], mY, mA) for p in arms}
        return sc, typ, arms

    ev = ev_all[~miss[ev_all]]
    sc, typ, arms = evaluate(ev, tab["Y"][ev])
    Wb = boot_weights(tab["session"][ev], rng, B_eval)
    Ww = wild_weights(tab["session"][ev], rng, B_eval)
    vals = {p: (typed_mean(sc[p][0], typ), typed_mean(sc[p][1], typ)) for p in sc}
    res["values"] = {p: {"attainment": v[0].tolist(), "action_rate": v[1].tolist(),
                         "ci": np.quantile(typed_mean(sc[p][0], typ, Wb), [0.025, 0.975], 0).tolist(),
                         "ci_action_rate": np.quantile(typed_mean(sc[p][1], typ, Wb), [0.025, 0.975], 0).tolist()}
                     for p, v in vals.items()}
    res["n_eval"] = int(len(ev))

    def contrast(x, y, delta):
        dYi, dAi = sc[x][0] - sc[y][0], sc[x][1] - sc[y][1]
        dY, dA = typed_mean(dYi, typ), typed_mean(dAi, typ)
        bY, bA = typed_mean(dYi, typ, Wb), typed_mean(dAi, typ, Wb)
        # wild cluster: centred contributions within type, Rademacher per session
        cY = np.zeros_like(dYi); cA = np.zeros_like(dAi)
        for k in np.unique(typ):
            m = typ == k
            cY[m], cA[m] = dYi[m] - dYi[m].mean(0), dAi[m] - dAi[m].mean(0)
        wY, wA = dY + typed_mean(cY, typ, Ww), dA + typed_mean(cA, typ, Ww)
        p_ni, p_few = (bY <= -delta).mean(0), (bA >= 0).mean(0)
        pw_ni, pw_few = (wY <= -delta).mean(0), (wA >= 0).mean(0)
        return {"dY": dY.tolist(), "ciY": np.quantile(bY, [0.025, 0.975], 0).tolist(),
                "dA": dA.tolist(), "ciA": np.quantile(bA, [0.025, 0.975], 0).tolist(),
                "p_noninferior": p_ni.tolist(), "p_fewer": p_few.tolist(),
                "p_claim": np.maximum(p_ni, p_few).tolist(),
                "wild_p_claim": np.maximum(pw_ni, pw_few).tolist()}

    h3 = {}
    for delta in DELTAS:
        h3[str(delta)] = {f"G_vs_{r}": contrast("G", r, delta) for r in H3_RIVALS + H3B_RIVALS}
    main = h3[str(DELTA)]
    claims = {f"G_vs_{r}@{int(h)}": main[f"G_vs_{r}"]["p_claim"][j] for r in H3_RIVALS for j, h in enumerate(HS)}
    res["h3"] = {"by_delta": h3, "claims": claims, "holm": holm(claims),
                 "joint": bool(all(p <= ALPHA_H3 for p in claims.values())),
                 "joint_by_delta": {str(dl): bool(all(h3[str(dl)][f"G_vs_{r}"]["p_claim"][j] <= ALPHA_H3
                                                     for r in H3_RIVALS for j in range(len(HS)))) for dl in DELTAS},
                 "joint_240_only": bool(all(main[f"G_vs_{r}"]["p_claim"][1] <= ALPHA_H3 for r in H3_RIVALS))}

    # missing-data bounds: best case (missing outcomes favour G) and worst case
    if miss[ev_all].any():
        bnd = {}
        aiG = G.apply_rule(rule, "G", syms[ev_all])
        ai_all = G.arm_index(tab["T"][ev_all])
        for case in ("best", "worst"):
            Yi = tab["Y"][ev_all].copy()
            mm = miss[ev_all]
            matchG = ai_all[:, None] == aiG
            fill = matchG.astype(float) if case == "best" else (~matchG).astype(float)
            Yi[mm] = fill[mm]
            sc, typ, arms = evaluate(ev_all, Yi)
            Wb = boot_weights(tab["session"][ev_all], rng, B_eval)
            Ww = wild_weights(tab["session"][ev_all], rng, B_eval)
            bnd[case] = {f"G_vs_{r}": contrast("G", r, DELTA) for r in H3_RIVALS}
            bnd[case]["joint"] = bool(all(bnd[case][f"G_vs_{r}"]["p_claim"][j] <= ALPHA_H3
                                          for r in H3_RIVALS for j in range(len(HS))))
        res["h3"]["missing_bounds"] = bnd
        res["h3"]["stands_at_both_bounds"] = bool(res["h3"]["joint"] and bnd["best"]["joint"] and bnd["worst"]["joint"])
    if certify:
        res["certification"] = certification(tab, rule, tr, ev, rng, B_eval, kappa)
    res["_rule"] = rule
    return res


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def certification(tab, rule, tr, ev, rng, B, kappa, policies=("G", "B5", "B6", "B7")) -> dict:
    """RQ2 held-out check (Section 9): for each symptom and deadline, the held-out DR loss at the chosen time
    (DR value of acting at 60 s minus DR value at the chosen arm, within the symptom), with a session-bootstrap
    95% interval. Flagged: interval above kappa; supported: interval at or below kappa; else inconclusive."""
    syms = np.asarray(tab["sym"])[ev]
    mY, mA = om_fit_predict(tab, tr, ev)
    ai = G.arm_index(tab["T"][ev])
    typ = np.asarray(tab["type"])[ev]
    Wb = boot_weights(tab["session"][ev], rng, B)
    out = {p: {"flagged": 0, "supported": 0, "inconclusive": 0, "cells": []} for p in policies}
    for s in np.unique(syms):
        m = syms == s
        for p in policies:
            ch = rule["choice"][p].get(s)
            if ch is None:
                continue
            for j, h in enumerate(HS):
                if ch[j] == 0:
                    continue
                at = np.full((m.sum(), len(HS)), ch[j], int)
                a60 = np.zeros((m.sum(), len(HS)), int)
                c1, _ = dr_scores(tab["Y"][ev][m], tab["acted"][ev][m], ai[m], a60, mY[m], mA[m])
                c2, _ = dr_scores(tab["Y"][ev][m], tab["acted"][ev][m], ai[m], at, mY[m], mA[m])
                li = (c1 - c2)[:, j]
                L = float(typed_mean(li, typ[m]))
                Lb = typed_mean(li, typ[m], Wb[:, m])
                lo, hi = np.quantile(Lb, [0.025, 0.975])
                cls = "flagged" if lo > kappa else "supported" if hi <= kappa else "inconclusive"
                out[p][cls] += 1
                out[p]["cells"].append({"sym": s, "H": h, "arm": ARMS[ch[j]], "loss": L, "ci": [float(lo), float(hi)],
                                        "class": cls})
    return out


# ---------------------------------------------------------------- cross-fitted secondary analyses
def folds_of(sessions, seed=SEED_FOLDS, k=K):
    ids = np.unique(sessions)
    f = np.random.default_rng(seed).permutation(len(ids)) % k
    return f[np.searchsorted(ids, sessions)]


def _tau_scores(tab, idx, fold):
    """Cross-fitted DR scores of every arm for rows idx (fold labels per row). Returns list over arms of (n, 3)."""
    n = len(idx)
    mY = np.zeros((n, NA, len(HS))); mA = np.zeros((n, NA))
    for f in np.unique(fold):
        te = np.flatnonzero(fold == f)
        mY[te], mA[te] = om_fit_predict(tab, idx[fold != f], idx[te])
    ai = G.arm_index(tab["T"][idx])
    return [dr_scores(tab["Y"][idx], tab["acted"][idx], ai, np.full((n, len(HS)), i, int), mY, mA)[0]
            for i in range(NA)]


def rq1(tab: dict, rng, B=B_EVAL, seed=SEED_FOLDS, refit=False) -> dict:
    """tau_k(T, H) = V(act at T) - V(never) per type, DR with a cross-fitted outcome model; 95% intervals from a
    session bootstrap; H1a per type (tau(60,135) > tau(60,480)), one-sided bootstrap p, Holm over types.
    refit=False (default, as protocol Section 7): the out-of-fold scores are resampled with the fitted outcome
    model held fixed. refit=True: each resample redraws whole sessions and refits the cross-fitted outcome model
    on the resample (a T5 comparison). Beside it, for tau_k(240): a wild cluster bootstrap interval and a
    cluster-robust (CR1) interval with t quantiles on (sessions - 1) degrees of freedom."""
    ok = ~np.isnan(tab["onset"])
    idx = np.flatnonzero(ok)
    sess = np.asarray(tab["session"])[idx]
    fold = folds_of(sess, seed)
    typ = np.asarray(tab["type"])[idx]
    sc = _tau_scores(tab, idx, fold)
    types = np.unique(typ)
    est = {k: np.stack([(sc[i] - sc[NEVER])[typ == k].mean(0) for i in range(NA - 1)]) for k in types}  # (7, 3)
    ids = np.unique(sess)
    fold_of_id = {s: fold[np.flatnonzero(sess == s)[0]] for s in ids}
    rows_of = {s: np.flatnonzero(sess == s) for s in ids}
    bt = {k: np.zeros((B, NA - 1, len(HS))) for k in types}
    if refit:
        for b in range(B):
            draw = rng.choice(ids, size=len(ids), replace=True)
            r_loc = np.concatenate([rows_of[s] for s in draw])
            f_b = np.concatenate([np.full(len(rows_of[s]), fold_of_id[s]) for s in draw])
            sub = idx[r_loc]
            scb = _tau_scores(tab, sub, f_b)
            tb = typ[r_loc]
            for k in types:
                m = tb == k
                if m.any():
                    bt[k][b] = np.stack([(scb[i] - scb[NEVER])[m].mean(0) for i in range(NA - 1)])
                else:
                    bt[k][b] = np.nan
    else:
        Wb = boot_weights(sess, rng, B)
        for k in types:
            m = typ == k
            for i in range(NA - 1):
                bt[k][:, i] = (Wb[:, m] @ (sc[i] - sc[NEVER])[m]) / Wb[:, m].sum(1)[:, None]
    Ww = wild_weights(sess, rng, B)
    out, h1p = {}, {}
    for k in types:
        m = typ == k
        b_ = bt[k][np.isfinite(bt[k][:, 0, 0])]
        lo, hi = np.quantile(b_, [0.025, 0.975], 0)
        c240 = (sc[0] - sc[NEVER])[m][:, 1] - est[k][0, 1]
        wb = est[k][0, 1] + (Ww[:, m] @ c240) / m.sum()
        sk = sess[m]
        g_ids = np.unique(sk)
        ng = len(g_ids)
        se = math.sqrt(sum(float(c240[sk == g].sum()) ** 2 for g in g_ids) / m.sum() ** 2 * ng / max(ng - 1, 1))
        from scipy.stats import t as _t
        q = float(_t.ppf(0.975, max(ng - 1, 1)))
        out[str(k)] = {"tau_60": est[k][0].tolist(), "ci_60": [lo[0].tolist(), hi[0].tolist()],
                       "tau_all": est[k].tolist(), "ci_all": [lo.tolist(), hi.tolist()],
                       "tau_240_wild_ci": np.quantile(wb, [0.025, 0.975]).tolist(),
                       "tau_240_cr1t_ci": [est[k][0, 1] - q * se, est[k][0, 1] + q * se], "refit": refit}
        h1p[str(k)] = float((b_[:, 0, 0] - b_[:, 0, 2] <= 0).mean())
    hh = holm(h1p)
    return {"by_type": out, "h1a_p": h1p, "h1a_holm": hh, "h1a_holds": bool(any(p <= ALPHA for p in hh.values()))}


def randomisation_test_tau240(tab: dict, schedule_rerandomise, rng, n_perm=2000) -> dict:
    """Sharp null of no arm effect within each type (Section 7). Arms are re-drawn within blocks only.
    Statistic: the Hajek estimate of tau_k(240) (share recovered by 240 s, act at 60 s minus never). The DR
    estimate is not used here because its outcome model uses the executed action, which is not defined for
    re-drawn arms. schedule_rerandomise(rng) -> {episode_id: action_at_s or None}."""
    ok = ~np.isnan(tab["onset"])
    typ, eid = np.asarray(tab["type"]), np.asarray(tab["episode_id"])
    y = tab["Y"][:, 1]

    def stat(T):
        out = {}
        for k in np.unique(typ):
            m = (typ == k) & ok
            a, b = m & (T == 60.0), m & ~np.isfinite(T)
            out[k] = float(y[a].mean() - y[b].mean()) if a.any() and b.any() else math.nan
        return out

    obs = stat(np.asarray(tab["T"], float))
    ge = {k: 1 for k in obs}
    for _ in range(n_perm):
        new = schedule_rerandomise(rng)
        Tp = np.array([math.inf if new[e] is None else float(new[e]) for e in eid])
        s = stat(Tp)
        for k in obs:
            ge[k] += abs(s[k]) >= abs(obs[k]) - 1e-12
    return {"stat": obs, "p_two_sided": {k: ge[k] / (n_perm + 1) for k in obs}}


def crossfit(tab: dict, rng, B_gate=G.B_GATE, B_eval=B_EVAL, form="perc", kappa=G.KAPPA, n_perm=2000,
             seed=SEED_FOLDS, b7_ridge=G.B7_RIDGE) -> dict:
    """Cross-fitted policy values (fold-specific policies applied out of fold), RQ4 two-way scoring and the
    cross-fitted RQ2 checks. Session bootstrap over out-of-fold scores; fitting uncertainty not included."""
    ok = ~np.isnan(tab["onset"])
    idx = np.flatnonzero(ok)
    fold = folds_of(tab["session"][idx], seed)
    n = len(idx)
    syms = np.asarray(tab["sym"])[idx]
    arms = {p: np.zeros((n, len(HS)), int) for p in G.POLICIES}
    mY = np.zeros((n, NA, len(HS))); mA = np.zeros((n, NA))
    rules = []
    for f in range(K):
        te = np.flatnonzero(fold == f)
        trn = idx[fold != f]
        rule = G.fit_all(G.view_of(tab, trn), rng, B_gate, form, kappa, n_perm, b7_ridge)
        rules.append(rule["choice"])
        for p in G.POLICIES:
            arms[p][te] = G.apply_rule(rule, p, syms[te])
        mY[te], mA[te] = om_fit_predict(tab, trn, idx[te])
    ai = G.arm_index(tab["T"][idx])
    Y, act, typ = tab["Y"][idx], tab["acted"][idx], np.asarray(tab["type"])[idx]
    sc = {p: dr_scores(Y, act, ai, arms[p], mY, mA) for p in arms}
    Wb = boot_weights(tab["session"][idx], rng, B_eval)
    V = {p: typed_mean(sc[p][0], typ) for p in sc}
    R = {p: typed_mean(sc[p][1], typ) for p in sc}
    Vb = {p: typed_mean(sc[p][0], typ, Wb) for p in sc}
    out = {"values": {p: {"attainment": V[p].tolist(), "action_rate": R[p].tolist(),
                          "ci": np.quantile(Vb[p], [0.025, 0.975], 0).tolist()} for p in sc},
           "fold_rules": rules}
    out["rq4"] = two_way_scoring(Y, act, ai, arms, typ, V, Vb, Wb)
    out["b3_by_fold"] = [next(iter(r["B3"].values())) for r in rules]
    return out


def two_way_scoring(Y, act, ai, arms, typ, V, Vb, Wb) -> dict:
    """RQ4 (Section 10.1). C(pi): among episodes whose arm matches the policy's choice and whose action ran,
    the share with onset by H (within type, then over types). V(pi): DR value. Policies that execute no action
    at a deadline have no C there and are left out of that ranking. Agreement: Kendall's tau_b with a
    session-bootstrap interval."""
    def credit(w=None):
        out = {}
        for p in ACTING:
            m = (ai[:, None] == arms[p]) & act[:, None]
            vals = []
            for j in range(len(HS)):
                per = []
                for k in np.unique(typ):
                    sel = m[:, j] & (typ == k)
                    ww = np.ones(sel.sum()) if w is None else w[sel]
                    if ww.sum() > 0:
                        per.append(float((ww * Y[sel, j]).sum() / ww.sum()))
                vals.append(float(np.mean(per)) if per else math.nan)
            out[p] = vals
        return out

    C = credit()
    res = {"C": C, "V": {p: V[p].tolist() for p in ACTING}, "kendall_tau_b": [], "ci": []}
    for j in range(len(HS)):
        ps = [p for p in ACTING if math.isfinite(C[p][j])]
        tau = kendalltau([C[p][j] for p in ps], [V[p][j] for p in ps], variant="b").statistic if len(ps) > 2 else math.nan
        bt = []
        for b in range(min(len(Wb), 500)):
            Cb = credit(Wb[b])
            qs = [p for p in ps if math.isfinite(Cb[p][j])]
            if len(qs) > 2:
                t = kendalltau([Cb[p][j] for p in qs], [Vb[p][b, j] for p in qs], variant="b").statistic
                if t == t:
                    bt.append(t)
        res["kendall_tau_b"].append(float(tau))
        res["ci"].append(np.quantile(bt, [0.025, 0.975]).tolist() if bt else [math.nan, math.nan])
    return res


# ---------------------------------------------------------------- harm (Section 10.2)
def frechet_bounds(p_T: float, p_inf: float) -> tuple:
    """Bounds on P(Y_H(T) = 0, Y_H(never) = 1): the share harmed by acting at T."""
    return max(0.0, p_inf - p_T), min(p_inf, 1.0 - p_T)
