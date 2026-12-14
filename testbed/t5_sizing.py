"""T5: planning simulator and sample-size study for the Paper 2 main campaign.

Design values come from the T4b pilot (runs_t4b) and, for one stress scenario,
from the T3b smoke runs (plan section 15). Nothing here is evidence for any
research question: it only sizes the main study and compares candidate designs.

Outcome model (one episode of a transient fault class):
  natural recovery  T_nat = d + L          (L: lag after the fault ends)
  action at nominal a, executed at t = a + delay, only if not yet recovered
  recovery start    rs = min(T_nat, t + R) if the action cures the class, else T_nat
  censored if rs > T_MAX; outcome Y_H = 1{rs <= H}
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion_pilot.stats import newcombe_diff, wilson  # noqa: E402

GRID = [60, 120, 180, 240, 300, 360, 420]       # nominal action times (s)
NEVER = 10_000.0                                # "never act" coded as a time after T_MAX
ARMS = GRID + [NEVER]
HS = [135, 240, 480]
CLASSES = ["PFL", "PFB", "PFT", "NPF", "DBF"]
CURES = {"PFL": True, "PFB": True, "PFT": True, "NPF": True, "DBF": False}
D_LO, D_HI = 90, 510
D_GRID = np.arange(D_LO, D_HI + 1, dtype=float)
T_MAX = 600.0
CURE_MARGIN = 5.0                                # recovery this long before the fault's end counts as cured by the action
FAULT_S_T4B = 300.0
SD_SESSION_LOG = 0.0117                          # T4b sentinels, method of moments
# T3b no-action lags (plan section 15, runs_t3b): used only in the "t3b_lag" stress scenario.
T3B_L = {"PFL": [61.6, 62.4], "PFB": [66.7, 65.0], "PFT": [65.7, 67.3]}


# ---------------------------------------------------------------- design values
def design_values(eps: list) -> dict:
    """Class-level times from valid T4b study episodes (all design points pooled)."""
    L, R, delays, cellL, cellR = {}, {}, [], {}, {}
    for r in eps:
        if not r["valid"]:
            continue
        if r["arm"] == "action" and r["t_action"] is not None:
            delays.append(r["t_action"] - 60.0)
        if r["role"] != "study" or r["p2_rs"] is None:
            continue
        c = r["cell"].split("@")[0]
        if r["arm"] == "no_action":
            L.setdefault(c, []).append(r["p2_rs"] - FAULT_S_T4B)
            cellL.setdefault(r["cell"], []).append(r["p2_rs"] - FAULT_S_T4B)
        elif CURES[c]:
            R.setdefault(c, []).append(r["p2_rs"] - r["t_action"])
            cellR.setdefault(r["cell"], []).append(math.log(r["p2_rs"] - r["t_action"]))

    def pooled(cells):
        ss = sum(sum((x - np.mean(v)) ** 2 for x in v) for v in cells.values() if len(v) > 1)
        df = sum(len(v) - 1 for v in cells.values() if len(v) > 1)
        return math.sqrt(ss / df), df

    sdL_pf, dfL_pf = pooled({k: v for k, v in cellL.items() if k.startswith("PF")})
    sdL_ot, dfL_ot = pooled({k: v for k, v in cellL.items() if not k.startswith("PF")})
    sdlR, dfR = pooled(cellR)
    return {"muL": {c: float(np.mean(v)) for c, v in L.items()},
            "mulogR": {c: float(np.mean(np.log(v))) for c, v in R.items()},
            "sdL": {c: (sdL_pf if c.startswith("PF") else sdL_ot) for c in L},
            "sdL_family": {"PF": [sdL_pf, dfL_pf], "NPF+DBF": [sdL_ot, dfL_ot]},
            "sdlogR": sdlR, "dflogR": dfR,
            "delays": sorted(delays), "nL": {c: len(v) for c, v in L.items()},
            "nR": {c: len(v) for c, v in R.items()}}


def scenario(dv: dict, name: str) -> dict:
    p = {"muL": dict(dv["muL"]), "mulogR": dict(dv["mulogR"]), "sdL": dict(dv["sdL"]),
         "sdlogR": dv["sdlogR"], "delays": np.array(dv["delays"]), "name": name}
    if name == "t3b_lag":
        for c, v in T3B_L.items():
            p["muL"][c] = float(np.mean(v))
    elif name == "lag_plus10":
        for c in ("PFL", "PFB", "PFT"):
            p["muL"][c] += 10.0
    elif name == "late_slow":                  # model wrong: a late restart (action at >= 300 s) takes 25 s longer
        p["late_extra_R"] = 25.0
    elif name == "lag_bimodal":                # model wrong: pod-failure lag is a 50/50 mix of the T3b and T4b levels
        p["pf_mix"] = (float(np.mean([np.mean(v) for v in T3B_L.values()])), 80.0)
    elif name == "noisy":                      # spreads at the upper ends of their 95% CIs, doubled
        p["sdL"] = {c: 3.0 * v for c, v in p["sdL"].items()}
        p["sdlogR"] = 3.0 * p["sdlogR"]
    return p


# ---------------------------------------------------------------- simulate episodes
def simulate(p: dict, cls: np.ndarray, d: np.ndarray, a: np.ndarray, u: np.ndarray, rng) -> dict:
    n = len(d)
    muL = np.array([p["muL"][CLASSES[k]] for k in cls])
    sdL = np.array([p["sdL"][CLASSES[k]] for k in cls])
    if p.get("pf_mix"):
        pf = np.array([CLASSES[k].startswith("PF") for k in cls])
        muL = np.where(pf, np.where(rng.random(n) < 0.5, p["pf_mix"][0], p["pf_mix"][1]), muL)
    L = np.maximum(muL + sdL * rng.standard_normal(n), 0.0) * np.exp(u)   # recovery never starts before the fault ends
    tnat = d + L
    t = a + rng.choice(p["delays"], n)
    acted = (a < NEVER) & (tnat > t)
    mlr = np.array([p["mulogR"].get(CLASSES[k], 0.0) for k in cls])
    R = np.exp(mlr + p["sdlogR"] * rng.standard_normal(n) + u)
    if p.get("late_extra_R"):
        R = R + p["late_extra_R"] * (a >= 300) * (a < NEVER)
    cure = np.array([CURES[CLASSES[k]] for k in cls])
    rs = np.where(acted & cure, np.minimum(tnat, t + R), tnat)
    rs = np.where(rs > T_MAX, np.inf, rs)
    return {"rs": rs, "acted": acted, "t": np.where(acted, t, np.nan)}


# ---------------------------------------------------------------- the planning model (gate's estimator)
def cure_cdf(x, mulogR, sdlogR, delay, sdd):
    """P(delay + R <= x): normal approximation to the sum of the action delay and the restart time."""
    mR = np.exp(mulogR + sdlogR ** 2 / 2)
    vR = (np.exp(sdlogR ** 2) - 1) * np.exp(2 * mulogR + sdlogR ** 2)
    return norm.cdf((x - delay - mR) / np.sqrt(vR + sdd ** 2))


def model_p(muL, sdL, mulogR, sdlogR, peff, delay, sdd):
    """Predicted attainment p[a, H] and action rate r[a] for arrays of parameters (shape B).
    d is uniform on whole seconds D_LO..D_HI (known by design, unseen by any policy)."""
    muL, sdL, mulogR, sdlogR, peff, delay, sdd = (np.atleast_1d(np.asarray(x, float))
                                                  for x in (muL, sdL, mulogR, sdlogR, peff, delay, sdd))

    B = len(muL)

    def F(x):                                   # P(T_nat <= x), shape (B,)
        x = np.broadcast_to(np.atleast_1d(np.asarray(x, float)), (B,))[:, None]
        return norm.cdf((x - D_GRID[None, :] - muL[:, None]) / sdL[:, None]).mean(axis=1)

    P = np.zeros((B, len(ARMS), len(HS)))
    Rr = np.zeros((B, len(ARMS)))
    FH = np.stack([F(h) for h in HS], axis=1)
    for i, a in enumerate(ARMS):
        if a >= NEVER:
            P[:, i, :] = FH
            continue
        t = a + delay
        Rr[:, i] = 1.0 - F(t)
        for j, h in enumerate(HS):
            pr = cure_cdf(h - a, mulogR, sdlogR, delay, sdd)
            P[:, i, j] = FH[:, j] + (1.0 - FH[:, j]) * peff * pr
    return P, Rr


def fit_params(rows: dict, w: np.ndarray | None = None) -> tuple:
    """Weighted estimates per class from training episodes (w: bootstrap weights, shape (B, n))."""
    n = len(rows["d"])
    if w is None:
        w = np.ones((1, n))
    arm, d, rs, acted, t = rows["a"], rows["d"], rows["rs"], rows["acted"], rows["t"]
    fin = np.isfinite(rs)
    mL = (arm >= NEVER) & fin                       # never arm: lag L = rs - d
    L = np.where(mL, rs - d, 0.0)
    mR = acted & fin & (rs < d - CURE_MARGIN)       # cured before the fault ended: R = rs - t
    lR = np.where(mR, np.log(np.maximum(np.where(mR, rs - t, 1.0), 1e-3)), 0.0)
    mE = acted & (d - np.nan_to_num(t, nan=0.0) > 120)
    cured = np.where(mE, fin & (rs < d - CURE_MARGIN), False)
    dl = np.where(acted, np.nan_to_num(t) - arm, 0.0)

    def wmean(mask, x):
        s = w @ mask.astype(float)
        return np.where(s > 0, (w @ (mask * x)) / np.maximum(s, 1e-12), np.nan), s

    def wsd(mask, x, m):
        s = w @ mask.astype(float)
        v = (w @ (mask * x ** 2)) / np.maximum(s, 1e-12) - m ** 2
        return np.sqrt(np.maximum(v, 0) * s / np.maximum(s - 1, 1e-12))

    muL, sL = wmean(mL, L)
    sdL = np.maximum(np.nan_to_num(wsd(mL, L, np.nan_to_num(muL)), nan=0.0), 1.0)
    muL = np.nan_to_num(muL, nan=0.0)
    mulR, sR = wmean(mR, lR)
    sdlR = np.maximum(np.nan_to_num(wsd(mR, lR, np.nan_to_num(mulR)), nan=0.0), 0.02)
    mulR = np.nan_to_num(mulR, nan=math.log(60.0))
    pe, sE = wmean(mE, cured.astype(float))
    pe = np.where(sE > 0, pe, 1.0)                  # no evidence yet: assume the action helps (acts more)
    dly, _ = wmean(acted, dl)
    sdd = np.maximum(np.nan_to_num(wsd(acted, dl, np.nan_to_num(dly, nan=2.0)), nan=0.0), 0.3)
    dly = np.nan_to_num(dly, nan=2.0)
    return muL, sdL, mulR, sdlR, pe, dly, sdd


def choose(Pb, Rb, P0, R0, kappa, q=0.95):
    """Latest-action rule: among arms whose bootstrap q-quantile of the loss p(60)-p(a) is <= kappa,
    take the one with the lowest estimated action rate (ties: the earlier arm). Returns arm index per H."""
    out = []
    for j in range(len(HS)):
        loss = Pb[:, 0, j][:, None] - Pb[:, :, j]
        ok = np.quantile(loss, q, axis=0) <= kappa
        ok[0] = True
        cand = [i for i in range(len(ARMS)) if ok[i]]
        out.append(min(cand, key=lambda i: (round(R0[i], 6), i)))
    return out


# ---------------------------------------------------------------- outcome model at a given d (for the doubly robust estimator)
def model_pd(params, d):
    """P(Y_H = 1 | d, arm) and P(action executed | d, arm) for one class's point estimates; d is a vector."""
    muL, sdL, mulogR, sdlogR, peff, delay, sdd = (float(np.atleast_1d(x)[0]) for x in params)
    P = np.zeros((len(d), len(ARMS), len(HS)))
    Ra = np.zeros((len(d), len(ARMS)))
    FH = np.stack([norm.cdf((h - d - muL) / sdL) for h in HS], axis=1)
    for i, a in enumerate(ARMS):
        if a >= NEVER:
            P[:, i, :] = FH
            continue
        t = a + delay
        Ra[:, i] = 1.0 - norm.cdf((t - d - muL) / sdL)
        for j, h in enumerate(HS):
            pr = float(cure_cdf(h - a, mulogR, sdlogR, delay, sdd))
            P[:, i, j] = FH[:, j] + (1.0 - FH[:, j]) * peff * pr
    return P, Ra


# ---------------------------------------------------------------- one simulated study
POLICIES = ["G", "W", "A60", "N"]


def run_study(p, m, rng, sess_size=16, K=5, B=150, kappa=0.02, delta=0.05, eval_B=200):
    """One simulated main study: m episodes per class and arm, all arms equally likely.
    Policies are fitted on K-1 folds of sessions and scored on the held-out fold (cross-fitting)."""
    na = len(ARMS)
    cls = np.repeat(np.arange(len(CLASSES)), m * na)
    ai = np.tile(np.repeat(np.arange(na), m), len(CLASSES))
    n = len(cls)
    perm = rng.permutation(n)
    cls, ai = cls[perm], ai[perm]
    d = rng.integers(D_LO, D_HI + 1, n).astype(float)
    S = int(math.ceil(n / sess_size))
    sess = np.arange(n) // sess_size
    u_s = rng.normal(0, SD_SESSION_LOG, S)
    a = np.array(ARMS)[ai]
    sim = simulate(p, cls, d, a, u_s[sess], rng)
    Y = np.stack([sim["rs"] <= h for h in HS], axis=1).astype(float)
    ACT = sim["acted"].astype(float)
    fold = rng.permutation(S)[sess] % K
    choiceG = np.zeros((K, len(CLASSES), len(HS)), int)
    choiceW = np.zeros((K, len(HS)), int)
    mY = np.zeros((n, na, len(HS)))         # cross-fitted outcome model, per episode and arm
    mA = np.zeros((n, na))
    calib = []
    for f in range(K):
        tr = fold != f
        strS = np.unique(sess[tr])
        cnt = rng.multinomial(len(strS), np.ones(len(strS)) / len(strS), B)   # session bootstrap
        Pall, R0all = [], []
        for k in range(len(CLASSES)):
            idx = np.where(tr & (cls == k))[0]
            rows = {"a": a[idx], "d": d[idx], "rs": sim["rs"][idx], "acted": sim["acted"][idx], "t": sim["t"][idx]}
            w = cnt[:, np.searchsorted(strS, sess[idx])].astype(float)
            Pb, _ = model_p(*fit_params(rows, w))
            par = fit_params(rows)
            P0, R0 = model_p(*par)
            choiceG[f, k] = choose(Pb, None, P0[0], R0[0], kappa)
            Pall.append(Pb); R0all.append(R0[0])
            te = np.where((~tr) & (cls == k))[0]
            mY[te], mA[te] = model_pd(par, d[te])
            for i in range(na):
                sel = te[ai[te] == i]
                for j in range(len(HS)):
                    calib.append((k, i, j, f, P0[0][i, j], Y[sel, j].sum(), len(sel)))
        choiceW[f] = choose(np.mean(Pall, axis=0), None, None, np.mean(R0all, axis=0), kappa)

    arm_of = {"G": choiceG[fold, cls, :], "W": choiceW[fold, :], "A60": np.zeros((n, len(HS)), int),
              "N": np.full((n, len(HS)), na - 1)}
    rows_ = np.arange(n)[:, None]
    hcol = np.arange(len(HS))[None, :]
    contrib = {}
    for pp, arm in arm_of.items():
        match = (ai[:, None] == arm).astype(float)
        mhY = mY[rows_, arm, hcol]
        mhA = mA[rows_, arm]
        contrib[pp] = {"dr": (mhY + na * match * (Y - mhY), mhA + na * match * (ACT[:, None] - mhA)),
                       "hj": (match * Y, match * ACT[:, None], match)}

    def values(wsess, kind):
        we = wsess[sess][:, None]
        out = {}
        for pp in POLICIES:
            vy = np.zeros(len(HS)); va = np.zeros(len(HS))
            for k in range(len(CLASSES)):
                mk = (cls == k)[:, None] * we
                if kind == "dr":
                    cy, ca = contrib[pp]["dr"]
                    s = mk.sum(0)
                    vy += (mk * cy).sum(0) / s; va += (mk * ca).sum(0) / s
                else:
                    cy, ca, mt = contrib[pp]["hj"]
                    s = (mk * mt).sum(0)
                    vy += np.where(s > 0, (mk * cy).sum(0) / np.maximum(s, 1e-12), np.nan)
                    va += np.where(s > 0, (mk * ca).sum(0) / np.maximum(s, 1e-12), np.nan)
            out[pp] = (vy / len(CLASSES), va / len(CLASSES))
        return out

    bw = rng.multinomial(S, np.ones(S) / S, eval_B).astype(float)
    res = {"n": n, "sessions": S, "choiceG": choiceG, "choiceW": choiceW, "fold": fold, "cls": cls}
    for kind in ("dr", "hj"):
        est = values(np.ones(S), kind)
        boots = [values(bw[b], kind) for b in range(eval_B)]
        res[f"est_{kind}"] = est
        for x, y in (("G", "A60"), ("G", "W"), ("A60", "N")):
            dy = np.array([bb[x][0] - bb[y][0] for bb in boots]); da = np.array([bb[x][1] - bb[y][1] for bb in boots])
            loY, hiY = np.nanquantile(dy, [0.025, 0.975], axis=0)
            loA, hiA = np.nanquantile(da, [0.025, 0.975], axis=0)
            res[f"{x}v{y}_{kind}"] = {"ni": loY > -delta, "fewer": hiA < 0, "ciY": (loY, hiY), "ciA": (loA, hiA),
                                      "dY": est[x][0] - est[y][0], "dA": est[x][1] - est[y][1]}
    # RQ1 per class and deadline: effect of acting at 60 s vs never, doubly robust, session bootstrap
    rq1 = {}
    c60 = mY[:, 0, :] + na * (ai == 0)[:, None] * (Y - mY[:, 0, :])
    cnv = mY[:, -1, :] + na * (ai == na - 1)[:, None] * (Y - mY[:, -1, :])
    tau_i = c60 - cnv
    for k, c in enumerate(CLASSES):
        mk = cls == k
        est = tau_i[mk].mean(0)
        bt = np.array([(bw[b][sess][mk][:, None] * tau_i[mk]).sum(0) / bw[b][sess][mk].sum() for b in range(eval_B)])
        lo, hi = np.quantile(bt, [0.025, 0.975], axis=0)
        for j, h in enumerate(HS):
            i1 = mk & (ai == 0); i0 = mk & (ai == na - 1)
            _, nlo, nhi = newcombe_diff(int(Y[i1, j].sum()), int(i1.sum()), int(Y[i0, j].sum()), int(i0.sum()))
            rq1[(c, h)] = {"dr": (est[j], lo[j], hi[j]), "newcombe": (Y[i1, j].mean() - Y[i0, j].mean(), nlo, nhi)}
    res["rq1"] = rq1
    res["calib"] = np.array(calib)
    return res


def truth_of(res, P, A):
    """True values of the cross-fitted policies in one simulated study (fold choices weighted by fold size)."""
    K = res["choiceG"].shape[0]
    na = len(ARMS)
    out = {}
    for pp in POLICIES:
        vy = np.zeros(len(HS)); va = np.zeros(len(HS))
        for k in range(len(CLASSES)):
            wf = np.array([((res["fold"] == f) & (res["cls"] == k)).sum() for f in range(K)], float)
            wf /= wf.sum()
            for j in range(len(HS)):
                for f in range(K):
                    i = {"G": res["choiceG"][f, k, j], "W": res["choiceW"][f, j], "A60": 0, "N": na - 1}[pp]
                    vy[j] += wf[f] * P[k, i, j] / len(CLASSES)
                    va[j] += wf[f] * A[k, i] / len(CLASSES)
        out[pp] = (vy, va)
    return out


# ---------------------------------------------------------------- truth (large Monte Carlo)
def true_values(p, rng, n_per=40_000):
    """True attainment and action rate per class, arm and deadline."""
    P = np.zeros((len(CLASSES), len(ARMS), len(HS))); A = np.zeros((len(CLASSES), len(ARMS)))
    for k in range(len(CLASSES)):
        for i, a in enumerate(ARMS):
            d = rng.integers(D_LO, D_HI + 1, n_per).astype(float)
            u = rng.normal(0, SD_SESSION_LOG, n_per)
            s = simulate(p, np.full(n_per, k), d, np.full(n_per, a), u, rng)
            P[k, i] = [(s["rs"] <= h).mean() for h in HS]
            A[k, i] = s["acted"].mean()
    return P, A


def policy_truth(P, A, kappa=0.0):
    """Exact-knowledge policies (no estimation): per-class latest safe arm (G*), best single arm (W*)."""
    out = {}
    for j, h in enumerate(HS):
        g = []
        for k in range(len(CLASSES)):
            ok = [i for i in range(len(ARMS)) if P[k, 0, j] - P[k, i, j] <= kappa]
            g.append(min(ok, key=lambda i: (round(A[k, i], 6), i)))
        okW = [i for i in range(len(ARMS)) if (P[:, 0, j] - P[:, i, j]).mean() <= kappa]
        w = min(okW, key=lambda i: (round(A[:, i].mean(), 6), i))
        # design A: the gate may only act at 60 or never
        gA = [0 if P[k, 0, j] - P[k, -1, j] > kappa else len(ARMS) - 1 for k in range(len(CLASSES))]
        rows = {"A60": [0] * 5, "N": [len(ARMS) - 1] * 5, "W*": [w] * 5, "G*(B)": g, "G*(A)": gA}
        out[h] = {name: (float(np.mean([P[k, ch[k], j] for k in range(5)])),
                         float(np.mean([A[k, ch[k]] for k in range(5)])),
                         [ARMS[i] if ARMS[i] < NEVER else "never" for i in ch]) for name, ch in rows.items()}
    return out


# ---------------------------------------------------------------- sizing driver
def labels_true(P):
    tau = P[:, 0, :] - P[:, -1, :]
    lab = np.full(tau.shape, "boundary", dtype=object)
    lab[np.abs(tau) <= 0.05] = "irrelevant"
    lab[tau >= 0.15] = "helps"
    return tau, lab


def label_of(lo, hi, band=0.1):
    if lo >= -band and hi <= band:
        return "irrelevant"
    if lo > band:
        return "helps"
    return "undetermined"


def summarize(r, P, A, tol=0.01):
    tau, lab = labels_true(P)
    out = {}
    for kind in ("dr", "hj"):
        for key in ("GvA60", "GvW"):
            q = r[f"{key}_{kind}"]
            ok = q["ni"] & q["fewer"]
            out[f"{key}_{kind}"] = [bool(x) for x in ok] + [bool(ok.all())]
    tv = truth_of(r, P, A)
    for key in ("GvA60", "GvW"):
        x, y = key.split("v")
        q = r[f"{key}_dr"]
        tY = tv[x][0] - tv[y][0]; tA = tv[x][1] - tv[y][1]
        out[f"{key}_dr_cov"] = [bool(c) for c in ((q["ciY"][0] - tol <= tY) & (tY <= q["ciY"][1] + tol)
                                                  & (q["ciA"][0] - tol <= tA) & (tA <= q["ciA"][1] + tol))]
        out[f"{key}_true_dA"] = [float(v) for v in tA]
        out[f"{key}_true_dY"] = [float(v) for v in tY]
    for kind in ("dr", "newcombe"):
        good, cov = [], []
        for k, c in enumerate(CLASSES):
            for j, h in enumerate(HS):
                e, lo, hi = r["rq1"][(c, h)][kind]
                cov.append(lo - tol <= tau[k, j] <= hi + tol)
                if lab[k, j] != "boundary":
                    good.append(label_of(lo, hi) == lab[k, j])
        out[f"rq1_{kind}_all_labels"] = bool(all(good))
        out[f"rq1_{kind}_label_rate"] = float(np.mean(good))
        out[f"rq1_{kind}_cov"] = float(np.mean(cov))
        h1a = [r["rq1"][(c, 135)][kind][1] > r["rq1"][(c, 480)][kind][2] for c in CLASSES if CURES[c]]
        out[f"h1a_{kind}"] = bool(all(h1a))
    cal = r["calib"]
    inside, err = [], []
    for k, i, j, f, pred, y, nn in cal:
        if nn > 0:
            lo, hi = wilson(int(y), int(nn))
            inside.append(lo <= pred <= hi); err.append(abs(pred - y / nn))
    out["calib_inside"] = float(np.mean(inside)); out["calib_mae"] = float(np.mean(err))
    out["n"] = int(r["n"]); out["sessions"] = int(r["sessions"])
    return out


def sizing(dv, runs, seed, out_path=None):
    """runs: list of (scenario, m, reps). Returns {f"{scenario}|{m}": [per-study summaries]}."""
    import json
    rng = np.random.default_rng(seed)
    res, truths = {}, {}
    for sc, m, reps in runs:
        p = scenario(dv, sc)
        if sc not in truths:
            truths[sc] = true_values(p, rng)
        P, A = truths[sc]
        res[f"{sc}|{m}"] = [summarize(run_study(p, m, rng), P, A) for _ in range(reps)]
        if out_path:
            Path(out_path).write_text(json.dumps(res))
    return res, truths


if __name__ == "__main__":
    sys.exit("import and call from the analysis cell; see runs_t5/")
