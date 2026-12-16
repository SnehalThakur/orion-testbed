"""Paper 2 decision model (plan sections 19 and 20), shared by the T5 simulator and the main analysis.

For one symptom (or fault type), from training episodes: the lag L after the fault ends (never-act arm),
the restart time R (actions that cured before the fault ended), the share of actions that cure (peff),
and the action delay. From these, the predicted attainment p[a, H] and action rate r[a] for every action
time a, with d uniform on whole seconds D_LO..D_HI (the design distribution, never seen by a policy).
choose() is the gate's rule: the latest action time whose bootstrap 95% upper bound on the loss of
attainment against acting at 60 s is at most kappa, taking the lowest estimated action rate.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

GRID = [60, 120, 180, 240, 300, 360, 420]       # nominal action times (s)
NEVER = 10_000.0                                # "never act" coded as a time after T_MAX
ARMS = GRID + [NEVER]
HS = [135, 240, 480]
D_LO, D_HI = 90, 510
D_GRID = np.arange(D_LO, D_HI + 1, dtype=float)
CURE_MARGIN = 5.0                                # recovery this long before the fault's end counts as cured by the action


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


def choose(Pb, Rb, P0, R0, kappa, q=0.95, allowed=None, return_ok=False):
    """Latest-action rule: among arms whose bootstrap q-quantile of the loss p(60)-p(a) is <= kappa,
    take the one with the lowest estimated action rate (ties: the earlier arm). Returns arm index per H.
    allowed: optional boolean mask of arms that may be chosen (arms with data); acting at 60 s always may.
    return_ok: also return the safe set, a boolean mask per H (the arms the evidence allows)."""
    out, oks = [], []
    for j in range(len(HS)):
        loss = Pb[:, 0, j][:, None] - Pb[:, :, j]
        ok = np.quantile(loss, q, axis=0) <= kappa
        if allowed is not None:
            ok &= np.asarray(allowed, bool)
        ok[0] = True
        cand = [i for i in range(len(ARMS)) if ok[i]]
        out.append(min(cand, key=lambda i: (round(R0[i], 6), i)))
        oks.append(ok.copy())
    return (out, np.array(oks)) if return_ok else out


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
