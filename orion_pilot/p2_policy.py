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


def choose(Pb, Rb, P0, R0, kappa, q=0.95, allowed=None, return_ok=False, sequential=True):
    """Selection rule. For each deadline H, the waits are tested in a fixed order (60, 120, ..., 420 s, never):
    a wait passes if the bootstrap q-quantile of its loss p(60) - p(a) is <= kappa. With sequential=True (the
    pre-registered rule, 18 Dec 2026) testing stops at the first wait that fails, so only an unbroken run of
    passing waits from 60 s onward can be chosen (fixed-sequence testing: no extra allowance is needed for
    picking among several waits). Among the waits that pass, the one with the lowest estimated action rate is
    taken (ties: the earlier wait). kappa is a selection tolerance, not a guarantee: the confirmatory test of
    the chosen policy is the held-out randomised evaluation in testbed/p2_analyze.py.
    allowed: optional mask of waits that may be chosen (waits with data); a wait without data is skipped, not
    failed. Acting at 60 s always passes. return_ok: also return the passing set, a boolean mask per H."""
    out, oks = [], []
    for j in range(len(HS)):
        loss = Pb[:, 0, j][:, None] - Pb[:, :, j]
        passed = np.quantile(loss, q, axis=0) <= kappa
        allow = np.ones(len(ARMS), bool) if allowed is None else np.asarray(allowed, bool)
        ok = np.zeros(len(ARMS), bool)
        ok[0] = True
        for i in range(1, len(ARMS)):
            if not allow[i]:
                continue
            if passed[i]:
                ok[i] = True
            elif sequential:
                break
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


# ---------------------------------------------------------------- observable-only gate (pre-freeze fix, 18 Dec 2026)
T_MAX = 600.0                                   # end of observation (s)
T_OBS = 480.0                                   # last recovery start that can be confirmed: a recovery counts only
                                                # after 120 s of good rounds (protocol timing.window_w_s), and
                                                # observation ends at 600 s; later recoveries are censored here
X_GRID = np.arange(0, int(T_MAX) + 1, dtype=float)


def _wkm(time, event, w):
    """Weighted Kaplan-Meier survival S(x) on X_GRID (whole seconds), one row per row of w (shape (B, n))."""
    ut = np.unique(time[event])
    B = w.shape[0]
    if len(ut) == 0:
        return np.ones((B, len(X_GRID)))
    at_risk = (time[None, :] >= ut[:, None]).astype(float)          # (U, n)
    dev = (event[None, :] & (time[None, :] == ut[:, None])).astype(float)
    Y, D = w @ at_risk.T, w @ dev.T                                 # (B, U)
    h = np.where(Y > 0, D / np.maximum(Y, 1e-12), 0.0)
    S_at = np.cumprod(1.0 - h, axis=1)                              # S just after each event time
    idx = np.searchsorted(ut, X_GRID, side="right") - 1             # last event time <= x
    return np.where(idx[None, :] >= 0, S_at[:, np.maximum(idx, 0)], 1.0)


def _at(S, x):
    """S on X_GRID read at times x (floor to whole seconds, clipped to the grid); S (B, G), x (..., ) -> (B, ...)."""
    i = np.clip(np.floor(np.asarray(x, float)), 0, len(X_GRID) - 1).astype(int)
    return S[:, i]


def model_obs(rows: dict, w: np.ndarray | None = None) -> tuple:
    """Predicted attainment p[a, H] and action rate r[a] from observables only: arm, whether and when the action
    ran, and the recovery start time. The fault duration d and its design distribution are NOT used.

    Natural recovery T_nat: observed when no action ran (the never arm, and every arm that recovered before its
    time); censored at the action time when an action ran; censored at T_OBS (480 s) when no recovery was seen. Its
    survival S(x) is a weighted Kaplan-Meier estimate (valid because the arm is randomised).
    Action: an action at t on a still-failing service makes it recover by t + y with probability
        1 - (1 - Q(y)) * S(t + y) / S(t)            (cure by the action, or natural recovery, independently)
    so Q(y) = 1 - sum[1{rs > t + y}] / sum[S(t + y) / S(t)] over acted episodes with t + y <= T_OBS (a ratio
    estimator pooled over all action times), made non-decreasing in y and capped at 1. Q may be NEGATIVE: an
    action that delays a recovery which was about to happen (for example by resetting readiness) shows up as
    fewer recoveries than natural recovery alone would give, so the model can predict harm as well as help.
    Attainment is floored at 1 - S(a + delay), the share recovered before the action could run.
    Then for a < H: p[a, H] = 1 - S(H) * (1 - Q(H - a - delay)); never or a >= H: p = 1 - S(H); r[a] = S(a + delay).
    Same output shapes as model_p: P (B, len(ARMS), len(HS)), R (B, len(ARMS))."""
    a, rs, acted, t = (np.asarray(rows[k]) for k in ("a", "rs", "acted", "t"))
    acted = acted.astype(bool)
    n = len(a)
    w = np.ones((1, n)) if w is None else np.atleast_2d(np.asarray(w, float))
    B = w.shape[0]
    fin = np.isfinite(rs) & (rs <= T_OBS)
    tt = np.where(acted, np.nan_to_num(t, nan=0.0), 0.0)
    time = np.where(acted, tt, np.where(fin, rs, T_OBS))
    event = (~acted) & fin
    S = _wkm(time, event, w)
    dl = np.where(acted, tt - np.where(a >= NEVER, 0.0, a), 0.0)
    sa = float(acted.sum())
    delay = float((dl * acted).sum() / sa) if sa else 2.0            # one point value (a few seconds)
    ys = sorted({max(h - g - delay, 0.0) for h in HS for g in GRID if g < h})
    Q = np.zeros((B, len(ys)))
    ia = np.where(acted)[0]
    if len(ia):
        S_t = _at(S, tt[ia])                                       # (B, m)
        for k, y in enumerate(ys):
            ok = tt[ia] + y <= T_OBS
            if not ok.any() or y <= 0:
                continue
            S_ty = _at(S, tt[ia] + y)
            ratio = np.where(S_t > 0, S_ty / np.maximum(S_t, 1e-12), 0.0)
            still = (rs[ia] > tt[ia] + y).astype(float)
            wa = w[:, ia] * ok[None, :]
            den = (wa * ratio).sum(1)
            num = (wa * still[None, :]).sum(1)
            Q[:, k] = np.where(den > 0, 1.0 - num / np.maximum(den, 1e-12), 0.0)
        Q = np.maximum.accumulate(np.clip(Q, -1e6, 1.0), axis=1)
    qi = {y: k for k, y in enumerate(ys)}
    SH = np.stack([_at(S, h) for h in HS], axis=1)                  # (B, len(HS))
    P = np.zeros((B, len(ARMS), len(HS)))
    Rr = np.zeros((B, len(ARMS)))
    for i, g in enumerate(ARMS):
        if g < NEVER:
            Rr[:, i] = _at(S, g + delay)
        for j, h in enumerate(HS):
            if g >= NEVER or g >= h:
                P[:, i, j] = 1.0 - SH[:, j]
            else:
                P[:, i, j] = np.clip(1.0 - SH[:, j] * (1.0 - Q[:, qi[max(h - g - delay, 0.0)]]),
                                     1.0 - _at(S, g + delay), 1.0)
    return P, Rr


def model_free(rows: dict, Y: np.ndarray, w: np.ndarray | None = None) -> tuple:
    """Empirical attainment and action rate per arm (the randomised arms need no model): weighted means of the
    observed outcomes Y (n, len(HS)) and of whether the action ran. Arms with no episode get NaN."""
    a, acted = np.asarray(rows["a"]), np.asarray(rows["acted"], bool)
    n = len(a)
    w = np.ones(n) if w is None else np.asarray(w, float)
    P = np.full((1, len(ARMS), len(HS)), np.nan)
    Rr = np.full((1, len(ARMS)), np.nan)
    for i, g in enumerate(ARMS):
        m = (a == g)
        s = (w * m).sum()
        if s > 0:
            P[0, i] = (w[m][:, None] * Y[m]).sum(0) / s
            Rr[0, i] = (w[m] * acted[m]).sum() / s
    return P, Rr


def model_hist(params, d, w=None):
    """History-informed gate: the parametric model of model_p, but the fault duration is integrated over the
    durations recorded in the training incidents (their empirical, weighted distribution), not over the design
    distribution. Assumes past incidents' fault-end times are known after the fact (as a postmortem records them);
    the current incident's duration is never used. params from fit_params(rows, w); d (n,), w (B, n) or None."""
    muL, sdL, mulogR, sdlogR, peff, delay, sdd = (np.atleast_1d(np.asarray(x, float)) for x in params)
    d = np.asarray(d, float)
    B = len(muL)
    w = np.ones((B, len(d))) if w is None else np.broadcast_to(np.atleast_2d(np.asarray(w, float)), (B, len(d)))
    wn = w / np.maximum(w.sum(1, keepdims=True), 1e-12)

    def F(x):                                    # P(T_nat <= x), shape (B,)
        x = np.broadcast_to(np.atleast_1d(np.asarray(x, float)), (B,))[:, None]
        return (wn * norm.cdf((x - d[None, :] - muL[:, None]) / sdL[:, None])).sum(1)

    P = np.zeros((B, len(ARMS), len(HS)))
    Rr = np.zeros((B, len(ARMS)))
    FH = np.stack([F(h) for h in HS], axis=1)
    for i, a in enumerate(ARMS):
        if a >= NEVER:
            P[:, i, :] = FH
            continue
        Rr[:, i] = 1.0 - F(a + delay)
        for j, h in enumerate(HS):
            pr = cure_cdf(h - a, mulogR, sdlogR, delay, sdd)
            P[:, i, j] = FH[:, j] + (1.0 - FH[:, j]) * peff * pr
    return P, Rr
