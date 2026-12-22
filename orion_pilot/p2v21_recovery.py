"""Paper 2, protocol v2.1, Section 8.1, Steps 1-2. Pure numpy/scipy; no cluster access.

Step 1  Kaplan-Meier curve of natural onset. An episode in arm T is censored at T - margin (10 s) by
        assignment, whether or not its action ran; its onset counts as an event only if it is <= T - margin.
        Never-arm episodes are followed to the horizon (480 s).
Step 2  Restart model under the min model: for an episode acted at time a, onset O = min(T0, a + R*),
        R* = R with probability p_eff, else infinity; log R ~ Normal(mu + beta*(a - 60), sigma).
        Onsets are on a probe grid of width DELTA, so each acted episode contributes an interval probability
            [S0(o - DELTA) S_R(o - DELTA - a) - S0(o) S_R(o - a)] / S0(T - d1_span)
        and an acted episode without onset by the horizon contributes S0(H) S_R(H - a) / S0(T - d1_span).
        Acted episodes are those rule D1 did not skip, i.e. natural onset after T - d1_span (6 s).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, norm

HORIZON = 480.0
DELTA = 2.0
MARGIN = 10.0
D1_SPAN = 6.0


class StepSurvival:
    """Right-continuous step function S(t) = P(T0 > t) from Kaplan-Meier."""

    def __init__(self, times: np.ndarray, surv: np.ndarray, last: float):
        self.times, self.surv, self.last = times, surv, last

    def __call__(self, t):
        t = np.asarray(t, float)
        if len(self.times) == 0:
            return np.ones_like(t)                     # no events: S = 1
        idx = np.searchsorted(self.times, t, side="right") - 1
        out = np.where(idx >= 0, self.surv[np.clip(idx, 0, None)], 1.0)
        return out


def km_natural(onset, assigned_T, horizon: float = HORIZON, margin: float = MARGIN) -> StepSurvival:
    """onset: natural/observed onset per episode (np.inf if none by horizon).
    assigned_T: assigned action time, np.inf (or None) for the never arm."""
    onset = np.asarray(onset, float)
    T = np.array([np.inf if x is None else x for x in assigned_T], float)
    c = np.where(np.isfinite(T), T - margin, horizon)
    c = np.minimum(c, horizon)
    event = onset <= c
    time = np.where(event, onset, c)
    ev_t = np.unique(time[event])
    s, surv = 1.0, []
    for u in ev_t:
        at_risk = np.sum(time >= u)
        d = np.sum((time == u) & event)
        s *= 1.0 - d / at_risk
        surv.append(s)
    return StepSurvival(ev_t, np.array(surv), float(np.max(time)) if len(time) else 0.0)


def _sr(x, a, mu, beta, sigma, peff):
    x = np.asarray(x, float)
    pos = x > 0
    z = np.where(pos, (np.log(np.where(pos, x, 1.0)) - mu - beta * (a - 60.0)) / sigma, -np.inf)
    return np.where(pos, 1.0 - peff * norm.cdf(z), 1.0)


def loglik(params, S0, a, T, onset, horizon=HORIZON, delta=DELTA, d1_span=D1_SPAN):
    mu, beta, sigma, peff = params
    a, T, onset = (np.asarray(v, float) for v in (a, T, onset))
    den = np.maximum(S0(T - d1_span), 1e-12)
    obs = onset <= horizon
    o = np.where(obs, onset, horizon)
    num_obs = S0(o - delta) * _sr(o - delta - a, a, mu, beta, sigma, peff) - S0(o) * _sr(o - a, a, mu, beta, sigma, peff)
    num_cen = S0(horizon) * _sr(horizon - a, a, mu, beta, sigma, peff)
    p = np.where(obs, num_obs, num_cen) / den
    return float(np.sum(np.log(np.maximum(p, 1e-300))))


def fit_restart(S0, a, T, onset, starts=None):
    """Maximum likelihood for (mu, beta, sigma, p_eff). Returns dict with estimates, loglik, convergence,
    approximate SEs from the numerical Hessian (on the transformed scale), and the p_eff = 0 test."""
    a = np.asarray(a, float)
    gap = np.asarray(onset, float) - a
    g = gap[(gap > 0) & np.isfinite(gap)]
    m0 = math.log(np.median(g)) if len(g) else 4.0
    starts = starts or [(m0, 0.0, -1.0, 2.0), (m0, 0.0, -3.0, 2.0), (m0 + 0.5, 0.0, -0.5, 0.0)]

    def nll(th):
        mu, beta, ls, lp = th
        return -loglik((mu, beta, math.exp(ls), expit(lp)), S0, a, T, onset)

    best = None
    for st in starts:
        r = minimize(nll, np.array(st, float), method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    est = {"mu": th[0], "beta": th[1], "sigma": math.exp(th[2]), "p_eff": float(expit(th[3]))}
    ll1 = -best.fun
    ll0 = loglik((0.0, 0.0, 1.0, 0.0), S0, a, T, onset)          # p_eff = 0: restart parameters unused
    lr = max(0.0, 2 * (ll1 - ll0))
    # Approximate reference (0.5 chi2_1 mixture). Restart parameters are unidentified under p_eff = 0,
    # so this reference is approximate; T5 checks the rule's error rate.
    p0 = 0.5 * chi2.sf(lr, 1)
    se = _hessian_se(nll, th)
    return {"est": est, "theta": th, "se_theta": se, "loglik": ll1, "converged": bool(best.success),
            "lr_peff0": lr, "p_peff0": p0, "peff_zero": bool(p0 >= 0.05)}


def _hessian_se(f, th, h=1e-4):
    k = len(th)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (f(th + e_i + e_j) - f(th + e_i - e_j) - f(th - e_i + e_j) + f(th - e_i - e_j)) / (4 * h * h)
    try:
        cov = np.linalg.inv(H)
        return np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)


# ---------------------------------------------------------------- v2.1 joint model (replaces Step 1 KM in the gate)
# Natural onset: piecewise-constant hazard on bins of BIN_W seconds over [0, HORIZON], log-hazards smoothed by a
# fixed ridge penalty on second differences. Fitted jointly with the restart model by the full likelihood of
# all episodes. Rule D1 is a deterministic function of the natural process, so selection into "acted" is
# modelled, not censored:
#   not acted (never arm, or D1 skipped, or onset before the action ran): P(T0 in (o - DELTA, o])  or  S0(H)
#   acted at a:   S0(o - DELTA) S_R(o - DELTA - a) - S0(o) S_R(o - a)   or   S0(H) S_R(H - a)
BIN_W = 40.0
EDGES = np.arange(0.0, HORIZON + BIN_W, BIN_W)
RIDGE = 1.0


def _cumhaz(t, eta):
    t = np.asarray(t, float)[..., None]
    lo, w = EDGES[:-1], BIN_W
    ov = np.clip(t - lo, 0.0, w)
    ov[..., -1] = np.clip(t[..., 0] - lo[-1], 0.0, None)          # last bin extends past the horizon
    return (ov * np.exp(eta)).sum(-1)


def s0_pw(t, eta):
    return np.exp(-_cumhaz(np.maximum(np.asarray(t, float), 0.0), eta))


def joint_loglik(eta, rest, a, onset, peff_zero=False, horizon=HORIZON, delta=DELTA, w=None):
    """a: executed action time per episode (nan if no action ran); onset on the grid (inf if none by H).
    w: optional per-episode weights (session-bootstrap counts); None means 1 for every episode."""
    a, onset = np.asarray(a, float), np.asarray(onset, float)
    acted = np.isfinite(a)
    obs = onset <= horizon
    o = np.where(obs, onset, horizon)
    s_lo, s_hi = s0_pw(o - delta, eta), s0_pw(o, eta)
    if peff_zero:
        r_lo = r_hi = np.ones_like(o)
    else:
        mu, beta, sigma, peff = rest
        aa = np.where(acted, a, 0.0)
        r_lo = np.where(acted, _sr(o - delta - aa, aa, mu, beta, sigma, peff), 1.0)
        r_hi = np.where(acted, _sr(o - aa, aa, mu, beta, sigma, peff), 1.0)
    p = np.where(obs, s_lo * r_lo - s_hi * r_hi, s_hi * r_hi)
    lp = np.log(np.maximum(p, 1e-300))
    return float(np.sum(lp if w is None else np.asarray(w, float) * lp))


def _penalty(eta, ridge=RIDGE):
    d2 = eta[2:] - 2 * eta[1:-1] + eta[:-2]
    return ridge * float(np.sum(d2 ** 2))


REST_BOUNDS = [(0.0, 7.0), (-0.05, 0.05), (math.log(0.005), math.log(5.0)), (-12, 12)]


def _eta_start(onset, w):
    nb = len(EDGES) - 1
    w = np.ones(len(onset)) if w is None else np.asarray(w, float)
    ev = float(np.sum(w * np.isfinite(onset)))
    expo = float(np.sum(w * np.minimum(np.where(np.isfinite(onset), onset, HORIZON), HORIZON)))
    return np.full(nb, math.log(max(ev, 1.0) / max(expo, 1.0)))


def fit_joint(a, onset, ridge=RIDGE, w=None, start=None, with_se=True):
    """Joint penalised MLE. Returns natural curve parameters, restart estimates, the p_eff = 0 comparison.
    w: per-episode weights (bootstrap). start: a previous fit; if given, one local start from it (bootstrap
    refits), otherwise three starts. with_se: numerical-Hessian SEs of the restart parameters."""
    from scipy.optimize import minimize as _min
    a, onset = np.asarray(a, float), np.asarray(onset, float)
    nb = len(EDGES) - 1
    eb = [(-20.0, 2.0)] * nb

    def nll1(th):
        eta, (mu, beta, ls, lp) = th[:nb], th[nb:]
        return -joint_loglik(eta, (mu, beta, math.exp(ls), expit(lp)), a, onset, w=w) + _penalty(eta, ridge)

    def fg1(th):
        return joint_nll_grad(th, a, onset, ridge, w)

    if start is not None:
        x0 = np.concatenate([start["eta"], start["theta_rest"]])
        best = _min(fg1, x0, jac=True, method="L-BFGS-B", bounds=eb + REST_BOUNDS)
        th = best.x
        eta, (mu, beta, ls, lp) = th[:nb], th[nb:]
        return {"eta": eta, "est": {"mu": mu, "beta": beta, "sigma": math.exp(ls), "p_eff": float(expit(lp))},
                "theta_rest": np.array([mu, beta, ls, lp]), "converged": bool(best.success)}

    def nll0(eta):
        return -joint_loglik(eta, None, a, onset, peff_zero=True, w=w) + _penalty(eta, ridge)

    r0 = _min(lambda e: joint_nll_grad(e, a, onset, ridge, w, peff_zero=True), _eta_start(onset, w), jac=True,
              method="L-BFGS-B", bounds=eb)
    gap = onset - a
    g = gap[np.isfinite(gap) & (gap > 0)]
    m0 = min(max(math.log(np.median(g)), 0.5), 6.5) if len(g) else 4.0

    best = None
    for st in [(m0, 0.0, -2.0, 2.0), (m0, 0.0, -0.5, 0.0), (m0 - 0.3, 0.0, -3.0, 3.0)]:
        x0 = np.concatenate([r0.x, st])
        r = _min(fg1, x0, jac=True, method="L-BFGS-B", bounds=eb + REST_BOUNDS)
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    eta, (mu, beta, ls, lp) = th[:nb], th[nb:]
    lr = max(0.0, 2 * (r0.fun - best.fun))
    p0 = 0.5 * chi2.sf(lr, 1)        # approximate; restart parameters unidentified under p_eff = 0
    se = _hessian_se(nll1, th)[nb:] if with_se else np.full(4, np.nan)
    return {"eta": eta, "eta0": r0.x, "est": {"mu": mu, "beta": beta, "sigma": math.exp(ls), "p_eff": float(expit(lp))},
            "theta_rest": np.array([mu, beta, ls, lp]), "se_rest": se, "converged": bool(best.success),
            "lr_peff0": lr, "p_peff0": p0, "peff_zero": bool(p0 >= 0.05)}


# ---------------------------------------------------------------- v2.1 no-effect rule (replaces the LR test)
WINDOW = 120.0


def no_effect_stat(T, onset, window=WINDOW, d1_span=D1_SPAN):
    """Among episodes with an action time T that were still failing at T - d1_span, the share whose onset
    comes within `window` s after T. Under the sharp null (acting changes no onset) onsets do not depend on T."""
    T, onset = np.asarray(T, float), np.asarray(onset, float)
    elig = np.isfinite(T) & (onset > T - d1_span)
    if not elig.any():
        return 0.0
    return float(np.mean(onset[elig] <= T[elig] + window))


def no_effect_test(T, onset, rng, groups=None, n_perm=2000, window=WINDOW):
    """Exact randomisation test of the sharp null of no action effect. Arms are re-drawn within `groups`
    (the permuted blocks of the design; in simulation, any exchangeable grouping). One-sided p-value."""
    T = np.asarray(T, float)
    groups = np.zeros(len(T), int) if groups is None else np.asarray(groups)
    obs = no_effect_stat(T, onset, window)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    ge = 1
    for _ in range(n_perm):
        Tp = T.copy()
        for ix in idx:
            Tp[ix] = T[rng.permutation(ix)]
        ge += no_effect_stat(Tp, onset, window) >= obs
    return obs, ge / (n_perm + 1)


def fit_symptom(T, a, onset, rng, groups=None, n_perm=2000, alpha=0.05):  # noqa: D401
    """Protocol v2.1 Steps 1-2 for one symptom on training data.
    1. Randomisation test of no action effect (within design blocks). If p >= alpha: p_eff = 0 and only the
       natural curve is fitted. 2. Otherwise the joint penalised likelihood (natural hazard + restart model)."""
    stat, p = no_effect_test(T, onset, rng, groups=groups, n_perm=n_perm)
    if p >= alpha:
        f = fit_joint_null(a, onset)
        f.update({"no_effect_p": p, "no_effect_stat": stat, "peff_zero": True})
        return f
    f = fit_joint(a, onset)
    f.update({"no_effect_p": p, "no_effect_stat": stat, "peff_zero": False})
    return f


def fit_joint_null(a, onset, ridge=RIDGE, w=None, start=None):
    """Natural curve only (p_eff = 0). w and start as in fit_joint."""
    from scipy.optimize import minimize as _min
    a, onset = np.asarray(a, float), np.asarray(onset, float)
    nb = len(EDGES) - 1
    eta0 = start["eta"] if start is not None else _eta_start(onset, w)
    r0 = _min(lambda e: joint_nll_grad(e, a, onset, ridge, w, peff_zero=True), eta0, jac=True,
              method="L-BFGS-B", bounds=[(-20.0, 2.0)] * nb)
    return {"eta": r0.x, "eta0": r0.x, "est": {"mu": float("nan"), "beta": 0.0, "sigma": float("nan"), "p_eff": 0.0},
            "converged": bool(r0.success)}


def predicted_attainment(f, T, H, delay=2.0):
    """Step 3 under the min model: A(T) = F0(H) + (1 - F0(H)) P(R* <= H - T)."""
    F = 1.0 - float(s0_pw(H, f["eta"]))
    e = f["est"]
    if f.get("peff_zero") or not np.isfinite(T):
        return F
    x = H - (T + delay)
    if x <= 0:
        return F
    pr = e["p_eff"] * norm.cdf((math.log(x) - e["mu"] - e["beta"] * (T + delay - 60.0)) / e["sigma"])
    return F + (1.0 - F) * pr


# ---------------------------------------------------------------- analytic gradient (speed only; same objective)
def _ov(t):
    """Exposure of time t in each hazard bin, shape (..., nb)."""
    t = np.maximum(np.asarray(t, float), 0.0)[..., None]
    lo = EDGES[:-1]
    ov = np.clip(t - lo, 0.0, BIN_W)
    ov[..., -1] = np.clip(t[..., 0] - lo[-1], 0.0, None)
    return ov


def _sr_grad(x, a, mu, beta, ls, lp):
    """S_R(x) and its gradient with respect to (mu, beta, log sigma, logit p_eff); x <= 0 gives 1 and 0."""
    from scipy.stats import norm as _n
    x = np.asarray(x, float)
    sigma, peff = math.exp(ls), float(expit(lp))
    pos = x > 0
    z = np.where(pos, (np.log(np.where(pos, x, 1.0)) - mu - beta * (a - 60.0)) / sigma, 0.0)
    Phi, phi = _n.cdf(z), _n.pdf(z)
    S = np.where(pos, 1.0 - peff * Phi, 1.0)
    dz = np.stack([-np.ones_like(z) / sigma, -(a - 60.0) / sigma, -z], axis=-1)
    g = -peff * phi[..., None] * dz
    g = np.concatenate([g, (-Phi * peff * (1 - peff))[..., None]], axis=-1)
    g = np.where(pos[..., None], g, 0.0)
    return S, g


def joint_nll_grad(th, a, onset, ridge=RIDGE, w=None, peff_zero=False, horizon=HORIZON, delta=DELTA):
    """Penalised negative log-likelihood of the joint model and its gradient. th = (eta[nb], mu, beta, ls, lp);
    with peff_zero, th = eta only."""
    nb = len(EDGES) - 1
    a, onset = np.asarray(a, float), np.asarray(onset, float)
    w = np.ones(len(a)) if w is None else np.asarray(w, float)
    eta = th[:nb]
    he = np.exp(eta)
    acted = np.isfinite(a)
    obs = onset <= horizon
    o = np.where(obs, onset, horizon)
    ov_lo, ov_hi = _ov(o - delta), _ov(o)
    s_lo, s_hi = np.exp(-(ov_lo * he).sum(-1)), np.exp(-(ov_hi * he).sum(-1))
    ds_lo, ds_hi = -s_lo[:, None] * ov_lo * he, -s_hi[:, None] * ov_hi * he
    if peff_zero:
        r_lo = r_hi = np.ones_like(o)
        g_lo = g_hi = np.zeros((len(o), 4))
    else:
        mu, beta, ls, lp = th[nb:]
        aa = np.where(acted, a, 0.0)
        r_lo, g_lo = _sr_grad(o - delta - aa, aa, mu, beta, ls, lp)
        r_hi, g_hi = _sr_grad(o - aa, aa, mu, beta, ls, lp)
        r_lo, r_hi = np.where(acted, r_lo, 1.0), np.where(acted, r_hi, 1.0)
        g_lo, g_hi = np.where(acted[:, None], g_lo, 0.0), np.where(acted[:, None], g_hi, 0.0)
    pr = np.where(obs, s_lo * r_lo - s_hi * r_hi, s_hi * r_hi)
    dp_eta = np.where(obs[:, None], ds_lo * r_lo[:, None] - ds_hi * r_hi[:, None], ds_hi * r_hi[:, None])
    dp_rest = np.where(obs[:, None], s_lo[:, None] * g_lo - s_hi[:, None] * g_hi, s_hi[:, None] * g_hi)
    pc = np.maximum(pr, 1e-300)
    live = (pr > 1e-300) * w
    f = -float(np.sum(w * np.log(pc)))
    g_eta = -((live / pc)[:, None] * dp_eta).sum(0)
    d2 = eta[2:] - 2 * eta[1:-1] + eta[:-2]
    f += ridge * float(np.sum(d2 ** 2))
    gp = np.zeros(nb)
    gp[2:] += 2 * ridge * d2
    gp[1:-1] -= 4 * ridge * d2
    gp[:-2] += 2 * ridge * d2
    g_eta = g_eta + gp
    if peff_zero:
        return f, g_eta
    g_rest = -((live / pc)[:, None] * dp_rest).sum(0)
    return f, np.concatenate([g_eta, g_rest])
