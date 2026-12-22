"""Paper 2, protocol v2.1, Section 8: the corrected gate G (Steps 3-5) and comparison policies B1-B7.

Separate from the v1 / 18-19 Dec code on purpose: this module imports nothing from p2_policy.py or
p2_analyze.py. Steps 1-2 (the joint natural-recovery and restart fit, and the no-effect rule) are in
p2v21_recovery.py.

Information access (protocol Section 8.2, enforced here). Every fitting function receives a PolicyView,
which holds only the columns G and B3-B7 may use: the symptom, the assigned arm, the executed action
time, the onset on the probe grid, the outcomes Y_H, whether the action ran, and the session and block
labels (needed to resample whole sessions and to re-draw arms within blocks). The fault type and the
drawn duration d can never enter a PolicyView; building one with them raises, and reading any other
column raises.

Arms are indexed 0..7: action at 60, 120, ..., 420 s, then never (index 7). Deadlines HS = 135, 240, 480 s.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from orion_pilot import p2v21_recovery as REC

ARMS = [60.0, 120.0, 180.0, 240.0, 300.0, 360.0, 420.0, math.inf]
NA = len(ARMS)
NEVER = NA - 1
HS = [135.0, 240.0, 480.0]
KAPPA = 0.02
S_FLOOR = 0.005
B_GATE = 2000
Q = 0.95
FORMS = ("perc", "basic")
B7_RIDGE = 1.0          # ridge weight on second differences across the 7 action times; fixed in T5 (Section 8.2)
TIE_TOL = 0.01          # Step 5 "ties" (v2.2 amendment, approved 22 Dec 2026): predicted action rates within 0.01 of
                        # the lowest count as tied, and the earliest of them wins. A smaller saving is below what the
                        # smoothed natural-recovery curve can resolve (T5 S0: 0.991 vs 0.998 predicted, 1.000 true).
B7_COEF_BOUND = 10.0    # numerical bound on B7's logits (|b| <= 10, p in [4.5e-5, 1 - 4.5e-5]) under separation

ALLOWED = frozenset({"sym", "T", "a", "onset", "Y", "acted", "session", "block"})
FORBIDDEN = frozenset({"type", "cls", "d", "fault_duration_s", "half_outcomes"})


class PolicyView:
    """Read-only column access limited to ALLOWED. Records which columns were read (for the tests)."""

    def __init__(self, cols: dict):
        bad = set(cols) - ALLOWED
        if bad:
            raise ValueError(f"columns not allowed for policy fitting: {sorted(bad)}")
        self._c = {k: np.asarray(v) for k, v in cols.items()}
        self.read: set = set()

    def __getitem__(self, k):
        if k not in ALLOWED:
            raise KeyError(f"policy fitting may not read column {k!r}")
        self.read.add(k)
        return self._c[k]

    def __len__(self):
        return len(next(iter(self._c.values()))) if self._c else 0

    def subset(self, idx) -> "PolicyView":
        return PolicyView({k: v[idx] for k, v in self._c.items()})

    def keys(self):
        return self._c.keys()


def view_of(table: dict, idx=None) -> PolicyView:
    """Build a PolicyView from an analysis table (which also holds type and d); idx selects rows."""
    idx = np.arange(len(table["T"])) if idx is None else np.asarray(idx)
    return PolicyView({k: np.asarray(table[k])[idx] for k in ALLOWED})


# ---------------------------------------------------------------- helpers
def arm_index(T) -> np.ndarray:
    T = np.asarray(T, float)
    out = np.full(len(T), NEVER, int)
    for i, t in enumerate(ARMS[:-1]):
        out[T == t] = i
    return out


def session_boot_weights(sessions, rng, B: int) -> np.ndarray:
    """(B, n) multinomial counts per session, mapped to episodes (whole-session resampling)."""
    sess = np.asarray(sessions)
    ids = np.unique(sess)
    cnt = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), B).astype(float)
    return cnt[:, np.searchsorted(ids, sess)]


def action_delay(v: PolicyView) -> float:
    """Mean executed-minus-assigned action time in the training data (observable); 2 s if none."""
    a, T = v["a"].astype(float), v["T"].astype(float)
    m = np.isfinite(a) & np.isfinite(T)
    return float(np.mean(a[m] - T[m])) if m.any() else 2.0


# ---------------------------------------------------------------- Step 3: curves from a fitted model
def curves(f: dict, delay: float):
    """Predicted attainment A[arm, H] under the min model and predicted action rate R[arm].
    R(T) = P(natural onset after T - D1_SPAN) = S0(T - 6 s): rule D1 skips the action otherwise. R(never) = 0."""
    A = np.zeros((NA, len(HS)))
    R = np.zeros(NA)
    for i, t in enumerate(ARMS):
        for j, h in enumerate(HS):
            A[i, j] = REC.predicted_attainment(f, t, h, delay=delay)
        R[i] = 0.0 if not math.isfinite(t) else float(REC.s0_pw(t - REC.D1_SPAN, f["eta"]))
    return A, R


# ---------------------------------------------------------------- Steps 4-5: bound and choice
def bound_and_choose(A_hat, R_hat, A_boot, kappa=KAPPA, form="perc", pointwise=False, allowed=None):
    """For one deadline. A_hat: (NA,), R_hat: (NA,), A_boot: (B, NA) bootstrap attainment.
    Loss(T) = A(60) - A(T). s(T) = bootstrap SD floored at S_FLOOR. Times whose loss is identically zero
    (point and every bootstrap draw) are always eligible and left out of the maximum.
    Simultaneous (Step 4): M_b = max_T (L_b - L)/s (perc) or max_T (L - L_b)/s (basic); c = 95th pct;
    UCB = L + c s. Pointwise (B6): the same form with the 95th percentile taken separately for each T.
    Step 5: eligible = {60 s} U {T: UCB <= kappa}; lowest predicted action rate, ties to the earlier time.
    Returns (choice index, UCB array (nan for 60 s), c)."""
    if form not in FORMS:
        raise ValueError(form)
    A_hat, R_hat, A_boot = np.asarray(A_hat, float), np.asarray(R_hat, float), np.asarray(A_boot, float)
    L = A_hat[0] - A_hat
    Lb = A_boot[:, [0]] - A_boot
    zero = (np.abs(L) < 1e-12) & np.all(np.abs(Lb) < 1e-12, axis=0)
    zero[0] = True
    s = np.maximum(np.std(Lb, axis=0, ddof=1) if len(Lb) > 1 else np.zeros(NA), S_FLOOR)
    z = (Lb - L) / s if form == "perc" else (L - Lb) / s
    ucb = np.full(NA, np.nan)
    ucb[zero] = 0.0
    keep = ~zero
    c = float("nan")
    if keep.any():
        if pointwise:
            ucb[keep] = L[keep] + np.quantile(z[:, keep], Q, axis=0) * s[keep]
        else:
            c = float(np.quantile(z[:, keep].max(axis=1), Q))
            ucb[keep] = L[keep] + c * s[keep]
    ucb[0] = np.nan
    elig = zero | (np.nan_to_num(ucb, nan=np.inf) <= kappa)
    elig[0] = True
    if allowed is not None:
        elig &= np.asarray(allowed, bool)
        elig[0] = True
    return _pick(elig, R_hat), ucb, c


def _pick(elig, R_hat, tie_tol=None):
    """Lowest predicted action rate among eligible arms; ties (within tie_tol) to the earliest time."""
    tol = TIE_TOL if tie_tol is None else tie_tol
    cand = [i for i in range(NA) if elig[i]]
    rmin = min(float(R_hat[i]) for i in cand)
    return min(i for i in cand if float(R_hat[i]) <= rmin + tol + 1e-12)


def choose_point(A_hat, R_hat, kappa=KAPPA, allowed=None):
    """B4: eligible if the point loss is within kappa; lowest observed action rate; ties to the earlier time."""
    L = A_hat[0] - np.asarray(A_hat, float)
    elig = np.nan_to_num(L, nan=np.inf) <= kappa
    elig[0] = True
    if allowed is not None:
        elig &= np.asarray(allowed, bool)
        elig[0] = True
    return _pick(elig, R_hat)


# ---------------------------------------------------------------- model-based fits per symptom (G, B3, B6)
def fit_symptom_model(v: PolicyView, rng, n_perm: int = 2000) -> dict:
    """Steps 1-2 on one symptom's training episodes. Groups for the no-effect test: the design blocks."""
    T, a, onset = v["T"].astype(float), v["a"].astype(float), v["onset"].astype(float)
    blocks = v["block"]
    _, groups = np.unique(blocks, return_inverse=True)
    f = REC.fit_symptom(T, a, onset, rng, groups=groups, n_perm=n_perm)
    f["delay"] = action_delay(v)
    return f


def refit_weighted(v: PolicyView, f: dict, w) -> dict:
    """Bootstrap refit with session-count weights, starting from the training-data fit. The no-effect decision
    made on the training data is held fixed (the bootstrap measures estimation uncertainty given that decision)."""
    a, onset = v["a"].astype(float), v["onset"].astype(float)
    if f["peff_zero"]:
        g = REC.fit_joint_null(a, onset, w=w, start=f)
        g["peff_zero"] = True
    else:
        g = REC.fit_joint(a, onset, w=w, start=f, with_se=False)
        g["peff_zero"] = False
    return g


def fit_model_policies(v: PolicyView, rng, B: int = B_GATE, form: str = "perc", kappa: float = KAPPA,
                       n_perm: int = 2000) -> dict:
    """G, B6 (pointwise) and B3 (pooled best fixed wait) from one training set. Whole training sessions are
    resampled B times; every symptom is refitted on the same resample so that B3's pooled bound is coherent.
    Returns per-symptom choices, curves, bounds and the convergence flags used by the fallback rule."""
    sym = np.asarray(v["sym"])
    syms = sorted(set(sym.tolist()))
    W = session_boot_weights(v["session"], rng, B)
    out = {"syms": syms, "form": form, "kappa": kappa, "per_sym": {}}
    pooled_A, pooled_R, pooled_Ab = [], [], []
    for s in syms:
        idx = np.flatnonzero(sym == s)
        vs = v.subset(idx)
        f = fit_symptom_model(vs, rng, n_perm=n_perm)
        A, R = curves(f, f["delay"])
        Ab = np.zeros((B, NA, len(HS)))
        conv_b = 0
        for b in range(B):
            g = refit_weighted(vs, f, W[b, idx])
            conv_b += bool(g.get("converged", True))
            Ab[b], _ = curves(g, f["delay"])
        present = np.array([np.any(arm_index(vs["T"]) == i) for i in range(NA)])
        rec = {"fit": f, "A": A, "R": R, "converged": bool(f.get("converged", True)), "boot_converged": conv_b / B,
               "present": present, "Ab": Ab, "G": [], "B6": [], "ucb_G": [], "ucb_B6": [], "c_G": []}
        for j in range(len(HS)):
            ch, ucb, c = bound_and_choose(A[:, j], R, Ab[:, :, j], kappa, form, False, present)
            rec["G"].append(ch); rec["ucb_G"].append(ucb); rec["c_G"].append(c)
            ch6, ucb6, _ = bound_and_choose(A[:, j], R, Ab[:, :, j], kappa, form, True, present)
            rec["B6"].append(ch6); rec["ucb_B6"].append(ucb6)
        out["per_sym"][s] = rec
        pooled_A.append(A); pooled_R.append(R); pooled_Ab.append(Ab)
    pA, pR, pAb = np.mean(pooled_A, 0), np.mean(pooled_R, 0), np.mean(pooled_Ab, 0)
    present_all = np.array([np.any(arm_index(v["T"]) == i) for i in range(NA)])
    out["B3"] = [bound_and_choose(pA[:, j], pR, pAb[:, :, j], kappa, form, False, present_all)[0]
                 for j in range(len(HS))]
    out["pooled"] = {"A": pA, "R": pR, "Ab": pAb, "present": present_all}
    return out


# ---------------------------------------------------------------- model-free rules (B4, B5)
def hajek_curves(v: PolicyView, w=None):
    """Per-arm attainment (share with Y_H = 1) and action rate (share executed); never-arm rate 0.
    Arms without data get nan attainment."""
    ai = arm_index(v["T"])
    Y, act = v["Y"].astype(float), v["acted"].astype(float)
    w = np.ones(len(ai)) if w is None else np.asarray(w, float)
    A = np.full((NA, len(HS)), np.nan)
    R = np.zeros(NA)
    for i in range(NA):
        m = (ai == i) * w
        if m.sum() > 0:
            A[i] = (m[:, None] * Y).sum(0) / m.sum()
            R[i] = 0.0 if i == NEVER else float((m * act).sum() / m.sum())
    return A, R


def fit_empirical_policies(v: PolicyView, rng, B: int = B_GATE, form: str = "perc", kappa: float = KAPPA) -> dict:
    sym = np.asarray(v["sym"])
    syms = sorted(set(sym.tolist()))
    W = session_boot_weights(v["session"], rng, B)
    out = {"syms": syms, "per_sym": {}}
    for s in syms:
        idx = np.flatnonzero(sym == s)
        vs = v.subset(idx)
        A, R = hajek_curves(vs)
        present = np.isfinite(A[:, 0])
        Ab = np.stack([hajek_curves(vs, W[b, idx])[0] for b in range(B)])
        Ab = np.where(np.isfinite(Ab), Ab, np.nanmean(Ab, axis=0, keepdims=True))   # a draw that lost an arm
        Ab = np.nan_to_num(Ab, nan=0.0)
        rec = {"A": A, "R": R, "Ab": Ab, "present": present, "B4": [], "B5": [], "ucb_B5": []}
        for j in range(len(HS)):
            rec["B4"].append(choose_point(np.nan_to_num(A[:, j], nan=-1.0), R, kappa, present))
            ch, ucb, _ = bound_and_choose(np.nan_to_num(A[:, j], nan=0.0), R, Ab[:, :, j], kappa, form, False, present)
            rec["B5"].append(ch); rec["ucb_B5"].append(ucb)
        out["per_sym"][s] = rec
    return out


# ---------------------------------------------------------------- B7: regularised direct policy
def _d2(n):
    D = np.zeros((n - 2, n))
    for k in range(n - 2):
        D[k, k:k + 3] = (1.0, -2.0, 1.0)
    return D


_D2_7 = _d2(7)


def fit_b7_curve(ai, y, w=None, ridge=B7_RIDGE):
    """Logistic model of Y_H on the 8 arms: logit p_i = b_i. b_0..b_6 (the seven action times) are smoothed by a
    ridge penalty on second differences; the never arm b_7 is free. No sign constraint. Returns p (NA,)."""
    ai, y = np.asarray(ai, int), np.asarray(y, float)
    w = np.ones(len(ai)) if w is None else np.asarray(w, float)
    n1 = np.array([np.sum(w * (ai == i) * y) for i in range(NA)])
    n0 = np.array([np.sum(w * (ai == i) * (1 - y)) for i in range(NA)])

    def f(b):
        p = expit(b)
        ll = n1 * np.log(np.maximum(p, 1e-300)) + n0 * np.log(np.maximum(1 - p, 1e-300))
        pen = ridge * np.sum((_D2_7 @ b[:7]) ** 2)
        g = -(n1 * (1 - p) - n0 * p)
        g[:7] += 2 * ridge * (_D2_7.T @ (_D2_7 @ b[:7]))
        return -ll.sum() + pen, g

    tot = n1 + n0
    b0 = np.where(tot > 0, np.log((n1 + 0.5) / (n0 + 0.5)), 0.0)
    r = minimize(f, np.clip(b0, -B7_COEF_BOUND, B7_COEF_BOUND), jac=True, method="L-BFGS-B",
                 bounds=[(-B7_COEF_BOUND, B7_COEF_BOUND)] * NA)
    return expit(r.x)


def fit_b7(v: PolicyView, rng, B: int = B_GATE, form: str = "perc", kappa: float = KAPPA, ridge=B7_RIDGE) -> dict:
    sym = np.asarray(v["sym"])
    syms = sorted(set(sym.tolist()))
    W = session_boot_weights(v["session"], rng, B)
    out = {"syms": syms, "ridge": ridge, "per_sym": {}}
    for s in syms:
        idx = np.flatnonzero(sym == s)
        vs = v.subset(idx)
        ai, Y = arm_index(vs["T"]), vs["Y"].astype(float)
        _, R = hajek_curves(vs)
        present = np.array([np.any(ai == i) for i in range(NA)])
        rec = {"R": R, "A": np.zeros((NA, len(HS))), "Ab": np.zeros((B, NA, len(HS))), "present": present,
               "B7": [], "ucb_B7": []}
        for j in range(len(HS)):
            A = fit_b7_curve(ai, Y[:, j], ridge=ridge)
            Ab = np.stack([fit_b7_curve(ai, Y[:, j], W[b, idx], ridge) for b in range(B)])
            rec["A"][:, j], rec["Ab"][:, :, j] = A, Ab
            ch, ucb, _ = bound_and_choose(A, R, Ab, kappa, form, False, present)
            rec["B7"].append(ch); rec["ucb_B7"].append(ucb)
        out["per_sym"][s] = rec
    return out


# ---------------------------------------------------------------- all policies from one training set
POLICIES = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "G")


def fit_all(v: PolicyView, rng, B: int = B_GATE, form: str = "perc", kappa: float = KAPPA, n_perm: int = 2000,
            b7_ridge: float = B7_RIDGE) -> dict:
    """Fit every statistical policy on one training set. Returns a frozen rule:
    {"choice": {policy: {symptom: [arm index per H]}}, "fallback": [symptoms where G used B7], ...}.
    Fallback rule (Section 8.1): if the joint fit does not converge for a symptom, G uses B7's choice there."""
    mod = fit_model_policies(v, rng, B, form, kappa, n_perm)
    emp = fit_empirical_policies(v, rng, B, form, kappa)
    b7 = fit_b7(v, rng, B, form, kappa, b7_ridge)
    syms = mod["syms"]
    ch = {p: {} for p in POLICIES}
    fallback = []
    for s in syms:
        ch["B1"][s] = [NEVER] * len(HS)
        ch["B2"][s] = [0] * len(HS)
        ch["B3"][s] = list(mod["B3"])
        ch["B4"][s] = list(emp["per_sym"][s]["B4"])
        ch["B5"][s] = list(emp["per_sym"][s]["B5"])
        ch["B6"][s] = list(mod["per_sym"][s]["B6"])
        ch["B7"][s] = list(b7["per_sym"][s]["B7"])
        if mod["per_sym"][s]["converged"]:
            ch["G"][s] = list(mod["per_sym"][s]["G"])
        else:
            ch["G"][s] = list(b7["per_sym"][s]["B7"])
            fallback.append(s)
    return {"choice": ch, "fallback": fallback, "model": mod, "empirical": emp, "b7": b7,
            "B3": list(mod["B3"]), "form": form, "kappa": kappa}


def rechoose(rule: dict, form: str, kappa: float | None = None) -> dict:
    """The same fitted models and bootstrap draws, with every bound-based choice (G, B3, B5, B6, B7) remade
    under another bound form or kappa. T5 uses it to compare the percentile and basic forms without refitting."""
    kappa = rule["kappa"] if kappa is None else kappa
    new = {"choice": {p: dict(v) for p, v in rule["choice"].items()}, "fallback": list(rule["fallback"]),
           "model": rule["model"], "empirical": rule["empirical"], "b7": rule["b7"], "form": form, "kappa": kappa}
    mod, emp, b7 = rule["model"], rule["empirical"], rule["b7"]
    pl = mod["pooled"]
    new["B3"] = [bound_and_choose(pl["A"][:, j], pl["R"], pl["Ab"][:, :, j], kappa, form, False, pl["present"])[0]
                 for j in range(len(HS))]
    for s in mod["syms"]:
        r = mod["per_sym"][s]
        g = [bound_and_choose(r["A"][:, j], r["R"], r["Ab"][:, :, j], kappa, form, False, r["present"])[0]
             for j in range(len(HS))]
        b6 = [bound_and_choose(r["A"][:, j], r["R"], r["Ab"][:, :, j], kappa, form, True, r["present"])[0]
              for j in range(len(HS))]
        e = emp["per_sym"][s]
        b5 = [bound_and_choose(np.nan_to_num(e["A"][:, j], nan=0.0), e["R"], e["Ab"][:, :, j], kappa, form, False,
                               e["present"])[0] for j in range(len(HS))]
        b4 = [choose_point(np.nan_to_num(e["A"][:, j], nan=-1.0), e["R"], kappa, e["present"]) for j in range(len(HS))]
        q = b7["per_sym"][s]
        bb7 = [bound_and_choose(q["A"][:, j], q["R"], q["Ab"][:, :, j], kappa, form, False, q["present"])[0]
               for j in range(len(HS))]
        new["choice"]["B3"][s] = list(new["B3"])
        new["choice"]["B4"][s], new["choice"]["B5"][s], new["choice"]["B6"][s], new["choice"]["B7"][s] = b4, b5, b6, bb7
        new["choice"]["G"][s] = g if r["converged"] else bb7
    return new


def ucb_table(rule: dict, policy: str, form: str, kappa: float | None = None) -> dict:
    """{symptom: (NA, H) array of UCB(T)} for a bound-based policy (G, B5, B6, B7) under a form. 60 s is nan;
    times with identically zero loss are 0."""
    kappa = rule["kappa"] if kappa is None else kappa
    src = {"G": ("model", False), "B6": ("model", True), "B5": ("empirical", False), "B7": ("b7", False)}[policy]
    out = {}
    for s, r in rule[src[0]]["per_sym"].items():
        A = np.nan_to_num(r["A"], nan=0.0)
        out[s] = np.stack([bound_and_choose(A[:, j], r["R"], r["Ab"][:, :, j], kappa, form, src[1], r["present"])[1]
                           for j in range(len(HS))], axis=1)
    return out


def apply_rule(rule: dict, policy: str, symptoms) -> np.ndarray:
    """Frozen rule applied to new episodes: (n, len(HS)) arm indices. An unseen symptom: act at 60 s
    (B1: never), the conservative default of the runbook."""
    ch = rule["choice"][policy]
    default = [NEVER] * len(HS) if policy == "B1" else [0] * len(HS)
    if policy == "B3":
        default = list(rule["B3"])
    return np.array([ch.get(s, default) for s in symptoms], int)
