"""Known-truth simulator for protocol v2.1 (Section 8.1 known-truth tests and the T5 scenarios of Section 11).

simulate()        one arm-balanced sample for one fault type (unit tests of the recovery fit; unchanged API).
simulate_study()  a whole study: the v2.1 permuted-block schedule, every episode simulated under a scenario,
                  returned as the analysis table that p2v21_analysis reads (same columns as real data).
truth()           large-sample true attainment and action rate per type, arm and deadline for a scenario.

Generative model (min model unless the scenario says otherwise). Fault duration d is uniform on whole
seconds 90-510 (from the schedule). Natural onset T0 = d + L, L ~ Normal(muL + u_session, sdL). If the
episode's arm is a time T and T0 > T - 6 s (rule D1 does not skip), the action runs at a = T + U(0.5, 5) s;
then with probability p_eff the restart route opens, R = exp(Normal(mu + beta (a - 60) + v_session, sigma)),
and onset O = min(T0, a + R). Onsets are observed on the 2 s probe grid and only up to 480 s.

Planning values (T4b, fault duration 300 s; protocol Section 3; assumptions, not results):
  pod failures  L ~ 74 s (sd 3.8), R ~ 62 s (log-sd 0.0455), p_eff 0.95
  partition     L ~ 1.1 s (sd 1.27), R ~ 13.5 s
  database      L ~ 3.0 s (sd 1.27), restart has no effect (p_eff 0)
Session random effects (protocol Section 11, "sized from the T4b sentinels"): in T4b the between-session SD of
sentinel recovery time was 1.51 s (S1) and 0.82 s (RPK) over 6 sessions. We use the larger, 1.5 s, as the SD
of a session shift in L, and 1.5/62 on the log scale for R.

Scenario settings are stated stress-test assumptions (protocol Section 11), not estimates:
  S0 baseline. S1 L rises 5 s per 100 s of d (centred at d = 300 s, so the mean lag is unchanged).
  S2 L is 10 s longer in the even-numbered sessions (the session order is random, so this is a random half).
  S3 replacement model for NPF: an action that runs before T0 removes the natural route, O = a + R*.
  S4 log R rises by 0.1 per 60 s of action time (beta = 0.1/60 per s).
  S5 R's log-SD for the pod failures set by sigma_pf (calibrated so that the gate's true loss at 240 s is delta).
  S6 T0 and log R positively correlated: Gaussian copula with correlation 0.5 between the L and log R draws.
  S7 no natural onset before 480 s for any type (L + 480 s) and the database restart made effective like a pod
     failure; then every policy that acts at all acts in every episode, so the gate's true action rate equals
     always-act's and the "fewer actions" half of H3 is a true null.
  S8 outcome missing (infrastructure) with probability 0.10 in arms 60-180 s and 0.02 elsewhere.
  S9 PFL and PFB share one symptom (descriptive only).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from orion_pilot import p2v21_schedule as SCH

ARMS = [60, 120, 180, 240, 300, 360, 420, np.inf]
HS = [135.0, 240.0, 480.0]
HORIZON = 480.0
DELTA_GRID = 2.0
D1_SPAN = 6.0
SESS_SD_L = 1.5
SESS_SD_LOGR = 1.5 / 62.0

PF = dict(muL=74.3, sdL=3.8, mu=math.log(62.0), sigma=0.0455, peff=0.95)
TYPES = {
    "PFL": dict(PF, sym="notready:ledgerwriter"),
    "PFB": dict(PF, sym="notready:balancereader"),
    "PFT": dict(PF, sym="notready:transactionhistory"),
    "NPF": dict(muL=1.1, sdL=1.27, mu=math.log(13.5), sigma=0.0455, peff=0.95, sym="allready"),
    "DBF": dict(muL=3.0, sdL=1.27, mu=math.log(238.0), sigma=0.0455, peff=0.0,
                sym="notready:balancereader,transactionhistory"),
}
SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")


# ---------------------------------------------------------------- unit-test sampler (patch 1 API, unchanged)
def simulate(m, rng, muL, sdL, mu, sigma, peff, beta=0.0, horizon=480.0, delta=2.0, d1_span=6.0):
    """m episodes per arm. Returns dict of arrays: T (assigned), a (executed action time or nan), onset (grid,
    inf if none by horizon), t0 (true natural onset), d."""
    T = np.repeat(ARMS, m).astype(float)
    n = len(T)
    d = rng.integers(90, 511, n).astype(float)
    t0 = d + rng.normal(muL, sdL, n)
    a = np.full(n, np.nan)
    o = t0.copy()
    for i in range(n):
        if not np.isfinite(T[i]) or t0[i] <= T[i] - d1_span:
            continue                                   # never arm, or D1 skips: natural onset
        a[i] = T[i] + rng.uniform(0.5, 5.0)            # pilot actions ran 0.2-5.2 s after the nominal time
        if t0[i] <= a[i]:
            continue                                   # onset before the action ran
        if rng.random() < peff:
            r = math.exp(rng.normal(mu + beta * (a[i] - 60.0), sigma))
            o[i] = min(t0[i], a[i] + r)
    og = np.ceil(o / delta) * delta                    # first probe round at or after the onset
    og[og > horizon] = np.inf
    return {"T": T, "a": a, "onset": og, "t0": t0, "d": d}


# ---------------------------------------------------------------- scenario machinery
def type_params(scenario: str, sigma_pf: float | None = None) -> dict:
    P = copy.deepcopy(TYPES)
    if scenario == "S5":
        if sigma_pf is None:
            raise ValueError("S5 needs sigma_pf (calibrate_s5)")
        for k in ("PFL", "PFB", "PFT"):
            P[k]["sigma"] = sigma_pf
    if scenario == "S7":
        for k in P:
            P[k]["muL"] += HORIZON
        P["DBF"].update(mu=PF["mu"], sigma=PF["sigma"], peff=PF["peff"])
    if scenario == "S9":
        P["PFL"]["sym"] = P["PFB"]["sym"]
    return P


def _episode(p, T, d, rng, scenario, uL, uR, session):
    """One episode. Returns (executed action time or nan, onset on grid or inf, natural onset t0)."""
    beta = 0.1 / 60.0 if scenario == "S4" else 0.0
    z1, z2 = rng.normal(), rng.normal()
    if scenario == "S6":
        z2 = 0.5 * z1 + math.sqrt(1 - 0.25) * z2
    L = p["muL"] + uL + p["sdL"] * z1
    if scenario == "S1":
        L += 0.05 * (d - 300.0)
    if scenario == "S2" and session % 2 == 0:
        L += 10.0
    t0 = d + L
    a = math.nan
    o = t0
    if math.isfinite(T) and t0 > T - D1_SPAN:
        a = T + rng.uniform(0.5, 5.0)
        if t0 > a:
            works = rng.random() < p["peff"]
            r = math.exp(p["mu"] + beta * (a - 60.0) + uR + p["sigma"] * z2) if works else math.inf
            if scenario == "S3" and p.get("_npf"):
                o = a + r                              # replacement model: the natural route is removed
            else:
                o = min(t0, a + r)
    og = math.ceil(o / DELTA_GRID) * DELTA_GRID if math.isfinite(o) else math.inf
    if og > HORIZON:
        og = math.inf
    return a, og, t0


def design_cfg(m: int, seed: int) -> dict:
    return {"protocol_version": "P2-v2.1-sim",
            "design": {"randomisation": "permuted_blocks", "seed": seed, "classes": list(TYPES),
                       "action_times_s": [60, 120, 180, 240, 300, 360, 420, None],
                       "reps_per_class_and_time": m, "fault_duration_s": {"low": 90, "high": 510},
                       "sessions": math.ceil(len(TYPES) * m / 2), "waves": 2,
                       "sentinels": [{"run": "S1", "arm": "action"}, {"run": "RPK", "arm": "action"}]}}


def simulate_study(m: int, seed: int, scenario: str = "S0", sigma_pf: float | None = None) -> dict:
    """A whole study under one scenario, as the analysis table (study episodes only; sentinels are not
    analysed). The schedule seed and the outcome seed are both derived from `seed`."""
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    sched = SCH.make_schedule_blocked(design_cfg(m, seed), "0" * 64)
    rng = np.random.default_rng([seed, 7])
    P = type_params(scenario, sigma_pf)
    P["NPF"]["_npf"] = True
    sess_ids = [se["session"] for se in sched["sessions"]]
    uL = {s: rng.normal(0, SESS_SD_L) for s in sess_ids}
    uR = {s: rng.normal(0, SESS_SD_LOGR) for s in sess_ids}
    rows = []
    for se in sched["sessions"]:
        for e in se["episodes"]:
            if e["role"] != "study":
                continue
            p = P[e["run"]]
            T = math.inf if e["action_at_s"] is None else float(e["action_at_s"])
            a, og, t0 = _episode(p, T, float(e["fault_duration_s"]), rng, scenario, uL[se["session"]],
                                 uR[se["session"]], se["session"])
            miss = False
            if scenario == "S8":
                miss = rng.random() < (0.10 if T in (60.0, 120.0, 180.0) else 0.02)
            rows.append({"episode_id": e["episode_id"], "session": se["session"], "half": se["half"],
                         "block": e["block"], "type": e["run"], "sym": p["sym"], "T": T, "a": a, "onset": og,
                         "d": float(e["fault_duration_s"]), "t0": t0, "missing": miss})
    return table_from_rows(rows)


def table_from_rows(rows: list) -> dict:
    """Column arrays in the layout p2v21_analysis expects. A missing outcome has onset nan and Y nan."""
    n = len(rows)
    onset = np.array([r["onset"] for r in rows], float)
    miss = np.array([bool(r.get("missing")) for r in rows])
    onset[miss] = np.nan
    Y = np.stack([(onset <= h).astype(float) for h in HS], axis=1)
    Y[miss] = np.nan
    a = np.array([r["a"] for r in rows], float)
    out = {"episode_id": np.array([r["episode_id"] for r in rows]), "session": np.array([r["session"] for r in rows]),
           "half": np.array([r["half"] for r in rows]), "block": np.array([r["block"] for r in rows]),
           "type": np.array([r["type"] for r in rows]), "sym": np.array([r["sym"] for r in rows]),
           "T": np.array([r["T"] for r in rows], float), "a": a, "acted": np.isfinite(a), "onset": onset,
           "Y": Y, "d": np.array([r["d"] for r in rows], float), "missing": miss,
           "manifested": np.ones(n, bool), "infra": miss.copy(), "sys_fail": np.zeros(n, bool)}
    if "t0" in rows[0]:
        out["t0"] = np.array([r["t0"] for r in rows], float)
    return out


# ---------------------------------------------------------------- truth
def _episodes_vec(p, T, d, rng, scenario, uL, uR, session, crn=None):
    """Vectorised _episode for one type and one arm T over arrays d, uL, uR, session (same model).
    crn: optional dict of common random numbers (z1, z2, delay, works) shared across arms."""
    n = len(d)
    beta = 0.1 / 60.0 if scenario == "S4" else 0.0
    if crn is None:
        crn = {"z1": rng.normal(size=n), "z2": rng.normal(size=n), "u": rng.uniform(0.5, 5.0, n), "v": rng.random(n)}
    z1, z2 = crn["z1"], crn["z2"]
    if scenario == "S6":
        z2 = 0.5 * z1 + math.sqrt(1 - 0.25) * z2
    L = p["muL"] + uL + p["sdL"] * z1
    if scenario == "S1":
        L = L + 0.05 * (d - 300.0)
    if scenario == "S2":
        L = L + 10.0 * (session % 2 == 0)
    t0 = d + L
    a = np.full(n, np.nan)
    o = t0.copy()
    if math.isfinite(T):
        run = t0 > T - D1_SPAN
        a[run] = T + crn["u"][run]
        live = run & (t0 > np.nan_to_num(a, nan=np.inf))
        works = crn["v"] < p["peff"]
        r = np.where(works, np.exp(p["mu"] + beta * (np.nan_to_num(a) - 60.0) + uR + p["sigma"] * z2), np.inf)
        if scenario == "S3" and p.get("_npf"):
            o = np.where(live, np.nan_to_num(a) + r, o)
        else:
            o = np.where(live, np.minimum(t0, np.nan_to_num(a) + r), o)
    og = np.where(np.isfinite(o), np.ceil(o / DELTA_GRID) * DELTA_GRID, np.inf)
    og[og > HORIZON] = np.inf
    return a, og, t0


def truth(scenario: str = "S0", n: int = 200000, seed: int = 99, sigma_pf: float | None = None) -> dict:
    """True attainment A[type][arm, H] and action rate R[type][arm] by Monte Carlo over d, the session effects
    and the episode noise (n episodes per type and arm; MC SE <= 0.0011 for n = 200000). The same random numbers
    are used for every arm of a type (common random numbers), so differences between arms, such as tau and the
    loss, are exact when the arms do not differ (for example the database fault, where the restart does nothing).
    Also per symptom (types with one symptom pooled with equal weight, as in the design)."""
    rng = np.random.default_rng(seed)
    P = type_params(scenario, sigma_pf)
    P["NPF"]["_npf"] = True
    out = {"A": {}, "R": {}}
    for k, p in P.items():
        A = np.zeros((len(ARMS), len(HS)))
        R = np.zeros(len(ARMS))
        d = rng.integers(90, 511, n).astype(float)
        sess = rng.integers(1, 3, n)
        uL, uR = rng.normal(0, SESS_SD_L, n), rng.normal(0, SESS_SD_LOGR, n)
        crn = {"z1": rng.normal(size=n), "z2": rng.normal(size=n), "u": rng.uniform(0.5, 5.0, n), "v": rng.random(n)}
        for i, T in enumerate(ARMS):
            a, og, _ = _episodes_vec(p, float(T), d, rng, scenario, uL, uR, sess, crn)
            A[i] = [(og <= h).mean() for h in HS]
            R[i] = np.isfinite(a).mean()
        out["A"][k], out["R"][k] = A, R
    syms = {}
    for k, p in P.items():
        syms.setdefault(p["sym"], []).append(k)
    out["sym_types"] = syms
    out["A_sym"] = {s: np.mean([out["A"][k] for k in ks], 0) for s, ks in syms.items()}
    out["R_sym"] = {s: np.mean([out["R"][k] for k in ks], 0) for s, ks in syms.items()}
    out["sym_of"] = {k: p["sym"] for k, p in P.items()}
    out["params"] = {k: {kk: v for kk, v in p.items() if not kk.startswith("_")} for k, p in P.items()}
    return out


def true_value(tr: dict, choice_by_sym: dict) -> tuple:
    """True value and action rate of a frozen per-symptom rule {sym: [arm index per H]}: the mean over types
    (equal weight) of the true attainment at the chosen arm."""
    V = np.zeros(len(HS))
    R = np.zeros(len(HS))
    for k, s in tr["sym_of"].items():
        ch = choice_by_sym[s]
        for j in range(len(HS)):
            V[j] += tr["A"][k][ch[j], j]
            R[j] += tr["R"][k][ch[j]]
    K = len(tr["sym_of"])
    return V / K, R / K


# ---------------------------------------------------------------- S5 calibration
S5_ARM_PF = 2          # the fixed rule under test waits until 180 s on the pod failures (at 120 s the gap cannot reach delta)


def s5_rule(tr: dict) -> dict:
    """The fixed rule whose non-inferiority is tested in S5: act at 180 s on the ledgerwriter symptom (PFL) and
    at 60 s elsewhere, at every deadline (only H = 240 s is calibrated). One symptom only, so that a moderate
    spread of R gives a deficit of exactly delta."""
    pf = {TYPES["PFL"]["sym"]}
    return {s: ([S5_ARM_PF] * len(HS) if s in pf else [0] * len(HS)) for s in tr["sym_types"]}


def calibrate_s5(delta: float = 0.05, n: int = 200000, lo: float = 0.0455, hi: float = 3.0, tol: float = 2e-4):
    """Bisection on the pod failures' log-SD of R so that the fixed S5 rule's true value at 240 s is exactly
    delta below always-act-at-60 s. Returns (sigma_pf, achieved difference)."""
    def gap(sig):
        tr = truth("S5", n=n, sigma_pf=sig)
        v, _ = true_value(tr, s5_rule(tr))
        v60, _ = true_value(tr, {s: [0] * len(HS) for s in tr["sym_types"]})
        return v[1] - v60[1]
    g_lo, g_hi = gap(lo), gap(hi)
    if (g_lo + delta) * (g_hi + delta) > 0:
        raise RuntimeError(f"no root in [{lo}, {hi}]: gaps {g_lo:.4f}, {g_hi:.4f}")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        g = gap(mid)
        if abs(g + delta) < tol:
            return mid, g
        if (g + delta) * (g_lo + delta) > 0:
            lo, g_lo = mid, g
        else:
            hi = mid
    return mid, g
