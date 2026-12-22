"""Protocol v2.1, Section 8: gate Steps 3-5, policies B1-B7, and the information-access rule."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "testbed"))
from orion_pilot import p2v21_gate as G          # noqa: E402
import p2v21_truthsim as TS                       # noqa: E402

NA = G.NA


# ---------------------------------------------------------------- information access (Section 8.2)
def test_policy_view_refuses_type_and_duration():
    for bad in ("type", "d", "cls", "fault_duration_s"):
        with pytest.raises(ValueError):
            G.PolicyView({"sym": np.array(["x"]), bad: np.array([1.0])})


def test_policy_view_refuses_reading_other_columns():
    v = G.PolicyView({"sym": np.array(["x"]), "T": np.array([60.0])})
    with pytest.raises(KeyError):
        v["d"]


def test_view_of_drops_analyst_columns_and_fits_read_only_allowed_columns():
    tab = TS.simulate_study(15, 3, "S0")
    v = G.view_of(tab, np.flatnonzero(tab["half"] == 1))
    assert set(v.keys()) == set(G.ALLOWED)
    assert "d" not in v.keys() and "type" not in v.keys()
    G.fit_all(v, np.random.default_rng(0), B=8, n_perm=99)
    assert v.read <= G.ALLOWED


def test_policies_do_not_change_when_type_and_duration_are_scrambled():
    """The analyst columns cannot reach the fit: scrambling d and type leaves every choice unchanged."""
    tab = TS.simulate_study(15, 4, "S0")
    tr = np.flatnonzero(tab["half"] == 1)
    r1 = G.fit_all(G.view_of(tab, tr), np.random.default_rng(5), B=8, n_perm=99)["choice"]
    tab2 = dict(tab)
    tab2["d"] = np.random.default_rng(1).permutation(tab["d"])
    tab2["type"] = np.random.default_rng(2).permutation(tab["type"])
    r2 = G.fit_all(G.view_of(tab2, tr), np.random.default_rng(5), B=8, n_perm=99)["choice"]
    assert r1 == r2


# ---------------------------------------------------------------- Steps 4-5
def _A(loss):
    A = 0.9 - np.asarray(loss, float)
    return A


def test_zero_loss_everywhere_chooses_never():
    A = np.full(NA, 0.35)
    R = np.array([1.0, 0.95, 0.8, 0.66, 0.52, 0.38, 0.24, 0.0])
    Ab = np.tile(A, (200, 1))
    ch, ucb, c = G.bound_and_choose(A, R, Ab)
    assert ch == G.NEVER and math.isnan(ucb[0]) and np.all(ucb[1:] == 0.0)


def test_large_loss_is_not_eligible_and_ties_go_to_the_earlier_time():
    rng = np.random.default_rng(1)
    loss = np.array([0, 0.001, 0.001, 0.5, 0.5, 0.5, 0.5, 0.5])
    A = _A(loss)
    Ab = A + rng.normal(0, 0.002, (500, NA))
    R = np.array([1.0, 0.9, 0.9, 0.5, 0.4, 0.3, 0.2, 0.0])
    ch, ucb, _ = G.bound_and_choose(A, R, Ab)
    assert ch == 1                                  # 120 and 180 tie on rate; the earlier wins
    assert np.all(ucb[3:] > G.KAPPA)


def test_simultaneous_bound_is_at_least_the_pointwise_bound():
    rng = np.random.default_rng(2)
    A = _A([0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05])
    Ab = A + rng.normal(0, 0.01, (2000, NA))
    for form in G.FORMS:
        _, u_sim, c = G.bound_and_choose(A, np.linspace(1, 0, NA), Ab, form=form)
        _, u_pt, _ = G.bound_and_choose(A, np.linspace(1, 0, NA), Ab, form=form, pointwise=True)
        assert np.all(u_sim[1:] >= u_pt[1:] - 1e-12) and c > 1.645


def test_sd_floor_keeps_near_constant_times_from_inflating_the_maximum():
    rng = np.random.default_rng(3)
    A = _A([0, 1e-6, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    Ab = A + np.c_[np.zeros((500, 2)), rng.normal(0, 0.003, (500, NA - 2))]
    Ab[:, 1] += rng.normal(0, 1e-7, 500)            # near-zero variance at 120 s
    _, ucb, c = G.bound_and_choose(A, np.linspace(1, 0, NA), Ab)
    assert np.isfinite(c) and c < 10


# ---------------------------------------------------------------- B7
def test_b7_never_arm_is_not_smoothed_with_the_action_times():
    ai = np.repeat(np.arange(NA), 15)
    y = np.r_[np.ones(15 * 7), np.zeros(15)]           # every action time recovers, never does not
    p = G.fit_b7_curve(ai, y, ridge=100.0)
    assert p[G.NEVER] < 0.05 and np.all(p[:7] > 0.95)


def test_b7_allows_harm():
    ai = np.repeat(np.arange(NA), 30)
    y = np.r_[np.zeros(30 * 7), np.ones(30)]           # acting is worse than never
    p = G.fit_b7_curve(ai, y)
    assert p[0] < p[G.NEVER]


# ---------------------------------------------------------------- known truth, S0
@pytest.fixture(scope="module")
def s0_rule():
    tab = TS.simulate_study(15, 21, "S0")
    tr = np.flatnonzero(tab["half"] == 1)
    return G.fit_all(G.view_of(tab, tr), np.random.default_rng(7), B=200, n_perm=499)


def test_gate_never_acts_on_the_database_fault(s0_rule):
    s = TS.TYPES["DBF"]["sym"]
    assert s0_rule["choice"]["G"][s] == [G.NEVER] * 3
    assert s0_rule["model"]["per_sym"][s]["fit"]["peff_zero"]


def test_gate_acts_at_60_s_on_pod_failures_at_the_tightest_deadline(s0_rule):
    for k in ("PFL", "PFB", "PFT", "NPF"):
        assert s0_rule["choice"]["G"][TS.TYPES[k]["sym"]][0] == 0


def test_rechoose_with_the_same_form_reproduces_the_rule(s0_rule):
    again = G.rechoose(s0_rule, s0_rule["form"])
    for p in ("G", "B3", "B4", "B5", "B6", "B7"):
        assert again["choice"][p] == s0_rule["choice"][p], p


def test_apply_rule_defaults_for_an_unseen_symptom(s0_rule):
    a = G.apply_rule(s0_rule, "G", ["never-seen"])
    assert a.tolist() == [[0, 0, 0]]
    assert G.apply_rule(s0_rule, "B1", ["never-seen"]).tolist() == [[G.NEVER] * 3]


def test_tie_tolerance_prefers_the_earlier_time_for_a_negligible_saving():
    """v2.2: a predicted saving below 0.01 does not justify waiting (S0 artefact: 0.998 vs 0.991)."""
    A = np.full(NA, 0.95)
    A[3:] = 0.5
    R = np.array([0.998, 0.991, 0.99, 0.6, 0.5, 0.4, 0.3, 0.0])
    Ab = np.tile(A, (300, 1)) + np.random.default_rng(0).normal(0, 0.001, (300, NA))
    ch, _, _ = G.bound_and_choose(A, R, Ab)
    assert G.TIE_TOL == 0.01 and ch == 0
    assert G._pick(np.ones(NA, bool) & (np.arange(NA) < 3), R, tie_tol=0.0) == 2
