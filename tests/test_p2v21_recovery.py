"""Protocol v2.1, Section 8.1: known-truth checks of the recovery estimators (small, deterministic)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "testbed"))
from orion_pilot import p2v21_recovery as R          # noqa: E402
from p2v21_truthsim import simulate                 # noqa: E402

PF = dict(muL=74.3, sdL=3.8, mu=math.log(62.0), sigma=0.0455, peff=0.95)
NPF = dict(muL=1.1, sdL=1.27, mu=math.log(13.5), sigma=0.0455, peff=0.95)
DBF = dict(muL=3.0, sdL=1.27, mu=math.log(238.0), sigma=0.0455, peff=0.0)


def test_km_censors_by_assignment_and_never_arm_runs_to_horizon():
    onset = np.array([50.0, 200.0, 300.0, np.inf])
    T = [120, 120, None, None]          # arm-120 episodes censored at 110; 200 s onset is censored
    S = R.km_natural(onset, T)
    assert S(49) == 1.0 and abs(S(50) - 0.75) < 1e-12        # 1 event among 4 at risk
    assert abs(S(300) - 0.75 * 0.5) < 1e-12                   # at 300 s two at risk (never arm), one event


def test_joint_fit_recovers_restart_parameters():
    s = simulate(15, np.random.default_rng(1), **PF)
    f = R.fit_joint(s["a"], s["onset"])
    e = f["est"]
    assert f["converged"]
    assert abs(e["mu"] - PF["mu"]) < 0.03 and abs(e["sigma"] - PF["sigma"]) < 0.02 and abs(e["p_eff"] - 0.95) < 0.06


def test_joint_fit_recovers_partition_case_and_natural_curve():
    s = simulate(15, np.random.default_rng(2), **NPF)
    f = R.fit_joint(s["a"], s["onset"])
    assert abs(f["est"]["mu"] - NPF["mu"]) < 0.05
    rng = np.random.default_rng(3)
    truth = np.mean(rng.integers(90, 511, 200000) + rng.normal(1.1, 1.27, 200000) <= 240)
    assert abs((1 - float(R.s0_pw(240, f["eta"]))) - truth) < 0.12


def test_no_effect_rule_false_and_true_positive_rates():
    rng = np.random.default_rng(11)
    blocks = np.tile(np.arange(15), 8)
    rej_null = 0
    for _ in range(60):
        s = simulate(15, rng, **DBF)
        rej_null += R.no_effect_test(s["T"], s["onset"], rng, groups=blocks, n_perm=199)[1] < 0.05
    rej_pf = 0
    for _ in range(10):
        s = simulate(15, rng, **PF)
        rej_pf += R.no_effect_test(s["T"], s["onset"], rng, groups=blocks, n_perm=199)[1] < 0.05
    assert rej_null <= 9 and rej_pf == 10        # about 5% under the null (MC bound), all under PF


def test_fit_symptom_sets_peff_zero_for_no_effect_fault():
    rng = np.random.default_rng(5)
    s = simulate(15, rng, **DBF)
    f = R.fit_symptom(s["T"], s["a"], s["onset"], rng, groups=np.tile(np.arange(15), 8), n_perm=499)
    assert f["peff_zero"] and R.predicted_attainment(f, 60, 240) == R.predicted_attainment(f, np.inf, 240)


def test_weighted_likelihood_equals_replicated_data():
    """Bootstrap weights: weight 2 on an episode gives the same objective as that episode twice."""
    s = simulate(5, np.random.default_rng(4), **PF)
    w = np.ones(len(s["a"])); w[3] = 2.0; w[10] = 0.0
    keep = np.r_[np.arange(len(w))[w > 0], [3]]
    th = np.concatenate([np.full(12, -5.0), [4.1, 0.0, -3.0, 2.0]])
    f1, g1 = R.joint_nll_grad(th, s["a"], s["onset"], w=w)
    f2, g2 = R.joint_nll_grad(th, s["a"][keep], s["onset"][keep])
    assert abs(f1 - f2) < 1e-9 and np.allclose(g1, g2)


def test_analytic_gradient_matches_numerical():
    from scipy.special import expit
    s = simulate(10, np.random.default_rng(6), **PF)
    th = np.concatenate([np.random.default_rng(1).normal(-5, 0.5, 12), [4.0, 0.001, -2.5, 1.5]])

    def ref(t):
        return -R.joint_loglik(t[:12], (t[12], t[13], math.exp(t[14]), expit(t[15])), s["a"], s["onset"]) + R._penalty(t[:12])

    _, g = R.joint_nll_grad(th, s["a"], s["onset"])
    num = np.array([(ref(th + e) - ref(th - e)) / 2e-6 for e in np.eye(16) * 1e-6])
    assert np.max(np.abs(num - g) / np.maximum(1, np.abs(num))) < 1e-4
