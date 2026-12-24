"""Protocol v2.1, Sections 5-7 and 10: outcome codes, the doubly robust estimator, H3 on frozen policies,
RQ1, two-way scoring, harm bounds, and the S5 / S7 constructions used by T5."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "testbed"))
from orion_pilot import p2v21_gate as G          # noqa: E402
import p2v21_analysis as AN                       # noqa: E402
import p2v21_truthsim as TS                       # noqa: E402


def test_outcome_codes_are_exclusive_and_ordered():
    assert AN.outcome_code(False, True, True, True, 50.0) == "NM"
    assert AN.outcome_code(True, True, True, True, 50.0) == "INF"
    assert AN.outcome_code(True, False, True, True, 50.0) == "SYS"
    assert AN.outcome_code(True, False, True, False, 50.0) == "R-NA"   # system flag needs an executed action
    assert AN.outcome_code(True, False, False, True, 480.0) == "R-A"
    assert AN.outcome_code(True, False, False, True, math.inf) == "F-A"
    assert AN.outcome_code(True, False, False, False, math.inf) == "F-NA"


def test_dr_with_a_perfect_outcome_model_equals_the_model_and_ipw_is_unbiased():
    """DR correction: zero when m is exact; with m = 0 it is inverse-probability weighting with e = 1/8."""
    rng = np.random.default_rng(0)
    n = 8000
    ai = rng.integers(0, 8, n)
    p = np.linspace(0.9, 0.2, 8)
    Y = (rng.random((n, 1)) < p[ai][:, None]).astype(float) * np.ones((1, 3))
    acted = ai < 7
    pol = np.full((n, 3), 2, int)
    mY = np.tile(p[None, :, None], (n, 1, 3))
    mA = np.tile((np.arange(8) < 7).astype(float)[None], (n, 1))
    cy, ca = AN.dr_scores(Y, acted, ai, pol, mY, mA)
    assert abs(cy[:, 0].mean() - p[2]) < 0.03 and abs(ca[:, 0].mean() - 1.0) < 1e-12
    cy0, _ = AN.dr_scores(Y, acted, ai, pol, np.zeros_like(mY), np.zeros_like(mA))
    assert abs(cy0[:, 0].mean() - p[2]) < 0.05


def test_typed_mean_weights_types_equally():
    x = np.r_[np.ones(10), np.zeros(90)]
    typ = np.r_[["a"] * 10, ["b"] * 90]
    assert AN.typed_mean(x, typ) == 0.5
    w = np.ones((3, 100))
    assert np.allclose(AN.typed_mean(x, typ, w), 0.5)


def test_frechet_bounds():
    assert AN.frechet_bounds(0.9, 0.3) == pytest.approx((0.0, 0.1))
    lo, hi = AN.frechet_bounds(0.2, 0.7)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.7)


def test_folds_hold_whole_sessions():
    sess = np.repeat(np.arange(38), 16)
    f = AN.folds_of(sess)
    assert all(len(set(f[sess == s])) == 1 for s in range(38))
    assert set(f) == set(range(AN.K))


@pytest.fixture(scope="module")
def s0():
    tab = TS.simulate_study(15, 31, "S0")
    tr = TS.truth("S0", n=50000)
    res = AN.h3_holdout(tab, np.random.default_rng(1), B_gate=100, B_eval=400, n_perm=299)
    return tab, tr, res


def test_h3_contrasts_and_values_are_close_to_the_truth(s0):
    tab, tr, res = s0
    rule = res["_rule"]
    for p in ("B1", "B2", "G"):
        tv, _ = TS.true_value(tr, rule["choice"][p])
        est = np.array(res["values"][p]["attainment"])
        assert np.all(np.abs(est - tv) < 0.08), (p, est, tv)


def test_h3_reports_six_claims_and_three_margins(s0):
    _, _, res = s0
    assert len(res["h3"]["claims"]) == 6
    assert set(res["h3"]["joint_by_delta"]) == {"0.02", "0.05", "0.1"}
    assert res["h3"]["joint"] == all(p <= 0.025 for p in res["h3"]["claims"].values())


def test_certification_classes_cover_every_waiting_decision(s0):
    _, _, res = s0
    c = res["certification"]["G"]
    assert c["flagged"] + c["supported"] + c["inconclusive"] == len(c["cells"])


def test_rq1_estimates_are_close_to_the_truth_and_report_every_interval(s0):
    """Coverage is a T5 measure (about 0.80-0.85 at m = 15 in S0 over 60-80 studies; see the patch notes);
    here: each type's estimate within 3 empirical SDs (about 0.07) of the truth, and all intervals present."""
    tab, tr, _ = s0
    for refit in (False, True):
        q = AN.rq1(tab, np.random.default_rng(2), B=100, refit=refit)
        for k, v in q["by_type"].items():
            t = tr["A"][k][0, 1] - tr["A"][k][G.NEVER, 1]
            assert abs(v["tau_60"][1] - t) < 0.21, (k, v["tau_60"][1], t)
            assert v["ci_60"][0][1] <= v["tau_60"][1] + 1e-9 or k == "DBF"
            assert len(v["tau_240_wild_ci"]) == 2 and len(v["tau_240_cr1t_ci"]) == 2


def test_missing_outcomes_produce_best_and_worst_case_bounds():
    tab = TS.simulate_study(15, 41, "S8")
    assert tab["missing"].any()
    res = AN.h3_holdout(tab, np.random.default_rng(3), B_gate=40, B_eval=200, n_perm=99, certify=False)
    mb = res["h3"]["missing_bounds"]
    for r in AN.H3_RIVALS:
        b, w = mb["best"][f"G_vs_{r}"]["dY"], mb["worst"][f"G_vs_{r}"]["dY"]
        assert all(bb >= ww - 1e-9 for bb, ww in zip(b, w))


def test_hajek_and_b7_scoring_run(s0):
    tab, _, res = s0
    rule = res["_rule"]
    for sc in ("hajek", "dr_b7"):
        r = AN.h3_holdout(tab, np.random.default_rng(4), B_eval=200, rule=rule, scoring=sc, certify=False)
        assert len(r["h3"]["claims"]) == 6


def test_randomisation_test_uses_within_block_redraws():
    import random
    from orion_pilot import p2v21_schedule as S
    sched = S.make_schedule_blocked(TS.design_cfg(15, 51), "0" * 64)
    tab = TS.simulate_study(15, 51, "S0")
    seq = iter(range(10 ** 6))
    out = AN.randomisation_test_tau240(tab, lambda rng: S.rerandomise(sched, random.Random(next(seq))),
                                       np.random.default_rng(0), n_perm=199)
    assert out["p_two_sided"]["PFL"] < 0.05 and out["p_two_sided"]["DBF"] > 0.01


# ---------------------------------------------------------------- T5 constructions
def test_s5_rule_is_exactly_delta_below_always_act_at_240():
    sig, gap = TS.calibrate_s5(delta=0.05, n=100000)
    assert abs(gap + 0.05) < 2e-3 and sig > TS.PF["sigma"]


def test_s7_gives_equal_true_action_rates():
    tr = TS.truth("S7", n=20000)
    for k in tr["R"]:
        assert np.all(tr["R"][k][:7] > 0.999)


def test_common_random_numbers_make_no_effect_exact():
    tr = TS.truth("S0", n=20000)
    assert np.all(np.abs(tr["A"]["DBF"] - tr["A"]["DBF"][G.NEVER]) < 1e-12)


def test_tau_method_rule_picks_an_eligible_method_closest_to_095():
    import p2v21_t5 as T5
    def scen(cov):
        return {"tau240": {k: {T5.TAU_KEY[m]: {"p": cov[m]} for m in T5.TAU_METHODS} for k in ("PFL", "DBF")}}
    summ = {f"{sc}_m15": scen({"session": 0.85, "refit": 0.86, "wild": 0.94, "cr1t": 0.97}) for sc in T5.RULE_SCEN}
    meth, _ = T5.tau_method(summ, 15)
    assert meth == "wild"
    summ = {f"{sc}_m15": scen({"session": 0.85, "refit": 0.86, "wild": 0.90, "cr1t": 0.92}) for sc in T5.RULE_SCEN}
    assert T5.tau_method(summ, 15)[0] is None


def test_t5_plan_reads_the_request_and_refuses_typos():
    import p2v22_t5_plan as PL
    out = PL.plan({"m": 15, "n": 200, "parts": 10})
    assert len(json.loads(out["matrix"])["include"]) == 100 and out["tag"] == "m15-n200-b2000"
    for bad in ({"m": 16, "n": 2}, {"m": 15, "n": 2, "scenarios": ["S10"]}, {"m": 15, "n": 2, "parts": 30}):
        with pytest.raises(SystemExit):
            PL.plan(bad)


def test_t5_request_file_on_the_branch_is_the_smoke_run():
    req = json.loads((ROOT / "t5v22_request.json").read_text())
    assert req["n"] == 2 and req["b_gate"] < 2000      # a full run is started only by editing this file
