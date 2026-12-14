"""T5 planning simulator: checks of the model, the planning claims and the stored outputs.
Skips where runs_t4b/ is absent (orion-testbed only)."""
import gzip
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "testbed"), str(ROOT)]
pytestmark = pytest.mark.skipif(not (ROOT / "runs_t4b" / "SHA256SUMS.txt").exists(), reason="no runs_t4b/")


@pytest.fixture(scope="module")
def dv():
    import t4_analyze
    import t5_sizing as t5
    eps, _ = t4_analyze.load(ROOT / "runs_t4b")
    return t5.design_values(eps)


def test_design_values_agree_with_the_t4b_summary(dv):
    s = json.loads((ROOT / "runs_t4b" / "analysis" / "t4b_pilot_summary.json").read_text())
    assert round(dv["sdlogR"], 4) == s["spread_log_R_restart_classes"]["pooled_sd_log"]
    assert dv["dflogR"] == s["spread_log_R_restart_classes"]["df"]
    assert len(dv["delays"]) == s["counts"]["action_taken"] == 40
    assert sorted(dv["muL"]) == ["DBF", "NPF", "PFB", "PFL", "PFT"]
    assert "DBF" not in dv["mulogR"]                   # the restart does not cure DBF


def test_symptoms_identify_the_type_in_t4b():
    from t4b_symptoms import table
    t = table(ROOT / "runs_t4b")
    by = Counter()
    for (cls, role, arm, sym), n in t.items():
        by[(cls, sym)] += n
    assert by == Counter({("PFL", "not_ready:ledgerwriter"): 12, ("PFB", "not_ready:balancereader"): 12,
                          ("PFT", "not_ready:transactionhistory"): 12,
                          ("DBF", "not_ready:balancereader,transactionhistory"): 8,
                          ("NPF", "all_ready"): 12, ("RPK", "not_ready:balancereader"): 6, ("S1", "all_ready"): 6})


def test_model_formula_matches_simulation(dv):
    import t5_sizing as t5
    p = t5.scenario(dv, "base")
    P, A = t5.true_values(p, np.random.default_rng(5), n_per=20_000)
    for k, c in enumerate(t5.CLASSES):
        Pm, Am = t5.model_p(p["muL"][c], p["sdL"][c], p["mulogR"].get(c, 0.0), p["sdlogR"],
                            1.0 if t5.CURES[c] else 0.0, float(np.mean(p["delays"])),
                            float(np.std(p["delays"], ddof=1)))
        assert np.abs(Pm[0] - P[k]).max() < 0.03, c
        assert np.abs(Am[0] - A[k]).max() < 0.03, c


def test_planning_claims(dv):
    import t5_sizing as t5
    for sc in ("base", "t3b_lag", "lag_plus10", "noisy"):
        P, A = t5.true_values(t5.scenario(dv, sc), np.random.default_rng(9), n_per=20_000)
        pt = t5.policy_truth(P, A, kappa=0.01)
        for h in t5.HS:
            g, w, a60, ga = pt[h]["G*(B)"], pt[h]["W*"], pt[h]["A60"], pt[h]["G*(A)"]
            assert abs(g[0] - a60[0]) <= 0.01 and abs(w[0] - a60[0]) <= 0.01
            assert g[1] <= w[1] - 0.05, (sc, h)           # design B: fewer actions than the best waiting rule
        assert pt[480]["G*(A)"][1] > pt[480]["W*"][1] + 0.2   # design A: loses to the waiting rule at H = 480


def test_one_study_is_reproducible(dv):
    import t5_sizing as t5
    p = t5.scenario(dv, "base")
    a = t5.run_study(p, 3, np.random.default_rng(11), B=30, eval_B=30)
    b = t5.run_study(p, 3, np.random.default_rng(11), B=30, eval_B=30)
    assert (a["choiceG"] == b["choiceG"]).all() and np.allclose(a["calib"], b["calib"])
    assert a["n"] == 3 * len(t5.ARMS) * len(t5.CLASSES)


@pytest.mark.skipif(not (ROOT / "runs_t5" / "t5_sizing_runs.json.gz").exists(), reason="no runs_t5/")
def test_stored_t5_outputs_reproduce(tmp_path):
    import t5_sizing as t5
    import t4_analyze
    eps, _ = t4_analyze.load(ROOT / "runs_t4b")
    dv = t5.design_values(eps)
    stored = json.loads(gzip.decompress((ROOT / "runs_t5" / "t5_sizing_runs.json.gz").read_bytes()))
    # the first two studies of the first run come from the same seed and order as the stored file
    res, _ = t5.sizing(dv, [("base", 5, 2)], 20261214)
    assert json.loads(json.dumps(res["base|5"])) == stored["base|5"][:2]
    before = {f: (ROOT / "runs_t5" / f).read_text() for f in
              ("t5_planning.txt", "t5_planning.json", "t5_sizing_summary.txt", "t5_sizing_summary.json")}
    subprocess.run([sys.executable, "testbed/t5_plan.py"], cwd=ROOT, check=True, capture_output=True)
    for f, txt in before.items():
        assert (ROOT / "runs_t5" / f).read_text() == txt, f
