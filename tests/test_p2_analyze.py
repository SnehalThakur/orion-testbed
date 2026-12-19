"""Tests for the Paper 2 main analysis (testbed/p2_analyze.py) on stored T4b files, a synthetic
main-study archive, and a simulated main study with known truth."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "testbed"), str(ROOT)]
pytestmark = pytest.mark.skipif(not (ROOT / "runs_t4b" / "SHA256SUMS.txt").exists(), reason="orion-testbed only")


@pytest.fixture(scope="module")
def A():
    import p2_analyze
    return p2_analyze


@pytest.fixture(scope="module")
def sim(A):
    import t4_analyze
    import t5_sizing as t5
    eps, _ = t4_analyze.load(ROOT / "runs_t4b")
    p = t5.scenario(t5.design_values(eps), "base")
    P, _ = t5.true_values(p, np.random.default_rng(1), n_per=20_000)
    T = t5.sim_table(p, 8, 3)
    return T, A.analyze(T, b_gate=150, b_eval=400), P


def test_t4b_files_load_and_analyse(A):
    T = A.table(A.load(ROOT / "runs_t4b"))
    assert len(T["d"]) == 56 and set(T["d"]) == {300.0} and set(T["a"]) == {60.0, A.NEVER}
    assert set(T["symptom"]) == {"all_ready", "not_ready:balancereader", "not_ready:ledgerwriter",
                                 "not_ready:transactionhistory", "not_ready:balancereader,transactionhistory"}
    r = A.analyze(T, b_gate=100, b_eval=300)
    assert r["arms_present"] == [60, None]
    db = r["choice_G"]["not_ready:balancereader,transactionhistory"]
    assert sum(row == [None, None, None] for row in db) >= 4          # the useless restart is skipped
    # every pilot fault lasted 300 s, so the history-informed gate learns that all recover by 480 s without action
    assert all(row == [60, 60, None] for row in r["choice_G"]["not_ready:ledgerwriter"])
    assert r["primary_gate"] == "obs" and set(r["choice_other_gates"]) == {"hist", "design"}
    assert r["rq1"]["by_type"]["NPF"]["label"][:2] == ["helps", "helps"]
    assert json.dumps(r, sort_keys=True, default=float) == json.dumps(A.analyze(T, b_gate=100, b_eval=300),
                                                                      sort_keys=True, default=float)


def test_simulated_main_study_recovers_the_plan(sim):
    T, r, P = sim
    assert r["arms_present"] == [60, 120, 180, 240, 300, 360, 420, None]
    assert all(row[:2] == [60, 180] for row in r["choice_G"]["NPF"])       # the partition is waited out at 240 s
    assert all(row == [60, 60, 360] for row in r["choice_G"]["PFL"])
    assert r["rq3"]["primary_claim"] and r["rq1"]["h1a_holds"]
    assert set(r["rq3"]["primary_p"]) == {"G_vs_A60@240", "G_vs_W@240"}
    for j in range(3):
        g, a60, w = (r["policies"][k] for k in ("G", "A60", "W"))
        assert abs(g["attainment_dr"][j] - a60["attainment_dr"][j]) < 0.02
        assert g["actions_dr"][j] < w["actions_dr"][j] <= a60["actions_dr"][j] + 1e-9
    tau = P[:, 0, :] - P[:, -1, :]
    for k, t in enumerate(T["types"]):
        assert np.abs(np.array(r["rq1"]["by_type"][t]["tau"]) - tau[k]).max() < 0.15, t
    assert 0.9 <= r["rq2"]["share_inside"] <= 1.0


def test_an_agent_that_always_acts_at_60_scores_like_A60(A, sim):
    T, _, _ = sim
    agent = {e: {"135": 60, "240": 60, "480": 60} for e in T["episode_id"]}
    r = A.analyze(T, b_gate=60, b_eval=100, agents={"agent60": agent})
    assert r["policies"]["agent60"] == r["policies"]["A60"]
    assert r["policies"]["agent60+guard"] == r["policies"]["agent60"]      # acting at 60 s is always safe


def test_guard_replaces_only_unsafe_choices(A, sim):
    """An agent that never acts: the guard keeps 'never' where the evidence allows it (the useless restart)
    and replaces it with the gate's choice where waiting forever would lose the deadline."""
    T, _, _ = sim
    agent = {e: {"135": None, "240": None, "480": None} for e in T["episode_id"]}
    r = A.analyze(T, b_gate=150, b_eval=200, agents={"nev": agent})
    raw, g, gd = (r["policies"][k] for k in ("nev", "G", "nev+guard"))
    assert raw == r["policies"]["N"]
    for j in range(3):
        assert gd["attainment_dr"][j] >= raw["attainment_dr"][j] + 0.1       # unsafe waiting is corrected
        assert abs(gd["attainment_dr"][j] - g["attainment_dr"][j]) < 0.03
        assert gd["actions_dr"][j] <= g["actions_dr"][j] + 1e-9             # no more actions than the gate
    assert r["rq3"]["dr"]["nev+guard_vs_nev"]["dY"][0] > 0.1


def test_loader_reads_main_study_fields(A, tmp_path):
    from orion_pilot import p2_episode as E
    cfg, sha = E.load_protocol(ROOT / "protocol_p2.yaml")
    ep = next(e for se in E.make_schedule(cfg, sha)["sessions"] for e in se["episodes"]
              if e["role"] == "study" and e["run"] == "PFT" and e["action_at_s"] == 180)
    r = E.run_episode(cfg, ep, dry=True)
    aw = next(e for e in r["events"] if e["event"] == "action")["wall"]
    r["samples"] = [[t, t < 200 or t > 260, {}] for t in range(0, 600, 3)]
    r["summary"] = {"p2": {"recovery_start_s": 245.0, "recovered_by": {"135": False, "240": False, "480": True}}}
    r["observe_end_s"] = 600.2                                            # a dry run stops at once; a real one runs to 600 s
    r["pods_end"] = [{"name": "a", "created_wall": aw + 5, "restarts": 1}, {"name": "b", "created_wall": aw - 900, "restarts": 2}]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"p2s01/{r['episode_id']}.json", json.dumps(r))
    (tmp_path / "p2-s1.zip").write_bytes(buf.getvalue())
    (tmp_path / "SHA256SUMS.txt").write_text(f"{hashlib.sha256(buf.getvalue()).hexdigest()}  p2-s1.zip\n")
    (row,) = A.load(tmp_path)
    assert row["action_at_s"] == 180 and row["d"] == ep["fault_duration_s"] and row["acted"]
    assert row["pods_new"] == 1 and row["restarts"] == 3 and row["rs"] == 245.0
    t = row["t_action"]
    assert row["bad_rounds_after_action"] == sum(1 for s in range(0, 600, 3) if t <= s < t + 120 and 200 <= s <= 260)
    T = A.table([row])
    assert T["ai"][0] == 2 and T["Y"].tolist() == [[0.0, 0.0, 1.0]]


def test_new_rows_and_descriptive_outputs(sim):
    T, r, P = sim
    assert {"G", "W", "A60", "N", "E", "G_hist", "G_design"} <= set(r["policies"])
    assert set(r["rq3"]["holm"]) == {f"G_vs_{x}@{h}" for x in ("A60", "W") for h in (135, 240, 480)}  # claim unchanged
    assert all(v == [0.0, 0.0, 0.0] for v in r["actions_by_type"]["N"].values())
    assert all(v == 1.0 for v in r["actions_by_type"]["A60"]["PFL"])
    cur = r["deadline_curve"]
    assert cur["H_grid"][0] == 60 and cur["H_grid"][-1] == 600
    for t, row in cur["by_type"].items():
        for arm, ys in row.items():
            assert all(0 <= y <= 1 for y in ys) and all(b >= a - 1e-12 for a, b in zip(ys, ys[1:]))
    assert abs(r["transport_ess"] - r["n_episodes"]) < 1e-6           # no transport: every weight is 1


def test_transport_weights(A):
    d = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    w, out = A.transport_weights(d, [90, 510], [1.0])                  # the design itself: weights all 1
    assert np.allclose(w, 1.0) and abs(out) < 1e-12
    w, out = A.transport_weights(d, [90, 300, 510], [1.0, 0.0])        # target only short faults
    assert np.allclose(w[d >= 300], 0.0) and w[d < 300].mean() > 1 and abs(w.mean() - 1) < 1e-12
    w, out = A.transport_weights(d, [0, 90, 510], [0.5, 0.5])          # half the target below the study's range
    assert abs(out - 0.5) < 1e-12 and np.allclose(w, 1.0)
    with pytest.raises(ValueError):
        A.transport_weights(d, [600, 900], [1.0])


def test_transport_changes_only_through_weights(A, sim):
    T, r, P = sim
    w, _ = A.transport_weights(T["d"], [90, 510], [1.0])
    r2 = A.analyze(T, b_gate=150, b_eval=400, dweight=w)
    assert r2["choice_G"] == r["choice_G"] and np.allclose(r2["policies"]["G"]["attainment_dr"],
                                                             r["policies"]["G"]["attainment_dr"])


def test_retention_keeps_a_failed_reset_but_not_a_cut_off_episode(A):
    base = {"role": "study", "valid": False, "d": 300.0, "by": {h: True for h in A.HS}}
    assert A.ascertained({**base, "invalid_reason": "reset_failed", "observe_end_s": 600.2})
    assert not A.ascertained({**base, "invalid_reason": "inject_failed", "observe_end_s": 600.2})
    assert not A.ascertained({**base, "valid": True, "invalid_reason": None, "observe_end_s": 300.0})
    assert A.ascertained({**base, "valid": True, "invalid_reason": None, "observe_end_s": None})   # older records


def test_recovery_curve_check_and_flow(A, sim):
    T, r, P = sim
    for v in r["recovery_curve_check"].values():
        assert all(abs(a - b) < 0.25 for a, b in zip(v["km_still_down"], v["never_arm_still_down"]))
    rows = A.load(ROOT / "runs_t4b")
    fl = A.flow(rows)
    assert fl["60"]["loaded"] + fl["never"]["loaded"] == sum(1 for x in rows if x["role"] == "study")
    assert fl["60"]["dispatch_lag_s"]["min"] >= 0


def test_missing_agent_answer_is_a_clear_error(A, sim):
    T, r, P = sim
    ag = {"x": {e: {"135": 60, "240": 60, "480": 60} for e in T["episode_id"][1:]}}
    with pytest.raises(SystemExit, match="no answer"):
        A.analyze(T, b_gate=20, b_eval=20, agents=ag)
