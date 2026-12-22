"""Protocol v2.1, Section 4: permuted-block schedule. Structural checks and Monte Carlo checks of the
arm probability 1/8 (also given other blocks), of independence from duration and from position."""
import collections
import copy
import math
import random
from pathlib import Path

import sys

import pytest
from scipy.stats import chi2_contingency, chisquare

from orion_pilot import p2v21_schedule as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "testbed"))
from p2v21_truthsim import design_cfg  # noqa: E402

TIMES = [60, 120, 180, 240, 300, 360, 420, None]
TIMING = {"episode_estimate_s": 900, "session_budget_s": 18000}     # as protocol_p2.yaml (15 Dec)


def cfg_for(m, seed=20261217):
    c = design_cfg(m, seed)
    c["timing"] = dict(TIMING)
    return c


class _E:  # the v2.1 generator is called directly; p2_episode.py is not touched
    make_schedule = staticmethod(lambda c, sha: S.make_schedule_blocked(c, sha))


E = _E


@pytest.mark.parametrize("m", [15, 20, 30])
def test_structure_counts_blocks_halves(m):
    c = cfg_for(m)
    s = E.make_schedule(c, "0" * 64)                       # dispatches to the block design
    assert s["randomisation"] == "permuted_blocks"
    assert S.check_blocked(s, c) == []
    assert len(s["sessions"]) == math.ceil(5 * m / 2)
    assert all(len(se["episodes"]) <= 18 for se in s["sessions"])
    assert all({se["episodes"][0]["run"], se["episodes"][-1]["run"]} == {"S1", "RPK"} for se in s["sessions"])
    # session time budget, as in the v1 test (T4b longest episode 830 s)
    worst = max(len(se["episodes"]) for se in s["sessions"]) * 830 + 75
    assert worst + c["timing"]["episode_estimate_s"] <= c["timing"]["session_budget_s"] + 900


def test_deterministic_and_seed_sensitive():
    a = E.make_schedule(cfg_for(15), "0" * 64)
    b = E.make_schedule(cfg_for(15), "0" * 64)
    other = E.make_schedule(cfg_for(15, seed=1), "0" * 64)
    assert a == b and a["sessions"] != other["sessions"]


def test_v21_modules_are_independent_of_the_existing_paper2_code():
    """Patch 2 must not import or change any existing module (p2_policy, p2_analyze, p2_episode, ...)."""
    import re
    for f in sorted((ROOT / "orion_pilot").glob("p2v21_*.py")) + sorted((ROOT / "testbed").glob("p2v21_*.py")):
        imports = [ln for ln in f.read_text().splitlines() if re.match(r"\s*(import|from)\s", ln)]
        bad = [ln for ln in imports if re.search(r"\b(p2_policy|p2_analyze|p2_episode|p2_agent|p2_scrub|t5_sizing)\b", ln)]
        assert not bad, (f.name, bad)


def _draw(n_seeds):
    for seed in range(n_seeds):
        yield E.make_schedule(cfg_for(15, seed=seed), "0" * 64)


def test_arm_probability_one_eighth_and_independent_across_blocks():
    n = 2400
    a_counts = collections.Counter()
    joint = collections.Counter()
    by_arm_dur = collections.defaultdict(list)
    first_pos = collections.Counter()
    for s in _draw(n):
        eps = {(e["block"], e["block_pos"]): e for se in s["sessions"] for e in se["episodes"] if e["role"] == "study"}
        x = eps[("PFL-b01", 1)]["action_at_s"]
        y = eps[("NPF-b07", 3)]["action_at_s"]
        a_counts[x] += 1
        joint[(x, y)] += 1
        for e in eps.values():
            by_arm_dur[e["action_at_s"]].append(e["fault_duration_s"])
        se = s["sessions"][0]
        first_pos[se["episodes"][1]["action_at_s"]] += 1   # first study episode of session 1
    # marginal: each arm 1/8
    assert chisquare([a_counts[t] for t in TIMES]).pvalue > 0.001
    # given another block's arm: independence
    table = [[joint[(x, y)] for y in TIMES] for x in TIMES]
    assert chi2_contingency(table).pvalue > 0.001
    # no arm-by-position pattern
    assert chisquare([first_pos[t] for t in TIMES]).pvalue > 0.001
    # duration independent of arm: means within 3 s of each other (SE of each mean is about 0.6 s)
    means = [sum(v) / len(v) for v in by_arm_dur.values()]
    assert max(means) - min(means) < 3.0


def test_rerandomise_keeps_everything_but_the_within_block_order():
    s = E.make_schedule(cfg_for(15), "0" * 64)
    new = S.rerandomise(s, random.Random(5))
    blocks = collections.defaultdict(list)
    for se in s["sessions"]:
        for e in se["episodes"]:
            if e["role"] == "study":
                blocks[e["block"]].append(new[e["episode_id"]])
    for arms in blocks.values():
        assert sorted(arms, key=lambda a: (a is None, a or 0)) == sorted(TIMES, key=lambda a: (a is None, a or 0))
    assert any(new[e["episode_id"]] != e["action_at_s"]
               for se in s["sessions"] for e in se["episodes"] if e["role"] == "study")
