"""Paper 2, protocol v2.1, Section 4: schedule by permuted blocks.

A block is 8 episodes of one fault type, one per arm (60, 120, ..., 420 s, never), in an order drawn by an
independent uniform permutation. Sessions hold whole blocks (two per session, one session may hold one).
Analysis splits (5 cross-fitting folds, the H3 holdout halves) hold whole sessions. Hence, for every
episode i in block b and every arm a, P(A_i = a | all data outside block b) = 1/8.

Fault durations are drawn independently of the arms (uniform whole seconds). Blocks are paired into
sessions at random, avoiding two blocks of the same type in a session where possible. Sentinels open and
close each session, their order alternating by session, as in v1. Pure functions, no cluster access.
"""
from __future__ import annotations

import math
import random

NEVER_LABEL = "never"


def _arm_label(at):
    return NEVER_LABEL if at is None else f"at{at}"


def _pair_blocks(blocks: list, rng: random.Random) -> list:
    """Random pairing; a partner of a different type is taken whenever one is left."""
    pool = blocks[:]
    rng.shuffle(pool)
    sessions = []
    while pool:
        first = pool.pop(0)
        j = next((k for k, b in enumerate(pool) if b["run"] != first["run"]), 0 if pool else None)
        sessions.append([first] if j is None else [first, pool.pop(j)])
    rng.shuffle(sessions)
    return sessions


def _split_halves(sessions: list, classes: list, m: int, rng: random.Random, tries: int = 20000) -> list:
    """Half 1 / half 2 of whole sessions; each type's blocks in half 1 within one of m/2.
    (An exact split is impossible for some m, e.g. m = 30 gives 150 blocks in 75 two-block sessions.)"""
    n = len(sessions)
    lo, hi = (m - 1) // 2, (m + 2) // 2
    idx = list(range(n))
    for _ in range(tries):
        rng.shuffle(idx)
        h1 = set(idx[: n // 2])
        cnt = {c: 0 for c in classes}
        for i in h1:
            for b in sessions[i]:
                cnt[b["run"]] += 1
        if all(lo <= cnt[c] <= hi for c in classes):
            return [1 if i in h1 else 2 for i in range(n)]
    raise RuntimeError("no balanced holdout split found; increase tries or check the design")


def make_schedule_blocked(cfg: dict, protocol_sha256: str) -> dict:
    d = cfg["design"]
    rng = random.Random(int(d["seed"]))
    classes = list(d["classes"])
    times = list(d["action_times_s"])
    if len(times) != 8 or times[-1] is not None:
        raise ValueError("expected 7 action times followed by None (never)")
    m = int(d["reps_per_class_and_time"])
    lo, hi = int(d["fault_duration_s"]["low"]), int(d["fault_duration_s"]["high"])
    n_sessions = math.ceil(len(classes) * m / 2)
    if int(d["sessions"]) != n_sessions:
        raise ValueError(f"design.sessions must be {n_sessions} for {len(classes)} types x {m} blocks, two per session")
    # 1. blocks with independent within-block permutations of the arms
    blocks = []
    for c in classes:
        for r in range(1, m + 1):
            order = times[:]
            rng.shuffle(order)
            blocks.append({"run": c, "block": f"{c}-b{r:02d}", "rep": r, "order": order})
    # 2. durations, iid, attached by position (independent of the arm drawn at that position)
    for b in blocks:
        b["durations"] = [rng.randint(lo, hi) for _ in b["order"]]
    # 3. pair blocks into sessions; 5. holdout halves of whole sessions
    sess_blocks = _pair_blocks(blocks, rng)
    halves = _split_halves(sess_blocks, classes, m, rng)
    n_w = int(d["waves"])
    sessions = []
    for si, sb in enumerate(sess_blocks):
        study = []
        for b in sb:
            for pos, (at, dur) in enumerate(zip(b["order"], b["durations"]), start=1):
                study.append({"role": "study", "run": b["run"], "design": {}, "cell": b["run"], "point": "default",
                              "rep": b["rep"], "block": b["block"], "block_pos": pos,
                              "arm": _arm_label(at), "action_at_s": at, "fault_duration_s": dur})
        rng.shuffle(study)                      # 4. random order within the session
        sen = list(d["sentinels"]) if si % 2 == 0 else list(reversed(d["sentinels"]))
        first = {"role": "sentinel", "run": sen[0]["run"], "design": {}, "cell": sen[0]["run"], "point": "sentinel",
                 "rep": 0, "arm": sen[0]["arm"], "position": "start"}
        last = {"role": "sentinel", "run": sen[1]["run"], "design": {}, "cell": sen[1]["run"], "point": "sentinel",
                "rep": 0, "arm": sen[1]["arm"], "position": "end"}
        eps = [first, *study, last]
        for j, e in enumerate(eps, start=1):
            e["episode_id"] = f"s{si + 1:02d}-{j:02d}"
            e["session"] = si + 1
            e["index"] = j
        sessions.append({"session": si + 1, "wave": si * n_w // len(sess_blocks) + 1, "half": halves[si],
                         "blocks": [b["block"] for b in sb], "episodes": eps})
    return {"protocol_version": cfg["protocol_version"], "protocol_sha256": protocol_sha256,
            "seed": int(d["seed"]), "randomisation": "permuted_blocks", "sessions": sessions}


def rerandomise(schedule: dict, rng: random.Random) -> dict:
    """Randomisation test (protocol Section 7): redraw only the within-block arm orders.
    Sessions, positions, durations and episode order stay fixed. Returns {episode_id: action_at_s}."""
    by_block: dict = {}
    for se in schedule["sessions"]:
        for e in se["episodes"]:
            if e["role"] == "study":
                by_block.setdefault(e["block"], []).append(e)
    out = {}
    for blk in sorted(by_block):
        eps = sorted(by_block[blk], key=lambda e: e["block_pos"])
        arms = [e["action_at_s"] for e in eps]
        rng.shuffle(arms)
        for e, a in zip(eps, arms):
            out[e["episode_id"]] = a
    return out


def check_blocked(schedule: dict, cfg: dict) -> list:
    """Structural checks of protocol Section 4. Returns a list of problems (empty = all pass)."""
    d = cfg["design"]
    m, classes, times = int(d["reps_per_class_and_time"]), list(d["classes"]), list(d["action_times_s"])
    probs = []
    study = [e for se in schedule["sessions"] for e in se["episodes"] if e["role"] == "study"]
    cells: dict = {}
    for e in study:
        cells[(e["run"], e["action_at_s"])] = cells.get((e["run"], e["action_at_s"]), 0) + 1
    if len(cells) != len(classes) * len(times) or set(cells.values()) != {m}:
        probs.append("cell counts are not all m")
    blocks: dict = {}
    for se in schedule["sessions"]:
        for e in se["episodes"]:
            if e["role"] == "study":
                blocks.setdefault(e["block"], []).append((se["session"], e))
    for blk, items in blocks.items():
        if len({s for s, _ in items}) != 1:
            probs.append(f"block {blk} is split across sessions")
        if sorted((e["action_at_s"] is None, e["action_at_s"] or 0) for _, e in items) != \
                sorted((t is None, t or 0) for t in times):
            probs.append(f"block {blk} does not hold one episode per arm")
        if len({e["run"] for _, e in items}) != 1:
            probs.append(f"block {blk} mixes fault types")
    for c in classes:
        n1 = sum(1 for se in schedule["sessions"] if se["half"] == 1 for b in se["blocks"] if b.startswith(c + "-"))
        if not ((m - 1) // 2 <= n1 <= (m + 2) // 2):
            probs.append(f"holdout half 1 has {n1} blocks of {c}")
    lo, hi = int(d["fault_duration_s"]["low"]), int(d["fault_duration_s"]["high"])
    if not all(lo <= e["fault_duration_s"] <= hi for e in study):
        probs.append("duration out of range")
    return probs
