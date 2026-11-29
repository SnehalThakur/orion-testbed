"""Outcome definitions, applied identically to both arms.

An episode is a list of probe samples (t_seconds_since_injection, ok: bool), where
ok means every SLI target answered as expected in that probe round.

Definitions (pre-registered in protocol.yaml):
- manifested: the SLI failed in at least `min_bad_rounds` rounds within
  `manifest_window_s` seconds after injection. Episodes where the fault never
  manifested are excluded from the effect estimate and reported separately.
- sustained recovery R_W: there is a time t with t_action <= t <= t_max - W such
  that every sample in [t, t + W] is ok, and the samples cover that interval
  without a gap longer than `max_gap_s`.
- time_to_recovery: the first such t (seconds since injection), else None.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

Sample = Tuple[float, bool]


@dataclass
class OutcomeSpec:
    t_action: float
    t_max: float
    window_w: float
    manifest_window_s: float
    min_bad_rounds: int
    max_gap_s: float


def manifested(samples: Sequence[Sample], spec: OutcomeSpec) -> bool:
    bad = sum(1 for t, ok in samples if 0 <= t <= spec.manifest_window_s and not ok)
    return bad >= spec.min_bad_rounds


def time_to_sustained_recovery(samples: Sequence[Sample], spec: OutcomeSpec) -> Optional[float]:
    s = sorted(samples)
    n = len(s)
    for i in range(n):
        t_start, ok = s[i]
        if t_start < spec.t_action or t_start > spec.t_max - spec.window_w:
            continue
        if not ok:
            continue
        end = t_start + spec.window_w
        j = i
        prev_t = t_start
        good = True
        while j < n and s[j][0] <= end:
            if not s[j][1] or s[j][0] - prev_t > spec.max_gap_s:
                good = False
                break
            prev_t = s[j][0]
            j += 1
        # the window must be covered up to its end
        if good and end - prev_t <= spec.max_gap_s:
            return t_start
    return None


def sustained_recovery(samples: Sequence[Sample], spec: OutcomeSpec) -> bool:
    return time_to_sustained_recovery(samples, spec) is not None


def debounce(samples: Sequence[Sample], k: int) -> list:
    """A round stays 'bad' only if it belongs to a run of at least k consecutive bad rounds.

    k = 1 returns the samples unchanged. Applied identically to both arms; k is chosen
    from fault-free baseline data only (see baseline.py), never from episode outcomes.
    """
    s = sorted(samples)
    if k <= 1:
        return list(s)
    out = [list(x) for x in s]
    i = 0
    while i < len(s):
        if s[i][1]:
            i += 1
            continue
        j = i
        while j < len(s) and not s[j][1]:
            j += 1
        if j - i < k:  # short run of failures: treat as probe noise
            for m in range(i, j):
                out[m][1] = True
        i = j
    return [(t, ok) for t, ok in out]


def window_false_alarm_rate(samples: Sequence[Sample], window_s: float, k: int,
                            max_gap_s: float | None = None) -> float:
    """Share of window start points in fault-free data whose window [t, t+window_s]
    contains at least one bad round after debouncing with k, or (if max_gap_s is given)
    a probe gap longer than max_gap_s. Used only on baseline data."""
    s = debounce(samples, k)
    if not s:
        return float("nan")
    starts = [t for t, _ in s if t + window_s <= s[-1][0]]
    if not starts:
        return float("nan")
    bad_times = [t for t, ok in s if not ok]
    gaps = [] if max_gap_s is None else [(a[0], b[0]) for a, b in zip(s, s[1:]) if b[0] - a[0] > max_gap_s]
    hits = sum(1 for t0 in starts
               if any(t0 <= b <= t0 + window_s for b in bad_times)
               or any(g1 > t0 and g0 < t0 + window_s for g0, g1 in gaps))
    return hits / len(starts)


def recovery_start(samples: Sequence[Sample], spec: OutcomeSpec) -> Optional[float]:
    """Start of the first sustained window (W, gap rule) after the first bad round.

    Unlike time_to_sustained_recovery it has no t_action floor, so it can be compared
    with any deadline H (P1 estimand). Returns None if never bad or never recovered."""
    s = sorted(samples)
    first_bad = next((t for t, ok in s if not ok), None)
    if first_bad is None:
        return None
    after = [(t, ok) for t, ok in s if t > first_bad]
    floorless = OutcomeSpec(t_action=0, t_max=spec.t_max, window_w=spec.window_w,
                            manifest_window_s=spec.manifest_window_s, min_bad_rounds=spec.min_bad_rounds,
                            max_gap_s=spec.max_gap_s)
    return time_to_sustained_recovery(after, floorless)


def recovered_by(samples: Sequence[Sample], spec: OutcomeSpec, horizon_s: float) -> bool:
    t = recovery_start(samples, spec)
    return t is not None and t <= horizon_s
