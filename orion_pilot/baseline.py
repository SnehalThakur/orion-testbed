"""Fault-free baseline: how noisy is the SLI probe when nothing is injected?

Run this BEFORE freezing the protocol. It records probe rounds for a fixed time with no
fault and no action, then reports per-target failures and, for debounce k = 1..5, the
share of W-second windows that would contain a (debounced) failure. The debounce k for
the pilot is then chosen by the rule written in protocol.yaml, using these data only.

    python -m orion_pilot.baseline --minutes 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from .outcome import window_false_alarm_rate
from .runner import obtain_token, probe_round


def longest_bad_run(oks: list) -> int:
    best = cur = 0
    for ok in oks:
        cur = 0 if ok else cur + 1
        best = max(best, cur)
    return best


def summarise(rec: dict, window_s: float, max_gap_s: float | None = None) -> dict:
    samples = [(s[0], bool(s[1])) for s in rec["samples"]]
    oks = [ok for _, ok in samples]
    n_targets = len(rec["targets"])
    per_target = [0] * n_targets
    for s in rec["samples"]:
        for i, c in enumerate(s[2]):
            if c != "200":
                per_target[i] += 1
    durs = sorted(s[3] for s in rec["samples"])
    q = lambda p: durs[min(len(durs) - 1, int(p * len(durs)))] if durs else None
    return {
        "rounds": len(oks),
        "bad_rounds": oks.count(False),
        "bad_round_share": (oks.count(False) / len(oks)) if oks else None,
        "failures_per_target": dict(zip(rec["targets"], per_target)),
        "longest_bad_run_rounds": longest_bad_run(oks),
        "round_duration_s": {"median": q(0.5), "p95": q(0.95), "max": durs[-1] if durs else None},
        "window_false_alarm_by_k": {k: window_false_alarm_rate(samples, window_s, k) for k in range(1, 6)},
        "window_false_alarm_incl_gaps_by_k": ({k: window_false_alarm_rate(samples, window_s, k, max_gap_s)
                                               for k in range(1, 6)} if max_gap_s else None),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol.yaml")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--out", default="runs_baseline")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.protocol).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"protocol_version": cfg["protocol_version"], "targets": [t if isinstance(t, str) else t["url"] for t in cfg["sli"]["targets"]],
           "started_wall": time.time(), "samples": []}
    if "token" in cfg["sli"]:
        rec["token"] = obtain_token(cfg, False)
        print("token:", {k: v for k, v in rec["token"].items() if k != "stderr"})
    t0 = time.time()
    while time.time() - t0 < a.minutes * 60:
        r0 = time.time()
        ok, codes = probe_round(cfg, False)
        rec["samples"].append([round(r0 - t0, 2), ok, codes, round(time.time() - r0, 3)])
        time.sleep(cfg["sli"]["probe_interval_s"])
    f = out / f"baseline_{int(rec['started_wall'])}.json"
    f.write_text(json.dumps(rec))
    print(f"saved {f}")
    print(json.dumps(summarise(rec, cfg["timing"]["window_w_s"], cfg["timing"].get("max_gap_s")), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
