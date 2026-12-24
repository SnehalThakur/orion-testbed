"""Reads t5v22_request.json and prints the GitHub job matrix and arguments for .github/workflows/p2v22_t5.yml.

    python testbed/p2v22_t5_plan.py t5v22_request.json   ->  lines key=value for $GITHUB_OUTPUT
Checks every field, so that a typo stops the run before any job starts.
"""
from __future__ import annotations

import json
import sys

SCEN = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")
MS = (15, 20, 30)


def plan(r: dict) -> dict:
    m, n, parts = int(r["m"]), int(r["n"]), int(r.get("parts", 10))
    sc = list(r.get("scenarios", SCEN))
    if m not in MS:
        raise SystemExit(f"m must be one of {MS}, got {m}")
    if not set(sc) <= set(SCEN) or not sc:
        raise SystemExit(f"unknown scenarios: {sorted(set(sc) - set(SCEN))}")
    if not 1 <= parts <= 25 or len(sc) * parts > 256:
        raise SystemExit("parts must be 1-25 and scenarios x parts <= 256 (GitHub's matrix limit)")
    bg, be, npm = int(r.get("b_gate", 2000)), int(r.get("b_eval", 2000)), int(r.get("n_perm", 2000))
    seed0 = int(r.get("seed0", 1000))
    tag = f"m{m}-n{n}-b{bg}"
    args = f"--m {m} --n {n} --seed0 {seed0} --b-gate {bg} --b-eval {be} --n-perm {npm}"
    inc = [{"scenario": s, "part": k} for s in sc for k in range(1, parts + 1)]
    return {"matrix": json.dumps({"include": inc}), "m": str(m), "parts": str(parts), "args": args, "tag": tag}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = plan(json.load(open(argv[0])))
    for k, v in out.items():
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
