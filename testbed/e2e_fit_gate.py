"""Freeze the timing gate for the end-to-end demonstration, from all Study 2 sessions. DRAFT, 28 Dec 2026.

    python testbed/e2e_fit_gate.py runs_s2 gate_e2e.json

The gate is the registered one (testbed/p2_analyze.py: model_obs, choose, KAPPA, Q_GATE, B_GATE, seed), fitted
exactly as in one fold of the analysis, but with every Study 2 session as training data: the demonstration's
incidents are new, so no session needs to be held out. Per symptom and deadline it stores the wait (s), or null for
never. A symptom never seen gets 60 s, as in the analysis. Run once, after the Study 2 analysis; the output's
SHA-256 goes into protocol_e2e.yaml before any demonstration incident runs.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_analyze as A  # noqa: E402


def fit(T: dict, seed: int = A.SEED, b_gate: int = A.B_GATE) -> dict:
    rng = np.random.default_rng(seed)
    sess_ids = np.unique(T["session"])
    sidx = np.searchsorted(sess_ids, T["session"])
    present = np.array([np.any(T["ai"] == i) for i in range(A.NA)])
    syms = sorted(set(T["symptom"]))
    sym = np.array([syms.index(s) for s in T["symptom"]])
    cnt = rng.multinomial(len(sess_ids), np.ones(len(sess_ids)) / len(sess_ids), b_gate).astype(float)
    out = {}
    for k, s in enumerate(syms):
        idx = np.where(sym == k)[0]
        w = cnt[:, sidx[idx]]
        rr = A._rows(T, idx)
        Pb, _ = A.model_obs(rr, w)
        P0, R0 = A.model_obs(rr, np.ones((1, len(idx))))
        ch = A.choose(Pb, None, P0[0], R0[0], A.KAPPA, q=A.Q_GATE, allowed=present)
        out[s] = {str(h): (None if A.ARMS[i] >= A.NEVER else int(A.ARMS[i])) for h, i in zip(A.HS, ch)}
    return out


def main() -> int:
    folder, dest = Path(sys.argv[1]), Path(sys.argv[2])
    rows = A.load(folder)
    T = A.table(rows)
    choice = fit(T)
    sums = (folder / "SHA256SUMS.txt").read_bytes()
    res = {"source": str(folder), "source_sums_sha256": hashlib.sha256(sums).hexdigest(),
           "analysis_sha256": hashlib.sha256(Path(A.__file__).read_bytes()).hexdigest(),
           "n_episodes": int(len(T["d"])), "n_sessions": int(len(np.unique(T["session"]))),
           "seed": A.SEED, "b_gate": A.B_GATE, "kappa": A.KAPPA, "q_gate": A.Q_GATE,
           "unseen_symptom_wait_s": 60, "choice": choice}
    dest.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(choice, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
