# Paper 2, protocol v2.2 line: code (branch v21)

These files implement protocol v2.2 ("ORION Paper 2: protocol v2.2", the doc) as **new modules only**.
They live on branch `v21` only. Nothing here goes to `main`. Every output name carries `v22` (`runs_t5v22`,
`t5v22_*.jsonl`, workflow "P2v22 T5", artifacts `p2v22-t5-*`), so that nothing mixes with the other Paper 2
line (`protocol_p2.yaml`, `runs_p2`, the `p2_*` workflows).
No existing file is changed and no existing module is imported (a test checks this). The design work of
18–19 Dec in `p2_policy.py`, `p2_analyze.py`, `t5_sizing.py` and `protocol_p2.yaml` is untouched. Which
line becomes Paper 2 is decided later, with Dr Jain.

Patch 2 includes patch 1 (the permuted-block schedule and the recovery estimators), renamed to `p2v21_*`
and no longer editing `p2_episode.py`. Do not apply patch 1 as well.

## Files

| File | Protocol | What it does |
|---|---|---|
| `orion_pilot/p2v21_schedule.py` | §4 | Permuted blocks of 8, sessions of whole blocks, holdout halves, re-randomisation, checks |
| `orion_pilot/p2v21_recovery.py` | §8.1 Steps 1–2 | Joint piecewise-hazard + restart likelihood (exact on the 2 s grid, with analytic gradient and bootstrap weights), no-effect randomisation test, Kaplan–Meier check |
| `orion_pilot/p2v21_gate.py` | §8 | Gate G Steps 3–5 (predicted attainment, simultaneous bound in both forms, choice); B1–B7; information-access guard; fallback rule |
| `testbed/p2v21_analysis.py` | §5–7, 9, 10 | Outcome codes; DR with e = 1/8; H3 on frozen policies (holdout); wild cluster bootstrap; missing-data bounds; certification; RQ1 and H1a; randomisation test; cross-fitted values; RQ4 two-way scoring; Fréchet bounds |
| `testbed/p2v21_truthsim.py` | §8.1, §11 | Known-truth simulator; whole simulated studies; scenarios S0–S9; Monte Carlo truth with common random numbers; S5 calibration |
| `testbed/p2v21_t5.py` | §11 | T5 driver (time, run, rule); every Section 11 measure; the sample-size rule |
| `tests/test_p2v21_*.py` | | 47 tests |
| `requirements-p2v21.txt` | | numpy 2.2.6, scipy 1.15.3, PyYAML 6.0.3 |
| `.github/workflows/p2v22_t5.yml` | §11 | T5 on GitHub runners, started by pushing `t5v22_request.json` to `v21` |
| `testbed/p2v22_t5_plan.py` | §11 | Reads and checks the request file, builds the job matrix |
| `t5v22_request.json` | §11 | What T5 runs; as committed, the 15-minute smoke run |

Run the tests: `PYTHONPATH=. python -m pytest -q tests/test_p2v21_*.py`

Run T5 (never on the laptop). GitHub's "Run workflow" button works only for workflows on the default branch,
so this one starts when `t5v22_request.json` is pushed to `v21`:

1. Smoke run: push the file as committed (n = 2, small bootstrap sizes; 10 jobs, about 15 minutes).
2. Full run: set `"n": 200, "parts": 10, "b_gate": 2000, "b_eval": 2000, "n_perm": 2000` and push (100 jobs,
   at most 10 at a time, 4 processes each; roughly 5 hours).
3. If the rule fails at m = 15, the same with `"m": 20`. Combine runs with
   `python testbed/p2v21_t5.py rule --out <folder1> --out <folder2>`; a study seen twice is counted once.
4. At the chosen m: `"n": 1000, "scenarios": ["S5", "S7"]` (protocol Section 11).

Each run's summary is the artifact `p2v22-t5-<tag>-summary`.

## Not in this patch

- B8–B10 and B12 (the LLM conditions) run through the existing agent harness. B12's prompt (symptom,
  still-failing status and deadline only) is not written yet.
- B11 (privileged diagnostic, supplement only).
- The loader from real episode files into the v2.1 table, and the adjudication script for INF and SYS.
  Simulated tables already have the final layout.
- The procedure-level (nested) bootstrap of Section 7, a sensitivity analysis.
- Calibration plots (Brier score and log loss are also still to add); the RQ2 certification classes are in.

## Decisions found while coding

Approved on 22 Dec 2026 (to be recorded as v2.2 amendments in the protocol doc): **2** tie tolerance 0.01;
**3** S5 replaced as described; **5** T5 picks the τ_k(240) interval method (`p2v21_t5.tau_method`). Items 1, 4
and 6–8 are implementation choices stated here and in the code; they need no separate approval unless you object.

1. **No-effect decision inside the bootstrap.** The no-effect test is run once on the training data, and the
   bootstrap refits hold its result fixed. The protocol does not say. Re-running the test in every resample
   would add 2000 × 2000 permutations per symptom.
2. **Ties in Step 5.** The smoothed hazard predicts small natural-recovery probabilities where none can occur.
   For the pod failures it predicts an action rate of 0.991 at 120 s against 0.998 at 60 s; the truth is 1.000
   at both. With the literal rule, G then waits until 120 s for a saving that does not exist. Attainment is
   still protected by the bound, but the "fewer actions" half of H3 would partly rest on this artefact.
   **Approved:** `TIE_TOL = 0.01`. Rates within 0.01 of the lowest count as tied, and the earliest time wins.
3. **S5 as written cannot be built.** A correctly working gate keeps its own loss within κ = 0.02, so it cannot
   sit exactly δ = 0.05 below always-act. S5 here tests the non-inferiority test itself: a fixed rule (wait
   until 180 s on the ledgerwriter symptom) with R's log-SD set to 1.27, so that its true value at 240 s is
   exactly δ below always-act. **Approved.**
4. **S7 construction.** No natural onset before 480 s, and the database restart made effective, so every
   policy that acts does so in every episode and G's true action rate equals always-act's.
5. **Interval coverage for τ_k(240) at m = 15.** In S0, over 60–80 simulated studies, the session-bootstrap
   intervals covered 0.70–0.93 by type (about 0.81 overall). Bias was small, and the cluster-robust SE was
   within about 10% of the true spread. The shortfall comes from about 15 sessions per type and DR weights of
   8 on rare failures, which give a heavy-tailed estimate. Refitting the outcome model inside the bootstrap and
   the wild bootstrap did not fix it. T5 records four interval methods (session, refit, wild, CR1 with t on
   sessions − 1 df). **Approved:** T5 picks the method. A method is eligible if it covers at least 0.93 for every
   type in S0–S4 and S6; among eligible methods, the one whose mean coverage is closest to 0.95 wins (the session
   bootstrap wins ties). If no method is eligible, the rule moves to the next m.
6. **B7 under separation.** Logits are bounded at ±10 (p within 4.5e-5 of 0 or 1) instead of adding a penalty.
7. **Randomisation-test statistic.** It is the Hajek τ_k(240), because the DR outcome model uses the executed
   action, which is not defined for re-drawn arms.
8. **Session effects in the simulator.** The SD is 1.5 s on L and 1.5/62 on log R, from the T4b sentinels
   (between-session SD 1.51 s for S1 and 0.82 s for RPK, over 6 sessions).

## Measured cost

One simulated study at full sizes (B_gate = B_eval = n_perm = 2000) took 253 s on a 2-core cloud machine,
about 14 core-hours per 200 studies.
