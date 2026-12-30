# Gate for the end-to-end demonstration: the one fitting run

| Item | Value |
|---|---|
| Code | testbed/e2e_fit_gate.py (from commit 32ce7ea), which calls testbed/p2_analyze.py unchanged from 63fb69a (SHA-256 2ae01df1029ac3fac61bda601660436e36f84cd4749fb9a11837b48a5096ff0c); run from main at 7fc6017, after the one Study 2 analysis |
| Data | runs_s2, all 38 sessions, 600 study episodes (SHA256SUMS.txt SHA-256 11a4223d3b0cd994fdf11e927b8e37b5fe697a493d5c7ec99cdfcbdf49bc78b9) |
| Command | `python testbed/e2e_fit_gate.py runs_s2 gate_e2e.json` |
| When | 30 Dec 2026; exit status 0; 7.6 s; Python 3.13.18, numpy 2.5.3, scipy 1.18.1 |
| Settings | as registered for the gate: seed 20261216, gate bootstrap 500, kappa 0.02, q 0.5; a symptom never seen gets 60 s |
| Output | gate_e2e.json, SHA-256 399e6dcf62117a0b7965afb2f9aa6c8ca249e77e059b2e918dd01adde7aaf752 |

Waits (s; null = never), by symptom and deadline:

| Symptom | 135 s | 240 s | 480 s |
|---|---|---|---|
| all_ready (NPC, NPH) | 120 | 180 | never |
| not_ready:post-storage-mongodb (DBF) | never | never | 60 |
| not_ready:post-storage-service (PFS) | 120 | 180 | never |
| not_ready:user-timeline-service (PFT) | 120 | 180 | 420 |

Check against the Study 2 analysis (runs_s2/analysis/p2_summary.txt, "Gate's choice per symptom"): in every cell
this choice equals the choice of at least four of the five folds.

The demonstration uses the 240 s column (protocol_e2e.yaml, deadline_s 240). This file's SHA-256 goes into
protocol_e2e.yaml after the harness pilot, before any demonstration incident.
