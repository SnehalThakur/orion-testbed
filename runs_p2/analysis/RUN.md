# Study 1 (P2-main-1): the one registered analysis run

Registered on OSF: osf.io/78r3v (Open-Ended Registration, 28 Dec 2026, 5:31 PM IST = 12:01 UTC, under embargo).
The analysis below was run once, after that registration.

| Item | Value |
|---|---|
| Code | testbed/p2_analyze.py from commit 63fb69a (SHA-256 2ae01df1029ac3fac61bda601660436e36f84cd4749fb9a11837b48a5096ff0c); every registered Study 1 file checked against its registered SHA-256 before the run |
| Data | runs_p2: the 38 session archives; all match runs_p2/SHA256SUMS.txt and the reference list made when they were first downloaded |
| Agents | agents_p2/agents.json (SHA-256 55ccd3606ad0f19071587fe43d429a887b35fc1fee9f8a45b80154ab49e21649), built with p2_agent.export from the four runs in agents_p2/ (qwen2.5:7b 51344004998, nemotron-3-nano:4b 51404851268, qwen3:8b 51698109988, deepseek-r1:8b 51698345535); repeat-check files excluded; 600 answers per model |
| Command | `python testbed/p2_analyze.py runs_p2 --agents agents.json` |
| When | 28 Dec 2026, after the registration; exit status 0; 14.0 s |
| Software | Python 3.13.18, numpy 2.5.3, scipy 1.18.1, Linux, 2 CPUs (Claude's cloud workspace) |
| Seeds and settings | as registered: seed 20261216, 5 folds, gate bootstrap 500, evaluation bootstrap 2000, kappa 0.02, delta 0.05 |
| Outputs | p2_summary.txt (SHA-256 9b8d8dd05d5481372f97812a247bbf3ceb8c75318a247e571fd99378b01f2e66), p2_summary.json (SHA-256 5b2a9bcebb808e868855a889b22834ff3d936f85ac08a9671f7cf492d837920e), console.txt |

Excluded agent runs (not used, kept out of agents_p2): qwen2.5:7b run 51248739946 and qwen3:8b run 51510208271,
both started with the form defaults (3 episodes per archive), as logged before the analysis.
