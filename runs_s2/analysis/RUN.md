# Study 2 (S2-main-1): the one registered analysis run

Registered on OSF as an addendum to P2-main-1 (osf.io/78r3v), before any Study 2 episode.
The analysis below was run once, after all 38 sessions.

| Item | Value |
|---|---|
| Code | testbed/p2_analyze.py unchanged from commit 63fb69a (SHA-256 2ae01df1029ac3fac61bda601660436e36f84cd4749fb9a11837b48a5096ff0c), with orion_pilot/p2_policy.py, p2_scrub.py and stats.py unchanged since 63fb69a; run from a clean checkout of main at ba6309b. Every registered Study 1, Study 2 and E2E file (19) checked against its registered SHA-256 before the run: no mismatch |
| Data | runs_s2: the 38 session archives; all match runs_s2/SHA256SUMS.txt and the reference copy made when they were first downloaded |
| Agents | agents_s2/agents.json (SHA-256 32e33401c7a55f8de8e9fdd4e9dcdf66c78f528a1d7053b50135898a0687723a), built with p2_agent.export from two runs: qwen2.5:7b 52382137129 and nemotron-3-nano:4b 52536166593; repeat-check files excluded; 600 answers per model, all with the registered digest and settings |
| Command | `python testbed/p2_analyze.py runs_s2 --agents agents_s2/agents.json` |
| When | 30 Dec 2026; exit status 0; 12.4 s |
| Software | Python 3.13.18, numpy 2.5.3, scipy 1.18.1, Linux, 2 CPUs (Claude's cloud workspace); the same as the Study 1 run |
| Seeds and settings | as registered: seed 20261216, 5 folds, gate bootstrap 500, evaluation bootstrap 2000, kappa 0.02, delta 0.05 |
| Outputs | p2_summary.txt (SHA-256 a93ce4b0fc634f51a515958d9d406101e12c73334d5f07d50bbe7465608ed096), p2_summary.json (SHA-256 4a7ba3414aca68ffd07122017c6680c68fbe0abf2e2acb7724f8fca817e45bb5), console.txt |

## Deviation: two of the four agents were not yet available

The protocol names four agents. qwen3:8b and deepseek-r1:8b had not finished with the registered
settings when this analysis ran (see agents_s2/set_aside.md). Agents are secondary in the protocol and are
not among the six Holm claims.

Before running, the frozen analysis was run on the Study 1 data (already analysed and committed) three
ways: with all four agents, with qwen2.5:7b and nemotron-3-nano:4b only, and with no agents. Outside the
agent rows (and agent-versus-gate comparisons), the three outputs were identical, value for value (0
differences in a full walk of the output). The agent rows of the two shared models were also identical. So
adding agents changes no primary, Holm, Hajek, RQ1, RQ2 or flow number.

When the two remaining agents are available, the same command will be run once more with all four. Its
non-agent output must equal this run's exactly; that check, and its result, will be recorded here. Only the
agent rows of that second run are new.
