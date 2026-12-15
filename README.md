# orion-testbed

Testbed harness for ORION Phase 2 on GitHub-hosted runners (PhD work, IIIT Nagpur). Work in progress.

**No results here.** Runs in `runs_*/` are harness checks (does the testbed build, does the reset work).
They are not experiments and must not be read or cited as findings. No licence is granted yet: you may
read the code, but reuse needs the authors' permission. Workflows start only by hand from accounts with
write access.

## Status (13 Dec 2026)

| Part | State |
|---|---|
| `.github/workflows/gha_smoke.yml` (G0) | Run 1 (46295029608, 29 Nov 2026) failed in setup: six deployments did not finish a second rollout within 600 s. Fix in `testbed/patch_manifests.py`. Run 3 (46413437622, 30 Nov): one rollout each; userservice Pending (Insufficient cpu: 1775m of 2000m requested, it needs 260m); balancereader, ledgerwriter, transactionhistory exit with code 1 after about 36 s, cause not yet known. Run 4 (46486120813, coredns 1): userservice ready; the three Java services crash at start with a NullPointerException in the JDK's cgroup v2 detection (Java 17.0.4.1 in the images; matches OpenJDK JDK-8287073) on the ubuntu26 runner image. Run 5 pins `ubuntu-24.04`. Fault-free only: builds the testbed, probes the P1 SLI, records the runner |
| `.github/workflows/t3_session_a.yml` (T3 Session A) | Run 46640641064 (1 Dec 2026, 2 vCPU): P0-P4 met; perturbation rollouts stuck on Insufficient cpu, so P5 was added for the 4-vCPU rerun. R1 capture of the golden state, then R2-R4 verified resets, no fault. Driver `testbed/t3_session_a.py`; pass rule P0-P4 written in its header before the first run |
| `.github/workflows/t3_session_b.yml` (T3 Session B) | Run 47998558775 (8 Dec 2026, T3-draft-1): M1 never injected; fixed in T3-draft-2. Rerun 48125251706 (T3-draft-2): passed; C2 and M1 kept, C1 does not manifest (as predicted). X0: restore the stored golden state of run 47894359784 (`golden_store/`) into a fresh cluster; then smoke runs C1, C2, C2+action, M1, M1+action. Driver `testbed/t3_session_b.py`; pass rule in its header |
| `.github/workflows/t3_session_c.yml` (T3 Session C) | Run 48142793145 (9 Dec 2026): passed. B1 and B2C kept; B2R fails only after 60 s (delayed outage); env wins over envFrom |
| `.github/workflows/t3_session_d.yml` (T3 Session D) | Run 48213148343 (9 Dec 2026): passed. S1 kept; P1 does not manifest within 120 s (stuck rollout). T3 Sessions A to D complete |
| `.github/workflows/t3_session_e.yml` (T3 Session E) | Run 48392368284 (10 Dec 2026): both parts passed. e1: all 16 design-factor points manifest; e2: C2T, M1T, S1T kept, RPK and RDK enter. T3 complete |
| `.github/workflows/t4_pilot.yml` (T4 pilot) | Run in 15 sessions, 10 to 12 Dec 2026: 174 of 174 episodes valid. Records in `runs_t4/`, analysis in `runs_t4/analysis/` (design values for later planning, not findings) |
| `.github/workflows/t3b_smoke.yml` (T3b smoke) | Run 49085158182 (g1, g3, g4) and 49113065000 (g2 rerun), 13 Dec 2026: 32 of 32 runs valid. PFL, PFB, PFT, NPF and DBF kept; NPB and partial failure never showed on the SLI and were dropped. Records in `runs_t3b/` |
| `.github/workflows/t4b_pilot.yml` (T4b pilot) | Run 49142453751, 13 to 14 Dec 2026: 68 of 68 episodes valid in 6 sessions. Records in `runs_t4b/`, analysis in `runs_t4b/analysis/` (`testbed/t4b_analyze.py`; design values for later planning, not findings) |
| `testbed/t5_sizing.py`, `testbed/t5_plan.py` (T5) | Planning simulator and sample-size study for the Paper 2 main campaign, 14 Dec 2026, from the T4b design values. Outputs in `runs_t5/`; `testbed/t4b_symptoms.py` reads the decision-time symptom from the T4b snapshots. Planning values, not findings |
| `protocol_p2.yaml`, `schedule_p2.json`, `.github/workflows/p2_main.yml` (Paper 2 main study, DRAFT) | Approved design of 14 Dec 2026: the arm is the action time (60 to 420 s, or never), 15 episodes per fault type and time, fault duration drawn per episode in the schedule; 38 sessions in two waves. Not to be run before the protocol is frozen and registered on OSF. `orion_pilot/p2_episode.py` runs timed actions and records every pod at the end (action cost); `orion_pilot/p2_scrub.py` removes injection traces from a snapshot before any agent sees it. Tests in `tests/test_p2_main.py` |
| `testbed/p2_analyze.py` (Paper 2 main analysis, DRAFT) | The analysis named in `protocol_p2.yaml`, to be frozen with it: gate and waiting rule fitted by 5-fold cross-fitting over sessions, doubly robust scoring with the known 1/8 propensity, RQ1 to RQ3, secondary outcomes. Decision model in `orion_pilot/p2_policy.py` (shared with T5). Tested on the stored T4b files, a synthetic main-study archive and a simulated main study (`tests/test_p2_analyze.py`) |
| `orion_pilot/p2_agent.py` (Paper 2 LLM agents, DRAFT) | Zero-shot LLM agent baseline through a local Ollama server (standard library only; runs on a laptop): a fixed operator's view of the scrubbed evidence at the decision time, one call per episode for all three deadlines, temperature 0, fixed seed, JSON schema, invalid or truncated answers count as acting at 60 s. One call at a time, a pause between calls, a GPU temperature guard, and resume after a stop. Output feeds `testbed/p2_analyze.py --agents`. Tests in `tests/test_p2_agent.py` |
| `golden_store/run-47894359784/` | Golden state captured by Session A run 47894359784 (demo bank data of Bank of Anthos). Dump sha256 values are in its `golden.json` |
| `testbed/` | Same versions and the same two deviations as the laptop testbed (see `testbed/versions.env`) |
| `orion_pilot/` (runner, outcome, baseline), `protocol_p1.yaml` | Copied unchanged from the laptop repo `orion-pilot`, commit 0b5ad4e. sha256 in `HASHES.txt` |
| `orion_pilot/` (p2_reset, p2_probe, p2_smoke), `protocol_t3.yaml`, `tests/test_p2.py` | Same files as in `orion-pilot`. p2_smoke.py, protocol_t3.yaml and tests/test_p2.py amended to T3-draft-2 on 8 Dec 2026 and T3-draft-3 on 10 Dec 2026, in both repos. sha256 in `HASHES.txt`; must equal the orion-pilot copies |
| `orion_pilot/p2_episode.py`, `protocol_t4.yaml`, `schedule_t4.json`, `tests/test_t4.py` | T4 files; first copied to `orion-pilot` as well. From T3b (13 Dec 2026) on, Phase 2 code lives in this repository only; `p2_episode.py` gained the T3b duration and snapshot steps, which change nothing when a protocol has neither (tests check T4). sha256 in `HASHES.txt` |
| `orion_pilot/p2_snapshot.py`, `orion_pilot/stats.py`, `protocol_t3b.yaml`, `protocol_t4b.yaml`, `schedule_t4b.json`, `tests/test_t3b.py`, `tests/test_t4b.py`, `tests/test_t4_analysis.py` | Phase 2 files in this repository only. sha256 in `HASHES.txt` |

## What G0 must answer

1. Do all Bank of Anthos and Chaos Mesh pods schedule and become ready on the runner (2 vCPU, 8 GB, 14 GB disk for private repositories)?
2. How long does setup take?
3. How noisy is the fault-free probe here (bad rounds, gaps, round duration) compared with the laptop baseline of 21 Nov 2026 (15 single bad rounds in 594)?
4. How much CPU steal and memory pressure does the runner show?

## Run

Actions tab -> "G0 smoke" -> Run workflow. Download the artifact `g0-smoke-<run id>-<attempt>` when it ends.
Nothing runs on push.
