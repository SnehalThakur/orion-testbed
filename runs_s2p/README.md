# Study 2 pilot (S2-pilot-1): records and what was checked

Run 52064601664 of workflow "S2 sessions" (study pilot, sessions 1 and 2), commit 8761f33, protocol
`protocol_s2_pilot.yaml` (SHA-256 da9a155bdf03...), started 27 Dec 2026. The two archives here are the artifacts
as downloaded; `SHA256SUMS.txt` lists them. Pilot episodes are a harness check. They are not Study 2 data and
are never analysed as evidence.

## What the records show

- Setup: 196 s and 203 s from start to probe ready (`setup_times.txt`). Social graph: 37,624 follow requests
  succeeded (`init_social_graph.txt`); 962 users in user-mongodb at the golden copy; seed posts 1,924 of 1,924
  answered 200. All 73 manifest changes are the D1-D5 deviations of `testbed/sn_manifests.py` (no pins yet).
- The same image digests were pulled in both sessions (`sn_image_ids.txt`).
- Start check X0 passed in both sessions (reset 7.05 s and 7.09 s). Both sessions gave the same Deployment spec
  hashes (`spec_hashes.json`).
- 14 of 14 episodes valid. Every episode had its 30 s clean baseline (no `preflight_failed` event). No session
  stopped. Episodes took 641 to 679 s, resets 6.8 to 44.3 s (44 s after a rollout restart).
- Node load during the sessions: CPU busy median 0.07, maximum 0.35; available memory never below 13,170 MB
  (`host_samples.csv`). No OOM kill and no image-pull error in the events or node descriptions.
- Symptoms seen by the gate (scrubbed snapshot at 40 s): PFS not_ready:post-storage-service; PFT
  not_ready:user-timeline-service; DBF not_ready:post-storage-mongodb; NPC and NPH all_ready (the shared-symptom
  pair, as designed); S1 and RPK all_ready. The leak check found nothing in any snapshot.

| episode | run | arm | fault s | first bad s | recovery starts s | recovered by 135/240/480 | action | reset s |
|---|---|---|---|---|---|---|---|---|
| s01-01 | S1 | action | - | 3.29 | 62.88 | y/y/y | yes | 6.97 |
| s01-02 | NPH | never | 113 | 6.39 | 150.58 | n/y/y | no | 7.0 |
| s01-03 | NPC | never | 463 | 4.4 | 463.99 | n/n/y | no | 6.9 |
| s01-04 | DBF | never | 307 | 0.89 | 313.43 | n/n/y | no | 6.77 |
| s01-05 | DBF | at60 | 204 | 0.87 | 210.21 | n/y/y | yes | 44.06 |
| s01-06 | PFT | at60 | 164 | 33.34 | 67.26 | y/y/y | yes | 44.05 |
| s01-07 | RPK | action | - | - | - | n/n/n | no | 6.98 |
| s02-01 | RPK | action | - | - | - | n/n/n | no | 7.08 |
| s02-02 | PFS | never | 200 | 32.34 | 206.85 | n/y/y | no | 7.14 |
| s02-03 | PFT | never | 474 | 30.29 | - | n/n/n | no | 7.06 |
| s02-04 | PFS | at60 | 217 | 34.34 | 69.94 | y/y/y | yes | 44.03 |
| s02-05 | NPC | at60 | 500 | 4.4 | 68.94 | y/y/y | yes | 13.44 |
| s02-06 | NPH | at60 | 441 | 6.47 | 74.53 | y/y/y | yes | 44.34 |
| s02-07 | S1 | action | - | 5.47 | 65.15 | y/y/y | yes | 7.2 |

## Behaviour to report in the paper

- PFS and PFT first fail 30 to 34 s after injection: the service container keeps running until it is stopped
  after the 30 s grace period. DBF and the partitions fail within 7 s.
- Under pod-failure the service container cannot start the pause image with its own command, so it restarts
  with StartError and CrashLoopBackOff until the fault ends (8 restarts in the 474 s PFT episode). In the pilot,
  service recovered 6 to 8 s after the fault ended.
- The DBF runbook action (restart post-storage-service) does not help while the database is down: recovery came
  after the fault ended in both DBF episodes, with or without the action.
- After an NPH partition ended, recovery came 38 s later (one episode).
- RPK (pod kill) heals by itself within 1 to 2 probe rounds; it did not manifest, so D1 took no action.
- Posts accumulate (no data restore): post-storage held 1,947 posts at the golden copy of session 1 and 4,177
  after its 7 episodes.

## Changes made after the pilot (S2-main-1)

Images pinned by digest (`testbed/sn_image_pins.txt`); the X0a reference (`golden_store/sn-reference/`); a
start-check-only mode; the Study 2 agents workflow. The faults, SLI, timing, design and analysis are unchanged.
