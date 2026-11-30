# orion-testbed

Testbed harness for ORION Phase 2 on GitHub-hosted runners. Private. Contains no paper files and no results.

## Status (29 Nov 2026)

| Part | State |
|---|---|
| `.github/workflows/gha_smoke.yml` (G0) | Run 1 (46295029608, 29 Nov 2026) failed in setup: six deployments did not finish a second rollout within 600 s. Fix in `testbed/patch_manifests.py`. Run 3 (46413437622, 30 Nov): one rollout each; userservice Pending (Insufficient cpu: 1775m of 2000m requested, it needs 260m); balancereader, ledgerwriter, transactionhistory exit with code 1 after about 36 s, cause not yet known. Run 4 (46486120813, coredns 1): userservice ready; the three Java services crash at start with a NullPointerException in the JDK's cgroup v2 detection (Java 17.0.4.1 in the images; matches OpenJDK JDK-8287073) on the ubuntu26 runner image. Run 5 pins `ubuntu-24.04`. Fault-free only: builds the testbed, probes the P1 SLI, records the runner |
| `testbed/` | Same versions and the same two deviations as the laptop testbed (see `testbed/versions.env`) |
| `orion_pilot/` (runner, outcome, baseline), `protocol_p1.yaml` | Copied unchanged from the laptop repo `orion-pilot`, commit 0b5ad4e. sha256 in `HASHES.txt` |

## What G0 must answer

1. Do all Bank of Anthos and Chaos Mesh pods schedule and become ready on the runner (2 vCPU, 8 GB, 14 GB disk for private repositories)?
2. How long does setup take?
3. How noisy is the fault-free probe here (bad rounds, gaps, round duration) compared with the laptop baseline of 21 Nov 2026 (15 single bad rounds in 594)?
4. How much CPU steal and memory pressure does the runner show?

## Run

Actions tab -> "G0 smoke" -> Run workflow. Download the artifact `g0-smoke-<run id>-<attempt>` when it ends.
Nothing runs on push.
