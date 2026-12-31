# ORION operations console

A read-only observability and incident console for ORION's loop on DeathStarBench Social Network.
New package (31 Dec 2026). It changes no ORION file, takes no action on the cluster and never talks to the LLM.

## What it shows

| Page | Content |
|---|---|
| Overview | SLI now and over the run, incident counts, component health, ORION's activity feed, Kubernetes warnings |
| Incidents | every incident: injected fault (harness ground truth), stage, alert, LLM proposal, guard, gate, action, outcome |
| Incident | the loop L1–L8 as it happens; the probe timeline with markers; the exact evidence the LLM read; its answer; the guard; the gate row; action and verification; the studies' outcome rule |
| Logs | full-text search over every log line of every pod (`service:x level:error "phrase"`), level histogram, service facets, log patterns |
| Metrics | SLI success per API path, probe rounds, error lines per component, pods not ready, runner CPU, load and memory |
| Service map | call graph read from the DeathStarBench source (commit 6ecb097), coloured by health |
| Pipeline & gate | what each stage does; the frozen timing gate (gate_e2e.json) and its provenance |

ORION's decisions on screen are ORION's own (`orion_pilot/e2e.py`, unchanged): `live_hooks` only reads the incident
record while the loop runs. The **supporting signals** (error-rate anomaly score, new log patterns, root-cause ranking)
are the console's own heuristics, marked as such: not part of Study 1 or Study 2, not evaluated, not used by ORION.

## Run it live (GitHub Actions)

Actions → **ORION console live** → Run workflow. In the log of the step *Start the console and its link* (and as a
notice on the run page) a `https://….trycloudflare.com` link appears about one minute in. The five incidents start about
ten minutes in and take about an hour; the console stays open `hold_minutes` after the last one. The free Cloudflare
quick tunnel needs no account; its link is random and changes every run. The repository is public, so anyone who
reads the job log can open the link: the console is read-only.

When the run ends, its artifact `orion-console-<run>-<attempt>` holds `console/console.db`, the whole store.

## Show a finished run (laptop, light: no cluster, no LLM)

    pip install -r requirements.txt -r requirements-console.txt
    python -m orion_console serve --recorded --db <artifact>/console/console.db --gate gate_e2e.json
    # open http://127.0.0.1:8080  (a "RECORDED RUN" banner says it is not live)

An older showcase run (no console in it) can be turned into a store first:

    python -m orion_console record --bundle <unzipped e2e-showcase artifact> --db rec.db

## Test

    python -m orion_console selftest     # parsing, the live mirror, the ingest and the API; no cluster needed
