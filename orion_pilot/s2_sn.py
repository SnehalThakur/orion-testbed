"""Study 2 (Paper 2 replication): the application layer for DeathStarBench Social Network. DRAFT, 27 Dec 2026.

Study 2 repeats the Study 1 design (protocol_p2.yaml, P2-main-1) on a second application. To keep the
replication exact, the episode loop is NOT copied: Study 2 runs orion_pilot/p2_episode.py unchanged (the
D1 rule, decision time, snapshot, timed actions, outcomes) and testbed/p2_analyze.py unchanged. Only the
parts that belong to the application are replaced, and they are all in this file:

  * the SLI probe: Social Network's API needs query strings and one POST (compose a post), which the
    Bank of Anthos probe (p2_probe.target_cmd) cannot send. round_ok is p2_probe.round_ok itself;
  * the verified reset: Bank of Anthos needed a database restore (p2_reset.py, ledger caches). Here the
    reset restores every Kubernetes object to the session's golden copy, removes any Chaos Mesh object,
    waits until every deployment is ready, and requires the SLI to be up for 3 rounds in a row. The data
    stores are NOT restored: posts written by the probe and the load generator accumulate during a session.
    Their document counts are recorded at every check, so the drift is visible. Episode order is
    randomised within each session, so the drift is balanced across arms;
  * the agent's system prompt names the application (orion_pilot/s2_agent.py).

install() points p2_episode at this module (p2_episode.p2_reset and p2_episode.p2_probe). Nothing in the
frozen Study 1 files changes.
"""
from __future__ import annotations

import json
import shlex
import time
from pathlib import Path

from . import p2_episode, p2_probe
from .p2_reset import clean_for_replace, compare, deployments, golden_dir, pin_context, rollout_ok, services, \
    spec_hash, wait_no_pods  # noqa: F401  (re-exported: p2_episode calls them through this module)
from .runner import kubectl, parse_codes

round_ok = p2_probe.round_ok        # the same pure rule as Study 1
CHAOS_KINDS = "podchaos,networkchaos"
APP_NAME = "DeathStarBench Social Network"

AGENT_SYSTEM = (
    "You are the on-call site reliability engineer for DeathStarBench Social Network, a social media web "
    "application running on Kubernetes in namespace sn. An alert fired at t = 0 s because the health probes "
    "started failing. It is now about 60 s after the alert. You decide when to run the runbook action for this "
    "alert. You may run it now (at 60 s), schedule it for a later time T (it then runs at T only if the service "
    "has not recovered by then), or never run it. The goal is that the service is healthy again by the deadline. "
    "Every action has a cost (risk of disruption and on-call work), so do not act if waiting would still meet "
    "the deadline. After the action, the service needs some time to become healthy again. Answer only with the "
    "JSON object asked for.")


# ---------------------------------------------------------------- probe

def _target(tg) -> dict:
    return {"url": tg} if isinstance(tg, str) else dict(tg)


def target_cmd(tg, t: int) -> str:
    """One curl call that prints the HTTP status code (000 on a timeout or a refused connection).
    A target is a URL (GET) or {url, method: POST, data: form string}. Everything is shell-quoted."""
    d = _target(tg)
    url = shlex.quote(d["url"])
    method = d.get("method", "GET").upper()
    if method == "GET":
        return f"curl -s -o /dev/null -m {t} -w '%{{http_code}}' {url}; echo"
    if method == "POST":
        data = shlex.quote(d.get("data", ""))
        return f"curl -s -o /dev/null -m {t} -X POST --data {data} -w '%{{http_code}}' {url}; echo"
    raise ValueError(f"unsupported method {method}")


def probe_script(cfg: dict) -> str:
    t = int(cfg["sli"]["request_timeout_s"])
    return "; ".join(target_cmd(tg, t) for tg in cfg["sli"]["targets"])


def probe_round(cfg: dict, dry: bool) -> tuple[bool, list]:
    """As p2_probe.probe_round: a missing line or a hung exec counts as failed, never as ok."""
    n = len(cfg["sli"]["targets"])
    r = kubectl(["exec", "-n", cfg["namespace"], cfg["probe_pod"], "--", "sh", "-c", probe_script(cfg)],
                check=False, dry=dry, timeout=cfg["sli"].get("round_timeout_s"))
    if not dry and r.returncode == 124 and r.stderr == "timeout":
        return False, ["exec-timeout"] * n
    codes = ["200"] * n if dry else parse_codes(r.stdout, n)
    return round_ok(codes, cfg["sli"]["expected_codes"]), codes


# ---------------------------------------------------------------- data counts (recorded, never restored)

MONGO_COUNT_JS = ("var o={};db.adminCommand({listDatabases:1}).databases.forEach(function(d){"
                  "if(['admin','local','config'].indexOf(d.name)<0){var x=db.getSiblingDB(d.name);"
                  "x.getCollectionNames().forEach(function(c){o[d.name+'.'+c]=x.getCollection(c).countDocuments({})})}});"
                  "print(JSON.stringify(o))")


def data_counts(cfg: dict, dry: bool = False) -> dict:
    """Documents per collection in every MongoDB of the namespace. For the record only."""
    if dry:
        return {}
    out = {}
    for name in sorted(n for n in cfg["reset"]["mongodbs"]):
        r = kubectl(["exec", "-n", cfg["namespace"], f"deploy/{name}", "--", "mongo", "--quiet", "--eval",
                     MONGO_COUNT_JS], check=False, timeout=30)
        try:
            out[name] = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-200:]}
        except (json.JSONDecodeError, IndexError):
            out[name] = {"error": (r.stdout + r.stderr)[-200:]}
    return out


# ---------------------------------------------------------------- golden copy, check, reset

def capture(cfg: dict, dry: bool = False) -> dict:
    """The session's golden copy: every Deployment (as `kubectl replace` takes it) and every Service selector,
    taken once at the start of the session, after setup. Spec hashes are compared with the reference."""
    gd = golden_dir(cfg)
    if (gd / "golden.json").exists():
        raise SystemExit(f"{gd/'golden.json'} exists; the golden copy is taken once per session")
    gd.mkdir(parents=True, exist_ok=True)
    deps = {} if dry else deployments(cfg)
    out = {"captured_wall": time.time(), "namespace": cfg["namespace"], "deployments": {}}
    for n, d in deps.items():
        (gd / f"deploy_{n}.json").write_text(json.dumps(clean_for_replace(d), indent=1, sort_keys=True))
        out["deployments"][n] = {"spec_hash": spec_hash(d), "file": f"deploy_{n}.json"}
    out["services"] = {} if dry else services(cfg)
    out["fingerprints"] = {}            # no database restore in Study 2 (see the module text)
    out["data_counts"] = data_counts(cfg, dry)
    if not dry:
        (gd / "golden.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    return out


def check(cfg: dict, golden: dict, dry: bool = False) -> dict:
    """Read-only comparison with the golden copy. db_diff is always empty (no data restore)."""
    deps = {} if dry else deployments(cfg)
    dh = {n: spec_hash(d) for n, d in deps.items()}
    gh = {n: v["spec_hash"] for n, v in golden["deployments"].items()}
    sv = {} if dry else services(cfg)
    return {"db_diff": [], "deploy_diff": compare(gh, dh), "service_diff": compare(golden["services"], sv),
            "fingerprints": {}, "data_counts": data_counts(cfg, dry)}


def all_ready(cfg: dict, timeout_s: int = 300, dry: bool = False) -> tuple[bool, list]:
    """Every Deployment has all its replicas ready and up to date, and no pod is terminating."""
    if dry:
        return True, []
    end, bad = time.time() + timeout_s, ["?"]
    while time.time() < end:
        r = kubectl(["get", "deployments,pods", "-n", cfg["namespace"], "-o", "json"], check=False, timeout=30)
        if r.returncode == 0:
            bad = []
            for it in json.loads(r.stdout)["items"]:
                md, sp, st = it["metadata"], it.get("spec") or {}, it.get("status") or {}
                if it["kind"] == "Deployment":
                    want = sp.get("replicas", 1)
                    if (st.get("readyReplicas") or 0) != want or (st.get("updatedReplicas") or 0) != want \
                            or (st.get("replicas") or 0) != want:
                        bad.append(f"deployment/{md['name']}")
                elif it["kind"] == "Pod" and md.get("deletionTimestamp"):
                    bad.append(f"pod/{md['name']} terminating")
            if not bad:
                return True, []
        time.sleep(3)
    return False, bad


def sli_healthy(cfg: dict, rounds: int = 3, timeout_s: int = 180, dry: bool = False) -> tuple[bool, list]:
    """`rounds` probe rounds in a row all ok, within timeout_s."""
    if dry:
        return True, []
    end, run, last = time.time() + timeout_s, 0, []
    while time.time() < end:
        ok, codes = probe_round(cfg, False)
        last = codes
        run = run + 1 if ok else 0
        if run >= rounds:
            return True, codes
        time.sleep(cfg["sli"]["probe_interval_s"])
    return False, last


def reset(cfg: dict, dry: bool = False) -> dict:
    """Verified reset. rec['ok'] is False if any step failed."""
    ns, gd = cfg["namespace"], golden_dir(cfg)
    golden = {"deployments": {}, "services": {}} if dry and not (gd / "golden.json").exists() else \
        json.loads((gd / "golden.json").read_text())
    rec = {"steps": [], "ok": False}
    t0 = time.time()

    def step(label, ok=True, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - t0, 2), "ok": ok, **kw})
        return ok

    # 1. no fault object may remain
    r = kubectl(["delete", CHAOS_KINDS, "--all", "-n", ns, "--ignore-not-found", "--wait=true"], check=False,
                dry=dry, timeout=120)
    step("chaos_objects_removed", r.returncode == 0, stdout=r.stdout.strip()[-300:], stderr=r.stderr.strip()[-300:])
    for obj in cfg["reset"].get("extra_objects", []):
        kubectl(["delete", *obj, "-n", ns, "--ignore-not-found"], check=False, dry=dry)
    # 2. deployments and service selectors back to the golden copy
    before = check(cfg, golden, dry)
    for n in before["deploy_diff"]:
        if n not in golden["deployments"]:
            step("unknown_deployment", False, name=n)     # never deleted silently
            return rec
        r = kubectl(["replace", "-f", str(gd / golden["deployments"][n]["file"])], check=False, dry=dry)
        step("replace", r.returncode == 0, name=n, stderr=r.stderr.strip()[-300:])
    for n in before["service_diff"]:
        sel = golden["services"].get(n)
        if sel is None:
            continue
        patch = json.dumps([{"op": "replace", "path": "/spec/selector", "value": sel}])
        r = kubectl(["patch", "service", n, "-n", ns, "--type=json", "-p", patch], check=False, dry=dry)
        step("service_selector", r.returncode == 0, name=n)
    for n in before["deploy_diff"]:
        step("rollout", rollout_ok(cfg, n, dry=dry), name=n)
    after = check(cfg, golden, dry) if not dry else {"deploy_diff": [], "service_diff": [], "data_counts": {}}
    if not step("objects_match_golden", not after["deploy_diff"] and not after["service_diff"],
                deploy_diff=after["deploy_diff"], service_diff=after["service_diff"]):
        return rec
    # 3. every deployment ready, nothing terminating
    ok, bad = all_ready(cfg, dry=dry)
    if not step("all_ready", ok, not_ready=bad):
        return rec
    # 4. the service works end to end
    ok, codes = sli_healthy(cfg, dry=dry)
    if not step("sli_up_3_rounds", ok, codes=codes):
        return rec
    rec["data_counts"] = after.get("data_counts")
    rec["ok"] = all(s["ok"] for s in rec["steps"])
    rec["duration_s"] = round(time.time() - t0, 2)
    return rec


# ---------------------------------------------------------------- wiring

def install() -> None:
    """Point the unchanged Study 1 episode runner at this application layer."""
    import sys
    p2_episode.p2_reset = sys.modules[__name__]
    p2_episode.p2_probe = sys.modules[__name__]


def reference_hashes(golden: dict) -> dict:
    return {n: v["spec_hash"] for n, v in sorted(golden["deployments"].items())}


def compare_reference(golden: dict, ref_path: Path) -> list:
    """Deployments whose spec differs from the reference taken in the pilot (missing counts as different)."""
    ref = json.loads(Path(ref_path).read_text())
    return compare(ref, reference_hashes(golden))
