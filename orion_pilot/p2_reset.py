"""Phase 2 verified reset (T3 draft, 22 Nov 2026). Not yet run on the cluster.

Why it is needed (Bank of Anthos db35fea, see the T3 tab of the Phase 2 design doc):
  * both databases use emptyDir, and the ledger demo data is drawn at random at start-up,
    so recreating a database pod never gives the same state twice;
  * the loadgenerator writes to both databases in every episode;
  * balancereader and transactionhistory cache the ledger and stop polling if its latest id
    goes down, so they must be restarted after a ledger restore;
  * the ledger table turns DELETE into a no-op (rule), so the restore uses TRUNCATE.

The SQL part (TRUNCATE + data-only dump in one transaction, fingerprints, identity sequence)
was checked on PostgreSQL 16.15 with the real db35fea init scripts on 22 Nov 2026
(tests/p2_reset_sql_check.sh). The kubectl part is untested.

    python -m orion_pilot.p2_reset --protocol protocol_t3.yaml check     # read-only: compare with golden
    python -m orion_pilot.p2_reset --protocol protocol_t3.yaml capture   # once per protocol version
    python -m orion_pilot.p2_reset --protocol protocol_t3.yaml reset
    add --dry-run to print the commands only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .runner import kubectl, obtain_token

LEDGER = {"pod": "ledger-db-0", "container": "postgres", "user": "admin", "db": "postgresdb"}
ACCOUNTS = {"pod": "accounts-db-0", "container": "accounts-db", "user": "accounts-admin", "db": "accounts-db"}

FINGERPRINTS = {
    "ledger": (LEDGER,
               "SELECT count(*), max(transaction_id), sum(amount), "
               "md5(string_agg(t::text, '|' ORDER BY transaction_id)), "
               "pg_sequence_last_value(pg_get_serial_sequence('transactions','transaction_id')::regclass) "
               "FROM transactions t;"),
    "users": (ACCOUNTS, "SELECT count(*), md5(string_agg(u::text, '|' ORDER BY accountid)) FROM users u;"),
    "contacts": (ACCOUNTS, "SELECT count(*), md5(string_agg(c::text, '|' ORDER BY username, label, account_num)) "
                           "FROM contacts c;"),
}
DUMPS = {
    "ledger": (LEDGER, ["-t", "transactions"], "TRUNCATE transactions RESTART IDENTITY;"),
    "accounts": (ACCOUNTS, ["-t", "users", "-t", "contacts"], "TRUNCATE contacts, users;"),
}
# balance as computed by balancereader (TransactionRepository.findBalance, db35fea)
BALANCE_SQL = ("SELECT (SELECT COALESCE(SUM(amount),0) FROM transactions WHERE to_acct='{a}' AND to_route='{r}') - "
               "(SELECT COALESCE(SUM(amount),0) FROM transactions WHERE from_acct='{a}' AND from_route='{r}');")

# runtime fields that differ between two reads of the same Deployment
_VOLATILE_META = ("resourceVersion", "uid", "creationTimestamp", "generation", "managedFields", "selfLink")
_VOLATILE_ANN = ("deployment.kubernetes.io/revision", "kubectl.kubernetes.io/last-applied-configuration")


# ---------------- pure helpers (unit-tested) ----------------

def spec_hash(deploy: dict, with_replicas: bool = True) -> str:
    """sha256 over the parts a fault or a design point may change: template, strategy, replicas."""
    s = deploy["spec"]
    part = {"template": s.get("template"), "strategy": s.get("strategy")}
    if with_replicas:
        part["replicas"] = s.get("replicas")
    return hashlib.sha256(json.dumps(part, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def clean_for_replace(deploy: dict) -> dict:
    """A live Deployment turned into an object `kubectl replace` accepts (no status, no runtime metadata)."""
    d = json.loads(json.dumps(deploy))
    d.pop("status", None)
    md = d.get("metadata", {})
    for k in _VOLATILE_META:
        md.pop(k, None)
    ann = md.get("annotations") or {}
    for k in _VOLATILE_ANN:
        ann.pop(k, None)
    if not ann:
        md.pop("annotations", None)
    return d


def restore_script(prefix_sql: str, dump: bytes) -> bytes:
    """One transaction: if any statement fails (psql ON_ERROR_STOP), nothing is changed."""
    return b"BEGIN;\n" + prefix_sql.encode() + b"\n" + dump + b"\nCOMMIT;\n"


def compare(golden: dict, now: dict) -> list:
    """Names whose values differ (missing counts as different)."""
    return sorted(k for k in set(golden) | set(now) if golden.get(k) != now.get(k))


# ---------------- kubectl wrappers ----------------

def kubectl_bytes(args: list, stdin: bytes | None = None, timeout: float = 180, dry: bool = False):
    """Binary-safe kubectl. On Windows, text-mode pipes turn \\n into \\r\\n, which would corrupt
    COPY data; dumps and restores therefore never pass through text mode."""
    ctx = os.environ.get("ORION_KUBE_CONTEXT")
    cmd = ["kubectl", *(["--context", ctx] if ctx else []), *args]
    if dry:
        print("[dry-run]", " ".join(cmd), f"(stdin {len(stdin)} bytes)" if stdin else "", file=sys.stderr)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")
    return subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout)


def psql(cfg: dict, target: dict, sql: str, dry: bool = False) -> str:
    r = kubectl(["exec", "-n", cfg["namespace"], target["pod"], "-c", target["container"], "--",
                 "psql", "-X", "-At", "-v", "ON_ERROR_STOP=1", "-U", target["user"], "-d", target["db"], "-c", sql],
                check=False, dry=dry, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"psql on {target['pod']} failed: {r.stderr.strip()[-300:]}")
    return r.stdout.strip()


def fingerprints(cfg: dict, dry: bool = False) -> dict:
    return {name: psql(cfg, t, sql, dry) for name, (t, sql) in FINGERPRINTS.items()}


def deployments(cfg: dict) -> dict:
    r = kubectl(["get", "deployments", "-n", cfg["namespace"], "-o", "json"], check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-300:])
    return {d["metadata"]["name"]: d for d in json.loads(r.stdout)["items"]}


def services(cfg: dict) -> dict:
    r = kubectl(["get", "services", "-n", cfg["namespace"], "-o", "json"], check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-300:])
    return {s["metadata"]["name"]: s["spec"].get("selector") for s in json.loads(r.stdout)["items"]}


def wait_no_pods(cfg: dict, label: str, timeout_s: int = 180, dry: bool = False) -> bool:
    if dry:
        return True
    end = time.time() + timeout_s
    while time.time() < end:
        r = kubectl(["get", "pods", "-n", cfg["namespace"], "-l", label, "-o", "name"], check=False)
        if r.returncode == 0 and not r.stdout.strip():
            return True
        time.sleep(3)
    return False


def rollout_ok(cfg: dict, name: str, timeout_s: int = 300, dry: bool = False) -> bool:
    r = kubectl(["rollout", "status", f"deployment/{name}", "-n", cfg["namespace"], f"--timeout={timeout_s}s"],
                check=False, dry=dry, timeout=timeout_s + 30)
    return r.returncode == 0


def pod_names(cfg: dict, app: str, dry: bool = False) -> list:
    if dry:
        return []
    r = kubectl(["get", "pods", "-n", cfg["namespace"], "-l", f"app={app}", "-o", "name"], check=False)
    return [x.split("/", 1)[-1] for x in r.stdout.split()]


def new_ready_pod(pods_json: dict, old: list) -> bool:
    """A replacement pod (not one of `old`, not terminating) whose Ready condition is True."""
    for p in pods_json.get("items", []):
        if p["metadata"]["name"] in old or p["metadata"].get("deletionTimestamp"):
            continue
        conds = p.get("status", {}).get("conditions", [])
        if any(c.get("type") == "Ready" and c.get("status") == "True" for c in conds):
            return True
    return False


def wait_new_ready(cfg: dict, app: str, old: list, timeout_s: int = 300, dry: bool = False) -> bool:
    """Not `rollout status`: right after a pod delete the Deployment status can still read Available."""
    if dry:
        return True
    end = time.time() + timeout_s
    while time.time() < end:
        r = kubectl(["get", "pods", "-n", cfg["namespace"], "-l", f"app={app}", "-o", "json"], check=False)
        if r.returncode == 0 and new_ready_pod(json.loads(r.stdout), old):
            return True
        time.sleep(3)
    return False


def healthy_code(cfg: dict, app: str, dry: bool = False) -> str:
    """The liveness endpoint, which fails when the ledger polling thread has stopped."""
    if dry:
        return "200"
    sh = f"curl -s -o /dev/null -m 5 -w '%{{http_code}}' http://{app}:8080/healthy"
    r = kubectl(["exec", "-n", cfg["namespace"], cfg["probe_pod"], "--", "sh", "-c", sh], check=False, timeout=30)
    return r.stdout.strip()


def api_balance(cfg: dict, account: str, dry: bool = False) -> str:
    """Balance as served by balancereader, read from inside the probe pod with the SLI token."""
    tok = cfg["sli"]["token"].get("file", "/tmp/orion_token")
    sh = (f'curl -s -m 5 -H "Authorization: Bearer $(cat {tok})" '
          f'http://balancereader:8080/balances/{account}')
    r = kubectl(["exec", "-n", cfg["namespace"], cfg["probe_pod"], "--", "sh", "-c", sh], check=False, dry=dry, timeout=30)
    return r.stdout.strip()


# ---------------- capture / check / reset ----------------

def golden_dir(cfg: dict) -> Path:
    return Path(cfg["reset"]["golden_dir"])


def capture(cfg: dict, dry: bool = False) -> dict:
    rc = cfg["reset"]
    ns, lg = cfg["namespace"], rc["loadgenerator"]
    gd = golden_dir(cfg)
    if (gd / "golden.json").exists():
        raise SystemExit(f"{gd/'golden.json'} exists; a snapshot is taken once per protocol version")
    gd.mkdir(parents=True, exist_ok=True)
    deps = {} if dry else deployments(cfg)
    lg_replicas = 1 if dry else deps[lg]["spec"]["replicas"]
    kubectl(["scale", f"deployment/{lg}", "--replicas=0", "-n", ns], check=False, dry=dry)
    if not wait_no_pods(cfg, f"app={lg}", dry=dry):
        raise SystemExit("loadgenerator pods did not stop")
    out = {"captured_wall": time.time(), "namespace": ns, "loadgenerator_replicas": lg_replicas, "dumps": {}}
    for name, (t, tables, _) in DUMPS.items():
        r = kubectl_bytes(["exec", "-n", ns, t["pod"], "-c", t["container"], "--",
                           "pg_dump", "-U", t["user"], "-d", t["db"], "--data-only", *tables], dry=dry)
        if r.returncode != 0:
            raise SystemExit(f"pg_dump {name} failed: {r.stderr[-300:]!r}")
        f = gd / f"{name}_data.sql"
        if not dry:
            f.write_bytes(r.stdout)
        out["dumps"][name] = {"file": f.name, "sha256": hashlib.sha256(r.stdout).hexdigest(), "bytes": len(r.stdout)}
    out["fingerprints"] = fingerprints(cfg, dry)
    deps = {} if dry else deployments(cfg)
    out["deployments"] = {}
    for n, d in deps.items():
        keep = clean_for_replace(d)
        if not dry:
            (gd / f"deploy_{n}.json").write_text(json.dumps(keep, indent=1, sort_keys=True))
        out["deployments"][n] = {"spec_hash": spec_hash(d, with_replicas=(n != lg)), "file": f"deploy_{n}.json"}
    out["services"] = {} if dry else services(cfg)
    obtain_token(cfg, dry)
    acct, route = rc["check_account"], rc["local_routing"]
    out["balance_sql"] = psql(cfg, LEDGER, BALANCE_SQL.format(a=acct, r=route), dry)
    out["balance_api"] = api_balance(cfg, acct, dry)
    kubectl(["scale", f"deployment/{lg}", f"--replicas={lg_replicas}", "-n", ns], check=False, dry=dry)
    if not dry:
        (gd / "golden.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    return out


def check(cfg: dict, golden: dict, dry: bool = False) -> dict:
    """Read-only comparison with the golden state (databases, deployments, service selectors)."""
    lg = cfg["reset"]["loadgenerator"]
    fp = fingerprints(cfg, dry)
    deps = {} if dry else deployments(cfg)
    dh = {n: spec_hash(d, with_replicas=(n != lg)) for n, d in deps.items()}
    gh = {n: v["spec_hash"] for n, v in golden["deployments"].items()}
    sv = {} if dry else services(cfg)
    return {"db_diff": compare(golden["fingerprints"], fp), "deploy_diff": compare(gh, dh),
            "service_diff": compare(golden["services"], sv), "fingerprints": fp}


def reset(cfg: dict, dry: bool = False) -> dict:
    """The seven reset steps. Returns a record; rec['ok'] is False if any check failed."""
    rc, ns = cfg["reset"], cfg["namespace"]
    gd = golden_dir(cfg)
    if dry and not (gd / "golden.json").exists():   # a dry run only prints commands
        golden = {"deployments": {}, "services": {}, "fingerprints": {}, "loadgenerator_replicas": 1,
                  "dumps": {n: {"file": f"{n}_data.sql", "sha256": ""} for n in DUMPS}}
    else:
        golden = json.loads((gd / "golden.json").read_text())
    lg = rc["loadgenerator"]
    rec = {"steps": [], "ok": False}
    t0 = time.time()

    def step(label, ok=True, **kw):
        rec["steps"].append({"step": label, "t": round(time.time() - t0, 2), "ok": ok, **kw})
        return ok

    # 1. stop writes
    kubectl(["scale", f"deployment/{lg}", "--replicas=0", "-n", ns], check=False, dry=dry)
    if not step("loadgenerator_stopped", wait_no_pods(cfg, f"app={lg}", dry=dry)):
        return rec
    # 2. deployments and services back to golden; extra objects removed
    for obj in rc.get("extra_objects", []):
        kubectl(["delete", *obj, "-n", ns, "--ignore-not-found"], check=False, dry=dry)
    before = check(cfg, golden, dry)
    for n in before["deploy_diff"]:
        if n not in golden["deployments"]:
            step("unknown_deployment", False, name=n)   # never deleted silently; listed for the log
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
        if n != lg:
            step("rollout", rollout_ok(cfg, n, dry=dry), name=n)
    after = check(cfg, golden, dry) if not dry else {"deploy_diff": [], "service_diff": []}
    if not step("objects_match_golden", not after["deploy_diff"] and not after["service_diff"],
                deploy_diff=after["deploy_diff"], service_diff=after["service_diff"]):
        return rec
    # 3. restore both databases, each in one transaction
    for name, (t, _, prefix) in DUMPS.items():
        dump = b"" if dry else (gd / golden["dumps"][name]["file"]).read_bytes()
        if not dry and hashlib.sha256(dump).hexdigest() != golden["dumps"][name]["sha256"]:
            step("dump_sha256", False, name=name)
            return rec
        r = kubectl_bytes(["exec", "-i", "-n", ns, t["pod"], "-c", t["container"], "--",
                           "psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-U", t["user"], "-d", t["db"]],
                          stdin=restore_script(prefix, dump), dry=dry)
        if not step("restore", r.returncode == 0, name=name, stderr=(r.stderr or b"")[-300:].decode(errors="replace")):
            return rec
    # 4. fingerprints
    fp = fingerprints(cfg, dry)
    diff = [] if dry else compare(golden["fingerprints"], fp)
    if not step("fingerprints_match", not diff, diff=diff):
        return rec
    # 5. restart the two ledger readers (pod delete keeps the template, unlike rollout restart)
    old = {app: pod_names(cfg, app, dry) for app in rc["restart_after_restore"]}
    for app in rc["restart_after_restore"]:
        kubectl(["delete", "pod", "-n", ns, "-l", f"app={app}", "--wait=true"], check=False, dry=dry, timeout=180)
    for app in rc["restart_after_restore"]:
        ready = wait_new_ready(cfg, app, old[app], dry=dry)
        code = healthy_code(cfg, app, dry)
        if not step("reader_ready_and_healthy", ready and code == "200", name=app, healthy=code):
            return rec
    # 6. balance through the API equals the golden value and the SQL value
    tok = obtain_token(cfg, dry)
    acct, route = rc["check_account"], rc["local_routing"]
    api = api_balance(cfg, acct, dry)
    sql = psql(cfg, LEDGER, BALANCE_SQL.format(a=acct, r=route), dry)
    ok6 = dry or (tok.get("code") == "200" and api == golden["balance_api"] and sql == golden["balance_sql"])
    if not step("balance_matches", ok6, api=api, sql=sql):
        return rec
    # 7. load back on
    kubectl(["scale", f"deployment/{lg}", f"--replicas={golden['loadgenerator_replicas']}", "-n", ns],
            check=False, dry=dry)
    step("loadgenerator_back", rollout_ok(cfg, lg, dry=dry))
    rec["ok"] = all(s["ok"] for s in rec["steps"])
    rec["duration_s"] = round(time.time() - t0, 2)
    return rec


def pin_context(cfg: dict, dry: bool) -> None:
    """Every kubectl call goes to the protocol's cluster; refuse any other (as E4 draft-2)."""
    lp = cfg["live_preflight"]
    os.environ["ORION_KUBE_CONTEXT"] = lp["kube_context"]
    if dry:
        return
    r = kubectl(["get", "nodes", "-o", "name"], check=False)
    nodes = [x.split("/", 1)[-1] for x in r.stdout.split()]
    if r.returncode != 0 or nodes != lp["expected_nodes"]:
        raise SystemExit(f"cluster check failed for {lp['kube_context']!r}: {nodes} {r.stderr[-200:]!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol_t3.yaml")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("cmd", choices=["capture", "check", "reset"])
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.protocol).read_text())
    pin_context(cfg, a.dry_run)
    if a.cmd == "capture":
        res = capture(cfg, a.dry_run)
    elif a.cmd == "check":
        res = check(cfg, json.loads((golden_dir(cfg) / "golden.json").read_text()), a.dry_run)
    else:
        res = reset(cfg, a.dry_run)
        out = Path(cfg["reset"].get("log_dir", "runs_reset"))
        out.mkdir(parents=True, exist_ok=True)
        if not a.dry_run:
            (out / f"reset_{int(time.time())}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1, default=str)[:4000])
    return 0 if (a.cmd != "reset" or res.get("ok") or a.dry_run) else 1


if __name__ == "__main__":
    raise SystemExit(main())
