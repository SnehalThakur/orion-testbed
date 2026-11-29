"""Episode runner for pilot P0. Drives kubectl; writes one JSON file per episode.

UNVERIFIED IMPLEMENTATION: written without access to a Kubernetes cluster.
The pure-Python parts (assignment, outcome, statistics) are unit-tested; the
kubectl interaction has not been run. Do a dry run (--dry-run) and one manual
episode per class before starting the campaign.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


def kubectl(args, stdin: str | None = None, check: bool = True, dry: bool = False,
            timeout: float | None = None) -> subprocess.CompletedProcess:
    ctx = os.environ.get("ORION_KUBE_CONTEXT")  # E4 draft-2: pin the cluster; unset = previous behaviour
    cmd = ["kubectl", *(["--context", ctx] if ctx else []), *args]
    if dry:
        print("[dry-run]", " ".join(cmd), file=sys.stderr)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    try:
        return subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=check, timeout=timeout)
    except subprocess.TimeoutExpired:
        # a hung exec is recorded as a failed round, never waited out (P1 amendment)
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def make_assignment(classes: list[str], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    episodes = []
    for c in classes:
        arms = ["action"] * n + ["no_action"] * n
        rng.shuffle(arms)
        episodes += [{"fault_class": c, "arm": a, "rep": i} for i, a in enumerate(arms)]
    rng.shuffle(episodes)
    for k, e in enumerate(episodes):
        e["episode_id"] = f"ep{k:04d}"
    return episodes


def probe_script(cfg: dict) -> str:
    """One shell command inside the probe pod, so a round costs one kubectl exec, not one per target.

    A target is a URL string, or {"url": ..., "auth": true} for a request that sends the
    bearer token stored in the probe pod by obtain_token() (P1 transaction SLI)."""
    t = int(cfg["sli"]["request_timeout_s"])
    tok = cfg["sli"].get("token", {}).get("file", "/tmp/orion_token")
    parts = []
    for tg in cfg["sli"]["targets"]:
        url, auth = (tg, False) if isinstance(tg, str) else (tg["url"], bool(tg.get("auth")))
        hdr = f'-H "Authorization: Bearer $(cat {tok} 2>/dev/null)" ' if auth else ""
        parts.append(f"curl -s -o /dev/null -m {t} {hdr}-w '%{{http_code}}' {url}; echo")
    return "; ".join(parts)


def token_script(cfg: dict) -> str:
    tk = cfg["sli"]["token"]
    f = tk.get("file", "/tmp/orion_token")
    return (f'rm -f {f}; curl -s -m 15 -o /tmp/orion_login.json -w "%{{http_code}} %{{time_total}}" "{tk["login_url"]}"; '
            f"echo; sed -E 's/.*\"token\": ?\"([^\"]+)\".*/\\1/' /tmp/orion_login.json > {f}; "
            f'wc -c < {f}')


def obtain_token(cfg: dict, dry: bool) -> dict:
    """Log in once per episode (tokens last 3600 s; an episode lasts about 12 min)."""
    if dry or "token" not in cfg["sli"]:
        return {"code": "200", "latency_s": 0.0, "token_bytes": 999, "skipped": True}
    r = kubectl(["exec", "-n", cfg["namespace"], cfg["probe_pod"], "--", "sh", "-c", token_script(cfg)],
                check=False)
    lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    code, lat = (lines[0].split() + ["", ""])[:2] if lines else ("", "")
    nbytes = int(lines[1]) if len(lines) > 1 and lines[1].isdigit() else 0
    return {"code": code, "latency_s": float(lat) if lat else None, "token_bytes": nbytes,
            "stderr": r.stderr.strip()[-300:]}


def parse_codes(stdout: str, n_targets: int) -> list:
    codes = [line.strip() for line in stdout.splitlines() if line.strip()]
    # a missing line (exec failed, pod gone) counts as a failed target, never as ok
    return (codes + ["exec-failed"] * n_targets)[:n_targets]


def probe_round(cfg: dict, dry: bool) -> tuple[bool, list]:
    n = len(cfg["sli"]["targets"])
    r = kubectl(["exec", "-n", cfg["namespace"], cfg["probe_pod"], "--", "sh", "-c", probe_script(cfg)],
                check=False, dry=dry, timeout=cfg["sli"].get("round_timeout_s"))
    if not dry and r.returncode == 124 and r.stderr == "timeout":
        return False, ["exec-timeout"] * n
    codes = ["200"] * n if dry else parse_codes(r.stdout, n)
    ok = all(c.isdigit() and int(c) in cfg["sli"]["expected_codes"] for c in codes)
    return ok, codes


def _chaos_status(fc: dict, ns: str):
    m = yaml.safe_load(fc["chaos_manifest"])
    r = kubectl(["get", m["kind"].lower(), m["metadata"]["name"], "-n", ns, "-o", "json"], check=False)
    if r.returncode != 0:
        return {"error": r.stderr.strip()[-500:]}
    return json.loads(r.stdout).get("status", {})


def _target_pods(fc: dict, ns: str) -> str:
    m = yaml.safe_load(fc["chaos_manifest"])
    sel = ",".join(f"{k}={v}" for k, v in m["spec"]["selector"]["labelSelectors"].items())
    r = kubectl(["get", "pods", "-n", ns, "-l", sel, "-o",
                 "custom-columns=NAME:.metadata.name,READY:.status.containerStatuses[0].ready,"
                 "RESTARTS:.status.containerStatuses[0].restartCount,IMAGE:.spec.containers[0].image"],
                check=False)
    return r.stdout


def missing_node_images(cfg: dict, dry: bool) -> list:
    need = cfg.get("preflight", {}).get("required_node_images", [])
    if dry or not need:
        return []
    r = kubectl(["get", "nodes", "-o", "json"], check=False)
    have = set()
    for node in json.loads(r.stdout or "{}").get("items", []):
        for img in node.get("status", {}).get("images", []):
            have.update(img.get("names", []))
    return [i for i in need if i not in have and ("docker.io/" + i) not in have]


def wait_ready(cfg: dict, dry: bool, timeout_s: int = 300) -> bool:
    r = kubectl(["wait", "--for=condition=Available", "deployment", "--all", "-n", cfg["namespace"],
                 f"--timeout={timeout_s}s"], check=False, dry=dry)
    ok = r.returncode == 0
    if cfg.get("preflight", {}).get("wait_statefulsets"):
        r2 = kubectl(["wait", "--for=jsonpath={.status.readyReplicas}=1", "statefulset", "--all",
                      "-n", cfg["namespace"], f"--timeout={timeout_s}s"], check=False, dry=dry)
        ok = ok and r2.returncode == 0
    return ok


def run_episode(cfg: dict, ep: dict, out_dir: Path, dry: bool) -> dict:
    fc = cfg["fault_classes"][ep["fault_class"]]
    tm = cfg["timing"]
    rec = {**ep, "protocol_version": cfg["protocol_version"], "events": [], "samples": []}

    def event(name, **kw):
        rec["events"].append({"wall": time.time(), "event": name, **kw})

    # 1. preflight: deployments available and SLI ok for baseline_s
    if not wait_ready(cfg, dry):
        event("preflight_failed", reason="deployments not available")
        rec["valid"] = False
        return rec
    missing = missing_node_images(cfg, dry)
    if missing:
        event("preflight_failed", reason="required node images missing", images=missing)
        rec["valid"] = False
        return rec
    if "token" in cfg["sli"]:
        tok = obtain_token(cfg, dry)
        event("token", **tok)
        if tok["code"] != "200" or tok["token_bytes"] < 10:
            event("preflight_failed", reason="could not obtain SLI token")
            rec["valid"] = False
            return rec
    # SLI must hold for baseline_s; failure runs shorter than debounce_k are probe noise.
    k = tm.get("debounce_k") or 1
    deadline = time.time() + 300
    clean_since, bad_run = time.time(), 0
    while time.time() - clean_since < tm["baseline_s"]:
        if time.time() > deadline:
            event("preflight_failed", reason="no clean baseline within 300 s")
            rec["valid"] = False
            return rec
        ok, codes = probe_round(cfg, dry)
        bad_run = 0 if ok else bad_run + 1
        if bad_run >= k:
            clean_since, bad_run = time.time(), 0
            event("preflight_reset", codes=codes)
        if dry:
            break
        time.sleep(cfg["sli"]["probe_interval_s"])

    # 2. inject
    t0 = time.time()
    if "chaos_manifest" in fc:
        r = kubectl(["apply", "-f", "-"], stdin=fc["chaos_manifest"], check=False, dry=dry)
    else:
        r = kubectl(fc["inject"], check=False, dry=dry)
    event("inject", rc=r.returncode, stderr=r.stderr[-500:])

    # 3. observe; act at t_action in the action arm only
    acted = False
    # fault-state snapshots (observation only; never used in the outcome)
    status_at = [10.0, tm["t_action_s"] - 5, tm["t_max_s"] - 5] if "chaos_manifest" in fc else []
    while True:
        t = time.time() - t0
        if t >= tm["t_max_s"]:
            break
        if status_at and t >= status_at[0] and not dry:
            status_at.pop(0)
            event("fault_state", t=t, chaos_status=_chaos_status(fc, cfg["namespace"]),
                  target_pods=_target_pods(fc, cfg["namespace"]))
        if not acted and t >= tm["t_action_s"]:
            acted = True
            if ep["arm"] == "action":
                ra = kubectl(fc["action"], check=False, dry=dry)
                event("action", t=t, rc=ra.returncode, stdout=ra.stdout[-500:], stderr=ra.stderr[-500:])
            else:
                event("no_action", t=t)
        ok, codes = probe_round(cfg, dry)
        rec["samples"].append([round(time.time() - t0, 2), ok, codes])
        if dry:
            break
        time.sleep(cfg["sli"]["probe_interval_s"])

    # 4. cleanup and reset (both arms identical)
    if fc.get("cleanup"):
        kubectl(fc["cleanup"], check=False, dry=dry)
    for step in fc.get("reset", []):
        kubectl(step, check=False, dry=dry)
    event("cleanup")
    rec["post_reset_ready"] = wait_ready(cfg, dry)
    rec["valid"] = True
    time.sleep(tm["cooldown_s"] if not dry else 0)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="protocol.yaml")
    ap.add_argument("--out", default=None, help="default: runs_<protocol_version>")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", help="run only this episode_id")
    a = ap.parse_args(argv)

    raw = Path(a.protocol).read_bytes()
    cfg = yaml.safe_load(raw)
    out = Path(a.out or f"runs_{cfg['protocol_version']}")
    out.mkdir(parents=True, exist_ok=True)
    proto_sha = hashlib.sha256(raw).hexdigest()

    print(f"protocol {cfg['protocol_version']} sha256={proto_sha}", file=sys.stderr)
    fresh = {"protocol_sha256": proto_sha,
             "episodes": make_assignment(list(cfg["fault_classes"]), cfg["design"]["episodes_per_arm_per_class"],
                                         cfg["design"]["seed"])}
    plan_path = out / "assignment.json"
    if a.dry_run:
        plan = fresh  # a dry run never writes or checks the stored assignment
    elif plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if plan["protocol_sha256"] != proto_sha:
            print(f"protocol.yaml changed since the assignment was made "
                  f"(stored {plan['protocol_sha256'][:12]}, now {proto_sha[:12]}): log an amendment first",
                  file=sys.stderr)
            return 2
    else:
        plan = fresh
        plan_path.write_text(json.dumps(plan, indent=2))

    for ep in plan["episodes"]:
        if a.only and ep["episode_id"] != a.only:
            continue
        f = out / f"{ep['episode_id']}.json"
        if f.exists():
            continue  # resumable; never overwrite a recorded episode
        rec = run_episode(cfg, ep, out, a.dry_run)
        rec["protocol_sha256"] = proto_sha
        if not a.dry_run:
            # an invalid attempt is kept under its own name, so a re-run retries the episode
            (f if rec["valid"] else out / f"{ep['episode_id']}.invalid.{int(time.time())}.json").write_text(json.dumps(rec))
        print(ep["episode_id"], ep["fault_class"], ep["arm"], "valid" if rec["valid"] else "INVALID", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
