"""Read-only cluster snapshot taken before the decision time (Paper 2 plan, section 4). DRAFT, 13 Dec 2026.

The snapshot is what an operator or an agent could have seen just before the decision: the namespace's
workload, pod, service, endpoint and config objects, events, `describe pods` text, and the last log lines of
every container (and of its previous instance after a restart). It is stored RAW. No Chaos Mesh object is
read (only core, apps and discovery kinds), but fault traces can still appear inside pod objects; any
scrubbing for agent input is a separate, later, documented step. Secrets are never read.

The capture runs in a background thread so that probing continues; it starts at timing.snapshot_at_s and
the episode waits for it (up to timing.snapshot_wait_s) before the decision, so the snapshot never shows
the effect of the action.
"""
from __future__ import annotations

import json
import threading
import time

from .runner import kubectl

KINDS = "deployments,statefulsets,replicasets,pods,services,endpointslices,configmaps"
LOG_TAIL = 50


def _run(args: list, timeout: float = 15) -> dict:
    t = time.time()
    r = kubectl(args, check=False, timeout=timeout)
    return {"cmd": args, "rc": r.returncode, "s": round(time.time() - t, 2), "out": r.stdout, "err": r.stderr[-500:]}


def capture(cfg: dict, dry: bool = False) -> dict:
    ns = cfg["namespace"]
    snap: dict = {"t_wall_start": time.time(), "items": {}}
    if dry:
        snap["dry"] = True
        snap["t_wall_end"] = time.time()
        return snap
    it = snap["items"]
    it["objects"] = _run(["get", KINDS, "-n", ns, "-o", "json"])
    it["events"] = _run(["get", "events", "-n", ns, "-o", "json"])
    it["describe_pods"] = _run(["describe", "pods", "-n", ns])
    logs = {}
    try:
        pods = json.loads(it["objects"]["out"]).get("items", [])
    except (json.JSONDecodeError, TypeError):
        pods = []
    for p in pods:
        if p.get("kind") != "Pod":
            continue
        name = p["metadata"]["name"]
        if name == cfg.get("probe_pod"):
            continue
        for cs in p.get("status", {}).get("containerStatuses") or []:
            c = cs["name"]
            logs[f"{name}/{c}"] = _run(["logs", name, "-c", c, "-n", ns, f"--tail={LOG_TAIL}"])
            if (cs.get("restartCount") or 0) > 0:
                logs[f"{name}/{c}/previous"] = _run(["logs", name, "-c", c, "-n", ns, "--previous",
                                                     f"--tail={LOG_TAIL}"])
    it["logs"] = logs
    snap["t_wall_end"] = time.time()
    snap["calls"] = 3 + len(logs)
    snap["failed_calls"] = sorted(k for k, v in it.items() if k != "logs" and v["rc"] != 0) + \
        sorted(k for k, v in logs.items() if v["rc"] != 0)
    return snap


class Background:
    """capture() in a thread; .wait(timeout) returns the snapshot or None if it is not done."""

    def __init__(self, cfg: dict, dry: bool = False):
        self.result: dict | None = None
        self.error: str | None = None
        self._t = threading.Thread(target=self._go, args=(cfg, dry), daemon=True)
        self._t.start()

    def _go(self, cfg, dry):
        try:
            self.result = capture(cfg, dry)
        except Exception as e:  # recorded, never raised into the episode
            self.error = repr(e)

    def wait(self, timeout: float) -> dict | None:
        self._t.join(timeout)
        return None if self._t.is_alive() else (self.result or {"error": self.error})
