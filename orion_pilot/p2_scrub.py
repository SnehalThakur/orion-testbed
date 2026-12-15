"""Agent input from a raw decision-time snapshot (Paper 2 plan, sections 4 and 19). Pure: no cluster.

The raw snapshot (p2_snapshot.capture) is what kubectl showed before the decision. It also shows how the
fault was injected, which no operator of a real incident would see and which would tell an agent the
fault type. This step removes exactly those traces, and nothing a symptom needs:

  1. events about Chaos Mesh objects, or reported by a Chaos Mesh component, or mentioning "chaos";
  2. kubelet events about the pause image that Chaos Mesh swaps in (Pulling / Pulled), and the
     "definition changed, will be restarted" events that the swap causes;
  3. events older than the injection minus `lookback_s` (left over from earlier episodes);
  4. pod annotations whose key mentions chaos-mesh, and every managedFields block;
  5. the pause image in pod specs and container statuses, replaced by the image in the owning
     workload's template; every container status loses its imageID;
  6. the `describe pods` text, which repeats objects and events and cannot be cleaned field by field.

Pod phases, Ready conditions, restart counts, container states, services, endpoint slices, config maps
and container logs are kept as captured. Every removal is counted in the output's "removed" block.
"""
from __future__ import annotations

import json
import re

CHAOS = re.compile(r"chaos", re.I)
PAUSE = re.compile(r"(?:^|/)pause(?::|@|$)")
PAUSE_REF = re.compile(r'"?[\w.\-/]*/pause:[\w.\-]+"?')
TEMPLATE_KINDS = ("Deployment", "StatefulSet", "ReplicaSet")


def _ts(e: dict) -> float | None:
    from datetime import datetime, timezone
    for v in (e.get("lastTimestamp"), e.get("eventTime"), e.get("firstTimestamp"),
              (e.get("metadata") or {}).get("creationTimestamp")):
        if v:
            try:
                return datetime.strptime(v[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                continue
    return None


def _templates(items: list) -> dict:
    """(kind, name) -> {container name: image} from workload templates."""
    out = {}
    for it in items:
        if it.get("kind") in TEMPLATE_KINDS:
            spec = ((it.get("spec") or {}).get("template") or {}).get("spec") or {}
            out[(it["kind"], it["metadata"]["name"])] = {
                c["name"]: c.get("image") for c in (spec.get("containers") or []) + (spec.get("initContainers") or [])}
    return out


def _owner_images(pod: dict, tmpl: dict) -> dict:
    for o in pod["metadata"].get("ownerReferences") or []:
        imgs = tmpl.get((o.get("kind"), o.get("name")))
        if imgs:
            return imgs
    return {}


def scrub(snapshot: dict, t0_wall: float, lookback_s: float = 60.0) -> dict:
    items = snapshot["items"]
    removed = {"events_injector": 0, "events_pause_or_redefined": 0, "events_old": 0, "events_no_time": 0,
               "annotations": 0, "managed_fields": 0, "pause_images": 0, "image_ids": 0, "describe_pods": 0}
    objs = json.loads(items["objects"]["out"])["items"]
    tmpl = _templates(objs)
    pod_images = {}
    for it in objs:
        md = it.get("metadata") or {}
        if md.pop("managedFields", None) is not None:
            removed["managed_fields"] += 1
        ann = md.get("annotations") or {}
        for k in [k for k in ann if CHAOS.search(k)]:
            del ann[k]
            removed["annotations"] += 1
        if it.get("kind") != "Pod":
            continue
        good = _owner_images(it, tmpl)
        pod_images[md["name"]] = good
        spec = it.get("spec") or {}
        for c in (spec.get("containers") or []) + (spec.get("initContainers") or []):
            if PAUSE.search(c.get("image") or "") and good.get(c["name"]):
                c["image"] = good[c["name"]]
                removed["pause_images"] += 1
        st = it.get("status") or {}
        for cs in (st.get("containerStatuses") or []) + (st.get("initContainerStatuses") or []):
            if PAUSE.search(cs.get("image") or "") and good.get(cs["name"]):
                cs["image"] = good[cs["name"]]
                removed["pause_images"] += 1
            if cs.pop("imageID", None) is not None:
                removed["image_ids"] += 1
    events = []
    for e in json.loads(items["events"]["out"])["items"]:
        io = e.get("involvedObject") or {}
        src = " ".join(str(x) for x in ((e.get("source") or {}).get("component"), e.get("reportingComponent"),
                                        e.get("reportingController"), io.get("apiVersion"), io.get("kind")))
        msg = e.get("message") or ""
        if CHAOS.search(src) or CHAOS.search(msg):
            removed["events_injector"] += 1
            continue
        if PAUSE_REF.search(msg) or "definition changed" in msg:
            removed["events_pause_or_redefined"] += 1
            continue
        ts = _ts(e)
        if ts is None:
            removed["events_no_time"] += 1
            continue
        if ts < t0_wall - lookback_s:
            removed["events_old"] += 1
            continue
        e.get("metadata", {}).pop("managedFields", None)
        events.append(e)
    if "describe_pods" in items:
        removed["describe_pods"] = 1
    logs = {k: v.get("out", "") for k, v in (items.get("logs") or {}).items()}
    return {"objects": objs, "events": events, "logs": logs, "removed": removed,
            "lookback_s": lookback_s}


LEAK_PATTERNS = (re.compile(r"chaos", re.I), re.compile(r"/pause[:@]"), re.compile(r"definition changed"),
                 re.compile(r"t3b-"))


def symptom_of(objects: list) -> str:
    """The symptom a policy may use: the app labels of pods whose Ready condition is not True."""
    bad = set()
    for it in objects:
        if it.get("kind") != "Pod":
            continue
        conds = {c["type"]: c["status"] for c in (it.get("status") or {}).get("conditions", [])}
        if conds.get("Ready") != "True":
            bad.add((it["metadata"].get("labels") or {}).get("app", it["metadata"]["name"]))
    return "not_ready:" + ",".join(sorted(bad)) if bad else "all_ready"


def leaks(scrubbed: dict) -> list:
    """Leak patterns still present in what an agent is shown (objects, events, logs). Must be empty."""
    s = json.dumps({k: scrubbed[k] for k in ("objects", "events", "logs")})
    return [p.pattern for p in LEAK_PATTERNS if p.search(s)]
