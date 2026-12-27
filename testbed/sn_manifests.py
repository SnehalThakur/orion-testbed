"""Study 2: the recorded deviations of DeathStarBench Social Network from its Helm chart, applied to the
rendered manifests before the first apply (one rollout only). DRAFT, 27 Dec 2026.

    python testbed/sn_manifests.py rendered.yaml patched.yaml [--images image_pins.txt]

Deviations (each printed, with the object it touched):
  D1  jaeger and media-frontend are not deployed. Tracing is off (helm value global.jaeger.disabled=true),
      as ENABLE_TRACING=false in Bank of Anthos; media-frontend serves media uploads, which no probe or load
      request uses. Both also fetch code from the internet at start (media-frontend's init container).
  D2  nginx-thrift: the init container that clones a third-party fork of DeathStarBench at its current head
      on every start is removed. The same five folders come from the pinned DeathStarBench checkout, mounted
      read-only into the kind node at /dsb (hostPath). A restart then fetches nothing from the network.
  D3  every container gets a TCP readiness probe on its port (period 5 s), as Bank of Anthos has readiness
      probes. Without one, a pod whose container is down still reads Ready.
  D4  MongoDB keeps /data/db and Redis keeps /data in an emptyDir volume, so that a container restart inside
      the pod (as a pod-failure fault causes) keeps the data, as Bank of Anthos' databases do.
  D5  resources: requests 50m CPU / 64Mi, limits 500m CPU / 256Mi (MongoDB 512Mi), so that the 25 pods fit
      on one 4-vCPU node (the chart's default is 100m / 128Mi for every container).
  D6  images: every image reference is replaced by the pinned reference in --images (tag@digest), if given.
Nothing else is changed. Objects are written in their rendered order.
"""
from __future__ import annotations

import argparse
import copy
import sys

import yaml

DROP = {"jaeger", "media-frontend"}
NGINX = "nginx-thrift"
HOSTPATHS = {"lua-scripts": "/dsb/nginx-web-server/lua-scripts",
             "lua-thrift": "/dsb/docker/openresty-thrift/lua-thrift",
             "pages": "/dsb/nginx-web-server/pages",
             "gen-lua": "/dsb/gen-lua",
             "keys": "/dsb/keys"}
RES = {"requests": {"cpu": "50m", "memory": "64Mi"}, "limits": {"cpu": "500m", "memory": "256Mi"}}
RES_MONGO = {"requests": {"cpu": "50m", "memory": "64Mi"}, "limits": {"cpu": "500m", "memory": "512Mi"}}
READY = {"periodSeconds": 5, "timeoutSeconds": 1, "failureThreshold": 3, "successThreshold": 1,
         "initialDelaySeconds": 5}


def load_pins(path: str | None) -> dict:
    """Lines 'repo:tag repo:tag@sha256:...' (rendered reference, pinned reference)."""
    if not path:
        return {}
    pins = {}
    for line in open(path, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if line:
            a, b = line.split()
            if "@sha256:" not in b:
                raise SystemExit(f"pin without a digest: {b}")
            pins[a] = b
    return pins


def name_of(o: dict) -> str:
    return (o.get("metadata") or {}).get("name", "")


def patch(objs: list, pins: dict) -> tuple[list, list]:
    out, log = [], []
    for o in objs:
        if not o:
            continue
        kind, name = o.get("kind"), name_of(o)
        if name in DROP:
            log.append(f"D1 dropped {kind}/{name}")
            continue
        if kind == "Job" or ((o.get("metadata") or {}).get("annotations") or {}).get("helm.sh/hook"):
            raise SystemExit(f"unexpected hook or job in the rendered chart: {kind}/{name}")
        if kind != "Deployment":
            out.append(o)
            continue
        o = copy.deepcopy(o)
        spec = o["spec"]["template"]["spec"]
        if name == NGINX:
            if spec.pop("initContainers", None) is not None:
                log.append(f"D2 {name}: init container removed")
            for v in spec.get("volumes", []):
                if v["name"] in HOSTPATHS:
                    v.pop("emptyDir", None)
                    v["hostPath"] = {"path": HOSTPATHS[v["name"]], "type": "Directory"}
                    log.append(f"D2 {name}: volume {v['name']} -> hostPath {HOSTPATHS[v['name']]}")
            missing = set(HOSTPATHS) - {v["name"] for v in spec.get("volumes", []) if "hostPath" in v}
            if missing:
                raise SystemExit(f"{name}: volumes not found in the rendered chart: {sorted(missing)}")
        for c in spec["containers"]:
            port = (c.get("ports") or [{}])[0].get("containerPort")
            if port is None:
                raise SystemExit(f"{name}/{c['name']}: no containerPort for the readiness probe")
            c["readinessProbe"] = {"tcpSocket": {"port": int(port)}, **READY}
            log.append(f"D3 {name}/{c['name']}: readiness tcp {port}")
            img = c["image"]
            is_mongo = "/mongo:" in img or img.startswith("mongo:")
            is_redis = "/redis:" in img or img.startswith("redis:")
            if is_mongo or is_redis:
                vol, path = (f"{name}-data", "/data/db" if is_mongo else "/data")
                spec.setdefault("volumes", []).append({"name": vol, "emptyDir": {}})
                c.setdefault("volumeMounts", []).append({"name": vol, "mountPath": path})
                log.append(f"D4 {name}: emptyDir at {path}")
            c["resources"] = copy.deepcopy(RES_MONGO if is_mongo else RES)
            log.append(f"D5 {name}/{c['name']}: resources {c['resources']}")
            if pins:
                if img not in pins:
                    raise SystemExit(f"{name}: no pin for image {img}")
                c["image"] = pins[img]
                log.append(f"D6 {name}/{c['name']}: image {img} -> {pins[img]}")
        out.append(o)
    names = {name_of(o) for o in out if o.get("kind") == "Deployment"}
    if NGINX not in names:
        raise SystemExit("nginx-thrift deployment not found")
    return out, log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rendered")
    ap.add_argument("patched")
    ap.add_argument("--images", default=None)
    a = ap.parse_args()
    objs = list(yaml.safe_load_all(open(a.rendered, encoding="utf-8")))
    out, log = patch(objs, load_pins(a.images))
    with open(a.patched, "w", encoding="utf-8") as f:
        yaml.safe_dump_all(out, f, sort_keys=False)
    print("\n".join(log))
    deps = sorted(name_of(o) for o in out if o.get("kind") == "Deployment")
    print(f"{len(deps)} deployments: {' '.join(deps)}")
    imgs = sorted({c["image"] for o in out if o.get("kind") == "Deployment"
                   for c in o["spec"]["template"]["spec"]["containers"]})
    print("images: " + " ".join(imgs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
