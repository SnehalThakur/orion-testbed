"""Write the two recorded laptop deviations into the Bank of Anthos manifests BEFORE the first apply.

Same end state as the laptop's `kubectl set env ... ENABLE_METRICS=false ENABLE_TRACING=false` on six
deployments and `kubectl set resources deployment/userservice --limits=cpu=1000m`: an existing variable
keeps its place and gets the new value; a missing one is appended at the end, as `kubectl set env` does.
Applying the changed manifests once avoids a second rollout of each deployment (G0 run 46295029608).

    python testbed/patch_manifests.py boa-src/kubernetes-manifests
"""
import sys
from pathlib import Path

import yaml

ENV = [("ENABLE_METRICS", "false"), ("ENABLE_TRACING", "false")]
DEPLOYMENTS = {"balancereader", "ledgerwriter", "transactionhistory", "userservice", "contacts", "frontend"}


def patch_doc(d: dict) -> list:
    changes = []
    if not d or d.get("kind") != "Deployment" or d["metadata"]["name"] not in DEPLOYMENTS:
        return changes
    name = d["metadata"]["name"]
    c = d["spec"]["template"]["spec"]["containers"][0]
    env = c.setdefault("env", [])
    for key, val in ENV:
        hit = next((e for e in env if e.get("name") == key), None)
        if hit is None:
            env.append({"name": key, "value": val})
            changes.append(f"{name}: add {key}={val}")
        elif hit.get("value") != val:
            changes.append(f"{name}: {key} {hit.get('value')!r} -> {val}")
            hit.pop("valueFrom", None)
            hit["value"] = val
    if name == "userservice":
        lim = c.setdefault("resources", {}).setdefault("limits", {})
        changes.append(f"userservice: cpu limit {lim.get('cpu')} -> 1000m")
        lim["cpu"] = "1000m"
    return changes


def main(folder: str) -> int:
    seen, log = set(), []
    for f in sorted(Path(folder).glob("*.yaml")):
        docs = list(yaml.safe_load_all(f.read_text()))
        ch = [x for d in docs for x in patch_doc(d)]
        if ch:
            f.write_text(yaml.safe_dump_all(docs, sort_keys=False))
            seen |= {d["metadata"]["name"] for d in docs if d and d.get("kind") == "Deployment"} & DEPLOYMENTS
            log += ch
    print("\n".join(log))
    missing = DEPLOYMENTS - seen
    if missing:
        print("NOT FOUND:", sorted(missing), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
