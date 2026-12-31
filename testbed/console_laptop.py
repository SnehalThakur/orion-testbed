"""ORION console, live run on a laptop (new file, 1 Jan 2027). Used by testbed/laptop_demo.sh run.

    ORION_DEMO_CLUSTER=orion-demo python testbed/console_laptop.py --protocol protocol_e2e.yaml --ollama URL

The same as testbed/console_live.py (e2e_showcase.py unchanged, with orion_pilot.e2e_fresh and
orion_console.live_hooks installed), with one difference: the protocol's cluster check (live_preflight:
kube_context kind-orion-p0, node orion-p0-control-plane) is pointed at the laptop's cluster, whose name is
ORION_DEMO_CLUSTER, because a stopped cluster named orion-p0 from earlier work is kept on this laptop.

The protocol file is not changed or copied. Its SHA-256 still seeds the incident plan, so the five incidents
(faults, order, durations) are the showcase's. Only the in-memory copy of live_preflight differs. A showcase, not data.
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))
from orion_pilot import e2e_fresh  # noqa: E402
from orion_console import live_hooks  # noqa: E402
import e2e_showcase  # noqa: E402

CLUSTER = os.environ.get("ORION_DEMO_CLUSTER", "orion-demo")


def _install_cluster(name: str) -> None:
    original = e2e_showcase.E.load_protocol

    def load_protocol(path):
        cfg, sha = original(path)                 # sha of the unchanged file: same incident plan
        cfg = copy.deepcopy(cfg)
        cfg["live_preflight"] = {"kube_context": f"kind-{name}", "expected_nodes": [f"{name}-control-plane"]}
        return cfg, sha

    e2e_showcase.E.load_protocol = load_protocol


if __name__ == "__main__":
    out = Path(os.environ.get("OUT", "out"))
    e2e_fresh.install()
    live_hooks.install(out / "console" / "orion_events.jsonl")
    _install_cluster(CLUSTER)
    (out / "e2e_showcase").mkdir(parents=True, exist_ok=True)
    (out / "e2e_showcase" / "VARIANT.txt").write_text(
        f"laptop: variant 2 (orion_pilot.e2e_fresh, margin {e2e_fresh.MARGIN_S} s) with the ORION console "
        f"(orion_console.live_hooks); cluster kind-{CLUSTER} instead of kind-orion-p0 (in memory only; protocol file "
        "unchanged, so the same incident plan); everything else as e2e_showcase.py\n")
    raise SystemExit(e2e_showcase.main())
