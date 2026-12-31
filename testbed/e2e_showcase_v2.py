"""ORION end-to-end showcase, variant 2: fresh evidence only (new file, 31 Dec 2026).

    python testbed/e2e_showcase_v2.py --protocol protocol_e2e.yaml [--dry-run]

Runs testbed/e2e_showcase.py unchanged, on the same five incidents (same seed, faults and durations as run
52826563045), with one change installed first: orion_pilot.e2e_fresh, which keeps only log lines and Kubernetes
events written after the incident began. Output goes to $OUT/e2e_showcase (set OUT to a folder of its own) plus
VARIANT.txt. A showcase, not data.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))
from orion_pilot import e2e_fresh  # noqa: E402
import e2e_showcase  # noqa: E402

if __name__ == "__main__":
    e2e_fresh.install()
    out = Path(os.environ.get("OUT", "out")) / "e2e_showcase"
    out.mkdir(parents=True, exist_ok=True)
    (out / "VARIANT.txt").write_text("variant 2: orion_pilot.e2e_fresh installed (log lines and events written after "
                                     f"the incident began, margin {e2e_fresh.MARGIN_S} s); everything else as e2e_showcase.py\n")
    raise SystemExit(e2e_showcase.main())
