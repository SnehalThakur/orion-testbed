"""ORION console, live run (new file, 31 Dec 2026). Used by .github/workflows/orion_console_live.yml.

    python testbed/console_live.py --protocol protocol_e2e.yaml [--dry-run]

Runs testbed/e2e_showcase.py unchanged, with the two installs of testbed/e2e_showcase_v2.py and one more:
  * orion_pilot.e2e_fresh     the L2 view keeps only log lines and events written after the incident began
                              (as showcase v2, run 52913465165);
  * orion_console.live_hooks  streams ORION's incident record (probe rounds, loop events, loop fields) to
                              $OUT/console/orion_events.jsonl while the loop runs. It only reads the record.
So the five incidents, their seed, faults and durations, the frozen gate, the model and every decision are those of
the showcase. A showcase, not data: never part of the registered demonstration or of any analysis.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "testbed"))
from orion_pilot import e2e_fresh  # noqa: E402
from orion_console import live_hooks  # noqa: E402
import e2e_showcase  # noqa: E402

if __name__ == "__main__":
    out = Path(os.environ.get("OUT", "out"))
    e2e_fresh.install()
    live_hooks.install(out / "console" / "orion_events.jsonl")
    (out / "e2e_showcase").mkdir(parents=True, exist_ok=True)
    (out / "e2e_showcase" / "VARIANT.txt").write_text(
        "variant 2 (orion_pilot.e2e_fresh, margin "
        f"{e2e_fresh.MARGIN_S} s) with the ORION console (orion_console.live_hooks: reads the incident record "
        "while the loop runs; changes nothing); everything else as e2e_showcase.py\n")
    raise SystemExit(e2e_showcase.main())
