"""Symptom read from the decision-time snapshot: the set of pods (by app label) whose Ready
condition is not True. Uses only the objects listing, which survives the snapshot scrub.
Prints, for the T4b pilot, how each cell and arm maps to a symptom."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion_pilot.p2_scrub import symptom_of  # noqa: E402


def symptom(objects_json: str) -> str:
    return symptom_of(json.loads(objects_json)["items"])


def table(folder: Path) -> Counter:
    sums = dict(reversed(l.split()) for l in (folder / "SHA256SUMS.txt").read_text().splitlines() if l.strip())
    out = Counter()
    for name, digest in sorted(sums.items()):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"checksum mismatch: {name}")
        z = zipfile.ZipFile(io.BytesIO(raw))
        for n in z.namelist():
            base = n.rsplit("/", 1)[-1]
            if base.startswith("s") and "-" in base and base.endswith(".json") and not base.startswith("session"):
                r = json.loads(z.read(n))
                out[(r["cell"].split("@")[0], r["role"], r["arm"], symptom(r["snapshot"]["items"]["objects"]["out"]))] += 1
    return out


if __name__ == "__main__":
    for k, v in sorted(table(Path(sys.argv[1] if len(sys.argv) > 1 else "runs_t4b")).items()):
        print(*k, v)
