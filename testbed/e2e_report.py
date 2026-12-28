"""Descriptive report of the end-to-end demonstration (no test, no comparison claim). DRAFT, 28 Dec 2026.

    python testbed/e2e_report.py runs_e2e        -> runs_e2e/report/e2e_report.txt and e2e_report.json

Reads every incident record from the archives listed in runs_e2e/SHA256SUMS.txt (each checked). Reports, per
fault type and overall: incidents, valid; alert time; proposal time and validity; proposed action equal to the
injected type's runbook action; guard outcome; gate wait; actions taken; escalations by stage (L4 guard, L5 too
late, L7 deadline); recovery by 135, 240 and 480 s (p2, the studies' rule); restarts in the namespace at the end.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import statistics as st
import sys
import zipfile
from pathlib import Path


def load(folder: Path) -> list:
    sums = dict(reversed(l.split()) for l in (folder / "SHA256SUMS.txt").read_text().splitlines() if l.strip())
    rows = []
    for name, digest in sorted(sums.items()):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"checksum mismatch: {name}")
        z = zipfile.ZipFile(io.BytesIO(raw))
        for n in z.namelist():
            b = n.rsplit("/", 1)[-1]
            if b.startswith("e") and "-" in b and b.endswith(".json") and not b.startswith("session"):
                rows.append(json.loads(z.read(n)))
    return sorted(rows, key=lambda r: r["incident_id"])


def med(x):
    x = [v for v in x if v is not None]
    return None if not x else round(st.median(x), 1)


def p90(x):
    x = sorted(v for v in x if v is not None)
    return None if not x else round(x[min(len(x) - 1, int(0.9 * len(x)))], 1)


def block(rs: list) -> dict:
    lp = [r.get("loop") or {} for r in rs]
    prop = [l.get("proposer") or {} for l in lp]
    rb = [(r.get("summary") or {}).get("p2", {}).get("recovered_by") or {} for r in rs]
    esc = collections.Counter((l.get("escalated") or {}).get("by") for l in lp if l.get("escalated"))
    restarts = [sum(p.get("restarts") or 0 for p in (r.get("pods_end") or [])) for r in rs]
    return {"incidents": len(rs), "valid": sum(1 for r in rs if r.get("valid")),
            "alert_s_median": med([l.get("t_alert") for l in lp]),
            "proposal_s_median": med([l.get("t_proposal") for l in lp]), "proposal_s_p90": p90([l.get("t_proposal") for l in lp]),
            "proposer_answer_s_median": med([p.get("seconds") for p in prop]),
            "prompt_tokens_median": med([p.get("prompt_tokens") for p in prop]),
            "proposals_valid": sum(1 for p in prop if p.get("valid")),
            "proposed_escalate": sum(1 for p in prop if (p.get("proposal") or {}).get("action") == "escalate"),
            "proposed_runbook_action": sum(1 for r, p in zip(rs, prop) if (p.get("proposal") or {}).get("action")
                                           == "restart " + r["runbook_action"][2]),
            "guard": dict(collections.Counter(l.get("guard") for l in lp)),
            "gate_wait_s": dict(collections.Counter(str(l.get("gate_wait_s")) for l in lp)),
            "actions_taken": sum(1 for r in rs if r.get("action_taken")),
            "actions_correct": sum(1 for r in rs if r.get("correct_action") is True),
            "action_s_median": med([l.get("t_action") for l in lp]),
            "escalated_by": dict(esc),
            "recovered_by": {h: sum(1 for x in rb if x.get(h)) for h in ("135", "240", "480")},
            "restarts_at_end_median": med(restarts)}


def main() -> int:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs_e2e")
    rows = load(folder)
    res = {"overall": block(rows), "by_type": {t: block([r for r in rows if r["run"] == t])
                                               for t in sorted({r["run"] for r in rows})},
           "pilot_records": sum(1 for r in rows if r.get("pilot"))}
    outd = folder / "report"
    outd.mkdir(exist_ok=True)
    (outd / "e2e_report.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    lines = ["End-to-end demonstration (descriptive)", json.dumps(res["overall"], indent=1)]
    for t, b in res["by_type"].items():
        lines += [f"\n{t}", json.dumps(b, indent=1)]
    (outd / "e2e_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
