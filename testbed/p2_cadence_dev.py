"""Healthy development session. No injector, restart, reset or study schedule."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from orion_pilot import p2_episode as e
from orion_pilot import p2_probe, p2_snapshot
out=Path("cadence-evidence")
out.mkdir(exist_ok=False)
def record(kind, **kw):
    with (out/"events.jsonl").open("a") as f:
        f.write(json.dumps(dict(kind=kind,**kw))+"\n")
def main():
    cfg,sha=e.load_protocol("protocol_p2.yaml")
    tm,sl=cfg["timing"],cfg["sli"]
    ctx=subprocess.check_output(["kubectl","config","current-context"],text=True).strip()
    if ctx!="kind-orion-p0" or cfg["namespace"]!="boa" or os.getenv("RUNNER_ENVIRONMENT")!="github-hosted":
        raise RuntimeError("Expected a disposable GitHub-hosted ORION testbed")
    target=cfg["runs"]["PFL"]
    record("start",protocol_sha=sha,runner_sha=hashlib.sha256((root/"orion_pilot/p2_episode.py").read_bytes()).hexdigest(),commit=os.getenv("GITHUB_SHA"))
    tok=e.obtain_token(cfg,False)
    if tok.get("code")!="200" or (tok.get("token_bytes") or 0)<10:raise RuntimeError("Test login failed")
    origin=time.monotonic(); wall=time.time(); elapsed=lambda:time.monotonic()-origin
    samples=[]; bg=None; done=False; checks=set(); obs=[v for v in tm["observe_at_s"] if v<130]
    while elapsed()<135:
        t=elapsed()
        if bg is None and t>=tm["snapshot_at_s"]:
            bg=p2_snapshot.Background(cfg,False);record("snapshot_start",t=t)
        if obs and t>=obs[0]:
            obs.pop(0);e.workload_snapshot(cfg,target["target"])
        if not done and t>=60:
            if bg is None:raise RuntimeError("No snapshot started")
            snap=bg.wait(tm["snapshot_wait_s"]); collect=elapsed()
            e.decision_features(cfg,target,samples,collect,wall,False)
            record("decision_reads",start=t,after_wait=collect,end=elapsed(),snapshot_available=bool(snap and "error" not in snap),failed_calls=None if not snap else snap.get("failed_calls"))
            done=True
        start=elapsed(); ok,codes=p2_probe.probe_round(cfg,False);end=elapsed()
        prev=samples[-1][0] if samples else None
        samples.append([end,ok,codes]);record("probe",start=start,end=end,ok=bool(ok),gap=None if prev is None else end-prev)
        for at in (60,120):
            if start>=at and at not in checks:
                checks.add(at);recent=samples[-tm["up_at_decision_rounds"]:]
                record("timing_check",assigned=at,checked=end,lag=end-at,age_upper=end-start,
                       gaps=[b[0]-a[0] for a,b in zip(recent,recent[1:])],last_rounds_healthy=e.sli_up(recent,tm["up_at_decision_rounds"],sl["expected_codes"]))
        time.sleep(sl["probe_interval_s"])
    if checks!={60,120}:raise RuntimeError("Missing timing check")
    record("complete",probes=len(samples))
if __name__=="__main__": main()
