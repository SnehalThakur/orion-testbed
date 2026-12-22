import json,runpy,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from orion_pilot import p2_probe,p2_probe_shadow
def record(r):
    with (root/'dispatch-evidence'/'probe-shadow.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
def live(cfg,dry):
    if dry:raise RuntimeError('Only the live cadence observer uses this adapter')
    return p2_probe_shadow.shadow(cfg,False,record)
p2_probe.probe_round=live
runpy.run_path(str(root/'testbed'/'p2_dispatch_dev.py'),run_name='__main__')
