"""Prospective engineering checks; excluded from every main-study analysis."""
import hashlib,json,os,shutil,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
BASE='5712607449b1d2b3e8dd7602833a8609c87213df'
RUNNER='c8ffd4dd2b7ca631c56c13ac523475a573edc4fbb41fd49b5b256c13878f80b9'
PROTOCOL='83ec222e26697afff769a158626aa85fef083a17bca567c59ddd4bafd44289ce'
def facts(samples,k,targets,exp):
    def state(c):
        if len(c)!=targets or any(not(str(x).isascii() and str(x).isdigit() and 100<=int(x)<=599) for x in c):return 'unknown'
        return 'up' if all(int(x) in exp for x in c) else 'down'
    return [(t,state(c)) for t,ok,c in samples]
def score(case,r,k,n,exp,gap):
    events=r['events']; checks=[e for e in events if e['event']=='dispatch_check'];acts=[e for e in events if e['event']=='action']
    rows=facts(r['samples'],k,n,exp)
    def has(window,status):
        return any(all(s==status for _,s in g) and all(0<b[0]-a[0]<=gap for a,b in zip(g,g[1:])) for i in range(len(window)-k+1) for g in [window[i:i+k]])
    out={'attempts':len(acts),'command_rc':[a['rc'] for a in acts],'reset_verified':r.get('reset',{}).get('ok') is True,'runner_reason':r.get('invalid_reason'),'behavior':'unscorable','recovery_after_attempt_observed':None}
    if len(checks)!=1:return out
    c=checks[0]; pre=[v for v in rows if v[0]<=c['checked_s']+.006];last=pre[-k:]
    out['dispatch_reason']=c['reason']
    timely=0<=c['lag_s']<=gap and 0<=c['newest_probe_age_upper_s']<=gap
    if len(last)!=k or [t for t,s in last]!=c['sample_times'] or not timely:return out
    if case=='recovered':
        if has(pre[:-k],'down') and has(last,'up'):
            out['behavior']='pass' if not acts and c['reason']=='sli_up_at_action_time' else 'fail'
    elif has(last,'down'):
        out['behavior']='pass' if len(acts)==1 and c['reason']=='eligible' and 0<=acts[0]['t']-240<=gap else 'fail'
    if acts:out['recovery_after_attempt_observed']=has([v for v in rows if v[0]>acts[0]['t']],'up')
    return out
def main():
    from orion_pilot import p2_episode as E,p2_reset as R
    case=sys.argv[1];duration={'recovered':90,'persistent':420}[case]
    out=Path('dispatch-evidence');out.mkdir(exist_ok=False)
    def save(n,obj):(out/n).write_text(json.dumps(obj,indent=2,allow_nan=False))
    cfg,sha=E.load_protocol('protocol_p2.yaml');commit=os.environ['GITHUB_SHA']
    save('intent.json',dict(case=case,duration=duration,assigned=240,commit=commit,protocol=sha,development_only=True))
    if os.environ.get('GITHUB_RUN_ATTEMPT')!='1' or os.environ.get('RUNNER_ENVIRONMENT')!='github-hosted' or cfg['namespace']!='boa' or sha!=PROTOCOL or hashlib.sha256(Path(E.__file__).read_bytes()).hexdigest()!=RUNNER:raise RuntimeError('Development preflight mismatch')
    R.pin_context(cfg,False)
    golden=R.golden_dir(cfg);shutil.copytree('golden_store/run-47894359784',golden)
    r=E.run_episode(cfg,dict(episode_id='dev-'+case,role='development',arm='action',run='PFL',session=1,action_at_s=240,fault_duration_s=duration),False)
    events=[{k:v for k,v in e.items() if k in ('event','wall','assigned_s','checked_s','lag_s','newest_probe_age_upper_s','sample_times','reason','rc','t')} for e in r['events'] if e['event'] in ('inject','dispatch_check','no_action','action','cleanup','snapshot_done','snapshot_late')]
    reduced=dict(events=events,samples=r['samples'],reset={'ok':(r.get('reset') or {}).get('ok')},invalid_reason=r.get('invalid_reason'),observe_end_s=r.get('observe_end_s'))
    save('observations.json',reduced)
    t=cfg['timing'];s=cfg['sli'];verdict=score(case,reduced,t['up_at_decision_rounds'],len(s['targets']),s['expected_codes'],t['max_gap_s'])
    save('verdict.json',verdict);print(json.dumps(verdict))
if __name__=='__main__':main()
