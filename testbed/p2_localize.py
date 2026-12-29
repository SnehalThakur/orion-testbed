import datetime, json, os, subprocess as sp, sys, time, uuid, selectors
from pathlib import Path
import yaml
import p2_localize_baseline as b
out=Path('localization-evidence')
here=Path(__file__).parent
def save(n,v):
    with (out/n).open('x') as f: json.dump(v,f,indent=2)
def load(n): return json.loads(Path(n).read_text())
def classify(samples,events):
    if sum(e['stage']=='dispatch' for e in events)!=1: return 'unresolved'
    if not any(e['stage']=='response' and e.get('acknowledged') is False for e in events): return 'unresolved'
    if any(e.get('stage')=='after_history' and e.get('ids') for e in events): return 'unresolved'
    if samples==[['refused','open']]*2: return 'writer_service_path'
    if samples==[['up','refused']]*2: return 'database_service_path'
    return 'unresolved'
def clientcmd(mode,ident,cents):
    return ['kubectl','--context','kind-orion-p0','-n','boa','exec','-i','deployment/frontend','--','python3','-Bu','-c',(here/'p2_localize_client.py').read_text(),mode,ident,str(cents)]
def sample():
    try: return json.loads(b.kb('exec','deployment/frontend','--','python3','-Bc',(here/'p2_localize_probe.py').read_text(),timeout=10))
    except (sp.SubprocessError,ValueError): return ['unknown','unknown']
def run(case):
    b.check(case in ('PFL','DBF') and os.environ.get('GITHUB_REF_NAME')=='orion-dev-localize-01' and os.environ.get('GITHUB_RUN_ATTEMPT')=='1' and os.environ.get('RUNNER_ENVIRONMENT')=='github-hosted' and os.environ.get('GITHUB_REPOSITORY','').lower()=='snehalthakur/orion-testbed','unexpected run')
    base=load('payment-evidence/intent.json')
    b.check(load('payment-evidence/summary.json')['status']=='healthy_payment_verified' and base['run']==os.environ['GITHUB_RUN_ID'] and b.boundary()==base['before'],'healthy baseline missing or changed')
    high,=b.sql('select coalesce(max(transaction_id),0) from transactions')
    used=set(b.sql('select distinct amount from transactions where '+b.pair))
    cents=next(i for i in range(101,1000) if i not in used); ident=str(uuid.uuid4())
    query='select transaction_id from transactions where '+b.pair+' and amount='+str(cents)
    baseline=sample(); save('intent.json',dict(high=high,cents=cents,uuid=ident,baseline=baseline))
    b.check(baseline==['up','open'],'probe baseline unavailable')
    manifest=yaml.safe_load(yaml.safe_load(Path('protocol_p2.yaml').read_text())['runs'][case]['chaos_manifest'].replace('__DURATION__','300s'))
    expected={'PFL':'ledgerwriter','DBF':'ledger-db'}[case]
    b.check(manifest['kind']=='PodChaos' and manifest['metadata']['namespace']=='boa' and manifest['spec']==dict(action='pod-failure',mode='all',duration='300s',selector=dict(namespaces=['boa'],labelSelectors=dict(app=expected))),'unexpected fixture')
    manifest['metadata']['name']='orion-localize-dev'
    p=sp.Popen(clientcmd('once',ident,cents),stdin=sp.PIPE,stdout=sp.PIPE,bufsize=0)
    events=[]; created=False; start=None
    def receive(line):
        event=json.loads(line); events.append(event)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
    try:
        # One byte stream; avoid losing prefetched lines across the dispatch barrier.
        buf=b''; deadline=time.monotonic()+65
        with selectors.DefaultSelector() as sel:
            sel.register(p.stdout,selectors.EVENT_READ)
            while not events or events[-1]['stage']!='prepared':
                b.check(time.monotonic()<deadline and sel.select(max(0,deadline-time.monotonic())),'payment preparation timeout')
                chunk=os.read(p.stdout.fileno(),8192); b.check(chunk,'client stopped before preparation')
                buf+=chunk
                while b'\n' in buf:
                    line,buf=buf.split(b'\n',1); receive(line)
        b.check(not buf and [e['stage'] for e in events]==['login','before_history','prepared'] and events[1]['ids']==[],'unexpected preparation')
        b.kb('create','-f','-',data=json.dumps(manifest).encode()); created=True; start=time.monotonic()
        time.sleep(15)
        def applied():
            try: return any(c.get('type')=='AllInjected' and c.get('status')=='True' for c in b.get('podchaos','orion-localize-dev').get('status',{}).get('conditions',[]))
            except sp.SubprocessError: return None
        active_before=applied()
        s1=sample()
        raw,_=p.communicate(b'dispatch\n',timeout=175)
        for line in raw.splitlines(): receive(line)
        s2=sample()
        decision=classify([s1,s2],events) if p.returncode==0 else 'unresolved'
        save('decision.json',dict(samples=[s1,s2],decision=decision,elapsed_since_creation_s=time.monotonic()-start,action='none'))
        active_after=applied()
        save('fixture-status.json',dict(active_before=active_before,active_after=active_after,scorable_fixture=active_before is True and active_after is True and time.monotonic()-start<300))
        try: during=b.sql(query)
        except sp.SubprocessError: during=None
        save('during.json',dict(ledger_ids=during,read_available=during is not None))
    finally:
        if p.poll() is None: p.kill(); p.wait()
        if created: b.kb('delete','podchaos','orion-localize-dev','--wait=false')
    # All following evidence is post-decision. No second payment.
    last=None; ids=None; history_ok=False
    for i in range(12):
        try:
            last=b.sql(query)
            rr=sp.run(clientcmd('read',ident,cents),input=b'',capture_output=True,timeout=90)
            ev=[json.loads(x) for x in rr.stdout.splitlines()]
            h=[e['ids'] for e in ev if e['stage']=='after_history']
            if rr.returncode==0 and h: ids=h[-1]; history_ok=True; break
        except (sp.SubprocessError,ValueError): pass
        time.sleep(5)
    matched=history_ok and last is not None and len(last)==1 and last==ids and last[0]>high
    save('reconciliation.json',dict(ledger_ids=last,history_ids=ids,matched_new_write=matched,readback_only=True))
    save('assignment.json',dict(case=case,expected_path=expected,stage='after_decision',fixture_acknowledged=True))
if __name__=='__main__':
    out.mkdir()
    try: run(sys.argv[1])
    except Exception as exc:
        save('incomplete.json',dict(error=type(exc).__name__,detail=str(exc) if isinstance(exc,ValueError) else 'see workflow stage')); raise
