"""One demo payment on a fresh hosted P2 development runner."""
import json, os, subprocess as sp, sys, uuid
from pathlib import Path
from datetime import datetime, timezone
commit='db35fea9fd090150e2398106aadb475576f80d94'
image='us-central1-docker.pkg.dev/bank-of-anthos-ci/bank-of-anthos/ledgerwriter'
digest='sha256:b66efed587c295788369459898e7ae5a5e15150c3fcd782170c19a8c4b31059d'
out=Path('payment-evidence')
def check(ok,reason):
    if not ok: raise ValueError(reason)
def save(name,data):
    with (out/name).open('x') as f: json.dump(data,f,indent=2)
def kb(*args,data=None,timeout=25):
    return sp.run(['kubectl','--context','kind-orion-p0','-n','boa',*args],
                  input=data,capture_output=True,check=True,timeout=timeout).stdout
def get(*args): return json.loads(kb('get',*args,'-o','json'))
def boundary():
    apps=('frontend','ledgerwriter','ledger-db','accounts-db','contacts','userservice','transactionhistory','balancereader')
    pods=get('pods')['items']; result={}
    check(not any(p['metadata']['labels'].get('app')=='loadgenerator' for p in pods),'background load generator present')
    for name in apps:
        p,=[p for p in pods if p['metadata']['labels'].get('app')==name]
        c,=p['status']['containerStatuses']
        check(c['ready'] and not p['metadata'].get('deletionTimestamp'),'workload not ready: '+name)
        if name=='ledgerwriter':
            check(c['imageID']==image+'@'+digest and p['spec']['containers'][0]['image']==image+':v0.6.11@'+digest,'writer image mismatch')
        result[name]=[p['metadata']['name'],p['metadata']['uid'],c['imageID'],c['restartCount']]
    return [get('namespace','kube-system')['metadata']['uid'],result]
pair="from_acct='1011226111' and to_acct='1033623433' and from_route='883745000' and to_route='883745000'"
def sql(q):
    return [int(i) for i in kb('exec','ledger-db-0','--','sh','-c',
        'PGPASSWORD="$POSTGRES_PASSWORD" psql -XAtw -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "$1"','sh',q).splitlines()]
def verdict(events,ledger,high,stable,rc):
    stages=[e.get('stage') for e in events]
    histories=[e['ids'] for e in events if e.get('stage')=='after_history']
    if not stable: return 'environment_changed'
    if not (rc==0 and stages[:4]==['login','before_history','dispatch','response'] and stages.count('dispatch')==1 and events[1]['ids']==[] and histories):
        return 'incomplete_client_evidence'
    if not (len(ledger)==1 and ledger[0]>high and histories[-1]==ledger): return 'unverified'
    return 'healthy_payment_verified' if events[3].get('acknowledged') is True else 'write_verified_ack_unconfirmed'
def run():
    check(os.getenv('GITHUB_ACTIONS')=='true' and os.getenv('RUNNER_ENVIRONMENT')=='github-hosted'
          and os.getenv('GITHUB_REPOSITORY','').lower()=='snehalthakur/orion-testbed'
          and os.getenv('GITHUB_REF_NAME')=='orion-dev-localize-01' and os.getenv('GITHUB_RUN_ATTEMPT')=='1','unexpected runner or repeat attempt')
    check(Path('out/boa_commit.txt').read_text().split()[0]==commit,'deployment commit mismatch')
    before=boundary(); high,=sql('select coalesce(max(transaction_id),0) from transactions')
    used=set(sql('select distinct amount from transactions where '+pair))
    cents=next(x for x in range(101,1000) if x not in used)
    ident=str(uuid.uuid4())
    save('intent.json',dict(before=before,high=high,cents=cents,uuid=ident,boa=commit,
        checkout=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],utc=datetime.now(timezone.utc).isoformat()))
    logfile=out/'client.jsonl'
    with logfile.open('xb') as f:
        try:
            rc=sp.run(['kubectl','--context','kind-orion-p0','-n','boa','exec','-i',before[1]['frontend'][0],'--','python3','-B','-','once',ident,str(cents)],
                input=Path(__file__).with_name('p2_payment_client.py').read_bytes(),stdout=f,timeout=190).returncode
        except sp.TimeoutExpired: rc=None
    ledger=sql('select transaction_id from transactions where '+pair+' and amount='+str(cents))
    after=boundary(); save('after.json',after)
    events=[json.loads(x) for x in logfile.read_text().splitlines()]
    status=verdict(events,ledger,high,before==after,rc)
    return dict(status=status,ledger_ids=ledger,client_exit=rc,stable=before==after)
if __name__=='__main__':
    out.mkdir(exist_ok=False)
    try: result=run()
    except Exception as exc:
        result=dict(status='incomplete',reason=str(exc) if isinstance(exc,ValueError) else type(exc).__name__)
    save('summary.json',result); print(result)
    sys.exit(result['status']!='healthy_payment_verified')
