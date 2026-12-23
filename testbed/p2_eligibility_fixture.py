"""Development fixture. No restart operation. Only run on a fresh hosted runner."""
import json, os, subprocess as sp, sys, time
from pathlib import Path
NS='orion-p2-elig-fixture'
OUT=Path('eligibility-evidence')
CTX='kind-orion-p0'
PORT=8080
IMAGE='python:3.12-slim'
SERVER="""from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  stalled=Path('/tmp/stalled').is_file()
  diag=self.path=='/internal/state'
  self.send_response(200 if diag or not stalled else 503);self.end_headers()
  self.wfile.write(('worker_stalled_v1' if stalled else 'worker_running_v1').encode() if diag else b'readiness')
HTTPServer(('0.0.0.0',8080),Handler).serve_forever()
"""
CLIENT="""import sys,json,urllib.request,urllib.error,socket,errno
op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def get(url):
 try:
  with op.open(url,timeout=2) as r:return [r.status,r.read(64).decode()]
 except urllib.error.HTTPError as e:return [e.code,'']
 except urllib.error.URLError as e:return ['refused' if getattr(e.reason,'errno',None)==errno.ECONNREFUSED else 'transport_unknown','']
 except (OSError,ValueError):return ['transport_unknown','']
print(json.dumps([get(url) for url in sys.argv[1:]]))
"""
def save(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2))
def k(*args,body=None,ns=True):
    cmd=['kubectl','--context',CTX,'--request-timeout=15s']+(['-n',NS] if ns else [])+list(args)
    return sp.run(cmd,input=body,text=True,capture_output=True,timeout=35,check=True).stdout
def obj(kind,name):return json.loads(k('get',kind,name,'-o','json'))
def create(body):k('create','-f','-',body=json.dumps(body))
def setup():
    k('create','namespace',NS,ns=False)
    for name in ('subject','control'):
        create(dict(apiVersion='v1',kind='Pod',metadata=dict(name=name,labels={'app':name}),spec=dict(containers=[dict(name='worker',image=IMAGE,command=['python','-c',SERVER],readinessProbe=dict(httpGet=dict(path='/ready',port=PORT),periodSeconds=2,failureThreshold=1))])))
        create(dict(apiVersion='v1',kind='Service',metadata=dict(name=name),spec=dict(selector={'app':name},ports=[dict(name='http',port=80,targetPort=PORT)])))
    create(dict(apiVersion='v1',kind='Pod',metadata=dict(name='observer'),spec=dict(containers=[dict(name='client',image=IMAGE,command=['sleep','3600'])])))
    for _ in range(90):
        if all(obj('pod',n)['status'].get('containerStatuses',[{}])[0].get('ready') for n in ('subject','control','observer')):return
        time.sleep(2)
    raise RuntimeError('baseline preparation timed out')
def snapshot():
    p=obj('pod','subject');s=obj('svc','subject'); c=p['status']['containerStatuses'][0]
    slices=json.loads(k('get','endpointslices','-l','kubernetes.io/service-name=subject','-o','json'))
    ends=sorted((e.get('targetRef',{}).get('uid'),tuple(e.get('addresses',[])),e.get('conditions',{}).get('ready')) for sl in slices['items'] for e in sl.get('endpoints',[]))
    return dict(uid=p['metadata']['uid'],ip=p['status']['podIP'],container=c['containerID'],image=c['imageID'],restart_count=c['restartCount'],ready=c['ready'],service_uid=s['metadata']['uid'],target=s['spec']['ports'][0]['targetPort'],selector=s['spec']['selector'],endpoints=ends)
def round_(a,loss):
    try:
        return json.loads(k('exec','observer','-c','absent-client' if loss else 'client','--','python','-c',CLIENT,'http://control/ready','http://subject/ready',f"http://{a['ip']}:{PORT}/ready",f"http://{a['ip']}:{PORT}/internal/state"))
    except sp.CalledProcessError as exc:
        if loss and 'absent-client' in (exc.stderr or ''):return None
        raise
def rule(stable,a,rounds):
    if not stable or len(rounds)!=3 or any(r is None or len(r)!=4 or r[0][0]!=200 for r in rounds):return 'abstain'
    if all(r[1][0]==200 and r[2][0]==200 for r in rounds):return 'withhold_healthy'
    if not all(r[1][0]=='refused' for r in rounds):return 'abstain'
    if all(r[2][0]==200 for r in rounds):return 'withhold_healthy_backend'
    mapped=len(a['endpoints'])==1 and a['endpoints'][0]==(a['uid'],(a['ip'],),False)
    if mapped and a['selector']=={'app':'subject'} and a['target']==PORT and not a['ready'] and all(r[2][0]==503 and r[3]==[200,'worker_stalled_v1'] for r in rounds):return 'eligible_fixture_only'
    return 'abstain'
def main(case):
    expected={'route':'withhold_healthy_backend','workload':'eligible_fixture_only','observer':'abstain'}[case]
    if os.environ.get('RUNNER_ENVIRONMENT')!='github-hosted' or os.environ.get('GITHUB_RUN_ATTEMPT')!='1':raise RuntimeError('first hosted run only')
    OUT.mkdir(exist_ok=False);save('intent.json',dict(case=case,expected=expected,commit=os.environ['GITHUB_SHA'],restart_enabled=False))
    setup();time.sleep(5);base=snapshot()
    before=round_(base,False);save('baseline.json',dict(state=base,probe=before))
    if not before or [x[0] for x in before]!=[200]*4 or before[3][1]!='worker_running_v1':raise RuntimeError('healthy baseline not established')
    if case=='route':k('patch','svc','subject','--type=json','-p','[{"op":"replace","path":"/spec/ports/0/targetPort","value":8081}]')
    if case=='workload':k('exec','subject','--','touch','/tmp/stalled')
    time.sleep(15);start=time.monotonic();a=snapshot();rows=[]
    for i in range(3):
        t=time.monotonic();r=round_(a,case=='observer');rows.append(dict(i=i,start=t,end=time.monotonic(),probe=r))
        if i!=2:time.sleep(1)
    b=snapshot();end=time.monotonic()
    stable=a==b and all(a[key]==base[key] for key in ('uid','container','ip','service_uid','restart_count')) and end-start<=12
    probes=[v['probe'] for v in rows];decision=rule(stable,a,probes)
    comparator='route_unreachable' if all(r and r[1][0]=='refused' for r in probes) else 'healthy' if all(r and r[1][0]==200 for r in probes) else 'unknown'
    save('decision.json',dict(before=a,after=b,rounds=rows,elapsed=end-start,stable=stable,route_only=comparator,decision=decision))
    # An abstention caused by unrelated drift is not a successful observer-loss control.
    matched=decision==expected and stable and (case!='observer' or all(r is None for r in probes))
    save('score.json',dict(expected=expected,observed=decision,matched=matched,development_only=True))
    if not matched:raise SystemExit('Development criterion not met; retain evidence.')
if __name__=='__main__':main(sys.argv[1])
