"""Runs in the dedicated frontend pod via stdin. Only the demo fixture is supported."""
import os, sys, uuid, json, time
from html.parser import HTMLParser
from urllib.parse import urlsplit, parse_qs
import requests

class Form(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tokens = set()
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'input' and a.get('name') == 'csrf_token' and a.get('value'):
            self.tokens.add(a['value'])

def emit(**row):
    print(json.dumps(dict(monotonic=time.monotonic(),**row)),flush=True)

def main(mode, ident, cents):
    front='http://frontend.boa.svc.cluster.local'
    history='http://transactionhistory.boa.svc.cluster.local:8080/transactions/1011226111'
    s=requests.Session()
    s.trust_env=False
    r=s.post(front+'/login', data=dict(username='testuser',password=os.environ['DEFAULT_PASSWORD']),
             allow_redirects=False,timeout=15)
    token=s.cookies.get('token')
    if not token: raise ValueError('login')
    emit(stage='login',status=r.status_code)
    def ids():
        response=s.get(history,headers={'Authorization':'Bearer '+token},timeout=5,allow_redirects=False)
        if response.status_code!=200: raise ValueError('history status')
        rows=response.json()
        if not isinstance(rows,list): raise ValueError('history shape')
        found=[]
        for t in rows:
            fields=[t[k] for k in ('fromAccountNum','toAccountNum','fromRoutingNum','toRoutingNum','amount')]
            if type(t['transactionId'])!=int or type(fields[-1])!=int: raise ValueError('history schema')
            if fields==['1011226111','1033623433','883745000','883745000',int(cents)]:
                found.append(t['transactionId'])
        return found
    if mode=='once':
        before=ids()
        emit(stage='before_history',ids=before)
        if before: raise ValueError('collision')
        home=s.get(front+'/home',timeout=15,allow_redirects=False)
        form=Form()
        form.feed(home.text)
        if home.status_code!=200 or len(form.tokens)>1: raise ValueError('home')
        if 'payment' not in home.text.lower(): raise ValueError('payment form missing')
        formdata=dict(account_num='1033623433',amount=f'{int(cents)/100:.2f}',uuid=str(uuid.UUID(ident)))
        if form.tokens: formdata['csrf_token']=form.tokens.pop()
        emit(stage='prepared')
        if sys.stdin.readline().strip() != 'dispatch': return
        emit(stage='dispatch',csrf_present='csrf_token' in formdata)
        try:
            reply=s.post(front+'/payment',data=formdata,timeout=20,allow_redirects=False)
            msg=parse_qs(urlsplit(reply.headers.get('Location','')).query).get('msg',[])
            emit(stage='response',status=reply.status_code,
                 acknowledged=reply.status_code==303 and msg==['Payment successful'])
        except requests.RequestException as exc:
            emit(stage='response',error=type(exc).__name__,acknowledged=False)
    for i in range(12):
        try:
            after=ids()
            emit(stage='after_history',ids=after)
            if after: return
        except (requests.RequestException,ValueError,KeyError) as exc:
            emit(stage='history_error',error=type(exc).__name__)
        time.sleep(2)

if __name__=='__main__':
    try: main(*sys.argv[1:])
    except Exception as exc:
        emit(stage='client_error',error=type(exc).__name__,line=exc.__traceback__.tb_next.tb_lineno if exc.__traceback__.tb_next else None)
        sys.exit(1)
