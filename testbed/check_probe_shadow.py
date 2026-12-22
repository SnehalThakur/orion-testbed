import sys,subprocess,socket,tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread
from time import sleep
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from orion_pilot import p2_probe as old,p2_probe_shadow as new
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/slow':sleep(1.4)
        good=self.path!='/bad' and (self.path!='/auth' or self.headers.get('Authorization')=='Bearer fixture') and (self.path!='/cookie' or self.headers.get('Cookie')=='token=fixture')
        self.send_response(200 if good else 503);self.end_headers()
        if self.path=='/cookie':self.wfile.write(b'$---')
    def log_message(self,*a):pass
with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(('127.0.0.1',0),H) as srv,socket.socket() as refused:
    Thread(target=srv.serve_forever,daemon=True).start();refused.bind(('127.0.0.1',0))
    tok=Path(tmp)/'token';tok.write_text('fixture');base='http://127.0.0.1:'+str(srv.server_port)
    targets=[base,base+'/bad',dict(url=base+'/auth',auth=True),dict(url=base+'/cookie',cookie=True,body_must_not_contain='$---'),'http://127.0.0.1:'+str(refused.getsockname()[1]),base+'/slow']
    cfg=dict(namespace='dev',probe_pod='dev',sli=dict(token=dict(file=str(tok)),targets=targets,request_timeout_s=1,round_timeout_s=8,expected_codes=[200]))
    def run(args,**kw):return subprocess.run(args[args.index('--')+1:],capture_output=True,text=True,timeout=kw['timeout'])
    rows=[]
    with patch.object(old,'BODY_FILE',str(Path(tmp)/'body')),patch.object(old,'kubectl',side_effect=run):
        a=old.probe_round(cfg,False);b=new.shadow(cfg,False,rows.append)
        assert a==b==(False,['200','503','200','200 body','000','000'])
        assert [x['curl_rc'] for x in rows[-1]['targets']]==[0,0,0,0,7,28]
    for rc,err,kind in [(124,'timeout','exec_timeout'),(1,'failure','exec_failed'),(0,'','unknown')]:
        with patch.object(old,'kubectl',return_value=subprocess.CompletedProcess([],rc,'',err)):
            assert new.shadow(cfg,False,rows.append)==old.probe_round(cfg,False)
            assert all(x['kind']==kind for x in rows[-1]['targets'])
    srv.shutdown()
print('PASS: six HTTP/transport fixtures and three wrapper/parser fixtures; no cluster')
