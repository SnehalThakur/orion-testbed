"""Development instrumentation, preserving the legacy stdout channel and timing budget."""
import re,time
from . import p2_probe as old

def shadow(cfg,dry,sink):
    sl=cfg['sli'];targets=sl['targets'];n=len(targets)
    if dry:return old.probe_round(cfg,True)
    cmds=[]
    for i,tg in enumerate(targets):
        cmd=old.target_cmd(tg,int(sl['request_timeout_s']),sl.get('token',{}).get('file','/tmp/orion_token'),sl.get('cookie_name','token'))
        before,sep,after=cmd.partition(" -w '%{http_code}' ")
        if not sep:raise ValueError('Unexpected legacy write-out')
        url,sep,rest=after.partition('; ')
        if not sep:raise ValueError('Unexpected legacy command')
        cmds.append(before+" -w '%{http_code}%{stderr}ORION_T "+str(i)+" %{http_code} %{time_total}\\n' "+url+
                    "; printf 'ORION_R "+str(i)+" %s\\n' \"$?\" >&2; "+rest)
    start=time.monotonic()
    r=old.kubectl(['exec','-n',cfg['namespace'],cfg['probe_pod'],'--','sh','-c','; '.join(cmds)],check=False,dry=False,timeout=sl.get('round_timeout_s'))
    end=time.monotonic();timeout=r.returncode==124 and r.stderr=='timeout'
    codes=['exec-timeout']*n if timeout else old.parse_codes(r.stdout,n)
    timing={};rcs={}
    for line in r.stderr.splitlines():
        t=re.fullmatch(r'ORION_T (\d+) (\d{3}) (\d+\.\d+)',line)
        rc=re.fullmatch(r'ORION_R (\d+) (\d+)',line)
        if t:timing.setdefault(int(t[1]),[]).append((int(t[2]),float(t[3])))
        if rc:rcs.setdefault(int(rc[1]),[]).append(int(rc[2]))
    rows=[]
    for i in range(n):
        ts=timing.get(i,[]);rs=rcs.get(i,[]);status=sec=rc=None
        kind='exec_timeout' if timeout else 'exec_failed' if r.returncode else 'unknown'
        if not r.returncode and len(ts)==len(rs)==1:
            (status,sec),rc=ts[0],rs[0]
            kind={6:'dns_failed',7:'connect_failed',28:'transfer_timeout'}.get(rc,'client_error') if rc else ('http_response' if 100<=status<=599 else 'unknown')
        rows.append(dict(index=i,curl_rc=rc,http_status=status or None,curl_seconds=sec,kind=kind))
    sink(dict(start_monotonic=start,end_monotonic=end,exec_rc=r.returncode,targets=rows))
    return old.round_ok(codes,sl['expected_codes']),codes
