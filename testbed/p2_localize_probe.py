# Executed in the same frontend observer in both cases. Emits no fault metadata.
import json, socket, http.client
def sample():
    try:
        c=http.client.HTTPConnection('ledgerwriter',8080,timeout=2)
        c.request('GET','/ready')
        w='up' if c.getresponse().status==200 else 'http_other'
        c.close()
    except ConnectionRefusedError: w='refused'
    except OSError: w='unknown'
    try:
        with socket.create_connection(('ledger-db',5432),2): d='open'
    except ConnectionRefusedError: d='refused'
    except OSError: d='unknown'
    return [w,d]
if __name__=='__main__': print(json.dumps(sample()))
