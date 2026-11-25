"""JSON request/result subprocess worker. Cancellation terminates the process."""
import json,sys,traceback
from .api import execute


def _run_one(request):
    op=request['operation'];doc=request['document']
    def progress(data):print(json.dumps({'progress':data}),file=sys.stderr,flush=True)
    result=execute(op,doc,request.get('options'),progress)
    return {'ok':True,'data':result}


def persistent():
    print(json.dumps({'ready':True}),file=sys.stderr,flush=True)
    for line in sys.stdin:
        line=line.strip()
        if not line:continue
        try:
            response=_run_one(json.loads(line))
            print(json.dumps(response,allow_nan=False,separators=(',',':')),flush=True)
        except Exception as exc:
            print(json.dumps({'ok':False,'error':{'code':'COMPUTE_FAILED','message':str(exc)}},ensure_ascii=True,separators=(',',':')),flush=True)
            traceback.print_exc(file=sys.stderr)
    return 0


def main():
    if '--persistent' in sys.argv[1:]:
        return persistent()
    try:
        response=_run_one(json.load(sys.stdin))
        print(json.dumps(response,allow_nan=False),flush=True)
    except Exception as exc:
        print(json.dumps({'ok':False,'error':{'code':'COMPUTE_FAILED','message':str(exc)}},ensure_ascii=True),flush=True)
        traceback.print_exc(file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':sys.exit(main())
