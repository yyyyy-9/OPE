"""Loopback HTTP / static UI service. CLI, worker and HTTP share workflow.py.

Uses the Python standard library; built UI needs no Node process at runtime.
Each calculation owns a cancellable subprocess, bounded output and a timeout.
"""
from pathlib import Path
from collections import deque
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,unquote
import hashlib,json,mimetypes,os,subprocess,sys,threading,time,uuid
from .execution import request as execution_request,digest as execution_digest,backend_fingerprint,SCHEMA


class ServiceError(Exception):
    def __init__(self,code,message,status=400):super().__init__(message);self.code=code;self.status=status


class _PersistentWorker:
    def __init__(self,jobs):
        self.jobs=jobs;self.current=None;self.done=threading.Event();self.response=None;self.broken=False
        env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':os.pathsep.join(sys.path)}
        self.proc=subprocess.Popen([sys.executable,'-B','-u','-m','ope_optics.worker','--persistent'],cwd=jobs.root,env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.readers=[threading.Thread(target=self._stdout,daemon=True),threading.Thread(target=self._stderr,daemon=True)]
        for t in self.readers:t.start()

    def _stdout(self):
        pending=bytearray()
        try:
            while True:
                chunk=self.proc.stdout.read1(65536)
                if not chunk:break
                with self.jobs.lock:active=self.current
                nl=chunk.find(b'\n')
                if nl>=0:
                    if len(pending)+nl>self.jobs.max_result_bytes:
                        if active is not None:self.jobs._fail(active,'RESULT_TOO_LARGE','Calculation result exceeds the service limit')
                        self.kill_fast();return
                    pending.extend(chunk[:nl]);line=bytes(pending);pending.clear();pending.extend(chunk[nl+1:])
                    with self.jobs.lock:self.response=line;self.done.set()
                else:
                    if len(pending)+len(chunk)>self.jobs.max_result_bytes:
                        if active is not None:self.jobs._fail(active,'RESULT_TOO_LARGE','Calculation result exceeds the service limit')
                        self.kill_fast();return
                    pending.extend(chunk)
        except (OSError,ValueError):pass
        self.kill_fast()

    def _stderr(self):
        pending=b''
        try:
            while True:
                chunk=self.proc.stderr.read1(4096)
                if not chunk:break
                pending=(pending+chunk)[-65536:]
                while b'\n' in pending:
                    line,pending=pending.split(b'\n',1)
                    try:
                        data=json.loads(line)
                        if isinstance(data,dict) and isinstance(data.get('progress'),dict):
                            with self.jobs.lock:
                                if self.current is not None and self.current['state']=='running':
                                    self.current['progress']=data['progress']
                    except (ValueError,UnicodeError):pass
        except (OSError,ValueError):pass

    def kill_fast(self):
        self.broken=True;self.done.set()
        try:self.proc.kill()
        except OSError:pass

    def close(self):
        self.kill_fast()
        for stream in (self.proc.stdin,self.proc.stdout,self.proc.stderr):
            try:
                if stream is not None:stream.close()
            except OSError:pass
        try:self.proc.wait(timeout=5)
        except subprocess.SubprocessError:pass
        for t in self.readers:t.join(timeout=2)


class Jobs:
    def __init__(self,root,*,timeout=300,max_queue=3,max_retained=12,max_result_bytes=64*1024*1024):
        self.root=Path(root);self.timeout=timeout;self.max_queue=max_queue;self.max_retained=max_retained;self.max_result_bytes=max_result_bytes
        self.jobs={};self.queue=deque();self.lock=threading.RLock();self.wake=threading.Event();self.closed=False;self._worker=None
        self.thread=threading.Thread(target=self._dispatch,daemon=True);self.thread.start()

    def create(self,request):
        if not isinstance(request,dict) or request.get('operation') not in SCHEMA['x-operations']:
            raise ServiceError('INVALID_ARGUMENT','Unknown calculation operation')
        if not isinstance(request.get('document'),dict):raise ServiceError('INVALID_ARGUMENT','A document object is required')
        if not isinstance(request.get('options',{}),dict):raise ServiceError('INVALID_ARGUMENT','Options must be an object')
        revision=request.get('revision',0)
        if type(revision) is not int or revision<0:raise ServiceError('INVALID_ARGUMENT','Revision must be a nonnegative integer')
        try:
            descriptor=execution_request(request['operation'],request['document'],request.get('options',{}))
            request={**request,'options':descriptor['options']};request_digest=execution_digest(descriptor)
        except (ValueError,TypeError,OverflowError)as exc:raise ServiceError('INVALID_ARGUMENT',str(exc))from exc
        # Decode into owned immutable input, without retaining caller references.
        try:payload=json.dumps(request,allow_nan=False,separators=(',',':')).encode('utf-8')
        except (ValueError,TypeError) as exc:raise ServiceError('INVALID_ARGUMENT',str(exc)) from exc
        if len(payload)>32*1024*1024:raise ServiceError('PAYLOAD_TOO_LARGE','Request exceeds 32 MiB',413)
        digest=hashlib.sha256(json.dumps(request['document'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        with self.lock:
            if self.closed:raise ServiceError('NOT_READY','Service is closing',503)
            if sum(self.jobs.get(i,{}).get('state')=='queued' for i in self.queue)>=self.max_queue:raise ServiceError('BUSY','Calculation queue is full',503)
            while len(self.jobs)>=self.max_retained:
                key=next((i for i,j in self.jobs.items() if j['state'] not in ('queued','running')),None)
                if key is None:raise ServiceError('BUSY','Retained task limit reached',503)
                del self.jobs[key]
            ident=str(uuid.uuid4());job=dict(id=ident,state='queued',revision=revision,input_sha256=digest,request_sha256=request_digest,
                created_at=time.time(),progress=None,result=None,error=None,child=None,payload=payload)
            self.jobs[ident]=job;self.queue.append(ident);self.wake.set()
            return self._public(job)

    def _public(self,j):
        result={k:j[k] for k in ['id','state','revision','input_sha256','request_sha256','created_at','progress']}
        if j['error'] is not None:result['error']=j['error']
        if j['state']=='completed':result['result']=j['result']
        return result

    def get(self,ident):
        with self.lock:
            if ident not in self.jobs:raise ServiceError('NOT_FOUND','Task not found',404)
            return self._public(self.jobs[ident])

    def cancel(self,ident):
        with self.lock:
            if ident not in self.jobs:raise ServiceError('NOT_FOUND','Task not found',404)
            j=self.jobs[ident]
            if j['state'] in ('queued','running'):
                j['state']='cancelled';j['result']=None
                self.queue=deque(i for i in self.queue if i!=ident)
                if j['child'] is not None:
                    j['child'].kill_fast()
            return self._public(j)

    def _fail(self,j,code,message):
        with self.lock:
            if j['state']=='running':j['state']='failed';j['error']=dict(code=code,message=message);j['result']=None

    def _ensure_worker(self):
        with self.lock:
            if self.closed:return None
            if self._worker is not None and not self._worker.broken and self._worker.proc.poll() is None:
                return self._worker
            stale=self._worker;self._worker=None
        if stale is not None:stale.close()
        worker=_PersistentWorker(self)
        with self.lock:
            if self.closed:
                worker.close();return None
            self._worker=worker
            return worker

    def _dispatch(self):
        try:self._ensure_worker()
        except (OSError,subprocess.SubprocessError):pass
        while True:
            self.wake.wait(.2)
            with self.lock:
                if self.closed:return
                self.wake.clear();ident=None
                while self.queue and ident is None:
                    candidate=self.queue.popleft()
                    if self.jobs.get(candidate,{}).get('state')=='queued':ident=candidate
                if ident is None:continue
                job=self.jobs[ident];job['state']='running'
            self._execute(job)
            with self.lock:
                if self.queue:self.wake.set()

    def _execute(self,j):
        worker=None;reap=None
        try:
            worker=self._ensure_worker()
            if worker is None:return
            with self.lock:
                worker.response=None;worker.done.clear();worker.current=j;j['child']=worker
                if j['state']=='cancelled':worker.kill_fast()
            if not worker.broken:
                try:
                    worker.proc.stdin.write(j['payload']+b'\n');worker.proc.stdin.flush()
                except (BrokenPipeError,OSError,ValueError):
                    worker.kill_fast()
            if not worker.done.wait(timeout=self.timeout):
                self._fail(j,'TIMEOUT','Calculation exceeded its time limit')
                worker.kill_fast()
            with self.lock:
                raw=worker.response;broken=worker.broken
                worker.current=None;worker.response=None
                if broken and self._worker is worker:
                    self._worker=None;reap=worker
                if j['state']!='running':return
                if raw is None:
                    self._fail(j,'COMPUTE_FAILED','Worker exited without a valid result');return
                try:
                    response=json.loads(raw)
                    if not isinstance(response,dict):raise ValueError('Worker response must be a JSON object')
                    if not response.get('ok'):raise ValueError(response.get('error',{}).get('message') or 'Worker exited without a valid result')
                    result=response['data'];op=json.loads(j['payload'])['operation'];expected=SCHEMA['x-result-schemas'][op]
                    if not isinstance(result,dict) or result.get('schema_version',result.get('schema')) not in expected:raise ValueError('Worker result schema mismatch')
                    if result.get('execution',{}).get('request_sha256')!=j['request_sha256']:raise ValueError('Worker request identity mismatch')
                    j['result']=result;j['state']='completed'
                except (ValueError,TypeError,KeyError) as exc:self._fail(j,'COMPUTE_FAILED',str(exc))
        except (OSError,subprocess.SubprocessError) as exc:self._fail(j,'PYTHON_UNAVAILABLE',str(exc))
        finally:
            with self.lock:j['child']=None;j['payload']=b''
            if reap is not None:
                reap.close()
                try:self._ensure_worker()
                except (OSError,subprocess.SubprocessError):pass

    def close(self):
        with self.lock:
            self.closed=True
            for ident in list(self.jobs):
                if self.jobs[ident]['state'] in ('queued','running'):self.cancel(ident)
            stale=self._worker;self._worker=None
            self.wake.set()
        if stale is not None:stale.close()
        self.thread.join(timeout=15)


LEGACY={'openapi.json','index.html','compat.js','execution-protocol.js','python_backend/src/ope_optics/execution.schema.json','color-map.js','README.md','MODEL.md','PATENT_EXAMPLE.md','REFERENCES.md','THIRD_PARTY_NOTICES.md','WAVE_OPTICS.md','RAY_WAVE_HANDOFF.md','API.md','LICENSE','COPYRIGHT','LICENSING.md','RIGHTS.json','python_backend/LICENSE','python_backend/COPYRIGHT','python_backend/RIGHTS.json','python_backend/THIRD_PARTY_NOTICES.md','python_backend/README.md','python_backend/MODEL.md','docs/PRINCIPLES.md','docs/AGENT_QUICKSTART.md','docs/ARCHITECTURE.md','docs/OPTICS_DATA_CONTRACT.md','docs/EXECUTION_CONTRACT.md','docs/EXTENDED_SOURCE_GUIDE.md','docs/EXTENDED_SOURCES.md','vendor/three-r161.js','vendor/controls-r161.js','vendor/THREE-LICENSE.txt','vendor/VITE-LICENSE.md','docs/us6317448b1_fig10.png','docs/workbench_2d.png','docs/workbench_3d.png'}


def _discover_sequential_examples(root):
    entries = [
        dict(id='refractive', name='多视场折射成像', group='analysis', file='python_backend/examples/refractive_demo.json'),
        dict(id='singlet', name='有限共轭透镜', group='analysis', file='python_backend/examples/sequential_singlet.json'),
    ]
    extra_manifest = root / 'validation/examples.json'
    if extra_manifest.is_file():
        try:
            extra = json.loads(extra_manifest.read_text(encoding='utf-8'))
            if isinstance(extra, list):
                entries.extend(item for item in extra if isinstance(item, dict) and item.get('id') and item.get('file'))
        except (OSError, ValueError, TypeError):
            pass
    files_by_id = {}
    listed = []
    for item in entries:
        rel = str(item['file'])
        candidate = (root / rel).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            files_by_id[item['id']] = candidate
            listed.append(dict(id=item['id'], name=item.get('name', item['id']), group=item.get('group', 'analysis')))
    return listed, files_by_id


def runtime_signature(root):
    source=Path(__file__).parent
    build=backend_fingerprint()
    location=Path(root).resolve().as_posix().casefold()
    from .runtime import environment_identity
    return dict(build_id=build,app_id=hashlib.sha256(location.encode('utf-8')).hexdigest(),runtime_id=environment_identity()['runtime_id'],python_executable=sys.executable)


def create_server(root,port=8765,**job_options):
    root=Path(root).resolve();signature=runtime_signature(root);jobs=Jobs(root,**job_options)
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def send_data(self,status,value,content='application/json; charset=utf-8'):
            data=value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=True,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type',content);self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers()
            if self.command!='HEAD':self.wfile.write(data)
        def success(self,value,status=200):self.send_data(status,dict(ok=True,data=value))
        def request_json(self):
            if self.headers.get('Transfer-Encoding'):raise ServiceError('INVALID_ARGUMENT','Chunked requests are not supported')
            if self.headers.get_content_type()!='application/json':raise ServiceError('UNSUPPORTED_MEDIA','Use application/json',415)
            try:size=int(self.headers.get('Content-Length','0'))
            except ValueError:raise ServiceError('INVALID_ARGUMENT','Invalid Content-Length') from None
            if size<=0 or size>32*1024*1024:raise ServiceError('PAYLOAD_TOO_LARGE','JSON body must be 1 byte to 32 MiB',413)
            try:return json.loads(self.rfile.read(size),parse_constant=lambda v:(_ for _ in ()).throw(ValueError('Nonfinite JSON constant')))
            except (ValueError,UnicodeError) as exc:raise ServiceError('INVALID_JSON',str(exc)) from exc
        def dispatch(self):
            try:
                port=self.server.server_address[1];hosts={f'127.0.0.1:{port}',f'localhost:{port}'}
                if self.headers.get('Host') not in hosts or self.headers.get('Origin') not in (None,*['http://'+h for h in hosts]):
                    raise ServiceError('FORBIDDEN','Loopback same-origin requests only',403)
                route=unquote(urlsplit(self.path).path);prefix='/api/v1/'
                # Prior sequential URLs are aliases of the same dispatcher.
                route=route.replace('/api/v1/sequential/','/api/v1/',1)
                if route in ('/api/v1/health',prefix+'health') and self.command=='GET':
                    return self.success(dict(state='ready',service='ope-python',protocol='ope-http-v1',legacy_protocol='ope-sequential-http-v1',
                        **signature,pid=os.getpid(),python_version=sys.version.split()[0],operations=list(SCHEMA['x-operations']),limits=dict(queue=jobs.max_queue,request_bytes=32*1024*1024,result_bytes=jobs.max_result_bytes,timeout_s=jobs.timeout)))
                if route==prefix+'capabilities' and self.command=='GET':
                    from .api import capabilities
                    return self.success(capabilities())
                if route==prefix+'model' and self.command=='POST':
                    from .optical_model import import_model,describe
                    body=self.request_json()
                    try:return self.success(describe(import_model(body.get('document',body))))
                    except (ValueError,TypeError,KeyError) as exc:raise ServiceError('INVALID_ARGUMENT',str(exc))from exc
                if route==prefix+'export' and self.command=='POST':
                    from .exports import export_csv
                    body=self.request_json()
                    try:return self.success(dict(content=export_csv(body['result'],body['kind']),mime='text/csv;charset=utf-8'))
                    except (ValueError,TypeError,KeyError)as exc:raise ServiceError('INVALID_ARGUMENT',str(exc))from exc
                if route==prefix+'runtime' and self.command=='GET':
                    from .runtime import capabilities
                    return self.success({**capabilities(),**signature})
                if route==prefix+'model-bridge' and self.command=='POST':
                    from .model_bridge import scene_from_sequential
                    doc=self.request_json().get('document')
                    if not isinstance(doc,dict):raise ServiceError('INVALID_ARGUMENT','A document is required')
                    scene=scene_from_sequential(doc)
                    from .scene import compile_scene
                    compile_scene(scene)
                    return self.success(dict(compatible=True,components=len(scene['components']),mapping=scene['metadata']['component_surface_ids']))
                if route==prefix+'runtime/select' and self.command=='POST':
                    self.request_json()
                    launcher=root/'start-workbench.ps1'
                    if os.name!='nt' or not launcher.is_file():raise ServiceError('NOT_SUPPORTED','Use the operating system launcher to select Python',400)
                    powershell=Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
                    subprocess.Popen([str(powershell),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(launcher),'-SelectPython','-Port',str(port)],cwd=root,
                        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
                    return self.success(dict(opened=True))
                if route==prefix+'openapi.json'and self.command=='GET':return self.send_data(200,(root/'openapi.json').read_bytes())
                if route in (prefix+'geometry',prefix+'validate') and self.command=='POST':
                    from .api import execute
                    body=self.request_json()
                    try:result=execute(route.rsplit('/',1)[-1],body.get('document',body),body.get('options',{}))
                    except (ValueError,TypeError,KeyError)as exc:raise ServiceError('INVALID_ARGUMENT',str(exc))from exc
                    return self.success(result)
                if route==prefix+'littrow'and self.command=='POST':
                    from .scene import littrow
                    body=self.request_json()
                    try:return self.success(littrow(body['document'],body['component_id']))
                    except (ValueError,TypeError,KeyError)as exc:raise ServiceError('INVALID_ARGUMENT',str(exc))from exc
                available_examples,available_files=_discover_sequential_examples(root)
                if route==prefix+'examples/nonsequential'and self.command=='GET':
                    from .api import examples as space_examples
                    return self.success(space_examples())
                if route.startswith(prefix+'examples/nonsequential/')and self.command=='GET':
                    from .api import examples as space_examples
                    ident=route[len(prefix+'examples/nonsequential/'):]
                    try:return self.success(space_examples(ident,fmt='scene'))
                    except ValueError as exc:raise ServiceError('NOT_FOUND',str(exc),404)from exc
                if route==prefix+'examples' and self.command=='GET':return self.success(available_examples)
                if route.startswith(prefix+'examples/') and self.command=='GET':
                    ident=route.rsplit('/',1)[-1]
                    if ident not in available_files:raise ServiceError('NOT_FOUND','Unknown example',404)
                    return self.success(json.loads(available_files[ident].read_text(encoding='utf-8-sig')))
                if route==prefix+'validation/response' and self.command=='GET':
                    return self.success(json.loads((root/'validation/response/comparison.json').read_text(encoding='utf-8')))
                if route==prefix+'jobs' and self.command=='POST':return self.success(jobs.create(self.request_json()),202)
                if route==prefix+'jobs'and self.command=='GET':
                    with jobs.lock:return self.success([dict(id=j['id'],state=j['state'],revision=j['revision'],request_sha256=j['request_sha256'])for j in jobs.jobs.values()])
                if route==prefix+'jobs'and self.command=='DELETE':
                    with jobs.lock:
                        for ident in list(jobs.jobs):jobs.cancel(ident)
                    return self.success(dict(cancelled=True))
                if route.startswith(prefix+'jobs/'):
                    ident=route[len(prefix+'jobs/'):]
                    if '/' in ident or not ident:raise ServiceError('NOT_FOUND','Unknown task route',404)
                    if self.command=='GET':return self.success(jobs.get(ident))
                    if self.command=='DELETE':return self.success(jobs.cancel(ident))
                    raise ServiceError('METHOD_NOT_ALLOWED','Use GET or DELETE',405)
                if route.startswith('/api/'):raise ServiceError('NOT_FOUND','Unknown API route',404)
                if self.command not in ('GET','HEAD'):raise ServiceError('METHOD_NOT_ALLOWED','Use GET',405)
                if route in ('/','/sequential.html'):route='/index.html'
                name=route.lstrip('/')
                if '..' in name.split('/') or '\\' in name:raise ServiceError('NOT_FOUND','Unknown resource',404)
                if name=='index.html' or name.startswith('assets/'):
                    file=(root/'dist'/name).resolve()
                    if not file.is_relative_to(root/'dist') or file.suffix not in ('.html','.js','.css','.png','.svg'):
                        raise ServiceError('NOT_FOUND','Unknown built asset',404)
                elif name in LEGACY or ('/' not in name and name.endswith('.md')) or (name.startswith('examples/') and name.endswith('.json') and '/' not in name[len('examples/'):]) or (name.startswith('docs/') and Path(name).suffix in ('.md','.json','.csv','.npz','.png')):file=root/name
                else:raise ServiceError('NOT_FOUND','Unknown resource',404)
                content=mimetypes.guess_type(file.name)[0] or 'application/octet-stream'
                return self.send_data(200,file.read_bytes(),content+('; charset=utf-8' if content.startswith('text/') or file.suffix in ('.js','.json') else ''))
            except ServiceError as exc:
                self.close_connection=True;self.send_data(exc.status,dict(ok=False,error=dict(code=exc.code,message=str(exc))))
            except FileNotFoundError:self.send_data(404,dict(ok=False,error=dict(code='NOT_FOUND',message='Resource not found')))
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as exc:self.send_data(500,dict(ok=False,error=dict(code='SERVICE_ERROR',message=str(exc))))
        do_GET=dispatch;do_POST=dispatch;do_DELETE=dispatch;do_HEAD=dispatch
    try:server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    except BaseException:jobs.close();raise
    server.daemon_threads=True;server.jobs=jobs
    return server


def serve(root,port=8765,**job_options):
    server=create_server(root,port,**job_options)
    print(json.dumps(dict(url=f'http://127.0.0.1:{server.server_address[1]}/',service='ope-python')),flush=True)
    try:server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:pass
    finally:server.jobs.close();server.server_close()
