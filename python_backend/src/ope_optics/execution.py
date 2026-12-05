"""Shared request schema, identity and execution metadata; no optical formulas."""
from importlib.resources import files
import functools,hashlib,json,math,struct,sys,time
from . import __version__
SCHEMA=json.loads(files(__package__).joinpath('execution.schema.json').read_text(encoding='utf-8'))
SCHEMA['$defs'].update(json.loads(files(__package__).joinpath('model_contract.json').read_text(encoding='utf-8'))['$defs'])

@functools.lru_cache(maxsize=1)
def backend_fingerprint():
    root=files(__package__);items=sorted((p for p in root.iterdir()if p.name.endswith(('.py','.json'))),key=lambda p:p.name)
    return hashlib.sha256(b''.join(p.name.encode('utf-8')+p.read_bytes()for p in items)).hexdigest()

def validate(value,rule=None,path='$'):
    rule=SCHEMA if rule is None else SCHEMA['$defs'][rule] if isinstance(rule,str) else rule
    if '$ref'in rule:rule=SCHEMA['$defs'][rule['$ref'].split('/')[-1]]
    if 'const'in rule and value!=rule['const']:raise ValueError(path+': unexpected constant')
    if 'enum'in rule and value not in rule['enum']:raise ValueError(path+': unsupported value')
    kind=rule.get('type')
    if kind=='object':
        if not isinstance(value,dict):raise ValueError(path+': expected object')
        for key in rule.get('required',[]):
            if key not in value:raise ValueError(path+': missing '+key)
        for key,item in value.items():
            if key in rule.get('properties',{}):validate(item,rule['properties'][key],path+'.'+key)
            elif rule.get('additionalProperties')is False:raise ValueError(path+': unknown '+key)
    elif kind=='array':
        if not isinstance(value,list) or not rule.get('minItems',0)<=len(value)<=rule.get('maxItems',math.inf):raise ValueError(path+': invalid array')
        if 'items'in rule:
            for i,item in enumerate(value):validate(item,rule['items'],path+f'[{i}]')
    elif kind in ('number','integer'):
        if type(value)not in (int,float) or not math.isfinite(value) or kind=='integer' and int(value)!=value or not rule.get('minimum',-math.inf)<=value<=rule.get('maximum',math.inf) or 'exclusiveMinimum'in rule and value<=rule['exclusiveMinimum'] or rule.get('multipleOf') and (value-rule.get('x-offset',0))%rule['multipleOf']!=0:raise ValueError(path+': invalid number')
    elif kind=='boolean' and type(value)is not bool:raise ValueError(path+': expected boolean')
    elif kind=='string' and (not isinstance(value,str) or len(value)<rule.get('minLength',0)):raise ValueError(path+': invalid string')

def options(operation,raw=None):
    if operation not in SCHEMA['x-operations']:raise ValueError('Unknown operation')
    rule=SCHEMA['$defs'][SCHEMA['x-operations'][operation]];raw={} if raw is None else raw;validate(raw,rule,'options');out=dict(raw)
    legacy=rule['x-legacy-options'] if operation=='compensate' and raw.get('basis')=='legacy8' else None
    for key,value in rule['properties'].items():
        if legacy and key not in legacy:continue
        if key in out and value.get('type')=='integer':out[key]=int(out[key])
        if key not in out and 'default'in value:out[key]=value['default']
    return out

def request(operation,document,raw=None):
    if operation=='performance' and isinstance(document,dict) and document.get('schema') in ('ope-optical-model-v1','ope-optical-project-v1'):
        from .optical_model import project_model
        saved=project_model(document).get('analysis',{}).get('performance_options',{})
        raw={**saved,**(raw or {})}
    r=dict(schema='ope-execution-v1',operation=operation,document=json.loads(json.dumps(document,allow_nan=False)),options=options(operation,raw));validate(r);return r

def canonical(value):
    if value is None:return ['null']
    if type(value)is bool:return ['boolean',value]
    if type(value)in(int,float):
        if not math.isfinite(value):raise ValueError('Non-finite identity input')
        return ['number',struct.pack('>d',float(value)if value else 0.).hex()]
    if isinstance(value,str):value.encode('utf-8');return ['string',value]
    if isinstance(value,list):return ['array',[canonical(v)for v in value]]
    if isinstance(value,dict):return ['object',[[canonical(k)[1],canonical(value[k])]for k in sorted(value)]]
    raise ValueError('Identity requires JSON values')

def digest(value):return hashlib.sha256(json.dumps(canonical(value),ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()

def recorded(operation):
    """Retain exact input/options plus a digest, independent of GUI/job IDs."""
    def decorator(fn):
        @functools.wraps(fn)
        def wrapped(document,*args,**kwargs):
            if operation=='compensate':
                raw=args[0] if args else kwargs.get('options')
            else:
                raw=kwargs.pop('options',{}) if 'options' in kwargs and 'options' not in fn.__code__.co_varnames[:fn.__code__.co_argcount] else kwargs.get('options',{})
            descriptor=request(operation,document,raw);source_hash=backend_fingerprint();start=time.perf_counter()
            if operation=='compensate':
                progress=args[1]if len(args)>1 else kwargs.get('progress');result=fn(descriptor['document'],descriptor['options'],progress)
            else:result=fn(descriptor['document'],*args,**kwargs)
            import numpy,scipy
            result['execution']=dict(schema='ope-execution-record-v1',state='completed',request=descriptor,request_sha256=digest(descriptor),canonicalization='ope-binary64-tree-v1',
                backend=dict(name=result.get('backend','python-cpu'),version=__version__,source_sha256=source_hash,python=sys.version.split()[0],numpy=numpy.__version__,scipy=scipy.__version__),elapsed_s=time.perf_counter()-start)
            if operation=='compensate' and 'torch' in sys.modules:result['execution']['backend']['torch']=sys.modules['torch'].__version__
            return result
        return wrapped
    return decorator
