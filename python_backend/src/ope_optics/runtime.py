"""Local runtime identity and optional capabilities; no optical calculations."""
from pathlib import Path
from functools import lru_cache
import hashlib,importlib.metadata,json,sys

def environment_identity():
    versions={}
    for name in ('numpy','scipy','torch'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    record=dict(python=str(Path(sys.executable).resolve()),python_version=sys.version.split()[0],packages=versions)
    record['runtime_id']=hashlib.sha256(json.dumps(record,sort_keys=True).encode('utf-8')).hexdigest()
    return record

@lru_cache(maxsize=1)
def capabilities():
    record=environment_identity()
    from . import __version__
    from .conventions import CONTRACT
    from .execution import digest
    record.update(backend_version=__version__,physical_contract_sha256=digest(CONTRACT))
    try:
        import torch
        # Import alone is insufficient if the installed binary cannot execute.
        value=torch.tensor([1.0],dtype=torch.float64,device='cpu',requires_grad=True)
        (value.square().sum()).backward()
        record['torch']=dict(available=True,version=torch.__version__,device='cpu',float64_gradient=bool(value.grad[0]==2))
    except Exception as exc:
        record['torch']=dict(available=False,error=type(exc).__name__+': '+str(exc))
    return record
