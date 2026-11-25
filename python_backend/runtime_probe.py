"""Small startup probe. JSON on stdout; no installation or environment changes."""
import json,re,sys
from pathlib import Path


def main():
    info=dict(ok=False,python=sys.executable,python_version=list(sys.version_info[:3]))
    try:
        if '--setup'in sys.argv:
            if sys.version_info[:2]!=(3,13):raise RuntimeError('The pinned CPU installer requires Python 3.13')
            info['ok']=True
            print(json.dumps(info,ensure_ascii=True),flush=True)
            return 0
        if sys.version_info<(3,11):raise RuntimeError('Python 3.11 or newer is required')
        import numpy,scipy
        for name,module,minimum in [('NumPy',numpy,(2,0)),('SciPy',scipy,(1,14))]:
            version=tuple(int(n)for n in re.findall(r'\d+',module.__version__)[:2])
            if version<minimum:raise RuntimeError(name+' '+module.__version__+' is older than the supported minimum '+'.'.join(map(str,minimum)))
        source=Path(__file__).resolve().parent/'src'
        sys.path.insert(0,str(source))
        import ope_optics
        info.update(ok=True,numpy=numpy.__version__,scipy=scipy.__version__,ope_optics=ope_optics.__version__)
        from ope_optics.runtime import environment_identity,capabilities
        info.update(capabilities() if '--capabilities' in sys.argv else environment_identity())
        info['python_version']=list(sys.version_info[:3])
    except Exception as exc:
        info.update(error_type=type(exc).__name__,error=str(exc))
    print(json.dumps(info,ensure_ascii=True),flush=True)
    return 0 if info['ok']else 1


if __name__=='__main__':sys.exit(main())
