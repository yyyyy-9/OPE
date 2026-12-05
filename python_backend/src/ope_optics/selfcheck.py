"""Small distributable checks with analytic/frozen references, independent of GUI."""
from pathlib import Path
import argparse,importlib.util,json,sys
import numpy as np
from . import __version__
from .models import Surface,System,Rays
from .core import trace
from .execution import request,digest,options

def run(app_root=None,references=False):
    rows=[]
    def check(name,fn):
        try:rows.append(dict(name=name,status='PASS',**fn()))
        except Exception as exc:rows.append(dict(name=name,status='FAIL',error=str(exc)))
    def slab():
        system=System((Surface('front',origin_mm=(0,0,10),n_after=1.5),Surface('back',origin_mm=(0,0,20),n_before=1.5),Surface('ccd','detector',(0,0,30))))
        sine=.1;c0=np.sqrt(1-sine*sine);sg=sine/1.5;cg=np.sqrt(1-sg*sg)
        result=trace(system,Rays(np.array([[0.,0,0],[1.,0,0]]),np.array([[sine,0,c0]]*2)))
        expected_x=np.array([0.,1.])+20*sine/c0+10*sg/cg;expected_opl=20/c0+15/cg
        position=float(abs(result.position_mm[:,0]-expected_x).max());opl=float(abs(result.opl_mm-expected_opl).max())
        if not result.valid.all()or position>1e-10 or opl>1e-10:raise ArithmeticError('Plane-parallel slab analytic mismatch')
        return dict(position_error_mm=position,opl_error_mm=opl,reference='closed-form Snell plane-parallel slab')
    def identity():
        # Freeze the original explicit request bytes independently of evolving solver defaults.
        r=dict(schema='ope-execution-v1',operation='compensate',document={'x':1.,'wavelength_nm':193.35,'zero':-0.},
               options=dict(grid_size=9,max_iterations=35,regularization=1e-8,method='torch-lbfgs'))
        expected='a0c876731a0834518d9b90e9c437e1561cb55fd4a4f71246deb29da65c50c14c'
        if digest(r)!=expected:raise ValueError('Cross-language protocol golden vector changed')
        if digest(r)==digest(dict(r,options=dict(r['options'],grid_size=11))):raise ValueError('Options missing from identity')
        try:options('compensate',{'grid_size':'9'})
        except ValueError:pass
        else:raise ValueError('Non-numeric option was accepted')
        return dict(canonicalization='ope-binary64-tree-v1',request_sha256=expected,reference='fixed Python/Node cross-checked protocol vector')
    def branching():
        from .api import examples,execute
        from .scene import CATALOG
        scene=examples('singlet');scene['source'].update(samples_x=1,samples_y=1)
        scene['settings'].update(min_relative_weight=1e-12,max_events=100)
        scene['components']=[dict(id='plate',name='plate',type='plate',enabled=True,position=[0,0,10],rotation=[0,0,0],params=dict(material='custom',index=1.5,thickness_mm=5)),dict(id='detector',name='detector',type='detector',enabled=True,position=[0,0,30],rotation=[0,0,0],params={})]
        result=execute('trace',scene,{'detail':'summary'})['results'];err=abs(result['detector']['weight']-12/13)
        if err>1e-11 or abs(result['budget']['closure_error'])>1e-11:raise ArithmeticError('Incoherent slab reflection series mismatch')
        return dict(transmission_error=err,reference='analytic sum T=(1-R)/(1+R), R=0.04')
    def wave():
        from .scalar import compute
        config=dict(schema='ope-wave-v1',lambda_nm=532,grid=dict(nx=8,ny=8,dx_mm=.01,dy_mm=.01),source=dict(kind='plane'),stages=[dict(id='far',type='propagate',method='fraunhofer',z_mm=1000)])
        r=compute(config);error=abs(r['metrics']['power']-1.)
        if error>1e-12:raise ArithmeticError('Fraunhofer discrete power mismatch')
        return dict(power_error=error,reference='discrete Parseval with physical far-field sampling')
    check('analytic_parallel_slab',slab);check('request_contract_and_identity',identity);check('analytic_nonsequential_slab',branching);check('scalar_discrete_power',wave)
    if references:
        def contracts():
            from importlib.resources import files
            pkg=files('ope_optics')
            schemas={}
            for sname in ('execution.schema.json','model_contract.json','scene_catalog.json'):
                parsed=json.loads(pkg.joinpath(sname).read_text(encoding='utf-8'))
                schemas[sname]=parsed.get('schema',parsed.get('protocol','ok'))
            root=Path(app_root or Path.cwd())
            for ex_rel in ('python_backend/examples/agent_singlet.json','python_backend/examples/agent_splitter.json'):
                ex_path=root/ex_rel
                if ex_path.is_file():
                    ex_doc=json.loads(ex_path.read_text(encoding='utf-8'))
                    if ex_doc.get('schema')!='ope-optical-model-v1':raise ValueError('Unexpected example schema: '+ex_rel)
            return dict(contracts=schemas,reference='embedded schema contracts and bundled synthetic models')
        check('contract_and_example_integrity',contracts)
    return dict(schema='ope-selfcheck-v1',status='PASS'if all(r['status']=='PASS'for r in rows)else'FAIL',backend_version=__version__,checks=rows,
        scope='Analytic optical invariants, cross-language request digest vector, and embedded schema contract checks.')

def main(argv=None):
    from .api_cli import write
    p=argparse.ArgumentParser();p.add_argument('--app-root',type=Path,default=Path.cwd());p.add_argument('--references',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--force',action='store_true');a=p.parse_args(argv);result=run(a.app_root,a.references)
    text=json.dumps(result,indent=2)
    if a.out:write(a.out,text+'\n',a.force)
    print(text);return 0 if result['status']=='PASS'else 2

if __name__=='__main__':sys.exit(main())
