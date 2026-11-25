import json,subprocess,unittest
import sys
from pathlib import Path
from ope_optics.execution import request,digest,options,validate
from ope_optics.workflow import compensate

ROOT=Path(__file__).resolve().parents[2]
class ExecutionTests(unittest.TestCase):
    def test_legacy_compensate_cli_flags_share_effective_options(self):
        from contextlib import redirect_stdout,redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from ope_optics.cli import main
        path=str(ROOT/'python_backend/examples/sequential_singlet.json')
        for source in ([path],['--prescription',path]):
            with patch('ope_optics.api_cli.calculation',return_value={'validated':True})as call,redirect_stdout(StringIO()):
                self.assertEqual(main(['compensate',*source,'--grid','5','--iterations','1','--method','scipy-lbfgs']),0)
                self.assertEqual(call.call_args.args[2],dict(grid_size=5,max_iterations=1,method='scipy-lbfgs'))
        with patch('ope_optics.api_cli.calculation')as call,redirect_stderr(StringIO()):
            self.assertEqual(main(['compensate',path,'--grid','5','--options','{"grid_size":7}']),2)
            call.assert_not_called()

    def test_cross_language_identity_and_options(self):
        cases=[request('compensate',{'x':1.0,'波长':.19335,'z':-0.0},{'grid_size':9}),request('wave',{'a':[True,None,1e-8,'😀'],'😀':0,'\ue000':1},{'stop_after':2})]
        script="const p=require('./execution-protocol.js');let s='';process.stdin.on('data',b=>s+=b);process.stdin.on('end',async()=>console.log(JSON.stringify(await Promise.all(JSON.parse(s).map(p.digest)))));"
        result=subprocess.run(['node','-e',script],cwd=ROOT,input=json.dumps(cases),text=True,capture_output=True,check=True)
        self.assertEqual(json.loads(result.stdout),[digest(c)for c in cases])
        self.assertEqual(digest({'a':1,'b':-0.}),digest({'b':0,'a':1.}))
        self.assertNotEqual(digest(cases[0]),digest(request('compensate',cases[0]['document'],{'grid_size':11})))
        self.assertEqual(options('compensate',{'grid_size':9.0})['grid_size'],9)
        for bad in [{'grid_size':8},{'grid_size':'9'},{'max_iterations':True},{'unknown':1}]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):options('compensate',bad)

    def test_shared_shape_validation(self):
        d=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'));validate(d,'sequentialDocument')
        d['system']['surfaces'][0]['rotation_deg']=['0',0,0]
        with self.assertRaises(ValueError):validate(d,'sequentialDocument')

    def test_portable_selfcheck_does_not_need_torch_or_node(self):
        code="import json,sys;from ope_optics.selfcheck import run;r=run();assert 'torch'not in sys.modules;print(json.dumps(r))"
        p=subprocess.run([sys.executable,'-c',code],text=True,capture_output=True,check=True)
        self.assertEqual(json.loads(p.stdout)['status'],'PASS')

    def test_completion_is_separate_from_gradient_convergence(self):
        d=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'));d['analysis'].update(grid_size=5,rings=1)
        for method in ('torch-lbfgs','scipy-lbfgs'):
            with self.subTest(method=method):
                r=compensate(d,{'grid_size':5,'max_iterations':1,'method':method});c=r['convergence'];self.assertEqual(r['execution_status'],'completed')
                self.assertEqual(c['converged'],r['gradient_max']<=c['tolerance']);self.assertFalse(c['converged'])
                self.assertEqual(r['execution']['request']['options']['max_iterations'],1)
                self.assertEqual(r['execution']['request_sha256'],digest(r['execution']['request']))

if __name__=='__main__':unittest.main()
