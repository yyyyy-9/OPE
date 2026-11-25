"""Real loopback requests and real subprocess lifecycle; no external software."""
from pathlib import Path
import http.client,json,threading,time,unittest
from ope_optics.service import create_server,Jobs
from ope_optics.workflow import analyze

ROOT=Path(__file__).resolve().parents[2]

def wait(jobs,ident,seconds=20):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        state=jobs.get(ident)
        if state['state'] not in ('queued','running'):return state
        time.sleep(.03)
    raise AssertionError('Worker did not reach a terminal state')


class ServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=create_server(ROOT,0);cls.port=cls.server.server_address[1]
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.doc=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'))
        cls.doc['analysis'].update(grid_size=5,rings=1)
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.jobs.close();cls.server.server_close();cls.thread.join()
    def http(self,path,method='GET',value=None,headers=None):
        connection=http.client.HTTPConnection('127.0.0.1',self.port,timeout=10)
        payload=None if value is None else json.dumps(value)
        connection.request(method,path,payload,headers or ({'Content-Type':'application/json'} if payload is not None else {}))
        response=connection.getresponse();body=response.read();status=response.status;connection.close()
        return status,body
    def test_static_health_and_origin(self):
        status,body=self.http('/api/v1/sequential/health');self.assertEqual(status,200);self.assertEqual(json.loads(body)['data']['service'],'ope-python')
        self.assertEqual(self.http('/sequential.html')[0],200)
        for route in ['/frontend/sequential.ts','/.git/HEAD','/%2e%2e/README.md','/WAVE_OPTICS_PLAN.md']:
            self.assertEqual(self.http(route)[0],404)
        self.assertEqual(self.http('/api/v1/health',headers={'Origin':'https://example.com'})[0],403)
        self.assertEqual(self.http('/api/v1/health',headers={'Host':'evil.example'})[0],403)
    def test_job_matches_shared_workflow(self):
        status,body=self.http('/api/v1/sequential/jobs','POST',dict(operation='analyze',document=self.doc,revision=7))
        self.assertEqual(status,202);job=json.loads(body)['data'];actual=wait(self.server.jobs,job['id'])
        self.assertEqual(actual['state'],'completed');self.assertEqual(actual['revision'],7)
        expected=analyze(self.doc);record=actual['result'].pop('execution');expected_record=expected.pop('execution')
        self.assertEqual(actual['result'],expected);self.assertEqual(record['request_sha256'],expected_record['request_sha256'])
        self.assertEqual(actual['request_sha256'],record['request_sha256'])
        self.assertEqual(len(actual['input_sha256']),64)
    def test_cancellation_and_queue_recovery(self):
        jobs=self.server.jobs
        a=jobs.create(dict(operation='compensate',document=self.doc,options=dict(max_iterations=120,grid_size=25)))
        b=jobs.create(dict(operation='analyze',document=self.doc));jobs.cancel(a['id']);jobs.cancel(b['id'])
        time.sleep(.1)
        for job in [a,b]:
            result=jobs.get(job['id']);self.assertEqual(result['state'],'cancelled');self.assertNotIn('result',result)
        c=jobs.create(dict(operation='analyze',document=self.doc));self.assertEqual(wait(jobs,c['id'])['state'],'completed')
    def test_request_identity_covers_options(self):
        a=self.server.jobs.create(dict(operation='compensate',document=self.doc,options=dict(grid_size=5,max_iterations=1)))
        b=self.server.jobs.create(dict(operation='compensate',document=self.doc,options=dict(grid_size=7,max_iterations=1)))
        self.server.jobs.cancel(a['id']);self.server.jobs.cancel(b['id'])
        self.assertEqual(a['input_sha256'],b['input_sha256']);self.assertNotEqual(a['request_sha256'],b['request_sha256'])
    def test_http_rejects_bad_requests(self):
        route='/api/v1/sequential/jobs'
        for request in [dict(operation='bad',document=self.doc),dict(operation='analyze',document=[]),dict(operation='analyze',document=self.doc,revision=False)]:
            self.assertEqual(self.http(route,'POST',request)[0],400)
        self.assertEqual(self.http(route,'POST',{},headers={'Content-Type':'text/plain'})[0],415)
    def test_worker_failure_does_not_publish_a_result(self):
        job=self.server.jobs.create(dict(operation='analyze',document={'system':{}}));state=wait(self.server.jobs,job['id'])
        self.assertEqual(state['state'],'failed');self.assertEqual(state['error']['code'],'COMPUTE_FAILED');self.assertNotIn('result',state)
    def test_unified_scene_and_wave_jobs_match_headless_dispatcher(self):
        from ope_optics.api import execute,examples
        for op,doc,opt in [('trace',examples('singlet'),{'detail':'display'}),('wave',examples('doe'),{'stop_after':1})]:
            job=self.server.jobs.create(dict(operation=op,document=doc,options=opt));actual=wait(self.server.jobs,job['id'])
            self.assertEqual(actual['state'],'completed',actual.get('error'));r=actual['result'];record=r.pop('execution');e=execute(op,doc,opt);expected=e.pop('execution');self.assertEqual(record['request_sha256'],expected['request_sha256']);self.assertEqual(r,e)
    def test_scene_catalog_geometry_and_validation_routes(self):
        from ope_optics.api import examples
        for route in ['/api/v1/examples/nonsequential','/api/v1/examples/nonsequential/singlet','/api/v1/openapi.json','/openapi.json']:
            self.assertEqual(self.http(route)[0],200)
        self.assertEqual(self.http('/api/v1/geometry','POST',dict(document=examples('singlet')))[0],200)
        s=examples('singlet');s['source']['width_mm']=-1
        self.assertEqual(self.http('/api/v1/validate','POST',dict(document=s))[0],400)

    def test_physical_project_import_trace_and_csv_share_the_model(self):
        from ope_optics.optical_model import import_model
        from ope_optics.api import execute
        m=import_model(self.doc);project=dict(schema='ope-optical-project-v1',name='test',active_model_id=m['id'],models=[m])
        status,body=self.http('/api/v1/model','POST',dict(document=project));self.assertEqual(status,200)
        self.assertEqual(json.loads(body)['data']['model'],m)
        job=self.server.jobs.create(dict(operation='trace',document=project,options=dict(detail='display')));state=wait(self.server.jobs,job['id'])
        self.assertEqual(state['state'],'completed',state.get('error'));result=state['result']
        expected=execute('trace',m,dict(detail='display'));self.assertEqual(result['hits'],expected['hits'])
        self.assertEqual(result['execution']['request']['document'],project)
        status,body=self.http('/api/v1/export','POST',dict(result=result,kind='hits'));self.assertEqual(status,200)
        self.assertIn('wavelength_nm',json.loads(body)['data']['content'])

    def test_performance_job_records_complete_effective_options(self):
        from ope_optics.optical_model import import_model
        m=import_model(self.doc);job=self.server.jobs.create(dict(operation='performance',document=m,options=dict(grid_size=9,fft_size=64,defocus_samples=5)))
        state=wait(self.server.jobs,job['id']);self.assertEqual(state['state'],'completed',state.get('error'))
        self.assertEqual(state['result']['schema'],'ope-performance-v1');self.assertEqual(state['result']['execution']['request']['options']['fft_size'],64)
    def test_scanning_task_uses_same_input_and_detector(self):
        from ope_optics.api import execute,examples
        s=examples('fp_line');s['analysis'].update(scan_samples=5,scan_span_pm=1)
        job=self.server.jobs.create(dict(operation='scan',document=s,options=dict(detector_id='detector')));state=wait(self.server.jobs,job['id']);self.assertEqual(state['state'],'completed',state.get('error'));r=state['result'];r.pop('execution');e=execute('scan',s,dict(detector_id='detector'));e.pop('execution');self.assertEqual(r,e)
    def test_cancelled_queue_entries_can_be_evicted_without_stalling(self):
        jobs=Jobs(ROOT,max_retained=5)
        try:
            active=jobs.create(dict(operation='compensate',document=self.doc,options=dict(max_iterations=120,grid_size=25)))
            for _ in range(18):
                pending=jobs.create(dict(operation='analyze',document=self.doc));jobs.cancel(pending['id'])
            jobs.cancel(active['id']);last=jobs.create(dict(operation='analyze',document=self.doc))
            self.assertEqual(wait(jobs,last['id'])['state'],'completed')
        finally:jobs.close()
    def test_timeout_and_output_limit(self):
        for options,code in [(dict(timeout=.001),'TIMEOUT'),(dict(max_result_bytes=32),'RESULT_TOO_LARGE')]:
            jobs=Jobs(ROOT,**options)
            try:
                job=jobs.create(dict(operation='analyze',document=self.doc));state=wait(jobs,job['id'])
                self.assertEqual(state['state'],'failed');self.assertEqual(state['error']['code'],code);self.assertNotIn('result',state)
            finally:jobs.close()
    def test_persistent_worker_reuses_live_process_and_recovers_after_cancel(self):
        jobs=Jobs(ROOT)
        try:
            first=jobs.create(dict(operation='analyze',document=self.doc));self.assertEqual(wait(jobs,first['id'])['state'],'completed')
            pid_before=jobs._worker.proc.pid
            second=jobs.create(dict(operation='analyze',document=self.doc));self.assertEqual(wait(jobs,second['id'])['state'],'completed')
            self.assertEqual(jobs._worker.proc.pid,pid_before)
            long_job=jobs.create(dict(operation='compensate',document=self.doc,options=dict(max_iterations=120,grid_size=25)))
            time.sleep(.05);jobs.cancel(long_job['id'])
            third=jobs.create(dict(operation='analyze',document=self.doc));self.assertEqual(wait(jobs,third['id'])['state'],'completed')
            self.assertNotEqual(jobs._worker.proc.pid,pid_before)
        finally:jobs.close()

    def test_examples_endpoint_filters_missing_validation_prescriptions(self):
        import shutil, tempfile
        from urllib.error import HTTPError
        from urllib.request import urlopen
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            ex_dir = tmp_root / 'python_backend' / 'examples'
            ex_dir.mkdir(parents=True, exist_ok=True)
            for name in ('refractive_demo.json', 'sequential_singlet.json'):
                shutil.copy2(ROOT / 'python_backend' / 'examples' / name, ex_dir / name)
            srv = create_server(tmp_root, 0)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f'http://127.0.0.1:{srv.server_address[1]}'
                with urlopen(base + '/api/v1/examples') as r:
                    self.assertEqual(r.status, 200)
                    listed = json.loads(r.read().decode('utf-8'))['data']
                ids = [item['id'] for item in listed]
                self.assertEqual(ids, ['refractive', 'singlet'])
                for ident in ids:
                    with urlopen(f'{base}/api/v1/examples/{ident}') as r:
                        self.assertEqual(r.status, 200)
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(base + '/api/v1/examples/missing_example')
                self.assertEqual(ctx.exception.code, 404)
            finally:
                srv.shutdown()
                srv.jobs.close()
                srv.server_close()


if __name__=='__main__':unittest.main()
