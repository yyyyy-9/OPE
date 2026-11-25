import copy,json,unittest
from pathlib import Path
import numpy as np
from ope_optics.api import execute,examples
from ope_optics.scene import compile_scene,CATALOG,DEFAULTS
from ope_optics.nonsequential import evaluate,source_rays,trace_document
from ope_optics.illumination import sequential_source
from ope_optics.workflow import prepare_document,field_rays
from ope_optics.core import trace
from ope_optics.runtime import environment_identity

ROOT=Path(__file__).resolve().parents[1]

class SharedWorkbenchTest(unittest.TestCase):
    def document(self):return json.loads((ROOT/'examples/sequential_singlet.json').read_text(encoding='utf-8'))

    def test_common_source_preserves_legacy_sequential_analysis(self):
        original=self.document();original['analysis'].update(grid_size=5,rings=2)
        changed=copy.deepcopy(original);changed['source']=sequential_source(changed);changed.pop('fields',None)
        a=execute('analyze',original);b=execute('analyze',changed)
        for x,y in zip(a['analyses'],b['analyses']):
            self.assertEqual(x['received_rays'],y['received_rays'])
            np.testing.assert_allclose(x['spot_xy_mm'],y['spot_xy_mm'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(x['wavefront']['opd_nm'],y['wavefront']['opd_nm'],atol=1e-7,rtol=0)

    def test_same_prescription_same_rays_two_schedulers(self):
        document=self.document();document['analysis']['rings']=2;document['source']=sequential_source(document)
        prepared,system=prepare_document(document);result=execute('trace',document,dict(detail='full'))
        expected={};start=0
        for field in prepared['fields']:
            rays=field_rays(field,2,prepared['analysis']['object_cone_rad']);traced=trace(system,rays,strict=False)
            for j,valid in enumerate(traced.valid):
                if valid:expected[start+j+1]=(traced.position_mm[j],traced.opl_mm[j])
            start+=len(traced.valid)
        actual={r['source_id']:r for r in result['results']['rays']if r['hit']}
        self.assertEqual(set(actual),set(expected))
        for ident,(point,opl)in expected.items():
            np.testing.assert_allclose(actual[ident]['p'],point,atol=2e-10,rtol=0)
            self.assertAlmostEqual(actual[ident]['optical_path_mm'],opl,places=9)
        self.assertEqual(result['execution']['request']['document'],document)

    def test_sequential_route_keeps_singlet_geometry_and_primary_hits(self):
        scene=examples('singlet');normal=trace_document(scene,'display');route=normal['results']['routes'][0]
        fixed=copy.deepcopy(scene);fixed['settings'].update(propagation='sequence',sequence=route['sequence']);ordered=trace_document(fixed,'display')
        self.assertEqual(scene['components'],fixed['components']);self.assertEqual(scene['source'],fixed['source'])
        primary=next(r for r in normal['results']['routes']if r['sequence']==route['sequence'])
        self.assertEqual(ordered['results']['counts']['received'],primary['count'])
        self.assertAlmostEqual(ordered['results']['budget']['detected'],primary['weight'],places=12)
        self.assertAlmostEqual(ordered['results']['budget']['closure_error'],0.,places=12)

    def test_reflected_splitter_route_keeps_power_and_direction(self):
        scene=copy.deepcopy(examples('singlet'));scene['source'].update(samples_x=1,samples_y=1,width_mm=.1,height_mm=.1)
        def component(typ,ident,position,rotation,params):return dict(id=ident,name=ident,type=typ,enabled=True,position=position,rotation=rotation,params={**copy.deepcopy(DEFAULTS[typ]),**params})
        scene['components']=[component('splitter','bs',[0,0,20],[0,45,0],dict(reflectance=.4,transmittance=.6)),component('detector','T',[0,0,40],[0,0,0],{}),component('detector','R',[-20,0,20],[0,90,0],{})]
        scene['analysis']['detector_id']='T';normal=trace_document(scene,'display');route=next(r for r in normal['results']['routes']if r['detector_id']=='R')
        scene['settings'].update(propagation='sequence',sequence=route['sequence']);ordered=trace_document(scene,'display')
        hit=ordered['results']['detector_hits'][0];self.assertEqual(hit['detector_id'],'R');self.assertAlmostEqual(hit['weight'],.4)
        np.testing.assert_allclose(hit['k'],[-1,0,0],atol=1e-14)
        self.assertAlmostEqual(ordered['results']['budget']['closure_error'],0.,places=12)

    def test_multifield_sources_and_explicit_wavelengths(self):
        scene=examples('singlet');scene['source']['wavelengths_nm']=[540.,560.]
        scene['source']['fields']=[dict(id='view_'+str(i),offset_mm=[0.,i*.1,0.],tilt_deg=[0.,i*.05],weight=1.)for i in range(5)]
        native=evaluate(scene);rays=source_rays(native['model'])
        self.assertEqual({r['field_index']for r in rays},set(range(5)));self.assertEqual({r['lambda_nm']for r in rays},{540.,560.})
        self.assertAlmostEqual(sum(r['weight']for r in rays),1.,places=12)
        self.assertGreater(len(native['detectorHits']),0)

    def test_virtual_glass_and_higher_orders_not_silently_dropped(self):
        for case in ('negative','asphere'):
            doc=self.document()
            if case=='negative':doc['system']['surfaces'][1]['origin_mm'][2]=145
            else:doc['system']['surfaces'][0]['asphere']=[0,0,0,0,1e-25]
            before=copy.deepcopy(doc)
            with self.assertRaises(ValueError):execute('trace',doc,dict(detail='summary'))
            self.assertEqual(doc,before)

    def test_geometry_preview_is_available_without_ray_calculation(self):
        result=execute('geometry',self.document())
        self.assertEqual(len(result['geometry']),3)
        self.assertNotIn('analyses',result)

    def test_runtime_identity_contains_executable_and_packages(self):
        info=environment_identity();self.assertTrue(Path(info['python']).is_file());self.assertEqual(len(info['runtime_id']),64)
        self.assertIn('torch',info['packages'])

    def test_circular_detector_aperture_survives_geometry_adapter(self):
        from ope_optics.model_bridge import scene_from_sequential
        doc=self.document();model=compile_scene(scene_from_sequential(doc));detector=model['by_id']['detector']
        self.assertTrue(detector.stages[0]['circle'])
        self.assertIsNone(detector.hit(np.array([10.,10.,280.]),np.array([0.,0.,1.])))
        self.assertIsNotNone(detector.hit(np.array([10.,0.,280.]),np.array([0.,0.,1.])))

    def test_invalid_field_definition_is_rejected(self):
        for malformed in [[dict(id='f',offset_mm=[0,0],tilt_deg=[0,0],weight=1)],[dict(id='f',offset_mm=[0,0,0],tilt_deg=[0,0],weight=False)]]:
            scene=examples('singlet');scene['source']['fields']=malformed
            with self.assertRaises(ValueError):execute('trace',scene)

    def test_independent_fields_do_not_become_one_coherent_mode(self):
        scene=examples('ray_wave');scene['source']['fields']=[dict(id='f'+str(i),offset_mm=[0,0,0],tilt_deg=[0,0],weight=1)for i in range(2)]
        with self.assertRaisesRegex(ValueError,'independent fields'):execute('wave',scene)

    def test_route_ends_at_a_nonabsorbing_detector(self):
        scene=examples('singlet');scene['source'].update(samples_x=1,samples_y=1)
        detector=copy.deepcopy(scene['components'][-1]);detector['position']=[0,0,20];detector['id']='monitor';detector['params']['absorb']=False
        final=copy.deepcopy(detector);final['id']='last';final['position']=[0,0,40];final['params']['absorb']=True
        scene['components']=[detector,final];scene['analysis']['detector_id']='last'
        result=trace_document(scene,'display');routes={r['detector_id']:r for r in result['results']['routes']}
        self.assertEqual(len(routes['monitor']['sequence']),1);self.assertEqual(len(routes['last']['sequence']),2)
        self.assertEqual(routes['monitor']['count'],1);self.assertAlmostEqual(routes['monitor']['weight'],1.)

if __name__=='__main__':unittest.main()
