import copy,json,unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
from ope_optics.optical_model import import_model,native_document,physical_scene,describe,normalize
from ope_optics.api import execute,examples
from ope_optics.io import system_from_dict
from ope_optics.execution import digest,request

ROOT=Path(__file__).resolve().parents[2]

class OpticalModelTests(unittest.TestCase):
    def setUp(self):
        self.doc=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'))

    def test_interface_material_references_are_shared_and_not_n_copies(self):
        m=import_model(self.doc);self.assertEqual(m['elements'][0]['parameters']['interaction']['medium_after'],m['elements'][1]['parameters']['interaction']['medium_before'])
        medium=m['elements'][0]['parameters']['interaction']['medium_after'];m['media'][medium]['index']=1.6
        native=native_document(m)['system']['surfaces']
        self.assertEqual(native[0]['n_after'],1.6);self.assertEqual(native[1]['n_before'],1.6)

    def test_canonical_cli_patch_does_not_rebuild_the_optical_model(self):
        from ope_optics.api_cli import patch
        m=import_model(self.doc);p=patch(m,[dict(path='/mode',value='nonsequential')])
        self.assertEqual(p['elements'],m['elements']);self.assertEqual(p['media'],m['media'])
        self.assertEqual(p['mode'],'nonsequential');self.assertEqual(m['mode'],'sequential')

    def test_invalid_native_detector_sampling_is_rejected_before_trace(self):
        m=import_model(self.doc);m['elements'][-1]['parameters']['detector']['pixels_x']=0
        with self.assertRaises(ValueError):normalize(m)

    def test_all_eight_public_examples_import_including_field_only(self):
        for example in examples():
            model=import_model(examples(example['id']));self.assertEqual(describe(model)['model'],model)
        doe=import_model(examples('doe'));self.assertEqual(doe['elements'],[])
        output=execute('wave',doe,dict(stop_after=1));self.assertIn('field',output)

    def test_interface_detector_pixel_definition_survives_both_schedulers(self):
        m=import_model(self.doc);m['elements'][-1]['parameters']['detector'].update(pixels_x=17,pixels_y=11)
        a=execute('trace',m,dict(detail='full'));m['mode']='nonsequential';m['tracing']['fresnel_split']=False;b=execute('trace',m,dict(detail='full'))
        self.assertEqual([h['pixel']for h in a['hits']],[h['pixel']for h in b['hits']])

    def test_mixed_solid_and_interface_use_the_same_geometry(self):
        from ope_optics.conventions import INTERFACE_DEFAULTS
        m=import_model(examples('singlet'));m['tracing']['fresnel_split']=False
        import copy
        plane=dict(id='reference_aperture',name='shared aperture',type='interface',enabled=True,position_mm=[0.,0.,5.],rotation_deg=[0.,0.,0.],parameters=copy.deepcopy(INTERFACE_DEFAULTS))
        plane['parameters']['interaction']['kind']='plane';m['elements'].insert(0,plane)
        nearest=execute('trace',m,dict(detail='full'));self.assertTrue(nearest['hits'])
        m['tracing']['sequence']=nearest['routes'][0]['sequence'];m['mode']='sequential'
        prescribed=execute('trace',m,dict(detail='full'))
        np.testing.assert_allclose([h['position_mm']for h in nearest['hits']],[h['position_mm']for h in prescribed['hits']],atol=1e-11)
        native=native_document(m);self.assertIn('reference_aperture',[s['id']for s in native['system']['surfaces']])
        report=execute('performance',m,dict(grid_size=9,fft_size=64,defocus_samples=5));self.assertTrue(report['analyses'])

    def test_imported_field_launch_frame_survives_conversion(self):
        from ope_optics.models import rotation_xyz
        from ope_optics.illumination import sequential_fields
        rotation=rotation_xyz((3.,-2.,7.));self.doc['fields']=[dict(id='tilted',origin_mm=[1.,2.,0.],launch_rotation=rotation.tolist())]
        model=import_model(self.doc);compiled=sequential_fields(model['illumination'])
        np.testing.assert_allclose(compiled[0]['launch_rotation'],rotation,atol=2e-15)

    def test_coherent_handoff_consumes_current_model_not_an_embedded_scene(self):
        raw=examples('ray_wave');raw['wave']['grid'].update(nx=16,ny=16);model=import_model(raw)
        old=execute('wave',raw);new=execute('wave',model)
        np.testing.assert_allclose(new['field']['re'],old['field']['re'],atol=1e-12)
        np.testing.assert_allclose(new['field']['im'],old['field']['im'],atol=1e-12)
        self.assertNotIn('components',model['wave'])

    def test_native_roundtrip_keeps_all_physical_surface_values(self):
        self.doc['system']['surfaces'][0]['asphere']=[1e-8,-1e-11,1e-15,0.,1e-25,1e-29]
        model=import_model(self.doc)
        np.testing.assert_equal(asdict(system_from_dict(native_document(model))),asdict(system_from_dict(self.doc)))
        self.assertNotIn('system',model)
        self.assertNotIn('components',model)
        with self.assertRaisesRegex(ValueError,'higher terms|A4 through A10'):
            physical_scene(model)
        self.assertEqual(model['elements'][0]['parameters']['geometry']['asphere'][-1],1e-29)

    def test_switching_only_changes_scheduler_and_not_geometry(self):
        model=import_model(self.doc)
        other=copy.deepcopy(model);other['mode']='nonsequential'
        self.assertEqual(model['elements'],other['elements'])
        self.assertEqual(describe(model)['frame'],describe(other)['frame'])
        native=execute('trace',model,dict(detail='full'))
        nearest=execute('trace',other,dict(detail='full'))
        self.assertGreater(len(native['hits']),0)
        self.assertGreater(len(nearest['hits']),0)
        # The same primary paths retain both their geometry and Fresnel power.
        primary={h['source_id']:h for h in nearest['hits'] if h['ray_id'].endswith('TT')}
        differences=[]
        for h in native['hits']:
            if h['source_id']in primary:
                differences.append(np.linalg.norm(np.asarray(h['position_mm'])-primary[h['source_id']]['position_mm']))
                self.assertAlmostEqual(h['weight'],primary[h['source_id']]['weight'],places=11)
        self.assertTrue(differences)
        self.assertLess(max(differences),1e-7)

    def test_public_scenes_keep_native_detector_evidence(self):
        from ope_optics.nonsequential import evaluate
        for ident in ('singlet','prism','fp_line','fp_monitor','asphere'):
            raw=examples(ident);expected=evaluate(raw)
            model=import_model(raw)
            actual=execute('trace',model,dict(detail='full'))
            self.assertEqual(len(expected['detectorHits']),len(actual['hits']),ident)
            self.assertAlmostEqual(expected['budget']['detected'],actual['budget']['detected'],places=13)

    def test_model_provenance_keeps_authoritative_input(self):
        model=import_model(self.doc)
        result=execute('trace',model,dict(detail='display'))
        self.assertEqual(result['execution']['request']['document'],model)
        self.assertEqual(result['execution']['request_sha256'],digest(request('trace',model,dict(detail='display'))))

    def test_structure_rejects_boolean_strings_and_unit_confusion(self):
        for change in ('boolean','units','nan'):
            model=import_model(self.doc)
            if change=='boolean':model['elements'][0]['enabled']='false'
            elif change=='units':model['units']['length']='m'
            else:model['elements'][0]['position_mm'][0]=float('nan')
            with self.assertRaises((ValueError,TypeError)):normalize(model)

    def test_new_native_grating_obeys_wavevector_and_zero_order(self):
        from ope_optics.models import Surface,System,Rays
        from ope_optics.core import trace
        incident=np.array([[.1,.02,np.sqrt(1-.1**2-.02**2)]])
        for order in (0,1,-1):
            system=System((Surface('G',kind='grating',origin_mm=(0,0,1),grooves_mm=600,order=order),),500,1)
            r=trace(system,Rays([[0,0,0]],incident))
            self.assertAlmostEqual(r.direction[0,0],incident[0,0]+order*.3,places=12)
            self.assertAlmostEqual(r.direction[0,1],incident[0,1],places=12)
            self.assertLess(r.direction[0,2],0)
            self.assertAlmostEqual(np.linalg.norm(r.direction[0]),1.,places=14)

    def test_native_budget_accounts_for_failed_and_clipped_samples(self):
        model=import_model(self.doc)
        r=execute('trace',model,dict(detail='full'))
        self.assertAlmostEqual(sum(v for k,v in r['budget'].items() if k!='launched'),r['budget']['launched'],places=12)

    def test_canonical_detail_levels_preserve_statistics_without_excess_paths(self):
        m=import_model(self.doc);m['illumination'].update(samples_x=3,samples_y=3,sampling='grid')
        full=execute('trace',m,dict(detail='full'))
        for detail in ('hits','summary'):
            r=execute('trace',m,dict(detail=detail));self.assertEqual(r['paths'],[])
            self.assertEqual(r['budget'],full['budget']);self.assertEqual(r['detectors'],full['detectors'])
            self.assertEqual(len(r['hits']),len(full['hits'])if detail=='hits'else 0)

    def test_explicit_interface_route_is_followed_and_never_silently_ignored(self):
        m=import_model(self.doc);m['mode']='nonsequential';m['tracing']['fresnel_split']=False
        nearest=execute('trace',m,dict(detail='full'));self.assertTrue(nearest['routes'])
        m['mode']='sequential';m['tracing']['sequence']=nearest['routes'][0]['sequence']
        ordered=execute('trace',m,dict(detail='full'))
        np.testing.assert_allclose([h['position_mm']for h in ordered['hits']],[h['position_mm']for h in nearest['hits']],atol=1e-11)
        with self.assertRaisesRegex(ValueError,'路线'):native_document(m)

    def test_native_primary_power_matches_independent_fresnel_slab(self):
        m=import_model(self.doc)
        for e in m['elements'][:2]:e['parameters']['geometry'].update(radius_mm=0.,asphere=[])
        m['illumination'].update(kind='finite',sampling='grid',samples_x=1,samples_y=1,fields=[dict(id='axis',offset_mm=[0.,0.,0.],tilt_deg=[0.,0.],weight=1.)])
        out=execute('trace',m,dict(detail='full'));self.assertEqual(len(out['hits']),1)
        self.assertAlmostEqual(out['hits'][0]['weight'],.96**2,places=13)
        self.assertAlmostEqual(out['budget']['untraced_reflection'],1-.96**2,places=13)

    def test_native_source_limit_is_a_strict_processed_path_limit(self):
        m=import_model(self.doc);m['tracing']['max_paths']=100
        m['illumination'].update(kind='finite',sampling='grid',samples_x=20,samples_y=20,wavelengths_nm=[550.],fields=[dict(id='axis',offset_mm=[0.,0.,0.],tilt_deg=[0.,0.],weight=1.)])
        r=execute('trace',m,dict(detail='full'));self.assertEqual(r['counts']['released'],400)
        self.assertEqual(r['counts']['processed'],100);self.assertEqual(r['counts']['source_truncated'],300)
        self.assertAlmostEqual(sum(v for k,v in r['budget'].items()if k!='launched'),r['budget']['launched'],places=12)

if __name__=='__main__':unittest.main()
