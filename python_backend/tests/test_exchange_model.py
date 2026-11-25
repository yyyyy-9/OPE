"""Current-model transport: independent geometry/illumination invariants."""
import copy
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from ope_optics.interchange import from_ope,from_reviewed_table,to_ope
from ope_optics.exchange_model import to_model
from ope_optics.optical_model import import_model,native_document
from ope_optics.models import rotation_xyz
from ope_optics.exchange_cli import main
from ope_optics.api import execute

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('agent_examples',ROOT/'python_backend/examples/build_agent_models.py')
recipes=importlib.util.module_from_spec(spec);spec.loader.exec_module(recipes)


class CurrentExchangeTests(unittest.TestCase):
    def test_ignored_surface_readback_checks_parameters_and_placement(self):
        from ope_optics.zemax import _check_ignored_rows
        cb = dict(id='disabled CB', type='CoordinateBreak', native_surface=2,
                  dx=.125, dy=0., rx=1., ry=2., rz=3., order=1, thickness_mm=5.)
        asphere = dict(id='disabled asphere', type='EvenAspheric', native_surface=3,
                       even_coefficients=[{'power':16, 'value':'1E-20'}], conic=-.4)
        readback = dict(rows=[dict(id='stop', native_surface=1), dict(id='image', native_surface=4)],
                        metadata={'ignored_surfaces':[cb, asphere]})
        # Older records remain comparable for every field they actually contain.
        _check_ignored_rows([{k: v for k,v in cb.items() if k != 'order'}, asphere], readback, anchored=False)
        anchored = [dict(r, before_id='image', native_surface=i+5) for i,r in enumerate((cb,asphere))]
        _check_ignored_rows(anchored, readback, anchored=True)
        for index, change, expected in [(0, {'order':0}, 'order'),
                         (1, {'even_coefficients':[]}, 'even_coefficients'),
                         (1, {'before_id':'stop'}, 'position relative to')]:
            changed = copy.deepcopy(anchored)
            changed[index].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError,expected):
                _check_ignored_rows(changed, readback, anchored=True)

    def test_infinite_path_and_plane_wave_phase_have_distinct_references(self):
        from ope_optics.zemax import infinite_launch_references
        d=np.tile(np.array([.3,0.,np.sqrt(.91)]),(3,1));z0=np.array([0.,.1,.4])
        hits=np.column_stack([[-2.,0.,2.],np.zeros(3),z0]);distance=(z0+1.)/d[:,2]
        launch=hits-distance[:,None]*d
        path,phase=infinite_launch_references(launch,d,1.5)
        assert_allclose(path+1.5*distance,1.5*z0/d[:,2],atol=1e-15)
        assert_allclose(phase+1.5*distance,1.5*np.sum(hits*d,axis=1),atol=1e-15)
        self.assertGreater(np.ptp(phase-path),1.)

    def test_cli_options_file_reuses_effective_options(self):
        from ope_optics.api_cli import main as api_main
        with tempfile.TemporaryDirectory()as td:
            d=Path(td);inp=d/'model.json';opt=d/'settings.json';out=d/'result.json'
            inp.write_text(json.dumps(recipes.singlet()),encoding='utf-8')
            settings=dict(grid_size=17,fft_size=128)
            opt.write_text(json.dumps(settings),encoding='utf-8-sig')
            with patch('ope_optics.api_cli.calculation',return_value={'example':'result'})as run:
                self.assertEqual(api_main(['performance',str(inp),'--options-file',str(opt),'--out',str(out)]),0)
                self.assertEqual(run.call_args.args[2],settings)
                self.assertEqual(api_main(['performance',str(inp),'--options-file',str(opt),'--options','{}']),2)
                self.assertEqual(run.call_count,1)

    def test_current_project_roundtrip_preserves_geometry_fields_and_edits(self):
        m=recipes.singlet();m['illumination']['position'][2]=12.
        for e in m['elements']:e['position_mm'][2]+=12.
        m['elements'][1]['parameters']['geometry'].update(conic=-.25,asphere=[1e-8,-2e-12])
        m['illumination']['fields'][1]['weight']=.3
        project=dict(schema='ope-optical-project-v1',name='two models',active_model_id=m['id'],models=[recipes.splitter(),m])
        snapshot=copy.deepcopy(project);ex=from_ope(project)
        self.assertEqual(project,snapshot)
        self.assertEqual(ex['configuration']['field_type'],'ObjectHeight')
        self.assertEqual(ex['configuration']['fields'][1],dict(x='0.0',y='2.0',weight='0.3'))
        self.assertEqual(ex['metadata']['ope_global_z_offset_mm'],12.)
        returned=to_model(ex,cone_half_angle_rad=.04)
        a,b=native_document(m)['system'],native_document(returned)['system']
        self.assertEqual(a,b)
        self.assertEqual(returned['illumination']['fields'][1]['id'],'height_2mm')
        returned['elements'][1]['parameters']['geometry']['radius_mm']=80.
        self.assertEqual(float(from_ope(returned)['rows'][2]['radius_mm']),80.)

    def test_angle_fields_use_direction_not_euler_labels(self):
        m=recipes.singlet();m['illumination'].update(kind='finite',sampling='grid',field_type='angle',rotation=[1.,2.,3.])
        m['illumination']['fields'][1].update(tilt_deg=[-4.,5.],roll_deg=7.)
        ex=from_ope(m);self.assertIsNone(ex['rows'][0]['thickness_mm'])
        returned=to_model(ex,launch_z_mm=-10.,beam_diameter_mm=5.)
        for a,b in zip(m['illumination']['fields'],returned['illumination']['fields']):
            da=rotation_xyz([1.,2.,3.])@rotation_xyz([*a['tilt_deg'],a.get('roll_deg',0.)])[:,2]
            db=rotation_xyz([*b['tilt_deg'],0.])[:,2]
            assert_allclose(da,db,atol=3e-16,rtol=0)
        assert_allclose([e['position_mm']for e in m['elements']],[e['position_mm']for e in returned['elements']],atol=1e-12)

    def test_multiwave_materials_are_sampled_then_explicitly_selected(self):
        m=recipes.singlet();m['media']['glass'].update(model='bk7')
        m['illumination'].update(wavelengths_nm=[486.13,550.,656.27],wavelength_weights=[1.,2.,1.])
        ex=from_ope(m)
        self.assertEqual(len(ex['rows'][2]['indices_after']),3)
        self.assertGreater(float(ex['rows'][2]['indices_after'][0]),float(ex['rows'][2]['indices_after'][2]))
        with self.assertRaisesRegex(ValueError,'wavelength-nm'):to_model(ex,cone_half_angle_rad=.04)
        returned=to_model(ex,wavelength_nm=550.,cone_half_angle_rad=.04)
        self.assertEqual(returned['illumination']['wavelengths_nm'],[550.])
        ex2=from_ope(m,wavelength_nm=656.27)
        self.assertEqual(ex2['wavelengths_nm'],['656.27'])
        with self.assertRaisesRegex(ValueError,'declared wavelength'):from_ope(m,wavelength_nm=600.)

    def test_explicit_launch_and_stop_and_rejected_features(self):
        m=recipes.singlet();ex=from_ope(m)
        with self.assertRaisesRegex(ValueError,'cone-half-angle'):to_model(ex)
        m['analysis'].pop('stop_id')
        with self.assertRaisesRegex(ValueError,'stop_id'):from_ope(m)
        self.assertEqual(from_ope(m,stop_id='STOP')['configuration']['stop_id'],'STOP')
        for kind in ('grating','phase'):
            bad=recipes.singlet();bad['elements'][0]['parameters']['interaction']['kind']=kind
            with self.assertRaises(ValueError):from_ope(bad)
        bad=recipes.singlet();bad['mode']='nonsequential'
        with self.assertRaisesRegex(ValueError,'single path'):from_ope(bad)
        mirror_m=recipes.singlet();mirror_m['elements'][0]['parameters']['interaction']['kind']='mirror'
        mirror_ex=from_ope(mirror_m)
        self.assertEqual(mirror_ex['rows'][1]['role'],'mirror')
        dec_m=recipes.singlet();dec_m['elements'][1]['position_mm'][0]=1.;dec_m['elements'][1]['rotation_deg']=[2.,-3.,0.]
        dec_ex=from_ope(dec_m)
        self.assertEqual(dec_ex['rows'][2]['position_mm'][:1],[1.0])
        self.assertEqual(dec_ex['rows'][2]['rotation_deg'],[2.0,-3.0,0.0])

    def test_declared_native_aperture_and_aiming_policy_survive(self):
        ex=from_ope(recipes.singlet())
        ex['configuration'].update(aperture_type='ObjectSpaceNA',aperture_value='.03',
                                   field_normalization='Rectangular',ray_aiming='Paraxial',robust_ray_aiming=False)
        back=from_ope(to_model(ex,cone_half_angle_rad=.04))
        self.assertEqual(back['configuration'],ex['configuration'])

    def test_solid_lens_compiles_existing_front_and_back(self):
        m=recipes.singlet()
        lens=recipes.component('L1','lens',[0.,0.,150.],diameter_mm=25.,thickness_mm=5.,radius1_mm=75.,radius2_mm=-75.,medium_id='glass')
        lens['parameters'].pop('material');lens['parameters'].pop('index')
        m['elements'][1:3]=[lens]
        ex=from_ope(m)
        self.assertEqual([r['id']for r in ex['rows']][1:],['STOP','L1_front','L1_back','CCD'])
        self.assertEqual([float(ex['rows'][i]['radius_mm'])for i in (2,3)],[75.,-75.])

    def test_cli_model_project_import_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory()as td:
            d=Path(td);inp=d/'model.json';out=d/'exchange.json';project=d/'project.json'
            inp.write_text(json.dumps(recipes.singlet()),encoding='utf-8')
            self.assertEqual(main(['from-ope',str(inp),'--out',str(out)]),0)
            with self.assertRaises(FileExistsError):main(['from-ope',str(inp),'--out',str(out)])
            self.assertEqual(main(['to-ope',str(out),'--format','project','--cone-half-angle-rad','.04','--out',str(project)]),0)
            loaded=json.loads(project.read_text(encoding='utf-8'))
            self.assertEqual(loaded['schema'],'ope-optical-project-v1')
            self.assertTrue(execute('trace',loaded,{'detail':'hits'})['hits'])

    def test_splitter_recipe_has_two_actual_detectors_and_closed_budget(self):
        r=execute('trace',recipes.splitter(),{'detail':'hits'})
        hits=r['hits']
        for ident,w in [('CCD_T',.75),('CCD_R',.25)]:
            received=[h for h in hits if h['detector_id']==ident]
            self.assertEqual(len(received),63)
            self.assertAlmostEqual(sum(h['weight']for h in received),w,places=12)
            for h in received:self.assertLess(max(abs(h['u_mm']),abs(h['v_mm'])),2.01)
        self.assertAlmostEqual(sum(h['weight']for h in hits),1.,places=12)


if __name__=='__main__':unittest.main()
