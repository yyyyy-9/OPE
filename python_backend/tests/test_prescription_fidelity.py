"""Independent checks for material spectra, pupil-center launch, virtual steps and coherent pixels."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ope_optics.api import examples
from ope_optics.coherent import detector_contrasts
from ope_optics.dispersion import refractive_index, sampled_law
from ope_optics.exchange_model import from_model, to_model
from ope_optics.models import Rays, Surface, System
from ope_optics.nonsequential import source_rays
from ope_optics.propagation import trace_sequential_system
from ope_optics.zemax import check_build, compare


class PrescriptionFidelityTests(unittest.TestCase):
    def test_one_model_keeps_spectrum_and_weights_through_edit_and_export(self):
        model = examples('singlet', fmt='model')
        glass = next(e['parameters']['interaction']['medium_after'] for e in model['elements']
                     if e['parameters']['interaction']['kind']=='refract')
        model['media'][glass]['model'] = 'bk7'
        model['illumination'].update(wavelengths_nm=[650.,550.,450.], wavelength_weights=[1.,4.,2.])
        exchange = from_model(model)
        exchange['metadata']['native_primary_wavelength_index'] = 2
        new = to_model(exchange, polychromatic=True, cone_half_angle_rad=.04)
        self.assertEqual(new['illumination']['lambda_nm'],550.)
        self.assertEqual(new['illumination']['wavelength_weights'],[1,4,2])
        medium = next(m for m in new['media'].values() if m['model']=='tabulated')
        self.assertEqual([p['wavelength_nm'] for p in medium['samples']],[450,550,650])
        returned = from_model(new)
        self.assertEqual(returned['metadata']['native_primary_wavelength_index'],2)
        for a,b in zip(exchange['rows'],returned['rows']):
            np.testing.assert_allclose(list(map(float,a['indices_after'])),
                                       list(map(float,b['indices_after'])),rtol=0,atol=0)
        law=sampled_law(medium['samples'])
        self.assertAlmostEqual(refractive_index(law,500.),(medium['samples'][0]['index']+medium['samples'][1]['index'])/2)
        with self.assertRaisesRegex(ValueError,'outside'):
            refractive_index(law,700.)

    def test_native_field_and_wave_specific_chiefs_at_launch_plane(self):
        model = examples('singlet',fmt='model')
        model['illumination'].update(kind='finite',field_type='angle',sampling='grid',wavelengths_nm=[500.,600.],
                                     wavelength_weights=[1.,1.],fields=[dict(id='oblique',tilt_deg=[-1.,0.],weight=1.)])
        ex = from_model(model)
        tilt=np.deg2rad(1.)
        ex['metadata']['native_chief_launch']=[
            dict(field=0,wavelength_nm=w,position_mm=[0.,y,0.],direction=[0.,np.sin(tilt),np.cos(tilt)])
            for w,y in ((500.,-1.),(600.,-1.5))]
        imported=to_model(ex,polychromatic=True,launch_z_mm=-10,beam_diameter_mm=1.)
        rays=source_rays({'scene':{'source':imported['illumination']}})
        centers=[r for r in rays if r['pupil_center']]
        self.assertEqual(len(centers),2)
        np.testing.assert_allclose([r['p'][1] for r in centers],[-1.-10*np.tan(tilt),-1.5-10*np.tan(tilt)],atol=1e-14)

    def test_reviewed_angle_field_aims_through_stop_without_native_metadata(self):
        model=examples('singlet',fmt='model')
        model['illumination'].update(kind='finite',field_type='angle',sampling='grid',
            fields=[dict(id='oblique',tilt_deg=[-1.,0.],weight=1.)])
        ex=from_model(model)
        ex['metadata'].pop('ope_illumination_snapshot')
        imported=to_model(ex,launch_z_mm=-10,beam_diameter_mm=1.)
        center=next(r for r in source_rays({'scene':{'source':imported['illumination']}}) if r['pupil_center'])
        stop=imported['elements'][0]
        distance=(stop['position_mm'][2]-center['p'][2])/center['k'][2]
        np.testing.assert_allclose(center['p']+distance*center['k'],stop['position_mm'],atol=1e-10)

    def test_changing_an_imported_angle_reaims_the_stop_and_preserves_manual_offsets(self):
        from ope_optics.api_cli import patch
        model = examples('singlet', fmt='model')
        model['illumination'].update(kind='finite',field_type='angle',sampling='grid',
            fields=[dict(id='test',tilt_deg=[-1.,0.],weight=1.)])
        exchange = from_model(model)
        exchange['metadata'].pop('ope_illumination_snapshot')
        m = to_model(exchange,launch_z_mm=-10,beam_diameter_mm=1.)
        old = m['illumination']['fields'][0]['offset_mm']
        edited = patch(m,[dict(path='/illumination/fields/@test/tilt_deg/0',value=-2.)])
        field = edited['illumination']['fields'][0]
        self.assertEqual(field['pupil_aiming'],'stop')
        self.assertAlmostEqual(field['offset_mm'][1],-10*np.tan(np.deg2rad(2.)),places=12)
        self.assertNotEqual(field['offset_mm'],old)
        manual = patch(edited,[dict(path='/illumination/fields/@test/pupil_aiming',value='manual'),
                               dict(path='/illumination/fields/@test/tilt_deg/0',value=-3.)])
        self.assertEqual(manual['illumination']['fields'][0]['offset_mm'],field['offset_mm'])
        returned = to_model(from_model(manual),launch_z_mm=-10,beam_diameter_mm=1.)
        np.testing.assert_allclose(returned['illumination']['fields'][0]['offset_mm'],field['offset_mm'])

    def test_stop_aim_uses_wavelength_specific_snell_direction_inside_a_plate(self):
        from ope_optics.optical_model import normalize
        model = examples('singlet', fmt='model')
        front = next(e for e in model['elements'] if e['parameters']['interaction']['kind']=='refract')
        ref = front['parameters']['interaction']['medium_after']
        source = model['illumination']
        source.update(kind='finite',field_type='angle',sampling='grid',position=[0,0,-10],rotation=[0,0,0],
                      wavelengths_nm=[500.,600.],lambda_nm=500.,wavelength_weights=[1.,1.],
                      fields=[dict(id='oblique',tilt_deg=[-3.,0.],weight=1.,pupil_aiming='stop')])
        model['media'][ref].update(model='tabulated',index=1.6,samples=[
            dict(wavelength_nm=500.,index=1.6),dict(wavelength_nm=600.,index=1.5)])
        model['elements'] = []
        for ident, z, kind, before, after in [('front',0,'refract','ambient',ref),
            ('back',10,'refract',ref,'ambient'),('stop',20,'stop','ambient','ambient')]:
            face = copy.deepcopy(front)
            face.update(id=ident,position_mm=[0,0,z],rotation_deg=[0,0,0])
            face['parameters']['geometry'].update(radius_mm=0.,conic=0.,asphere=[])
            face['parameters']['interaction'].update(kind=kind,medium_before=before,medium_after=after)
            model['elements'].append(face)
        model['analysis']['stop_id'] = 'stop'
        field = normalize(model)['illumination']['fields'][0]
        theta = np.deg2rad(3.)
        expected = lambda n: -20*np.tan(theta)-10*np.tan(np.arcsin(np.sin(theta)/n))
        self.assertAlmostEqual(field['offset_mm'][1],expected(1.6),places=9)
        correction = field['wavelength_offsets'][0]
        self.assertEqual(correction['wavelength_nm'],600.)
        self.assertAlmostEqual(field['offset_mm'][1]+correction['offset_mm'][1],expected(1.5),places=9)

    def test_spectral_patch_interpolates_in_range_and_requires_data_outside(self):
        from ope_optics.api_cli import patch
        from ope_optics.optical_model import medium_index
        model = examples('singlet',fmt='model')
        nominal = model['illumination']['lambda_nm']
        ref = next(e['parameters']['interaction']['medium_after'] for e in model['elements']
                   if e['parameters']['interaction']['kind']=='refract')
        model['media'][ref].update(model='tabulated',samples=[
            dict(wavelength_nm=nominal-1,index=1.51),dict(wavelength_nm=nominal+1,index=1.50)])
        def spectrum(w):
            return [dict(op='add',path='/illumination/wavelengths_nm',value=[nominal,w]),
                    dict(op='add',path='/illumination/wavelength_weights',value=[1.,1.])]
        middle = patch(model,spectrum(nominal+.5))
        self.assertAlmostEqual(medium_index(middle,ref,nominal+.5),1.5025)
        with self.assertRaisesRegex(ValueError,'outside tabulated material range'):
            patch(model,spectrum(nominal+2.))
        extended = patch(model,[dict(op='add',path=f'/media/{ref}/samples/-',
                                     value=dict(wavelength_nm=nominal+2.,index=1.492))]+spectrum(nominal+2))
        self.assertEqual(medium_index(extended,ref,nominal+2),1.492)

    def test_signed_path_uses_normal_validation_and_parameter_overrides(self):
        system=System((Surface('fold','mirror',(0,0,10)),Surface('exit','refract',(0,0,12)),
                       Surface('image','detector',(0,0,0))))
        rays=Rays([[0,0,0],[1,0,0]],[[0,0,1],[0,0,1]],weight=[1.,0.])
        out=trace_sequential_system(system,rays,virtual_ids=['exit'],overrides={'exit':{'origin_mm':[0,0,13]}})
        self.assertEqual(out.valid.tolist(),[True,False])
        self.assertAlmostEqual(out.history[1]['opl_mm'][0],7.)
        self.assertAlmostEqual(out.opl_mm[0],20.)
        self.assertTrue(out.history[1]['virtual_step'])
        with self.assertRaisesRegex(ValueError,'weights'):
            trace_sequential_system(system,Rays([[0,0,0]],[[0,0,1]],weight=[-1]),virtual_ids=['exit'])
        with self.assertRaisesRegex(ValueError,'unsupported differentiable'):
            trace_sequential_system(system,rays,virtual_ids=['exit'],overrides={'exit':{'junk':0}})

    def test_pixel_contrast_keeps_dark_fringes_and_separates_launches(self):
        def h(x, amp, source=1, field='axis'):
            return dict(detector_id='D',wavelength_nm=550.,source_id=source,field_id=field,pixel=[x,0],
                        field={'re':[amp,0,0],'im':[0,0,0]})
        same=[h(0,.5),h(0,.5),h(1,.5),h(1,-.5)]
        result=detector_contrasts(same)[0]
        self.assertEqual((result['minimum_pixel_intensity'],result['peak_pixel_intensity'],result['fringe_visibility']),(0.,1.,1.))
        for key in ('source_id','field_id'):
            distinct=copy.deepcopy(same)
            distinct[1][key]=distinct[3][key]=2
            row=detector_contrasts(distinct)[0]
            self.assertEqual(row['fringe_visibility'],0.)
            self.assertEqual(row['coherent_total_power'],row['incoherent_total_power'])
        self.assertIsNone(detector_contrasts(same[:2])[0]['fringe_visibility'])
        self.assertAlmostEqual(detector_contrasts([h(0,1),h(1,.5)])[0]['fringe_visibility'],.6)

    def test_readback_rejects_lost_afocal_and_mirror(self):
        ex=from_model(examples('singlet',fmt='model'))
        ex['metadata']['afocal_image_space']=True
        actual=copy.deepcopy(ex)
        actual['metadata']['afocal_image_space']=False
        with self.assertRaisesRegex(ValueError,'afocal_image_space'):check_build(ex,actual)
        actual=copy.deepcopy(ex)
        actual['rows'][2]['role']='mirror'
        with self.assertRaisesRegex(ValueError,'role'):check_build(ex,actual)
