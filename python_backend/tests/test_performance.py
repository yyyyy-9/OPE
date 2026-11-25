import copy,json,unittest
from pathlib import Path
import numpy as np
from ope_optics.pupil_state import PupilState
from ope_optics.performance import scalar_transfer,_otf_curve,geometric_otf
from ope_optics.api import execute
from ope_optics.optical_model import import_model

ROOT=Path(__file__).resolve().parents[2]

def ideal_pupil():
    size=65;radius=5.;distance=100.;wavelength=500.
    axis=np.linspace(-radius,radius,size);xx,yy=np.meshgrid(axis,axis)
    mask=xx*xx+yy*yy<=radius*radius
    indices=np.flatnonzero(mask.ravel());xy=np.column_stack((xx.ravel()[indices],yy.ravel()[indices]))
    p=np.column_stack((xy,np.zeros(len(xy))));center=np.array([0.,0.,distance])
    direction=center-p;length=np.linalg.norm(direction,axis=1);direction/=length[:,None]
    return PupilState('axis',1.,wavelength,1.,xy,indices,axis,np.ones(len(xy),bool),
                      np.broadcast_to(center,p.shape).copy(),direction,p,200.-length,center,np.array([0.,0.,1.]),1.,{},
                      dict(exit_z_mm=0.,exit_radius_mm=radius),'finite')

class PerformanceTests(unittest.TestCase):
    def test_offaxis_frequency_map_matches_independent_spherical_hessian(self):
        state=ideal_pupil();center=np.array([32.,17.,100.])
        state.chief_image_mm=center;state.chief_direction=center/np.linalg.norm(center)
        distance=np.linalg.norm(state.pupil_position_mm-center,axis=1)
        state.opl_at_pupil_mm=200.-distance
        state.image_position_mm=np.broadcast_to(center,state.pupil_position_mm.shape).copy()
        state.image_direction=(center-state.pupil_position_mm)/distance[:,None]
        transfer=scalar_transfer(state,256)
        h=.02
        def length(x,y):return np.linalg.norm(np.array([x,y,0.])-center)
        hxx=(length(h,0)-2*length(0,0)+length(-h,0))/h**2
        hyy=(length(0,h)-2*length(0,0)+length(0,-h))/h**2
        hxy=(length(h,h)-length(h,-h)-length(-h,h)+length(-h,-h))/(4*h**2)
        numerical=100.*np.array([[hxx,hxy],[hxy,hyy]])
        np.testing.assert_allclose(np.linalg.inv(transfer['image_basis']),numerical,atol=2e-7,rtol=0)
        np.testing.assert_allclose(scalar_transfer(ideal_pupil(),256)['image_basis'],np.eye(2),atol=0)

    def test_defocus_reference_follows_tilted_chief_without_artificial_linear_phase(self):
        state=ideal_pupil();center=np.array([35.,20.,100.]);eps=1e-3
        state.chief_image_mm=center;state.chief_direction=center/np.linalg.norm(center)
        state.pupil_position_mm=np.array([[-eps,0.,0.],[0.,0.,0.],[eps,0.,0.]])
        state.opl_at_pupil_mm=200.-np.linalg.norm(state.pupil_position_mm-center,axis=1)
        state.valid=np.ones(3,bool)
        phase=state.wavefront_nm(.3)
        # A sphere shifted along its central ray has no first derivative at
        # the central pupil point; this is independent of the ray solver.
        self.assertLess(abs((phase[2]-phase[0])/(2*eps)),.02)

    def test_circular_pupil_otf_matches_independent_closed_form(self):
        state=ideal_pupil();transfer=scalar_transfer(state,256)
        self.assertAlmostEqual(float(transfer['psf'].sum()),1.,places=14)
        cutoff=2*5/(500e-6*100)
        nu=np.linspace(0,1,17);expected=2/np.pi*(np.arccos(nu)-nu*np.sqrt(1-nu*nu))
        actual=abs(_otf_curve(transfer,nu*cutoff,0))
        self.assertLess(float(max(abs(actual-expected))),.02)
        self.assertAlmostEqual(float(actual[0]),1.,places=14)

    def test_defocus_and_piston_obey_image_quality_conventions(self):
        state=ideal_pupil();nominal=scalar_transfer(state,256)
        changed=copy.deepcopy(state);changed.opl_at_pupil_mm+=3.123
        np.testing.assert_allclose(scalar_transfer(changed,256)['psf'],nominal['psf'],rtol=1e-10,atol=1e-11)
        f=np.array([80.]);best=abs(_otf_curve(nominal,f,0))[0]
        plus=abs(_otf_curve(scalar_transfer(state,256,.2),f,0))[0]
        minus=abs(_otf_curve(scalar_transfer(state,256,-.2),f,0))[0]
        self.assertGreater(best,plus);self.assertGreater(best,minus)
        self.assertAlmostEqual(plus,minus,delta=.003)

    def test_geometric_two_point_distribution_is_cosine_otf(self):
        state=ideal_pupil();state.valid[:]=False;state.valid[:2]=True
        state.image_position_mm[0,0]=-.001;state.image_position_mm[1,0]=.001
        f=np.linspace(0,500,19)
        np.testing.assert_allclose(geometric_otf(state,f,0),np.cos(2*np.pi*f*.001),atol=1e-13)

    def test_high_na_cannot_silently_enter_paraxial_fft(self):
        state=ideal_pupil();state.image_direction[:,0]=.6;state.image_direction[:,2]=.8
        with self.assertRaisesRegex(ValueError,'NA'):scalar_transfer(state,256)

    def test_phase_aliasing_is_rejected_and_not_drawn_as_a_valid_mtf(self):
        state=ideal_pupil();state.opl_at_pupil_mm+=state.xy_mm[:,0]*.1
        with self.assertRaisesRegex(ValueError,'PSF/MTF'):scalar_transfer(state,256)

    def test_broadband_performance_uses_the_trace_spectral_quadrature(self):
        from ope_optics.illumination import spectral_samples
        raw=json.loads((ROOT/'python_backend/examples/refractive_demo.json').read_text(encoding='utf-8'))
        raw['illumination'].pop('wavelengths_nm');raw['illumination'].pop('wavelength_weights')
        raw['illumination'].update(span_pm=1000.,spectrum_fwhm_pm=1000.,wavelength_count=3)
        result=execute('performance',raw,dict(grid_size=9,fft_size=64,defocus_samples=5))
        actual=sorted({a['wavelength_nm']for a in result['analyses']})
        self.assertEqual(actual,sorted(l for l,w in spectral_samples(raw['illumination'])))

    def test_demo_mtf_is_available_with_its_declared_sampling(self):
        raw=json.loads((ROOT/'python_backend/examples/refractive_demo.json').read_text(encoding='utf-8'))
        result=execute('performance',raw,dict(grid_size=33,defocus_samples=5))
        self.assertEqual(len(result['analyses']),9)
        self.assertTrue(all(a['psf'].get('available')is not False for a in result['analyses']))
        self.assertTrue(all('diffraction_tangential'in f['mtf']for f in result['fields']))

    def test_finite_object_real_pipeline_and_immutable_model(self):
        raw=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'))
        model=import_model(raw);before=copy.deepcopy(model)
        result=execute('performance',model,dict(grid_size=9,fft_size=64,defocus_samples=5))
        self.assertEqual(model,before)
        self.assertEqual(result['schema'],'ope-performance-v1');self.assertEqual(len(result['analyses']),3)
        self.assertEqual(result['failures'],[])
        self.assertEqual(result['execution']['request']['document'],model)
        for field in result['fields']:
            self.assertAlmostEqual(field['mtf']['geometric_tangential'][0],1.,places=12)
            self.assertEqual(len(field['through_focus']['defocus_mm']),5)

    def test_plane_wave_aiming_and_zero_spectral_weight(self):
        from ope_optics.api import examples
        raw=examples('singlet');raw['settings']['fresnel_split']=False
        raw['source'].update(kind='finite',wavelengths_nm=[500.,600.],wavelength_weights=[1.,0.])
        model=import_model(raw);result=execute('trace',model,dict(detail='full'))
        self.assertTrue(result['paths']);self.assertEqual({r['wavelength_nm']for r in result['paths']},{500.})
        result=execute('performance',model,dict(grid_size=9,fft_size=64,defocus_samples=5))
        self.assertTrue(result['analyses']);self.assertEqual(result['failures'],[])

    def test_spectral_clipping_changes_normalized_mtf_band_weights(self):
        # Two monochromatic image points separated by 2 um. The blue pupil is
        # half transmitted, the red pupil fully transmitted: equal *incident*
        # spectra must not remain equal weights in the normalized readout.
        from unittest.mock import patch
        raw=json.loads((ROOT/'python_backend/examples/refractive_demo.json').read_text(encoding='utf-8'))
        raw['illumination'].update(wavelengths_nm=[500.,600.],wavelength_weights=[1.,1.])
        raw['illumination']['fields']=raw['illumination']['fields'][:1]
        states={}
        def sample(system,source,field,**kw):
            state=ideal_pupil();state.field_id=field['id'];state.wavelength_nm=system.wavelength_nm;state.wavelength_weight=kw['wavelength_weight']
            shift=-.001 if system.wavelength_nm==500. else .001
            state.image_position_mm[:,0]=shift;state.chief_image_mm[0]=shift
            if system.wavelength_nm==500.:state.valid[len(state.valid)//2:]=False
            states[system.wavelength_nm]=state
            return state
        with patch('ope_optics.performance.sample_pupil_state',side_effect=sample),patch('ope_optics.performance._fan',return_value={}),patch('ope_optics.performance._field_curvature',return_value={}):
            result=execute('performance',raw,dict(grid_size=17,fft_size=128,max_frequency_lp_mm=250.,defocus_samples=5))
        bands=result['fields'][0]['spectral_weights'];blue=states[500.].valid.mean();expected=abs((1-blue)/(1+blue))
        self.assertAlmostEqual(result['fields'][0]['mtf']['geometric_sagittal'][-1],expected,places=12)
        self.assertAlmostEqual(sum(b['normalized_weight']for b in bands),1.,places=14)
        self.assertAlmostEqual(bands[0]['normalized_weight'],blue/(1+blue),places=14)
        self.assertIn('not absolute radiometry',result['conventions']['spectral_measure'])

    def test_xy_field_rotation_rotates_tangential_and_sagittal_axes(self):
        raw=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'))
        model=import_model(raw);model['illumination']['fields']=[dict(id='offaxis',offset_mm=[0.,1.,0.],tilt_deg=[0.,0.],weight=1.)]
        model['illumination'].update(wavelengths_nm=[550.],wavelength_weights=[1.])
        options=dict(grid_size=17,fft_size=64,fan_samples=33,defocus_samples=5)
        y=execute('performance',model,options)
        model['illumination']['fields'][0]['offset_mm']=[1.,0.,0.]
        x=execute('performance',model,options)
        for name in ('tangential','sagittal'):
            self.assertEqual(x['analyses'][0]['ray_fan'][name]['valid'],y['analyses'][0]['ray_fan'][name]['valid'])
            np.testing.assert_allclose(np.asarray(x['analyses'][0]['ray_fan'][name]['aberration_um'],float),np.asarray(y['analyses'][0]['ray_fan'][name]['aberration_um'],float),atol=2e-8)
            np.testing.assert_allclose(x['fields'][0]['mtf']['geometric_'+name],y['fields'][0]['mtf']['geometric_'+name],atol=1e-10)
        self.assertAlmostEqual(x['analyses'][0]['wavefront']['rms_nm'],y['analyses'][0]['wavefront']['rms_nm'],delta=2e-6)
        self.assertEqual(x['fields'][0]['field_axes_xy']['tangential'],[1.,0.])
        self.assertEqual(y['fields'][0]['field_axes_xy']['tangential'],[0.,1.])

    def test_multicolor_ray_fans_share_primary_reference_and_requested_sampling(self):
        raw=json.loads((ROOT/'python_backend/examples/refractive_demo.json').read_text(encoding='utf-8'))
        raw['illumination']['fields']=raw['illumination']['fields'][-1:]
        result=execute('performance',raw,dict(grid_size=17,fft_size=64,fan_samples=65,defocus_samples=5))
        primary=min(result['analyses'],key=lambda a:abs(a['wavelength_nm']-raw['illumination']['lambda_nm']))
        refs=[]
        for item in result['analyses']:
            fan=item['ray_fan'];refs.append(fan['reference_xy_mm'])
            self.assertEqual(fan['reference_wavelength_nm'],primary['wavelength_nm'])
            for name in ('tangential','sagittal'):
                curve=fan[name];self.assertEqual(len(curve['pupil']),65)
                expected=float((np.array(item['chief_image_mm'][:2])-primary['chief_image_mm'][:2])@np.array(curve['axis_xy']))*1000
                self.assertAlmostEqual(curve['aberration_um'][32],expected,places=7)
        self.assertTrue(all(r==refs[0]for r in refs))

    def test_tilted_collimated_source_preserves_incident_plane_wave_eikonal(self):
        # In homogeneous propagation S(P)=n*k.(P-P0), independently of how
        # rays intersect the fixed release plane. This checks the source
        # phase analytically, rather than fitting away a wrong OPD tilt.
        from ope_optics.models import System,Surface,Aperture
        from ope_optics.pupil_state import _collimated_aim
        index=1.3;theta=np.deg2rad(10.)
        system=System((Surface('stop','stop',(0.,0.,0.),n_before=index,n_after=index,aperture=Aperture('circle',100.,100.)),
                       Surface('image','detector',(0.,0.,10.),n_before=index,n_after=index,aperture=Aperture('circle',100.,100.))),550.,input_index=index)
        source=dict(kind='finite',position=[0.,0.,-20.],rotation=[0.,0.,0.],shape='circle',width_mm=100.,height_mm=100.)
        field=dict(id='offaxis',offset_mm=np.zeros(3),tilt_deg=[-10.,0.])
        targets=np.array([[0.,-2.],[0.,0.],[0.,2.]])
        result,illuminated,error=_collimated_aim(system,source,field,targets,0.)
        k=np.array([0.,np.sin(theta),np.cos(theta)])
        expected=index*((result.position_mm-np.array(source['position']))@k)
        np.testing.assert_allclose(result.opl_mm,expected,atol=2e-12)
        self.assertTrue(illuminated.all());self.assertTrue(result.valid.all())

if __name__=='__main__':unittest.main()
