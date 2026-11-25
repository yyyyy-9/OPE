"""Independent physical/boundary tests for the shared Python production path."""
import copy,json,math,unittest
import numpy as np
from ope_optics.api import execute,examples
from ope_optics.scene import compile_scene,normalize
from ope_optics.nonsequential import trace_document,source_rays
from ope_optics.handoff import compute as pupil
from ope_optics.scalar import compute,propagate,source
from ope_optics.exports import csv_text

def scene():
    return dict(schema='ope-scene-v03',source=dict(position=[0,0,0],samples_x=1,samples_y=1,lambda_nm=532,width_mm=.04,height_mm=.04),components=[dict(id='ccd',name='ccd',enabled=True,type='detector',position=[0,0,30],rotation=[0,0,0],params=dict(width_mm=100,height_mm=100))])

def component(kind,id,z,**params):return dict(type=kind,id=id,name=id,enabled=True,position=[0,0,z],rotation=[0,0,0],params=params)

def wave(n=16):return dict(schema='ope-wave-v1',lambda_nm=532,index=1,grid=dict(nx=n,ny=n,dx_mm=.01,dy_mm=.01),source=dict(kind='plane'),stages=[])

class SharedSceneTests(unittest.TestCase):
    def test_finite_asphere_first_of_multiple_horizontal_roots(self):
        from ope_optics.scene import conic_hit,frame
        hit=conic_hit(np.array([-2.,0,1]),np.array([1.,0,0]),frame([0,0,0]),0,0,'sphere',5,[1,0,0,0])
        self.assertIsNotNone(hit);self.assertAlmostEqual(hit.distance,1.,places=11);np.testing.assert_allclose(hit.normal,np.array([4.,0,1])/math.sqrt(17),atol=1e-12)
    def test_finite_asphere_against_independent_bracketed_graph(self):
        from ope_optics.scene import conic_hit,frame
        from scipy.optimize import brentq
        rng=np.random.default_rng(502);R=50.;K=-.7;a4=1e-5;a6=-1e-8
        def height(x,y):q=x*x+y*y;return q/(R+math.sqrt(R*R-(1+K)*q))+a4*q*q+a6*q**3
        for _ in range(60):
            origin=np.r_[rng.uniform(-3,3,2),-10.];k=np.r_[rng.uniform(-.1,.1,2),1.];k/=np.linalg.norm(k);t=brentq(lambda t:(origin+t*k)[2]-height(*(origin+t*k)[:2]),0,40,xtol=1e-13);hit=conic_hit(origin,k,frame([0,0,0]),R,K,'sphere',20,[a4,a6,0,0]);self.assertIsNotNone(hit);self.assertAlmostEqual(hit.distance,t,places=10)
    def test_analytic_incoherent_slab_all_reflections(self):
        s=scene();s['components'].insert(0,component('plate','slab',10,material='custom',index=1.5,thickness_mm=5));s['settings']=dict(min_relative_weight=1e-12,max_events=100)
        d=trace_document(s,'full');r=d['results'];self.assertAlmostEqual(r['detector']['weight'],12/13,places=11);self.assertLess(abs(r['budget']['closure_error']),1e-12)
        first=next(v for v in r['rays']if v['status']=='detected');self.assertAlmostEqual(first['optical_path_mm'],32.5,places=12)
    def test_source_shapes_two_by_two_do_not_disappear(self):
        for shape in('circle','ellipse','rectangle'):
            s=scene();s['source'].update(shape=shape,samples_x=2,samples_y=2);r=source_rays(compile_scene(s));self.assertTrue(len(r)>0);self.assertAlmostEqual(sum(p['weight']for p in r),1)
    def test_strict_booleans_and_cylindrical_aperture_domain(self):
        for key in('enabled','fresnel_split','trace_reflection'):
            s=scene()
            if key=='enabled':s['components'][0][key]='false'
            elif key=='fresnel_split':s['settings']={key:'false'}
            else:s['components'].insert(0,component('fp','fp',5,trace_reflection='false'))
            with self.assertRaises(ValueError):compile_scene(s)
        for profile in('cylinder_u','cylinder_v'):
            s=scene();s['components'].insert(0,component('mirror','m',5,profile=profile,radius_mm=10,diameter_mm=25))
            with self.assertRaises(ValueError):compile_scene(s)
    def test_branch_limit_counts_initial_and_derived(self):
        s=scene();s['source'].update(samples_x=20,samples_y=20);s['settings']=dict(max_paths=100);r=trace_document(s)['results'];self.assertEqual(r['counts']['paths'],100);self.assertEqual(r['counts']['source_rejected'],300);self.assertAlmostEqual(r['budget']['truncated'],.75);self.assertLess(abs(r['budget']['closure_error']),1e-12)
    def test_outside_finite_stop_body_bypasses_stop(self):
        s=scene();s['source']['position']=[4,0,0];s['components'].insert(0,component('stop','stop',5,width_mm=2,height_mm=2,opening_mm=1));self.assertEqual(trace_document(s)['results']['detector']['hits'],1)
    def test_ideal_models_do_not_claim_optical_phase(self):
        for typ,p in [('fp',{}),('diffuser',dict(samples=4,sigma_x_deg=0,sigma_y_deg=0)),('ideal_group',dict(length_mm=1,mx=1,my=1)),('thin_lens',{})]:
            s=scene();s['components'].insert(0,component(typ,'functional',5,**p));r=trace_document(s,'full')['results'];self.assertTrue(r['detector_hits']);self.assertTrue(all(not q['optical_path_available']and q['optical_path_mm']is None for q in r['rays']if q['status']=='detected'))
    def test_display_sampling_does_not_change_full_detector_statistics(self):
        s=examples('prism');a=execute('trace',s,dict(detail='summary'));b=execute('trace',s,dict(detail='display'));self.assertEqual(a['results']['counts'],b['results']['counts']);self.assertEqual(a['results']['budget'],b['results']['budget']);self.assertEqual(a['results']['detectors'],b['results']['detectors']);self.assertLessEqual(len(b['display']['rays']),260);self.assertNotIn('rays',b['results'])
    def test_csv_only_text_is_escaped(self):
        text=csv_text([['=name',' -name','@x',-3.2,2.1]]);self.assertIn("'=name",text);self.assertIn(",' -name,",text);self.assertIn(',-3.2,2.1',text)

class ScalarTests(unittest.TestCase):
    def test_zero_distance_identity_including_evanescent_grid(self):
        for method in('asm','blas','fresnel'):
            for ev in('decay','discard'):
                w=wave();w['grid'].update(dx_mm=.0001,dy_mm=.0001);w['source'].update(kind='complex_grid',normalization='as_provided',re=np.tile([1.,-1.],128).tolist(),im=[0.]*256);w['stages']=[dict(id='free',type='propagate',z_mm=0,method=method,padding=2,evanescent=ev)];r=compute(w);np.testing.assert_array_equal(r['field']['re'],w['source']['re']);np.testing.assert_array_equal(r['field']['im'],w['source']['im'])
    def test_fft_plane_wave_exact_eigenfunction(self):
        w=wave(32);g=w['grid'];g.update(dx_mm=.001,dy_mm=.001);x,y=np.meshgrid(np.arange(32),np.arange(32));U=np.exp(2j*math.pi*(3*x+2*y)/32);w['source'].update(kind='complex_grid',normalization='as_provided',re=U.real.ravel().tolist(),im=U.imag.ravel().tolist());z=.02;w['stages']=[dict(id='p',type='propagate',z_mm=z,method='asm',padding=1)];r=compute(w);lam=.000532;fx=3/(32*.001);fy=2/(32*.001);q=lam**2*(fx*fx+fy*fy);phase=2*math.pi*z/lam*math.sqrt(1-q);expected=U*np.exp(1j*phase);actual=(np.array(r['field']['re'])+1j*np.array(r['field']['im'])).reshape(U.shape);np.testing.assert_allclose(actual,expected,atol=6e-14,rtol=0);self.assertAlmostEqual(r['metrics']['power'],r['input_metrics']['power'],places=15)
    def test_fraunhofer_discrete_power(self):
        w=wave();rng=np.random.default_rng(44);w['source'].update(kind='complex_grid',re=rng.normal(size=256).tolist(),im=rng.normal(size=256).tolist());w['stages']=[dict(id='p',type='propagate',z_mm=1000,method='fraunhofer')];r=compute(w);self.assertAlmostEqual(r['metrics']['power'],1.,places=13)
    def test_phase_map_units_and_sampling_explicit(self):
        w=wave();w['stages']=[dict(id='phase',type='phase',map=dict(nx=16,ny=16,dx_mm=.01,dy_mm=.01,unit='rad',reference_lambda_nm=633,values=[0.]*256))]
        with self.assertRaises(ValueError):compute(w)
        w['stages'][0]['map'].update(unit='opd_nm',dx_mm=.02)
        with self.assertRaises(ValueError):compute(w)
    def test_coherent_free_pupil_area_and_flat_phase(self):
        s=scene();s['components'][0]['position']=[0,0,2];w=wave(8);w.update(handoff=dict(mode='geometric_pupil',target_id='ccd',seed_samples=9));s['wave']=w;r=pupil(s);self.assertAlmostEqual(r['handoff']['normal_flux_power'],1.,places=10);self.assertLess(max(abs(v)for v in r['field']['im']),1e-8);self.assertAlmostEqual(r['input_metrics']['power'],1.,places=10);self.assertEqual(r['handoff']['max_opl_difference_mm'],0)
    def test_handoff_does_not_accept_power_only_fp(self):
        s=scene();s['components'].insert(0,component('fp','filter',5));s['wave']=wave(8);s['wave']['handoff']=dict(mode='geometric_pupil',target_id='ccd',seed_samples=9)
        with self.assertRaisesRegex(ValueError,'unsupported coherent'):pupil(s)

if __name__=='__main__':unittest.main()
