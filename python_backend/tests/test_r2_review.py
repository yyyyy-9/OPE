"""Independent regressions for transmission gratings and minority route display sampling."""
from pathlib import Path
import copy,json,unittest
import numpy as np
from ope_optics.api import execute
from ope_optics.optical_model import import_model,native_document
from ope_optics.models import Surface,System,Aperture
from ope_optics.io import system_to_dict,system_from_dict
from ope_optics.interactions import transmitted_grating,grating,grating_batch
from ope_optics.arrays import Arrays
from ope_optics.propagation import display_paths

ROOT=Path(__file__).resolve().parents[2]

class UserReviewTests(unittest.TestCase):
    def test_display_keeps_minority_detected_route_and_does_not_invent_paths(self):
        def ray(i,route,termination):
            events=[dict(surface_id=route,interaction='grating'if route=='echelle'else'diffuser',accepted=True)]
            if termination=='detected':events.append(dict(surface_id='CCD',interaction='detector',accepted=True))
            return dict(id=str(i),events=events,termination=termination,weight=1/1000.)
        rays=[ray(i,'fp','escaped')for i in range(1000)]+[ray(1000+i,'echelle','detected')for i in range(5)]
        frozen=copy.deepcopy(rays);shown=display_paths(rays,20)
        self.assertTrue(any(p['events'][0]['surface_id']=='echelle'and p['termination']=='detected'for p in shown))
        self.assertLessEqual(len(shown),20);self.assertEqual(rays,frozen)
        self.assertTrue(all(any(p is original for original in rays)for p in shown))

    def test_transmission_zero_order_is_independent_snell_law(self):
        k=np.array([.3,.1,np.sqrt(1-.3**2-.1**2)])
        out=transmitted_grating(k,[0,0,1],[0,1,0],500,600,0,1.,1.5)
        expected_xy=k[:2]/1.5
        np.testing.assert_allclose(out[:2],expected_xy,atol=1e-14)
        self.assertAlmostEqual(out[2],np.sqrt(1-expected_xy@expected_xy),places=14)
        self.assertGreater(out[2],0)

    def test_transmission_conserves_tangential_wavevector_and_reciprocity(self):
        k=np.array([.1,.15,np.sqrt(1-.1**2-.15**2)])
        out=transmitted_grating(k,[0,0,1],[0,1,0],532,500,1,1.,1.4)
        self.assertAlmostEqual(1.4*out[0]-k[0],532e-6*500,places=14)
        self.assertAlmostEqual(1.4*out[1],k[1],places=14)
        # The reciprocal lattice vector is fixed in the global tangent frame;
        # reversing the ray with the same order reverses the phase-matched path.
        back=transmitted_grating(-out,[0,0,1],[0,1,0],532,500,1,1.4,1.)
        np.testing.assert_allclose(back,-k,atol=1e-14)
        self.assertIsNone(transmitted_grating(k,[0,0,1],[0,1,0],532,20000,10,1.,1.4))

    def test_existing_reflection_grating_direction_is_unchanged(self):
        k=np.array([.2,.1,np.sqrt(.95)])
        old=grating(k,[0.,0.,1.],[0.,1.,0.],500,600,1)
        actual,valid=grating_batch(k[None,:],np.array([[0,0,1]]),[0,1,0],500,600,1,1.,Arrays('numpy'))
        self.assertTrue(valid[0]);np.testing.assert_allclose(actual[0],old,atol=2e-15)

    def test_two_transmission_boundaries_match_both_schedulers_and_power(self):
        aperture=Aperture('circle',25.,25.)
        system=System((Surface('G1','grating',(0,0,10),n_after=1.5,aperture=aperture,grooves_mm=600,order=1,grating_mode='transmission',diffraction_efficiency=.8),
                       Surface('G2','grating',(0,0,20),n_before=1.5,aperture=aperture,grooves_mm=600,order=0,grating_mode='transmission',diffraction_efficiency=.9),
                       Surface('CCD','detector',(0,0,30),aperture=aperture)),500.)
        doc=dict(system=system_to_dict(system),source=dict(kind='finite',position=[0.,0.,0.],rotation=[0.,0.,0.],lambda_nm=500.,samples_x=1,samples_y=1,width_mm=1.,height_mm=1.,divergence_x_mrad=0.,divergence_y_mrad=0.))
        model=import_model(json.loads(json.dumps(doc)));a=execute('trace',model,dict(detail='full'));model['mode']='nonsequential';b=execute('trace',model,dict(detail='full'))
        self.assertEqual(len(a['hits']),1);self.assertEqual(len(b['hits']),1)
        np.testing.assert_allclose(a['hits'][0]['position_mm'],b['hits'][0]['position_mm'],atol=1e-11)
        self.assertAlmostEqual(a['paths'][0]['opl_mm'],b['paths'][0]['opl_mm'],places=11)
        for out in(a,b):
            self.assertAlmostEqual(out['hits'][0]['weight'],.72,places=13)
            self.assertAlmostEqual(sum(v for k,v in out['budget'].items()if k!='launched'),1.,places=12)

if __name__=='__main__':unittest.main()
