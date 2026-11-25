"""Independent optical-analysis, fixed-pupil and full gradient acceptance cases."""
from pathlib import Path
from dataclasses import replace
import unittest,json
import numpy as np
from numpy.testing import assert_allclose
import torch
from ope_optics import Rays,Surface,System,Aperture,trace
from ope_optics.analysis import (spot_statistics,paraxial_pupils,aim_fixed_pupil,projected_pupil,
    fixed_grid_wavefront,wavelength_system)
from ope_optics.workflow import analyze,compensate,prepare_document,sample_grid,safe_phase_plane,field_reference
from ope_optics.io import system_from_dict

ROOT=Path(__file__).resolve().parents[2]


class AnalysisTests(unittest.TestCase):
 def test_weighted_spot_definition(self):
  r=spot_statistics([[0,0,0],[2,0,0],[0,2,0]],[1,2,1])
  assert_allclose(r['centroid_mm'],[1,.5],atol=1e-14)
  self.assertAlmostEqual(r['rms_radius_mm'],np.sqrt(1.75),13)

 def test_paraxial_bare_stop_and_telecentric_limit(self):
  s=System((Surface('stop',kind='stop',origin_mm=(0,0,10)),Surface('out',kind='plane',origin_mm=(0,0,20))))
  p=paraxial_pupils(s,'stop');self.assertEqual(p['entrance_z_mm'],10);self.assertEqual(p['exit_z_mm'],10)
  s=System((Surface('stop',kind='stop',origin_mm=(0,0,0)),Surface('refract',origin_mm=(0,0,200),radius_mm=100,n_after=1.5)))
  self.assertIsNone(paraxial_pupils(s,'stop')['exit_z_mm'])

 def test_finite_object_aiming_analytic(self):
  s=System((Surface('plane',kind='plane',origin_mm=(0,0,20)),))
  xy=np.array([[0.,0.],[1,2],[-2,1]])
  a=aim_fixed_pupil(s,[0,0,0],xy,10.)
  assert_allclose(a['slopes'],xy/10,atol=1e-11)
  pp,_=projected_pupil(a['result'],10.);assert_allclose(pp[:,:2],xy,atol=1e-10)

 def test_exact_sphere_independent_plane_wave_formula(self):
  # Finite point source at origin emits a perfect diverging spherical wave.
  # In a bare medium, path to P is sqrt(r²+z²). The near root of the
  # reference sphere centered at (0,0,100), radius 90, is analytic.
  s=System((Surface('plane',kind='plane',origin_mm=(0,0,20)),))
  xy=np.array([[0.,0.],[.2,0],[-.2,0],[0,.2],[0,-.2]])
  w=fixed_grid_wavefront(s,[0,0,0],xy,10.,[0,0,100.])
  slopes=xy/10;k=np.column_stack((slopes,np.ones(len(xy))));k/=np.linalg.norm(k,axis=1,keepdims=True)
  # Direct source-ray / sphere intersection, independent of exit-plane path.
  b=-100*k[:,2];c=100**2-90**2
  distance=-b-np.sqrt(b*b-c)
  expected=(distance-distance[0])*1e6;expected-=expected.mean()
  assert_allclose(w['opd_nm'],expected,atol=3e-8,rtol=0)

 def test_fixed_pupil_phase_gradient_against_reaimed_finite_difference(self):
  ap=Aperture(width_mm=30,height_mm=30)
  s=System((Surface('phase',kind='phase',origin_mm=(0,0,10),phase_radius_mm=2,aperture=ap),
    Surface('a',origin_mm=(0,0,40),radius_mm=75,n_after=1.5,aperture=ap),
    Surface('b',origin_mm=(0,0,45),radius_mm=-75,n_before=1.5,aperture=ap)))
  xy=np.array([[0.,0.],[.5,0],[-.5,0],[0,.5],[0,-.5],[.3,.3]])
  theta=torch.tensor([2.,-3.,25.,-8.,4.,3.,-2.,1.],dtype=torch.float64,requires_grad=True)
  weights=np.linspace(-1,1,len(xy))
  def fn(c,backend):
   w=fixed_grid_wavefront(s,[0,.2,0],xy,60.,[0,-.2,120],backend=backend,overrides={'phase':{'phase_coeff_nm':c}})
   if backend=='torch':return (w['opd_nm']*torch.tensor(weights,dtype=torch.float64)).sum()
   return np.dot(w['opd_nm'],weights)
  grad=torch.autograd.grad(fn(theta,'torch'),theta)[0].numpy();fd=[]
  for j in range(8):
   p=theta.detach().numpy().copy();m=p.copy();p[j]+=.05;m[j]-=.05
   fd.append((fn(p,'numpy')-fn(m,'numpy'))/.1)
  assert_allclose(grad,fd,atol=2e-5,rtol=5e-4)

 def test_explicit_reference_radius_against_source_sphere_intersection(self):
  s=System((Surface('plane',kind='plane',origin_mm=(0,0,20)),))
  xy=np.array([[0.,0.],[.2,0],[-.2,0],[0,.2],[.12,.15]])
  k=np.column_stack((xy/10,np.ones(len(xy))));k/=np.linalg.norm(k,axis=1,keepdims=True)
  for radius in [85.,90.,95.]:
   w=fixed_grid_wavefront(s,[0,0,0],xy,10.,[0,0,100.],reference_radius_mm=radius)
   b=-100*k[:,2];distance=-b-np.sqrt(b*b-(100**2-radius**2))
   expected=distance*1e6;expected-=expected.mean()
   assert_allclose(w['opd_nm'],expected,atol=4e-8,rtol=0)
   self.assertEqual(w['reference']['sphere_radius_mm'],radius)
  with self.assertRaises(ValueError):fixed_grid_wavefront(s,[0,0,0],xy,10.,[0,0,100.],reference_radius_mm=-90)
  with self.assertRaises(ValueError):fixed_grid_wavefront(s,[0,0,0],xy,10.,[0,0,100.],reference_radius_mm='90')

 def test_nonlinear_compensation_and_linear_retrace(self):
  d=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'))
  r=compensate(d,{'grid_size':5,'max_iterations':8})
  self.assertLess(r['objective_after_nm2'],r['objective_before_nm2'])
  self.assertTrue(np.isfinite(r['linear_comparison']['linear_coeff_retraced_rms_nm']))
  self.assertEqual(len(r['coeff_nm']),8);self.assertEqual(len(r['held_out']),2)
  self.assertEqual(r['optimizer']['iteration_limit'],8)

 def test_material_models_and_no_extrapolation(self):
  s=System((Surface('a',origin_mm=(0,0,10),n_after=1.5),Surface('b',origin_mm=(0,0,15),n_before=1.5)))
  models={'a':{'after':'silica'},'b':{'before':'silica'}}
  blue=wavelength_system(s,450,models);red=wavelength_system(s,650,models)
  self.assertGreater(blue.surfaces[0].n_after,red.surfaces[0].n_after)
  with self.assertRaises(ValueError):wavelength_system(s,193.35,models)
  self.assertEqual(wavelength_system(s,450).surfaces[0].n_after,1.5)

 def test_multifield_and_multiwavelength_analysis(self):
  d=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'))
  d['analysis'].update(wavelengths_nm=[450,650],grid_size=7,rings=2)
  d['dispersion']={'front':{'after':'silica'},'back':{'before':'silica'}}
  r=analyze(d);self.assertEqual(len(r['analyses']),6)
  self.assertNotEqual(r['analyses'][0]['spot']['rms_radius_mm'],r['analyses'][3]['spot']['rms_radius_mm'])
  self.assertTrue(all(a['wavefront']['aiming_max_error_mm']<2e-9 for a in r['analyses']))

 def test_input_counts_rejected(self):
  d=json.loads((ROOT/'python_backend/examples/sequential_singlet.json').read_text(encoding='utf-8'))
  d['analysis']['grid_size']=18
  with self.assertRaises(ValueError):prepare_document(d)
  d['analysis']['grid_size']=7;d['analysis']['rings']=True
  with self.assertRaises(ValueError):prepare_document(d)
  d['analysis']['rings']=2;d['analysis']['object_cone_rad']=-1
  with self.assertRaises(ValueError):prepare_document(d)
  d['analysis']['object_cone_rad']=.06;d['system']['surfaces'][0]['n_before']='1'
  with self.assertRaises(ValueError):system_from_dict(d)


if __name__=='__main__':unittest.main()
