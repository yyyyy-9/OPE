"""Scientific regressions; run with unittest (also bundled in the research release ZIP)."""
from dataclasses import replace
from pathlib import Path
import json,subprocess,unittest
import numpy as np
from numpy.testing import assert_allclose
import torch
from scipy.optimize import brentq
from ope_optics import Surface,System,Aperture,Rays,trace,ReferenceSphere,opd,resample_opd,from_ope
from ope_optics.api import examples
from ope_optics.examples import pupil,bench_system,inverse_demo
from ope_optics.arrays import Arrays
from ope_optics.core import sag_gradient

ROOT=Path(__file__).resolve().parents[2]
AP=Aperture(width_mm=100,height_mm=100)


class CPUOpticsTests(unittest.TestCase):
    def test_slab_analytic(self):
        angle=np.pi/6;inside=np.arcsin(np.sin(angle)/1.5)
        s=System((Surface('in',origin_mm=(0,0,10),n_after=1.5,aperture=AP),
            Surface('out',origin_mm=(0,0,15),n_before=1.5,aperture=AP),
            Surface('d',kind='detector',origin_mm=(0,0,40),aperture=AP)))
        r=Rays([[0.,0.,0.]],[[np.sin(angle),0.,np.cos(angle)]])
        for backend in ('numpy','torch'):
            out=trace(s,r,backend=backend)
            assert_allclose(out.position_mm,[[35*np.tan(angle)+5*np.tan(inside),0,40]],atol=2e-12)
            assert_allclose(out.direction,r.direction,atol=2e-14)
            assert_allclose(out.opl_mm,[35/np.cos(angle)+7.5/np.cos(inside)],atol=2e-12)

    def test_numpy_torch_vectorized_and_labels(self):
        rays=Rays.collimated(pupil(1025,1.5),(9.,-7.));copy=rays.pupil_xy_mm.copy()
        system=bench_system(50)
        a=trace(system,rays,history=True);b=trace(system,rays,backend='torch')
        for name in ('position_mm','direction','opl_mm'):
            assert_allclose(getattr(a,name),getattr(b,name).detach(),atol=3e-12,rtol=2e-14)
        self.assertEqual(len(a.history),50)
        assert_allclose(a.pupil_xy_mm,copy,atol=0,rtol=0)

    def test_local_rotation_and_reflection(self):
        mirror=Surface('mirror',kind='mirror',origin_mm=(0,0,10),rotation_deg=(0,30,0),aperture=AP)
        det=Surface('return',kind='detector',origin_mm=(0,0,-5),aperture=AP)
        rays=Rays.collimated([[0.,0.]])
        for backend in ('numpy','torch'):
            out=trace(System((mirror,det)),rays,backend=backend)
            assert_allclose(out.direction,[[-np.sin(np.pi/3),0,-.5]],atol=2e-14)
            assert_allclose(out.position_mm,[[-15*np.sqrt(3),0,-5]],atol=2e-12)
            assert_allclose(out.opl_mm,[40],atol=2e-12)

    def test_intersection_independent_brent(self):
        s=Surface('a',kind='mirror',origin_mm=(.1,-.2,30),radius_mm=60,conic=-.4,asphere=(2e-6,1e-9),aperture=AP)
        r=Rays.collimated([[1.,-.5]],(20.,-10.))
        o=r.position_mm[0];k=r.direction[0]
        def f(t):
            p=o+k*t-np.asarray(s.origin_mm)
            sag=sag_gradient(p[0],p[1],1/s.radius_mm,s.conic,s.asphere,Arrays('numpy'))[0]
            return p[2]-sag
        t=brentq(f,20,40,xtol=1e-13)
        out=trace(System((s,)),r)
        assert_allclose(out.position_mm,[o+k*t],atol=2e-12)

    def test_aperture_masks(self):
        xy=[[0,0],[1.5,0],[0,1.5],[2.5,0]];r=Rays.collimated(xy)
        for ap,expected in [(Aperture('circle',4,4),3),(Aperture('ellipse',4,2),2),
                            (Aperture('rectangle',4,4),3),(Aperture('annular',4,4,2),2)]:
            for backend in ('numpy','torch'):
                s=Surface('stop',kind='stop',aperture=ap)
                a=trace(System((s,)),r,backend=backend)
                self.assertEqual(int(a.valid.sum()),expected);self.assertEqual(float(a.weight.sum()),expected)
        block=Surface('block',kind='block',aperture=Aperture('circle',4,4))
        self.assertEqual(int(trace(System((block,)),r).valid.sum()),1)

    def test_tir_and_bad_inputs_rejected(self):
        s=Surface('tir',n_before=1.5,n_after=1.,aperture=AP)
        system=System((s,),input_index=1.5);r=Rays([[0.,0.,0.]],[[.9,0.,np.sqrt(1-.9**2)]])
        for backend in ('numpy','torch'):
            with self.assertRaisesRegex(ValueError,'total internal'):trace(system,r,backend=backend)
            out=trace(system,r,backend=backend,strict=False)
            self.assertEqual(int(out.status[0]),3);self.assertEqual(float(out.weight.sum()),0)
        with self.assertRaises(ValueError):trace(system,Rays([],[]))
        with self.assertRaises(ValueError):Surface('invalid',radius_mm=10,aperture=AP)
        with self.assertRaises(ValueError):trace(bench_system(),Rays.collimated([[0,0]]),overrides={'missing':{}})

    def test_phase_autograd_opd_and_ray_bending(self):
        system=bench_system(20);rays=Rays.collimated(pupil(11),(.9,-.7))
        theta=torch.tensor([2.,-3.,25.,-8.,4.,3.,-2.,1.],dtype=torch.float64,requires_grad=True)
        out=trace(system,rays,backend='torch',overrides={'phase':{'phase_coeff_nm':theta}})
        zero=trace(system,rays)
        self.assertGreater(float(abs(out.position_mm.detach().numpy()-zero.position_mm).max()),1e-7)
        ref=ReferenceSphere((0,0,300),tuple(zero.position_mm[0]),float(zero.opl_mm[0]))
        linear=torch.linspace(-1,1,len(rays.position_mm),dtype=torch.float64)
        value=(opd(out,ref)['opd_nm']*linear).sum()
        grad=torch.autograd.grad(value,theta)[0].detach().numpy()
        def function(x):
            res=trace(system,rays,overrides={'phase':{'phase_coeff_nm':x}})
            return float(np.dot(opd(res,ref)['opd_nm'],linear.numpy()))
        fd=[];eps=.02
        for i in range(8):
            a=theta.detach().numpy().copy();b=a.copy();a[i]+=eps;b[i]-=eps
            fd.append((function(a)-function(b))/(2*eps))
        assert_allclose(grad,fd,atol=2e-5,rtol=1e-5)

    def test_surface_gradient_and_torch_gradcheck(self):
        rays=Rays.collimated(pupil(5),(.9,-.7));system=bench_system(20)
        x=torch.tensor(.08,dtype=torch.float64,requires_grad=True)
        def metric(x):
            origin=torch.stack((x,x*0,x*0+10))
            out=trace(system,rays,backend='torch',overrides={'front_0':{'origin_mm':origin}})
            return out.position_mm[:,:2].sum()+out.opl_mm.sum()*.1
        self.assertTrue(torch.autograd.gradcheck(metric,(x,),eps=1e-4,atol=2e-7,rtol=2e-5))

    def test_reference_sphere_zero_and_fixed_pupil(self):
        xy=pupil(33,2);p=np.column_stack((xy,np.zeros(len(xy))))
        dist=np.linalg.norm(p-[0,0,100],axis=1);length=200-dist
        r=Rays(p,np.tile([0,0,1.],(len(xy),1)),pupil_xy_mm=xy,opl_mm=length)
        out=trace(System((Surface('plane',kind='plane',origin_mm=(0,0,10),aperture=AP),)),r)
        # For an ideal converging sphere at z=10, choose explicit OPL state there.
        out.opl_mm=200-np.linalg.norm(out.position_mm-[0,0,100],axis=1)
        wf=opd(out,ReferenceSphere((0,0,100),tuple(out.position_mm[0]),float(out.opl_mm[0])))
        assert_allclose(wf['opd_nm'],0,atol=3e-8)
        assert_allclose(wf['pupil_xy_mm'],xy)
        q=resample_opd(wf,xy[:4]);assert_allclose(q,0,atol=3e-8)
        with self.assertRaises(ValueError):ReferenceSphere((0,0,0),(0,0,0),0.)

    def test_nonlinear_phase_fit_and_scipy_fallback(self):
        torch.set_num_threads(1)
        for method in ('torch-lbfgs','scipy-lbfgs'):
            result=inverse_demo(method,count=33,max_iterations=50)
            self.assertLess(result['rms_after_nm'],result['rms_before_nm']*.001)
            self.assertLess(result['held_out_rms_nm'],.01)

    def test_adapter_rejects_nonsequential_and_range(self):
        doc={'schema':'ope-v03','scene':examples('singlet')}
        doc['scene']['settings']['fresnel_split']=True
        with self.assertRaises(ValueError):from_ope(doc)
        doc['scene']['settings']['fresnel_split']=False
        doc['scene']['source']['lambda_nm']=193.35
        with self.assertRaisesRegex(ValueError,'extrapolation'):from_ope(doc)

    def test_batched_gradient_counts_every_ray(self):
        system=bench_system(20);xy=pupil(119)
        def calculate(chunk):
            coeff=torch.tensor([0.,0.,25.,-8.,4.,3.,-2.,1.],dtype=torch.float64,requires_grad=True)
            loss_value=0.
            for i in range(0,len(xy),chunk):
                out=trace(system,Rays.collimated(xy[i:i+chunk],(2.,-1.)),backend='torch',overrides={'phase':{'phase_coeff_nm':coeff}})
                loss=(out.position_mm[:,:2].square().sum()*1e6+out.opl_mm.sum()*.001)/len(xy)
                loss_value+=float(loss.detach());loss.backward()
            return loss_value,coeff.grad.numpy()
        full,g=calculate(len(xy));batched,h=calculate(23)
        assert_allclose(full,batched,atol=1e-9)
        assert_allclose(g,h,atol=1e-11,rtol=1e-12)

    def test_numpy_does_not_import_torch(self):
        script='''
import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name=='torch' or name.startswith('torch.'):raise ImportError('Torch intentionally unavailable')
    return original(name,*args,**kwargs)
builtins.__import__=blocked
from ope_optics import Surface,System,Rays,trace
r=trace(System((Surface('d',kind='detector'),)),Rays.collimated([[0.,0.]]))
assert r.valid.all()
'''
        import sys
        subprocess.run([sys.executable,'-c',script],check=True,capture_output=True)


if __name__=='__main__':unittest.main()
