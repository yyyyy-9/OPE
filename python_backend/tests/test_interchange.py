"""Analytic reference constraints, high-NA roots and reusable prescription transport."""
from pathlib import Path
import copy
import json
import unittest
import numpy as np
from numpy.testing import assert_allclose
from ope_optics import Aperture,Surface,System,Rays,trace
from ope_optics.interchange import from_reviewed_table,to_ope,from_ope,validate
from ope_optics.io import system_from_dict

ROOT=Path(__file__).resolve().parents[2]


class InterchangeTests(unittest.TestCase):
    def test_signed_reference_is_constraint_not_extra_propagation(self):
        ap=Aperture(shape='unbounded')
        physical=(Surface('in',origin_mm=(0,0,10),n_after=1.5,aperture=ap),
                  Surface('out',origin_mm=(0,0,15),n_before=1.5,aperture=ap),
                  Surface('image',kind='detector',origin_mm=(0,0,40),aperture=ap))
        references=(Surface('future',kind='reference',origin_mm=(0,0,30),aperture=ap),
                    Surface('behind',kind='reference',origin_mm=(0,0,-5),aperture=ap))
        theta=.12;rays=Rays([[0,0,0]],[[0,np.sin(theta),np.cos(theta)]])
        internal=np.arcsin(np.sin(theta)/1.5)
        for backend in ('numpy','torch'):
            actual=trace(System(references+physical),rays,backend=backend,history=True)
            assert_allclose(actual.position_mm,[[0,35*np.tan(theta)+5*np.tan(internal),40]],atol=1e-12)
            assert_allclose(actual.opl_mm,[35/np.cos(theta)+7.5/np.cos(internal)],atol=1e-12)
            self.assertTrue(actual.history[1]['virtual'])
            self.assertLess(float(actual.history[1]['opl_mm'][0]),0)
        small=Aperture(width_mm=2,height_mm=2)
        blocked=Surface('check',kind='reference',origin_mm=(0,0,30),aperture=small)
        actual=trace(System((blocked,)+physical),rays)
        self.assertFalse(actual.valid[0]);self.assertEqual(actual.status[0],1)

    def test_high_na_sphere_with_vertex_seed_outside_sag_domain(self):
        # The known point is on the front sphere; its ray crosses z=0 at y>R.
        target=np.array([0.,55.,60-np.sqrt(60**2-55**2)])
        start=np.array([0.,70.,-2.]);direction=target-start;direction/=np.linalg.norm(direction)
        intercept=start-direction*start[2]/direction[2]
        self.assertGreater(abs(intercept[1]),60)
        system=System((Surface('sphere',radius_mm=60,origin_mm=(0,0,0),n_after=1.5,
                               aperture=Aperture(width_mm=119,height_mm=119)),))
        for backend in ('numpy','torch'):
            actual=trace(system,Rays(np.array([start]),np.array([direction])),backend=backend)
            assert_allclose(actual.position_mm,[target],atol=1e-11)


    def test_reject_non_boolean_aiming_and_nonzero_r2_asphere(self):
        from ope_optics.api import examples
        ex = from_ope(examples('singlet', fmt='model'))
        for value in ('false', 0):
            bad = copy.deepcopy(ex)
            bad['configuration']['robust_ray_aiming'] = value
            with self.assertRaises(ValueError):
                validate(bad)
        bad = copy.deepcopy(ex)
        bad['rows'][2]['surface_type'] = 'even_asphere'
        bad['rows'][2]['even_coefficients'] = [{'power': 2, 'value': '0.001'}]
        with self.assertRaisesRegex(ValueError, r'r\^2'):
            to_ope(bad)


if __name__=='__main__':unittest.main()
