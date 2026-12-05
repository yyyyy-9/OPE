"""Verification tests for:
1. Unified Surface Primitives: Fringe/Noll Zernike Freeforms & Bicubic Hermite Grid Sag
2. Differentiable Multi-Field Phase & Zernike Freeform Sag Wavefront Compensation
3. Vectorized Struct-of-Arrays (SoA) Non-Sequential Engine (Equivalence + 250k+ Ray Throughput)
4. Uniaxial Birefringent Crystal o/e Splitting, Spatial Walk-Off & Waveplate OPL Retardation
5. Gradient-Index (GRIN) / Thermal Lens Sharma RK4 Propagation & External SMM Coating Hook
"""
import copy
import math
import time
import unittest
import numpy as np

from ope_optics.api import examples, execute
from ope_optics.nonsequential import evaluate as scalar_ns_evaluate
from ope_optics.ns_batch import trace_scene_soa
from ope_optics.optical_model import describe, normalize, physical_scene
from ope_optics.propagation import trace_model
from ope_optics.surface_primitives import eval_grid_sag_grad, eval_zernike_sag_grad


class FreeformSoABirefGrinCompensationTests(unittest.TestCase):

    def test_zernike_fringe_and_measured_grid_sag_closed_loop(self):
        # 1) Analytic check of Cartesian Fringe Zernike Z5 (r^2 cos 2theta = u^2 - v^2) & Z9 (6r^4 - 6r^2 + 1)
        xs = np.array([0.0, 5.0, -3.0, 4.0])
        ys = np.array([0.0, 0.0, 4.0, -2.0])
        R_norm = 10.0
        coeffs = np.zeros(9)
        coeffs[4] = 0.002   # Z5 = u^2 - v^2 (2 um)
        coeffs[8] = -0.001  # Z9 = 6 q^2 - 6 q + 1 (-1 um)
        z, gx, gy = eval_zernike_sag_grad(xs, ys, coeffs, R_norm, indexing='fringe')
        u, v = xs / R_norm, ys / R_norm
        q = u * u + v * v
        z_exp = 0.002 * (u * u - v * v) - 0.001 * (6.0 * q * q - 6.0 * q + 1.0)
        gx_exp = (0.002 * (2.0 * u) - 0.001 * (24.0 * q * u - 12.0 * u)) / R_norm
        gy_exp = (0.002 * (-2.0 * v) - 0.001 * (24.0 * q * v - 12.0 * v)) / R_norm
        np.testing.assert_allclose(z, z_exp, atol=1e-15)
        np.testing.assert_allclose(gx, gx_exp, atol=1e-15)
        np.testing.assert_allclose(gy, gy_exp, atol=1e-15)

        # 2) Measured Grid Sag parabolic surface z(x, y) = -(x^2 + y^2) / (2 * 200) on a mirror -> focal length f = 100 mm!
        nx = ny = 41
        dx = dy = 0.5  # covers [-10, 10] mm
        xg = (np.arange(nx) - 0.5 * (nx - 1)) * dx
        yg = (np.arange(ny) - 0.5 * (ny - 1)) * dy
        xx, yy = np.meshgrid(xg, yg)
        # Concave mirror facing -Z? In OPE mirror at z=100 with rotation [0,0,0] faces +Z; incident from z=0 (+Z) reflects with R = -200 -> z(x,y) = -(x^2+y^2)/400!
        z_map = -(xx ** 2 + yy ** 2) / 400.0
        grid_spec = dict(nx=nx, ny=ny, dx_mm=dx, dy_mm=dy, z_mm=z_map.tolist())

        # Check bicubic Hermite spline reproduces quadratic z & exact slopes to machine precision inside interior!
        zt, gxt, gyt = eval_grid_sag_grad(np.array([2.3, -4.1]), np.array([-1.7, 3.2]), grid_spec)
        np.testing.assert_allclose(zt, -((np.array([2.3, -4.1]) ** 2 + np.array([-1.7, 3.2]) ** 2) / 400.0), atol=1e-14)
        np.testing.assert_allclose(gxt, -np.array([2.3, -4.1]) / 200.0, atol=1e-13)
        np.testing.assert_allclose(gyt, -np.array([-1.7, 3.2]) / 200.0, atol=1e-13)

        # Put this GridSag mirror into an OPE model and verify focus at z = 0 mm + 3D mesh generation!
        m = examples('folded_mirror', fmt='model')
        m['illumination'].update(position=[0., 0., -20.], width_mm=10., height_mm=10., samples_x=11, samples_y=11, lambda_nm=500., wavelengths_nm=[500.], wavelength_weights=[1.])
        m1 = m['elements'][0]
        m1.update(position_mm=[0., 0., 100.], rotation_deg=[0., 0., 0.])
        m1['parameters']['geometry'] = dict(profile='grid_sag', radius_mm=0.0, conic=0.0, asphere=[], grid_sag=grid_spec)
        m1['parameters']['aperture'] = dict(shape='circle', width_mm=16.0, height_mm=16.0, inner_mm=0.0)
        det = m['elements'][1]
        det.update(position_mm=[0., 0., 0.], rotation_deg=[0., 0., 0.])
        det['parameters']['aperture'] = dict(shape='rectangle', width_mm=10.0, height_mm=10.0, inner_mm=0.0)
        m['analysis']['stop_id'] = 'M1'

        desc = describe(m)
        self.assertEqual(len(desc['surfaces']), 2)
        tr = trace_model(m, detail='hits')
        self.assertGreater(len(tr['hits']), 50)
        rms_spot = tr['detectors'][0]['rms_radius_mm']
        self.assertLess(rms_spot, 2e-4)

    def test_wavefront_phase_and_zernike_freeform_sag_autograd_compensation(self):
        # Build a spherical singlet with strong spherical aberration + astigmatism across two fields
        m = examples('singlet', fmt='model')
        m['illumination']['fields'] = [
            dict(id='axis', name='0 mm', offset_mm=[0., 0., 0.], tilt_deg=[0., 0.], weight=1.0),
            dict(id='off_1mm', name='1 mm', offset_mm=[0., 1.0, 0.], tilt_deg=[0., 0.], weight=1.0),
        ]
        m['illumination']['cone_half_angle_rad'] = 0.06

        # 1) 16-term Fringe Zernike aperture-stop phase plate optimization (`actuator='phase'`)
        comp_phase = execute('compensate', m, dict(
            method='torch-lbfgs',
            actuator='phase',
            zernike_terms=16,
            zernike_indexing='fringe',
            grid_size=11,
            max_iterations=30,
            regularization=1e-9,
        ))
        self.assertEqual(comp_phase['engine'], 'wavefront-torch-autograd-v2')
        self.assertLess(comp_phase['rms_after_nm'], comp_phase['rms_before_nm'] * 0.25)

        # 2) Deformable/freeform Zernike surface sag optimization (`actuator='zernike_sag'` on L1_front)
        m_onaxis = copy.deepcopy(m)
        m_onaxis['illumination']['fields'] = m_onaxis['illumination']['fields'][:1]
        comp_sag = execute('compensate', m_onaxis, dict(
            method='torch-lbfgs',
            actuator='zernike_sag',
            surface_id='L1_front',
            zernike_terms=9,
            zernike_indexing='fringe',
            grid_size=11,
            max_iterations=30,
            regularization=1e-10,
        ))
        self.assertLess(comp_sag['rms_after_nm'], 0.5)
        self.assertIsNotNone(comp_sag['compensated_model'])
        perf_after = execute('performance', comp_sag['compensated_model'], dict(grid_size=17, fft_size=64, defocus_samples=5))
        self.assertLess(perf_after['analyses'][0]['wavefront']['rms_nm'], 1.0)

    def test_soa_wavefront_batch_equivalence_and_250k_ray_throughput(self):
        # 1) Exact equivalence against scalar nonsequential engine (with Fresnel ghost splitting + splitter + polarized field)
        m = examples('splitter', fmt='model')
        m['media']['bk7'] = dict(name='BK7', model='bk7', index=1.5168)
        lens_el = dict(
            id='L_pre', name='Pre Lens', type='lens', enabled=True,
            position_mm=[0., 0., 20.], rotation_deg=[0., 0., 0.],
            parameters=dict(
                diameter_mm=20.0, thickness_mm=4.0, radius1_mm=100.0, radius2_mm=-100.0,
                conic1=0.0, conic2=0.0, a4_1=0.0, a6_1=0.0, a8_1=0.0, a10_1=0.0,
                a4_2=0.0, a6_2=0.0, a8_2=0.0, a10_2=0.0, profile='sphere',
                medium_id='bk7', absorb_edge=True, wedge_x_deg=0.0, wedge_y_deg=0.0,
            ),
        )
        m['elements'].insert(0, lens_el)
        m['illumination'].update(samples_x=15, samples_y=15)
        m = normalize(m)

        jones = [[1.0, 0.0], [0.0, 1.0]]
        soa_res = trace_scene_soa(m, jones_uv=jones, capture_hits=True, display_limit=100)
        sc_res = scalar_ns_evaluate(physical_scene(m), capture=True, jones_uv=jones)

        for key in ('launched', 'detected', 'absorbed', 'escaped', 'error'):
            self.assertAlmostEqual(soa_res['budget'][key], sc_res['budget'][key], places=12)
        self.assertAlmostEqual(abs(soa_res['budget']['closure_error']), 0.0, places=12)
        self.assertEqual(soa_res['counts']['received'], sc_res['counts']['received'])

        # 2) High-throughput benchmark: 501 x 501 = 251,001 source rays (> 500,000 Fresnel branches!)
        m_big = copy.deepcopy(m)
        m_big['illumination'].update(shape='rectangle', samples_x=501, samples_y=501)
        m_big['tracing']['max_paths'] = 1500000
        t0 = time.perf_counter()
        res_big = trace_model(m_big, detail='summary')
        elapsed = time.perf_counter() - t0
        self.assertEqual(res_big['counts']['released'], 501 * 501)
        self.assertGreater(res_big['counts']['received'], 500000)
        self.assertLess(abs(res_big['budget']['closure_error']), 1e-11)
        self.assertLess(elapsed, 12.0, f'SoA 251k-ray trace took {elapsed:.2f}s (expected < 12s)')

    def test_birefringent_calcite_walkoff_and_waveplate_retardation(self):
        # 1) Uniaxial Calcite beam displacer: no=1.6584, ne=1.4864, thickness d=10 mm, optic axis at 45 deg in X-Z plane
        no, ne = 1.6584, 1.4864
        d_mm = 10.0
        # Exact analytical spatial walk-off for normal incidence along +Z with c = [sin45, 0, cos45]:
        expected_walkoff_x = d_mm * ((ne ** 2 - no ** 2) * 0.5) / (0.5 * no ** 2 + 0.5 * ne ** 2)

        m = examples('splitter', fmt='model')
        m['media']['calcite'] = dict(
            name='Calcite',
            model='birefringent',
            index=no,
            no=no,
            ne=ne,
            optic_axis=[1.0, 0.0, 1.0],
            optic_axis_frame='local',
        )
        m['illumination'].update(
            position=[0., 0., 0.], rotation=[0., 0., 0.],
            kind='finite', shape='rectangle', width_mm=0.2, height_mm=0.2,
            samples_x=3, samples_y=3, divergence_x_mrad=0.0, divergence_y_mrad=0.0,
            lambda_nm=589.3, wavelengths_nm=[589.3], wavelength_weights=[1.0],
        )
        m['tracing']['fresnel_split'] = False
        m['elements'] = [
            dict(id='calc_plate', name='Calcite Displacer', type='plate', enabled=True,
                 position_mm=[0., 0., 10.], rotation_deg=[0., 0., 0.],
                 parameters=dict(diameter_mm=25.0, thickness_mm=d_mm, medium_id='calcite', absorb_edge=True, wedge_x_deg=0.0, wedge_y_deg=0.0)),
            dict(id='cam', name='Detector', type='detector', enabled=True,
                 position_mm=[0., 0., 30.], rotation_deg=[0., 0., 0.],
                 parameters=dict(shape='rectangle', width_mm=10.0, height_mm=10.0, pixels_x=128, pixels_y=128, absorb=True)),
        ]
        # 45-deg linear polarization excites both o (along Y) and e (along X) modes!
        tr = trace_model(m, detail='hits', jones_uv=[[1.0, 0.0], [1.0, 0.0]])
        self.assertEqual(len(tr['hits']), 18)  # 9 o-rays + 9 e-rays
        o_hits = [h for h in tr['hits'] if h['ray_id'].endswith('ToT')]
        e_hits = [h for h in tr['hits'] if h['ray_id'].endswith('TeT')]
        self.assertEqual(len(o_hits), 9)
        self.assertEqual(len(e_hits), 9)
        # Center ray (source_id == 5)
        o_cen = next(h for h in o_hits if h['pupil_center'])
        e_cen = next(h for h in e_hits if h['pupil_center'])
        self.assertAlmostEqual(o_cen['u_mm'], 0.0, places=12)
        self.assertAlmostEqual(e_cen['u_mm'], expected_walkoff_x, places=9)
        # Exiting ray direction into air must be strictly parallel to +Z despite walk-off inside crystal!
        np.testing.assert_allclose(e_cen['direction'], [0.0, 0.0, 1.0], atol=1e-12)

        # 2) Quartz zero-walkoff waveplate (optic axis along +X, theta=90 deg): exact OPL retardation = (ne - no) * d
        mq = copy.deepcopy(m)
        no_q, ne_q = 1.54425, 1.55336
        d_q = 1.0
        mq['media']['calcite'] = dict(name='Quartz', model='birefringent', index=no_q, no=no_q, ne=ne_q, optic_axis=[1.0, 0.0, 0.0], optic_axis_frame='local')
        mq['elements'][0]['parameters']['thickness_mm'] = d_q
        tr_q = trace_model(mq, detail='hits', jones_uv=[[1.0, 0.0], [1.0, 0.0]])
        oq = next(h for h in tr_q['hits'] if h['pupil_center'] and h['ray_id'].endswith('ToT'))
        eq = next(h for h in tr_q['hits'] if h['pupil_center'] and h['ray_id'].endswith('TeT'))
        self.assertAlmostEqual(eq['u_mm'], 0.0, places=12)
        self.assertAlmostEqual(eq['opl_mm'] - oq['opl_mm'], (ne_q - no_q) * d_q, places=11)

    def test_grin_selfoc_quarter_pitch_rk4_and_external_smm_coating(self):
        # 1) Parabolic Selfoc GRIN rod: n(r) = n0 - 0.5 * n0 * g^2 * r^2 -> quarter-pitch length L = pi / (2 * g) focuses parallel rays at rear face!
        n0 = 1.60
        g = 0.10  # mm^-1 -> quarter pitch L = pi / 0.2 = 15.7079632679 mm
        L_qp = 0.5 * math.pi / g
        nr2 = -0.5 * n0 * (g ** 2)

        m = examples('splitter', fmt='model')
        m['media']['selfoc'] = dict(
            name='Selfoc GRIN',
            model='grin',
            index=n0,
            grin_profile=dict(nr2=nr2, nr4=0.0, nx2=0.0, ny2=0.0, nz1=0.0, nz2=0.0, steps=96),
        )
        m['illumination'].update(
            position=[0., 0., 0.], rotation=[0., 0., 0.],
            kind='finite', shape='rectangle', width_mm=1.0, height_mm=1.0,
            samples_x=5, samples_y=5, divergence_x_mrad=0.0, divergence_y_mrad=0.0,
            lambda_nm=550.0, wavelengths_nm=[550.0], wavelength_weights=[1.0],
        )
        m['tracing']['fresnel_split'] = False
        m['elements'] = [
            dict(id='grin_rod', name='GRIN Rod', type='plate', enabled=True,
                 position_mm=[0., 0., 10.], rotation_deg=[0., 0., 0.],
                 parameters=dict(diameter_mm=10.0, thickness_mm=L_qp, medium_id='selfoc', absorb_edge=True, wedge_x_deg=0.0, wedge_y_deg=0.0)),
            dict(id='cam_rear', name='Rear Face Detector', type='detector', enabled=True,
                 position_mm=[0., 0., 10.0 + L_qp + 1e-4], rotation_deg=[0., 0., 0.],
                 parameters=dict(shape='rectangle', width_mm=10.0, height_mm=10.0, pixels_x=64, pixels_y=64, absorb=True)),
        ]
        tr = trace_model(m, detail='hits')
        self.assertEqual(len(tr['hits']), 25)
        # Paraxial GRIN focus right at rear face (within tiny 4th-order secant aberration of quadratic index ~1e-3 mm)
        self.assertLess(tr['detectors'][0]['rms_radius_mm'], 2e-3)

        # 2) External SMM S-matrix complex coating lookup on splitter (e.g. polarizing beam splitter: R_s = 0.98, T_p = 0.96 at 45 deg)
        ms = examples('splitter', fmt='model')
        ms['illumination'].update(samples_x=3, samples_y=3)
        ms['elements'][0]['parameters']['smm_coating'] = dict(
            angles_deg=[0.0, 45.0, 90.0],
            r_s=[[0.1, 0.0], [math.sqrt(0.98), 0.0], [1.0, 0.0]],
            t_s=[[math.sqrt(0.99), 0.0], [math.sqrt(0.02), 0.0], [0.0, 0.0]],
            r_p=[[0.1, 0.0], [math.sqrt(0.04), 0.0], [1.0, 0.0]],
            t_p=[[math.sqrt(0.99), 0.0], [math.sqrt(0.96), 0.0], [0.0, 0.0]],
        )
        # Launch pure Y-polarized (s-polarized for Ry=-45 deg splitter!) -> 98% reflected to CCD_R, 2% transmitted to CCD_T!
        tr_s = trace_model(ms, detail='hits', jones_uv=[[0.0, 0.0], [1.0, 0.0]])
        det_map = {d['id']: d['weight'] for d in tr_s['detectors']}
        self.assertAlmostEqual(det_map['CCD_R'], 0.98, places=6)
        self.assertAlmostEqual(det_map['CCD_T'], 0.02, places=6)


if __name__ == '__main__':
    unittest.main()
