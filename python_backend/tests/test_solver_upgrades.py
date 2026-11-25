"""Regression tests for core OPE solver engine upgrades:
  1. Vectorized 2x2 Abeles multilayer TMM + per-face dielectric coatings (ideal_ar, scalar, multilayer, smm)
     and per-wavelength splitter SMM fix.
  2. Directional inline non-absorbing monitor (`direction_filter`: both / forward / backward).
  3. Lossless freeform (`zernike`, `grid_sag`) and high-order asphere (`a12..a16`) bridging in `model_bridge.py`.
  4. Vectorized curved diffraction gratings (Rowland spherical/conic + cylinder/astigmatism) & coherent chord phase.
  5. Graceful negligible under-sampled stray-branch accounting in `spatial_coherence.py`.
"""

from __future__ import annotations

import copy
import io
import math
import unittest

import numpy as np

from ope_optics import coherent
from ope_optics.anisotropic_grin import eval_coating_response, eval_tmm_coating
from ope_optics.interferometry import analyze_interferogram, export_interference_npz, load_interference_npz
from ope_optics.ns_batch import can_use_soa
from ope_optics.optical_model import DEFAULTS, UNITS, normalize, physical_scene
from ope_optics.propagation import trace_model


def _base_nonseq_model(elements, *, illumination_overrides=None, tracing_overrides=None, detector_id='DET'):
    illum = dict(
        position=[0.0, 0.0, 0.0],
        rotation=[0.0, 0.0, 0.0],
        kind='finite',
        shape='rectangle',
        field_type='angle',
        sampling='grid',
        width_mm=4.0,
        height_mm=4.0,
        divergence_x_mrad=0.0,
        divergence_y_mrad=0.0,
        samples_x=9,
        samples_y=9,
        lambda_nm=632.955,
        span_pm=0.0,
        wavelength_count=1,
        spectrum_fwhm_pm=100.0,
        wavelengths_nm=[632.955],
        wavelength_weights=[1.0],
        fields=[dict(id='field_0', offset_mm=[0.0, 0.0, 0.0], tilt_deg=[0.0, 0.0], weight=1.0, pupil_aiming='manual')],
    )
    if illumination_overrides:
        illum.update(illumination_overrides)
    tracing = dict(
        sequence=[],
        fresnel_split=True,
        max_events=16,
        max_paths=50000,
        max_distance_mm=5000.0,
        min_relative_weight=1e-7,
    )
    if tracing_overrides:
        tracing.update(tracing_overrides)
    return normalize(
        dict(
            schema='ope-optical-model-v1',
            id='solver-upgrade-test',
            name='Solver Upgrade Test',
            units=copy.deepcopy(UNITS),
            mode='nonsequential',
            environment=dict(medium_id='ambient'),
            media=dict(
                ambient=dict(name='Air', model='constant', index=1.0),
                silica=dict(name='Fused Silica', model='constant', index=1.4570164),
            ),
            illumination=illum,
            elements=elements,
            tracing=tracing,
            analysis=dict(detector_id=detector_id),
            metadata={},
        )
    )


class SolverUpgradesTests(unittest.TestCase):
    def test_abeles_tmm_exact_fresnel_quarterwave_ar_bragg_and_tir(self):
        """2x2 Abeles TMM matches coherent.dielectric to 1e-15, satisfies exact passivity, QW AR, Bragg HR, and TIR."""
        n0, ns = 1.0, 1.52
        brewster = math.degrees(math.atan(ns / n0))
        for ang_deg in (0.0, 30.0, brewster, 60.0):
            th = math.radians(ang_deg)
            c0 = math.cos(th)
            tmm = eval_tmm_coating([], n0, ns, c0, 632.955)
            k_in = np.array([[0.0, math.sin(th), math.cos(th)]])
            n_vec = np.array([[0.0, 0.0, 1.0]])
            k_ref = np.array([[0.0, math.sin(th), -math.cos(th)]])
            sin_t = (n0 / ns) * math.sin(th)
            k_trn = np.array([[0.0, sin_t, math.sqrt(1.0 - sin_t * sin_t)]])
            rE_s, tE_s = coherent.dielectric(np.array([[1.0 + 0j, 0.0, 0.0]]), k_in, k_ref, k_trn, n_vec, n0, ns)
            p_in = np.cross(k_in, np.array([[1.0, 0.0, 0.0]]))
            p_ref = np.cross(k_ref, np.array([[1.0, 0.0, 0.0]]))
            p_trn = np.cross(k_trn, np.array([[1.0, 0.0, 0.0]]))
            rE_p, tE_p = coherent.dielectric(p_in.astype(complex), k_in, k_ref, k_trn, n_vec, n0, ns)
            self.assertLess(abs(tmm['r_s'] - complex(rE_s[0, 0])), 1e-14)
            self.assertLess(abs(tmm['t_s'] - complex(tE_s[0, 0])), 1e-14)
            self.assertLess(abs(tmm['r_p'] - complex(np.sum(rE_p * p_ref))), 1e-14)
            self.assertLess(abs(tmm['t_p'] - complex(np.sum(tE_p * p_trn))), 1e-14)
            self.assertAlmostEqual(abs(tmm['r_s']) ** 2 + abs(tmm['t_s']) ** 2, 1.0, places=14)
            self.assertAlmostEqual(abs(tmm['r_p']) ** 2 + abs(tmm['t_p']) ** 2, 1.0, places=14)
            if abs(ang_deg - brewster) < 1e-6:
                self.assertLess(abs(tmm['r_p']), 1e-14)

        # Ideal quarter-wave AR symmetric across air->glass and glass->air (reversed stack)
        n_sub = 1.4570164
        n_qw = math.sqrt(n_sub)
        d_qw = 632.955 / (4.0 * n_qw)
        qw_in = eval_tmm_coating([{'n': n_qw, 'thickness_nm': d_qw}], 1.0, n_sub, 1.0, 632.955, reverse_layers=False)
        qw_out = eval_tmm_coating([{'n': n_qw, 'thickness_nm': d_qw}], n_sub, 1.0, 1.0, 632.955, reverse_layers=True)
        self.assertLess(abs(qw_in['r_s']) ** 2, 1e-28)
        self.assertLess(abs(qw_out['r_s']) ** 2, 1e-28)
        self.assertAlmostEqual(abs(qw_in['t_s']) ** 2, 1.0, places=14)

        # 8-pair Bragg HR + absorbing film passivity (R + T < 1) + TIR unit reflectance
        bragg = []
        for _ in range(8):
            bragg.append({'n': 2.35, 'thickness_nm': 632.955 / (4.0 * 2.35)})
            bragg.append({'n': 1.457, 'thickness_nm': 632.955 / (4.0 * 1.457)})
        br = eval_tmm_coating(bragg, 1.0, 1.457, math.cos(math.radians(20.0)), 632.955)
        self.assertGreater(abs(br['r_s']) ** 2, 0.99)
        self.assertAlmostEqual(abs(br['r_s']) ** 2 + abs(br['t_s']) ** 2, 1.0, places=14)
        self.assertAlmostEqual(abs(br['r_p']) ** 2 + abs(br['t_p']) ** 2, 1.0, places=14)

        abs_film = eval_tmm_coating([{'n': 2.0, 'k': 0.5, 'thickness_nm': 30.0}], 1.0, 1.5, 1.0, 632.955)
        self.assertLess(abs(abs_film['r_s']) ** 2 + abs(abs_film['t_s']) ** 2, 0.85)

        tir_res = eval_tmm_coating([{'n': 1.38, 'thickness_nm': 114.66}], 1.52, 1.0, math.cos(math.radians(50.0)), 632.955, reverse_layers=True)
        self.assertTrue(bool(tir_res['tir']))
        self.assertAlmostEqual(abs(tir_res['r_s']), 1.0, places=14)
        self.assertAlmostEqual(abs(tir_res['r_p']), 1.0, places=14)
        self.assertEqual(abs(tir_res['t_s']), 0.0)

    def test_per_face_coatings_multilam_smm_and_directional_inline_monitor(self):
        """Per-face ideal_ar / TMM MgF2 / absorbing film, multi-wavelength SMM splitter, and backward-only inline monitor."""
        n_si = 1.4570164
        r_bare = ((n_si - 1.0) / (n_si + 1.0)) ** 2
        r_mgf2 = ((1.38 ** 2 - n_si) / (1.38 ** 2 + n_si)) ** 2

        # 1) Plate with ideal_ar front & bare back + backward-only inline monitor MON_BACK between source & plate!
        plate_p = {**copy.deepcopy(DEFAULTS['plate']), 'diameter_mm': 30.0, 'thickness_mm': 5.0, 'medium_id': 'silica',
                   'coating_front': {'type': 'ideal_ar'}}
        mon_p = {**copy.deepcopy(DEFAULTS['detector']), 'width_mm': 10.0, 'height_mm': 10.0, 'pixels_x': 16, 'pixels_y': 16,
                 'absorb': False, 'direction_filter': 'backward'}
        det_t_p = {**copy.deepcopy(DEFAULTS['detector']), 'width_mm': 10.0, 'height_mm': 10.0, 'pixels_x': 8, 'pixels_y': 8, 'absorb': True}
        m_ar = _base_nonseq_model([
            dict(id='MON_BACK', name='Backward Monitor', type='detector', enabled=True, position_mm=[0.0, 0.0, 10.0], rotation_deg=[0.0, 0.0, 0.0], parameters=mon_p),
            dict(id='PLATE', name='AR-Front Plate', type='plate', enabled=True, position_mm=[0.0, 0.0, 20.0], rotation_deg=[0.0, 0.0, 0.0], parameters=plate_p),
            dict(id='DET', name='Transmission Det', type='detector', enabled=True, position_mm=[0.0, 0.0, 40.0], rotation_deg=[0.0, 0.0, 0.0], parameters=det_t_p),
        ], detector_id='MON_BACK')
        res_ar = trace_model(m_ar, detail='hits', detector_id='MON_BACK', jones_uv=[[1.0, 0.0], [0.0, 0.0]])
        mon_hits = [h for h in res_ar['hits'] if h['detector_id'] == 'MON_BACK']
        # Every hit on MON_BACK must be traveling backward (k_z < 0); zero forward hits and zero front-face reflections!
        self.assertGreater(len(mon_hits), 0)
        self.assertTrue(all(h['direction'][2] < 0.0 for h in mon_hits))
        mon_power = sum(h['weight'] for h in mon_hits)
        # Since front has ideal_ar (R=0, T=1), ONLY the bare rear surface reflects (exact R = r_bare, transmitted = 1 - r_bare!)
        self.assertAlmostEqual(mon_power, r_bare, places=6)
        self.assertLess(abs(res_ar['budget']['closure_error']), 1e-13)

        # 2) MgF2 quarter-wave TMM on front + ideal_ar on back -> exact R_MgF2!
        m_mg = copy.deepcopy(m_ar)
        m_mg['elements'][1]['parameters']['coating_front'] = {
            'type': 'multilayer',
            'layers': [{'n': 1.38, 'k': 0.0, 'thickness_nm': 632.955 / (4.0 * 1.38)}],
        }
        m_mg['elements'][1]['parameters']['coating_back'] = {'type': 'ideal_ar'}
        res_mg = trace_model(m_mg, detail='hits', detector_id='MON_BACK', jones_uv=[[1.0, 0.0], [0.0, 0.0]])
        mg_power = sum(h['weight'] for h in res_mg['hits'] if h['detector_id'] == 'MON_BACK')
        self.assertAlmostEqual(mg_power, r_mgf2, places=6)
        self.assertLess(abs(res_mg['budget']['closure_error']), 1e-13)

        # 3) Multi-wavelength SMM splitter must evaluate each wavelength independently (regression for lam[0] bug!)
        smm_tbl = dict(
            angles_deg=[0.0, 90.0],
            wavelengths_nm=[500.0, 700.0],
            # 500 nm: R=0.25, T=0.75; 700 nm: R=0.81, T=0.19
            r_s=[[[0.5, 0.0], [0.5, 0.0]], [[0.9, 0.0], [0.9, 0.0]]],
            r_p=[[[-0.5, 0.0], [-0.5, 0.0]], [[-0.9, 0.0], [-0.9, 0.0]]],
            t_s=[[[math.sqrt(0.75), 0.0], [math.sqrt(0.75), 0.0]], [[math.sqrt(0.19), 0.0], [math.sqrt(0.19), 0.0]]],
            t_p=[[[math.sqrt(0.75), 0.0], [math.sqrt(0.75), 0.0]], [[math.sqrt(0.19), 0.0], [math.sqrt(0.19), 0.0]]],
        )
        sp_p = {**copy.deepcopy(DEFAULTS['splitter']), 'width_mm': 20.0, 'height_mm': 20.0, 'reflectance': 0.5, 'transmittance': 0.5, 'smm_coating': smm_tbl}
        m_smm = _base_nonseq_model(
            [
                dict(id='SP', name='Dichroic SMM', type='splitter', enabled=True, position_mm=[0.0, 0.0, 20.0], rotation_deg=[0.0, 0.0, 0.0], parameters=sp_p),
                dict(id='DET', name='Trans Det', type='detector', enabled=True, position_mm=[0.0, 0.0, 40.0], rotation_deg=[0.0, 0.0, 0.0], parameters=det_t_p),
            ],
            illumination_overrides=dict(samples_x=3, samples_y=3, wavelengths_nm=[500.0, 700.0], wavelength_weights=[1.0, 1.0]),
            detector_id='DET',
        )
        res_smm = trace_model(m_smm, detail='hits', detector_id='DET', jones_uv=[[1.0, 0.0], [0.0, 0.0]])
        p500 = sum(h['weight'] for h in res_smm['hits'] if abs(h['wavelength_nm'] - 500.0) < 1e-3)
        p700 = sum(h['weight'] for h in res_smm['hits'] if abs(h['wavelength_nm'] - 700.0) < 1e-3)
        # Half of launched power is at 500 nm (T=0.75 -> 0.375) and half at 700 nm (T=0.19 -> 0.095)
        self.assertAlmostEqual(p500, 0.375, places=6)
        self.assertAlmostEqual(p700, 0.095, places=6)

    def test_model_bridge_preserves_zernike_grid_sag_and_per_face_coatings(self):
        """model_bridge.scene_from_sequential preserves Zernike, GridSag, and per-face coatings without dropping figure terms."""
        g_grid = dict(
            nx=5, ny=5, dx_mm=2.0, dy_mm=2.0,
            z_mm=[[0.0005 * ((ix - 2) ** 2 - (iy - 2) ** 2) for ix in range(5)] for iy in range(5)],
        )
        m = _base_nonseq_model([
            dict(
                id='Z_MIR', name='Zernike Mirror', type='interface', enabled=True,
                position_mm=[0.0, 0.0, 20.0], rotation_deg=[0.0, 0.0, 0.0],
                parameters=dict(
                    geometry=dict(
                        profile='zernike', radius_mm=0.0, conic=0.0,
                        asphere=[0.0, 0.0, 0.0, 1e-12],
                        zernike_indexing='fringe', zernike_radius_mm=10.0,
                        zernike_coeff_mm=[0.0, 0.0, 0.0, 0.0, 0.002],
                    ),
                    aperture=dict(shape='circle', width_mm=20.0, height_mm=20.0, inner_mm=0.0),
                    interaction=dict(kind='mirror', medium_before='ambient', medium_after='ambient'),
                    detector=dict(pixels_x=16, pixels_y=16),
                ),
            ),
            dict(
                id='G_FRONT', name='GridSag Front', type='interface', enabled=True,
                position_mm=[0.0, 0.0, 40.0], rotation_deg=[0.0, 0.0, 0.0],
                parameters=dict(
                    geometry=dict(profile='grid_sag', radius_mm=0.0, conic=0.0, asphere=[], grid_sag=g_grid),
                    aperture=dict(shape='circle', width_mm=8.0, height_mm=8.0, inner_mm=0.0),
                    interaction=dict(kind='refract', medium_before='ambient', medium_after='silica', coating={'type': 'ideal_ar'}),
                    detector=dict(pixels_x=16, pixels_y=16),
                ),
            ),
            dict(
                id='G_BACK', name='GridSag Back', type='interface', enabled=True,
                position_mm=[0.0, 0.0, 45.0], rotation_deg=[0.0, 0.0, 0.0],
                parameters=dict(
                    geometry=dict(profile='conic', radius_mm=0.0, conic=0.0, asphere=[0.0, 0.0, 0.0, 2e-12]),
                    aperture=dict(shape='circle', width_mm=8.0, height_mm=8.0, inner_mm=0.0),
                    interaction=dict(kind='refract', medium_before='silica', medium_after='ambient'),
                    detector=dict(pixels_x=16, pixels_y=16),
                ),
            ),
            dict(id='DET', name='Det', type='detector', enabled=True, position_mm=[0.0, 0.0, 60.0], rotation_deg=[0.0, 0.0, 0.0],
                 parameters={**copy.deepcopy(DEFAULTS['detector']), 'width_mm': 20.0, 'height_mm': 20.0, 'pixels_x': 8, 'pixels_y': 8}),
        ])
        sc = physical_scene(m)
        comps = {c['id']: c for c in sc['components']}
        self.assertEqual(comps['Z_MIR']['params']['zernike_coeff_mm'], [0.0, 0.0, 0.0, 0.0, 0.002])
        self.assertAlmostEqual(comps['Z_MIR']['params']['a10'], 1e-12)
        self.assertIsNotNone(comps['G_FRONT']['params'].get('grid_sag1'))
        self.assertEqual(comps['G_FRONT']['params']['coating_front'], {'type': 'ideal_ar'})
        self.assertAlmostEqual(comps['G_FRONT']['params']['a10_2'], 2e-12)

    def test_vectorized_curved_rowland_grating_focus_and_coherent_phase(self):
        """Concave spherical Rowland grating runs in vectorized SoA with sub-0.1 um focus and stationary coherent phase."""
        R_curv = -500.0
        G = 1200.0
        lam_nm = 632.955
        alpha_deg = math.degrees(math.asin((lam_nm * 1e-6 * G) / 2.0))
        d_row = abs(R_curv) * math.cos(math.radians(alpha_deg))

        g_model = _base_nonseq_model(
            [
                dict(
                    id='DET', name='Rowland Det', type='detector', enabled=True,
                    position_mm=[0.0, 0.0, 0.0], rotation_deg=[0.0, 0.0, 0.0],
                    parameters={**copy.deepcopy(DEFAULTS['detector']), 'width_mm': 5.0, 'height_mm': 20.0,
                                'pixels_x': 32, 'pixels_y': 32, 'absorb': True, 'direction_filter': 'backward'},
                ),
                dict(
                    id='CONCAVE_G', name='Rowland Concave Grating', type='grating', enabled=True,
                    position_mm=[0.0, 0.0, d_row], rotation_deg=[0.0, alpha_deg, 0.0],
                    parameters={
                        **copy.deepcopy(DEFAULTS['grating']),
                        'width_mm': 40.0, 'height_mm': 40.0,
                        'grooves_mm': G, 'order': 1, 'groove_angle_deg': 90.0,
                        'grating_mode': 'reflection', 'radius_mm': R_curv, 'conic': 0.0, 'profile': 'sphere',
                        'coherent_grating': True, 'te_efficiency': 0.85, 'tm_efficiency': 0.65,
                        'te_phase_rad': 0.0, 'tm_phase_rad': 0.0,
                        'medium_before_id': 'ambient', 'medium_after_id': 'ambient',
                    },
                ),
            ],
            illumination_overrides=dict(
                kind='point', field_type='object_height', width_mm=0.01, height_mm=0.01,
                divergence_x_mrad=20.0, divergence_y_mrad=20.0, samples_x=15, samples_y=15,
            ),
            detector_id='DET',
        )
        self.assertTrue(can_use_soa(g_model))
        res = trace_model(g_model, detail='hits', detector_id='DET', jones_uv=[[0.0, 0.0], [1.0, 0.0]])
        hits = [h for h in res['hits'] if h['detector_id'] == 'DET']
        self.assertEqual(len(hits), 225)
        self.assertAlmostEqual(res['budget']['detected'], 0.85, places=5)
        self.assertAlmostEqual(res['budget']['closure_error'], 0.0, places=12)
        merid = [h for h in hits if abs(h['v_mm']) < 0.05]
        u_rms_um = float(np.sqrt(np.mean([h['u_mm'] ** 2 for h in merid]))) * 1e3
        self.assertLess(u_rms_um, 0.1)
        phs = np.unwrap([np.angle(complex(h['field']['re'][1], h['field']['im'][1])) for h in merid])
        self.assertLess(float(np.ptp(phs)), 0.02)

    def test_spatial_coherence_negligible_stray_branch_accounting(self):
        """A tiny grazing stray branch (<1e-3 power) is omitted transparently into truncation_audit rather than crashing."""
        # Wedged plate with small angle (well within pixel Nyquist) and offset detector so 2nd-order ghost grazes edge
        # while primary F & B cover the detector cleanly!
        plate_p = {
            **copy.deepcopy(DEFAULTS['plate']),
            'diameter_mm': 40.0, 'thickness_mm': 30.0, 'medium_id': 'silica',
            'wedge_x_deg': 0.04, 'wedge_y_deg': 0.0,
        }
        det_p = {
            **copy.deepcopy(DEFAULTS['detector']),
            'width_mm': 2.0, 'height_mm': 2.0, 'pixels_x': 32, 'pixels_y': 32,
            'absorb': True, 'direction_filter': 'backward',
        }
        # Primary B walks ~+0.09 mm; 2nd-order F-B-F-B walks ~+0.26 mm; place beam edge so 2nd-order hits cleanly or grazes
        m = _base_nonseq_model(
            [
                dict(id='DET', name='Ret Det', type='detector', enabled=True, position_mm=[0.0, 0.0, 0.0], rotation_deg=[0.0, 0.0, 0.0], parameters=det_p),
                dict(id='WEDGE', name='Wedge', type='plate', enabled=True, position_mm=[0.0, 0.0, 15.0], rotation_deg=[0.0, 0.0, 0.0], parameters=plate_p),
            ],
            illumination_overrides=dict(position=[0.0, 0.0, 2.0], width_mm=2.2, height_mm=2.2, samples_x=9, samples_y=9),
            tracing_overrides=dict(fresnel_split=True, max_events=10, min_relative_weight=1e-7),
            detector_id='DET',
        )
        res = trace_model(m, detail='summary', detector_id='DET', jones_uv=[[1.0, 0.0], [0.0, 0.0]], spatial_coherence='coherent')
        self.assertEqual(len(res['interference']), 1)
        row = res['interference'][0]
        self.assertIn('undersampled_stray_power', row['truncation_audit'])
        self.assertGreater(row['coherent_total_power'], 0.0)

        # Direct unit test of spatial_coherence.reconstruct: verify 1-hit stray (<1e-3) is transparently accounted
        # while a 1-hit primary branch still raises ValueError!
        from ope_optics.ns_batch import trace_scene_soa
        from ope_optics.spatial_coherence import reconstruct
        res_full = trace_scene_soa(m, jones_uv=[[1.0, 0.0], [0.0, 0.0]], spatial=True, capture_hits=True)
        fake_trace = copy.deepcopy(res_full)
        stray_hit = copy.deepcopy(fake_trace['hits'][0])
        stray_hit['weight'] = 1e-8
        stray_hit['_spatial_history'] = stray_hit['_spatial_history'][:-1] + [
            dict(stray_hit['_spatial_history'][-1], surface_id='STRAY_GHOST', interaction='Fresnel reflection'),
            stray_hit['_spatial_history'][-1],
        ]
        fake_trace['hits'].append(stray_hit)
        rows_with_stray = reconstruct(m, fake_trace, detector_id='DET')
        self.assertEqual(len(rows_with_stray[0].get('undersampled_stray_branches', [])), 1)
        self.assertAlmostEqual(rows_with_stray[0]['truncation_audit']['undersampled_stray_power'], 1e-8, places=14)

        # If the stray branch carries significant power (e.g. 50% of total), must STILL fail-fast!
        stray_big = copy.deepcopy(stray_hit)
        stray_big['weight'] = 0.5
        fake_big = copy.deepcopy(res_full)
        fake_big['hits'].append(stray_big)
        with self.assertRaisesRegex(ValueError, 'under-sampled'):
            reconstruct(m, fake_big, detector_id='DET')


if __name__ == '__main__':
    unittest.main()
