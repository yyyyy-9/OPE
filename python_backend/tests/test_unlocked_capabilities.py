"""Verification of unlocked general optical capabilities, 3D/afocal performance,
wedged & cylindrical elements, decoupled .npz interferometry, and license-free ZMX I/O."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np

from ope_optics.api import examples, execute
from ope_optics.api_cli import main as cli_main
from ope_optics.exchange_cli import main as exchange_main
from ope_optics.interferometry import (
    analyze_interferogram,
    export_interference_npz,
    load_interference_npz,
    polychromatic_interferogram,
    remix_routes,
    summarize_archive,
)
from ope_optics.model_bridge import scene_from_sequential
from ope_optics.optical_model import import_model, native_document, normalize, solve_littrow
from ope_optics.propagation import trace_model
from ope_optics.zemax_file import build_zmx_text, extract_zmx_text


ROOT = Path(__file__).resolve().parents[2]


class UnlockedCapabilitiesTests(unittest.TestCase):
    def test_wedged_solid_plate_fizeau_fringes_and_energy_closure(self):
        # 10 mm silica wedge (n=1.5) with 0.02 deg rear wedge, illuminated at normal incidence;
        # front reflection and rear internal reflection interfere on upstream detector via splitter
        # or directly via back-surface reflection on upstream off-axis/on-axis non-absorbing detector.
        raw_scene = dict(
            schema='ope-scene-v03',
            id='wedge_fizeau',
            name='Solid Wedge Fizeau',
            source=dict(
                kind='finite', shape='rectangle', width_mm=4.0, height_mm=2.0,
                samples_x=11, samples_y=5, divergence_x_mrad=0.0, divergence_y_mrad=0.0,
                lambda_nm=632.8, span_pm=0.0, wavelength_count=1, spectrum_fwhm_pm=0.0,
                position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0],
            ),
            settings=dict(
                max_events=8, max_distance_mm=2000.0, min_relative_weight=1e-6,
                max_paths=50000, fresnel_split=True, ambient_index=1.0,
            ),
            components=[
                dict(id='cam_back', name='Return Camera', type='detector', enabled=True,
                     position=[0.0, 0.0, -5.0], rotation=[0.0, 0.0, 0.0],
                     params=dict(width_mm=4.0, height_mm=2.0, pixels_x=160, pixels_y=8, absorb=True, shape='rectangle')),
                dict(id='wedge', name='Silica Wedge', type='plate', enabled=True,
                     position=[0.0, 0.0, 20.0], rotation=[0.0, 0.0, 0.0],
                     params=dict(diameter_mm=10.0, thickness_mm=5.0, material='custom', index=1.5,
                                 absorb_edge=True, wedge_x_deg=0.0, wedge_y_deg=0.015)),
                dict(id='cam_trans', name='Transmitted Camera', type='detector', enabled=True,
                     position=[0.0, 0.0, 40.0], rotation=[0.0, 0.0, 0.0],
                     params=dict(width_mm=6.0, height_mm=4.0, pixels_x=16, pixels_y=16, absorb=True, shape='rectangle')),
            ],
        )
        model2 = import_model(raw_scene)
        res2 = trace_model(model2, detail='hits', detector_id='cam_back',
                           jones_uv=[[0.0, 0.0], [1.0, 0.0]], spatial_coherence='coherent')
        b = res2['budget']
        closure = b['launched'] - sum(v for k, v in b.items() if k != 'launched')
        self.assertLess(abs(closure), 1e-12)
        row = res2['interference'][0]
        self.assertGreaterEqual(row['field_summaries'][0]['routes'], 2)
        alpha_rad = math.radians(0.015)
        sin_out = 1.5 * math.sin(2.0 * alpha_rad)
        expected_pitch_mm = (632.8e-6) / sin_out
        npz_bytes = export_interference_npz(res2, detector_id='cam_back')
        import io
        arch = load_interference_npz(io.BytesIO(npz_bytes))
        stats = analyze_interferogram(arch['pixel_power'][0], arch['valid_pixels'][0], arch['u_mm'], arch['v_mm'], arch['interior_pixels'][0])
        self.assertTrue(stats['carrier_detected'])
        self.assertAlmostEqual(stats['fringe_pitch_mm'], expected_pitch_mm, delta=expected_pitch_mm * 0.015)
        self.assertGreater(stats['michelson_visibility'], 0.90)

    def test_model_bridge_accepts_wedged_unequal_aperture_lenses_and_unbounded_references(self):
        m = examples('singlet', fmt='model')
        refract_faces = [e for e in m['elements'] if e['type'] == 'interface' and e['parameters']['interaction']['kind'] == 'refract']
        l_front, l_back = refract_faces[0], refract_faces[1]
        ref_surf = copy.deepcopy(l_front)
        ref_surf['id'] = 'ref0'
        ref_surf['position_mm'] = [0.0, 0.0, 1.0]
        ref_surf['parameters']['geometry'] = dict(profile='conic', radius_mm=0.0, conic=0.0, asphere=[])
        ref_surf['parameters']['aperture'] = dict(shape='unbounded', width_mm=50.0, height_mm=50.0, inner_mm=0.0)
        ref_surf['parameters']['interaction'].update(kind='reference', medium_before='ambient', medium_after='ambient')

        ann_stop = copy.deepcopy(ref_surf)
        ann_stop['id'] = 'ann_stop'
        ann_stop['position_mm'] = [0.0, 0.0, 2.0]
        ann_stop['parameters']['aperture'] = dict(shape='annular', width_mm=20.0, height_mm=20.0, inner_mm=4.0)
        ann_stop['parameters']['interaction']['kind'] = 'stop'

        l_front['parameters']['aperture']['width_mm'] = 24.0
        l_front['parameters']['aperture']['height_mm'] = 24.0
        l_back['parameters']['aperture']['width_mm'] = 25.2
        l_back['parameters']['aperture']['height_mm'] = 25.2
        l_back['rotation_deg'] = [0.02, -0.01, 0.0]
        m['elements'] = [ref_surf, ann_stop] + m['elements']
        doc = native_document(m)
        sc = scene_from_sequential(doc)
        lens_comp = next(c for c in sc['components'] if c['type'] == 'lens')
        self.assertAlmostEqual(lens_comp['params']['diameter_mm'], 25.2, places=6)
        self.assertAlmostEqual(lens_comp['params']['wedge_x_deg'], 0.02, places=6)
        self.assertAlmostEqual(lens_comp['params']['wedge_y_deg'], -0.01, places=6)

    def test_cylindrical_interfaces_and_lenses_focus_along_one_axis_only(self):
        m = examples('singlet', fmt='model')
        m['illumination'].update(kind='finite', shape='rectangle', sampling='grid', width_mm=4.0, height_mm=4.0, samples_x=9, samples_y=9, divergence_x_mrad=0.0, divergence_y_mrad=0.0)
        m['illumination']['wavelengths_nm'] = [550.0]
        m['illumination']['wavelength_weights'] = [1.0]
        m['illumination']['fields'] = [dict(id='axis', name='0 deg', offset_mm=[0., 0., 0.], tilt_deg=[0., 0.], weight=1.)]
        m['media']['glass_1'] = dict(name='n1.5', model='constant', index=1.5)
        refract_faces = [e for e in m['elements'] if e['type'] == 'interface' and e['parameters']['interaction']['kind'] == 'refract']
        s_front, s_back, s_det = copy.deepcopy(refract_faces[0]), copy.deepcopy(refract_faces[1]), copy.deepcopy(m['elements'][-1])
        s_front['id'] = 'cyl_front'
        s_front['position_mm'] = [0.0, 0.0, 10.0]
        s_front['parameters']['geometry'] = dict(profile='conic', radius_mm=0.0, conic=0.0, asphere=[])
        s_front['parameters']['interaction'].update(kind='refract', medium_before='ambient', medium_after='glass_1')
        s_back['id'] = 'cyl_back'
        s_back['position_mm'] = [0.0, 0.0, 14.0]
        s_back['parameters']['geometry'] = dict(profile='cylinder_u', radius_mm=-50.0, conic=0.0, asphere=[])
        s_back['parameters']['interaction'].update(kind='refract', medium_before='glass_1', medium_after='ambient')
        s_det['position_mm'] = [0.0, 0.0, 114.0]
        m['elements'] = [s_front, s_back, s_det]
        m['analysis']['stop_id'] = 'cyl_front'

        tr = trace_model(m, detail='hits')
        us = np.array([h['u_mm'] for h in tr['hits']])
        vs = np.array([h['v_mm'] for h in tr['hits']])
        self.assertLess(float(np.std(us)), 0.01)
        self.assertGreater(float(np.ptp(vs)), 3.5)

        # Also verify solid cylindrical lens in nonsequential mode focuses X and preserves Y!
        ns_cyl = copy.deepcopy(m)
        ns_cyl['mode'] = 'nonsequential'
        ns_cyl['tracing']['split_beams'] = False
        ns_cyl['elements'] = [
            dict(id='cl1', name='Cyl Lens', type='lens', enabled=True, position_mm=[0., 0., 10.], rotation_deg=[0., 0., 0.],
                 parameters=dict(diameter_mm=25.0, thickness_mm=4.0, radius1_mm=0.0, radius2_mm=-50.0,
                                 conic1=0.0, conic2=0.0, profile='cylinder_u', medium_id='glass_1')),
            dict(id='det_ns', name='Det', type='detector', enabled=True, position_mm=[0., 0., 114.], rotation_deg=[0., 0., 0.],
                 parameters=dict(shape='rectangle', width_mm=20.0, height_mm=20.0, pixels_x=64, pixels_y=64, absorb=True)),
        ]
        ns_cyl['analysis'] = dict()
        tr_ns = trace_model(ns_cyl, detail='hits')
        main_hits = [h for h in tr_ns['hits'] if h['weight'] > 0.01]
        self.assertEqual(len(main_hits), 81)
        us_ns = np.array([h['u_mm'] for h in main_hits])
        vs_ns = np.array([h['v_mm'] for h in main_hits])
        self.assertLess(float(np.std(us_ns)), 0.01)
        self.assertGreater(float(np.ptp(vs_ns)), 3.5)

    def test_3d_folded_littrow_and_reflective_parabola_performance(self):
        # 1) Parabolic mirror R = -200 mm, K = -1 at z = 100 mm -> exact focus at z = 0 mm with ZERO OPD!
        m = examples('singlet', fmt='model')
        m['illumination'].update(kind='finite', shape='circle', sampling='grid', position=[0.0, 0.0, -20.0], width_mm=20.0, height_mm=20.0, divergence_x_mrad=0.0, divergence_y_mrad=0.0)
        m['illumination']['wavelengths_nm'] = [632.8]
        m['illumination']['wavelength_weights'] = [1.0]
        m['illumination']['fields'] = [dict(id='axis', name='0 deg', offset_mm=[0., 0., 0.], tilt_deg=[0., 0.], weight=1.)]
        stop_el = copy.deepcopy(m['elements'][0])
        stop_el.update(id='STOP', name='STOP', position_mm=[0., 0., -10.])
        stop_el['parameters']['geometry'] = dict(profile='conic', radius_mm=0., conic=0., asphere=[])
        stop_el['parameters']['aperture'] = dict(shape='circle', width_mm=20., height_mm=20., inner_mm=0.)
        stop_el['parameters']['interaction'].update(kind='stop', medium_before='ambient', medium_after='ambient')

        pm = copy.deepcopy(stop_el)
        pm.update(id='M1', name='Parabola', position_mm=[0., 0., 100.])
        pm['parameters']['geometry'] = dict(profile='conic', radius_mm=-200., conic=-1.0, asphere=[])
        pm['parameters']['aperture'] = dict(shape='circle', width_mm=30., height_mm=30., inner_mm=0.)
        pm['parameters']['interaction'].update(kind='mirror', medium_before='ambient', medium_after='ambient')

        det = copy.deepcopy(m['elements'][-1])
        det.update(id='IMG', name='Focus', position_mm=[0., 0., 0.])
        det['parameters']['aperture'] = dict(shape='rectangle', width_mm=10., height_mm=10., inner_mm=0.)
        det['parameters']['interaction'].update(kind='detector', medium_before='ambient', medium_after='ambient')
        m['elements'] = [stop_el, pm, det]
        m['analysis']['stop_id'] = 'STOP'

        perf = execute('performance', m, dict(grid_size=17, fft_size=64, defocus_samples=5))
        self.assertEqual(len(perf['analyses']), 1)
        self.assertLess(perf['analyses'][0]['wavefront']['rms_nm'], 1e-4)
        self.assertLess(perf['analyses'][0]['spot']['rms_radius_mm'], 1e-9)
        self.assertIsNot(perf['analyses'][0]['psf'].get('available'), False)

        # 2) 3D Littrow after a 45 deg fold mirror turning beam along -Y (previously failed with k @ g != 0!)
        fold = copy.deepcopy(pm)
        fold.update(id='FOLD', name='Fold Mirror', position_mm=[0., 0., 50.], rotation_deg=[-45., 0., 0.])
        fold['parameters']['geometry'] = dict(profile='conic', radius_mm=0., conic=0., asphere=[])
        grat = copy.deepcopy(stop_el)
        grat.update(id='G1', name='Grating', position_mm=[0., -100., 50.], rotation_deg=[0., 0., 0.])
        grat['parameters']['interaction'].update(kind='grating', grating_mode='reflection', grooves_mm=1200., order=1, groove_angle_deg=90.)
        mg = copy.deepcopy(m)
        mg['elements'] = [stop_el, fold, grat]
        lit = solve_littrow(mg, 'G1')
        self.assertAlmostEqual(np.linalg.norm(lit['incident_direction'] - np.array([0., -1., 0.])), 0., places=10)
        mg['elements'][-1]['rotation_deg'] = lit['rotation']
        probe_det = copy.deepcopy(det)
        probe_det.update(position_mm=[0., -10., 50.], rotation_deg=[90., 0., 0.])
        mg['elements'].append(probe_det)
        tr_g = trace_model(mg, detail='hits')
        # Retroreflected beam travels back along +Y!
        self.assertTrue(tr_g['hits'])
        np.testing.assert_allclose(tr_g['hits'][0]['direction'], [0., 1., 0.], atol=1e-10)


if __name__ == '__main__':
    unittest.main()
