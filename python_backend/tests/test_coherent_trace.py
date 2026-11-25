"""Independent field references through the ordinary trace entry point."""
import cmath
import csv
import io
import json
import math
import unittest

import numpy as np

from ope_optics.api import execute
from ope_optics.exports import export_csv
from ope_optics.io import system_to_dict
from ope_optics.models import Aperture, Surface, System
from ope_optics.optical_model import import_model


JONES_U = [[1, 0], [0, 0]]
JONES_V = [[0, 0], [1, 0]]
WAVELENGTH_NM = 633.


def component(kind, ident, z, *, position=None, rotation=None, **params):
    return dict(type=kind, id=ident, position=position or [0, 0, z],
                rotation=rotation or [0, 0, 0], params=params)


def source(**changes):
    return {**dict(samples_x=1, samples_y=1, lambda_nm=WAVELENGTH_NM), **changes}


def scene(*components, illumination=None, **settings):
    return dict(source=illumination or source(), components=list(components),
                settings=dict(min_relative_weight=1e-12, **settings))


def trace(raw, jones=JONES_U, detail='full'):
    return execute('trace', raw, dict(jones_uv=jones, detail=detail))


def carrier(opl_mm):
    return cmath.exp(2j * math.pi * opl_mm / (WAVELENGTH_NM * 1e-6))


def amplitude(record):
    field = record['field']
    return np.asarray(field['re']) + 1j * np.asarray(field['im'])


class CoherentTraceTests(unittest.TestCase):
    def test_three_primary_reflections_and_multiple_round_trips(self):
        n, front_z, thickness, gap, mirror_r = 1.5, 5., .7341, .4237, -.6
        model = import_model(scene(
            component('plate', 'glass', front_z, material='custom', index=n, thickness_mm=thickness),
            component('mirror', 'mirror', front_z + thickness + gap, reflectance=abs(mirror_r)**2),
            component('detector', 'ccd', -1.), max_events=32))
        result = trace(model)
        hits = {hit['ray_id']: hit for hit in result['hits']}
        r01 = (1 - n) / (1 + n)
        r12 = -r01
        t_squared = 1 - r01**2
        air_path = 2 * front_z + 1
        glass_path = 2 * n * thickness
        primary = {
            's1R': (r01, air_path),
            's1TRT': (t_squared * r12, air_path + glass_path),
            's1TTTT': (t_squared**2 * mirror_r, air_path + glass_path + 2 * gap),
        }
        for ident, (surface_product, path) in primary.items():
            hit = hits[ident]
            self.assertAlmostEqual(hit['opl_mm'], path, places=12)
            np.testing.assert_allclose(amplitude(hit), [surface_product * carrier(path), 0, 0], atol=4e-11)
            self.assertAlmostEqual(hit['weight'], surface_product**2, places=13)

        # Closed-form reflection of two cascaded cavities, including every order.
        rear_response = mirror_r * carrier(2 * gap)
        seen_in_glass = (r12 + rear_response) / (1 + r12 * rear_response)
        glass_response = seen_in_glass * carrier(glass_path)
        reference = carrier(air_path) * (r01 + glass_response) / (1 + r01 * glass_response)
        computed = sum(amplitude(hit)[0] for hit in hits.values())
        self.assertLess(abs(computed - reference), 1e-5)
        self.assertLess(abs(abs(computed)**2 - abs(reference)**2), 3e-6)
        self.assertLess(abs(result['budget']['closure_error']), 1e-12)
        model['tracing']['max_events'] = 6
        shallow = sum(amplitude(h)[0] for h in trace(model, detail='hits')['hits'])
        self.assertGreater(abs(shallow - reference), 1e-2)

    def test_total_internal_reflection_carries_distinct_s_and_p_phases(self):
        theta = math.radians(60)
        s, c = math.sin(theta), math.cos(theta)
        n = 1.5
        raw = scene(
            component('plate', 'glass', 0, material='custom', index=n, thickness_mm=2),
            component('detector', 'ccd', 0, position=[3, 0, 1], rotation=[0, 90, 0]),
            illumination=source(position=[0, 0, 1], rotation=[0, 60, 0]))
        result = trace(import_model(raw), [[1, 0], [1, 0]])
        hit, = result['hits']
        q = math.sqrt((n * s)**2 - 1)
        r_s = cmath.exp(-2j * math.atan(q / (n * c)))
        r_p = cmath.exp(-2j * math.atan(n * q / c))
        expected = carrier(hit['opl_mm']) / math.sqrt(2) * np.array([-c * r_p, r_s, -s * r_p])
        np.testing.assert_allclose(amplitude(hit), expected, atol=2e-11)
        self.assertAlmostEqual(hit['weight'], 1.)
        self.assertAlmostEqual(abs(np.dot(hit['direction'], amplitude(hit))), 0., places=13)
        self.assertIn('TIR', [e['interaction'] for e in result['paths'][0]['events']])

    def test_brewster_angle_depends_on_launch_polarization(self):
        angle = math.degrees(math.atan(1.5))
        model = import_model(scene(
            component('plate', 'glass', 4, material='custom', index=1.5, diameter_mm=80, thickness_mm=2),
            component('detector', 'reflected', -2, width_mm=100),
            component('detector', 'through', 10, width_mm=100),
            illumination=source(rotation=[0, angle, 0])))
        p_result = trace(model, JONES_U, 'hits')
        self.assertAlmostEqual(sum(h['weight'] for h in p_result['hits'] if h['detector_id']=='through'), 1., places=12)
        s_result = trace(model, JONES_V, 'hits')
        first = next(h for h in s_result['hits'] if h['ray_id']=='s1R')
        r_s = (1 - 1.5**2) / (1 + 1.5**2)
        self.assertAlmostEqual(first['weight'], r_s**2, places=13)
        self.assertLess(abs(amplitude(first)[1] - r_s * carrier(first['opl_mm'])), 2e-11)

    def test_native_and_scene_schedulers_share_the_same_field_law(self):
        aperture = Aperture('circle', 20, 20)
        system = System((
            Surface('front', origin_mm=(0, 0, 5), n_after=1.5, aperture=aperture),
            Surface('rear', origin_mm=(0, 0, 7), n_before=1.5, aperture=aperture),
            Surface('ccd', 'detector', (0, 0, 10), aperture=aperture),
        ), WAVELENGTH_NM)
        system_json = json.loads(json.dumps(system_to_dict(system)))
        doc = dict(system=system_json, source=source(kind='finite', rotation=[0, 25, 0]))
        model = import_model(doc)
        jones = [[1, 0], [0, 1]]
        ordered, = trace(model,jones)['hits']
        model['mode'] = 'nonsequential'
        traced = trace(model,jones)
        direct = next(h for h in traced['hits'] if h['ray_id']=='s1TT')
        np.testing.assert_allclose(direct['position_mm'], ordered['position_mm'], atol=1e-12)
        np.testing.assert_allclose(amplitude(direct), amplitude(ordered), atol=3e-11)
        self.assertAlmostEqual(direct['weight'], ordered['weight'], places=13)
        self.assertAlmostEqual(np.linalg.norm(amplitude(ordered))**2, ordered['weight'], places=13)
        route = next(route for route in traced['routes'] if len(route['sequence'])==3)
        model['mode'] = 'sequential'
        model['tracing']['sequence'] = route['sequence']
        selected, = trace(model,jones)['hits']
        np.testing.assert_allclose(amplitude(selected), amplitude(direct), atol=1e-13)

    def test_splitter_coefficients_and_csv_use_the_actual_phase(self):
        beam_splitter = component('splitter', 'splitter', 4, reflectance=.25, transmittance=.75,
                                  reflection_phase_rad=-math.pi/2, transmission_phase_rad=0.)
        raw = scene(beam_splitter, component('detector', 'reflected', -2), component('detector', 'through', 10))
        model = import_model(raw)
        result = trace(model)
        hits = {hit['detector_id']: hit for hit in result['hits']}
        self.assertLess(abs(amplitude(hits['reflected'])[0] + .5j * carrier(10)), 2e-11)
        self.assertLess(abs(amplitude(hits['through'])[0] - math.sqrt(.75) * carrier(10)), 2e-11)
        rows = list(csv.DictReader(io.StringIO(export_csv(result, 'hits'))))
        self.assertEqual(rows[0]['opl_mm'], '10.0')
        for row in rows:
            self.assertAlmostEqual(float(row['E_x_im']), amplitude(hits[row['detector_id']])[0].imag)
        ordinary = execute('trace', model, dict(detail='hits'))
        self.assertNotIn('E_x_im', export_csv(ordinary, 'hits').splitlines()[0])
        self.assertNotIn('field', ordinary['hits'][0])
        self.assertNotEqual(result['execution']['request_sha256'], ordinary['execution']['request_sha256'])
        beam_splitter['params']['reflection_phase_rad'] = 0.
        with self.assertRaisesRegex(ValueError, 'not passive'):
            trace(raw)

    def test_unknown_diffraction_phase_keeps_geometric_path_and_reason(self):
        raw = scene(component('grating', 'grating', 3, order=0), component('detector', 'ccd', -1.))
        result = trace(raw)['results']
        hit, = result['detector_hits']
        self.assertAlmostEqual(hit['opl_mm'], 7.)
        self.assertIsNone(hit['field'])
        self.assertIn('grating', hit['field_unavailable_reason'])
        self.assertTrue(result['warnings'])

    def test_zero_launch_polarization_rejected(self):
        with self.assertRaisesRegex(ValueError, 'nonzero polarization'):
            trace(scene(component('detector', 'ccd', 10)), [[0, 0], [0, 0]])

    def test_phase_surface_deflection_and_opl_preserve_transverse_field(self):
        aperture = Aperture('circle', 20, 20)
        c0_nm = 200.
        system = System((
            Surface('doe', 'phase', (0, 0, 5), aperture=aperture, phase_radius_mm=1.,
                    phase_coeff_nm=(c0_nm, 0., 0., 0., 0., 0., 0., 0.)),
            Surface('ccd', 'detector', (0, 0, 15), aperture=aperture),
        ), WAVELENGTH_NM)
        doc = dict(
            system=json.loads(json.dumps(system_to_dict(system))),
            source=source(kind='finite', position=[0.5, 0., 0.], width_mm=0.01, height_mm=0.01),
        )
        result = trace(import_model(doc), [[1, 0], [0, 1]])
        hit, = result['hits']
        gx = c0_nm * 1e-6
        gz = math.sqrt(1. - gx * gx)
        expected_opl = 5. + 0.5 * c0_nm * 1e-6 + 10. / gz
        self.assertAlmostEqual(hit['opl_mm'], expected_opl, places=12)
        expected_e = carrier(expected_opl) / math.sqrt(2.) * np.array([gz, 1j, -gx])
        np.testing.assert_allclose(amplitude(hit), expected_e, atol=2e-11)
        self.assertAlmostEqual(abs(np.dot(hit['direction'], amplitude(hit))), 0., places=13)
        self.assertAlmostEqual(float(np.linalg.norm(amplitude(hit)) ** 2), hit['weight'], places=13)

    def test_coherent_grating_littrow_flat_wavefront_and_te_tm_polarization(self):
        from ope_optics.scene import littrow
        lam = 248.
        raw = scene(
            component('grating', 'echelle', 20., width_mm=40., height_mm=40., grooves_mm=80., order=-24,
                      coherent_grating=True, te_efficiency=0.81, tm_efficiency=0.49,
                      te_phase_rad=math.pi, tm_phase_rad=math.pi / 3.),
            component('detector', 'ccd', -5., width_mm=40., height_mm=40.),
            illumination=dict(samples_x=5, samples_y=1, width_mm=8., height_mm=1., lambda_nm=lam),
        )
        model = import_model(raw)
        solved = littrow(model, 'echelle')
        model['elements'][0]['rotation_deg'] = solved['rotation']
        result = execute('trace', model, dict(jones_uv=[[1, 0], [1, 0]], detail='full'))
        hits = result['hits']
        self.assertEqual(len(hits), 5)
        # Across an 8 mm tilted echelle, geometric OPL varies by >3.8 mm (>15,000 waves),
        # yet generalized Fermat / groove phase yields one flat retroreflected plane wave.
        opls = [h['opl_mm'] for h in hits]
        self.assertGreater(max(opls) - min(opls), 3.5)
        center_amp = amplitude(hits[2])
        for h in hits:
            np.testing.assert_allclose(h['direction'], [0., 0., -1.], atol=1e-13)
            np.testing.assert_allclose(amplitude(h), center_amp, atol=5e-10)
            self.assertAlmostEqual(h['weight'], (0.81 + 0.49) / 2. / 5., places=13)
        phase_248 = cmath.exp(2j * math.pi * hits[2]['opl_mm'] / (lam * 1e-6))
        expected_center = phase_248 / math.sqrt(10.) * np.array([
            0.7 * cmath.exp(1j * math.pi / 3.),
            0.9 * cmath.exp(1j * math.pi),
            0.,
        ])
        np.testing.assert_allclose(center_amp, expected_center, atol=5e-10)
        self.assertLess(abs(result['budget']['closure_error']), 1e-12)

    def test_coherent_grating_matches_between_sequential_and_nonsequential_schedulers(self):
        aperture = Aperture('rectangle', 30, 30)
        system = System((
            Surface('g1', 'grating', (0, 0, 6), n_after=1.5, aperture=aperture,
                    grooves_mm=500., order=1, grating_mode='transmission', diffraction_efficiency=0.8),
            Surface('ccd', 'detector', (0, 0, 14), n_before=1.5, n_after=1.5, aperture=aperture),
        ), WAVELENGTH_NM)
        doc = dict(system=json.loads(json.dumps(system_to_dict(system))),
                   source=source(kind='finite', position=[1.2, -0.4, 0.], width_mm=0.01, height_mm=0.01))
        model = import_model(doc)
        model['elements'][0]['parameters']['interaction'].update(
            coherent_grating=True, te_efficiency=0.8, tm_efficiency=0.5, te_phase_rad=0.25, tm_phase_rad=-0.4
        )
        # Sequential native trace vs nonsequential scene trace for planar transmission grating in uniform medium:
        model['elements'][0]['parameters']['interaction']['medium_after'] = 'ambient'
        model['elements'][1]['parameters']['interaction']['medium_before'] = 'ambient'
        model['elements'][1]['parameters']['interaction']['medium_after'] = 'ambient'
        jones = [[1, 0], [0, 1]]
        seq_hit, = trace(model, jones)['hits']
        model['mode'] = 'nonsequential'
        ns_res = trace(model, jones)
        ns_hit, = ns_res['hits']
        np.testing.assert_allclose(ns_hit['position_mm'], seq_hit['position_mm'], atol=1e-12)
        np.testing.assert_allclose(amplitude(ns_hit), amplitude(seq_hit), atol=3e-11)
        self.assertAlmostEqual(ns_hit['weight'], 0.65, places=13)
        self.assertAlmostEqual(seq_hit['weight'], 0.65, places=13)
        self.assertLess(abs(ns_res['budget']['closure_error']), 1e-12)

    def test_littrow_solver_handles_prism_bent_beam_and_explicit_interface(self):
        from ope_optics.scene import littrow
        raw = scene(
            component('prism', 'expander', 10., rotation=[0., 15., 0.], apex_deg=60., material='custom', index=1.5),
            component('grating', 'echelle', 45., position=[-12., 0., 42.], width_mm=40., height_mm=40., grooves_mm=600., order=-1),
            illumination=source(lambda_nm=532.),
        )
        model = import_model(raw)
        solved = littrow(model, 'echelle')
        k_in = np.asarray(solved['incident_direction'])
        self.assertGreater(abs(k_in[0]), 0.1)  # Bent by the prism
        model['elements'][1]['rotation_deg'] = solved['rotation']
        traced = execute('trace', model, dict(detail='full'))
        grating_events = [e for p in traced['paths'] for e in p['events'] if e['element_id'] == 'echelle' and e['accepted']]
        self.assertTrue(grating_events)
        ev = grating_events[0]
        np.testing.assert_allclose(ev['direction_out'], -np.asarray(ev['direction_in']), atol=1e-11)


if __name__ == '__main__':
    unittest.main()
