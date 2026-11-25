"""Full-aperture camera fields against tilted plane waves, including pixel integration."""
import json
import math
import unittest
from pathlib import Path

import numpy as np

from ope_optics.api import execute
from ope_optics.optical_model import import_model
from ope_optics.propagation import trace_model
from ope_optics.spatial_coherence import _check_transport
from test_coherent_trace import JONES_V, component, scene, source


def sheared_beams(samples=9, tilt_deg=0.):
    # The splitter return and tilted-mirror return hit one CCD. Four interactions
    # select the two primary returns. A reflected higher order terminates at the depth limit.
    model = import_model(scene(
        component('splitter', 'BS', 5., reflectance=.5, transmittance=.5),
        component('mirror', 'M', 520., rotation=[0., .03, 0.], reflectance=1., reflection_phase_rad=math.pi),
        component('detector', 'CCD', -1., width_mm=4., height_mm=2., pixels_x=80, pixels_y=10),
        illumination=source(width_mm=2., height_mm=2., samples_x=samples, samples_y=samples), max_events=4))
    model['illumination']['fields'][0]['tilt_deg'] = [0., tilt_deg]
    return model


def camera_trace(model):
    return trace_model(model, detail='hits', jones_uv=JONES_V, spatial_coherence='coherent')['interference'][0]


def reference_image(x, tilt_deg):
    # Intersect two infinite plane waves with an x/y pixel. Integrate the cosine
    # across its physical width analytically. Fields are y-polarized.
    theta, alpha = np.deg2rad([tilt_deg, .03])
    incident = np.array([np.sin(theta), np.cos(theta)])
    direct = incident * [1., -1.]
    normal = np.array([np.sin(alpha), np.cos(alpha)])
    returned = incident - 2*(normal @ incident)*normal
    beat = returned - direct
    piston = (incident-returned)[1]*520. - (incident-direct)[1]*5.
    delta = beat[0]*x - beat[1] + piston
    amp_a = 1j*np.sqrt(.5)
    amp_b = -.5*np.sqrt(abs(returned[1]/incident[1]))
    pixel_width, pixel_height, area = .05, .2, 4.
    cross = np.conj(amp_a)*amp_b*np.exp(2j*np.pi*delta/.000633)
    return (abs(amp_a)**2 + abs(amp_b)**2 + 2*cross.real*np.sinc(beat[0]*pixel_width/.000633))*pixel_width*pixel_height/area


class SpatialCoherenceTests(unittest.TestCase):
    def test_parallel_mirror_cavity_finite_returns_on_every_pixel(self):
        example = Path(__file__).resolve().parents[1] / 'examples' / 'tilted_mirror_interferometer.ope.json'
        model = json.loads(example.read_text(encoding='utf-8'))
        source = model['illumination']
        source['fields'][0]['tilt_deg'] = [0., 0.]
        surfaces = {surface['id']: surface for surface in model['elements']}
        wave_mm = source['lambda_nm'] * 1e-6
        fraction = 3 / 16
        cavity_length = (20000 + fraction) * wave_mm / 2
        surfaces['M']['position_mm'][2] = surfaces['BS']['position_mm'][2] + cavity_length
        surfaces['M']['rotation_deg'] = [0., 0., 0.]

        # On axis the illuminated rectangle covers exactly 40 x 10 camera pixels.
        illuminated = np.zeros((10, 80), dtype=bool)
        illuminated[:, 20:60] = True
        # Relative to direct reflection each return gains a mirror phase of pi
        # and a round-trip propagation phase of 2 pi * fraction.
        mirror_return = -np.exp(2j * np.pi * fraction)
        r, t = 1j / np.sqrt(2), 1 / np.sqrt(2)
        for returns in range(4):
            with self.subTest(cavity_returns=returns):
                model['tracing']['max_events'] = 2 + 2 * returns
                amplitudes = [r] + [t**2 * mirror_return * (r * mirror_return)**j for j in range(returns)]
                expected = abs(sum(amplitudes))**2
                row = camera_trace(model)
                self.assertEqual(row['field_summaries'][0]['routes'], 1 + returns)
                self.assertEqual(row['samples'], 81 * (1 + returns))
                np.testing.assert_array_equal(row['valid_pixels'], illuminated)
                np.testing.assert_allclose(row['pixel_power'], illuminated * (expected / 400), rtol=0, atol=3e-13)
                self.assertAlmostEqual(row['incoherent_total_power'], sum(abs(a)**2 for a in amplitudes), places=12)

    def test_shear_with_oblique_incident_plane_wave_and_refinement(self):
        x = (np.arange(80)+.5)*.05 - 2
        overlap = (x > -.6) & (x < .25)
        theory = reference_image(x[overlap], .01)
        powers = []
        for count in (9, 17):
            model = sheared_beams(count, .01)
            result = camera_trace(model)
            intensity = np.array(result['pixel_power'])
            np.testing.assert_allclose(intensity[5, overlap], theory, rtol=0, atol=3e-11)
            powers.append(result['coherent_total_power'])
            self.assertEqual(result['field_summaries'][0]['routes'], 2)
            self.assertGreater(np.ptp(intensity[5, overlap]), .003)
        self.assertAlmostEqual(*powers, places=9)
        independent = trace_model(model, jones_uv=JONES_V)['interference'][0]
        self.assertAlmostEqual(independent['coherent_total_power'], independent['incoherent_total_power'])

    def test_trace_entry_point_and_independent_fields(self):
        model = sheared_beams(5)
        model['illumination']['fields'] *= 2
        model['illumination']['fields'][1] = dict(model['illumination']['fields'][0], id='beam_b')
        row = execute('trace', model, {'jones_uv': JONES_V, 'spatial_coherence':'coherent',
                                       'detector_id':'CCD', 'detail':'summary'})['interference'][0]
        self.assertEqual(row['pixels_xy'], [80,10])
        self.assertEqual(len(row['field_ids']), 2)
        one, two = row['field_summaries']
        self.assertAlmostEqual(one['coherent_total_power'], two['coherent_total_power'])
        self.assertAlmostEqual(row['coherent_total_power'], one['coherent_total_power']+two['coherent_total_power'])

    def test_native_and_nearest_detectors_share_a_power_measure(self):
        from ope_optics.api import examples
        model = examples('singlet', fmt='model')
        detector = model['elements'][-1]
        detector['position_mm'] = [0., 0., 10.]
        detector['parameters']['detector'].update(pixels_x=8,pixels_y=8)
        detector['parameters']['aperture'].update(shape='rectangle',width_mm=2.,height_mm=2.)
        model.update(elements=[detector], illumination=sheared_beams(5)['illumination'])
        for mode in ('sequential', 'nonsequential'):
            model['mode'] = mode
            row = camera_trace(model)
            np.testing.assert_allclose(row['pixel_power'], np.full((8,8),1./64), rtol=0, atol=1e-14)

    def test_uncalculable_camera_is_explicit(self):
        model = sheared_beams(5)
        with self.assertRaisesRegex(ValueError,'jones_uv'):
            trace_model(model,spatial_coherence='coherent')
        model['illumination']['divergence_x_mrad']=1
        with self.assertRaisesRegex(ValueError,'collimated'):
            camera_trace(model)
        model['illumination']['divergence_x_mrad']=0
        model['elements'][-1]['parameters']['pixels_x']=4
        with self.assertRaisesRegex(ValueError,'Nyquist'):
            camera_trace(model)
        # Both transverse axes reverse between surfaces: equal endpoint signs
        # alone would admit an interior point focus.
        launch=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        end=launch*[-1.,-1.,1.]+[0.,0.,2.]
        histories=[[{'position_mm':p,'direction_in':[0.,0.,1.]}] for p in end]
        with self.assertRaisesRegex(ValueError,'Caustic'):
            _check_transport(launch,histories,np.array([[0,1,2]]))

    def test_obscured_source_region_is_not_filled(self):
        model = import_model(scene(
            component('block', 'obscuration', 2, width_mm=.6, height_mm=.6),
            component('detector', 'CCD', 4, width_mm=2, height_mm=2, pixels_x=16, pixels_y=16),
            illumination=source(width_mm=2, height_mm=2, samples_x=9, samples_y=9)))
        row = camera_trace(model)
        self.assertFalse(row['valid_pixels'][8][8])
        self.assertEqual(row['pixel_power'][8][8], 0.)
        self.assertAlmostEqual(row['pixel_power'][0][0], 1./256)
