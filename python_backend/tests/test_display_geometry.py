"""Synthetic regression tests for clear-aperture display envelopes (`display_geometry`)."""
from __future__ import annotations

import copy
import unittest
import numpy as np

from ope_optics.display_geometry import native_medium_envelopes, outer_ring
from ope_optics.optical_model import describe, normalize


def _synthetic_cemented_system() -> dict:
    """Build a synthetic 6-element-body (2 cemented doublets + 2 singlets) sequential model."""
    def _refract_face(fid: str, z_mm: float, r_mm: float, ap_mm: float, before: str, after: str) -> dict:
        return {
            'id': fid,
            'name': fid,
            'type': 'interface',
            'enabled': True,
            'position_mm': [0.0, 0.0, float(z_mm)],
            'rotation_deg': [0.0, 0.0, 0.0],
            'parameters': {
                'geometry': {'profile': 'conic', 'radius_mm': float(r_mm), 'conic': 0.0, 'asphere': []},
                'aperture': {'shape': 'circle', 'width_mm': float(ap_mm), 'height_mm': float(ap_mm), 'inner_mm': 0.0},
                'interaction': {'kind': 'refract', 'medium_before': before, 'medium_after': after},
            },
        }

    stop_face = {
        'id': 'S6',
        'name': 'STOP',
        'type': 'interface',
        'enabled': True,
        'position_mm': [0.0, 0.0, 22.0],
        'rotation_deg': [0.0, 0.0, 0.0],
        'parameters': {
            'geometry': {'profile': 'conic', 'radius_mm': 0.0, 'conic': 0.0, 'asphere': []},
            'aperture': {'shape': 'circle', 'width_mm': 14.0, 'height_mm': 14.0, 'inner_mm': 0.0},
            'interaction': {'kind': 'stop', 'medium_before': 'ambient', 'medium_after': 'ambient'},
        },
    }
    det_face = {
        'id': 'IMG',
        'name': 'Detector',
        'type': 'interface',
        'enabled': True,
        'position_mm': [0.0, 0.0, 65.0],
        'rotation_deg': [0.0, 0.0, 0.0],
        'parameters': {
            'geometry': {'profile': 'conic', 'radius_mm': 0.0, 'conic': 0.0, 'asphere': []},
            'aperture': {'shape': 'rectangle', 'width_mm': 24.0, 'height_mm': 24.0, 'inner_mm': 0.0},
            'interaction': {'kind': 'detector', 'medium_before': 'ambient', 'medium_after': 'ambient'},
            'detector': {'pixels_x': 64, 'pixels_y': 64},
        },
    }

    raw = {
        'schema': 'ope-optical-model-v1',
        'id': 'synthetic_six_body_objective',
        'name': 'Synthetic Cemented Objective',
        'mode': 'sequential',
        'units': {'length': 'mm', 'wavelength': 'nm', 'spectral_width': 'pm', 'angle': 'deg', 'opd': 'nm'},
        'environment': {'medium_id': 'ambient'},
        'media': {
            'ambient': {'name': 'Air', 'model': 'constant', 'index': 1.0},
            'glass_1': {'name': 'Crown A', 'model': 'constant', 'index': 1.5168},
            'glass_2': {'name': 'Flint A', 'model': 'constant', 'index': 1.6727},
            'glass_3': {'name': 'Crown B', 'model': 'constant', 'index': 1.5891},
            'glass_4': {'name': 'Flint B', 'model': 'constant', 'index': 1.7174},
            'glass_5': {'name': 'Field Crown', 'model': 'constant', 'index': 1.6204},
        },
        'illumination': {
            'kind': 'finite',
            'shape': 'circle',
            'sampling': 'grid',
            'position': [0.0, 0.0, -10.0],
            'rotation': [0.0, 0.0, 0.0],
            'width_mm': 16.0,
            'height_mm': 16.0,
            'samples_x': 7,
            'samples_y': 7,
            'divergence_x_mrad': 0.0,
            'divergence_y_mrad': 0.0,
            'field_type': 'angle',
            'lambda_nm': 550.0,
            'wavelengths_nm': [550.0],
            'wavelength_weights': [1.0],
            'fields': [{'id': 'axis', 'name': '0 deg', 'offset_mm': [0.0, 0.0, 0.0], 'tilt_deg': [0.0, 0.0], 'weight': 1.0}],
        },
        'elements': [
            _refract_face('S1', 0.0, 36.0, 22.0, 'ambient', 'glass_1'),
            _refract_face('S2', 4.5, -28.0, 22.0, 'glass_1', 'glass_2'),
            _refract_face('S3', 7.0, -90.0, 22.0, 'glass_2', 'ambient'),
            _refract_face('S4', 12.0, 26.0, 18.0, 'ambient', 'glass_3'),
            _refract_face('S5', 16.0, 65.0, 18.0, 'glass_3', 'ambient'),
            stop_face,
            _refract_face('S7', 27.0, -45.0, 18.0, 'ambient', 'glass_4'),
            _refract_face('S8', 29.5, 28.0, 18.0, 'glass_4', 'glass_1'),
            _refract_face('S9', 34.5, -34.0, 18.0, 'glass_1', 'ambient'),
            _refract_face('S10', 40.0, 55.0, 20.0, 'ambient', 'glass_5'),
            _refract_face('S11', 43.5, -120.0, 20.0, 'glass_5', 'ambient'),
            det_face,
        ],
        'tracing': {'max_events': 32, 'max_distance_mm': 1000.0, 'min_relative_weight': 1e-6, 'max_paths': 10000, 'fresnel_split': False},
        'analysis': {'stop_id': 'S6', 'detector_id': 'IMG'},
        'metadata': {},
    }
    return normalize(raw)


class DisplayGeometryTests(unittest.TestCase):
    def setUp(self):
        self.model = _synthetic_cemented_system()

    def test_cemented_material_regions_have_six_distinct_envelopes(self):
        original = copy.deepcopy(self.model)
        description = describe(self.model)
        bodies = description['frame']['model']['bodies']
        self.assertEqual(
            [(b['front_id'], b['back_id'], b['medium_id']) for b in bodies],
            [
                ('S1', 'S2', 'glass_1'),
                ('S2', 'S3', 'glass_2'),
                ('S4', 'S5', 'glass_3'),
                ('S7', 'S8', 'glass_4'),
                ('S8', 'S9', 'glass_1'),
                ('S10', 'S11', 'glass_5'),
            ],
        )
        self.assertTrue(all(b['display_only'] and 'not mechanical or tracing' in b['boundary_definition'] for b in bodies))
        self.assertEqual(self.model, original)

    def test_display_connections_use_only_original_clear_rim_vertices(self):
        d = describe(self.model)
        stages = {s['id']: s for s in d['frame']['model']['stages']}
        for b in d['frame']['model']['bodies']:
            known = {tuple(p) for key in ('front_id', 'back_id') for p in outer_ring(stages[b[key]]['mesh'])}
            self.assertTrue(all(tuple(p) in known for p in b['triangles_mm']))
            self.assertEqual(len(b['outlines_mm']), 4)
            self.assertTrue(all(tuple(p) in known for edge in b['outlines_mm'] for p in edge))

    def test_pairing_uses_material_identity_instead_of_index_order(self):
        m = copy.deepcopy(self.model)
        for key, medium in m['media'].items():
            if key != m['environment']['medium_id']:
                medium.update(model='constant', index=1.6)
        self.assertEqual(len(describe(m)['frame']['model']['bodies']), 6)

    def test_no_tessellation_size_is_assumed(self):
        d = describe(self.model)
        stages = copy.deepcopy(d['frame']['model']['stages'])
        for stage in stages:
            mesh = stage['mesh']
            positions = np.asarray(mesh['positions_mm']).reshape(mesh['rings'], mesh['segments'] + 1, 3)
            mesh['positions_mm'] = positions[:, ::2].reshape(-1, 3).tolist()
            mesh['segments'] //= 2
        bodies = native_medium_envelopes(d['model'], stages)
        self.assertEqual(len(bodies), 6)
        self.assertTrue(all(len(b['triangles_mm']) == 16 * 6 for b in bodies))

    def test_an_internal_reference_does_not_split_a_material_region(self):
        m = copy.deepcopy(self.model)
        reference = copy.deepcopy(m['elements'][0])
        reference.update(id='inside_glass', name='internal reference')
        reference['position_mm'][2] = 1.5
        reference['parameters']['geometry'].update(radius_mm=0.0, conic=0.0, asphere=[])
        reference['parameters']['interaction'].update(kind='reference', medium_before='glass_1', medium_after='glass_1')
        m['elements'].insert(1, reference)
        bodies = describe(m)['frame']['model']['bodies']
        self.assertEqual(len(bodies), 6)
        self.assertEqual((bodies[0]['front_id'], bodies[0]['back_id']), ('S1', 'S2'))

    def test_unknown_or_discontinuous_region_is_not_closed_for_appearance(self):
        d = describe(self.model)
        model = copy.deepcopy(d['model'])
        model['elements'][1]['parameters']['interaction']['medium_before'] = 'ambient'
        bodies = native_medium_envelopes(model, d['frame']['model']['stages'])
        self.assertNotIn('S1__S2', [b['id'] for b in bodies])
        model['elements'] = model['elements'][:1]
        self.assertEqual(native_medium_envelopes(model, d['frame']['model']['stages']), [])

    def test_metadata_without_meshes_does_not_invent_an_envelope(self):
        d = describe(self.model, meshes=False)
        self.assertEqual(d['frame']['model']['bodies'], [])

    def test_negative_virtual_thickness_does_not_create_a_glass_volume(self):
        d = describe(self.model)
        model = copy.deepcopy(d['model'])
        model['elements'][1]['position_mm'][2] = -1.0
        bodies = native_medium_envelopes(model, d['frame']['model']['stages'])
        self.assertNotIn('S1__S2', [b['id'] for b in bodies])


if __name__ == '__main__':
    unittest.main()
