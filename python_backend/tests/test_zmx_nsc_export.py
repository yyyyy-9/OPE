import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ope_optics.exchange_cli import main as exchange_cli_main
from ope_optics.mcp_server import WorkspacePolicy, _call_tool
from ope_optics.models import rotation_xyz
from ope_optics.ns_batch import trace_scene_soa
from ope_optics.optical_model import normalize as normalize_model
from ope_optics.zemax import DEFAULT_INSTALL, COMPILER
from ope_optics.zmx_nsc import (
    compile_ope_to_nsc_spec,
    export_ope_to_zmx_nsc,
    matrix_from_nsc_tilt_xyz,
    nsc_tilt_xyz_from_matrix,
)


def _make_wedge_fizeau_model(*, jones_uv=None, high_level_plate=False):
    """Build a self-contained non-sequential wedged-plate Fizeau interferometer in OPE."""
    if jones_uv is None:
        jones_uv = [[1.0, 0.0], [0.0, 0.0]]
    wedge_deg = 2.0 / 60.0
    elements = [
        {
            'id': 'DET_RETURN',
            'name': 'Inline Return Monitor',
            'type': 'detector',
            'enabled': True,
            'position_mm': [0.0, 0.0, 15.0],
            'rotation_deg': [0.0, 0.0, 0.0],
            'parameters': {
                'width_mm': 20.0,
                'height_mm': 20.0,
                'pixels_x': 64,
                'pixels_y': 64,
                'absorb': True,
                'shape': 'rectangle',
                'direction_filter': 'backward',
            },
        },
    ]
    if high_level_plate:
        elements.append({
            'id': 'WEDGE_PLATE',
            'name': 'Wedged Reference Flat',
            'type': 'plate',
            'enabled': True,
            'position_mm': [0.0, 0.0, 30.0],
            'rotation_deg': [0.0, 0.0, 0.0],
            'parameters': {
                'diameter_mm': 50.0,
                'thickness_mm': 20.0,
                'medium_id': 'fused_silica',
                'absorb_edge': True,
                'wedge_x_deg': wedge_deg,
                'wedge_y_deg': 0.0,
            },
        })
    else:
        elements.extend([
            {
                'id': 'WEDGE_F',
                'name': 'Wedge Front',
                'type': 'interface',
                'enabled': True,
                'position_mm': [0.0, 0.0, 30.0],
                'rotation_deg': [0.0, 0.0, 0.0],
                'parameters': {
                    'geometry': {'profile': 'conic', 'radius_mm': 0.0, 'conic': 0.0, 'asphere': []},
                    'aperture': {'shape': 'circle', 'width_mm': 50.0, 'height_mm': 50.0, 'inner_mm': 0.0},
                    'interaction': {'kind': 'refract', 'medium_before': 'ambient', 'medium_after': 'fused_silica'},
                },
            },
            {
                'id': 'WEDGE_B',
                'name': 'Wedge Back',
                'type': 'interface',
                'enabled': True,
                'position_mm': [0.0, 0.0, 50.0],
                'rotation_deg': [wedge_deg, 0.0, 0.0],
                'parameters': {
                    'geometry': {'profile': 'conic', 'radius_mm': 0.0, 'conic': 0.0, 'asphere': []},
                    'aperture': {'shape': 'circle', 'width_mm': 50.0, 'height_mm': 50.0, 'inner_mm': 0.0},
                    'interaction': {'kind': 'refract', 'medium_before': 'fused_silica', 'medium_after': 'ambient'},
                },
            },
        ])
    # Mirror tilted to retro-reflect refracted beam through 2 arcmin silica wedge (n ~ 1.457 => air tilt ~ 0.914 arcmin)
    n_s = 1.457017
    air_tilt_deg = (n_s - 1.0) * wedge_deg
    elements.append({
        'id': 'TEST_MIR',
        'name': 'Test Flat Mirror',
        'type': 'interface',
        'enabled': True,
        'position_mm': [0.0, 0.0, 350.0],
        'rotation_deg': [air_tilt_deg, 0.0, 0.0],
        'parameters': {
            'geometry': {'profile': 'conic', 'radius_mm': 0.0, 'conic': 0.0, 'asphere': []},
            'aperture': {'shape': 'circle', 'width_mm': 50.0, 'height_mm': 50.0, 'inner_mm': 0.0},
            'interaction': {'kind': 'mirror', 'medium_before': 'ambient', 'medium_after': 'ambient'},
        },
    })
    return {
        'schema': 'ope-optical-model-v1',
        'id': 'test_wedge_fizeau_nsc',
        'name': 'Test Wedge Fizeau NSC',
        'units': {'length': 'mm', 'wavelength': 'nm', 'spectral_width': 'pm', 'angle': 'deg', 'opd': 'nm'},
        'mode': 'nonsequential',
        'environment': {'medium_id': 'ambient'},
        'media': {
            'ambient': {'name': 'Air', 'model': 'constant', 'index': 1.0},
            'fused_silica': {
                'name': 'C79-80',
                'model': 'constant',
                'index': n_s,
                'zemax_material': {'model': 'catalog', 'name': 'C79-80', 'catalog': 'CORNING.AGF'},
            },
        },
        'illumination': {
            'position': [0.0, 0.0, 0.0],
            'rotation': [0.0, 0.0, 0.0],
            'kind': 'finite',
            'shape': 'rectangle',
            'width_mm': 4.0,
            'height_mm': 4.0,
            'divergence_x_mrad': 0.0,
            'divergence_y_mrad': 0.0,
            'samples_x': 15,
            'samples_y': 15,
            'lambda_nm': 632.93,
            'wavelengths_nm': [632.93],
            'wavelength_weights': [1.0],
            'span_pm': 0.0,
            'wavelength_count': 1,
            'spectrum_fwhm_pm': 0.0,
        },
        'elements': elements,
        'tracing': {
            'max_events': 20,
            'max_distance_mm': 10000.0,
            'min_relative_weight': 1e-6,
            'max_paths': 20000,
            'fresnel_split': True,
            'sequence': [],
        },
        'analysis': {
            'detector_id': 'DET_RETURN',
            'trace_options': {'jones_uv': jones_uv},
        },
        'metadata': {},
    }


class TestNonSeqDisplayAndZmxNscExport(unittest.TestCase):
    def test_ns_batch_display_rays_stratified_reach_test_mirror(self):
        """Regression test: high-power deep T_primary rays must not be starved out of 2D/3D display_rays by early F/B bounces."""
        model = normalize_model(_make_wedge_fizeau_model())
        res = trace_scene_soa(model, display_limit=120)
        disp = res['paths']
        self.assertGreater(len(disp), 0)
        reaches_mirror = sum(
            1 for r in disp
            if any(
                max(float(seg['a_mm'][2]), float(seg['b_mm'][2])) > 340.0
                for seg in r.get('segments', [])
            )
        )
        # Before route-stratified bucketing, 15*15=225 early F_primary rays filled all 120 slots (0 reached mirror!).
        self.assertGreater(reaches_mirror, 20)
        self.assertLess(abs(float(res['budget']['closure_error'])), 1e-12)

    def test_nsc_tilt_xyz_roundtrip(self):
        cases = [
            [0.0, 0.0, 0.0],
            [89.9514327595, 0.0, 0.0],
            [-90.0, 0.0, 0.0],
            [26.0, -14.5, 33.2],
            [-45.0, 89.999999, 12.0],
            [15.0, 90.0, 0.0],
        ]
        for ang in cases:
            R = rotation_xyz(ang)
            tilts = nsc_tilt_xyz_from_matrix(R)
            R2 = matrix_from_nsc_tilt_xyz(tilts)
            self.assertLess(float(np.max(np.abs(R - R2))), 1e-11, f'Failed roundtrip for {ang}')

    def test_compile_interface_wedge_and_backward_detector(self):
        model = _make_wedge_fizeau_model(jones_uv=[[1.0, 0.0], [0.0, 0.0]])
        spec = compile_ope_to_nsc_spec(model, analysis_rays=2048)
        self.assertEqual(spec['schema'], 'ope-zmx-nsc-spec-v1')
        types = [o['nsc_type'] for o in spec['objects']]
        self.assertEqual(types, ['SourceRectangle', 'DetectorRectangle', 'Cylinder2Volume', 'StandardSurface'])

        det = spec['objects'][1]
        self.assertEqual(det['material']['kind'], 'air')
        self.assertEqual(det['parameters']['front_only'], 1)
        self.assertEqual(det['parameters']['polarization'], 1)  # Ex for Jx=1
        # Backward filter flips local +Z by 180 deg around X -> [180, 0, 0]
        R_det = matrix_from_nsc_tilt_xyz(det['tilt_xyz_deg'])
        self.assertAlmostEqual(float(R_det[2, 2]), -1.0, places=10)

        wedge = spec['objects'][2]
        self.assertEqual(wedge['material']['name'], 'C79-80')
        self.assertAlmostEqual(wedge['parameters']['z_length_mm'], 20.0, places=9)
        self.assertAlmostEqual(wedge['parameters']['back_angle_y_deg'], 2.0 / 60.0, places=9)
        self.assertAlmostEqual(wedge['parameters']['back_angle_x_deg'], 0.0, places=9)
        self.assertEqual(wedge['face_coatings']['Side'], 'ABSORB')

        mir = spec['objects'][3]
        self.assertEqual(mir['material']['name'], 'MIRROR')
        self.assertEqual(mir['face_coatings']['All'], 'I.0')

    def test_compile_high_level_plate_and_ey_polarization(self):
        model = _make_wedge_fizeau_model(jones_uv=[[0.0, 0.0], [1.0, 0.0]], high_level_plate=True)
        spec = compile_ope_to_nsc_spec(model)
        det = spec['objects'][1]
        self.assertEqual(det['parameters']['polarization'], 2)  # Ey for Jy=1
        wedge = spec['objects'][2]
        self.assertEqual(wedge['nsc_type'], 'Cylinder2Volume')
        self.assertAlmostEqual(wedge['parameters']['back_angle_y_deg'], 2.0 / 60.0, places=9)

    def test_compile_even_asphere_lens_and_strict_coatings(self):
        model = _make_wedge_fizeau_model()
        model['media']['lens_glass'] = {
            'name': 'Model Glass',
            'model': 'constant',
            'index': 1.4571,
            'zemax_material': {'model': 'model_glass', 'nd': 1.45856, 'vd': 67.5, 'dpgf': 0.0},
        }
        lens_pair = [
            {
                'id': 'L1_F', 'name': 'L1_F', 'type': 'interface', 'enabled': True,
                'position_mm': [0.0, 0.0, 5.0], 'rotation_deg': [0.0, 0.0, 0.0],
                'parameters': {
                    'geometry': {'profile': 'conic', 'radius_mm': 900.0, 'conic': 0.0, 'asphere': []},
                    'aperture': {'shape': 'circle', 'width_mm': 50.0, 'height_mm': 50.0, 'inner_mm': 0.0},
                    'interaction': {'kind': 'refract', 'medium_before': 'ambient', 'medium_after': 'lens_glass', 'coating': {'type': 'ideal_ar'}},
                },
            },
            {
                'id': 'L1_B', 'name': 'L1_B', 'type': 'interface', 'enabled': True,
                'position_mm': [0.0, 0.0, 12.0], 'rotation_deg': [0.0, 0.0, 0.0],
                'parameters': {
                    'geometry': {'profile': 'conic', 'radius_mm': 260.0, 'conic': 0.0, 'asphere': [-3.76e-9]},
                    'aperture': {'shape': 'circle', 'width_mm': 48.0, 'height_mm': 48.0, 'inner_mm': 0.0},
                    'interaction': {'kind': 'refract', 'medium_before': 'lens_glass', 'medium_after': 'ambient', 'coating': {'type': 'ideal_ar'}},
                },
            },
        ]
        model['elements'] = lens_pair + model['elements']
        spec = compile_ope_to_nsc_spec(model, strict=True)
        lens_obj = spec['objects'][1]
        self.assertEqual(lens_obj['nsc_type'], 'EvenAsphereLens')
        self.assertEqual(lens_obj['material']['kind'], 'model_glass')
        self.assertAlmostEqual(lens_obj['parameters']['thickness_mm'], 7.0, places=9)
        self.assertAlmostEqual(lens_obj['parameters']['asphere2_r4_to_r16'][0], -3.76e-9, places=15)
        self.assertEqual(lens_obj['face_coatings']['Front'], 'I.99999999')
        self.assertEqual(lens_obj['face_coatings']['Back'], 'I.99999999')

        # Non-default scalar transmittance fails strict=True
        model['elements'][0]['parameters']['interaction']['coating'] = {'type': 'scalar', 'reflectance': 0.123, 'transmittance': 0.877}
        with self.assertRaises(ValueError):
            compile_ope_to_nsc_spec(model, strict=True)

    def test_cli_and_mcp_spec_only(self):
        model = _make_wedge_fizeau_model()
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / 'wedge.ope.json'
            cli_out = Path(td) / 'wedge_nsc_cli.json'
            mcp_out = Path(td) / 'wedge_nsc_mcp.json'
            in_p.write_text(json.dumps(model), encoding='utf-8')

            rc = exchange_cli_main(['ope-to-zmx-nsc', str(in_p), '--out', str(cli_out), '--spec-only', '--analysis-rays', '1024'])
            self.assertEqual(rc, 0)
            spec = json.loads(cli_out.read_text(encoding='utf-8'))
            self.assertEqual(spec['schema'], 'ope-zmx-nsc-spec-v1')
            self.assertEqual(spec['objects'][0]['parameters']['analysis_rays'], 1024)

            pol = WorkspacePolicy.from_config([td])
            res = _call_tool('ope_convert_zmx', {
                'direction': 'ope_to_zmx_nsc',
                'input_path': str(in_p),
                'out_path': str(mcp_out),
                'spec_only': True,
                'analysis_rays': 512,
            }, pol)
            self.assertEqual(res['direction'], 'ope_to_zmx_nsc')
            self.assertEqual(res['objects_count'], 4)
            self.assertTrue(mcp_out.is_file())


if __name__ == '__main__':
    unittest.main()
