"""Regression tests for ZMX <-> OPE bidirectional bridge upgrades and Agent/MCP usability layer."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

from ope_optics.agent_tools import add_element, analyze_interferometry_tool
from ope_optics.api import capabilities, examples, execute
from ope_optics.cli import main as cli_main
from ope_optics.exchange_cli import capabilities as exchange_capabilities, main as exchange_main
from ope_optics.exchange_model import from_model, to_model
from ope_optics.interchange import from_ope
from ope_optics.mcp_server import TOOLS, WorkspacePolicy, handle_rpc_message
from ope_optics.zemax_file import (
    build_zmx_text,
    extract_zmx_text,
    format_ope_coating_to_zmx,
    inspect_zmx_summary,
    merge_zmx_configs_to_nonseq,
    parse_zmx_coating_to_ope,
    split_zmx_configs,
    strip_ignored_zmx_surfaces,
)


def _write_zmx_utf16(path: Path, lines: list[str]) -> Path:
    path.write_bytes(('\ufeff' + '\r\n'.join(lines) + '\r\n').encode('utf-16-le'))
    return path


def _make_sample_multiconfig_cavity_zmx(path: Path) -> Path:
    """Create a physically self-consistent 2-config collimator + glass-plate + air-gap Fizeau cavity .zmx with COAT + MCE.

    Geometry along +Z:
      STOP (z=0) -> L1_F (z=15, n=1.5) -> L1_B (z=20, air) ->
      Config 1: CAV_F_MIR (z=40, mirror) -> OBS_P (z=30)
      Config 2: CAV_F_TRANS (z=40, n=1.5) -> CAV_B_TRANS (z=50, air) -> T_MIRROR (z=55, mirror)
                -> CAV_B_RET (z=50, n=1.5) -> CAV_F_RET (z=40, air) -> OBS_P (z=30)
    Exact round-trip cavity OPL difference = 2*1.5*10 + 2*1.0*5 = 40.0 mm.
    """
    lines = [
        'VERS 250606 315 20120530 20120530',
        'MODE SEQ',
        'NAME FizeauMini',
        'UNIT MM X W X CM MR CPMM LU',
        'ENPD 10',
        'ENVD 20 1 0',
        'FTYP 0 0 1 2 0 0 0 1',
        'RAIM 0 0 2 0 0 1 0 0',
        'ROPD 2',
        'PWAV 1',
        'WAVM 1 0.6328 1',
        'WAVM 2 0.6330 1',
        'XFLN 0',
        'YFLN 0',
        'FWGN 1',
        'GLRS 1 0',
        'SURF 0',
        '  COMM OBJECT',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ INFINITY',
        '  DIAM 0 0 0 0 1 ""',
        'SURF 1',
        '  COMM STOP',
        '  STOP',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ 15',
        '  DIAM 6 1 0 0 1 ""',
        '  CLAP 0 6 0 0',
        'SURF 2',
        '  COMM L1_F',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ 5',
        '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        '  COAT I.99999999',
        'SURF 3',
        '  COMM L1_B',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ 20',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        '  COAT AR',
        'SURF 4',
        '  COMM CAV_F_MIR',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0',
        '  DISZ -10',
        '  GLAS MIRROR',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 5',
        '  COMM CAV_F_TRANS',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ 10',
        '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        '  COAT I.95',
        'SURF 6',
        '  COMM CAV_B_TRANS',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ 5',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 7',
        '  COMM T_MIRROR',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ -5',
        '  GLAS MIRROR',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 8',
        '  COMM CAV_B_RET',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ -10',
        '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 9',
        '  COMM CAV_F_RET',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ -10',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 10',
        '  COMM OBS_P',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ 0',
        '  DIAM 12 1 0 0 1 ""',
        '  CLAP 0 12 0 0',
        'MNUM 2 1',
        'IGNR 4 1 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 4 2 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 5 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 5 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 6 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 6 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 7 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 7 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 8 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 8 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 9 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 9 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'COTN 3 1 "AR" 0 0 0 1 1 0 0.0 "" 0',
        'COTN 3 2 "I.99" 0 0 0 1 1 0 0.0 "" 0',
        'PRWV 0 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'PRWV 0 2 2 0 0 0 0 1 1 1 0 0 "" 0',
        'MCOM 0 1 "RefSurface" 0 0 0 1 1 0 0.0 "" 0',
        'MCOM 0 2 "TestSurface" 0 0 0 1 1 0 0.0 "" 0',
        'TCE  0 1 0 0 0 0 0 1 1 1 0 0 "" 0',
    ]
    return _write_zmx_utf16(path, lines)


class TestZmxBridgeAndAgentTools(unittest.TestCase):
    def test_zmx_coating_mapping_follows_opticstudio_transmission_convention(self):
        # OpticStudio COATING.DAT: I.transmission -> T = 0.digits, R = 1 - T
        self.assertEqual(parse_zmx_coating_to_ope('I.99999999'), {'type': 'ideal_ar'})
        self.assertEqual(parse_zmx_coating_to_ope('IDEAL_AR'), {'type': 'ideal_ar'})
        c96 = parse_zmx_coating_to_ope('I.96')
        self.assertEqual(c96['type'], 'scalar')
        self.assertAlmostEqual(c96['transmittance'], 0.96, places=9)
        self.assertAlmostEqual(c96['reflectance'], 0.04, places=9)
        c0 = parse_zmx_coating_to_ope('I.0')
        self.assertAlmostEqual(c0['reflectance'], 1.0, places=9)
        self.assertAlmostEqual(c0['transmittance'], 0.0, places=9)
        c_ar = parse_zmx_coating_to_ope('AR')
        self.assertEqual(c_ar['type'], 'multilayer')
        self.assertAlmostEqual(c_ar['layers'][0]['n'], 1.38, places=6)
        self.assertIsNone(parse_zmx_coating_to_ope('MY_PROPRIETARY_HR_STACK'))

        # Reverse formatting OPE -> Zemax COAT token
        self.assertEqual(format_ope_coating_to_zmx({'type': 'ideal_ar'}), 'I.99999999')
        self.assertEqual(format_ope_coating_to_zmx({'type': 'scalar', 'reflectance': 0.04, 'transmittance': 0.96}), 'I.96')
        self.assertEqual(format_ope_coating_to_zmx({'type': 'scalar', 'reflectance': 1.0, 'transmittance': 0.0}), 'I.0')
        self.assertEqual(format_ope_coating_to_zmx(c_ar), 'AR')

    def test_bidirectional_roundtrip_dgrating_fzernike_toroidal_coat_and_mce_edva(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            zmx_in = _write_zmx_utf16(
                d / 'extended_input.zmx',
                [
                    'VERS 250606 315 20120530 20120530',
                    'MODE SEQ',
                    'NAME ExtendedRoundTrip',
                    'UNIT MM X W X CM MR CPMM LU',
                    'ENPD 10',
                    'ENVD 20 1 0',
                    'FTYP 0 0 1 1 0 0 0 0',
                    'RAIM 0 0 2 0 0 1 0 0',
                    'ROPD 2',
                    'PWAV 1',
                    'WAVM 1 0.55 1',
                    'XFLN 0',
                    'YFLN 0',
                    'FWGN 1',
                    'GLRS 1 0',
                    'SURF 0',
                    '  COMM OBJECT',
                    '  TYPE STANDARD',
                    '  CURV 0 0 0 0 0 ""',
                    '  DISZ INFINITY',
                    '  DIAM 0 0 0 0 1 ""',
                    'SURF 1',
                    '  COMM STOP',
                    '  STOP',
                    '  TYPE STANDARD',
                    '  CURV 0 0 0 0 0 ""',
                    '  DISZ 15',
                    '  DIAM 6 1 0 0 1 ""',
                    '  CLAP 0 6 0 0',
                    'SURF 2',
                    '  COMM ZERN_F',
                    '  TYPE FZERNIKE',
                    '  CURV 0.01 0 0 0 0 ""',
                    '  DISZ 5',
                    '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
                    '  XDAT 1 4',
                    '  XDAT 2 10',
                    '  XDAT 3 0',
                    '  XDAT 4 0',
                    '  XDAT 5 0',
                    '  XDAT 6 0.0025',
                    '  DIAM 10 1 0 0 1 ""',
                    '  CLAP 0 10 0 0',
                    '  COAT I.99999999',
                    'SURF 3',
                    '  COMM CYL_B',
                    '  TYPE TOROIDAL',
                    '  CURV 0 0 0 0 0 ""',
                    '  PARM 2 -80',
                    '  DISZ 20',
                    '  DIAM 10 1 0 0 1 ""',
                    '  CLAP 0 10 0 0',
                    '  COAT I.95',
                    'SURF 4',
                    '  COMM GRAT_M',
                    '  TYPE DGRATING',
                    '  CURV 0 0 0 0 0 ""',
                    '  PARM 1 0.6',
                    '  PARM 2 1',
                    '  DISZ -25',
                    '  GLAS MIRROR',
                    '  DIAM 12 1 0 0 1 ""',
                    '  CLAP 0 12 0 0',
                    'SURF 5',
                    '  COMM IMG',
                    '  TYPE STANDARD',
                    '  CURV 0 0 0 0 0 ""',
                    '  DISZ 0',
                    '  DIAM 15 1 0 0 1 ""',
                    '  CLAP 0 15 0 0',
                    'MNUM 2 1',
                    'EDVA 2 1 0.0025 0 6 0',
                    'EDVA 2 2 0.0075 0 6 0',
                ],
            )
            # Check MCE EDVA operand switches Zernike XDAT 6 between config 1 and config 2
            ex1 = extract_zmx_text(zmx_in, config=1)
            ex2 = extract_zmx_text(zmx_in, config=2)
            z1 = next(r for r in ex1['rows'] if r['id'] == 'ZERN_F')
            z2 = next(r for r in ex2['rows'] if r['id'] == 'ZERN_F')
            self.assertAlmostEqual(z1['ope_surface_extension']['zernike_coeff_mm'][3], 0.0025, places=9)
            self.assertAlmostEqual(z2['ope_surface_extension']['zernike_coeff_mm'][3], 0.0075, places=9)

            # ZMX -> OPE model -> OPE -> ZMX full bidirectional roundtrip!
            mod = to_model(ex2, launch_z_mm=-10.0, beam_diameter_mm=10.0, apply_zmx_coatings=True)
            els = {e['id']: e for e in mod['elements']}
            self.assertEqual(els['ZERN_F']['parameters']['geometry']['profile'], 'zernike')
            self.assertEqual(els['ZERN_F']['parameters']['interaction']['coating'], {'type': 'ideal_ar'})
            self.assertEqual(els['CYL_B']['parameters']['geometry']['profile'], 'cylinder_u')
            self.assertAlmostEqual(els['CYL_B']['parameters']['interaction']['coating']['reflectance'], 0.05, places=9)
            self.assertEqual(els['GRAT_M']['parameters']['interaction']['kind'], 'grating')
            self.assertAlmostEqual(els['GRAT_M']['parameters']['interaction']['grooves_mm'], 600.0, places=6)

            # Default from_ope still refuses grating (contract check), allow_extended=True exports cleanly!
            with self.assertRaises(ValueError):
                from_ope(mod)
            ex_back = from_model(mod, allow_extended=True)
            zmx_out = d / 'extended_rebuilt.zmx'
            built = build_zmx_text(ex_back, zmx_out)
            self.assertTrue(built['saved_model_reopen_checked'])
            rb_rows = {r['id']: r for r in built['exchange']['rows']}
            self.assertEqual(rb_rows['ZERN_F']['ope_surface_extension']['profile'], 'zernike')
            self.assertAlmostEqual(rb_rows['ZERN_F']['ope_surface_extension']['zernike_coeff_mm'][3], 0.0075, places=9)
            self.assertEqual(rb_rows['ZERN_F']['coating'], 'I.99999999')
            self.assertEqual(rb_rows['CYL_B']['ope_surface_extension']['profile'], 'cylinder_u')
            self.assertAlmostEqual(float(rb_rows['CYL_B']['radius_mm']), -80.0, places=9)
            self.assertEqual(rb_rows['CYL_B']['coating'], 'I.95')
            self.assertEqual(rb_rows['GRAT_M']['ope_surface_extension']['kind'], 'grating')
            self.assertAlmostEqual(rb_rows['GRAT_M']['ope_surface_extension']['grooves_mm'], 600.0, places=9)
            self.assertEqual(rb_rows['GRAT_M']['ope_surface_extension']['grating_mode'], 'reflection')

            # Also verify curved DGRATING roundtrips cleanly at exchange <-> .zmx level!
            ex_curved = copy.deepcopy(ex_back)
            for row in ex_curved['rows']:
                if row['id'] == 'GRAT_M':
                    row['radius_mm'] = '-200'
            built_c = build_zmx_text(ex_curved, d / 'curved_grating.zmx')
            rb_c = {r['id']: r for r in built_c['exchange']['rows']}
            self.assertAlmostEqual(float(rb_c['GRAT_M']['radius_mm']), -200.0, places=6)
            self.assertEqual(rb_c['GRAT_M']['ope_surface_extension']['kind'], 'grating')

    def test_inspect_zmx_summary_and_merge_cavity_inline_ar_upstream(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            zmx_p = _make_sample_multiconfig_cavity_zmx(d / 'mini_fizeau.zmx')
            info = inspect_zmx_summary(zmx_p)
            self.assertTrue(info['convertible'])
            self.assertEqual(info['total_configs'], 2)
            self.assertEqual(info['wavelengths_nm'], [632.8, 633.0])
            self.assertIn('COTN', info['mce_operands']['supported'])
            self.assertIn('PRWV', info['mce_operands']['supported'])
            self.assertIn('MCOM', info['mce_operands']['harmless'])
            self.assertIn('TCE', info['mce_operands']['harmless'])
            self.assertEqual(info['mce_operands']['unsupported'], [])
            self.assertEqual(info['per_config'][0]['coatings']['L1_B'], 'AR')
            self.assertEqual(info['per_config'][1]['coatings']['L1_B'], 'I.99')

            # Merge with cavity_inline + ar_upstream + explicit surface_coatings override
            merged = merge_zmx_configs_to_nonseq(
                zmx_p,
                detector_placement='cavity_inline',
                detector_offset_mm=8.0,
                detector_pixels=16,
                ar_upstream=True,
                surface_coatings={'CAV_F_TRANS': {'type': 'scalar', 'reflectance': 0.04, 'transmittance': 0.96}},
            )
            els = {e['id']: e for e in merged['elements']}
            self.assertIn('DET_RETURN', els)
            self.assertFalse(els['DET_RETURN']['parameters']['absorb'])
            self.assertEqual(els['DET_RETURN']['parameters']['direction_filter'], 'backward')
            self.assertEqual(els['L1_F']['parameters']['interaction']['coating'], {'type': 'ideal_ar'})
            self.assertEqual(els['L1_B']['parameters']['interaction']['coating'], {'type': 'ideal_ar'})
            self.assertAlmostEqual(els['CAV_F_TRANS']['parameters']['interaction']['coating']['reflectance'], 0.04, places=9)

            # Trace coherent return fringes through the 1-call merged model!
            merged['illumination']['wavelengths_nm'] = [632.8]
            merged['illumination']['wavelength_weights'] = [1.0]
            merged['illumination']['samples_x'] = 11
            merged['illumination']['samples_y'] = 11
            res = execute('trace', merged, {'detail': 'summary', 'spatial_coherence': 'coherent', 'jones_uv': [[1.0, 0.0], [0.0, 0.0]]})
            interf = [r for r in res.get('interference', []) if r['detector_id'] == 'DET_RETURN']
            self.assertTrue(interf)
            self.assertGreater(interf[0]['coherent_total_power'], 0.0)
            self.assertGreaterEqual(int(interf[0].get('branch_count', len(res.get('routes', [])))), 2)

    def test_add_element_and_mcp_tools_coatings_directional_monitor_curved_grating_and_interferometry(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pol = WorkspacePolicy(read_roots=[d], write_roots=[d], enforced=True)

            # 1) Verify MCP exposes 13 tools including ope_analyze_interferometry
            list_resp = handle_rpc_message({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}, policy=pol)
            tool_names = [t['name'] for t in list_resp['result']['tools']]
            self.assertEqual(len(tool_names), 13)
            self.assertIn('ope_analyze_interferometry', tool_names)

            # 2) Build a model with ope_add_element using coatings, curved coherent grating, and backward inline monitor
            base_m = examples('folded_mirror', fmt='model')
            base_p = d / 'base.ope.json'
            base_p.write_text(json.dumps(base_m), encoding='utf-8')

            r_lens = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                'params': {
                    'name': 'ope_add_element',
                    'arguments': {
                        'input_path': str(base_p),
                        'out_path': str(d / 'm_lens.ope.json'),
                        'elem_type': 'lens',
                        'elem_id': 'L_AR',
                        'after': 'SOURCE',
                        'spacing_mm': 20.0,
                        'focal_mm': 100.0,
                        'coating_front': 'ideal_ar',
                        'coating_back': {'type': 'multilayer', 'layers': [{'n': 1.38, 'thickness_nm': 99.6}]},
                        'wedge_x_deg': 0.05,
                    },
                },
            }, policy=pol)
            self.assertFalse(r_lens['result']['isError'], r_lens)
            m_lens = json.loads((d / 'm_lens.ope.json').read_text(encoding='utf-8'))
            l_el = next(e for e in m_lens['elements'] if e['id'] == 'L_AR')
            self.assertEqual(l_el['parameters']['coating_front'], {'type': 'ideal_ar'})
            self.assertEqual(l_el['parameters']['coating_back']['type'], 'multilayer')
            self.assertAlmostEqual(l_el['parameters']['wedge_x_deg'], 0.05, places=9)

            r_mon = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                'params': {
                    'name': 'ope_add_element',
                    'arguments': {
                        'input_path': str(d / 'm_lens.ope.json'),
                        'out_path': str(d / 'm_mon.ope.json'),
                        'elem_type': 'detector',
                        'elem_id': 'MON_BACK',
                        'after': 'L_AR',
                        'spacing_mm': 10.0,
                        'inline': True,
                        'direction_filter': 'backward',
                    },
                },
            }, policy=pol)
            self.assertFalse(r_mon['result']['isError'], r_mon)
            m_mon = json.loads((d / 'm_mon.ope.json').read_text(encoding='utf-8'))
            mon_el = next(e for e in m_mon['elements'] if e['id'] == 'MON_BACK')
            self.assertFalse(mon_el['parameters']['absorb'])
            self.assertEqual(mon_el['parameters']['direction_filter'], 'backward')

            r_grat = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call',
                'params': {
                    'name': 'ope_add_element',
                    'arguments': {
                        'input_path': str(d / 'm_mon.ope.json'),
                        'out_path': str(d / 'm_grat.ope.json'),
                        'elem_type': 'grating',
                        'elem_id': 'G_CURV',
                        'after': 'MON_BACK',
                        'spacing_mm': 15.0,
                        'grooves_mm': 600.0,
                        'order': -1,
                        'radius_mm': -200.0,
                        'conic': 0.0,
                        'profile': 'sphere',
                        'coherent_grating': True,
                        'te_efficiency': 0.85,
                        'tm_efficiency': 0.65,
                    },
                },
            }, policy=pol)
            self.assertFalse(r_grat['result']['isError'], r_grat)
            m_grat = json.loads((d / 'm_grat.ope.json').read_text(encoding='utf-8'))
            g_el = next(e for e in m_grat['elements'] if e['id'] == 'G_CURV')
            self.assertAlmostEqual(g_el['parameters']['radius_mm'], -200.0, places=6)
            self.assertTrue(g_el['parameters']['coherent_grating'])
            self.assertAlmostEqual(g_el['parameters']['te_efficiency'], 0.85, places=6)

            # 3) MCP ope_convert_zmx(direction='inspect_zmx' & 'zmx_to_nonseq' cavity_inline)
            zmx_p = _make_sample_multiconfig_cavity_zmx(d / 'cav.zmx')
            r_insp = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 5, 'method': 'tools/call',
                'params': {'name': 'ope_convert_zmx', 'arguments': {'direction': 'inspect_zmx', 'input_path': str(zmx_p)}},
            }, policy=pol)
            self.assertFalse(r_insp['result']['isError'], r_insp)
            self.assertEqual(r_insp['result']['structuredContent']['total_configs'], 2)

            ns_path = d / 'cav_nonseq.ope.json'
            r_ns = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 6, 'method': 'tools/call',
                'params': {
                    'name': 'ope_convert_zmx',
                    'arguments': {
                        'direction': 'zmx_to_nonseq',
                        'input_path': str(zmx_p),
                        'out_path': str(ns_path),
                        'engine': 'text',
                        'detector_placement': 'cavity_inline',
                        'detector_pixels': 16,
                        'ar_upstream': True,
                    },
                },
            }, policy=pol)
            self.assertFalse(r_ns['result']['isError'], r_ns)
            self.assertTrue(ns_path.exists())

            # 4) MCP ope_analyze_interferometry across all 4 modes + overwrite protection!
            sup_json = d / 'sup.json'
            sup_png = d / 'sup.png'
            r_sup = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 7, 'method': 'tools/call',
                'params': {
                    'name': 'ope_analyze_interferometry',
                    'arguments': {
                        'mode': 'sequential_superposition',
                        'input_path': str(zmx_p),
                        'configs': [1, 2],
                        'amplitudes': [0.2, 0.96],
                        'grid_size': 32,
                        'samples_x': 9,
                        'engine': 'text',
                        'out_path': str(sup_json),
                        'out_plot_path': str(sup_png),
                    },
                },
            }, policy=pol)
            self.assertFalse(r_sup['result']['isError'], r_sup)
            self.assertTrue(sup_json.exists())
            self.assertTrue(sup_png.exists())
            # Overwrite guard check (force=false must fail)
            r_sup_dup = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 8, 'method': 'tools/call',
                'params': {
                    'name': 'ope_analyze_interferometry',
                    'arguments': {
                        'mode': 'sequential_superposition',
                        'input_path': str(zmx_p),
                        'configs': [1, 2],
                        'out_path': str(sup_json),
                    },
                },
            }, policy=pol)
            self.assertTrue(r_sup_dup['result']['isError'])

            # export_npz + remix_routes on the merged non-seq cavity
            ns_mod = json.loads(ns_path.read_text(encoding='utf-8'))
            ns_mod['illumination']['wavelengths_nm'] = [632.8]
            ns_mod['illumination']['wavelength_weights'] = [1.0]
            ns_mod['illumination']['samples_x'] = 9
            ns_mod['illumination']['samples_y'] = 9
            ns_mono_p = d / 'cav_mono.ope.json'
            ns_mono_p.write_text(json.dumps(ns_mod), encoding='utf-8')

            npz_p = d / 'fields.npz'
            r_exp = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 9, 'method': 'tools/call',
                'params': {
                    'name': 'ope_analyze_interferometry',
                    'arguments': {
                        'mode': 'export_npz',
                        'input_path': str(ns_mono_p),
                        'out_path': str(npz_p),
                    },
                },
            }, policy=pol)
            self.assertFalse(r_exp['result']['isError'], r_exp)
            self.assertTrue(npz_p.exists())

            remix_png = d / 'remix.png'
            r_rmx = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 10, 'method': 'tools/call',
                'params': {
                    'name': 'ope_analyze_interferometry',
                    'arguments': {
                        'mode': 'remix_routes',
                        'input_path': str(npz_p),
                        'include_routes': [0, 1],
                        'out_plot_path': str(remix_png),
                    },
                },
            }, policy=pol)
            self.assertFalse(r_rmx['result']['isError'], r_rmx)
            self.assertTrue(remix_png.exists())
            self.assertEqual(len(r_rmx['result']['structuredContent']['selected_routes']), 2)

            # ftpsi_spectrum on multi-config .zmx -> resolves 2*n*d_glass + 2*d_air = 2*1.5*10 + 2*5 = 40.0 mm peak!
            ftpsi_png = d / 'ftpsi.png'
            r_ft = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 11, 'method': 'tools/call',
                'params': {
                    'name': 'ope_analyze_interferometry',
                    'arguments': {
                        'mode': 'ftpsi_spectrum',
                        'input_path': str(zmx_p),
                        'configs': [1, 2],
                        'amplitudes': [1.0, 1.0],
                        'wavelength_sweep_nm': [632.6, 633.0, 128],
                        'samples_x': 7,
                        'engine': 'text',
                        'out_plot_path': str(ftpsi_png),
                    },
                },
            }, policy=pol)
            self.assertFalse(r_ft['result']['isError'], r_ft)
            self.assertTrue(ftpsi_png.exists())
            top_opl = r_ft['result']['structuredContent']['top_peaks'][0]['opl_mm']
            self.assertAlmostEqual(top_opl, 40.0, delta=0.6)

    def test_cli_end_to_end_exchange_inspect_and_interferometry_routing(self):
        caps = capabilities(summary=True)
        self.assertIn('audit', caps['operations'])
        self.assertIn('interferometry', caps['operations'])
        self.assertIn('inspect-zmx', exchange_capabilities()['direct_commands'])

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            zmx_p = _make_sample_multiconfig_cavity_zmx(d / 'cli_cav.zmx')
            out_insp = d / 'inspect.json'
            self.assertEqual(exchange_main(['inspect-zmx', str(zmx_p), '--out', str(out_insp)]), 0)
            self.assertTrue(out_insp.exists())

            # Real subprocess test through `python -m ope_optics interferometry` and `exchange inspect-zmx`
            out_ft = d / 'cli_ftpsi.json'
            proc = subprocess.run(
                [
                    sys.executable, '-m', 'ope_optics', 'interferometry', str(zmx_p),
                    '--mode', 'ftpsi_spectrum', '--configs', '1,2', '--engine', 'text',
                    '--options', json.dumps({'wavelength_sweep_nm': [632.6, 633.0, 128], 'samples_x': 7}),
                    '--out', str(out_ft),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            ft_data = json.loads(out_ft.read_text(encoding='utf-8'))
            self.assertAlmostEqual(ft_data['top_peaks'][0]['opl_mm'], 40.0, delta=0.6)

    def test_split_configs_strip_ignored_and_downstream_merge_cli_mcp(self):
        caps = capabilities(summary=True)
        self.assertIn('split-configs', caps['zmx_bridge']['commands'])
        self.assertIn('strip-ignored', caps['zmx_bridge']['commands'])
        self.assertIn('split-configs', exchange_capabilities()['direct_commands'])
        self.assertIn('strip-ignored', exchange_capabilities()['direct_commands'])

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            zmx_p = _make_sample_multiconfig_cavity_zmx(d / 'multi_cav.zmx')
            pol = WorkspacePolicy(read_roots=[d], write_roots=[d], enforced=True)

            # 1) Stage 1 + Stage 2 via Python API with keep_raw=True (verifies raw retains ignored, clean strips all)
            split_dir = d / 'split_two_stage'
            rep = split_zmx_configs(zmx_p, split_dir, strip_ignored=True, keep_raw=True, engine='text')
            self.assertEqual(len(rep['configs']), 2)
            for item in rep['configs']:
                raw_info = inspect_zmx_summary(item['raw_path'])
                cln_info = inspect_zmx_summary(item['path'])
                self.assertEqual(raw_info['total_configs'], 1)
                self.assertEqual(cln_info['total_configs'], 1)
                self.assertGreater(raw_info['per_config'][0]['ignored_rows'], 0)
                self.assertEqual(cln_info['per_config'][0]['ignored_rows'], 0)
                self.assertEqual(item['ignored_remaining'], 0)
                self.assertGreater(item['removed_count'], 0)
                self.assertTrue(item['saved_model_reopen_checked'])

            # Overwrite guard check when force=False
            with self.assertRaises(FileExistsError):
                split_zmx_configs(zmx_p, split_dir, strip_ignored=True, keep_raw=False, engine='text', force=False)

            # 2) Standalone Stage 2: strip_ignored_zmx_surfaces on a raw single-config file
            standalone_clean = d / 'standalone_cfg1_clean.zmx'
            st_rep = strip_ignored_zmx_surfaces(rep['configs'][0]['raw_path'], standalone_clean, engine='text')
            self.assertEqual(st_rep['removed_count'], 5)
            self.assertEqual(inspect_zmx_summary(standalone_clean)['per_config'][0]['ignored_rows'], 0)

            # 3) Downstream merge_zmx_configs_to_nonseq directly from list of cleaned single-config .zmx files!
            merged_from_split = merge_zmx_configs_to_nonseq(
                rep['zmx_paths'],
                engine='text',
                detector_placement='cavity_inline',
                detector_offset_mm=8.0,
                ar_upstream=True,
            )
            self.assertEqual(merged_from_split['mode'], 'nonsequential')
            self.assertEqual(merged_from_split['metadata']['geometry_audit']['status'], 'passed')
            self.assertEqual(len(merged_from_split['metadata']['merge_diagnostics']['contradictions']), 0)

            # 4) CLI `exchange split-configs`, `exchange strip-ignored`, and `exchange zmx-to-nonseq --inputs`
            cli_dir = d / 'cli_split'
            self.assertEqual(exchange_main(['split-configs', str(zmx_p), '--out-dir', str(cli_dir), '--keep-raw']), 0)
            cli_clean_1 = d / 'cli_stripped_1.zmx'
            self.assertEqual(exchange_main(['strip-ignored', str(cli_dir / 'multi_cav_cfg1_raw.zmx'), '--out', str(cli_clean_1)]), 0)
            self.assertEqual(inspect_zmx_summary(cli_clean_1)['per_config'][0]['ignored_rows'], 0)
            cli_ns_out = d / 'cli_merged_from_inputs.ope.json'
            self.assertEqual(
                exchange_main([
                    'zmx-to-nonseq',
                    '--inputs', f"{cli_dir / 'multi_cav_cfg1.zmx'},{cli_dir / 'multi_cav_cfg2.zmx'}",
                    '--detector-placement', 'cavity_inline', '--ar-upstream', '--engine', 'text',
                    '--out', str(cli_ns_out),
                ]),
                0,
            )
            self.assertTrue(cli_ns_out.exists())

            # 5) MCP ope_convert_zmx(direction='split_configs' | 'strip_ignored' | 'zmx_to_nonseq' with input_paths)
            mcp_dir = d / 'mcp_split'
            r_split = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 20, 'method': 'tools/call',
                'params': {
                    'name': 'ope_convert_zmx',
                    'arguments': {
                        'direction': 'split_configs',
                        'input_path': str(zmx_p),
                        'out_dir': str(mcp_dir),
                        'keep_raw': True,
                        'engine': 'text',
                    },
                },
            }, policy=pol)
            self.assertFalse(r_split['result']['isError'], r_split)
            mcp_zmx_paths = r_split['result']['structuredContent']['zmx_paths']
            self.assertEqual(len(mcp_zmx_paths), 2)

            r_strip = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 21, 'method': 'tools/call',
                'params': {
                    'name': 'ope_convert_zmx',
                    'arguments': {
                        'direction': 'strip_ignored',
                        'input_path': str(mcp_dir / 'multi_cav_cfg2_raw.zmx'),
                        'out_path': str(d / 'mcp_cfg2_stripped.zmx'),
                        'engine': 'text',
                    },
                },
            }, policy=pol)
            self.assertFalse(r_strip['result']['isError'], r_strip)
            self.assertEqual(r_strip['result']['structuredContent']['removed_count'], 1)

            r_merge = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 22, 'method': 'tools/call',
                'params': {
                    'name': 'ope_convert_zmx',
                    'arguments': {
                        'direction': 'zmx_to_nonseq',
                        'input_paths': mcp_zmx_paths,
                        'out_path': str(d / 'mcp_merged.ope.json'),
                        'detector_placement': 'cavity_inline',
                        'ar_upstream': True,
                        'engine': 'text',
                    },
                },
            }, policy=pol)
            self.assertFalse(r_merge['result']['isError'], r_merge)
            self.assertTrue((d / 'mcp_merged.ope.json').exists())

    def test_ignm_conrady_model_glass_builtin_agf_and_cb_roundtrip(self):
        from ope_optics.zemax_file import _eval_agf_formula, _model_glass_index, BUILTIN_GLASSES, build_zmx_text, extract_zmx_text
        from ope_optics.zemax import _check_coordinate_breaks

        # 1) Official CDGM H-K9L & Corning C79-80 built-in Sellmeier 1 exact match to OpticStudio v25.2 AGF
        _, fid_k9, cd_k9 = BUILTIN_GLASSES['H-K9L']
        _, fid_c79, cd_c79 = BUILTIN_GLASSES['C79-80']
        self.assertAlmostEqual(_eval_agf_formula(fid_k9, cd_k9, 0.632955), 1.51508633503982, places=10)
        self.assertAlmostEqual(_eval_agf_formula(fid_c79, cd_c79, 0.632955), 1.45701639817571, places=10)

        # 2) OpticStudio Conrady Model Glass law matches real ZOS-API to < 1e-7 across crown & anomalous flint
        self.assertAlmostEqual(_model_glass_index(1.4585649713, 67.5, 0.0, 0.632955), 1.45711280770379, delta=1e-7)
        self.assertAlmostEqual(_model_glass_index(1.72, 29.5, 0.025, 0.4358343), 1.7526080913, delta=2e-7)
        self.assertAlmostEqual(_model_glass_index(1.72, 29.5, 0.025, 0.5876), 1.72, delta=1e-12)

        # 3) Tolerant CoordinateBreak readback check across native (dx/rx) vs text (decenter_x_mm/tilt_x_deg) schemas
        _check_coordinate_breaks(
            [{'native_surface': 5, 'id': 'CB1', 'dx': 0.0, 'dy': -0.03490658303587747, 'rx': -0.03333333329999999, 'ry': 0.0, 'rz': 0.0, 'order': 1, 'thickness_mm': -110.00000000000001}],
            [{'native_surface': 5, 'id': 'CB1', 'decenter_x_mm': 0.0, 'decenter_y_mm': -0.0349065830358775, 'tilt_x_deg': -0.0333333333, 'tilt_y_deg': 0.0, 'tilt_z_deg': 0.0, 'order': 1, 'thickness_mm': -110.0}],
        )

        # 4) 3-config IGNM range ignore + IGNR precedence + SCBD 3 Coordinate Return + Automatic DIAM + GLRS preservation
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            zmx_ignm = d / 'wedge_ignm.zmx'
            lines = [
                'VERS 250606 315 20120530 20120530', 'MODE SEQ', 'UNIT MM X W X CM MR CPMM LU',
                'ENPD 20', 'ENVD 20 1 0', 'GCAT SCHOTT CDGM CORNING MISC',
                'FTYP 0 0 1 1 0 0 1 2', 'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.63293 1', 'PWAV 1', 'GLRS 2 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  COMM PRE', '  TYPE STANDARD', '  DISZ 10', '  DIAM 15 0 0 0 1 ""',
                'SURF 2', '  STOP', '  COMM REF_STOP', '  TYPE STANDARD', '  DISZ 20', '  DIAM 15 0 0 0 1 ""',
                'SURF 3', '  COMM WEDGE_F_MIR', '  TYPE STANDARD', '  DISZ 0', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 15 0 0 0 1 ""',
                'SURF 4', '  COMM WEDGE_F_T', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 15', '  GLAS C79-80 0 0 1.458 67.8 0 0 0 0 0 0', '  DIAM 15 0 0 0 1 ""',
                'SURF 5', '  COMM CB_W', '  TYPE COORDBRK', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  PARM 3 0.03', '  DISZ 0',
                'SURF 6', '  COMM WEDGE_B_T', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 10', '  DIAM 15 0 0 0 1 ""',
                'SURF 7', '  COMM WEDGE_B_MIR', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 0', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 15 0 0 0 1 ""',
                'SURF 8', '  COMM WEDGE_B_RET2', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ -15', '  GLAS C79-80 0 0 1.458 67.8 0 0 0 0 0 0', '  DIAM 15 0 0 0 1 ""',
                'SURF 9', '  COMM CB_RET2', '  TYPE COORDBRK', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  SCBD 3 3 4', '  PARM 3 -0.03', '  PARM 6 1', '  DISZ 0',
                'SURF 10', '  COMM WEDGE_F_OUT2', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 0', '  DIAM 15 0 0 0 1 ""',
                'SURF 11', '  COMM TEST_MIR', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ -10', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 15 0 0 0 1 ""',
                'SURF 12', '  COMM WEDGE_B_RET3', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ -15', '  GLAS C79-80 0 0 1.458 67.8 0 0 0 0 0 0', '  DIAM 15 0 0 0 1 ""',
                'SURF 13', '  COMM CB_RET3', '  TYPE COORDBRK', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  SCBD 3 3 4', '  PARM 3 -0.03', '  PARM 6 1', '  DISZ 0',
                'SURF 14', '  COMM WEDGE_F_OUT3', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 0', '  DIAM 15 0 0 0 1 ""',
                'SURF 15', '  COMM CB_OBS', '  TYPE COORDBRK', '  SCBD 3 3 2', '  PARM 6 1', '  DISZ -20',
                'SURF 16', '  COMM IMAGE', '  TYPE STANDARD', '  DISZ 0', '  DIAM 15 0 0 0 1 ""',
                'MNUM 3 1',
                'IGNR 3 1 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 3 2 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 3 3 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNM 4 1 1 0 5 0 1 1 1 0 0 "" 0',
                'IGNM 4 2 0 0 5 0 1 1 1 0 0 "" 0',
                'IGNM 4 3 0 0 5 0 1 1 1 0 0 "" 0',
                'IGNR 6 1 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 6 2 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 6 3 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNM 7 1 1 0 10 0 1 1 1 0 0 "" 0',
                'IGNM 7 2 0 0 10 0 1 1 1 0 0 "" 0',
                'IGNM 7 3 1 0 10 0 1 1 1 0 0 "" 0',
                'IGNM 11 1 1 0 14 0 1 1 1 0 0 "" 0',
                'IGNM 11 2 1 0 14 0 1 1 1 0 0 "" 0',
                'IGNM 11 3 0 0 14 0 1 1 1 0 0 "" 0',
            ]
            zmx_ignm.write_bytes(('\ufeff' + '\r\n'.join(lines) + '\r\n').encode('utf-16-le'))

            summ = inspect_zmx_summary(zmx_ignm, engine='text')
            self.assertTrue(summ['convertible'])
            self.assertIn('IGNM', summ['mce_operands']['supported'])
            self.assertEqual(summ['mce_operands']['unsupported'], [])
            self.assertEqual(summ['per_config'][0]['ignored_rows'], 11)  # S4..S14 ignored in cfg1
            self.assertEqual(summ['per_config'][1]['ignored_rows'], 6)   # S3, S6, S11..S14 ignored in cfg2
            self.assertEqual(summ['per_config'][2]['ignored_rows'], 5)   # S3, S7..S10 ignored in cfg3

            # Verify Automatic semi-diameter solve and global_reference_id survive split & strip
            ex2 = extract_zmx_text(zmx_ignm, config=2)
            self.assertEqual(ex2['metadata'].get('global_reference_id'), 'REF_STOP')
            self.assertEqual(ex2['rows'][2].get('native_semi_diameter_solve'), 'Automatic')
            split_dir = d / 'split_ignm'
            sp = split_zmx_configs(zmx_ignm, split_dir, strip_ignored=True, keep_raw=True, engine='text')
            self.assertEqual(len(sp['zmx_paths']), 3)
            self.assertEqual(sp['configs'][0]['removed_count'], 11)
            self.assertEqual(sp['configs'][1]['removed_count'], 6)
            self.assertEqual(sp['configs'][2]['removed_count'], 5)
            # Verify GLRS points to REF_STOP in cleaned single-config file
            ex_c3_clean = extract_zmx_text(sp['zmx_paths'][2])
            gref_s = ex_c3_clean['metadata']['global_reference_surface']
            gref_row = next(r for r in ex_c3_clean['rows'] if r['native_surface'] == gref_s)
            self.assertEqual(gref_row['id'], 'REF_STOP')

            # 5) Upgraded ftpsi_spectrum: accepts BOTH split single-config .zmx list AND direct .ope.json nonseq sweep!
            ft_split = analyze_interferometry_tool(
                'ftpsi_spectrum',
                input_paths=sp['zmx_paths'][:2],
                amplitudes=[1.0, 1.0],
                wavelength_sweep_nm=[632.6, 633.0, 128],
                samples_x=5,
                engine='text',
            )
            # Round-trip OPL in 15 mm C79-80 wedge: 2 * 1.457017 * 15 = 43.71 mm
            self.assertAlmostEqual(ft_split['top_peaks'][0]['opl_mm'], 43.71, delta=0.8)

            # Reject non-.npz in remix_routes cleanly
            with self.assertRaises(ValueError) as ctx:
                analyze_interferometry_tool('remix_routes', input_path=str(sp['zmx_paths'][0]))
            self.assertIn('.npz', str(ctx.exception))

            # Direct .ope.json dispersive non-sequential FTPSI sweep with > LIMITS['wavelengths'] (24 wavelengths, chunked!)
            ns_doc = merge_zmx_configs_to_nonseq(
                sp['zmx_paths'],
                detector_placement='cavity_inline',
                detector_offset_mm=6.0,
                detector_pixels=32,
                ar_upstream=True,
                engine='text',
            )
            self.assertEqual(ns_doc['metadata']['geometry_audit']['status'], 'passed')
            # Size beam & detector cleanly for fast coherent FTPSI chunk test (0.03 deg wedge -> 0.42 mm pitch; 24 waves over 0.05 nm -> Nyquist = 92.1 mm!)
            ns_doc['illumination']['width_mm'] = 1.5
            ns_doc['illumination']['height_mm'] = 1.5
            ns_doc['illumination']['samples_x'] = 5
            ns_doc['illumination']['samples_y'] = 5
            ns_doc['tracing']['min_relative_weight'] = 1e-3
            for el in ns_doc['elements']:
                if el['id'] == 'DET_RETURN':
                    el['parameters']['width_mm'] = 4.0
                    el['parameters']['height_mm'] = 4.0
                    el['parameters']['pixels_x'] = 64
                    el['parameters']['pixels_y'] = 64
            ns_json = d / 'wedge_nonseq.ope.json'
            ns_json.write_text(json.dumps(ns_doc), encoding='utf-8')
            ft_ns = analyze_interferometry_tool(
                'ftpsi_spectrum',
                input_path=str(ns_json),
                detector_id='DET_RETURN',
                wavelength_sweep_nm=[632.90, 632.95, 24],
                samples_x=5,
                top_peaks=5,
            )
            self.assertEqual(ft_ns['wavelength_count'], 24)
            # Peak F<->T dispersive group OPL: 2 * n_g(1.4745) * 15 + 2 * 10 = 44.24 + 20.0 = 64.24 mm!
            # (Note: with 100% TEST_MIR, B<->T 20mm cancels via Gires-Tournois all-pass, leaving F<->T 64.24mm & F<->B 44.24mm!)
            self.assertAlmostEqual(ft_ns['top_peaks'][0]['opl_mm'], 64.24, delta=2.0)

    def test_cross_config_superposition_verifies_3d_detector_frame_and_projects_shifts(self):
        """combine_sequential_wavefronts verifies 3D coplanarity & projects shifted/rotated detector frames."""
        from ope_optics.conventions import INTERFACE_DEFAULTS, UNITS
        from ope_optics.interferometry import combine_sequential_wavefronts
        from ope_optics.optical_model import normalize
        from ope_optics.scene import CATALOG

        def make_beam(cx, det_cx, det_z=50.0, det_rot=(0.0, 0.0, 0.0)):
            return normalize(dict(
                schema='ope-optical-model-v1',
                id=f'beam_{cx}_{det_cx}',
                name='beam',
                units=dict(UNITS),
                mode='sequential',
                environment=dict(medium_id='ambient'),
                media=dict(ambient=dict(name='Air', model='constant', index=1.0)),
                illumination={
                    **dict(CATALOG['source_defaults']),
                    'kind': 'finite',
                    'shape': 'rectangle',
                    'position': [cx, 0.0, 0.0],
                    'rotation': [0.0, 0.0, 0.0],
                    'width_mm': 2.0,
                    'height_mm': 2.0,
                    'samples_x': 7,
                    'samples_y': 7,
                    'lambda_nm': 632.93,
                    'wavelengths_nm': [632.93],
                    'wavelength_weights': [1.0],
                },
                elements=[dict(
                    id='DET',
                    name='DET',
                    type='interface',
                    enabled=True,
                    position_mm=[det_cx, 0.0, det_z],
                    rotation_deg=list(det_rot),
                    parameters={
                        **{k: dict(v) if isinstance(v, dict) else v for k, v in INTERFACE_DEFAULTS.items()},
                        'aperture': dict(shape='rectangle', width_mm=4.0, height_mm=4.0, inner_mm=0.0),
                        'interaction': dict(kind='detector', medium_before='ambient', medium_after='ambient'),
                    },
                )],
                tracing=dict(CATALOG['trace_defaults']),
                analysis=dict(detector_id='DET'),
                metadata={},
            ))

        tr_a = execute('trace', make_beam(0.0, 0.0), {'detail': 'hits', 'spatial_coherence': 'independent'})
        tr_same = execute('trace', make_beam(0.0, 0.0), {'detail': 'hits', 'spatial_coherence': 'independent'})
        tr_shift = execute('trace', make_beam(10.0, 10.0), {'detail': 'hits', 'spatial_coherence': 'independent'})
        tr_rot90 = execute('trace', make_beam(0.0, 0.0, det_rot=(0.0, 0.0, 90.0)), {'detail': 'hits', 'spatial_coherence': 'independent'})
        tr_axial = execute('trace', make_beam(0.0, 0.0, det_z=55.0), {'detail': 'hits', 'spatial_coherence': 'independent'})
        tr_tilt = execute('trace', make_beam(0.0, 0.0, det_rot=(0.0, 5.0, 0.0)), {'detail': 'hits', 'spatial_coherence': 'independent'})

        sup_same = combine_sequential_wavefronts([tr_a, tr_same], grid_size=24)
        self.assertTrue(sup_same['detector_frame_verified'])
        self.assertEqual(sup_same['per_mode'][0]['valid_pixels'], 576)

        # Two 2 mm beams laterally separated by 10 mm on shifted detectors with identical local u in [-1, 1] -> ZERO overlap!
        sup_shift = combine_sequential_wavefronts([tr_a, tr_shift], grid_size=24)
        self.assertTrue(sup_shift['detector_frame_verified'])
        self.assertEqual(sup_shift['per_mode'][0]['valid_pixels'], 0)
        self.assertAlmostEqual(sup_shift['per_config_frame_checks'][1]['lateral_origin_shift_mm'], 10.0, places=6)

        # Also works when model metadata is stripped and only 3D hit position_mm is provided
        tr_a_bare = {'selected_detector_id': 'DET', 'hits': copy.deepcopy(tr_a['hits'])}
        tr_shift_bare = {'selected_detector_id': 'DET', 'hits': copy.deepcopy(tr_shift['hits'])}
        sup_bare = combine_sequential_wavefronts([tr_a_bare, tr_shift_bare], grid_size=24)
        self.assertTrue(sup_bare['detector_frame_verified'])
        self.assertEqual(sup_bare['per_mode'][0]['valid_pixels'], 0)

        # Coplanar in-plane rotated detector aligns cleanly onto reference frame
        sup_rot = combine_sequential_wavefronts([tr_a, tr_rot90], grid_size=24)
        self.assertEqual(sup_rot['per_mode'][0]['valid_pixels'], 576)
        self.assertAlmostEqual(float(sup_rot['per_mode'][0]['intensity'].max()), 4.0, places=6)

        # Non-coplanar detectors (axial offset or tilted plane normal) must fail fast
        with self.assertRaises(ValueError):
            combine_sequential_wavefronts([tr_a, tr_axial], grid_size=24)
        with self.assertRaises(ValueError):
            combine_sequential_wavefronts([tr_a, tr_tilt], grid_size=24)

        # Mixing 3D-posed doc with local-only doc must fail fast
        tr_local_only = {
            'selected_detector_id': 'DET',
            'hits': [{k: v for k, v in h.items() if k != 'position_mm'} for h in tr_same['hits']],
        }
        with self.assertRaises(ValueError):
            combine_sequential_wavefronts([tr_a, tr_local_only], grid_size=24)

    def test_zmx_to_nonseq_preserves_thin_plate_and_explicit_small_aperture(self):
        """merge_zmx_configs_to_nonseq preserves 0.040 mm thin plates and explicit 0.800 mm apertures."""
        from ope_optics.optical_model import physical_scene

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1) 0.040 mm thin glass plate must retain BOTH Entrance and Exit interfaces
            p_thin = _write_zmx_utf16(d / 'plate_0.04_6.zmx', [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ', 'UNIT MM X W X CM MR CPMM LU', 'ENPD 1',
                'FTYP 0 0 1 1 0 0 0 1', 'PWAV 1', 'WAVM 1 0.63293 1',
                'XFLN 0', 'YFLN 0', 'FWGN 1', 'GLRS 1 0',
                'SURF 0', '  COMM Object', '  TYPE STANDARD', '  CURV 0', '  DISZ INFINITY', '  DIAM 0 1 0 0 1 ""',
                'SURF 1', '  COMM Stop', '  TYPE STANDARD', '  CURV 0', '  DISZ 10', '  DIAM 1 1 0 0 1 ""', '  CLAP 0 1 0 0', '  STOP',
                'SURF 2', '  COMM Entrance', '  TYPE STANDARD', '  CURV 0', '  DISZ 0.04', '  DIAM 6 1 0 0 1 ""', '  CLAP 0 6 0 0', '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
                'SURF 3', '  COMM Exit', '  TYPE STANDARD', '  CURV 0', '  DISZ 12', '  DIAM 6 1 0 0 1 ""', '  CLAP 0 6 0 0',
                'SURF 4', '  COMM Screen', '  TYPE STANDARD', '  CURV 0', '  DISZ 0', '  DIAM 10 1 0 0 1 ""', '  CLAP 0 10 0 0',
            ])
            m_thin = merge_zmx_configs_to_nonseq(p_thin, engine='text')
            ifaces_thin = [e for e in m_thin['elements'] if e['type'] == 'interface']
            self.assertEqual([e['id'] for e in ifaces_thin], ['Entrance', 'Exit'])
            self.assertAlmostEqual(ifaces_thin[1]['position_mm'][2] - ifaces_thin[0]['position_mm'][2], 0.04, places=9)
            self.assertFalse(m_thin['metadata']['merge_diagnostics'].get('deduplicated_return_surfaces'))
            sc_thin = physical_scene(m_thin)
            self.assertGreaterEqual(len(sc_thin['components']), 2)

            # 2) Explicit CLAP 0 0.4 (0.800 mm diameter) must NOT be enlarged
            p_small = _write_zmx_utf16(d / 'plate_2_0.4.zmx', [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ', 'UNIT MM X W X CM MR CPMM LU', 'ENPD 1',
                'FTYP 0 0 1 1 0 0 0 1', 'PWAV 1', 'WAVM 1 0.63293 1',
                'XFLN 0', 'YFLN 0', 'FWGN 1', 'GLRS 1 0',
                'SURF 0', '  COMM Object', '  TYPE STANDARD', '  CURV 0', '  DISZ INFINITY', '  DIAM 0 1 0 0 1 ""',
                'SURF 1', '  COMM Stop', '  TYPE STANDARD', '  CURV 0', '  DISZ 10', '  DIAM 1 1 0 0 1 ""', '  CLAP 0 1 0 0', '  STOP',
                'SURF 2', '  COMM Entrance', '  TYPE STANDARD', '  CURV 0', '  DISZ 2', '  DIAM 0.4 1 0 0 1 ""', '  CLAP 0 0.4 0 0', '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
                'SURF 3', '  COMM Exit', '  TYPE STANDARD', '  CURV 0', '  DISZ 12', '  DIAM 0.4 1 0 0 1 ""', '  CLAP 0 0.4 0 0',
                'SURF 4', '  COMM Screen', '  TYPE STANDARD', '  CURV 0', '  DISZ 0', '  DIAM 10 1 0 0 1 ""', '  CLAP 0 10 0 0',
            ])
            m_small = merge_zmx_configs_to_nonseq(p_small, engine='text')
            for e in m_small['elements']:
                if e['type'] == 'interface':
                    self.assertAlmostEqual(e['parameters']['aperture']['width_mm'], 0.8, places=9)
                    self.assertAlmostEqual(e['parameters']['aperture']['height_mm'], 0.8, places=9)
            self.assertNotIn('healed_inactive_apertures', m_small['metadata']['merge_diagnostics'])

            # 3) Explicit positive sub-mm DIAM 0.4 without CLAP is also preserved, while true DIAM 0 heals
            p_diam0 = _write_zmx_utf16(d / 'plate_diam_submm_and_zero.zmx', [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ', 'UNIT MM X W X CM MR CPMM LU', 'ENPD 1',
                'FTYP 0 0 1 1 0 0 0 1', 'PWAV 1', 'WAVM 1 0.63293 1',
                'XFLN 0', 'YFLN 0', 'FWGN 1', 'GLRS 1 0',
                'SURF 0', '  COMM Object', '  TYPE STANDARD', '  CURV 0', '  DISZ INFINITY', '  DIAM 0 1 0 0 1 ""',
                'SURF 1', '  COMM Stop', '  TYPE STANDARD', '  CURV 0', '  DISZ 10', '  DIAM 1 1 0 0 1 ""', '  STOP',
                'SURF 2', '  COMM SmallSD', '  TYPE STANDARD', '  CURV 0', '  DISZ 2', '  DIAM 0.4 1 0 0 1 ""', '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
                'SURF 3', '  COMM ZeroSD', '  TYPE STANDARD', '  CURV 0', '  DISZ 12', '  DIAM 0 0 0 0 1 ""',
                'SURF 4', '  COMM Screen', '  TYPE STANDARD', '  CURV 0', '  DISZ 0', '  DIAM 10 1 0 0 1 ""',
            ])
            m_d0 = merge_zmx_configs_to_nonseq(p_diam0, engine='text')
            by_id = {e['id']: e for e in m_d0['elements'] if e['type'] == 'interface'}
            self.assertAlmostEqual(by_id['SmallSD']['parameters']['aperture']['width_mm'], 0.8, places=9)
            healed = m_d0['metadata']['merge_diagnostics'].get('healed_inactive_apertures') or []
            self.assertEqual([h['id'] for h in healed], ['ZeroSD'])
            self.assertEqual(healed[0]['reason'], 'missing_source_diam_zero')

    def test_return_glass_diagnosis_traces_real_rays_and_finite_aperture(self):
        """Return-pass glass diagnosis traces real reflected rays against finite apertures (no blind 50 mm box)."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            def write_offset_zmx(fname, win_r):
                return _write_zmx_utf16(d / fname, [
                    'VERS 250606 315 20120530 20120530',
                    'MODE SEQ', 'UNIT MM X W X CM MR CPMM LU', 'ENPD 1',
                    'FTYP 0 0 1 1 0 0 0 1', 'PWAV 1', 'WAVM 1 0.63293 1',
                    'XFLN 0', 'YFLN 0', 'FWGN 1', 'GLRS 1 0',
                    'SURF 0', '  COMM Object', '  TYPE STANDARD', '  CURV 0', '  DISZ INFINITY', '  DIAM 0 1 0 0 1 ""',
                    'SURF 1', '  COMM Stop', '  TYPE STANDARD', '  CURV 0', '  DISZ 10', '  DIAM 1 1 0 0 1 ""', '  CLAP 0 1 0 0', '  STOP',
                    'SURF 2', '  COMM WindowA', '  TYPE STANDARD', '  CURV 0', '  DISZ 2', f'  DIAM {win_r} 1 0 0 1 ""', f'  CLAP 0 {win_r} 0 0', '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
                    'SURF 3', '  COMM WindowB', '  TYPE STANDARD', '  CURV 0', '  DISZ 88', f'  DIAM {win_r} 1 0 0 1 ""', f'  CLAP 0 {win_r} 0 0',
                    'SURF 4', '  COMM SetTilt', '  TYPE COORDBRK', '  CURV 0', '  DISZ 0', '  DIAM 0 1 0 0 1 ""', '  PARM 3 10',
                    'SURF 5', '  COMM Mirror', '  TYPE STANDARD', '  CURV 0', '  DISZ 0', '  DIAM 10 1 0 0 1 ""', '  CLAP 0 10 0 0', '  GLAS MIRROR',
                    'SURF 6', '  COMM RestoreFrame', '  TYPE COORDBRK', '  CURV 0', '  DISZ -100', '  DIAM 0 1 0 0 1 ""', '  PARM 3 -10',
                    'SURF 7', '  COMM Screen', '  TYPE STANDARD', '  CURV 0', '  DISZ 0', '  DIAM 50 1 0 0 1 ""', '  CLAP 0 50 0 0',
                ])

            # Radius 5 mm window: 10 deg tilted mirror routes return rays ~31.5-32.6 mm off-axis -> 0 false positives!
            p_clear = write_offset_zmx('offset_return_clear.zmx', 5)
            insp_clear = inspect_zmx_summary(p_clear, engine='text')
            merge_clear = merge_zmx_configs_to_nonseq(p_clear, engine='text')
            self.assertEqual(insp_clear['cross_config_contradictions'], [])
            self.assertEqual(merge_clear['metadata']['merge_diagnostics']['contradictions'], [])

            # Radius 40 mm window: returning rays hit at ~31.5-32.6 mm <= 40 mm -> accurately detected with hit_details
            p_hit = write_offset_zmx('offset_return_hit.zmx', 40)
            insp_hit = inspect_zmx_summary(p_hit, engine='text')
            self.assertEqual(len(insp_hit['cross_config_contradictions']), 1)
            diag = insp_hit['cross_config_contradictions'][0]
            self.assertEqual(diag['code'], 'sequential_missing_return_glass_pass')
            self.assertEqual(diag['severity'], 'info')
            self.assertEqual(diag['skipped_interfaces'], ['WindowA', 'WindowB'])
            wb_detail = next(h for h in diag['hit_details'] if h['id'] == 'WindowB')
            self.assertAlmostEqual(wb_detail['min_radius_mm'], 31.497, delta=0.05)

    def test_compact_npz_replay_preserves_exact_partially_illuminated_edge_pixels(self):
        """Compact >262,144-pixel coherent NPZ replay matches live 3x3 Gauss quadrature on partial edge pixels."""
        import io
        from ope_optics.conventions import UNITS
        from ope_optics.interferometry import export_interference_npz, load_interference_npz, remix_routes
        from ope_optics.optical_model import normalize
        from ope_optics.scene import CATALOG, DEFAULTS

        model = normalize(dict(
            schema='ope-optical-model-v1',
            id='archive_probe_512x513',
            name='archive_probe_512x513',
            units=dict(UNITS),
            mode='nonsequential',
            environment=dict(medium_id='ambient'),
            media=dict(ambient=dict(name='Air', model='constant', index=1.0)),
            illumination={
                **dict(CATALOG['source_defaults']),
                'kind': 'finite',
                'shape': 'rectangle',
                'position': [0.0, 0.0, 0.0],
                'rotation': [0.0, 0.0, 0.0],
                'width_mm': 2.0052083333333335,
                'height_mm': 2.0,
                'samples_x': 9,
                'samples_y': 9,
                'lambda_nm': 632.93,
                'wavelengths_nm': [632.93],
                'wavelength_weights': [1.0],
            },
            elements=[dict(
                id='DET',
                name='DET',
                type='detector',
                enabled=True,
                position_mm=[0.0, 0.0, 20.0],
                rotation_deg=[0.0, 0.0, 0.0],
                parameters={**dict(DEFAULTS['detector']), 'shape': 'rectangle', 'width_mm': 4.0, 'height_mm': 2.0, 'pixels_x': 512, 'pixels_y': 513},
            )],
            tracing=dict(CATALOG['trace_defaults']),
            analysis=dict(detector_id='DET'),
            metadata={},
        ))
        npz_bytes = export_interference_npz(model)
        arch = load_interference_npz(io.BytesIO(npz_bytes))
        remixed = remix_routes(arch)
        self.assertEqual(arch['metadata']['quadrature_mode'], 'gradient_gauss_3x3_edge_exact')
        self.assertEqual(len(arch['edge_pixel_yx']), 1026)
        live_total = float(arch['pixel_power'].sum())
        replay_total = float(remixed['pixel_power'].sum())
        self.assertLess(abs(replay_total - live_total) / live_total, 1e-13)
        self.assertLess(float(np.max(np.abs(remixed['pixel_power'] - arch['pixel_power']))), 1e-13)

    def test_mcp_schema_preflight_parity_and_stdio_framing(self):
        """Strict MCP preflight catches typos/bool-strings/missing-args/wrong-file-types and supports exchange export, patch ops, and Content-Type-first framing."""
        import io
        from ope_optics.interchange import from_ope
        from ope_optics.mcp_server import serve_stdio
        from ope_optics.zmx_writer import build_zmx_text

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pol = WorkspacePolicy(read_roots=(d,), write_roots=(d,), enforced=True)
            m = examples('singlet', fmt='model')
            m_path = d / 'bench.ope.json'
            m_path.write_text(json.dumps(m), encoding='utf-8')

            ex_bad = from_ope(m)
            ex_bad['rows'][2]['coating'] = 'I.6'
            ex_bad_path = d / 'ex_bad.json'
            ex_bad_path.write_text(json.dumps(ex_bad), encoding='utf-8')

            # 1) Unknown arg typo rejected with did_you_mean and zero side effects
            out_typo = d / 'typo.zmx'
            r_typo = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                'params': {'name': 'ope_convert_zmx', 'arguments': {
                    'direction': 'ope_to_zmx', 'input_path': str(ex_bad_path),
                    'out_path': str(out_typo), 'strict_coatings': True,
                }},
            }, policy=pol)['result']
            self.assertTrue(r_typo['isError'])
            self.assertEqual(r_typo['structuredContent']['code'], 'MCP_INVALID_ARGUMENTS')
            self.assertIn('strict', r_typo['structuredContent']['did_you_mean']['strict_coatings'])
            self.assertFalse(out_typo.exists())

            # 2) String "false" for boolean, bool for integer, missing required, non-object arguments
            r_bool = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                'params': {'name': 'ope_create_from_template', 'arguments': {
                    'template_id': 'singlet', 'out_path': str(m_path), 'force': 'false',
                }},
            }, policy=pol)['result']
            self.assertTrue(r_bool['isError'])
            self.assertEqual(r_bool['structuredContent']['code'], 'MCP_INVALID_ARGUMENTS')

            r_int = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                'params': {'name': 'ope_audit_geometry', 'arguments': {'input_path': str(m_path), 'config': True}},
            }, policy=pol)['result']
            self.assertTrue(r_int['isError'])
            self.assertEqual(r_int['structuredContent']['code'], 'MCP_INVALID_ARGUMENTS')

            r_miss = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call',
                'params': {'name': 'ope_create_from_template', 'arguments': {'out_path': str(d / 'x.ope.json')}},
            }, policy=pol)['result']
            self.assertTrue(r_miss['isError'])
            self.assertEqual(r_miss['structuredContent']['code'], 'MCP_MISSING_ARGUMENT')

            r_list = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 5, 'method': 'tools/call',
                'params': {'name': 'ope_capabilities', 'arguments': []},
            }, policy=pol)['result']
            self.assertTrue(r_list['isError'])
            self.assertEqual(r_list['structuredContent']['code'], 'MCP_INVALID_ARGUMENTS')

            # 3) Direct ope-lens-exchange-v1 strict export via MCP leaves no file and no empty parent directory
            nested = d / 'no_empty_dir'
            r_ex = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 6, 'method': 'tools/call',
                'params': {'name': 'ope_convert_zmx', 'arguments': {
                    'direction': 'ope_to_zmx', 'input_path': str(ex_bad_path),
                    'out_path': str(nested / 'out.zmx'), 'strict': True, 'engine': 'text',
                }},
            }, policy=pol)['result']
            self.assertTrue(r_ex['isError'])
            self.assertEqual(r_ex['structuredContent']['code'], 'COATING_TRANSFER_LOSS')
            self.assertFalse(nested.exists())

            # 4) Wrong file type to zmx_to_ope / ope_to_zmx gives actionable error (never raw KeyError/UTF-8 crash)
            z_loss = d / 'lossy.zmx'
            m_loss = examples('singlet', fmt='model')
            m_loss['elements'][1]['parameters']['interaction']['coating'] = {
                'type': 'scalar', 'reflectance': 0.2, 'transmittance': 0.5, 'reflection_phase_rad': 0.4,
            }
            build_zmx_text(from_ope(m_loss), z_loss, strict=False)

            r_w1 = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 7, 'method': 'tools/call',
                'params': {'name': 'ope_convert_zmx', 'arguments': {
                    'direction': 'zmx_to_ope', 'input_path': str(m_path), 'out_path': str(d / 'w1.ope.json'),
                }},
            }, policy=pol)['result']
            self.assertTrue(r_w1['isError'])
            self.assertIn('.zmx', r_w1['structuredContent']['message'])

            r_w2 = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 8, 'method': 'tools/call',
                'params': {'name': 'ope_convert_zmx', 'arguments': {
                    'direction': 'ope_to_zmx', 'input_path': str(z_loss), 'out_path': str(d / 'w2.zmx'),
                }},
            }, policy=pol)['result']
            self.assertTrue(r_w2['isError'])
            self.assertIn('zmx_to_ope', r_w2['structuredContent']['message'])

            # 5) ope_inspect_system forwards engine + apply_zmx_coatings=False + tolerates optional None fields
            r_ins = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 9, 'method': 'tools/call',
                'params': {'name': 'ope_inspect_system', 'arguments': {
                    'input_path': str(z_loss), 'out_dir': str(d / 'ins_nc'),
                    'engine': 'text', 'apply_zmx_coatings': False,
                    'render_plots': False, 'run_performance': False,
                    'config': None, 'agf_dir': None,
                }},
            }, policy=pol)['result']
            self.assertFalse(r_ins['isError'], r_ins)
            self.assertEqual(r_ins['structuredContent']['verification_tiers']['exchange_coatings']['status'], 'lossy')
            self.assertEqual(r_ins['structuredContent']['quality']['score'], 85)

            # 6) ope_patch_model operations (add) + removals (remove)
            p_add = d / 'p_add.ope.json'
            p_rem = d / 'p_rem.ope.json'
            r_add = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 10, 'method': 'tools/call',
                'params': {'name': 'ope_patch_model', 'arguments': {
                    'input_path': str(m_path), 'out_path': str(p_add),
                    'operations': [{'op': 'add', 'path': '/elements/@L1_front/parameters/interaction/coating', 'value': {'type': 'ideal_ar'}}],
                }},
            }, policy=pol)['result']
            self.assertFalse(r_add['isError'], r_add)
            r_rem = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 11, 'method': 'tools/call',
                'params': {'name': 'ope_patch_model', 'arguments': {
                    'input_path': str(p_add), 'out_path': str(p_rem),
                    'removals': ['/elements/@L1_front/parameters/interaction/coating'],
                }},
            }, policy=pol)['result']
            self.assertFalse(r_rem['isError'], r_rem)
            l1 = next(e for e in json.loads(p_rem.read_text(encoding='utf-8'))['elements'] if e['id'] == 'L1_front')
            self.assertNotIn('coating', l1['parameters']['interaction'])

            # 7) serve_stdio handles Content-Type before Content-Length
            req = json.dumps({'jsonrpc': '2.0', 'id': 42, 'method': 'ping'}).encode('utf-8')
            stream_in = io.BytesIO(
                b'Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n'
                + f'Content-Length: {len(req)}\r\n\r\n'.encode('ascii')
                + req
            )
            stream_out = io.BytesIO()
            serve_stdio(stdin=stream_in, stdout=stream_out, policy=pol)
            raw_out = stream_out.getvalue()
            self.assertTrue(raw_out.startswith(b'Content-Length:'))
            self.assertIn(b'"id": 42', raw_out)
            self.assertIn(b'"result": {}', raw_out)


if __name__ == '__main__':
    unittest.main()
