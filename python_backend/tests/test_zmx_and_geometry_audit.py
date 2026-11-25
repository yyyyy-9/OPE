"""Regression tests for deterministic .zmx conversion (MCE, PPAR, SCBD, FLOA, fail-fast) and 3D geometry/sequence sanity auditing."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ope_optics.agent_tools import audit_optical_geometry, inspect_system, load_model_or_zmx
from ope_optics.api import examples
from ope_optics.api_cli import main as cli_main
from ope_optics.exchange_cli import main as exchange_main
from ope_optics.mcp_server import WorkspacePolicy, handle_rpc_message
from ope_optics.zemax_file import extract_zmx_text


ROOT = Path(__file__).resolve().parents[2]


def _write_zmx_utf16(path: Path, lines: list[str]) -> Path:
    path.write_bytes(('\ufeff' + '\r\n'.join(lines) + '\r\n').encode('utf-16-le'))
    return path


class ZmxAndGeometryAuditTests(unittest.TestCase):
    def test_zmx_mce_ppar_scbd_floa_and_strict_fail_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Build a 2-configuration folded interferometer .zmx where Config 2 is active (MNUM 2 2):
            # - FLOA (FloatByStopSize) resolved from STOP DIAM=50
            # - Fold mirror 1 (S3: Tilt X = 26, S4: MIRROR, S5: PPAR 3 3 1.0 0.0 0, DISZ -500)
            # - Fold mirror 2 controlled by MCE PRAM (Cfg 1: Tilt X = 0, Cfg 2: Tilt X = 19) + PPAR 3 6 1.0 0.0 0 on S8!
            # - Dormant mirror S9 ignored in Cfg 2 via IGNR, active in Cfg 1
            # - Glass pickup GLAS ___BLANK 2 1 (picks up air from S1, NOT n=1.5 model glass!)
            # - Duplicate comments ('Dummy') and CJK/space comments ('折叠镜 S7')
            zmx_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'NAME Folded_MCE_Config2_Test',
                'UNIT MM X W X CM MR CPMM LU',
                'FLOA',
                'FTYP 0 0 1 1 0 0 1 2',
                'XFLN 0',
                'YFLN 0',
                'FWGN 1',
                'WAVM 1 0.6328 1',
                'PWAV 1',
                'GLRS 1 0',
                'SURF 0',
                '  COMM S0',
                '  TYPE STANDARD',
                '  DISZ INFINITY',
                '  DIAM 0 0 0 0 1 ""',
                'SURF 1',
                '  COMM STOP_IN',
                '  STOP',
                '  TYPE STANDARD',
                '  DISZ 100',
                '  DIAM 50 1 0 0 1 ""',
                'SURF 2',
                '  COMM Dummy',
                '  TYPE STANDARD',
                '  DISZ 100',
                '  GLAS ___BLANK 2 1 1.5 40 0 0 0 0 0 0',
                '  DIAM 50 1 0 0 1 ""',
                'SURF 3',
                '  COMM CB_M1_IN',
                '  TYPE COORDBRK',
                '  PARM 1 0',
                '  PARM 2 0',
                '  PARM 3 26',
                '  PARM 6 0',
                '  DISZ 0',
                'SURF 4',
                '  COMM M1',
                '  TYPE STANDARD',
                '  DISZ 0',
                '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0',
                '  DIAM 75 1 0 0 1 ""',
                '  FLAP 0 75 0',
                'SURF 5',
                '  COMM CB_M1_OUT',
                '  TYPE COORDBRK',
                '  PARM 3 26',
                '  PPAR 3 3 1.0 0.0 0',
                '  PARM 6 0',
                '  DISZ -500',
                'SURF 6',
                '  COMM CB_M2_IN',
                '  TYPE COORDBRK',
                '  PARM 3 0',
                '  PARM 6 0',
                '  DISZ 0',
                'SURF 7',
                '  COMM 折叠镜 S7',
                '  TYPE STANDARD',
                '  DISZ 0',
                '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0',
                '  DIAM 120 1 0 0 1 ""',
                '  FLAP 0 120 0',
                'SURF 8',
                '  COMM CB_M2_OUT',
                '  TYPE COORDBRK',
                '  PARM 3 0',
                '  PPAR 3 6 1.0 0.0 0',
                '  PARM 6 0',
                '  DISZ 300',
                'SURF 9',
                '  COMM DORMANT_S9',
                '  TYPE STANDARD',
                '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0',
                '  DISZ 50',
                '  DIAM 100 1 0 0 1 ""',
                'SURF 10',
                '  COMM Dummy',
                '  TYPE STANDARD',
                '  DISZ 10',
                '  GLAS H-K9L 0 0 1.5 40 0 0 0 0 0 0',
                '  DIAM 120 1 0 0 1 ""',
                '  FLAP 0 120 0',
                'SURF 11',
                '  COMM PLATE_BACK',
                '  TYPE STANDARD',
                '  DISZ 200',
                '  DIAM 120 1 0 0 1 ""',
                '  FLAP 0 120 0',
                'SURF 12',
                '  COMM DET_IMG',
                '  TYPE STANDARD',
                '  DISZ 0',
                '  DIAM 120 1 0 0 1 ""',
                'MNUM 2 2',
                'PRAM   6   1 0.000000000000E+00 0 3 0 1 1 1.0 0.0 0 "" 0',
                'PRAM   6   2 1.900000000000E+01 0 3 0 1 1 1.0 0.0 0 "" 0',
                'THIC   8   1 1.000000000000E+02 0 0 0 1 1 1.0 0.0 0 "" 0',
                'THIC   8   2 4.000000000000E+02 0 0 0 1 1 1.0 0.0 0 "" 0',
                'IGNR   9   1 0.000000000000E+00 0 0 0 1 1 1.0 0.0 0 "" 0',
                'IGNR   9   2 1.000000000000E+00 0 0 0 1 1 1.0 0.0 0 "" 0',
                'MOFF   0   1 "" 0 0 0 1 1 0 0.0 "" 0',
            ]
            zmx_p = _write_zmx_utf16(td / 'folded_mce.zmx', zmx_lines)

            # Default config=None must honor MNUM active configuration (2)!
            model = load_model_or_zmx(zmx_p, engine='text')
            aud = model['metadata']['geometry_audit']
            self.assertEqual(aud['status'], 'passed', msg=f"Unexpected audit findings: {aud['findings']}")
            self.assertTrue(aud['chief_ray_reached_detector'])

            # S7 folded mirror must be at 200 + (-500)*[0, -sin(52), cos(52)] -> Y=+394.005, Z=200-307.831=-107.831, Rx=71 deg
            el_by_name = {e['name']: e for e in model['elements']}
            self.assertIn('折叠镜 S7', el_by_name)
            s7 = el_by_name['折叠镜 S7']
            self.assertAlmostEqual(s7['rotation_deg'][0], 71.0, places=9)
            self.assertAlmostEqual(s7['position_mm'][1], 500.0 * math.sin(math.radians(52.0)), places=6)
            self.assertAlmostEqual(s7['position_mm'][2], 200.0 - 500.0 * math.cos(math.radians(52.0)), places=6)

            # Downstream plate & detector must have Rx = 26+26+19+19 = 90 deg (horizontal, NOT stuck at 71 deg!)
            det = next(e for e in model['elements'] if e['id'] == 'DET_IMG')
            self.assertAlmostEqual(det['rotation_deg'][0], 90.0, places=9)
            # Distance from S7 along -Y is 400 + 10 + 200 = 610 mm (DORMANT_S9 ignored in Config 2!)
            self.assertAlmostEqual(det['position_mm'][1], s7['position_mm'][1] - 610.0, places=6)

            # Inline SCBD 1 + SCBD 2 + SCBD 3 (Coordinate Return XYZ) verification
            scbd_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 20',
                'FTYP 0 0 1 1 0 0 1 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.532 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  COMM S1', '  STOP', '  TYPE STANDARD', '  DISZ 50', '  DIAM 12 1 0 0 1 ""',
                'SURF 2',
                '  COMM FOLD_SCBD',
                '  TYPE STANDARD',
                '  SCBD 1 0 0 0 0 45 0 0',
                '  SCBD 2 0 1 0 0 45 0 0',
                '  DISZ -40',
                '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0',
                '  DIAM 20 1 0 0 1 ""',
                'SURF 3', '  COMM IMG', '  TYPE STANDARD', '  DISZ 0', '  DIAM 20 1 0 0 1 ""',
            ]
            scbd_p = _write_zmx_utf16(td / 'fold_scbd.zmx', scbd_lines)
            m_scbd = load_model_or_zmx(scbd_p, engine='text')
            self.assertEqual(m_scbd['metadata']['geometry_audit']['status'], 'passed')
            img_el = m_scbd['elements'][-1]
            np.testing.assert_allclose(img_el['position_mm'], [0.0, 40.0, 50.0], atol=1e-11)
            np.testing.assert_allclose(img_el['rotation_deg'], [90.0, 0.0, 0.0], atol=1e-11)

            # Strict Fail-Fast on unsupported MCE operand when MNUM > 1 (e.g. NPRO non-sequential property)
            bad_mce = list(zmx_lines) + ['NPRO   2   2 1.0 0 1 0 1 1 1.0 0.0 0 "" 0']
            bad_mce_p = _write_zmx_utf16(td / 'bad_mce.zmx', bad_mce)
            with self.assertRaisesRegex(ValueError, "Unsupported Zemax Multi-Configuration operand 'NPRO'"):
                extract_zmx_text(bad_mce_p)

            # Strict Fail-Fast on unsupported WFNO aperture
            bad_ap = [ln.replace('ENPD 20', 'WFNO 4.0') for ln in scbd_lines]
            bad_ap_p = _write_zmx_utf16(td / 'bad_ap.zmx', bad_ap)
            with self.assertRaisesRegex(ValueError, 'Zemax system aperture WFNO'):
                extract_zmx_text(bad_ap_p)

    def test_geometry_audit_catches_off_vertex_mirror_and_disordered_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Start from valid folded sequential model
            zmx_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 80',
                'FTYP 0 0 1 1 0 0 1 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.6328 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  COMM S1', '  STOP', '  TYPE STANDARD', '  DISZ 260', '  DIAM 50 1 0 0 1 ""',
                'SURF 2', '  TYPE COORDBRK', '  PARM 3 26', '  DISZ 0',
                'SURF 3', '  COMM S8_MIR', '  TYPE STANDARD', '  DISZ 0', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 75 1 0 0 1 ""',
                'SURF 4', '  TYPE COORDBRK', '  PARM 3 26', '  DISZ -1300',
                'SURF 5', '  TYPE COORDBRK', '  PARM 3 19', '  DISZ 0',
                'SURF 6', '  COMM S11_MIR', '  TYPE STANDARD', '  DISZ 0', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 159 1 0 0 1 ""',
                'SURF 7', '  TYPE COORDBRK', '  PARM 3 19', '  DISZ 400',
                'SURF 8', '  COMM S13_FRONT', '  TYPE STANDARD', '  DISZ 50', '  GLAS H-K9L 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 230 1 0 0 1 ""',
                'SURF 9', '  COMM S14_BACK', '  TYPE STANDARD', '  DISZ 300', '  DIAM 230 1 0 0 1 ""',
                'SURF 10', '  COMM S25_DET', '  TYPE STANDARD', '  DISZ 0', '  DIAM 230 1 0 0 1 ""',
            ]
            valid_zmx = _write_zmx_utf16(td / 'valid_folded.zmx', zmx_lines)
            valid_model = load_model_or_zmx(valid_zmx, engine='text')
            self.assertEqual(valid_model['metadata']['geometry_audit']['status'], 'passed')

            # Case A: Reproduce user's screenshot failure!
            # Shift unbounded S11_MIR by 540 mm along its own 71-deg plane (sequential ray STILL reflects at exact same 3D point!)
            broken_s11 = copy.deepcopy(valid_model)
            s11 = next(e for e in broken_s11['elements'] if e['id'] == 'S11_MIR')
            s11['parameters']['aperture']['shape'] = 'unbounded'
            ang = math.radians(19.0)
            s11['position_mm'] = [
                0.0,
                s11['position_mm'][1] - 540.0 * math.sin(ang),
                s11['position_mm'][2] - 540.0 * math.cos(ang),
            ]
            aud_a = audit_optical_geometry(broken_s11)
            self.assertEqual(aud_a['status'], 'failed')
            codes_a = [f['code'] for f in aud_a['findings']]
            self.assertIn('chief_ray_off_surface_aperture', codes_a)
            s11_finding = next(f for f in aud_a['findings'] if f['surface_id'] == 'S11_MIR')
            self.assertAlmostEqual(s11_finding['details']['offset_mm'], 540.0, delta=0.5)

            # Inspect must ALSO mark overall_status='fail' and checks.geometry_sanity.status='failed' even though detector received 100% hits!
            insp_a = inspect_system(broken_s11, coherence='independent', run_performance=False, render_plots=False)
            self.assertEqual(insp_a['checks']['detector_reception']['status'], 'passed')  # rays still reached detector via infinite plane!
            self.assertEqual(insp_a['checks']['geometry_sanity']['status'], 'failed')
            self.assertEqual(insp_a['quality']['overall_status'], 'fail')
            self.assertIn('chief_ray_off_surface_aperture', insp_a['markdown_report'])

            # Case B: Out-of-order sequential surfaces (swap S13_FRONT and S14_BACK positions without virtual_propagation)
            broken_order = copy.deepcopy(valid_model)
            s13 = next(e for e in broken_order['elements'] if e['id'] == 'S13_FRONT')
            s14 = next(e for e in broken_order['elements'] if e['id'] == 'S14_BACK')
            s13['position_mm'], s14['position_mm'] = list(s14['position_mm']), list(s13['position_mm'])
            aud_b = audit_optical_geometry(broken_order)
            self.assertEqual(aud_b['status'], 'failed')
            self.assertIn('unexpected_backward_propagation', [f['code'] for f in aud_b['findings']])

            # Case C: Wrong thickness sign placing mirror behind the outgoing ray (virtual_mirror_hit)
            broken_mir = copy.deepcopy(valid_model)
            s8 = next(e for e in broken_mir['elements'] if e['id'] == 'S8_MIR')
            s8['position_mm'] = [0.0, 0.0, -500.0]  # behind source at z=-260!
            aud_c = audit_optical_geometry(broken_mir)
            self.assertEqual(aud_c['status'], 'failed')
            self.assertIn('virtual_mirror_hit', [f['code'] for f in aud_c['findings']])

    def test_mcp_convert_zmx_roundtrip_and_cli_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp).resolve()
            policy = WorkspacePolicy.from_config([td])

            # Create sequential singlet, patch to add stop_id, export to .zmx via MCP, re-import via MCP, and inspect .zmx directly!
            seq_m = examples('singlet', fmt='model')
            p_ope = td / 'singlet.ope.json'
            p_zmx = td / 'singlet_out.zmx'
            p_reimp = td / 'singlet_reimp.ope.json'
            p_ope.write_text(json.dumps(seq_m, indent=2), encoding='utf-8')

            r_to_zmx = handle_rpc_message(
                {
                    'jsonrpc': '2.0', 'id': 10, 'method': 'tools/call',
                    'params': {
                        'name': 'ope_convert_zmx',
                        'arguments': {'direction': 'ope_to_zmx', 'input_path': str(p_ope), 'out_path': str(p_zmx), 'engine': 'text'},
                    },
                },
                policy=policy,
            )
            self.assertFalse(r_to_zmx['result']['isError'], msg=r_to_zmx)
            self.assertTrue(r_to_zmx['result']['structuredContent']['saved_model_reopen_checked'])
            self.assertTrue(p_zmx.exists())

            r_to_ope = handle_rpc_message(
                {
                    'jsonrpc': '2.0', 'id': 11, 'method': 'tools/call',
                    'params': {
                        'name': 'ope_convert_zmx',
                        'arguments': {'direction': 'zmx_to_ope', 'input_path': str(p_zmx), 'out_path': str(p_reimp), 'engine': 'text'},
                    },
                },
                policy=policy,
            )
            self.assertFalse(r_to_ope['result']['isError'], msg=r_to_ope)
            self.assertEqual(r_to_ope['result']['structuredContent']['geometry_audit']['status'], 'passed')

            # MCP ope_inspect_system directly on .zmx file!
            insp_dir = td / 'zmx_inspect'
            r_insp = handle_rpc_message(
                {
                    'jsonrpc': '2.0', 'id': 12, 'method': 'tools/call',
                    'params': {
                        'name': 'ope_inspect_system',
                        'arguments': {'input_path': str(p_zmx), 'out_dir': str(insp_dir), 'render_plots': False},
                    },
                },
                policy=policy,
            )
            self.assertFalse(r_insp['result']['isError'], msg=r_insp)
            sc = r_insp['result']['structuredContent']
            self.assertEqual(sc['checks']['geometry_sanity']['status'], 'passed')
            self.assertEqual(sc['quality']['overall_status'], 'pass')

            # CLI exchange zmx-to-ope + CLI audit --format markdown
            cli_ope = td / 'cli_reimp.ope.json'
            self.assertEqual(exchange_main(['zmx-to-ope', str(p_zmx), '--engine', 'text', '--out', str(cli_ope), '--force']), 0)
            aud_md = td / 'audit.md'
            self.assertEqual(cli_main(['audit', str(cli_ope), '--format', 'markdown', '--out', str(aud_md), '--force']), 0)
            self.assertIn('Chief-Ray Surface Alignment Trace', aud_md.read_text(encoding='utf-8'))

    def test_explicit_opticstudio_ppar_pzup_column_codes(self):
        """Regression for OpticStudio v25.2 explicit pickup col_code table (1=R, 2=T, 3=Conic, 4=SD, >=5=Par(code-5))."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Note: deliberately stale PARM 3 = 0.0 / DISZ = 0.0 on pickup targets so test proves PPAR/PZUP resolved them!
            zmx_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 50',
                'FTYP 0 0 1 1 0 0 1 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.6328 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  STOP', '  COMM S1_SRC', '  TYPE STANDARD',
                '  CURV 0.005 0 0 0 0 ""', '  CONI -0.5', '  DISZ 100', '  DIAM 25 1 0 0 1 ""',
                'SURF 2', '  COMM CB1_IN', '  TYPE COORDBRK',
                '  PARM 1 0', '  PARM 2 0', '  PARM 3 26', '  PARM 4 0', '  PARM 5 0', '  PARM 6 0', '  DISZ 0',
                'SURF 3', '  COMM M1', '  TYPE STANDARD', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DISZ 0', '  DIAM 60 1 0 0 1 ""',
                # Explicit OpticStudio col_code=8 -> Par 3 (8 - 5 = 3 -> 26.0 deg)
                'SURF 4', '  COMM CB1_OUT', '  TYPE COORDBRK',
                '  PARM 3 0', '  PPAR 3 2 1.0 0.0 8', '  PARM 6 0', '  DISZ -500',
                # Explicit col_code=8 -> -1*26 + 45 = 19.0 deg
                'SURF 5', '  COMM CB2_IN', '  TYPE COORDBRK',
                '  PARM 3 0', '  PPAR 3 2 -1.0 45.0 8', '  PARM 6 0', '  DISZ 0',
                'SURF 6', '  COMM M2', '  TYPE STANDARD', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DISZ 0', '  DIAM 80 1 0 0 1 ""',
                # Explicit col_code=8 from S5 -> 19.0 deg, AND PZUP col_code=2 (Thickness from S1 -> 100*5 = 500)
                'SURF 7', '  COMM CB2_OUT', '  TYPE COORDBRK',
                '  PARM 3 0', '  PPAR 3 5 1.0 0.0 8', '  PARM 6 0', '  DISZ 0', '  PZUP 1 5.0 0.0 2',
                # Standard surface picking up thickness from S1 SemiDiameter (col_code=4 -> 25*2 = 50)
                'SURF 8', '  COMM S8_MID', '  TYPE STANDARD', '  DISZ 0', '  PZUP 1 2.0 0.0 4', '  DIAM 80 1 0 0 1 ""',
                'SURF 9', '  COMM S9_IMG', '  TYPE STANDARD', '  DISZ 0', '  DIAM 80 1 0 0 1 ""',
            ]
            p = _write_zmx_utf16(td / 'explicit_pickups.zmx', zmx_lines)
            ex = extract_zmx_text(p)
            rows = {r['id']: r for r in ex['rows']}
            # After M1 (26+26=52 deg reflection) and M2 (19+19=38 deg reflection), total rotation is 52+38=90 deg about X!
            # So S8_MID and S9_IMG propagate straight along -Y with 50 mm separation along -Y!
            p8 = np.asarray(rows['S8_MID']['position_mm'], float)
            p9 = np.asarray(rows['S9_IMG']['position_mm'], float)
            delta = p9 - p8
            self.assertAlmostEqual(float(delta[0]), 0.0, places=9)
            self.assertAlmostEqual(float(delta[1]), -50.0, places=9)
            self.assertAlmostEqual(float(delta[2]), 0.0, places=9)
            # And full converted model passes geometry audit cleanly!
            m = load_model_or_zmx(p, engine='text')
            self.assertEqual(m['metadata']['geometry_audit']['status'], 'passed')

    def test_mfe_state_boundary_and_lossless_passthrough_guards(self):
        """Verify MCE/MFE parser state boundary hardening and raw MFE passthrough safety guards."""
        from ope_optics.exchange_model import from_model, to_model
        from ope_optics.zemax_file import build_zmx_text

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mfe_block = [
                'CONF 1 0 0 0 0 0 0 0 0 0',
                'RAID 2 1 0 0 0 1 0 1',
                'RAED 3 1 0 0 0 1 0 1',
                'WFNO 0 0 0 0 0 0 0 0',
                'OPDX 1 1 0 0 0 1 0 0',
                'BLNK',
            ]
            # 1. Coaxial ZMX with MFE (including CONF/RAID/RAED/WFNO/OPDX) before TOL/MNUM
            coax_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'NAME Coax_MFE_Test',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 20',
                'FTYP 0 0 1 1 0 0 0 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.6328 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  COMM OBJ', '  TYPE STANDARD', '  DISZ INFINITY', '  DIAM 0 0 0 0 1 ""',
                'SURF 1', '  COMM STOP_S1', '  STOP', '  TYPE STANDARD', '  DISZ 10', '  DIAM 12 1 0 0 1 ""',
                'SURF 2', '  COMM LENS_F', '  TYPE STANDARD', '  CURV 0.01 0 0 0 0 ""', '  DISZ 5',
                '  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 15 1 0 0 1 ""',
                'SURF 3', '  COMM LENS_B', '  TYPE STANDARD', '  CURV -0.01 0 0 0 0 ""', '  DISZ 90',
                '  DIAM 15 1 0 0 1 ""',
                'SURF 4', '  COMM IMG', '  TYPE STANDARD', '  DISZ 0', '  DIAM 15 1 0 0 1 ""',
                *mfe_block,
                'TOL TOFF   0   0 0.0000000000000000E+00 0.0000000000000000E+00   0 0 0 0 0',
                'MNUM 1 1',
                'MOFF   0   1 "" 0 0 0 1 1 0 0.0 "" 0',
            ]
            coax_p = _write_zmx_utf16(td / 'coax_mfe.zmx', coax_lines)
            ex = extract_zmx_text(coax_p)
            mfe = ex['metadata']['native_merit_function']
            self.assertEqual(mfe['lines'], mfe_block)
            self.assertEqual(mfe['source_surface_count'], 5)
            self.assertEqual(mfe['max_conf_referenced'], 1)

            # Full ZMX -> OPE model -> tweak curvature -> ZMX round-trip preserves MFE verbatim
            model = to_model(ex, launch_z_mm=-5.0, beam_diameter_mm=20.0)
            lens_f = next(e for e in model['elements'] if e['id'] == 'LENS_F')
            lens_f['parameters']['geometry']['radius_mm'] = 120.0
            ex_back = from_model(model, stop_id='STOP_S1')
            built_ok = build_zmx_text(ex_back, td / 'coax_mfe_rt.zmx')
            self.assertEqual(built_ok['merit_function_transfer']['status'], 'preserved')
            self.assertTrue(built_ok['merit_function_transfer']['preserved'])
            self.assertEqual(built_ok['exchange']['metadata']['native_merit_function']['lines'], mfe_block)

            # 2. Surface-numbering change guard: deleting a surface drops stale MFE explicitly
            ex_dropped = copy.deepcopy(ex_back)
            ex_dropped['rows'] = [ex_dropped['rows'][0], ex_dropped['rows'][1], ex_dropped['rows'][2], ex_dropped['rows'][4]]
            for new_i, r in enumerate(ex_dropped['rows']):
                r['number'] = new_i
            ex_dropped['rows'][2]['role'] = 'reference'
            ex_dropped['rows'][2]['radius_mm'] = '0'
            ex_dropped['rows'][2]['material'] = dict(model='constant', name='')
            ex_dropped['rows'][2]['indices_after'] = list(ex_dropped['rows'][1]['indices_after'])
            ex_dropped['rows'][3]['indices_after'] = list(ex_dropped['rows'][1]['indices_after'])
            built_drop = build_zmx_text(ex_dropped, td / 'coax_mfe_dropped.zmx')
            self.assertEqual(built_drop['merit_function_transfer']['status'], 'dropped_surface_numbering_changed')
            self.assertFalse(built_drop['merit_function_transfer']['preserved'])
            self.assertNotIn('native_merit_function', built_drop['exchange']['metadata'])

            # 2b. 3D folded CoordinateBreak ZMX -> OPE -> ZMX round-trip preserves MFE verbatim
            folded_mfe = [
                'CONF 1 0 0 0 0 0 0 0 0 0',
                'RAID 3 1 0 0 0 0 0 1',
                'RAED 3 1 0 0 0 0 0 0',
                'RAID 5 1 0 0 0 0 0 1',
            ]
            folded_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'NAME Folded_3D_MFE',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 20',
                'FTYP 0 0 1 1 0 0 1 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.6328 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  COMM OBJ', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  COMM STOP_S1', '  STOP', '  TYPE STANDARD', '  DISZ 50', '  DIAM 12 1 0 0 1 ""',
                'SURF 2', '  COMM CB_IN', '  TYPE COORDBRK', '  PARM 3 45', '  PARM 6 0', '  DISZ 0',
                'SURF 3', '  COMM FOLD_M', '  TYPE STANDARD', '  DISZ 0', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 20 1 0 0 1 ""',
                'SURF 4', '  COMM CB_OUT', '  TYPE COORDBRK', '  PARM 3 45', '  PARM 6 0', '  DISZ -60',
                'SURF 5', '  COMM DET', '  TYPE STANDARD', '  DISZ 0', '  DIAM 20 1 0 0 1 ""',
                *folded_mfe,
                'TOL TOFF   0   0 0.0000000000000000E+00 0.0000000000000000E+00   0 0 0 0 0',
            ]
            folded_p = _write_zmx_utf16(td / 'folded_3d_mfe.zmx', folded_lines)
            ex_f3d = extract_zmx_text(folded_p)
            m_f3d = to_model(ex_f3d, launch_z_mm=-5.0, beam_diameter_mm=20.0)
            ex_f3d_back = from_model(m_f3d, stop_id='STOP_S1')
            built_f3d = build_zmx_text(ex_f3d_back, td / 'folded_3d_mfe_rt.zmx')
            self.assertEqual(built_f3d['merit_function_transfer']['status'], 'preserved')
            self.assertEqual(built_f3d['exchange']['metadata']['native_merit_function']['lines'], folded_mfe)

            # 3. Exotic file placing MFE (CONF/RAID/RAED) + trailers AFTER MNUM/MCE does not trip MCE error
            exotic_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'NAME Exotic_Post_MNUM_MFE',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 20',
                'FTYP 0 0 1 1 0 0 1 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.6328 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  COMM OBJ', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  COMM STOP_S1', '  STOP', '  TYPE STANDARD', '  DISZ 10', '  DIAM 12 1 0 0 1 ""',
                'SURF 2', '  COMM M_C1', '  TYPE STANDARD', '  DISZ -10', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 15 1 0 0 1 ""',
                'SURF 3', '  COMM M_C2', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ -20',
                '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 15 1 0 0 1 ""',
                'SURF 4', '  COMM IMG', '  TYPE STANDARD', '  DISZ 0', '  DIAM 15 1 0 0 1 ""',
                'MNUM 2 1',
                'IGNR 2 1 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 2 2 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 3 1 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 3 2 0 0 0 0 1 1 1 0 0 "" 0',
                'CONF 1 0 0 0 0 0 0 0 0 0',
                'RAID 2 1 0 0 0 0 0 1',
                'CONF 2 0 0 0 0 0 0 0 0 0',
                'RAED 3 1 0 0 0 0 0 1',
                'PFIL 1 2 3 4',
                'GSTD 0 1 2 3',
            ]
            exotic_p = _write_zmx_utf16(td / 'exotic_post_mnum.zmx', exotic_lines)
            ex_c1 = extract_zmx_text(exotic_p, config=1)
            ex_c2 = extract_zmx_text(exotic_p, config=2)
            self.assertEqual([r['id'] for r in ex_c1['rows']], ['OBJ', 'STOP_S1', 'M_C1', 'IMG'])
            self.assertEqual([r['id'] for r in ex_c2['rows']], ['OBJ', 'STOP_S1', 'M_C2', 'IMG'])
            self.assertEqual(ex_c1['metadata']['native_merit_function']['max_conf_referenced'], 2)
            self.assertEqual(len(ex_c1['metadata']['native_merit_function']['lines']), 4)

            # 4. Multi-config baked to single-config guard when MFE references CONF 2
            built_mc = build_zmx_text(ex_c1, td / 'exotic_c1_single.zmx')
            self.assertEqual(built_mc['merit_function_transfer']['status'], 'dropped_multiconfig_baked_to_single')
            self.assertFalse(built_mc['merit_function_transfer']['preserved'])
            self.assertNotIn('native_merit_function', built_mc['exchange']['metadata'])

            # 5. Multi-config whose MFE only references CONF 1: Config 1 preserves MFE, Config 2 drops it
            only_c1_lines = [ln for ln in exotic_lines if not ln.startswith(('CONF 2', 'RAED 3'))]
            only_c1_p = _write_zmx_utf16(td / 'only_c1_mfe.zmx', only_c1_lines)
            ex_only_c1 = extract_zmx_text(only_c1_p, config=1)
            ex_only_c2 = extract_zmx_text(only_c1_p, config=2)
            b1 = build_zmx_text(ex_only_c1, td / 'only_c1_out1.zmx')
            b2 = build_zmx_text(ex_only_c2, td / 'only_c1_out2.zmx')
            self.assertEqual(b1['merit_function_transfer']['status'], 'preserved')
            self.assertEqual(b2['merit_function_transfer']['status'], 'dropped_multiconfig_baked_to_single')

    def test_diam_zero_sequential_envelope_healing_all_paths(self):
        """DIAM=0 Automatic surfaces resolve to exact sequential ray-envelope clear semi-diameters
        across --config N sequential, to_model, and merge_zmx_configs_to_nonseq paths, with explicit
        fallback diagnostics when envelope tracing cannot run."""
        from ope_optics.exchange_model import from_model, to_model
        from ope_optics.zemax_file import build_zmx_text, merge_zmx_configs_to_nonseq

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1) Collimated multi-config (MCE) with inactive DIAM=0 surfaces + FLAP DIAM=0 + MFE CONF/RAID
            mc_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'NAME MCE_DiamZero_Envelope',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 40',
                'GCAT SCHOTT',
                'FTYP 0 0 2 2 0 0 1 2',
                'XFLN 0 0',
                'YFLN 0 1.0',
                'FWGN 1 1',
                'WAVM 1 0.532 1',
                'WAVM 2 0.6328 1',
                'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY', '  DIAM 0 0 0 0 1 ""',
                'SURF 1', '  STOP', '  TYPE STANDARD', '  DISZ 100', '  DIAM 20 1 0 0 1 ""',
                # Config 1 mirror: DIAM=0 (Automatic, no explicit aperture)
                'SURF 2', '  TYPE STANDARD', '  DISZ -100', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 0 0 0 0 1 ""',
                # Config 2 plate + mirror: DIAM=0 and FLAP+DIAM=0
                'SURF 3', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 20',
                '  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 0 0 0 0 1 ""',
                'SURF 4', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 80',
                '  DIAM 0 0 0 0 1 ""', '  FLAP',
                'SURF 5', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ -200',
                '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DIAM 0 0 0 0 1 ""',
                'SURF 6', '  TYPE STANDARD', '  DISZ 0', '  DIAM 0 0 0 0 1 ""',
                'CONF 1 0 0 0 0 0 0 0 0 0',
                'RAID 2 1 0 0 0 0 0 1',
                'TOL TOFF   0   0 0.0000000000000000E+00 0.0000000000000000E+00   0 0 0 0 0',
                'MNUM 2 1',
                'IGNR 2 1 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 2 2 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNM 3 1 1 0 5 0 1 1 1 0 0 "" 0',
                'IGNM 3 2 0 0 5 0 1 1 1 0 0 "" 0',
            ]
            mc_p = _write_zmx_utf16(td / 'mce_diam0.zmx', mc_lines)

            # Analytical envelope check for Config 1:
            # At S2 (z=100 after STOP S1): radius = 20 + 100 * tan(1 deg) = 21.7455064928 mm!
            # At S6 (z=0 after reflecting back 100 mm): radius = 20 + 200 * tan(1 deg) = 23.4910129856 mm!
            ex1 = extract_zmx_text(mc_p, config=1)
            ah1 = ex1['metadata']['aperture_healing']
            self.assertEqual(ah1['status'], 'healed')
            self.assertEqual(ah1['method'], 'sequential_envelope')
            self.assertEqual(ah1['count'], 2)
            by_ns1 = {r['native_surface']: r for r in ex1['rows'][1:]}
            expected_s2 = 20.0 + 100.0 * math.tan(math.radians(1.0))
            expected_s6 = 20.0 + 200.0 * math.tan(math.radians(1.0))
            self.assertAlmostEqual(float(by_ns1[2]['semi_diameter_mm']), expected_s2, places=6)
            self.assertAlmostEqual(float(by_ns1[6]['semi_diameter_mm']), expected_s6, places=6)
            self.assertAlmostEqual(float(by_ns1[2]['aperture']['width_mm']), 2.0 * expected_s2, places=6)

            # Sequential to_model inherits exact envelope diameters (NO 1.0 mm placeholder!) + metadata
            m1 = to_model(ex1, polychromatic=True, launch_z_mm=-5.0, beam_diameter_mm=40.0)
            self.assertEqual(m1['metadata']['aperture_healing']['method'], 'sequential_envelope')
            self.assertEqual(audit_optical_geometry(m1)['status'], 'passed')
            for el in m1['elements']:
                if el['type'] == 'interface':
                    self.assertGreater(float(el['parameters']['aperture']['width_mm']), 39.0)

            # Config 2: FLAP + DIAM=0 restores shape='circle' with exact solved diameter
            ex2 = extract_zmx_text(mc_p, config=2)
            by_ns2 = {r['native_surface']: r for r in ex2['rows'][1:]}
            self.assertEqual(by_ns2[4]['aperture']['shape'], 'circle')
            self.assertGreater(float(by_ns2[4]['semi_diameter_mm']), 21.5)
            self.assertGreater(float(by_ns2[5]['semi_diameter_mm']), 23.0)

            # Non-sequential merge uses exact sequential_envelope diameters (NOT heuristic 1.08x)
            ns_m = merge_zmx_configs_to_nonseq(mc_p, engine='text')
            healed_ns = ns_m['metadata']['merge_diagnostics'].get('healed_inactive_apertures') or []
            self.assertTrue(len(healed_ns) >= 2)
            for h in healed_ns:
                self.assertEqual(h['method'], 'sequential_envelope')
                self.assertEqual(h['reason'], 'missing_source_diam_zero')
                self.assertGreater(float(h['solved_diameter_mm']), 40.0)

            # Round-trip export back to ZMX passes check_build cleanly
            ex1_rt = from_model(m1, stop_id='S1')
            b1 = build_zmx_text(ex1_rt, td / 'mce_diam0_c1_rt.zmx')
            self.assertTrue(b1['saved_model_reopen_checked'])

            # 2) Finite-object ObjectSpaceNA + DIAM=0
            na_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ', 'UNIT MM X W X CM MR CPMM LU',
                'OBNA 0.1',
                'FTYP 1 0 2 1 0 0 0 2',
                'XFLN 0 0', 'YFLN 0 2.0', 'FWGN 1 1',
                'WAVM 1 0.55 1', 'PWAV 1', 'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ 50', '  DIAM 2 1 0 0 1 ""',
                'SURF 1', '  STOP', '  TYPE STANDARD', '  DISZ 50', '  DIAM 0 0 0 0 1 ""',
                'SURF 2', '  TYPE STANDARD', '  DISZ 0', '  DIAM 0 0 0 0 1 ""',
            ]
            na_p = _write_zmx_utf16(td / 'finite_na_diam0.zmx', na_lines)
            ex_na = extract_zmx_text(na_p)
            tan_na = 0.1 / math.sqrt(1.0 - 0.1 * 0.1)
            self.assertAlmostEqual(float(ex_na['rows'][1]['semi_diameter_mm']), 2.0 + 50.0 * tan_na, places=6)
            self.assertAlmostEqual(float(ex_na['rows'][2]['semi_diameter_mm']), 2.0 + 100.0 * tan_na, places=6)
            self.assertEqual(ex_na['metadata']['aperture_healing']['method'], 'sequential_envelope')

            # 3) Fallback with explicit warning when envelope trace cannot run (e.g. r^2 even asphere)
            fb_lines = [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ', 'UNIT MM X W X CM MR CPMM LU',
                'ENPD 20',
                'FTYP 0 0 1 1 0 0 0 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.55 1', 'PWAV 1', 'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  STOP', '  TYPE EVENASPH', '  PARM 1 1e-4', '  DISZ 50', '  DIAM 10 1 0 0 1 ""',
                'SURF 2', '  TYPE STANDARD', '  DISZ 0', '  DIAM 0 0 0 0 1 ""',
            ]
            fb_p = _write_zmx_utf16(td / 'fallback_diam0.zmx', fb_lines)
            ex_fb = extract_zmx_text(fb_p)
            ah_fb = ex_fb['metadata']['aperture_healing']
            self.assertEqual(ah_fb['status'], 'partial_fallback')
            self.assertEqual(ah_fb['surfaces'][0]['method'], 'heuristic_fallback')
            self.assertTrue(len(ah_fb['warnings']) >= 1)
            self.assertAlmostEqual(float(ex_fb['rows'][2]['semi_diameter_mm']), 10.8, places=6)


if __name__ == '__main__':
    unittest.main()
