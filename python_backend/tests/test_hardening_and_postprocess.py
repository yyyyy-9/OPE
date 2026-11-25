"""Regression tests for CLI audit routing, MCP render overwrite protection, verification tiers,
multi-field/multi-ray/branch geometry auditing, unified coherent omitted-power accounting,
extended ZMX surfaces & multi-config non-sequential merging, and pure post-processing interferometry.
"""
import copy
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ope_optics.agent_tools import audit_optical_geometry, inspect_system, load_model_or_zmx
from ope_optics.api import examples, execute
from ope_optics.exchange_cli import main as exchange_main
from ope_optics.interferometry import (
    check_coherent_convergence,
    combine_sequential_wavefronts,
    export_interference_npz,
    ftpsi_cavity_spectrum,
    load_interference_npz,
    select_routes_and_remix,
)
from ope_optics.mcp_server import WorkspacePolicy, handle_rpc_message
from ope_optics.spatial_coherence import coherent_truncation_audit
from ope_optics.zemax_file import extract_zmx_text, merge_zmx_configs_to_nonseq


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'python_backend' / 'src'


def _write_zmx_utf16(path: Path, lines: list[str]) -> Path:
    path.write_bytes(('\ufeff' + '\r\n'.join(lines) + '\r\n').encode('utf-16-le'))
    return path


class HardeningAndPostprocessTests(unittest.TestCase):
    def test_cli_python_m_ope_optics_audit_end_to_end(self):
        """Finding 1: `python -m ope_optics audit ...` must route cleanly end-to-end."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            model_p = td / 'singlet.ope.json'
            out_md = td / 'audit.md'
            model_p.write_text(json.dumps(examples('singlet', fmt='model'), indent=2), encoding='utf-8')
            env = dict(os.environ)
            env['PYTHONPATH'] = str(SRC) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            proc = subprocess.run(
                [sys.executable, '-m', 'ope_optics', 'audit', str(model_p), '--format', 'markdown', '--out', str(out_md)],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=f'stdout={proc.stdout}\nstderr={proc.stderr}')
            payload = json.loads(proc.stdout)
            self.assertTrue(payload['ok'])
            self.assertEqual(payload['operation'], 'audit')
            self.assertEqual(payload['status'], 'passed')
            md_txt = out_md.read_text(encoding='utf-8')
            self.assertIn('Chief-Ray Surface Alignment Trace', md_txt)
            self.assertIn('fields_audited=', md_txt)

    def test_mcp_render_plots_directory_overwrite_protection(self):
        """Finding 2: MCP ope_render_plots must refuse to overwrite ANY planned file inside an out_target directory when force=False."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp).resolve()
            policy = WorkspacePolicy.from_config([td])
            m = examples('singlet', fmt='model')
            res = execute('trace', m, {'detail': 'display', 'spatial_coherence': 'independent'})
            res_p = td / 'trace.json'
            res_p.write_text(json.dumps(res), encoding='utf-8')

            out_dir = td / 'plots_dir'
            out_dir.mkdir()
            # Pre-seed one of the files render_any() will create inside out_dir!
            sentinel = out_dir / 'layout.png'
            sentinel.write_bytes(b'PREEXISTING_SENTINEL')

            r_block = handle_rpc_message(
                {
                    'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                    'params': {'name': 'ope_render_plots', 'arguments': {'input_path': str(res_p), 'out_target': str(out_dir)}},
                },
                policy=policy,
            )
            self.assertTrue(r_block['result']['isError'], msg=r_block)
            self.assertEqual(sentinel.read_bytes(), b'PREEXISTING_SENTINEL')

            # Explicit force=True overwrites cleanly
            r_ok = handle_rpc_message(
                {
                    'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                    'params': {'name': 'ope_render_plots', 'arguments': {'input_path': str(res_p), 'out_target': str(out_dir), 'force': True}},
                },
                policy=policy,
            )
            self.assertFalse(r_ok['result']['isError'], msg=r_ok)
            self.assertNotEqual(sentinel.read_bytes(), b'PREEXISTING_SENTINEL')
            self.assertTrue((out_dir / 'dashboard.png').exists())

    def test_verification_tiers_separate_geometry_from_numerical_credibility(self):
        """Finding 3: inspect_system & MCP must explicitly separate geometry_sanity, sampling_convergence, path_truncation, and physics_benchmark."""
        m = examples('singlet', fmt='model')
        rep = inspect_system(m, coherence='independent', run_performance=True, render_plots=False, check_convergence=False)
        tiers = rep['verification_tiers']
        self.assertEqual(tiers['geometry_sanity']['status'], 'passed')
        self.assertEqual(tiers['sampling_convergence']['status'], 'not_checked')
        self.assertEqual(tiers['physics_benchmark']['status'], 'internal_checks_passed')
        self.assertFalse(tiers['physics_benchmark']['external_reference_verified'])
        # Geometry is valid, yet numerical credibility honestly remains 'provisional' until sampling/external checks run
        self.assertTrue(rep['quality']['geometry_valid'])
        self.assertEqual(rep['quality']['numerical_credibility'], 'provisional')
        self.assertIn('sampling_convergence', rep['quality']['unverified_dimensions'])
        self.assertIn('external_physics_benchmark', rep['quality']['unverified_dimensions'])
        self.assertIn('Verification Tiers (Geometry vs Numerical Credibility)', rep['markdown_report'])

    def test_multifield_marginal_ray_and_nonseq_branch_geometry_audit(self):
        """Finding 4: geometry audit checks all fields, beam-edge marginal rays, and non-sequential branches."""
        # A) Multi-field off-axis failure detection (field_0 passes, off-axis field_1 clipped!)
        m_mf = copy.deepcopy(examples('singlet', fmt='model'))
        m_mf['illumination']['fields'] = [
            dict(id='field_0', offset_mm=[0.0, 0.0, 0.0], tilt_deg=[0.0, 0.0], weight=1.0),
            dict(id='field_1', offset_mm=[0.0, 0.0, 0.0], tilt_deg=[2.0, 0.0], weight=1.0),
        ]
        for el in m_mf['elements']:
            if el['type'] == 'interface' and el['parameters']['interaction']['kind'] == 'refract':
                el['parameters']['aperture']['width_mm'] = 4.0
                el['parameters']['aperture']['height_mm'] = 4.0
        aud_mf = audit_optical_geometry(m_mf)
        self.assertEqual(aud_mf['fields_audited'], 2)
        self.assertTrue(aud_mf['field_audits'][0]['chief_reached_detector'])
        self.assertFalse(aud_mf['field_audits'][1]['chief_reached_detector'])
        self.assertEqual(aud_mf['status'], 'failed')

        # B) Beam-edge marginal ray clipping on a collimated sequential beam (STOP allows beam; tiny lens clips all edge rays!)
        m_edge = copy.deepcopy(examples('singlet', fmt='model'))
        m_edge['illumination'].update(kind='finite', shape='circle', width_mm=24.0, height_mm=24.0, sampling='grid', samples_x=5, samples_y=5)
        m_edge['illumination']['fields'] = [dict(id='field_0', offset_mm=[0.0, 0.0, 0.0], tilt_deg=[0.0, 0.0], weight=1.0)]
        for el in m_edge['elements']:
            if el['type'] == 'interface':
                k = el['parameters']['interaction']['kind']
                if k == 'stop':
                    el['parameters']['aperture']['width_mm'] = 30.0
                    el['parameters']['aperture']['height_mm'] = 30.0
                elif k == 'refract':
                    el['parameters']['aperture']['width_mm'] = 4.0
                    el['parameters']['aperture']['height_mm'] = 4.0
        aud_edge = audit_optical_geometry(m_edge)
        self.assertTrue(aud_edge['chief_ray_reached_detector'])
        self.assertIn('marginal_rays_fully_clipped', [f['code'] for f in aud_edge['findings']])

        # C) Non-sequential splitter branch audit enumerates multiple branches (R & T)
        sp = examples('splitter', fmt='model')
        aud_sp = audit_optical_geometry(sp)
        self.assertEqual(aud_sp['status'], 'passed')
        self.assertGreaterEqual(aud_sp['branches_audited'], 2)
        det_hits = {b['detector_id'] for b in aud_sp['branch_audits'] if b.get('detector_id')}
        self.assertGreaterEqual(len(det_hits), 2)

    def test_unified_coherent_omitted_power_definition(self):
        """Finding 5: spatial_coherence.coherent_truncation_audit and interferometry.check_coherent_convergence agree on omitted power."""
        # Non-sequential interferometer with fresnel_split=True / untraced_reflection=0 vs model with fresnel_split=False
        tmi = json.loads((ROOT / 'python_backend/examples/tilted_mirror_interferometer.ope.json').read_text(encoding='utf-8-sig'))
        conv = check_coherent_convergence(tmi, event_steps=[8, 12])
        for st in conv['steps']:
            ta = st['truncation_audit']
            self.assertEqual(st['omitted_incoherent_power'], ta['omitted_incoherent_power'])
            self.assertEqual(st['truncated_power'], ta['truncated_power'])
            self.assertEqual(st['untraced_reflection_power'], ta['untraced_reflection_power'])
            self.assertEqual(st['total_untraced_power'], ta['total_untraced_power'])
            self.assertEqual(st['omitted_power_definition'], ta['omitted_power_definition'])

        # Synthetic budget with nonzero untraced_reflection and zero truncated -> omitted_incoherent_power must equal truncated (0.0)
        b_test = dict(launched=1.0, detected=0.92, untraced_reflection=0.08, truncated=0.0)
        aud = coherent_truncation_audit(b_test, coherent_total_power=0.92, incoherent_total_power=0.92)
        self.assertEqual(aud['omitted_incoherent_power'], 0.0)
        self.assertEqual(aud['untraced_reflection_power'], 0.08)
        self.assertEqual(aud['total_untraced_power'], 0.08)
        self.assertEqual(aud['status'], 'within_bound')

    def test_extended_zmx_surfaces_and_mode_nonseq_failfast(self):
        """ZMX parser supports DGRATING, FZERNIKE, cylindrical TOROIDAL, COAT preservation, and rejects MODE NONSEQ clearly."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1) MODE NONSEQ explicit rejection
            nsc_p = _write_zmx_utf16(td / 'nsc.zmx', ['VERS 250606', 'MODE NONSEQ', 'UNIT MM X W X CM MR CPMM LU'])
            with self.assertRaisesRegex(ValueError, 'Non-Sequential'):
                extract_zmx_text(nsc_p)

            # 2) Zernike Fringe Sag + Cylindrical TOROIDAL + DGRATING + COAT
            ext_p = _write_zmx_utf16(td / 'ext.zmx', [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 10',
                'FTYP 0 0 1 1 0 0 0 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.6328 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  STOP', '  COMM ZERN_S', '  TYPE FZERNIKE', '  COAT AR_633',
                '  CURV 0.0 0 0 0 0 ""', '  DISZ 5', '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0 0',
                '  XDAT 1 4', '  XDAT 2 10.0', '  XDAT 3 0.0', '  XDAT 4 0.0', '  XDAT 5 0.0', '  XDAT 6 0.001',
                '  DIAM 10 1 0 0 1 ""',
                'SURF 2', '  COMM CYL_BACK', '  TYPE TOROIDAL', '  CURV 0.0 0 0 0 0 ""', '  PARM 2 -100.0',
                '  DISZ 30', '  DIAM 10 1 0 0 1 ""',
                'SURF 3', '  COMM GRAT_M', '  TYPE DGRATING', '  PARM 1 0.6', '  PARM 2 1',
                '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DISZ -20', '  DIAM 15 1 0 0 1 ""',
                'SURF 4', '  COMM IMG', '  TYPE STANDARD', '  DISZ 0', '  DIAM 20 1 0 0 1 ""',
            ])
            m = load_model_or_zmx(ext_p, engine='text')
            els = {e['id']: e for e in m['elements']}
            self.assertEqual(m['metadata']['surface_coatings']['ZERN_S'], 'AR_633')
            self.assertEqual(els['ZERN_S']['parameters']['geometry']['profile'], 'zernike')
            self.assertEqual(els['ZERN_S']['parameters']['geometry']['zernike_indexing'], 'fringe')
            self.assertAlmostEqual(els['ZERN_S']['parameters']['geometry']['zernike_coeff_mm'][3], 0.001)
            self.assertEqual(els['CYL_BACK']['parameters']['geometry']['profile'], 'cylinder_u')
            self.assertAlmostEqual(els['CYL_BACK']['parameters']['geometry']['radius_mm'], -100.0)
            self.assertEqual(els['GRAT_M']['parameters']['interaction']['kind'], 'grating')
            self.assertAlmostEqual(els['GRAT_M']['parameters']['interaction']['grooves_mm'], 600.0)
            self.assertEqual(els['GRAT_M']['parameters']['interaction']['grating_mode'], 'reflection')

    def test_zmx_to_nonseq_multiconfig_merge_and_pure_postprocess_option1_ftpsi(self):
        """Multi-config sequential .zmx merges cleanly to non-sequential + Option 1 & FTPSI work purely in post-processing."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp).resolve()
            # 2-config mini Fizeau cavity: Config 1 reflects off plate front (S3), Config 2 transmits plate (S4-S5, 5mm, 0.01 deg wedge) + 10mm air cavity to mirror (S6)
            zmx_p = _write_zmx_utf16(td / 'mini_fizeau.zmx', [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 6',
                'FTYP 0 0 1 1 0 0 1 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.6328 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  STOP', '  COMM S1_STOP', '  TYPE STANDARD', '  DISZ 20', '  DIAM 5 1 0 0 1 ""',
                'SURF 2', '  COMM S2_FRONT_MIR', '  TYPE STANDARD', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DISZ 0', '  DIAM 8 1 0 0 1 ""',
                'SURF 3', '  COMM S3_PLATE_F', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 5', '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0 0', '  DIAM 8 1 0 0 1 ""',
                'SURF 4', '  COMM S4_PLATE_B', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  SCBD 1 0 0 0 0 0.02 0 0', '  DISZ 10', '  DIAM 8 1 0 0 1 ""',
                'SURF 5', '  COMM S5_TEST_MIR', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DISZ 0', '  DIAM 8 1 0 0 1 ""',
                'SURF 6', '  COMM S6_RET', '  TYPE COORDBRK', '  SCBD 3 3 1', '  PARM 6 1', '  DISZ -20',
                'SURF 7', '  COMM S7_OBS', '  TYPE STANDARD', '  DISZ 0', '  DIAM 10 1 0 0 1 ""',
                'MNUM 2 1',
                'IGNR 2 1 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 2 2 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 3 1 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 3 2 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 4 1 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 4 2 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 5 1 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 5 2 0 0 0 0 1 1 1 0 0 "" 0',
            ])

            # 1) Merge to non-sequential via CLI + direct API
            out_ns = td / 'merged_ns.ope.json'
            self.assertEqual(exchange_main(['zmx-to-nonseq', str(zmx_p), '--engine', 'text', '--out', str(out_ns), '--force']), 0)
            merged = json.loads(out_ns.read_text(encoding='utf-8'))
            self.assertEqual(merged['mode'], 'nonsequential')
            self.assertTrue(merged['tracing']['fresnel_split'])
            self.assertEqual(merged['metadata']['geometry_audit']['status'], 'passed')
            md = merged['metadata']['merge_diagnostics']
            self.assertEqual(len(md['merged_placeholder_mirrors']), 1)
            self.assertEqual(md['merged_placeholder_mirrors'][0]['placeholder_id'], 'S2_FRONT_MIR')
            self.assertEqual(md['merged_placeholder_mirrors'][0]['merged_into_id'], 'S3_PLATE_F')

            # 2) Pure post-processing Option 1 sequential wavefront superposition on Config 1 & 2
            tr1 = execute('trace', load_model_or_zmx(zmx_p, config=1, engine='text'), {'detail': 'hits', 'spatial_coherence': 'independent'})
            tr2 = execute('trace', load_model_or_zmx(zmx_p, config=2, engine='text'), {'detail': 'hits', 'spatial_coherence': 'independent'})
            sup = combine_sequential_wavefronts(
                [tr1, tr2], amplitudes=[0.5, 0.5], phase_offsets_rad=[math.pi, math.pi], grid_size=48,
            )
            self.assertEqual(sup['schema'], 'ope-sequential-wavefront-superposition-v1')
            self.assertEqual(len(sup['per_mode']), 1)
            self.assertGreater(sup['per_mode'][0]['valid_pixels'], 200)
            self.assertGreater(sup['per_mode'][0]['interferogram']['michelson_visibility'], 0.9)

            # 3) Pure post-processing FTPSI cavity spectrum resolves two synthetic cavity OPLs (175 mm & 600 mm)
            # 256 samples across 0.06 nm -> Nyquist OPL ~ 852 mm (> 600 mm), resolving both cavities cleanly!
            waves_nm = np.linspace(632.93, 632.99, 256)
            sigma = 1.0 / (waves_nm * 1e-6)
            stack = 1.0 + 0.5 * np.cos(2.0 * math.pi * sigma * 175.0) + 0.8 * np.cos(2.0 * math.pi * sigma * 600.0)
            ft = ftpsi_cavity_spectrum(waves_nm, stack[:, None, None])
            self.assertGreater(ft['nyquist_opl_mm'], 700.0)
            top_opls = [p['opl_mm'] for p in ft['top_peaks'][:2]]
            self.assertTrue(any(abs(v - 600.0) < 3.0 for v in top_opls), msg=f'top_peaks={ft["top_peaks"]}')
            self.assertTrue(any(abs(v - 175.0) < 3.0 for v in top_opls), msg=f'top_peaks={ft["top_peaks"]}')

            # 4) Pure post-processing select_routes_and_remix on .npz archive
            tmi = json.loads((ROOT / 'python_backend/examples/tilted_mirror_interferometer.ope.json').read_text(encoding='utf-8-sig'))
            arch = load_interference_npz(io.BytesIO(export_interference_npz(tmi)))
            sub_one = select_routes_and_remix(arch, include_routes=[0])
            self.assertEqual(len(sub_one['selected_routes']), 1)
            self.assertAlmostEqual(float(sub_one['pixel_power'].sum()), float(sub_one['incoherent_power'].sum()), places=12)

    def test_zmx_to_nonseq_double_pass_return_dedup_zero_contradictions(self):
        """Physically complete double-pass 3-config Fizeau .zmx deduplicates return passes with 0 contradictions."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp).resolve()
            zmx_p = _write_zmx_utf16(td / 'fizeau_double_pass.zmx', [
                'VERS 250606 315 20120530 20120530',
                'MODE SEQ',
                'UNIT MM X W X CM MR CPMM LU',
                'ENPD 6',
                'FTYP 0 0 1 1 0 0 1 2',
                'XFLN 0', 'YFLN 0', 'FWGN 1',
                'WAVM 1 0.6328 1', 'PWAV 1',
                'GLRS 1 0',
                'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
                'SURF 1', '  STOP', '  COMM P_REF', '  TYPE STANDARD', '  DISZ 10', '  DIAM 10 1 0 0 1 ""',
                'SURF 2', '  COMM F_REFL_C1', '  TYPE STANDARD', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DISZ -10', '  DIAM 10 1 0 0 1 ""',
                'SURF 3', '  COMM F_TRANS', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ 5', '  GLAS ___BLANK 1 0 1.457 67.5 0 0 0 0 0 0', '  DIAM 10 1 0 0 1 ""',
                'SURF 4', '  COMM B_REFL_C2', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  SCBD 1 0 0 0 0 0.05 0 0', '  SCBD 2 0 0 0 0 -0.05 0 0', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DISZ -5', '  DIAM 10 1 0 0 1 ""',
                'SURF 5', '  COMM B_TRANS_C3', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  SCBD 1 0 0 0 0 0.05 0 0', '  DISZ 15', '  DIAM 10 1 0 0 1 ""',
                'SURF 6', '  COMM T_REFL_C3', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0', '  DISZ -15', '  DIAM 10 1 0 0 1 ""',
                'SURF 7', '  COMM B_RET_C3', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  SCBD 2 0 0 0 0 -0.05 0 0', '  GLAS ___BLANK 1 0 1.457 67.5 0 0 0 0 0 0', '  DISZ -5', '  DIAM 10 1 0 0 1 ""',
                'SURF 8', '  COMM F_RET_C23', '  TYPE STANDARD', '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0', '  DISZ -10', '  DIAM 10 1 0 0 1 ""',
                'SURF 9', '  COMM P_DET', '  TYPE STANDARD', '  DISZ 0', '  DIAM 10 1 0 0 1 ""',
                'MNUM 3 1',
                'IGNR 2 1 0 0 0 0 1 1 1 0 0 "" 0', 'IGNR 2 2 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 2 3 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 3 1 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 3 2 0 0 0 0 1 1 1 0 0 "" 0', 'IGNR 3 3 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 4 1 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 4 2 0 0 0 0 1 1 1 0 0 "" 0', 'IGNR 4 3 1 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 5 1 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 5 2 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 5 3 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 6 1 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 6 2 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 6 3 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 7 1 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 7 2 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 7 3 0 0 0 0 1 1 1 0 0 "" 0',
                'IGNR 8 1 1 0 0 0 1 1 1 0 0 "" 0', 'IGNR 8 2 0 0 0 0 1 1 1 0 0 "" 0', 'IGNR 8 3 0 0 0 0 1 1 1 0 0 "" 0',
            ])
            merged = merge_zmx_configs_to_nonseq(zmx_p, engine='text')
            md = merged['metadata']['merge_diagnostics']
            self.assertEqual(md['contradictions'], [])
            self.assertEqual(len(md['deduplicated_return_surfaces']), 2)
            self.assertEqual(len(md['merged_placeholder_mirrors']), 2)
            self.assertEqual(merged['metadata']['geometry_audit']['status'], 'passed')
            el_ids = [e['id'] for e in merged['elements']]
            self.assertEqual(el_ids, ['DET_RETURN', 'F_TRANS', 'B_TRANS_C3', 'T_REFL_C3'])


if __name__ == '__main__':
    import io
    unittest.main()
