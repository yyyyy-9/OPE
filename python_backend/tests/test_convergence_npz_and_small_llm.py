"""Regression tests for coherent truncation convergence, exact 3x3 Gauss .npz remixing, and small-LLM tools."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ope_optics.agent_tools import (
    _rotation_matrix_to_active_deg,
    add_element,
    auto_focus_detector,
    diagnose_zero_hits,
    inspect_system,
)
from ope_optics.api import examples, execute
from ope_optics.cli import main as cli_main
from ope_optics.conventions import UNITS
from ope_optics.interferometry import (
    check_coherent_convergence,
    export_interference_npz,
    load_interference_npz,
    remix_routes,
    summarize_archive,
)
from ope_optics.mcp_server import WorkspacePolicy, handle_rpc_message
from ope_optics.models import rotation_xyz
from ope_optics.optical_model import normalize
from ope_optics.postprocess import format_markdown, postprocess_result
from ope_optics.propagation import trace_model
from ope_optics.scene import CATALOG, DEFAULTS


ROOT = Path(__file__).resolve().parents[2]


def _make_wedge_cavity(max_events=6, pixels=64):
    m = dict(
        schema='ope-optical-model-v1',
        id='wedge_cavity_test',
        name='N-BK7 Wedge + 100% Rear Mirror Cavity',
        units=copy.deepcopy(UNITS),
        mode='nonsequential',
        environment=dict(medium_id='ambient'),
        media=dict(
            ambient=dict(name='Air', model='constant', index=1.0),
            glass=dict(name='N-BK7', model='constant', index=1.5168),
        ),
        illumination={
            **copy.deepcopy(CATALOG['source_defaults']),
            'shape': 'rectangle',
            'width_mm': 2.0,
            'height_mm': 2.0,
            'samples_x': 5,
            'samples_y': 5,
            'lambda_nm': 632.8,
            'wavelengths_nm': [632.8],
            'wavelength_weights': [1.0],
        },
        elements=[
            dict(
                id='DET_R',
                name='Return Detector',
                type='detector',
                enabled=True,
                position_mm=[0.0, 0.0, -5.0],
                rotation_deg=[0.0, 0.0, 0.0],
                parameters={
                    **copy.deepcopy(DEFAULTS['detector']),
                    'width_mm': 8.0,
                    'height_mm': 8.0,
                    'pixels_x': pixels,
                    'pixels_y': pixels,
                    'absorb': True,
                },
            ),
            dict(
                id='SLAB',
                name='Glass Wedge',
                type='plate',
                enabled=True,
                position_mm=[0.0, 0.0, 20.0],
                rotation_deg=[0.0, 0.0, 0.0],
                parameters=dict(
                    diameter_mm=20.0,
                    thickness_mm=5.0,
                    medium_id='glass',
                    absorb_edge=True,
                    wedge_x_deg=0.002,
                    wedge_y_deg=0.0,
                ),
            ),
            dict(
                id='M_REAR',
                name='Rear 100% Mirror',
                type='mirror',
                enabled=True,
                position_mm=[0.0, 0.0, 30.0],
                rotation_deg=[0.0, 0.0, 0.0],
                parameters={
                    **copy.deepcopy(DEFAULTS['mirror']),
                    'diameter_mm': 20.0,
                    'reflectance': 1.0,
                },
            ),
        ],
        tracing={
            **copy.deepcopy(CATALOG['trace_defaults']),
            'fresnel_split': True,
            'max_events': int(max_events),
            'max_paths': 120000,
            'min_relative_weight': 1e-7,
        },
        analysis=dict(detector_id='DET_R'),
        metadata=dict(purpose='Multi-reflection coherent truncation convergence regression'),
    )
    return normalize(m)


class ConvergenceNpzAndSmallLLMTests(unittest.TestCase):
    def test_tilted_mirror_npz_exact_gauss_3x3_consistency(self):
        model_path = ROOT / 'python_backend/examples/tilted_mirror_interferometer.ope.json'
        doc = json.loads(model_path.read_text(encoding='utf-8-sig'))
        res = execute('trace', doc, {'detail': 'summary', 'spatial_coherence': 'coherent', 'jones_uv': [[1, 0], [0, 0]]})
        live_row = res['interference'][0]
        live_power = float(live_row['coherent_total_power'])
        live_inc = float(live_row['incoherent_total_power'])
        live_map = np.asarray(live_row['pixel_power'], dtype=np.float64)

        npz_bytes = export_interference_npz(res)
        arch = load_interference_npz(io.BytesIO(npz_bytes))
        self.assertEqual(arch['metadata']['quadrature_mode'], 'exact_gauss_3x3')
        self.assertIn('route_quad_fields', arch)
        self.assertIn('quad_weights', arch)

        # Unity remix must match live 3x3 Gauss pixel integral to machine precision (eliminating 0.5894% bias!)
        rem = remix_routes(arch)
        self.assertEqual(rem['quadrature_mode'], 'exact_gauss_3x3')
        rem_power = float(rem['pixel_power'][0].sum())
        rem_inc = float(rem['incoherent_power'][0].sum())
        self.assertLess(abs(rem_power - live_power) / live_power, 1e-13)
        self.assertLess(abs(rem_inc - live_inc) / live_inc, 1e-13)
        np.testing.assert_allclose(rem['pixel_power'][0], live_map, rtol=1e-12, atol=1e-15)

        # Non-unit coating weight & phase remix must obey exact 3x3 Gauss superposition
        rem_mod = remix_routes(arch, route_weights={0: 0.75}, route_phases_rad={1: 1.1})
        qf = arch['route_quad_fields'][0, 0]  # (R, 9, ny, nx, 3)
        qw = arch['quad_weights']
        e_mod = qf[0] * 0.75 + qf[1] * np.exp(1j * 1.1)
        expected_map = np.tensordot(np.sum(np.abs(e_mod) ** 2, axis=-1), qw, axes=([0], [0]))
        np.testing.assert_allclose(rem_mod['pixel_power'][0], expected_map, rtol=1e-13, atol=1e-15)

        # Archive summary preserves quadrature_mode
        summary = summarize_archive(arch)
        self.assertEqual(summary['quadrature_mode'], 'exact_gauss_3x3')

    def test_coherent_truncation_audit_and_convergence_check(self):
        # 1) Multi-reflection cavity where truncated high-order paths violate passivity and convergence
        cavity = _make_wedge_cavity(max_events=6, pixels=64)
        conv = check_coherent_convergence(cavity, detector_id='DET_R', event_steps=[6, 10, 16])
        self.assertEqual(conv['schema'], 'ope-coherent-convergence-v1')
        self.assertFalse(conv['converged'])
        self.assertEqual([s['max_events'] for s in conv['steps']], [6, 10, 16])
        self.assertGreater(conv['steps'][2]['route_count'], conv['steps'][0]['route_count'])
        # At max_events=16 with n=1.5168 & min_relative_weight=1e-7, coherent return exceeds 1.0 -> flagged!
        self.assertTrue(conv['steps'][2]['passivity_exceeded'])
        self.assertEqual(conv['steps'][2]['truncation_audit']['status'], 'passivity_violated')
        md = format_markdown(conv)
        self.assertIn('Coherent Path-Truncation Convergence Sweep', md)
        self.assertIn('VIOLATED', md)

        # Verify live trace also surfaces truncation_audit warning directly in result['warnings']
        cavity16 = _make_wedge_cavity(max_events=16, pixels=64)
        tr16 = trace_model(cavity16, detail='summary', detector_id='DET_R', jones_uv=[[1, 0], [0, 0]], spatial_coherence='coherent')
        self.assertTrue(tr16['interference'][0]['truncation_audit']['passivity_exceeded'])
        self.assertTrue(any('exceeds launched power' in w for w in tr16.get('warnings', [])))

        # 2) Simple 2-beam tilted-mirror interferometer converges immediately
        tmi = json.loads((ROOT / 'python_backend/examples/tilted_mirror_interferometer.ope.json').read_text(encoding='utf-8-sig'))
        conv_ok = check_coherent_convergence(tmi, event_steps=[8, 12])
        self.assertTrue(conv_ok['converged'])
        self.assertEqual(conv_ok['recommended_max_events'], 8)
        self.assertLess(conv_ok['steps'][-1]['delta_power_rel'], 1e-12)
        self.assertLess(conv_ok['steps'][-1]['rms_phase_diff_rad'], 1e-12)

    def test_rotation_roundtrip_and_small_llm_folded_bench(self):
        # Verify Euler inverse round-trip for standard & gimbal-lock orientations
        for deg in ([0.0, 0.0, 0.0], [35.0, -45.0, 15.0], [0.0, 90.0, 0.0], [0.0, -90.0, 0.0], [-90.0, 0.0, 0.0], [20.0, 90.0, 0.0]):
            R = rotation_xyz(deg)
            rec = _rotation_matrix_to_active_deg(R)
            np.testing.assert_allclose(rotation_xyz(rec), R, atol=1e-11)

        # Build a 3D 90-deg folded focusing lens bench from scratch without manual coordinates or Euler math
        base = examples('folded_mirror', fmt='model')
        base['elements'] = []
        base['mode'] = 'nonsequential'

        r1 = add_element(base, elem_type='mirror', elem_id='M1', after='SOURCE', spacing_mm=50.0, tilt_deg=[0.0, -45.0, 0.0])
        r2 = add_element(r1['model'], elem_type='lens', elem_id='L1', after='M1', spacing_mm=40.0, focal_mm=60.0, material='N-BK7')
        self.assertEqual(r2['added']['position_mm'], [40.0, 0.0, 50.0])
        self.assertEqual(r2['added']['rotation_deg'], [0.0, 90.0, 0.0])
        self.assertEqual(r2['added']['material_id'], 'bk7')

        r3 = add_element(r2['model'], elem_type='detector', elem_id='CCD', after='L1', spacing_mm=30.0, width_mm=10.0, height_mm=10.0)
        # Deliberately misplace detector to trigger zero-hit diagnostics
        m_misplaced = copy.deepcopy(r3['model'])
        m_misplaced['elements'][-1]['position_mm'] = [0.0, 0.0, 150.0]
        tr_bad = trace_model(m_misplaced, detail='summary')
        diags = diagnose_zero_hits(m_misplaced, tr_bad)
        self.assertEqual(len(diags), 1)
        self.assertEqual(diags[0]['detector_id'], 'CCD')
        self.assertEqual(diags[0]['last_surface_id'], 'L1_back')
        self.assertGreater(diags[0]['miss_distance_mm'], 50.0)
        self.assertIn('auto-focus', diags[0]['suggested_fix'])

        # Auto-focus detector recovers 3D best focus automatically
        foc = auto_focus_detector(m_misplaced, detector_id='CCD')
        self.assertEqual(foc['focus_mode'], '3d_least_squares_focus')
        self.assertAlmostEqual(foc['position_mm'][2], 50.0, places=3)
        self.assertGreater(foc['position_mm'][0], 95.0)
        self.assertEqual(foc['rotation_deg'], [0.0, 90.0, 0.0])
        self.assertGreater(foc['verification']['hits_count'], 50)
        self.assertLess(foc['verification']['rms_radius_mm'], 0.05)

        # Also test splitter branch='R' and branch='T' auto-alignment
        sp_base = examples('folded_mirror', fmt='model')
        sp_base['elements'] = []
        sp_base['mode'] = 'nonsequential'
        s1 = add_element(sp_base, elem_type='splitter', elem_id='BS1', after='SOURCE', spacing_mm=40.0, tilt_deg=[0.0, -45.0, 0.0], reflectance=0.5, transmittance=0.5)
        s2 = add_element(s1['model'], elem_type='detector', elem_id='DET_T', after='BS1', branch='T', spacing_mm=30.0, width_mm=15.0, height_mm=15.0)
        s3 = add_element(s2['model'], elem_type='detector', elem_id='DET_R', after='BS1', branch='R', spacing_mm=30.0, width_mm=15.0, height_mm=15.0)
        tr_sp = trace_model(s3['model'], detail='summary')
        det_counts = {d['id']: d['count'] for d in tr_sp['detectors']}
        self.assertGreater(det_counts['DET_T'], 50)
        self.assertGreater(det_counts['DET_R'], 50)

    def test_zero_hit_diagnostics_in_inspect_and_postprocess(self):
        m = examples('folded_mirror', fmt='model')
        m['mode'] = 'nonsequential'
        # Shift detector far away so 0 rays hit
        m['elements'][-1]['position_mm'] = [0.0, -80.0, 50.0]
        insp = inspect_system(m, coherence='independent', run_performance=False, render_plots=False)
        self.assertTrue(insp['zero_hit_diagnostics'])
        self.assertIn('Zero-Hit Ray Diagnostics', insp['markdown_report'])
        self.assertIn('auto-focus', insp['markdown_report'])

        tr = execute('trace', m, {'detail': 'summary'})
        pp = postprocess_result(tr)
        self.assertTrue(pp.get('zero_hit_diagnostics'))
        self.assertIn('Zero-Hit Ray Diagnostics', format_markdown(pp))

    def test_cli_and_mcp_new_tools(self):
        # MCP tools/list must advertise all 13 tools including semantic, geometry-audit & interferometry tools
        listed = handle_rpc_message({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})
        names = {t['name'] for t in listed['result']['tools']}
        self.assertEqual(len(names), 13)
        for req in ('ope_add_element', 'ope_auto_focus', 'ope_check_coherent_convergence', 'ope_audit_geometry', 'ope_analyze_interferometry'):
            self.assertIn(req, names)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            start_m = examples('folded_mirror', fmt='model')
            start_m['elements'] = []
            start_m['mode'] = 'nonsequential'
            p0 = td / 'm0.json'
            p0.write_text(json.dumps(start_m), encoding='utf-8')
            p1 = td / 'm1.json'
            p2 = td / 'm2.json'
            p3 = td / 'm3.json'
            p4 = td / 'm4.json'

            # CLI add-element + auto-focus
            self.assertEqual(cli_main(['add-element', str(p0), '--type', 'mirror', '--id', 'M1', '--after', 'SOURCE', '--spacing-mm', '40', '--tilt-deg', '0,-45,0', '--out', str(p1), '--force']), 0)
            self.assertEqual(cli_main(['add-element', str(p1), '--type', 'lens', '--id', 'L1', '--after', 'M1', '--spacing-mm', '35', '--focal-mm', '50', '--material', 'N-BK7', '--out', str(p2), '--force']), 0)
            # MCP ope_add_element + ope_auto_focus
            mcp_add = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                'params': {'name': 'ope_add_element', 'arguments': {'input_path': str(p2), 'out_path': str(p3), 'elem_type': 'detector', 'elem_id': 'CCD', 'after': 'L1', 'spacing_mm': 20.0}},
            })
            self.assertFalse(mcp_add['result']['isError'])
            mcp_foc = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                'params': {'name': 'ope_auto_focus', 'arguments': {'input_path': str(p3), 'out_path': str(p4), 'detector_id': 'CCD'}},
            })
            self.assertFalse(mcp_foc['result']['isError'])
            foc_payload = json.loads(mcp_foc['result']['content'][0]['text'])
            self.assertGreater(foc_payload['verification']['hits_count'], 50)

            # MCP ope_check_coherent_convergence + CLI convergence
            tmi_path = ROOT / 'python_backend/examples/tilted_mirror_interferometer.ope.json'
            mcp_conv = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call',
                'params': {'name': 'ope_check_coherent_convergence', 'arguments': {'input_path': str(tmi_path), 'event_steps': [8, 12]}},
            })
            self.assertFalse(mcp_conv['result']['isError'])
            conv_struct = mcp_conv['result']['structuredContent']
            self.assertEqual(conv_struct['schema'], 'ope-mcp-convergence-summary-v1')
            self.assertEqual(conv_struct['status'], 'passed')
            self.assertTrue(conv_struct['converged'])
            self.assertEqual(json.loads(mcp_conv['result']['content'][0]['text']), conv_struct)
            conv_md = td / 'conv.md'
            self.assertEqual(cli_main(['convergence', str(tmi_path), '--events', '8,12', '--format', 'markdown', '--out', str(conv_md), '--force']), 0)
            self.assertIn('passed', conv_md.read_text(encoding='utf-8'))

    def test_mcp_safety_boundary_non_destructive_and_workdir(self):
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp).resolve()
            workdir = outer / 'agent_ws'
            workdir.mkdir()
            outside_file = outer / 'secret_outside.json'
            outside_file.write_text('{"should_not_read": true}\n', encoding='utf-8')
            ro_dir = outer / 'readonly_lib'
            ro_dir.mkdir()
            ro_model = ro_dir / 'lib_lens.ope.json'
            ro_model.write_text(json.dumps(examples('folded_mirror', fmt='model')), encoding='utf-8')

            policy = WorkspacePolicy.from_config(workspace_roots=[workdir], extra_read_roots=[ro_dir])

            # 1) Create template inside workspace using relative path; second call without force MUST fail
            r1 = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                'params': {'name': 'ope_create_from_template', 'arguments': {'template_id': 'keplerian_expander', 'out_path': 'bench.ope.json'}},
            }, policy=policy)
            self.assertFalse(r1['result']['isError'])
            bench_path = workdir / 'bench.ope.json'
            self.assertTrue(bench_path.exists())
            orig_bytes = bench_path.read_bytes()

            r_dup = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                'params': {'name': 'ope_create_from_template', 'arguments': {'template_id': 'keplerian_expander', 'out_path': 'bench.ope.json'}},
            }, policy=policy)
            self.assertTrue(r_dup['result']['isError'])
            self.assertIn('force', r_dup['result']['structuredContent'].get('suggested_fix', '').lower())

            r_force = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                'params': {'name': 'ope_create_from_template', 'arguments': {'template_id': 'keplerian_expander', 'out_path': 'bench.ope.json', 'force': True}},
            }, policy=policy)
            self.assertFalse(r_force['result']['isError'])

            # 2) Mutating tools without out_path create NEW files and never overwrite input_path
            r_patch = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call',
                'params': {'name': 'ope_patch_model', 'arguments': {'input_path': 'bench.ope.json', 'updates': {'/elements/@L1/parameters/thickness_mm': 3.5}}},
            }, policy=policy)
            self.assertFalse(r_patch['result']['isError'])
            patched_path = Path(r_patch['result']['structuredContent']['path'])
            self.assertNotEqual(patched_path, bench_path)
            self.assertTrue(patched_path.name.startswith('bench_patched'))
            self.assertTrue(patched_path.exists())
            self.assertEqual(bench_path.read_bytes(), orig_bytes)  # Original untouched!

            # Passing out_path == input_path without force=True MUST be rejected
            r_overwrite = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 5, 'method': 'tools/call',
                'params': {'name': 'ope_patch_model', 'arguments': {'input_path': 'bench.ope.json', 'out_path': 'bench.ope.json', 'updates': {'/elements/@L1/parameters/thickness_mm': 3.6}}},
            }, policy=policy)
            self.assertTrue(r_overwrite['result']['isError'])
            self.assertEqual(bench_path.read_bytes(), orig_bytes)

            # Reading from read-only library + patching without out_path writes derived file into writable workdir!
            r_ro = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 6, 'method': 'tools/call',
                'params': {'name': 'ope_add_element', 'arguments': {'input_path': str(ro_model), 'elem_type': 'stop', 'elem_id': 'S_NEW', 'after': 'M1', 'spacing_mm': 10.0}},
            }, policy=policy)
            self.assertFalse(r_ro['result']['isError'])
            derived_ro = Path(r_ro['result']['structuredContent']['path'])
            self.assertTrue(derived_ro.is_relative_to(workdir))
            self.assertFalse((ro_dir / derived_ro.name).exists())

            # 3) Path traversal / outside workspace blocked for both reads and writes
            r_esc_w = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 7, 'method': 'tools/call',
                'params': {'name': 'ope_create_from_template', 'arguments': {'template_id': 'singlet', 'out_path': '../escape.ope.json'}},
            }, policy=policy)
            self.assertTrue(r_esc_w['result']['isError'])
            self.assertEqual(r_esc_w['result']['structuredContent']['code'], 'PATH_OUTSIDE_WORKSPACE')

            r_esc_r = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 8, 'method': 'tools/call',
                'params': {'name': 'ope_inspect_system', 'arguments': {'input_path': str(outside_file), 'out_dir': 'insp_out'}},
            }, policy=policy)
            self.assertTrue(r_esc_r['result']['isError'])
            self.assertEqual(r_esc_r['result']['structuredContent']['code'], 'PATH_OUTSIDE_WORKSPACE')

            # 4) inspect_system refuses overwriting non-empty out_dir without force=True
            r_insp1 = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 9, 'method': 'tools/call',
                'params': {'name': 'ope_inspect_system', 'arguments': {'input_path': 'bench.ope.json', 'out_dir': 'run1', 'coherence': 'independent', 'run_performance': False, 'render_plots': False}},
            }, policy=policy)
            self.assertFalse(r_insp1['result']['isError'])
            r_insp2 = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 10, 'method': 'tools/call',
                'params': {'name': 'ope_inspect_system', 'arguments': {'input_path': 'bench.ope.json', 'out_dir': 'run1', 'coherence': 'independent', 'run_performance': False, 'render_plots': False}},
            }, policy=policy)
            self.assertTrue(r_insp2['result']['isError'])

    def test_inspect_explicit_check_statuses_and_compact_mcp_output(self):
        from unittest import mock

        tmi_path = ROOT / 'python_backend/examples/tilted_mirror_interferometer.ope.json'
        tmi = json.loads(tmi_path.read_text(encoding='utf-8-sig'))

        # 1) check_convergence=False -> explicit 'not_checked' (never None)
        # Note: tilted_mirror_interferometer sets max_events=4 intentionally to isolate 2 routes,
        # so truncation_audit honestly reports 'truncation_warning' -> quality overall_status='warn'.
        res_nc = inspect_system(tmi, coherence='coherent', run_performance=False, render_plots=False, check_convergence=False)
        self.assertEqual(res_nc['convergence_status'], 'not_checked')
        self.assertEqual(res_nc['checks']['coherent_convergence']['status'], 'not_checked')
        self.assertEqual(res_nc['checks']['performance']['status'], 'not_checked')
        self.assertEqual(res_nc['checks']['truncation_audit']['status'], 'truncation_warning')
        self.assertEqual(res_nc['quality']['overall_status'], 'warn')
        self.assertEqual(res_nc['quality']['score'], 85)

        # Untruncated system (keplerian_expander) gets clean pass / grade A
        kep = examples('keplerian_expander', fmt='model')
        res_pass = inspect_system(kep, coherence='field_trace', run_performance=False, render_plots=False, check_convergence=False)
        self.assertEqual(res_pass['quality']['overall_status'], 'pass')
        self.assertEqual(res_pass['quality']['grade'], 'A')
        self.assertEqual(res_pass['quality']['score'], 100)

        # 2) check_convergence=True in incoherent mode -> explicit 'not_applicable'
        res_na = inspect_system(tmi, coherence='independent', run_performance=False, render_plots=False, check_convergence=True)
        self.assertEqual(res_na['convergence_status'], 'not_applicable')
        self.assertEqual(res_na['checks']['coherent_convergence']['status'], 'not_applicable')

        # 3) Convergence check raises an exception -> explicit 'failed' status, error captured, quality fails!
        with tempfile.TemporaryDirectory() as tmp:
            od = Path(tmp) / 'fail_conv'
            with mock.patch('ope_optics.interferometry.check_coherent_convergence', side_effect=RuntimeError('synthetic convergence failure')):
                res_fail = inspect_system(tmi, out_dir=od, coherence='coherent', run_performance=False, render_plots=False, check_convergence=True)
            self.assertEqual(res_fail['convergence_status'], 'failed')
            self.assertEqual(res_fail['convergence']['status'], 'failed')
            self.assertEqual(res_fail['convergence']['error_type'], 'RuntimeError')
            self.assertIn('synthetic convergence failure', res_fail['convergence']['error'])
            self.assertEqual(res_fail['checks']['coherent_convergence']['status'], 'failed')
            self.assertEqual(res_fail['quality']['overall_status'], 'fail')
            self.assertLess(res_fail['quality']['score'], 70)
            self.assertIn('failed', res_fail['markdown_report'])
            self.assertTrue((od / 'convergence.json').is_file())
            saved_conv = json.loads((od / 'convergence.json').read_text(encoding='utf-8'))
            self.assertEqual(saved_conv['status'], 'failed')

            # 4) Compact structured MCP output vs full output: quality score + key metrics + artifact paths!
            ws = Path(tmp) / 'mcp_compact_ws'
            ws.mkdir()
            policy = WorkspacePolicy.from_config(workspace_roots=[ws], extra_read_roots=[ROOT])
            mcp_compact = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 11, 'method': 'tools/call',
                'params': {'name': 'ope_inspect_system', 'arguments': {'input_path': str(tmi_path), 'out_dir': 'out_compact', 'coherence': 'coherent', 'run_performance': False, 'render_plots': True}},
            }, policy=policy)
            self.assertFalse(mcp_compact['result']['isError'])
            sc = mcp_compact['result']['structuredContent']
            self.assertEqual(sc['schema'], 'ope-mcp-inspect-summary-v1')
            self.assertIn('quality', sc)
            self.assertEqual(sc['quality']['grade'], 'B')
            self.assertEqual(sc['checks']['coherent_convergence']['status'], 'not_checked')
            self.assertIn('report_md', sc['artifacts'])
            self.assertIn('dashboard_png', sc['artifacts'])
            self.assertTrue(Path(sc['artifacts']['report_md']).is_file())
            self.assertNotIn('markdown_report', sc)
            compact_len = len(mcp_compact['result']['content'][0]['text'])

            mcp_full = handle_rpc_message({
                'jsonrpc': '2.0', 'id': 12, 'method': 'tools/call',
                'params': {'name': 'ope_inspect_system', 'arguments': {'input_path': str(tmi_path), 'out_dir': 'out_full', 'coherence': 'coherent', 'run_performance': False, 'render_plots': False, 'detail': 'full'}},
            }, policy=policy)
            self.assertFalse(mcp_full['result']['isError'])
            full_len = len(mcp_full['result']['content'][0]['text'])
            self.assertLess(compact_len, full_len * 0.55)

    def test_small_llm_cli_ergonomics_subparsers_schema_and_unified_errors(self):
        import contextlib
        from ope_optics.agent_tools import diagnose_cli_error

        # 1. `schema` index + per-command live introspection + shorthand for exchange subcommands
        out_idx = io.StringIO()
        with contextlib.redirect_stdout(out_idx):
            self.assertEqual(cli_main(['schema']), 0)
        idx_data = json.loads(out_idx.getvalue())['data']
        self.assertEqual(idx_data['schema'], 'ope-cli-schema-index-v1')
        self.assertIn('add-element', idx_data['commands'])
        self.assertIn('zmx-to-ope', idx_data['exchange_commands'])

        out_add = io.StringIO()
        with contextlib.redirect_stdout(out_add):
            self.assertEqual(cli_main(['schema', 'add-element']), 0)
        add_schema = json.loads(out_add.getvalue())['data']
        add_flags = {f for opt in add_schema['options'] for f in opt['flags']}
        self.assertIn('--focal-mm', add_flags)
        self.assertIn('--input', add_flags)
        self.assertNotIn('--events', add_flags)
        self.assertNotIn('--phases-rad', add_flags)

        out_ex1 = io.StringIO()
        out_ex2 = io.StringIO()
        with contextlib.redirect_stdout(out_ex1):
            self.assertEqual(cli_main(['schema', 'exchange', 'zmx-to-ope']), 0)
        with contextlib.redirect_stdout(out_ex2):
            self.assertEqual(cli_main(['schema', 'zmx-to-ope']), 0)
        self.assertEqual(json.loads(out_ex1.getvalue())['data'], json.loads(out_ex2.getvalue())['data'])
        zmx_flags = {f for opt in json.loads(out_ex1.getvalue())['data']['options'] for f in opt['flags']}
        self.assertIn('--input', zmx_flags)
        self.assertIn('--config', zmx_flags)

        # 2. Structured JSON CLI_USAGE_ERROR with fuzzy flag suggestions (no raw usage wall)
        err_typo = io.StringIO()
        with contextlib.redirect_stderr(err_typo):
            rc_typo = cli_main(['add-element', 'dummy.json', '--type', 'lens', '--focal', '50'])
        self.assertEqual(rc_typo, 2)
        typo_json = json.loads(err_typo.getvalue())
        self.assertFalse(typo_json['ok'])
        self.assertEqual(typo_json['error']['code'], 'CLI_USAGE_ERROR')
        self.assertIn('--focal-mm', typo_json['error']['suggested_flags'])

        # Cross-command flag leakage now fails fast instead of being silently ignored
        err_leak = io.StringIO()
        with contextlib.redirect_stderr(err_leak):
            rc_leak = cli_main(['trace', 'dummy.json', '--focal-mm', '50'])
        self.assertEqual(rc_leak, 2)
        self.assertEqual(json.loads(err_leak.getvalue())['error']['code'], 'CLI_USAGE_ERROR')

        # 3. Unified error protocol on `exchange` (structured dict with code/hint/suggested_fix, exit 3 on IO_ERROR)
        err_ex = io.StringIO()
        with contextlib.redirect_stderr(err_ex):
            rc_ex = cli_main(['exchange', 'zmx-to-ope', 'definitely_missing_file_999.zmx', '--out', 'x.json'])
        self.assertEqual(rc_ex, 3)
        ex_err = json.loads(err_ex.getvalue())
        self.assertFalse(ex_err['ok'])
        self.assertIsInstance(ex_err['error'], dict)
        self.assertEqual(ex_err['error']['code'], 'IO_ERROR')
        self.assertIn('hint', ex_err['error'])
        self.assertIn('suggested_fix', ex_err['error'])

        # 4. `--input` named alias + `--compact` / `--max-stdout-kb` stdout protection
        tmi_path = ROOT / 'python_backend/examples/tilted_mirror_interferometer.ope.json'
        out_full = io.StringIO()
        out_comp = io.StringIO()
        out_cap = io.StringIO()
        with contextlib.redirect_stdout(out_full):
            self.assertEqual(cli_main(['trace', '--input', str(tmi_path), '--detail', 'hits']), 0)
        with contextlib.redirect_stdout(out_comp):
            self.assertEqual(cli_main(['trace', '--input', str(tmi_path), '--detail', 'hits', '--compact']), 0)
        with contextlib.redirect_stdout(out_cap):
            self.assertEqual(cli_main(['trace', '--input', str(tmi_path), '--detail', 'hits', '--max-stdout-kb', '1']), 0)
        self.assertLess(len(out_comp.getvalue()), len(out_full.getvalue()) * 0.5)
        self.assertTrue(json.loads(out_comp.getvalue())['data']['compact'])
        cap_json = json.loads(out_cap.getvalue())
        self.assertTrue(cap_json['truncated'])
        self.assertTrue(cap_json['data']['compact'])

        # `--input` alias works on `exchange` commands too
        with tempfile.TemporaryDirectory() as td:
            zmx_out = Path(td) / 'singlet_cli.zmx'
            sing_path = ROOT / 'python_backend/examples/agent_singlet.json'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(['exchange', 'ope-to-zmx', '--input', str(sing_path), '--engine', 'text', '--out', str(zmx_out)]), 0)
            out_insp_zmx = io.StringIO()
            with contextlib.redirect_stdout(out_insp_zmx):
                self.assertEqual(cli_main(['exchange', 'inspect-zmx', '--input', str(zmx_out)]), 0)
            self.assertEqual(json.loads(out_insp_zmx.getvalue())['total_configs'], 1)

        # 5. Updated guide and Windows-safe suggested_fix (no fragile nested \" JSON)
        out_guide = io.StringIO()
        with contextlib.redirect_stdout(out_guide):
            self.assertEqual(cli_main(['guide', '--format', 'markdown']), 0)
        g_md = out_guide.getvalue()
        self.assertIn('13 tools', g_md)
        self.assertNotIn('11 tools', g_md)
        self.assertIn('split-configs', g_md)
        self.assertIn('zmx-to-nonseq', g_md)
        self.assertIn('DIAM=0', g_md)
        self.assertIn('optics.cmd schema', g_md)

        caustic_diag = diagnose_cli_error(ValueError('folded footprint at caustic'))
        self.assertIn('--coherence field_trace', caustic_diag['suggested_fix'])
        self.assertNotIn('\\"', caustic_diag['suggested_fix'])


if __name__ == '__main__':
    unittest.main()
