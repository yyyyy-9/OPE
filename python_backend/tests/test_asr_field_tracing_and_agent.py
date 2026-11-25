"""Verification suite for:
1. Arbitrary-plane Scalar & Vectorial Angular Spectrum Rearrangement (ASR) & Semi-Analytical Caustic Propagation
2. Unified Multi-Channel Field Tracing + Channel Resolver (Caustics, Topological Maslov Phase, Tilted Sensors, Edge Diffraction, ASR Handoff)
3. Agent Capabilities: System Templates, One-Shot `inspect`, Headless PNG `render`, Self-Healing Diagnostics, and STDIO MCP Server
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from ope_optics.api import capabilities, examples, execute
from ope_optics.asr_diffraction import (
    focus_debye_vector_asr,
    grid_axes,
    make_frame,
    propagate_scalar_asr,
    propagate_semi_analytical,
    propagate_vector_asr,
)
from ope_optics.cli import main as cli_main
from ope_optics.handoff import compute as compute_handoff
from ope_optics.mcp_server import serve_stdio


class AsrFieldTracingAndAgentTests(unittest.TestCase):

    def test_scalar_and_vector_asr_arbitrary_and_orthogonal_planes(self):
        lam_nm = 632.8
        lam_mm = lam_nm * 1e-6
        nx = ny = 96
        dx = dy = 0.012
        x, y = grid_axes(nx, ny, dx, dy)
        xx, yy = np.meshgrid(x, y)
        w0 = 0.16
        U0 = np.exp(-(xx ** 2 + yy ** 2) / (w0 ** 2)).astype(np.complex128)
        sf = make_frame([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

        # Identity check at z=0, tilt=0
        id_res = propagate_scalar_asr(U0, dx, dy, lam_nm, z_mm=0.0)
        np.testing.assert_allclose(id_res['field'], U0, atol=1e-15)

        # Continuous analytical Helmholtz Weyl reference for Gaussian beam
        fmax = 7.5 / (math.pi * w0)
        f1 = np.linspace(-fmax, fmax, 241)
        df = f1[1] - f1[0]
        fxx, fyy = np.meshgrid(f1, f1)
        fzz = np.sqrt(1.0 / (lam_mm ** 2) - fxx ** 2 - fyy ** 2)
        A_exact = (math.pi * w0 ** 2) * np.exp(-((math.pi * w0) ** 2) * (fxx ** 2 + fyy ** 2)) * (df * df)

        def exact_helmholtz(pts):
            out = np.zeros(pts.shape[:-1], dtype=np.complex128)
            for idx in np.ndindex(pts.shape[:-1]):
                r = pts[idx]
                out[idx] = np.sum(A_exact * np.exp(2j * math.pi * (fxx * r[0] + fyy * r[1] + fzz * r[2])))
            return out

        # 1) 3D oblique tilted plane [20, 45, 15] deg
        tf_obl = make_frame([0.0, 0.0, 15.0], [20.0, 45.0, 15.0])
        res_obl = propagate_scalar_asr(
            U0, dx, dy, lam_nm, source_frame=sf, target_frame=tf_obl,
            out_nx=13, out_ny=13, out_dx_mm=0.03, out_dy_mm=0.03, bins_u=600, bins_v=600,
        )
        uu, vv = np.meshgrid(res_obl['u_mm'], res_obl['v_mm'])
        pts_obl = tf_obl['p'][None, None, :] + uu[..., None] * tf_obl['u'] + vv[..., None] * tf_obl['v']
        gt_obl = exact_helmholtz(pts_obl)
        rel_obl = np.linalg.norm(res_obl['field'] - gt_obl) / np.linalg.norm(gt_obl)
        self.assertLess(rel_obl, 6e-3)

        # 2) Orthogonal 90-degree plane [0, 90, 0] deg
        tf_90 = make_frame([0.08, 0.0, 10.0], [0.0, 90.0, 0.0])
        res_90 = propagate_scalar_asr(
            U0, dx, dy, lam_nm, source_frame=sf, target_frame=tf_90,
            out_nx=13, out_ny=13, out_dx_mm=0.04, out_dy_mm=0.02, bins_u=600, bins_v=600,
        )
        uu9, vv9 = np.meshgrid(res_90['u_mm'], res_90['v_mm'])
        pts_90 = tf_90['p'][None, None, :] + uu9[..., None] * tf_90['u'] + vv9[..., None] * tf_90['v']
        gt_90 = exact_helmholtz(pts_90)
        rel_90 = np.linalg.norm(res_90['field'] - gt_90) / np.linalg.norm(gt_90)
        self.assertLess(rel_90, 2e-3)

        # 3) Vectorial 3D Maxwell ASR energy conservation & div(E)=0 longitudinal component
        vres = propagate_vector_asr(
            U0, np.zeros_like(U0), dx, dy, lam_nm,
            source_frame=sf, target_frame=make_frame([0.0, 0.0, 10.0], [0.0, 35.0, 0.0]),
            out_nx=81, out_ny=81, out_dx_mm=0.02, out_dy_mm=0.015,
        )
        p_in = float(np.sum(np.abs(U0) ** 2) * dx * dy)
        self.assertAlmostEqual(vres['total_normal_power'] / p_in, 1.0, places=2)
        self.assertGreater(float(np.max(np.abs(vres['E_global'][..., 2]))), 4e-4)

        # 4) High-NA (1.35 in n=1.406) Richards-Wolf Debye-ASR on 50-deg tilted plane (verifies Ex, Ey, Ez accuracy)
        foc_asr = focus_debye_vector_asr(
            wavelength_nm=785.0, na=1.35, index=1.406, focal_mm=1.8, pupil_res=71,
            jones_uv=(1.0 + 0j, 0.2j), tilt_deg=(15.0, 50.0, 0.0), half_span_mm=0.0015, out_res=17, bins_u=256, bins_v=256,
        )
        foc_ref = focus_debye_vector_asr(
            wavelength_nm=785.0, na=1.35, index=1.406, focal_mm=1.8, pupil_res=71,
            jones_uv=(1.0 + 0j, 0.2j), tilt_deg=(15.0, 50.0, 0.0), half_span_mm=0.0015, out_res=17, bins_u=8000, bins_v=8000,
        )
        for comp in ('Ex', 'Ey', 'Ez'):
            rel = np.linalg.norm(foc_asr[comp] - foc_ref[comp]) / np.linalg.norm(foc_ref[comp])
            self.assertLess(rel, 5e-3)

    def test_semi_analytical_caustic_and_wave_api_integration(self):
        lam_nm = 532.0
        lam_mm = lam_nm * 1e-6
        k = 2.0 * math.pi / lam_mm
        nx = 128
        dx = 0.025
        xg, yg = grid_axes(nx, nx, dx, dx)
        xx, yy = np.meshgrid(xg, yg)
        w_in = 0.5
        f_mm = 50.0
        U_lens = np.exp(-(xx ** 2 + yy ** 2) / (w_in ** 2)) * np.exp(-0.5j * k * (xx ** 2 + yy ** 2) / f_mm)
        q0 = -1j * (math.pi * w_in ** 2 / lam_mm)
        q1 = 1.0 / (1.0 / q0 - 1.0 / f_mm)

        # Pre-focus (25mm), exact focal caustic (50mm), and post-focus with -pi Gouy phase flip (100mm)
        for z_mm, out_dx in ((25.0, 0.015), (50.0, 0.002), (100.0, 0.025)):
            sa = propagate_semi_analytical(U_lens, dx, dx, z_mm, lam_nm, out_nx=96, out_ny=96, out_dx_mm=out_dx, out_dy_mm=out_dx)
            q2 = q1 + z_mm
            uu, vv = np.meshgrid(sa['u_mm'], sa['v_mm'])
            gp = (2.0 * math.pi) * ((z_mm / lam_mm) % 1.0)
            U_abcd = (q1 / q2) * np.exp(1j * gp) * np.exp(0.5j * k * (uu ** 2 + vv ** 2) / q2)
            rel_err = np.linalg.norm(sa['field'] - U_abcd) / np.linalg.norm(U_abcd)
            self.assertLess(rel_err, 2e-3)
            self.assertAlmostEqual(sa['output_power'] / sa['input_power'], 1.0, places=3)

        # Execute via ope-wave-v1 API with non-power-of-two output grid and tilted ASR stage
        wave_doc = dict(
            schema='ope-wave-v1',
            lambda_nm=632.8,
            index=1.0,
            grid=dict(nx=64, ny=64, dx_mm=0.02, dy_mm=0.02),
            source=dict(kind='gaussian', waist_x_mm=0.25, waist_y_mm=0.25, power=1.0, normalization='unit_power'),
            stages=[
                dict(id='s1', type='lens', focal_x_mm=40.0, focal_y_mm=40.0),
                dict(id='s2', type='propagate', method='sa_asm', z_mm=40.0, out_nx=80, out_ny=80, out_dx_mm=0.002, out_dy_mm=0.002),
                dict(id='s3', type='propagate', method='asr', z_mm=0.5, tilt_deg=[0.0, 30.0, 0.0], out_nx=60, out_ny=60, out_dx_mm=0.004, out_dy_mm=0.004),
            ],
        )
        w_res = execute('wave', wave_doc, {'detail': 'field'})
        self.assertEqual(w_res['grid']['nx'], 60)
        self.assertGreater(w_res['metrics']['power'], 0.75)

    def test_unified_field_tracing_caustics_maslov_tilted_sensor_and_handoff(self):
        # 1) Focusing onto 35-deg tilted sensor right at caustic: strict 'coherent' rejects, 'field_trace' succeeds via debye_vector_asr
        m_tilt = examples('focusing_tilted_sensor', fmt='model')
        with self.assertRaises(ValueError):
            execute('trace', m_tilt, {'detail': 'summary', 'jones_uv': [[1, 0], [0, 0]], 'spatial_coherence': 'coherent'})
        res_tilt = execute('trace', m_tilt, {'detail': 'summary', 'spatial_coherence': 'field_trace'})
        row_t = res_tilt['interference'][0]
        self.assertEqual(row_t['channel_operators'][0]['operator'], 'debye_vector_asr')
        self.assertGreater(row_t['coherent_total_power'], 0.70)

        # 2) Keplerian 2x beam expander with 3 monitors (MON_IN, MON_FOCUS at caustic, CCD_OUT after caustic with Maslov=2)
        m_kep = examples('keplerian_expander', fmt='model')
        res_kep = execute('trace', m_kep, {'detail': 'summary', 'spatial_coherence': 'field_trace'})
        by_det = {r['detector_id']: r for r in res_kep['interference']}
        self.assertIn('MON_IN', by_det)
        self.assertIn('MON_FOCUS', by_det)
        self.assertIn('CCD_OUT', by_det)
        self.assertTrue(by_det['MON_FOCUS']['channel_operators'][0]['caustic_switched'])
        self.assertEqual(by_det['CCD_OUT']['channel_operators'][0]['upstream_maslov'], 2)
        foc_img = np.asarray(by_det['MON_FOCUS']['pixel_power'])
        cy, cx = foc_img.shape[0] // 2, foc_img.shape[1] // 2
        self.assertGreater(foc_img[cy, cx] / max(foc_img[0, 0], 1e-30), 1e3)

        # 3) Fresnel circular aperture diffraction bench -> vector_asr produces central Fresnel modulation
        m_fres = examples('fresnel_aperture_bench', fmt='model')
        res_fres = execute('trace', m_fres, {'detail': 'summary', 'spatial_coherence': 'field_trace'})
        self.assertEqual(res_fres['interference'][0]['channel_operators'][0]['operator'], 'vector_asr')
        self.assertGreater(res_fres['interference'][0]['coherent_total_power'], 0.05)

        # 4) Handoff preservation + ASR/auto extension:
        # Strict geometric_pupil still rejects tilted detector (>0.1 rad), while mode='auto' & mode='asr' succeed!
        s_raw = examples('singlet')  # ope-scene-v03 dict with components + source
        s_tilt = copy.deepcopy(s_raw)
        det_comp = next(c for c in s_tilt['components'] if c['type'] == 'detector')
        det_comp['rotation'] = [0.0, 25.0, 0.0]
        s_tilt['source'].update(divergence_x_mrad=0.0, divergence_y_mrad=0.0, wavelength_count=1)
        s_tilt['wave'] = dict(
            schema='ope-wave-v1',
            lambda_nm=s_tilt['source']['lambda_nm'],
            index=1.0,
            grid=dict(nx=32, ny=32, dx_mm=0.1, dy_mm=0.1),
            source=dict(kind='plane', power=1.0, normalization='unit_power'),
            handoff=dict(mode='geometric_pupil', target_id=det_comp['id'], seed_samples=9),
            stages=[],
        )
        with self.assertRaises(ValueError):
            compute_handoff(s_tilt)
        s_tilt['wave']['handoff']['mode'] = 'auto'
        ho_res = compute_handoff(s_tilt)
        self.assertEqual(ho_res['handoff']['method'], 'asr_field_trace_handoff')
        self.assertGreater(ho_res['metrics']['power'], 0.0)

    def test_agent_cli_inspect_render_error_hints_and_mcp_server(self):
        caps = capabilities(summary=True)
        self.assertIn('inspect', caps['operations'])
        self.assertIn('render', caps['operations'])
        self.assertGreaterEqual(len(caps['model_examples']), 9)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            model_file = tmp_p / 'kep.ope.json'
            out_dir = tmp_p / 'inspect_out'

            # 1) Generate template via CLI
            buf_out = io.StringIO()
            with contextlib.redirect_stdout(buf_out):
                rc = cli_main(['examples', 'keplerian_expander', '--format', 'model', '--out', str(model_file)])
            self.assertEqual(rc, 0)
            self.assertTrue(model_file.exists())

            # 2) One-shot CLI inspect -> report.md + PNG plots
            buf_out = io.StringIO()
            with contextlib.redirect_stdout(buf_out):
                rc = cli_main(['inspect', str(model_file), '--coherence', 'field_trace', '--out-dir', str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / 'report.md').exists())
            self.assertTrue((out_dir / 'dashboard.png').exists())
            self.assertTrue((out_dir / 'layout.png').exists())
            self.assertTrue((out_dir / 'detector_MON_FOCUS.png').exists())
            # Check valid PNG signature
            self.assertEqual((out_dir / 'dashboard.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')

            # 3) Standalone CLI render on singlet performance
            sing_file = tmp_p / 'singlet.ope.json'
            perf_file = tmp_p / 'perf.json'
            perf_png = tmp_p / 'perf.png'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(['examples', 'singlet', '--format', 'model', '--out', str(sing_file)]), 0)
                self.assertEqual(cli_main(['performance', str(sing_file), '--out', str(perf_file)]), 0)
                self.assertEqual(cli_main(['render', str(perf_file), '--out', str(perf_png)]), 0)
            self.assertEqual(perf_png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')

            # 4) Self-healing error hints on @ID typo
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_err = cli_main(['patch', str(model_file), '--set', '/elements/@WRONG_ID/enabled=false', '--out', str(tmp_p / 'bad.json')])
            self.assertEqual(rc_err, 2)
            err_json = json.loads(err_buf.getvalue())
            self.assertFalse(err_json['ok'])
            self.assertIn('hint', err_json['error'])
            self.assertIn('L1', err_json['error']['available_element_ids'])

            # 5) STDIO MCP Server roundtrip (both newline-delimited JSON-RPC and Content-Length framing!)
            mcp_out_dir = tmp_p / 'mcp_inspect'
            mcp_model = tmp_p / 'mcp_tilt.ope.json'
            requests = [
                {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2024-11-05'}},
                {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
                {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
                {
                    'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                    'params': {'name': 'ope_create_from_template', 'arguments': {'template_id': 'focusing_tilted_sensor', 'out_path': str(mcp_model)}},
                },
                {
                    'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call',
                    'params': {'name': 'ope_inspect_system', 'arguments': {'input_path': str(mcp_model), 'out_dir': str(mcp_out_dir), 'coherence': 'field_trace'}},
                },
            ]
            stdin_bytes = b''.join((json.dumps(r) + '\n').encode('utf-8') for r in requests)
            stdout_buf = io.BytesIO()
            self.assertEqual(serve_stdio(io.BytesIO(stdin_bytes), stdout_buf), 0)
            responses = [json.loads(line) for line in stdout_buf.getvalue().decode('utf-8').splitlines() if line.strip()]
            self.assertEqual([r['id'] for r in responses], [1, 2, 3, 4])
            self.assertGreaterEqual(len(responses[1]['result']['tools']), 8)
            self.assertFalse(responses[3]['result']['isError'])
            self.assertTrue((mcp_out_dir / 'dashboard.png').exists())

            # Content-Length framing check
            ping_raw = json.dumps({'jsonrpc': '2.0', 'id': 99, 'method': 'ping'}).encode('utf-8')
            cl_in = io.BytesIO(f'Content-Length: {len(ping_raw)}\r\n\r\n'.encode('ascii') + ping_raw)
            cl_out = io.BytesIO()
            self.assertEqual(serve_stdio(cl_in, cl_out), 0)
            cl_resp = cl_out.getvalue()
            self.assertTrue(cl_resp.startswith(b'Content-Length:'))
            self.assertEqual(json.loads(cl_resp.split(b'\r\n\r\n', 1)[1].decode('utf-8'))['id'], 99)


if __name__ == '__main__':
    unittest.main()
