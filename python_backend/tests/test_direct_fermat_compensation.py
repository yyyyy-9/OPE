import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from ope_optics.analysis import fixed_grid_wavefront, limiting_surface, paraxial_pupils, wavelength_system, _rays
from ope_optics.api import examples, execute
from ope_optics.wavefront_compensation import (
    bidirectional_backtrace_phase,
    compensate_wavefront,
    _zernike_basis_matrix,
)
from ope_optics.models import Aperture, Surface, System
from ope_optics.optical_model import normalize
from ope_optics.workflow import compensate, field_reference, prepare_document, safe_phase_plane, sample_grid


ROOT = Path(__file__).resolve().parents[2]
SINGLET_DOC = ROOT / 'python_backend' / 'examples' / 'sequential_singlet.json'


class DirectFermatCompensationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.singlet_raw = json.loads(SINGLET_DOC.read_text(encoding='utf-8'))

    def test_cli_accepts_direct_fermat_newton_and_warm_start_flags(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from ope_optics.cli import main
        path = str(SINGLET_DOC)
        for m in ('direct-fermat', 'direct-newton'):
            with patch('ope_optics.api_cli.calculation', return_value={'validated': True}) as call, redirect_stdout(StringIO()):
                self.assertEqual(main(['compensate', path, '--grid', '5', '--method', m]), 0)
                self.assertEqual(call.call_args.args[2], dict(grid_size=5, method=m))
        with patch('ope_optics.api_cli.calculation', return_value={'validated': True}) as call, redirect_stdout(StringIO()):
            self.assertEqual(main(['compensate', path, '--grid', '5', '--method', 'torch-lbfgs', '--warm-start']), 0)
            self.assertEqual(call.call_args.args[2], dict(grid_size=5, method='torch-lbfgs', warm_start=True))

    def test_direct_fermat_runs_without_importing_torch(self):
        doc_path = SINGLET_DOC
        code = (
            "import json, sys; "
            "from pathlib import Path; "
            "from ope_optics.workflow import compensate; "
            f"d = json.loads(Path(r'{doc_path}').read_text(encoding='utf-8')); "
            "r = compensate(d, {'grid_size': 7, 'method': 'direct-newton', 'max_iterations': 4}); "
            "assert 'torch' not in sys.modules, 'torch must not be imported for direct-newton'; "
            "assert r['backend'] == 'numpy-cpu-float64'; "
            "print(f'{r[\"objective_after_nm2\"]:.6f}')"
        )
        env = dict(os.environ)
        env['PYTHONPATH'] = str(ROOT / 'python_backend' / 'src')
        proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True, env=env)
        self.assertGreaterEqual(float(proc.stdout.strip()), 0.0)

    def test_wavefront_direct_fermat_phase_and_zernike_sag_on_lens_and_tilted_mirror(self):
        # 1) Multi-field singlet lens: both phase plate AND freeform zernike_sag on L1_front
        m = examples('singlet', fmt='model')
        m['illumination']['fields'] = [
            dict(id='axis', name='0 mm', offset_mm=[0.0, 0.0, 0.0], tilt_deg=[0.0, 0.0], weight=1.0),
            dict(id='off_1mm', name='1 mm', offset_mm=[0.0, 1.0, 0.0], tilt_deg=[0.0, 0.0], weight=1.0),
        ]
        m['illumination']['cone_half_angle_rad'] = 0.06

        c_ph_dir = compensate_wavefront(m, dict(
            actuator='phase', method='direct-newton', zernike_terms=16, grid_size=11, max_iterations=6, regularization=1e-9,
        ))
        c_ph_ad = compensate_wavefront(m, dict(
            actuator='phase', method='torch-lbfgs', warm_start=True, zernike_terms=16, grid_size=11, max_iterations=25, regularization=1e-9,
        ))
        self.assertEqual(c_ph_dir['backend'], 'numpy-cpu-float64')
        self.assertAlmostEqual(c_ph_dir['rms_after_nm'], c_ph_ad['rms_after_nm'], delta=5e-3)
        self.assertLess(c_ph_dir['rms_after_nm'], c_ph_dir['rms_before_nm'] * 0.25)

        m_onaxis = copy.deepcopy(m)
        m_onaxis['illumination']['fields'] = m_onaxis['illumination']['fields'][:1]
        c_sag_dir = execute('compensate', m_onaxis, dict(
            actuator='zernike_sag', surface_id='L1_front', method='direct-newton',
            zernike_terms=9, grid_size=11, max_iterations=6, regularization=1e-10,
        ))
        self.assertEqual(c_sag_dir['backend'], 'numpy-cpu-float64')
        self.assertLess(c_sag_dir['rms_after_nm'], 0.2)
        self.assertIsNotNone(c_sag_dir['compensated_model'])

        # 2) Zernike sag compensation on L1_back with induced astigmatism on L1_front
        mm = examples('singlet', fmt='model')
        mm = normalize(mm)
        for el in mm['elements']:
            if el['id'] == 'L1_front':
                el['parameters']['geometry']['profile'] = 'zernike'
                el['parameters']['geometry']['zernike_indexing'] = 'fringe'
                el['parameters']['geometry']['zernike_radius_mm'] = 10.0
                el['parameters']['geometry']['zernike_coeff_mm'] = [0.0, 0.0, 0.0, 0.0, 0.0004]
        mm['illumination']['fields'] = [dict(id='axis', name='0 mm', offset_mm=[0.0, 0.0, 0.0], tilt_deg=[0.0, 0.0], weight=1.0)]
        mm['illumination']['cone_half_angle_rad'] = 0.05
        c_back = compensate_wavefront(mm, dict(
            actuator='zernike_sag', surface_id='L1_back', method='direct-newton',
            zernike_terms=9, grid_size=11, max_iterations=6, regularization=1e-10,
        ))
        self.assertLess(c_back['rms_after_nm'], 0.1)

    def test_bidirectional_backtrace_exact_single_field_on_singlet(self):
        doc, base = prepare_document(self.singlet_raw)
        cfg = doc['analysis']
        base = wavelength_system(base, cfg['wavelengths_nm'][0], doc.get('dispersion'))
        stop = cfg.get('stop_id') or limiting_surface(base, doc['fields'][0]['origin_mm'][2])
        pupil = paraxial_pupils(base, stop)
        stop_z = next(s.origin_mm[2] for s in base.surfaces if s.id == stop)
        # Insert planar phase surface immediately after stop in homogeneous ambient space
        stop_idx = [s.id for s in base.surfaces].index(stop)
        z_ph = stop_z + 1.0
        r_ph = 0.5 * base.surfaces[stop_idx].aperture.width_mm * 1.2
        faces = list(base.surfaces)
        ps = Surface(
            'bt_phase', kind='phase', origin_mm=(0.0, 0.0, z_ph),
            n_before=base.surfaces[stop_idx].n_after, n_after=base.surfaces[stop_idx].n_after,
            aperture=Aperture(width_mm=2.0 * r_ph, height_mm=2.0 * r_ph),
            phase_radius_mm=r_ph,
        )
        faces.insert(stop_idx + 1, ps)
        sys_ph = System(tuple(faces), base.wavelength_nm, base.input_index)

        f0 = doc['fields'][0]
        center = field_reference(base, f0, pupil)
        xy, _, _ = sample_grid(9, pupil['exit_radius_mm'], cfg['pupil_fraction'])
        wf = fixed_grid_wavefront(base, f0['origin_mm'], xy, pupil['exit_z_mm'], center)
        rays_f = _rays(f0['origin_mm'], wf['aiming_slopes'])
        r_ref = abs(float(pupil['exit_z_mm'] - base.surfaces[-1].origin_mm[2]))

        bt = bidirectional_backtrace_phase(
            sys_ph, f0['origin_mm'], center, 'bt_phase', rays_f,
            zernike_terms=16, zernike_indexing='fringe', norm_radius_mm=r_ph,
            ref_radius_mm=r_ref,
        )
        self.assertLess(bt['max_backward_aim_error_mm'], 1e-9)
        self.assertLess(bt['snell_gradient_rms_rad'], 1e-6)
        self.assertLess(bt['after_rms_nm'], bt['before_rms_nm'] * 0.05)
        # Bug 1 regression: basis_projection_rms_nm must match independent piston-removed RMS exactly!
        hxy = np.asarray(bt['hit_xy_mm'], dtype=np.float64)
        B = _zernike_basis_matrix(hxy[:, 0], hxy[:, 1], 16, r_ph, 'fringe')
        c = np.asarray(bt['coeff_nm'], dtype=np.float64)
        diff = (B[:, 1:] @ c[1:]) - np.asarray(bt['exact_phi_nm'], dtype=np.float64)
        diff -= float(np.mean(diff))
        indep_rms = float(np.sqrt(np.mean(diff ** 2)))
        self.assertAlmostEqual(bt['basis_projection_rms_nm'], indep_rms, places=10)
        self.assertLess(bt['basis_projection_rms_nm'], bt['before_rms_nm'] * 0.05)

    def test_direct_newton_honest_convergence_status_in_both_paths(self):
        """honest convergence, monotone descent, and valid compensated_model."""
        for budget in (1, 2):
            r_wf = compensate(self.singlet_raw, {'grid_size': 9, 'method': 'direct-newton', 'max_iterations': budget})
            self.assertEqual(r_wf['optimizer']['termination'], 'iteration_budget')
            self.assertGreater(r_wf['convergence']['last_step_nm'], r_wf['convergence']['tolerance'])
            self.assertFalse(r_wf['converged'])
            self.assertFalse(r_wf['convergence']['converged'])
            self.assertFalse(r_wf['optimizer']['gradient_converged'])
        r_wf_ok = compensate(self.singlet_raw, {'grid_size': 9, 'method': 'direct-newton', 'max_iterations': 6})
        self.assertTrue(r_wf_ok['converged'])
        self.assertEqual(r_wf_ok['optimizer']['termination'], 'fixed_point_tolerance')
        self.assertLessEqual(r_wf_ok['convergence']['last_step_nm'], r_wf_ok['convergence']['tolerance'])
        # legacy workflow.compensate must ALWAYS emit a valid, immediately retraceable compensated_model
        self.assertIsNotNone(r_wf_ok['compensated_model'])
        perf_legacy = execute('performance', r_wf_ok['compensated_model'], dict(grid_size=9, fft_size=64))
        self.assertEqual(len(perf_legacy['analyses']), len(self.singlet_raw['analysis']['field_y_mm']))

        # Same check in generalized wavefront compensation path (zernike_sag with max_iterations=1)
        m = examples('singlet', fmt='model')
        r_wf2 = compensate_wavefront(m, dict(
            actuator='zernike_sag', surface_id='L1_front', method='direct-newton',
            zernike_terms=9, grid_size=9, max_iterations=1, regularization=1e-9,
        ))
        self.assertEqual(r_wf2['optimizer']['termination'], 'iteration_budget')
        self.assertGreater(r_wf2['convergence']['last_step_nm'], r_wf2['convergence']['tolerance'])
        self.assertFalse(r_wf2['converged'])
        self.assertFalse(r_wf2['convergence']['converged'])
        for k in ('convergence', 'optimizer', 'actuator', 'rms_before_nm', 'rms_after_nm', 'fields', 'held_out', 'linear_comparison', 'compensated_model'):
            self.assertIn(k, r_wf2)

        # strongly nonlinear 16-term phase on curved-stop singlet must NEVER worsen zero baseline!
        r_16 = compensate_wavefront(self.singlet_raw, dict(
            actuator='phase', method='direct-newton', zernike_terms=16, grid_size=11, max_iterations=35, regularization=1e-8,
        ))
        self.assertLess(r_16['rms_after_nm'], r_16['rms_before_nm'])
        self.assertLessEqual(r_16['objective_after_nm2'], r_16['objective_before_nm2'])

        # bidirectional with freeze_piston_tilt=True must report metrics matching applied masked coefficients
        r_bt_f = compensate_wavefront(self.singlet_raw, dict(
            actuator='phase', method='bidirectional', field_index=1, freeze_piston_tilt=True, zernike_terms=16, grid_size=9,
        ))
        self.assertTrue(r_bt_f['bidirectional_metrics']['freeze_piston_tilt_applied'])
        # Independently trace the written plate. Removing tilt can shift the chief
        # intercept, so a moving chief is not a check on the fixed-target sphere.
        from ope_optics.io import system_from_dict
        from ope_optics.optical_model import native_document
        from ope_optics.pupil_state import _aim_3d_stop
        m = r_bt_f['compensated_model']
        system = system_from_dict(native_document(m))
        source = m['illumination']
        xy = np.asarray(r_bt_f['fields'][1]['pupil_xy_mm'])
        trace, _, _, _ = _aim_3d_stop(system,source,source['fields'][1],r_bt_f['stop_id'],xy)
        bm = r_bt_f['bidirectional_metrics']
        self.assertTrue(trace.valid.all())
        delta = trace.position_mm - bm['target_mm']
        along = np.sum(delta*trace.direction,axis=1)
        c = np.sum(delta**2,axis=1)-bm['reference_radius_mm']**2
        path = trace.opl_mm - trace.output_index*(along+np.sqrt(along**2-c))
        self.assertAlmostEqual(bm['after_rms_nm'],np.std(path)*1e6,delta=1e-5)
        self.assertAlmostEqual(bm['after_image_plane_spot_rms_um'],
                               np.sqrt(np.mean(np.sum(delta[:,:2]**2,axis=1)))*1e3,places=7)
        self.assertAlmostEqual(bm['after_closest_approach_rms_um'],
                               np.sqrt(np.mean(np.sum(np.cross(delta,trace.direction)**2,axis=1)))*1e3,places=7)
        perf = execute('performance',m)
        self.assertAlmostEqual(r_bt_f['fields'][1]['after_rms_nm'],
                               perf['analyses'][1]['wavefront']['rms_nm'],delta=1e-5)

    def test_pupil_scope_survives_save_and_replay(self):
        for angle,scope,used in [(30,'illuminated',52),(40,'illuminated',69),(60,'illuminated',81),(30,'full',81)]:
            with self.subTest(angle=angle,scope=scope):
                m = examples('singlet',fmt='model')
                m['illumination']['cone_half_angle_rad'] = angle/1000
                r = execute('compensate',m,dict(grid_size=11,pupil_scope=scope))
                self.assertEqual(r['method'],'direct-newton')
                f = r['fields'][1]
                self.assertEqual(f['sampling']['used'],used)
                self.assertEqual(f['sampling']['requested'],81)
                saved = json.loads(json.dumps(r['compensated_model'],allow_nan=False))
                perf = execute('performance',saved)
                wave = perf['analyses'][1]['wavefront']
                self.assertEqual(sum(wave['valid']),used)
                self.assertEqual(np.asarray(wave['grid_indices'])[wave['valid']].tolist(),f['sampling']['grid_indices'])
                self.assertAlmostEqual(f['after_rms_nm'],wave['rms_nm'],delta=1e-6)
                if scope=='full':
                    self.assertEqual(f['sampling']['illuminated'],52)
                    override = execute('performance',saved,dict(pupil_scope='illuminated'))
                    self.assertEqual(sum(override['analyses'][1]['wavefront']['valid']),52)

    def test_source_field_index_and_tilted_receiver_metrics(self):
        from ope_optics.wavefront_compensation import _target_metrics
        # Receiver normal +X, transverse offset 3 mm, closest approach 2.4 mm.
        tr = dict(valid=[True],position_mm=[[2.,3.,4.]],direction=[[.8,.6,0.]],opl_mm=[1.],output_index=1.)
        v = _target_metrics(tr,np.array([2.,0.,4.]),np.array([1.,0.,0.]),10.)
        self.assertAlmostEqual(v['image_plane_spot_rms_um'],3000.)
        self.assertAlmostEqual(v['closest_approach_rms_um'],2400.)
        m = examples('singlet',fmt='model')
        r = execute('compensate',m,dict(method='bidirectional',field_index=1))
        self.assertEqual(r['bidirectional_metrics']['field_id'],m['illumination']['fields'][1]['id'])
        with self.assertRaisesRegex(ValueError,'positive-weight'):
            execute('compensate',m,dict(method='bidirectional',field_index=2))

    def test_cli_honors_surface_id_and_actuator_on_sequential_prescription_and_defaults_pytorch_free(self):
        """Bug 3 & default-method regression: sequential_singlet.json with actuator=zernike_sag & surface_id=front."""
        import tempfile
        from contextlib import redirect_stdout
        from io import StringIO
        from ope_optics.cli import main

        with tempfile.TemporaryDirectory() as td:
            out_sag = Path(td) / 'sag_comp.json'
            opts_file = Path(td) / 'opts.json'
            opts_file.write_text(json.dumps({
                'method': 'direct-newton',
                'actuator': 'zernike_sag',
                'surface_id': 'front',
                'zernike_terms': 9,
                'grid_size': 9,
            }), encoding='utf-8')
            with redirect_stdout(StringIO()):
                rc = main(['compensate', str(SINGLET_DOC), '--options-file', str(opts_file), '--out', str(out_sag), '--force'])
            self.assertEqual(rc, 0)
            res = json.loads(out_sag.read_text(encoding='utf-8'))
            self.assertEqual(res['actuator']['mode'], 'zernike_sag')
            self.assertEqual(res['actuator']['surface_id'], 'front')
            self.assertEqual(len(res['coeff_nm']), 9)
            self.assertIsNotNone(res['compensated_model'])
            front_el = next(e for e in res['compensated_model']['elements'] if e['id'] == 'front')
            self.assertEqual(front_el['parameters']['geometry']['profile'], 'zernike')
            self.assertEqual(len(front_el['parameters']['geometry']['zernike_coeff_mm']), 9)

            # Direct workflow.compensate must fail fast on ALL unsupported generalized options
            for bad_opt in (
                {'actuator': 'zernike_sag', 'surface_id': 'front', 'zernike_terms': 9},
                {'norm_radius_mm': 5.0},
                {'freeze_piston_tilt': True},
                {'pupil_fraction': 0.8},
                {'field_index': 1},
            ):
                with self.assertRaises(ValueError):
                    compensate(self.singlet_raw, bad_opt)

            # CLI default when --method omitted must default to PyTorch-free direct-newton
            out_def = Path(td) / 'default_comp.json'
            with redirect_stdout(StringIO()):
                rc_def = main(['compensate', str(SINGLET_DOC), '--grid', '5', '--out', str(out_def), '--force'])
            self.assertEqual(rc_def, 0)
            res_def = json.loads(out_def.read_text(encoding='utf-8'))
            self.assertEqual(res_def['method'], 'direct-newton')
            self.assertEqual(res_def['backend'], 'numpy-cpu-float64')

            # CLI --method bidirectional --field-index 0 works end-to-end
            out_bt = Path(td) / 'bt_comp.json'
            with redirect_stdout(StringIO()):
                rc_bt = main(['compensate', str(SINGLET_DOC), '--method', 'bidirectional', '--field-index', '0', '--grid', '9', '--out', str(out_bt), '--force'])
            self.assertEqual(rc_bt, 0)
            res_bt = json.loads(out_bt.read_text(encoding='utf-8'))
            self.assertEqual(res_bt['method'], 'bidirectional')
            self.assertTrue(res_bt['converged'])
            self.assertIn('bidirectional_metrics', res_bt)
            self.assertLess(res_bt['bidirectional_metrics']['max_backward_aim_error_mm'], 1e-8)
            self.assertLess(res_bt['bidirectional_metrics']['basis_projection_rms_nm'], res_bt['bidirectional_metrics']['before_rms_nm'] * 0.05)

    def test_mcp_compensate_writes_retraceable_model_for_both_phase_and_bidirectional(self):
        """MCP ope_compensate_wavefront writes real retraceable models for BOTH explicit-STOP and auto-STOP prescriptions."""
        import tempfile
        from ope_optics.mcp_server import WorkspacePolicy, _tool_compensate_wavefront

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pol = WorkspacePolicy(td_p)

            # A) Explicit STOP model (agent_singlet)
            src_m = examples('singlet', fmt='model')
            src_path = td_p / 'singlet_in.ope.json'
            src_path.write_text(json.dumps(src_m, indent=2), encoding='utf-8')
            perf_before = execute('performance', src_m, dict(grid_size=11, fft_size=64))
            rms_before = float(np.sqrt(np.mean([a['wavefront']['rms_nm'] ** 2 for a in perf_before['analyses']])))

            out_ph = td_p / 'singlet_phase_comp.ope.json'
            r_ph = _tool_compensate_wavefront(dict(
                input_path=str(src_path), out_model_path=str(out_ph),
                method='direct-newton', actuator='phase', zernike_terms=16, grid_size=11, force=True,
            ), pol, {})
            self.assertTrue(out_ph.is_file())
            self.assertTrue(Path(r_ph['out_model_path']).samefile(out_ph))
            self.assertIn('convergence', r_ph)
            self.assertIn('optimizer', r_ph)
            saved_ph = json.loads(out_ph.read_text(encoding='utf-8'))
            perf_after = execute('performance', saved_ph, dict(grid_size=11, fft_size=64))
            rms_after = float(np.sqrt(np.mean([a['wavefront']['rms_nm'] ** 2 for a in perf_after['analyses']])))
            self.assertLess(rms_after, rms_before * 0.35)

            out_bt = td_p / 'singlet_bt_comp.ope.json'
            r_bt = _tool_compensate_wavefront(dict(
                input_path=str(src_path), out_model_path=str(out_bt),
                method='bidirectional', field_index=0, actuator='phase', zernike_terms=16, grid_size=11, force=True,
            ), pol, {})
            self.assertTrue(out_bt.is_file())
            self.assertIn('bidirectional_metrics', r_bt)
            saved_bt = json.loads(out_bt.read_text(encoding='utf-8'))
            perf_bt = execute('performance', saved_bt, dict(grid_size=11, fft_size=64))
            f0_before = perf_before['analyses'][0]['wavefront']['rms_nm']
            f0_after = perf_bt['analyses'][0]['wavefront']['rms_nm']
            self.assertLess(f0_after, f0_before * 0.05)

            # B) Auto-STOP legacy prescription (sequential_singlet.json WITHOUT explicit stop_id!)
            seq_in = td_p / 'seq_singlet.json'
            seq_in.write_text(json.dumps(self.singlet_raw, indent=2), encoding='utf-8')
            out_seq_dn = td_p / 'seq_dn_16.ope.json'
            r_seq_dn = _tool_compensate_wavefront(dict(
                input_path=str(seq_in), out_model_path=str(out_seq_dn),
                method='direct-newton', actuator='phase', zernike_terms=16, grid_size=11, force=True,
            ), pol, {})
            self.assertTrue(out_seq_dn.is_file())
            saved_seq_dn = json.loads(out_seq_dn.read_text(encoding='utf-8'))
            perf_seq_dn = execute('performance', saved_seq_dn, dict(grid_size=11, fft_size=64))
            self.assertEqual(len(perf_seq_dn['analyses']), 3)

            out_seq_bt = td_p / 'seq_bt_16.ope.json'
            r_seq_bt = _tool_compensate_wavefront(dict(
                input_path=str(seq_in), out_model_path=str(out_seq_bt),
                method='bidirectional', field_index=0, actuator='phase', zernike_terms=16, grid_size=11, force=True,
            ), pol, {})
            self.assertTrue(out_seq_bt.is_file())
            saved_seq_bt = json.loads(out_seq_bt.read_text(encoding='utf-8'))
            perf_seq_bt = execute('performance', saved_seq_bt, dict(grid_size=11, fft_size=64))
            self.assertEqual(len(perf_seq_bt['analyses']), 3)
            self.assertLess(perf_seq_bt['analyses'][0]['wavefront']['rms_nm'], 10.0)


if __name__ == '__main__':
    unittest.main()
