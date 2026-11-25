"""Regression tests for virtual propagation, 3D/Zemax interchange, audit fixes, and CLI post-processing."""
import contextlib
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from ope_optics.api import capabilities, examples, execute
from ope_optics.cli import main as cli_main
from ope_optics.display_geometry import native_medium_envelopes
from ope_optics.exchange_model import from_model, to_model
from ope_optics.execution import recorded
from ope_optics.exports import export_csv
from ope_optics.interchange import from_ope, to_ope, validate as validate_exchange
from ope_optics.io import system_from_dict
from ope_optics.models import Rays
from ope_optics.native_compile import compile_model
from ope_optics.optical_model import native_document, normalize as normalize_model
from ope_optics.postprocess import format_csv, format_markdown, guide_data, postprocess_result
from ope_optics.propagation import trace_model, trace_sequential_system
from ope_optics.pupil_state import PupilState, limiting_aperture
from ope_optics.zemax import check_build, common_reference_opd, compare


def _virtual_slab_model(*, radius_mm=0., conic=0., asphere=None):
    base = examples('singlet', fmt='model')
    base['illumination'].update(
        kind='finite', sampling='grid', shape='circle', width_mm=2., height_mm=2.,
        samples_x=3, samples_y=3, lambda_nm=632.955, span_pm=0, wavelength_count=1,
        wavelengths_nm=[632.955], wavelength_weights=[1.],
        fields=[dict(id='axis', name='axis', offset_mm=[0., 0., 0.], tilt_deg=[-2.0, 0.], weight=1.)],
    )
    base['media']['fused'] = dict(name='Fused Silica', model='constant', index=1.5)
    iface = lambda sid, pos, kind, before, after, r=0., k=0., asp=None, virt=False: dict(
        id=sid, name=sid, type='interface', enabled=True, position_mm=pos, rotation_deg=[0., 0., 0.],
        parameters=dict(
            geometry=dict(profile='conic', radius_mm=r, conic=k, asphere=list(asp or [])),
            aperture=dict(shape='circle', width_mm=50., height_mm=50., inner_mm=0.),
            interaction=dict(kind=kind, phase_radius_mm=1., phase_coeff_nm=[], grooves_mm=600., order=1,
                             groove_angle_deg=90., medium_before=before, medium_after=after,
                             virtual_propagation=virt, grating_mode='reflection', diffraction_efficiency=1.),
            detector=dict(pixels_x=64, pixels_y=64),
        ),
    )
    # Enter slab at z=10, step forward +50 to S_ref (z=60), then step -20 virtually to S_out (z=40) and exit to ambient.
    base['elements'] = [
        iface('S_in', [0., 0., 10.], 'refract', 'ambient', 'fused'),
        iface('S_ref', [0., 0., 60.], 'reference', 'fused', 'fused'),
        iface('S_out', [0., 0., 40.], 'refract', 'fused', 'ambient', r=radius_mm, k=conic, asp=asphere, virt=True),
        iface('DET', [0., 0., 80.], 'detector', 'ambient', 'ambient'),
    ]
    base['analysis']['detector_id'] = 'DET'
    return normalize_model(base)


class VirtualAndInterchangeTest(unittest.TestCase):
    def test_signed_virtual_propagation_slab_and_coherent_field(self):
        model = _virtual_slab_model()
        doc = native_document(model)
        self.assertEqual(doc.get('virtual_surfaces'), ['S_out'])
        sys_obj = system_from_dict(doc)
        th = math.radians(2.0)
        k_in = np.array([[0., math.sin(th), math.cos(th)]])
        rays = Rays(np.array([[0., 0., 0.]]), k_in)
        traced = trace_sequential_system(sys_obj, rays, virtual_ids=('S_out',), history=True, strict=True)
        self.assertTrue(bool(traced.valid[0]))
        # Snell in glass n=1.5 -> sin(th_g) = sin(2 deg) / 1.5
        sg = math.sin(th) / 1.5
        cg = math.sqrt(1. - sg * sg)
        # S_in at z=10 (t_in = 10/cos(th)), S_ref does not advance state; S_out at z=40 from S_in is +30 mm along z
        t_in = 10.0 / math.cos(th)
        y_in = k_in[0, 1] * t_in
        t_slab = 30.0 / cg
        y_out = y_in + sg * t_slab
        t_det = 40.0 / math.cos(th)
        y_det = y_out + k_in[0, 1] * t_det
        expected_opl = t_in + 1.5 * t_slab + t_det
        self.assertAlmostEqual(float(traced.position_mm[0, 1]), y_det, places=12)
        self.assertAlmostEqual(float(traced.direction[0, 1]), k_in[0, 1], places=13)
        self.assertAlmostEqual(float(traced.opl_mm[0]), expected_opl, places=12)
        # Ensure S_ref record is virtual while S_out marks virtual_step
        self.assertTrue(traced.history[1].get('virtual'))
        self.assertTrue(traced.history[2].get('virtual_step'))
        # Trace full OPE model including Jones polarized field across negative virtual step (3x3 circle has 5 rays)
        out = trace_model(model, detail='hits', jones_uv=[[1., 0.], [0., 0.]])
        self.assertEqual(len(out['hits']), 5)
        self.assertTrue(all(h['opl_mm'] is not None and h.get('field') is not None for h in out['hits']))

    def test_curved_virtual_surface_and_zero_gap_transition(self):
        curved = _virtual_slab_model(radius_mm=200.0, conic=-1.0, asphere=[1e-6])
        sys_obj = system_from_dict(native_document(curved))
        rays = Rays(np.array([[1., 2., 0.]]), np.array([[0., 0., 1.]]))
        # Compare S_out hit directly against analytical sag at (1, 2)
        traced = trace_sequential_system(sys_obj, rays, virtual_ids=('S_out',), history=True, strict=True)
        self.assertTrue(bool(traced.valid[0]))
        r2 = 1.0 ** 2 + 2.0 ** 2
        c = 1.0 / 200.0
        sag = (c * r2) / (1.0 + math.sqrt(max(0.0, 1.0 - (1.0 + (-1.0)) * c * c * r2))) + 1e-6 * (r2 ** 2)
        self.assertAlmostEqual(float(traced.history[2]['position_mm'][0, 2]), 40.0 + sag, places=11)
        # Zero-gap stop colocated with refracting front surface
        zg = examples('singlet', fmt='model')
        zg['elements'][0]['position_mm'] = [0., 0., 150.]
        res = execute('trace', zg, {'detail': 'hits'})
        self.assertEqual(res['counts']['received'], 138)

    def test_folded_mirror_3d_interchange_roundtrip_and_multiwave_project(self):
        folded = examples('folded_mirror', fmt='model')
        ex = from_ope(folded, stop_id='M1')
        self.assertEqual(ex['configuration']['field_type'], 'Angle')
        self.assertAlmostEqual(float(ex['configuration']['fields'][0]['y']), 0.0, places=12)
        self.assertEqual(ex['rows'][1]['role'], 'mirror')
        self.assertEqual(ex['rows'][1]['parity'], -1)
        # Reconstruct to model and verify 3D pose preserved and all 197 circle-grid rays hit CCD
        restored = to_model(ex, launch_z_mm=-10., beam_diameter_mm=10.)
        tr = trace_model(restored, detail='hits')
        self.assertEqual(len(tr['hits']), 197)
        # Simulate OpticStudio setting M1 as GCR (rel rigid transform invariant)
        shifted = validate_exchange(json.loads(json.dumps(ex)))
        shifted['rows'][0]['position_mm'] = [0., 0., 0.]
        shifted['rows'][0]['rotation_deg'] = [-45., 0., 0.]
        shifted['rows'][1]['position_mm'] = [0., 0., 0.]
        shifted['rows'][1]['rotation_deg'] = [0., 0., 0.]
        shifted['rows'][2]['position_mm'] = [0., 70.71067811865476, -70.71067811865476]
        shifted['rows'][2]['rotation_deg'] = [-135., 0., 0.]
        check_build(ex, shifted)
        # Multi-wavelength -> project
        ex2 = json.loads(json.dumps(ex))
        ex2['wavelengths_nm'] = ['532.0', '632.8']
        for row in ex2['rows']:
            row['indices_after'] = [row['indices_after'][0], row['indices_after'][0]]
        proj = to_model(ex2, launch_z_mm=-10., beam_diameter_mm=10., all_wavelengths=True)
        self.assertEqual(proj['schema'], 'ope-optical-project-v1')
        self.assertEqual(len(proj['models']), 2)

    def test_opd_reference_odd_mirror_sign_and_recheck_wavelength(self):
        # Verify signed ExitPupil sphere intersection matches negative and positive d_pupil
        ex = dict(
            schema_version='ope-lens-exchange-v1', name='mirror',
            units=dict(length='mm', wavelength='nm', asphere='mm powers'),
            wavelengths_nm=['532.0', '632.8'],
            configuration=dict(stop_id='M1', aperture_type='EntrancePupilDiameter', aperture_value='20',
                               field_type='Angle', fields=[dict(x='0', y='0', weight='1')],
                               ray_aiming='Real', robust_ray_aiming=True),
            rows=[
                dict(number=0, id='OBJECT', role='object', surface_type='standard', radius_mm='0', conic='0',
                     even_coefficients=[], thickness_mm=None, semi_diameter_mm='0',
                     aperture=dict(shape='unbounded', width_mm='1', height_mm='1', inner_mm='0'), indices_after=['1', '1']),
                dict(number=1, id='IMG', role='image', surface_type='standard', radius_mm='0', conic='0',
                     even_coefficients=[], thickness_mm='0', semi_diameter_mm='15',
                     aperture=dict(shape='circle', width_mm='30', height_mm='30', inner_mm='0'),
                     indices_after=['1', '1'], parity=-1, position_mm=[0., 0., 0.], rotation_deg=[0., 0., 0.]),
            ],
            metadata=dict(native_reference_opd='ExitPupil', native_exit_pupil_position_from_image_mm=200.0, afocal_image_space=False),
        )
        lam_nm = 632.8
        samples = [
            dict(id=0, field=0, hx=0., hy=0., px=0., py=0., group='chief'),
            dict(id=1, field=0, hx=0., hy=0., px=1., py=0., group='grid'),
        ]
        # Ray 0 at (0,0,0), ray 1 at (10,0,0) both going along (0,0,1); d_pupil = -1 * 200 / (-1) = +200
        # Sphere t_0 = +200, t_1 = +sqrt(200^2 - 10^2) -> our = (t_1 - t_0)*1e6 < 0
        expected_opd_nm = (math.sqrt(200.0 ** 2 - 10.0 ** 2) - 200.0) * 1e6
        native = dict(
            native=np.array([[(0., 0., 0., 0., 0., -1., 0., 0, 0),
                              (10., 0., 0., 0., 0., -1., 0., 0, 0)]],
                            dtype=[('x_mm', 'f8'), ('y_mm', 'f8'), ('z_local_mm', 'f8'), ('L', 'f8'), ('M', 'f8'), ('N', 'f8'), ('opl_mm', 'f8'), ('error', 'i4'), ('vignette', 'i4')]),
            native_opd=np.array([(0, 0, 0.0), (0, 0, -expected_opd_nm / lam_nm)],
                                dtype=[('error', 'i4'), ('vignette', 'i4'), ('opd_waves', 'f8')]),
        )
        class Traced:
            position_mm = np.array([[0., 0., 0.], [10., 0., 0.]])
            direction = np.array([[0., 0., 1.], [0., 0., 1.]])
            opl_mm = np.array([0., 0.])
            valid = np.array([True, True])
        wf, _ = common_reference_opd(ex, samples, native, Traced(), wave_index=1)
        self.assertEqual(wf['status'], 'PASS')
        self.assertLess(wf['max_difference_nm'], 1e-9)

        # Verify recheck (reference=...) restores saved wavelength_nm index (wave=2 -> n=1.6, not wave=1 n=1.4)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'mw_cmp.json'
            ex_mw = json.loads(json.dumps(ex))
            ex_mw['configuration']['stop_id'] = 'G1'
            ex_mw['metadata']['native_exit_pupil_position_from_image_mm'] = -50.0
            ex_mw['rows'][1] = dict(
                number=1, id='G1', role='refract', surface_type='standard', radius_mm='0', conic='0',
                even_coefficients=[], thickness_mm='10', semi_diameter_mm='15',
                aperture=dict(shape='circle', width_mm='30', height_mm='30', inner_mm='0'),
                indices_after=['1.4', '1.6'], parity=1, position_mm=[0., 0., 0.], rotation_deg=[0., 0., 0.],
            )
            ex_mw['rows'].append(dict(
                number=2, id='DET', role='image', surface_type='standard', radius_mm='0', conic='0',
                even_coefficients=[], thickness_mm='0', semi_diameter_mm='15',
                aperture=dict(shape='circle', width_mm='30', height_mm='30', inner_mm='0'),
                indices_after=['1.4', '1.6'], parity=1, position_mm=[0., 0., 10.], rotation_deg=[0., 0., 0.],
            ))
            src_arr = np.array([(0, 1, 0., 0., 0., 0., 0., 1.)],
                               dtype=[('id', 'i4'), ('ok', 'i4'), ('x_mm', 'f8'), ('y_mm', 'f8'), ('z_mm', 'f8'), ('L', 'f8'), ('M', 'f8'), ('N', 'f8')])
            nat_arr = np.array([[(0., 0., 0., 0., 0., 1., 0., 0, 0)], [(0., 0., 0., 0., 0., 1., 16.0, 0, 0)]],
                               dtype=[('x_mm', 'f8'), ('y_mm', 'f8'), ('z_local_mm', 'f8'), ('L', 'f8'), ('M', 'f8'), ('N', 'f8'), ('opl_mm', 'f8'), ('error', 'i4'), ('vignette', 'i4')])
            opd_arr = np.array([(0, 0, 0.0)], dtype=[('error', 'i4'), ('vignette', 'i4'), ('opd_waves', 'f8')])
            np.savez_compressed(base.with_suffix('.npz'), native=nat_arr, sources=src_arr, native_opd=opd_arr,
                                sample_field=np.array([0]), sample_hxy=np.array([[0., 0.]]),
                                sample_pxy=np.array([[0., 0.]]), sample_group=np.array(['chief']))
            base.with_suffix('.exchange.json').write_text(json.dumps(ex_mw), encoding='utf-8')
            base.with_suffix('.ope.json').write_text('{}', encoding='utf-8')
            hashes = {s: hashlib.sha256(base.with_suffix(s).read_bytes()).hexdigest() for s in ('.npz', '.exchange.json', '.ope.json')}
            base.write_text(json.dumps(dict(
                model_file='mw.zmx', wavelength_nm=632.8, config=None,
                sampling=dict(grid=1, fraction=0.95, rim=0),
                provenance=dict(adapter_sha256='x', native_version='25.2.0', model_sha256='y', result_files_sha256=hashes),
            )), encoding='utf-8')
            recheck_out = Path(tmp) / 'mw_recheck.json'
            res_r = compare('mw.zmx', out=recheck_out, reference=base)
            self.assertEqual(res_r['status'], 'PASS')
            self.assertLess(res_r['max_opl_mm'], 1e-12)


class AuditFixesTest(unittest.TestCase):
    def test_interface_model_accepts_explicit_tracing_sequence(self):
        m = examples('folded_mirror', fmt='model')
        m['tracing']['sequence'] = [dict(surface_id='M1', interaction='mirror'), dict(surface_id='CCD', interaction='detector')]
        sys_obj, _ = compile_model(m)
        self.assertEqual([s.id for s in sys_obj.surfaces], ['M1', 'CCD'])
        res = execute('trace', m, {'detail': 'hits'})
        self.assertEqual(res['counts']['received'], 81)

    def test_display_geometry_closes_refract_to_mirror_and_skips_virtual(self):
        model = _virtual_slab_model()
        # Add mirror inside fused silica before virtual exit
        mirror = json.loads(json.dumps(model['elements'][1]))
        mirror.update(id='M_INT', name='M_INT', position_mm=[0., 0., 50.])
        mirror['parameters']['interaction'].update(kind='mirror', medium_before='fused', medium_after='fused')
        model['elements'] = [model['elements'][0], mirror, model['elements'][2], model['elements'][3]]
        geo = execute('geometry', model)
        body_ids = [b['id'] for b in geo['frame']['model']['bodies']]
        self.assertIn('S_in__M_INT', body_ids)
        self.assertNotIn('M_INT__S_out', body_ids)

    def test_execution_recorded_keeps_non_compensate_options_and_pupil_defocus_90deg(self):
        @recorded('trace')
        def _fake(doc, options=None, progress=None):
            return dict(echo=options)
        out = _fake({'id': 'x'}, options={'detail': 'full'})
        self.assertEqual(out['execution']['request']['options']['detail'], 'full')

        ps = PupilState(
            field_id='axis', field_weight=1.0, wavelength_nm=532., wavelength_weight=1.0,
            xy_mm=np.array([[0., 0.]]), grid_indices=np.array([[0, 0]]), grid_axis_mm=np.array([0.]),
            valid=np.array([True]), image_position_mm=np.array([[0., -100., 50.]]),
            image_direction=np.array([[0., 1., 0.]]), pupil_position_mm=np.array([[1., -100., 50.]]),
            opl_at_pupil_mm=np.array([100.]), chief_image_mm=np.array([0., -100., 50.]),
            chief_direction=np.array([0., 1., 0.]), image_index=1.0,
            reference={}, pupil={}, source_type='collimated', image_normal=(0., 1., 0.),
        )
        moved = ps.defocus_center(5.0)
        np.testing.assert_allclose(moved, [0., -95., 50.], atol=1e-12)

        folded = examples('folded_mirror', fmt='model')
        s1_sys = system_from_dict(native_document(folded))
        folded['illumination'].update(kind='finite', sampling='grid', rotation=[0., 0., 0.], position=[0., 0., 0.])
        stop_el = json.loads(json.dumps(folded['elements'][0]))
        stop_el.update(id='STOP1', name='STOP1', position_mm=[0., 0., 20.], rotation_deg=[0., 0., 0.])
        stop_el['parameters']['interaction']['kind'] = 'stop'
        stop_el['parameters']['aperture'].update(width_mm=10., height_mm=10.)
        folded['elements'].insert(0, stop_el)
        s2_sys = system_from_dict(native_document(folded))
        self.assertEqual(limiting_aperture(s2_sys, folded['illumination']), 'STOP1')


class AgentCliTest(unittest.TestCase):
    def _run_cli(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(argv)
        return rc, buf.getvalue()

    def test_examples_all_trace_and_guide_capabilities_summary(self):
        rc, out = self._run_cli(['guide', '--format', 'markdown'])
        self.assertEqual(rc, 0)
        self.assertIn('ope-optical-model-v1', out)
        g = guide_data('zemax')
        self.assertEqual(g['schema'], 'ope-cli-guide-v1')
        summary = capabilities(summary=True)
        self.assertIn('ope-optical-model-v1', summary['authoritative_input'])
        self.assertIn('mirror', summary['element_types'])
        for name in ('singlet', 'splitter', 'folded_mirror', 'grating_littrow'):
            m = examples(name, fmt='model')
            res = execute('trace', m, {'detail': 'full'})
            pp = postprocess_result(res)
            self.assertGreater(pp['budget_audit']['detected_weight'], 0.5, msg=name)

    def test_id_patch_postprocess_interference_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            m_path = tmp_dir / 'folded.json'
            patched = tmp_dir / 'patched.json'
            trace_path = tmp_dir / 'trace.json'
            rc, _ = self._run_cli(['examples', 'folded_mirror', '--format', 'model', '--out', str(m_path)])
            self.assertEqual(rc, 0)
            rc, _ = self._run_cli(['patch', str(m_path), '--set', '/elements/@M1/parameters/geometry/radius_mm=-500', '--out', str(patched)])
            self.assertEqual(rc, 0)
            edited = json.loads(patched.read_text(encoding='utf-8'))
            self.assertEqual(edited['elements'][0]['parameters']['geometry']['radius_mm'], -500)
            rc, _ = self._run_cli(['trace', str(patched), '--detail', 'full', '--out', str(trace_path)])
            self.assertEqual(rc, 0)
            res = json.loads(trace_path.read_text(encoding='utf-8'))
            pp = postprocess_result(res)
            self.assertAlmostEqual(pp['budget_audit']['closure_error'], 0.0, places=12)
            g = pp['by_field_wavelength'][0]
            self.assertLessEqual(g['r50_mm'], g['r80_mm'])
            self.assertLessEqual(g['r80_mm'], g['r95_mm'])
            self.assertIsNotNone(g['chief_ray']['opl_mm'])
            self.assertIn('CCD', pp['routes'][0]['detectors'])
            md = format_markdown(pp)
            csv_by_group = format_csv(pp)
            self.assertIn('By Field & Wavelength', md)
            self.assertIn('chief_opl_mm', csv_by_group)
            self.assertIn('chief_opl_mm', export_csv(res, 'by_group'))
            self.assertIn('M1->CCD', export_csv(res, 'routes'))
            rc, md_out = self._run_cli(['postprocess', str(trace_path), '--format', 'markdown'])
            self.assertEqual(rc, 0)
            self.assertIn('# OPE Postprocess Summary', md_out)

        # Coherent two-beam interference visibility check
        m_coh = examples('splitter', fmt='model')
        m_coh['elements'][2]['position_mm'] = [0., 0., 120.]
        res_coh = execute('trace', m_coh, {'detail': 'hits', 'jones_uv': [[1., 0.], [0., 0.]]})
        pp_coh = postprocess_result(res_coh)
        self.assertTrue(len(pp_coh['interference']) >= 1)
        self.assertIn('fringe_visibility', pp_coh['interference'][0])


if __name__ == '__main__':
    unittest.main()
