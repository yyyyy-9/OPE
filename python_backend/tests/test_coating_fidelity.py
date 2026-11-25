"""Regression through the trace, exchange and agent entry points with independent optical references."""
import cmath
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ope_optics.api import examples
from ope_optics.exchange_cli import main as exchange
from ope_optics.exchange_model import from_model, to_model
from ope_optics.mcp_server import WorkspacePolicy, _call_tool
from ope_optics.propagation import trace_model
from ope_optics.zemax_file import build_zmx_text


COATING = dict(type='scalar', reflectance=.20, transmittance=.60, reflection_phase_rad=.70, transmission_phase_rad=.20)
JONES = [[1, 0], [0, 0]]


def singlet():
    model = examples('singlet', fmt='model')
    model['illumination'].update(kind='finite', width_mm=.01, height_mm=.01, samples_x=1, samples_y=1,
                                 field_type='angle', sampling='grid', fields=[{'id':'axis', 'tilt_deg':[0.,0.]}])
    model['elements'][1]['parameters']['interaction']['coating'] = dict(COATING)
    return model


def field_at_interface(hit):
    field_x = complex(hit['field']['re'][0], hit['field']['im'][0])
    phase = 2 * math.pi * hit['opl_mm'] / (hit['wavelength_nm'] * 1e-6)
    return field_x * cmath.exp(-1j * phase)


class CoatingPhysics(unittest.TestCase):
    def test_power_and_complex_field_in_both_modes_and_all_details(self):
        model = singlet()
        for mode in ('sequential','nonsequential'):
            model['mode'] = mode
            for detail in ('summary','hits','display','full'):
                for jones in (None, JONES):
                    with self.subTest(mode=mode,detail=detail,jones=jones):
                        trace = trace_model(model, detail=detail, jones_uv=jones)
                        budget = trace['budget']
                        self.assertAlmostEqual(budget['detected'], .576 if mode=='sequential' else .576*(1+.008+.008**2))
                        self.assertAlmostEqual(budget['absorbed'], .2 if mode=='sequential' else .2048387072)
                        self.assertAlmostEqual(sum(budget[k] for k in ('detected','absorbed','escaped','truncated','untraced_reflection','functional_rejection','error')), 1.)
                        if mode == 'nonsequential':
                            self.assertAlmostEqual(max(r['weight'] for r in trace['routes']), .576)
                        if detail != 'summary':
                            direct = max(trace['hits'], key=lambda h:h['weight'])
                            self.assertAlmostEqual(direct['weight'], .576)
                            if jones:
                                self.assertLess(abs(field_at_interface(direct) - math.sqrt(.576)*cmath.exp(.2j)), 3e-9)

    def test_specified_reflection_and_transmission_share_incident_absorption(self):
        model = singlet()
        back = copy.deepcopy(model['elements'][-1])
        back.update(id='return_detector',position_mm=[0.,0.,100.])
        model['elements'].append(back)
        def step(sid, action):
            return dict(surface_id=sid, interaction=action)
        model['tracing']['routes'] = [
            dict(id='R',sequence=[step('L1_front','reflect'),step('return_detector','detector')]),
            dict(id='T',sequence=[step('L1_front','refract'),step('L1_back','refract'),step('CCD','detector')])]
        trace = trace_model(model, detail='hits', jones_uv=JONES)
        by_path = {h['route_id']:h for h in trace['hits']}
        self.assertEqual(set(by_path), {'R','T'})
        for key, weight, phase in [('R',.20,.70),('T',.576,.20)]:
            self.assertAlmostEqual(by_path[key]['weight'], weight)
            self.assertLess(abs(field_at_interface(by_path[key]) - math.sqrt(weight)*cmath.exp(1j*phase)), 3e-9)
        self.assertAlmostEqual(trace['budget']['absorbed'], .20)

    def test_reverse_two_layer_absorber_matches_characteristic_matrix_at_two_wavelengths(self):
        model = singlet()
        model['illumination'].update(lambda_nm=530.,wavelengths_nm=[530.,610.],wavelength_weights=[.5,.5])
        model['elements'][1]['parameters']['interaction']['coating'] = {'type':'ideal_ar'}
        layers=[(1.38,0.,104.),(2.22,.14,64.)]
        model['elements'][2]['parameters']['interaction']['coating'] = dict(type='multilayer',
            layers=[dict(n=n,k=k,thickness_nm=d) for n,k,d in layers])
        for mode in ('sequential','nonsequential'):
            model['mode']=mode
            for detail in ('hits','full'):
                trace=trace_model(model,jones_uv=JONES,detail=detail)
                self.assertEqual(len(trace['hits']),2)
                for hit in trace['hits']:
                    wave=hit['wavelength_nm']
                    m=np.eye(2,dtype=complex)
                    for nr,ki,d in reversed(layers):
                        n=complex(nr,ki)
                        beta=2*math.pi*n*d/wave
                        c,s=cmath.cos(beta),-1j*cmath.sin(beta)
                        m=m@np.array([[c,s/n],[s*n,c]])
                    den=1.5*(m[0,0]+m[0,1])+m[1,0]+m[1,1]
                    t=2*math.sqrt(1.5)/den
                    self.assertAlmostEqual(hit['weight'],.5*abs(t)**2)
                    self.assertLess(abs(field_at_interface(hit)-t*math.sqrt(.5)), 3e-9)

    def test_coated_sheet_in_one_medium_retains_curvature_and_aperture(self):
        model=singlet()
        front=model['elements'][1]
        front['parameters']['interaction']['medium_after']='ambient'
        model['elements'].pop(2)
        model['illumination']['position'][0]=1.
        ref=None
        for mode,detail in [('sequential','full'),('nonsequential','full'),('nonsequential','hits')]:
            model['mode']=mode
            trace=trace_model(model,jones_uv=JONES,detail=detail)
            hit=trace['hits'][0]
            self.assertAlmostEqual(hit['weight'],.60)
            self.assertAlmostEqual(trace['budget']['absorbed'],.20)
            self.assertAlmostEqual(hit['position_mm'][0],1.)
            if ref is None: ref=field_at_interface(hit)
            self.assertLess(abs(field_at_interface(hit)-ref),3e-9)


    def test_absorbing_film_under_total_internal_reflection(self):
        model=singlet()
        model['media']['ambient']['index']=1.5
        model['media']['glass']['index']=1.
        model['media']['glass']['name']='n=1'
        theta=math.radians(50.)
        front,back=model['elements'][1:3]
        for face in (front,back):
            face['rotation_deg']=[0.,50.,0.]
            face['parameters']['geometry']['radius_mm']=0.
        back['position_mm']=[5.*math.sin(theta),0.,150.+5.*math.cos(theta)]
        front['parameters']['interaction']['coating']=dict(type='multilayer',layers=[dict(n=2,k=.35,thickness_nm=82.)])
        # v polarization is s for this meridional ray. Complex admittances retain the evanescent substrate.
        q=1.5*math.sin(theta)
        y0=1.5*math.cos(theta); y1=cmath.sqrt((2+.35j)**2-q*q); ys=cmath.sqrt(complex(1.-q*q))
        r01=(y0-y1)/(y0+y1);r12=(y1-ys)/(y1+ys);prop=cmath.exp(4j*math.pi*y1*82/550)
        R=abs((r01+r12*prop)/(1+r01*r12*prop))**2
        for mode,detail in [('sequential','hits'),('nonsequential','hits'),('nonsequential','full')]:
            model['mode']=mode
            trace=trace_model(model,detail=detail,jones_uv=[[0,0],[1,0]])
            self.assertAlmostEqual(trace['budget']['absorbed'],1.-R,places=10)
            self.assertAlmostEqual(trace['budget']['untraced_reflection' if mode=='sequential' else 'escaped'],R,places=10)

    def test_single_wavelength_smm_reverse_table(self):
        model=singlet()
        def table(t):
            r=math.sqrt(1-t*t)
            return dict(angles_deg=[0.],wavelengths_nm=[550.],r_s=[[[r,0]]],r_p=[[[-r,0]]],
                        t_s=[[[t,0]]],t_p=[[[t,0]]])
        model['elements'][1]['parameters']['interaction']['coating']={'type':'ideal_ar'}
        model['elements'][2]['parameters']['interaction']['smm_coating']={**table(.8),'reverse':table(.6)}
        for mode,detail in [('sequential','hits'),('nonsequential','hits'),('nonsequential','full')]:
            model['mode']=mode
            trace=trace_model(model,detail=detail,jones_uv=JONES)
            self.assertAlmostEqual(trace['hits'][0]['weight'],.36)


class CoatingExchange(unittest.TestCase):
    def test_projected_export_strict_rollback_no_sidecar_and_standard_coatings(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder); original=d/'input.ope.json'; target=d/'lens.zmx'
            original.write_text(json.dumps(singlet()),encoding='utf-8')
            receipt=Path(str(target)+'.readback.json')
            policy=WorkspacePolicy.from_config([d])
            opts=dict(direction='ope_to_zmx',input_path=str(original),out_path=str(target),engine='text',force=True)
            # Strict mode rejects substantive loss (absorption + custom phases) without writing files
            strict=_call_tool('ope_convert_zmx',dict(opts,strict=True),policy)
            self.assertEqual(strict['code'],'COATING_TRANSFER_LOSS')
            self.assertFalse(target.exists()); self.assertFalse(receipt.exists())
            # Projected export succeeds atomically without creating .readback.json sidecar clutter
            projected=_call_tool('ope_convert_zmx',opts,policy)
            self.assertFalse(receipt.exists())
            self.assertNotIn('readback_path',projected)
            row=projected['coating_transfer']['surfaces'][0]
            self.assertEqual(row['surface_id'],'L1_front')
            self.assertEqual({v['property'] for v in row['losses']},
                             {'absorptance','reflectance','reflection_phase_rad','transmission_phase_rad','coating_catalog_definition'})
            before=target.read_bytes()
            args=['ope-to-zmx',str(original),'--engine','text','--out',str(target),'--force']
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(exchange(args+['--strict']),2)
                with patch('ope_optics.zemax.check_build',side_effect=ValueError('bad readback')):
                    with self.assertRaisesRegex(ValueError,'bad readback'):
                        exchange(args)
            self.assertEqual(target.read_bytes(),before)
            self.assertFalse(receipt.exists())
            # Re-importing ZMX with unregistered COAT I.6 does NOT fabricate a 60% film and retains lossy provenance
            imported=_call_tool('ope_convert_zmx',dict(direction='zmx_to_ope',input_path=str(target),out_path=str(d/'import.ope.json'),engine='text'),policy)
            self.assertEqual(imported['coating_transfer']['surfaces'][0]['active'], False)
            self.assertEqual(imported['coating_transfer']['status'], 'lossy')
            model=json.loads((d/'import.ope.json').read_text(encoding='utf-8'))
            self.assertNotIn('coating', model['elements'][1]['parameters']['interaction'])
            inspect=_call_tool('ope_inspect_system',dict(input_path=str(d/'import.ope.json'),out_dir=str(d/'inspection'),
                                                        render_plots=False,run_performance=False,coherence='independent'),policy)
            self.assertNotIn('assessment',inspect)
            self.assertFalse((d/'inspection'/'assessment.json').exists())
            self.assertEqual(inspect['verification_tiers']['exchange_coatings']['status'],'lossy')
            self.assertLess(inspect['quality']['score'], 100)
            self.assertEqual(inspect['quality']['overall_status'], 'warn')
            self.assertEqual(inspect['quality']['score_scope'],'workflow and internal checks')

            # Standard ideal_ar and quarter-wave MgF2 AR pass --strict cleanly without false alarms
            m_ar = singlet()
            m_ar['elements'][1]['parameters']['interaction']['coating'] = {'type': 'ideal_ar'}
            m_ar['elements'][2]['parameters']['interaction']['coating'] = {
                'type': 'multilayer', 'layers': [{'n': 1.38, 'k': 0.0, 'thickness_nm': round(550.0 / (4.0 * 1.38), 6)}],
            }
            ar_in = d / 'ar_input.ope.json'
            ar_out = d / 'ar_lens.zmx'
            ar_in.write_text(json.dumps(m_ar), encoding='utf-8')
            ar_res = _call_tool('ope_convert_zmx', dict(direction='ope_to_zmx', input_path=str(ar_in), out_path=str(ar_out), engine='text', strict=True), policy)
            self.assertNotIn('code', ar_res)
            self.assertTrue(ar_res['coating_transfer']['strict_ok'])
            self.assertEqual(ar_res['coating_transfer']['status'], 'preserved')
            self.assertTrue(ar_out.exists())
            self.assertFalse(Path(str(ar_out) + '.readback.json').exists())
            ar_imp = _call_tool('ope_convert_zmx', dict(direction='zmx_to_ope', input_path=str(ar_out), out_path=str(d / 'ar_import.ope.json'), engine='text'), policy)
            self.assertEqual(ar_imp['coating_transfer']['status'], 'preserved')
            ar_insp = _call_tool('ope_inspect_system', dict(input_path=str(d / 'ar_import.ope.json'), out_dir=str(d / 'ar_inspection'),
                                                            render_plots=False, run_performance=False, coherence='independent'), policy)
            self.assertEqual(ar_insp['verification_tiers']['exchange_coatings']['status'], 'preserved')
            self.assertEqual(ar_insp['quality']['score'], 100)
            self.assertEqual(ar_insp['quality']['overall_status'], 'pass')

    def test_unknown_names_and_stack_loss_and_removing_an_imported_coating(self):
        m=singlet()
        m['elements'][1]['parameters']['interaction']['coating']=dict(type='scalar',reflectance=.5,transmittance=.5)
        ex=from_model(m); self.assertTrue(ex['metadata']['coating_transfer']['strict_ok'])
        imported=to_model(ex,launch_z_mm=-10,beam_diameter_mm=.1)
        self.assertAlmostEqual(imported['elements'][1]['parameters']['interaction'].pop('coating')['transmittance'],.5)
        self.assertNotIn('coating',from_model(imported)['rows'][2])
        ex['rows'][2]['coating']='CUSTOM_CATALOG_STACK'
        unknown=to_model(ex,launch_z_mm=-10,beam_diameter_mm=.1)
        self.assertEqual(unknown['metadata']['coating_transfer']['status'],'unresolved')
        self.assertEqual(from_model(unknown)['rows'][2]['coating'],'CUSTOM_CATALOG_STACK')
        m['elements'][1]['parameters']['interaction']['coating']=dict(type='multilayer',layers=[dict(n=1.6,thickness_nm=90),dict(n=2.1,thickness_nm=50)])
        complex_ex=from_model(m)
        self.assertFalse(complex_ex['metadata']['coating_transfer']['strict_ok'])
        row=complex_ex['metadata']['coating_transfer']['surfaces'][0]
        self.assertIsNone(row['zmx_token'])
        self.assertIn('layer_stack',[v['property'] for v in row['losses']])

    def test_float_roundtrip_and_direct_writer_failure_before_publish(self):
        m=singlet()
        m['media']['glass']['index']=1.69978616392411
        ex=from_model(m)
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'glass.zmx'
            with patch('ope_optics.zemax.check_build',side_effect=ValueError('bad readback')):
                with self.assertRaisesRegex(ValueError,'bad readback'):
                    build_zmx_text(ex,target)
            self.assertFalse(target.exists())
            rb=build_zmx_text(ex,target)['exchange']
            self.assertEqual(float(rb['rows'][2]['indices_after'][0]),m['media']['glass']['index'])

    def test_named_bilayer_cannot_masquerade_as_ar_and_default_catalog_checked(self):
        from ope_optics.exchange_coatings import export_face, import_face
        # Absorbing bilayer named "AR" must NOT pass strict mode or emit standard MgF2 AR
        bilayer_ar = dict(
            type='multilayer', name='AR',
            layers=[dict(n=2.2, k=0.2, thickness_nm=103.0), dict(n=1.57, k=0.05, thickness_nm=85.0)],
        )
        m = singlet()
        m['elements'][1]['parameters']['interaction']['coating'] = bilayer_ar
        ex = from_model(m)
        ct = ex['metadata']['coating_transfer']
        self.assertFalse(ct['strict_ok'])
        self.assertEqual(ct['status'], 'lossy')
        self.assertIsNone(ct['surfaces'][0]['zmx_token'])
        self.assertNotIn('coating', ex['rows'][2])

        # Non-default COATING.DAT ideal tokens (I.6, I.9999995) fail strict export and are NOT silently activated on import;
        # CLI shorthand parser still distinguishes I.9999995 from ideal_ar.
        from ope_optics.exchange_coatings import parse_zmx_coating_to_ope
        tok60, row60 = export_face('L1_front', dict(type='scalar', reflectance=0.4, transmittance=0.6))
        self.assertEqual(tok60, 'I.6')
        self.assertEqual(row60['status'], 'unresolved')
        self.assertIn('coating_catalog_definition', [l['property'] for l in row60['losses']])

        tok_ni, row_ni = export_face('L1_front', dict(type='scalar', reflectance=5e-7, transmittance=0.9999995))
        self.assertEqual(tok_ni, 'I.9999995')
        self.assertEqual(row_ni['status'], 'unresolved')
        sp_shorthand = parse_zmx_coating_to_ope('I.9999995')
        self.assertEqual(sp_shorthand['type'], 'scalar')
        self.assertAlmostEqual(sp_shorthand['reflectance'], 5e-7, places=12)
        sp_imp, row_imp = import_face('L1_front', 'I.9999995', True)
        self.assertIsNone(sp_imp)
        self.assertEqual(row_imp['status'], 'unresolved')
        self.assertFalse(row_imp['active'])
        self.assertIn('coating_catalog_definition', [l['property'] for l in row_imp['losses']])

    def test_concurrent_publish_no_force_atomic_exclusion_and_selfcheck_force(self):
        import concurrent.futures
        import threading
        from ope_optics.exchange_publish import publish_zmx
        from ope_optics.selfcheck import main as selfcheck_main

        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            target = d / 'concurrent.zmx'
            ex1 = from_model(singlet())
            ex2 = from_model(singlet())
            ex1['rows'][2]['radius_mm'] = '63'
            ex2['rows'][2]['radius_mm'] = '87'
            barrier = threading.Barrier(2)

            def _pub(ex_doc):
                def _builder(stage, ex_in, **kw):
                    barrier.wait(timeout=5)
                    return build_zmx_text(ex_in, stage)
                try:
                    publish_zmx(target, ex_doc, _builder, force=False)
                    return 'published'
                except FileExistsError:
                    return 'blocked'

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1, f2 = pool.submit(_pub, ex1), pool.submit(_pub, ex2)
                outcomes = sorted([f1.result(), f2.result()])
            self.assertEqual(outcomes, ['blocked', 'published'])
            self.assertFalse(list(d.glob('*.readback.json')))

            # Documented selfcheck --force flag works cleanly
            sc_out = d / 'selfcheck.json'
            sc_out.write_text('sentinel', encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(selfcheck_main(['--out', str(sc_out), '--force']), 0)
            self.assertEqual(json.loads(sc_out.read_text(encoding='utf-8'))['status'], 'PASS')

        # Verify native ZOS-API bridge reads & writes active surface Coating (prevents --engine native/auto coating drop)
        bridge_src = (Path(__file__).resolve().parents[1] / 'src' / 'ope_optics' / 'zemax_bridge.cs').read_text(encoding='utf-8')
        self.assertIn('rowDict["coating"]=r.Coating.Trim()', bridge_src)
        self.assertIn('row.Coating=coat;', bridge_src)
        self.assertIn('TitleNotes.Notes', bridge_src)

    def test_edited_exchange_recomputes_coating_report_and_blocks_undefined_strict(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            m = singlet()
            m['elements'][1]['parameters']['interaction']['coating'] = dict(type='scalar', reflectance=0.5, transmittance=0.5)
            ex = from_model(m)
            self.assertEqual(ex['metadata']['coating_transfer']['status'], 'preserved')
            self.assertEqual(ex['rows'][2]['coating'], 'I.50')

            # Agent edits coating token to I.6 while leaving stale metadata.coating_transfer intact
            ex_stale = copy.deepcopy(ex)
            ex_stale['rows'][2]['coating'] = 'I.6'
            stale_path = d / 'stale_i6.exchange.json'
            stale_path.write_text(json.dumps(ex_stale), encoding='utf-8')
            out_blocked = d / 'blocked_stale.zmx'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = exchange(['export-zemax', str(stale_path), '--engine', 'text', '--out', str(out_blocked), '--strict'])
            payload = json.loads(buf.getvalue())
            self.assertEqual(rc, 2)
            self.assertFalse(out_blocked.exists())
            self.assertEqual(payload['code'], 'COATING_TRANSFER_LOSS')
            self.assertEqual(payload['coating_transfer']['status'], 'unresolved')
            self.assertEqual(payload['coating_transfer']['surfaces'][0]['zmx_token'], 'I.6')
            self.assertIn('coating_catalog_definition', [l['property'] for l in payload['coating_transfer']['surfaces'][0]['losses']])

            # Even with metadata.coating_transfer deleted, I.6 is still blocked by --strict
            ex_nometa = copy.deepcopy(ex_stale)
            ex_nometa['metadata'].pop('coating_transfer', None)
            nometa_path = d / 'nometa_i6.exchange.json'
            nometa_path.write_text(json.dumps(ex_nometa), encoding='utf-8')
            out_blocked2 = d / 'blocked_nometa.zmx'
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = exchange(['export-zemax', str(nometa_path), '--engine', 'text', '--out', str(out_blocked2), '--strict'])
            payload2 = json.loads(buf2.getvalue())
            self.assertEqual(rc2, 2)
            self.assertFalse(out_blocked2.exists())
            self.assertEqual(payload2['coating_transfer']['surfaces'][0]['zmx_token'], 'I.6')
            self.assertEqual(payload2['coating_transfer']['status'], 'unresolved')

            # Editing to another valid default COATING.DAT token (I.99) passes --strict and reports I.99 (not stale I.50)
            ex_ok = copy.deepcopy(ex)
            ex_ok['rows'][2]['coating'] = 'I.99'
            ok_path = d / 'edited_i99.exchange.json'
            ok_path.write_text(json.dumps(ex_ok), encoding='utf-8')
            out_ok = d / 'ok_i99.zmx'
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc3 = exchange(['export-zemax', str(ok_path), '--engine', 'text', '--out', str(out_ok), '--strict'])
            payload3 = json.loads(buf3.getvalue())
            self.assertEqual(rc3, 0)
            self.assertTrue(out_ok.exists())
            self.assertEqual(payload3['coating_transfer']['status'], 'preserved')
            self.assertEqual(payload3['coating_transfer']['surfaces'][0]['zmx_token'], 'I.99')

    def test_lossy_export_provenance_survives_zmx_handoff_and_clears_on_repair(self):
        import shutil
        from ope_optics.zmx_agf import _read_zmx_lines
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            agent1_dir = d / 'agent1'
            agent2_dir = d / 'agent2'
            agent1_dir.mkdir(); agent2_dir.mkdir()
            policy = WorkspacePolicy.from_config([d])

            # Case 1: Absorbing beamsplitter with explicit phases (R=0.20, T=0.50, A=0.30, phi_r=0.7, phi_t=0.2 -> I.50)
            m = singlet()
            m['elements'][1]['parameters']['interaction']['coating'] = dict(
                type='scalar', reflectance=0.20, transmittance=0.50,
                reflection_phase_rad=0.70, transmission_phase_rad=0.20,
            )
            src_json = agent1_dir / 'absorber.ope.json'
            src_json.write_text(json.dumps(m), encoding='utf-8')
            exported_zmx = agent1_dir / 'handoff.zmx'
            exp = _call_tool('ope_convert_zmx', dict(
                direction='ope_to_zmx', input_path=str(src_json), out_path=str(exported_zmx), engine='text', force=True,
            ), policy)
            self.assertEqual(exp['coating_transfer']['status'], 'lossy')

            # Hand ONLY the single .zmx file to Agent 2 in a separate directory (no sidecars)
            handoff_zmx = agent2_dir / 'handoff.zmx'
            shutil.copy2(exported_zmx, handoff_zmx)
            imp_json = agent2_dir / 'reimported.ope.json'
            imp = _call_tool('ope_convert_zmx', dict(
                direction='zmx_to_ope', input_path=str(handoff_zmx), out_path=str(imp_json), engine='text',
            ), policy)
            self.assertEqual(imp['coating_transfer']['status'], 'lossy')
            self.assertFalse(imp['coating_transfer']['strict_ok'])
            srow = imp['coating_transfer']['surfaces'][0]
            self.assertEqual(srow['surface_id'], 'L1_front')
            self.assertEqual(srow['zmx_token'], 'I.50')
            self.assertTrue(srow['active'])
            self.assertTrue(srow['upstream_export_loss'])
            self.assertEqual(
                {l['property'] for l in srow['losses']},
                {'reflectance', 'absorptance', 'reflection_phase_rad', 'transmission_phase_rad'},
            )
            self.assertAlmostEqual(srow['power']['source']['A'], 0.30, places=9)

            # Inspecting either the imported model or the raw .zmx directly reports lossy + score < 100 + warn
            for tag, target_in in [('model', imp_json), ('direct_zmx', handoff_zmx)]:
                out_insp = agent2_dir / f'insp_{tag}'
                insp = _call_tool('ope_inspect_system', dict(
                    input_path=str(target_in), out_dir=str(out_insp),
                    render_plots=False, run_performance=False, coherence='independent',
                ), policy)
                self.assertEqual(insp['verification_tiers']['exchange_coatings']['status'], 'lossy')
                self.assertLess(insp['quality']['score'], 100)
                self.assertEqual(insp['quality']['overall_status'], 'warn')
                self.assertTrue(any('L1_front' in msg and 'absorptance' in msg for msg in insp['quality']['issues']))
                rep_md = (out_insp / 'report.md').read_text(encoding='utf-8')
                self.assertIn('ZMX Coating Transfer Warnings', rep_md)
                self.assertIn('reflection_phase_rad', rep_md)

            # Re-exporting the untouched degraded model in strict mode is still blocked
            reexp_blocked = _call_tool('ope_convert_zmx', dict(
                direction='ope_to_zmx', input_path=str(imp_json), out_path=str(agent2_dir / 'reexp_blocked.zmx'),
                engine='text', strict=True,
            ), policy)
            self.assertEqual(reexp_blocked['code'], 'COATING_TRANSFER_LOSS')

            # Repairing L1_front to a clean lossless coating clears the upstream warning and strips provenance on export
            repaired = json.loads(imp_json.read_text(encoding='utf-8'))
            repaired['elements'][1]['parameters']['interaction']['coating'] = {'type': 'ideal_ar'}
            rep_json = agent2_dir / 'repaired.ope.json'
            rep_json.write_text(json.dumps(repaired), encoding='utf-8')
            insp_rep = _call_tool('ope_inspect_system', dict(
                input_path=str(rep_json), out_dir=str(agent2_dir / 'insp_repaired'),
                render_plots=False, run_performance=False, coherence='independent',
            ), policy)
            self.assertEqual(insp_rep['verification_tiers']['exchange_coatings']['status'], 'preserved')
            self.assertEqual(insp_rep['quality']['score'], 100)
            self.assertEqual(insp_rep['quality']['overall_status'], 'pass')
            clean_zmx = agent2_dir / 'repaired_clean.zmx'
            reexp_ok = _call_tool('ope_convert_zmx', dict(
                direction='ope_to_zmx', input_path=str(rep_json), out_path=str(clean_zmx),
                engine='text', strict=True,
            ), policy)
            self.assertNotIn('code', reexp_ok)
            self.assertEqual(reexp_ok['coating_transfer']['status'], 'preserved')
            self.assertFalse(any('OPE_COATING_PROVENANCE_V1' in ln for ln in _read_zmx_lines(clean_zmx)))

            # Case 2: Unrepresentable multilayer dropped to uncoated (zmx_token=None) still alerts Agent 2 on re-import
            m_ml = singlet()
            m_ml['elements'][1]['parameters']['interaction']['coating'] = dict(
                type='multilayer',
                layers=[dict(n=1.6, k=0.05, thickness_nm=90.0), dict(n=2.1, k=0.1, thickness_nm=50.0)],
            )
            ml_src = agent1_dir / 'ml.ope.json'
            ml_src.write_text(json.dumps(m_ml), encoding='utf-8')
            ml_zmx = agent1_dir / 'ml_dropped.zmx'
            _call_tool('ope_convert_zmx', dict(
                direction='ope_to_zmx', input_path=str(ml_src), out_path=str(ml_zmx), engine='text', force=True,
            ), policy)
            ml_handoff = agent2_dir / 'ml_dropped.zmx'
            shutil.copy2(ml_zmx, ml_handoff)
            ml_insp = _call_tool('ope_inspect_system', dict(
                input_path=str(ml_handoff), out_dir=str(agent2_dir / 'insp_ml'),
                render_plots=False, run_performance=False, coherence='independent',
            ), policy)
            self.assertEqual(ml_insp['verification_tiers']['exchange_coatings']['status'], 'lossy')
            self.assertLess(ml_insp['quality']['score'], 100)
            self.assertEqual(ml_insp['quality']['overall_status'], 'warn')
            self.assertEqual(ml_insp['verification_tiers']['exchange_coatings']['affected_surfaces'][0]['surface_id'], 'L1_front')
            self.assertIsNone(ml_insp['verification_tiers']['exchange_coatings']['affected_surfaces'][0]['zmx_token'])

    def test_export_after_editing_imported_exchange_carries_coating_losses(self):
        from ope_optics.zemax_file import extract_zmx_text

        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            model = singlet()
            model['elements'][1]['parameters']['interaction']['coating'] = dict(
                type='scalar', reflectance=0.5, transmittance=0.5,
            )
            source_zmx = d / 'original.zmx'
            build_zmx_text(from_model(model), source_zmx, strict=True)
            exchange_path = d / 'edited.exchange.json'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(exchange([
                    'import-zemax', str(source_zmx), '--engine', 'text', '--out', str(exchange_path),
                ]), 0)
            edited = json.loads(exchange_path.read_text(encoding='utf-8'))
            rows = {row['id']: row for row in edited['rows']}
            rows['L1_front']['coating'] = dict(COATING, transmittance=0.5)
            rows['L1_back']['coating'] = dict(
                type='multilayer',
                layers=[dict(n=1.6, k=0.05, thickness_nm=90.0), dict(n=2.1, k=0.1, thickness_nm=50.0)],
            )
            exchange_path.write_text(json.dumps(edited), encoding='utf-8')
            policy = WorkspacePolicy.from_config([d])

            for entry in ('cli', 'mcp'):
                with self.subTest(entry=entry):
                    output = d / f'{entry}.zmx'
                    if entry == 'cli':
                        log = io.StringIO()
                        with contextlib.redirect_stdout(log):
                            self.assertEqual(exchange([
                                'export-zemax', str(exchange_path), '--engine', 'text', '--out', str(output),
                            ]), 0)
                        result = json.loads(log.getvalue())
                    else:
                        result = _call_tool('ope_convert_zmx', dict(
                            direction='ope_to_zmx', input_path=str(exchange_path),
                            engine='text', out_path=str(output),
                        ), policy)
                    report = result['coating_transfer']
                    self.assertEqual(report['status'], 'lossy')
                    declared = {row['surface_id']: row for row in report['surfaces']}
                    self.assertEqual(set(declared), {'L1_front', 'L1_back'})
                    self.assertEqual(declared['L1_front']['zmx_token'], 'I.50')
                    self.assertIsNone(declared['L1_back']['zmx_token'])

                    readback = extract_zmx_text(output)
                    received = readback['metadata'].get('upstream_coating_provenance', {})
                    self.assertEqual(set(received), set(declared))
                    for sid, record in received.items():
                        self.assertEqual(record['status'], 'lossy')
                        for key in ('zmx_token', 'losses'):
                            self.assertEqual(record[key], declared[sid][key])
                    inspection = _call_tool('ope_inspect_system', dict(
                        input_path=str(output), out_dir=str(d / f'inspect_{entry}'), engine='text',
                        render_plots=False, run_performance=False, coherence='independent',
                    ), policy)
                    self.assertEqual(inspection['verification_tiers']['exchange_coatings']['status'], 'lossy')
                    self.assertEqual(inspection['quality']['overall_status'], 'warn')

    def test_readback_with_changed_coating_loss_details_cannot_replace_target(self):
        from ope_optics.zemax_file import extract_zmx_text

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'lens.zmx'
            previous = b'previous verified export'
            output.write_bytes(previous)

            def altered_readback(*args, **options):
                readback = extract_zmx_text(*args, **options)
                record = readback['metadata']['upstream_coating_provenance']['L1_front']
                record['losses'] = [loss for loss in record['losses'] if loss['property'] != 'reflection_phase_rad']
                return readback

            with patch('ope_optics.zemax_file.extract_zmx_text', side_effect=altered_readback):
                with self.assertRaisesRegex(ValueError, 'readback coating provenance mismatch'):
                    build_zmx_text(from_model(singlet()), output)
            self.assertEqual(output.read_bytes(), previous)

    def test_dict_coating_name_conflict_metadata_only_import_and_unregistered_external_zmx(self):
        from ope_optics.interchange import validate
        from ope_optics.zemax_file import extract_zmx_text, inspect_zmx_summary
        from ope_optics.zmx_agf import _read_zmx_lines

        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            policy = WorkspacePolicy.from_config([d])

            # 1) Dict coating with conflicting Zemax built-in name (name='I.99' / 'I.6' / zmx_name='I.99' / source_coating='AR')
            m50 = singlet()
            m50['elements'][1]['parameters']['interaction']['coating'] = dict(type='scalar', reflectance=0.5, transmittance=0.5)
            ex_base = from_model(m50)
            for tag, coat_obj in [
                ('name_i99', dict(type='scalar', reflectance=0.5, transmittance=0.5, name='I.99')),
                ('name_i6', dict(type='scalar', reflectance=0.5, transmittance=0.5, name='I.6')),
                ('zmx_i99', dict(type='scalar', reflectance=0.5, transmittance=0.5, zmx_name='I.99')),
                ('src_ar', dict(type='scalar', reflectance=0.5, transmittance=0.5, source_coating='AR')),
            ]:
                ex_c = copy.deepcopy(ex_base)
                ex_c['rows'][2]['coating'] = coat_obj
                ex_c['metadata'].pop('coating_transfer', None)
                ex_p = d / f'{tag}.exchange.json'
                ex_p.write_text(json.dumps(ex_c), encoding='utf-8')
                out_strict = d / f'{tag}_strict.zmx'
                buf_s = io.StringIO()
                with contextlib.redirect_stdout(buf_s):
                    rc_s = exchange(['export-zemax', str(ex_p), '--engine', 'text', '--out', str(out_strict), '--strict'])
                pl_s = json.loads(buf_s.getvalue())
                self.assertEqual(rc_s, 2)
                self.assertFalse(out_strict.exists())
                self.assertEqual(pl_s['code'], 'COATING_TRANSFER_LOSS')
                self.assertEqual(pl_s['coating_transfer']['surfaces'][0]['zmx_token'], 'I.50')
                self.assertIn('coating_name_conflict', [l['property'] for l in pl_s['coating_transfer']['surfaces'][0]['losses']])

                # Non-strict writes canonical COAT I.50 (NOT I.99/I.6/AR) -> traced axial power = 0.48
                out_ns = d / f'{tag}_ns.zmx'
                buf_n = io.StringIO()
                with contextlib.redirect_stdout(buf_n):
                    rc_n = exchange(['export-zemax', str(ex_p), '--engine', 'text', '--out', str(out_ns), '--force'])
                self.assertEqual(rc_n, 0)
                coats = [ln.strip() for ln in _read_zmx_lines(out_ns) if ln.strip().startswith('COAT ')]
                self.assertEqual(coats, ['COAT I.50'])
                m_rb = to_model(extract_zmx_text(out_ns), launch_z_mm=-10.0, beam_diameter_mm=0.01)
                m_rb['illumination'].update(samples_x=1, samples_y=1)
                self.assertAlmostEqual(trace_model(m_rb, detail='summary')['budget']['detected'], 0.48, places=12)

            # Harmless descriptive name & consistent built-in name pass --strict cleanly as I.50 / preserved
            for ok_tag, ok_obj in [
                ('desc', dict(type='scalar', reflectance=0.5, transmittance=0.5, name='BS_50_50')),
                ('same', dict(type='scalar', reflectance=0.5, transmittance=0.5, name='I.50')),
            ]:
                ex_ok = copy.deepcopy(ex_base)
                ex_ok['rows'][2]['coating'] = ok_obj
                ex_ok_p = d / f'{ok_tag}.exchange.json'
                ex_ok_p.write_text(json.dumps(ex_ok), encoding='utf-8')
                out_ok = d / f'{ok_tag}.zmx'
                buf_ok = io.StringIO()
                with contextlib.redirect_stdout(buf_ok):
                    rc_ok = exchange(['export-zemax', str(ex_ok_p), '--engine', 'text', '--out', str(out_ok), '--strict'])
                self.assertEqual(rc_ok, 0)
                self.assertEqual(json.loads(buf_ok.getvalue())['coating_transfer']['status'], 'preserved')

            # Dict coating in exchange JSON also imports cleanly via to_model and malformed values fail validate()
            ex_dict_imp = copy.deepcopy(ex_base)
            ex_dict_imp['rows'][2]['coating'] = dict(type='scalar', reflectance=0.5, transmittance=0.5)
            m_dict_imp = to_model(ex_dict_imp, launch_z_mm=-10.0, beam_diameter_mm=0.01)
            self.assertAlmostEqual(m_dict_imp['elements'][1]['parameters']['interaction']['coating']['reflectance'], 0.5)
            for bad_c in (123, 'I. 50', dict(type='scalar', reflectance=1.5, transmittance=0.0)):
                ex_bad = copy.deepcopy(ex_base)
                ex_bad['rows'][2]['coating'] = bad_c
                with self.assertRaises(ValueError):
                    validate(ex_bad)

            # 2) --no-zmx-coatings import of lossy ZMX MUST stay lossy/85/warn in inspect (never falsely repaired!)
            m_loss = singlet()
            m_loss['elements'][1]['parameters']['interaction']['coating'] = dict(
                type='scalar', reflectance=0.20, transmittance=0.50,
                reflection_phase_rad=0.70, transmission_phase_rad=0.20,
            )
            m_loss['metadata']['native_notes'] = ['Keep user note #7']
            loss_in = d / 'loss_in.ope.json'
            loss_in.write_text(json.dumps(m_loss), encoding='utf-8')
            loss_zmx = d / 'loss_i50.zmx'
            _call_tool('ope_convert_zmx', dict(direction='ope_to_zmx', input_path=str(loss_in), out_path=str(loss_zmx), engine='text', force=True), policy)
            nocoat_json = d / 'nocoat_imp.ope.json'
            nocoat_imp = _call_tool('ope_convert_zmx', dict(
                direction='zmx_to_ope', input_path=str(loss_zmx), out_path=str(nocoat_json),
                engine='text', apply_zmx_coatings=False,
            ), policy)
            self.assertEqual(nocoat_imp['coating_transfer']['status'], 'lossy')
            self.assertFalse(nocoat_imp['coating_transfer']['surfaces'][0]['active'])
            nocoat_insp = _call_tool('ope_inspect_system', dict(
                input_path=str(nocoat_json), out_dir=str(d / 'insp_nocoat'),
                render_plots=False, run_performance=False, coherence='independent',
            ), policy)
            self.assertEqual(nocoat_insp['verification_tiers']['exchange_coatings']['status'], 'lossy')
            self.assertLess(nocoat_insp['quality']['score'], 100)
            self.assertEqual(nocoat_insp['quality']['overall_status'], 'warn')
            self.assertIn('ZMX Coating Transfer Warnings', (d / 'insp_nocoat' / 'report.md').read_text(encoding='utf-8'))
            # Strict re-export of untouched --no-zmx-coatings model is still blocked
            reexp_nc = _call_tool('ope_convert_zmx', dict(
                direction='ope_to_zmx', input_path=str(nocoat_json), out_path=str(d / 'reexp_nc.zmx'),
                engine='text', strict=True,
            ), policy)
            self.assertEqual(reexp_nc['code'], 'COATING_TRANSFER_LOSS')
            # Repairing coating clears warning while preserving user NOTE 0
            m_fixed = json.loads(nocoat_json.read_text(encoding='utf-8'))
            m_fixed['elements'][1]['parameters']['interaction']['coating'] = {'type': 'ideal_ar'}
            fixed_json = d / 'nocoat_fixed.ope.json'
            fixed_json.write_text(json.dumps(m_fixed), encoding='utf-8')
            fixed_zmx = d / 'nocoat_fixed.zmx'
            fixed_res = _call_tool('ope_convert_zmx', dict(
                direction='ope_to_zmx', input_path=str(fixed_json), out_path=str(fixed_zmx),
                engine='text', strict=True,
            ), policy)
            self.assertNotIn('code', fixed_res)
            self.assertTrue(any('Keep user note #7' in ln for ln in _read_zmx_lines(fixed_zmx)))
            self.assertFalse(any('OPE_COATING_PROVENANCE_V1' in ln for ln in _read_zmx_lines(fixed_zmx)))

            # 3) External ZMX (no OPE NOTE) with unregistered COAT I.6 or IDEAL_AR is NOT fabricated as active/preserved
            m99 = singlet()
            m99['elements'][1]['parameters']['interaction']['coating'] = dict(type='scalar', reflectance=0.01, transmittance=0.99)
            z99 = d / 'ext_i99.zmx'
            build_zmx_text(from_model(m99), z99, strict=True)
            for tok in ('I.6', 'IDEAL_AR'):
                z_ext = d / f'ext_{tok}.zmx'
                raw_txt = '\r\n'.join(ln.rstrip('\r\n').replace('COAT I.99', f'COAT {tok}') for ln in _read_zmx_lines(z99)) + '\r\n'
                z_ext.write_bytes(('\ufeff' + raw_txt).encode('utf-16-le'))
                imp_p = d / f'ext_{tok}.ope.json'
                imp_r = _call_tool('ope_convert_zmx', dict(direction='zmx_to_ope', input_path=str(z_ext), out_path=str(imp_p), engine='text'), policy)
                self.assertEqual(imp_r['coating_transfer']['status'], 'unresolved')
                self.assertFalse(imp_r['coating_transfer']['surfaces'][0]['active'])
                self.assertEqual(imp_r['coating_transfer']['surfaces'][0]['losses'][0]['property'], 'coating_catalog_definition')
                m_ext = json.loads(imp_p.read_text(encoding='utf-8'))
                self.assertNotIn('coating', m_ext['elements'][1]['parameters']['interaction'])
                m_ext['illumination'].update(samples_x=1, samples_y=1)
                self.assertAlmostEqual(trace_model(m_ext, detail='summary')['budget']['detected'], 0.9216, places=12)
                insp_ext = _call_tool('ope_inspect_system', dict(
                    input_path=str(imp_p), out_dir=str(d / f'insp_ext_{tok}'),
                    render_plots=False, run_performance=False, coherence='independent',
                ), policy)
                self.assertEqual(insp_ext['verification_tiers']['exchange_coatings']['status'], 'unresolved')
                self.assertLess(insp_ext['quality']['score'], 100)
                self.assertEqual(insp_ext['quality']['overall_status'], 'warn')
                self.assertFalse(inspect_zmx_summary(z_ext)['coatings']['L1_front']['auto_mapped'])

            # 4) Verify zemax_bridge.cs enforces LoadFile bool and UpdateStatus undefined-coating check
            bridge_src = (Path(__file__).resolve().parents[1] / 'src' / 'ope_optics' / 'zemax_bridge.cs').read_text(encoding='utf-8')
            self.assertIn('!s.LoadFile(model,false)', bridge_src)
            self.assertIn('OpticStudio system update failed:', bridge_src)

    def test_redteam_coating_invariants_canonical_case_ideal_ar_conflict_and_removal(self):
        """Regression locks from adversarial red-team audit: case canonicalization, ideal_ar name conflict, removal stays lossy, validate & nonseq parity."""
        from ope_optics.agent_tools import add_element, load_model_or_zmx
        from ope_optics.api_cli import patch as apply_patch
        from ope_optics.exchange_cli import main as exchange
        from ope_optics.exchange_coatings import CoatingTransferError, canonicalize_exchange_coatings
        from ope_optics.zemax_file import merge_zmx_configs_to_nonseq, split_zmx_configs, strip_ignored_zmx_surfaces
        from ope_optics.zmx_agf import _read_zmx_lines
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            policy = WorkspacePolicy.from_config([d])

            # 1) Lowercase/whitespace standard COATING.DAT tokens canonicalize to uppercase COAT lines
            ex_lo = from_model(singlet())
            ex_lo['rows'][2]['coating'] = '  i.50  '
            ex_lo['rows'][3]['coating'] = 'ar'
            z_lo = d / 'lower_canon.zmx'
            build_zmx_text(ex_lo, z_lo, strict=True)
            lines_lo = [ln.strip() for ln in _read_zmx_lines(z_lo)]
            self.assertIn('COAT I.50', lines_lo)
            self.assertIn('COAT AR', lines_lo)

            # 2) ideal_ar with conflicting built-in name='I.50' fails strict on both exchange JSON and solid lens
            ex_ar_conf = from_model(singlet())
            ex_ar_conf['rows'][2]['coating'] = {'type': 'ideal_ar', 'name': 'I.50'}
            canon_ar, rep_ar = canonicalize_exchange_coatings(ex_ar_conf)
            self.assertFalse(rep_ar['strict_ok'])
            self.assertEqual(canon_ar['rows'][2]['coating'], 'I.99999999')
            with self.assertRaises(CoatingTransferError):
                build_zmx_text(ex_ar_conf, d / 'blocked_ar_conf.zmx', strict=True)

            m_base = singlet()
            m_base['elements'] = [e for e in m_base['elements'] if e['id'] in ('STOP', 'CCD')]
            m_lens = add_element(
                m_base, elem_type='lens', elem_id='L_ARCON', after='STOP', spacing_mm=15.0,
                focal_mm=80.0, material='N-BK7', coating_front={'type': 'ideal_ar', 'name': 'I.50'},
            )['model']
            m_lens['mode'] = 'sequential'
            m_lens['tracing']['sequence'] = []
            with self.assertRaises(CoatingTransferError):
                build_zmx_text(from_model(m_lens, stop_id='STOP'), d / 'blocked_lens_ar.zmx', strict=True)

            # 3) Removing a lossy coating via patch --remove MUST remain lossy (never falsely marked preserved/100)
            m_loss = singlet()
            m_loss['elements'][1]['parameters']['interaction']['coating'] = dict(
                type='scalar', reflectance=0.20, transmittance=0.50,
                reflection_phase_rad=0.35, transmission_phase_rad=-0.25,
            )
            z_lossy = d / 'lossy_rem.zmx'
            build_zmx_text(from_model(m_loss), z_lossy, strict=False)
            m_imp = load_model_or_zmx(z_lossy, engine='text', apply_zmx_coatings=True)
            m_removed = apply_patch(m_imp, [{'op': 'remove', 'path': '/elements/@L1_front/parameters/interaction/coating'}])
            rem_path = d / 'removed_lossy.ope.json'
            rem_path.write_text(json.dumps(m_removed), encoding='utf-8')
            insp_rem = _call_tool('ope_inspect_system', dict(
                input_path=str(rem_path), out_dir=str(d / 'insp_rem'),
                render_plots=False, run_performance=False, coherence='independent',
            ), policy)
            self.assertEqual(insp_rem['verification_tiers']['exchange_coatings']['status'], 'lossy')
            self.assertLess(insp_rem['quality']['score'], 100)
            self.assertEqual(insp_rem['quality']['overall_status'], 'warn')

            # 4) split_configs, strip_ignored, and zmx_to_nonseq preserve loss provenance; zmx_to_nonseq flags unregistered I.6
            split_res = split_zmx_configs(z_lossy, d / 'split_loss', strip_ignored=True, engine='text', force=True)
            insp_split = _call_tool('ope_inspect_system', dict(
                input_path=str(split_res['zmx_paths'][0]), out_dir=str(d / 'insp_split'),
                engine='text', render_plots=False, run_performance=False, coherence='independent',
            ), policy)
            self.assertEqual(insp_split['verification_tiers']['exchange_coatings']['status'], 'lossy')

            z_strip = d / 'stripped_loss.zmx'
            strip_ignored_zmx_surfaces(z_lossy, z_strip, engine='text', force=True)
            insp_strip = _call_tool('ope_inspect_system', dict(
                input_path=str(z_strip), out_dir=str(d / 'insp_strip'),
                engine='text', render_plots=False, run_performance=False, coherence='independent',
            ), policy)
            self.assertEqual(insp_strip['verification_tiers']['exchange_coatings']['status'], 'lossy')

            ex_i6 = from_model(examples('singlet', fmt='model'))
            ex_i6['rows'][2]['coating'] = 'I.6'
            z_i6 = d / 'unreg_i6.zmx'
            build_zmx_text(ex_i6, z_i6, strict=False)
            ns_i6 = merge_zmx_configs_to_nonseq(z_i6, engine='text', apply_zmx_coatings=True)
            self.assertEqual(ns_i6['metadata']['coating_transfer']['status'], 'unresolved')
            self.assertFalse(any(
                isinstance((e.get('parameters', {}).get('interaction') or {}).get('coating'), dict)
                for e in ns_i6['elements']
            ))
            ns_lossy = merge_zmx_configs_to_nonseq(z_lossy, engine='text', apply_zmx_coatings=False)
            self.assertEqual(ns_lossy['metadata']['coating_transfer']['status'], 'lossy')

            # 5) CLI `exchange validate` reports live coating_transfer status/strict_ok
            ex_i6_path = d / 'ex_i6.json'
            ex_i6_path.write_text(json.dumps(ex_i6), encoding='utf-8')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = exchange(['validate', str(ex_i6_path)])
            self.assertEqual(rc, 0)
            val_out = json.loads(buf.getvalue())
            self.assertFalse(val_out['coating_transfer']['strict_ok'])
            self.assertEqual(val_out['coating_transfer']['status'], 'unresolved')

    def test_multisurface_provenance_compression_legacy_compat_truncation_and_native(self):
        import base64
        from ope_optics.exchange_coatings import (
            CoatingTransferError,
            PROVENANCE_PREFIX,
            PROVENANCE_TRUNCATED_ID,
            decode_coating_provenance,
            encode_coating_provenance,
        )
        from ope_optics.zemax import COMPILER, DEFAULT_INSTALL, run_native
        from ope_optics.zemax_file import extract_zmx_text, merge_zmx_configs_to_nonseq
        from ope_optics.zmx_agf import _read_zmx_lines

        def make_ten_face_model(lossy_count):
            base = examples('singlet', fmt='model')
            base['illumination'].update(
                kind='finite', width_mm=1.0, height_mm=1.0, samples_x=3, samples_y=3,
                field_type='angle', sampling='grid', fields=[{'id': 'axis', 'tilt_deg': [0.0, 0.0]}],
            )
            stop_el = copy.deepcopy(base['elements'][0])
            face_tpl = copy.deepcopy(base['elements'][1])
            det_el = copy.deepcopy(base['elements'][-1])
            det_el['position_mm'] = [0.0, 0.0, 320.0]

            specs = [
                dict(type='scalar', reflectance=0.20, transmittance=0.50, reflection_phase_rad=0.65, transmission_phase_rad=0.18),
                dict(type='multilayer', layers=[dict(n=1.46, k=0.02, thickness_nm=92.0), dict(n=2.15, k=0.08, thickness_nm=58.0)]),
                dict(type='scalar', reflectance=0.02, transmittance=0.95, reflection_phase_rad=0.40, transmission_phase_rad=-0.12),
                dict(
                    type='smm',
                    angles_deg=[0.0, 30.0], wavelengths_nm=[550.0],
                    r_s=[[[0.2, 0.1], [0.22, 0.1]]], r_p=[[[-0.2, 0.05], [-0.21, 0.05]]],
                    t_s=[[[0.85, 0.02], [0.84, 0.02]]], t_p=[[[0.85, -0.02], [0.84, -0.02]]],
                ),
                dict(type='scalar', reflectance=0.50, transmittance=0.50, name='I.99'),
                dict(type='scalar', reflectance=0.005, transmittance=0.98, reflection_phase_rad=0.55),
                dict(type='multilayer', layers=[dict(n=1.65, k=0.0, thickness_nm=75.0), dict(n=2.30, k=0.04, thickness_nm=48.0), dict(n=1.38, k=0.0, thickness_nm=95.0)]),
                dict(type='scalar', reflectance=0.003, transmittance=0.99, transmission_phase_rad=0.33),
                dict(type='scalar', reflectance=0.001, transmittance=0.995, reflection_phase_rad=-0.45),
                dict(type='multilayer', layers=[dict(n=2.05, k=0.01, thickness_nm=66.0), dict(n=1.48, k=0.0, thickness_nm=110.0)]),
            ]
            elems = [stop_el]
            for idx in range(10):
                f = copy.deepcopy(face_tpl)
                f['id'] = f'F{idx + 1}'
                f['name'] = f'F{idx + 1}'
                f['position_mm'] = [0.0, 0.0, 150.0 + idx * 8.0]
                f['parameters']['geometry'] = dict(profile='conic', radius_mm=0.0, conic=0.0, asphere=[])
                f['parameters']['interaction']['medium_before'] = 'ambient' if idx % 2 == 0 else 'glass'
                f['parameters']['interaction']['medium_after'] = 'glass' if idx % 2 == 0 else 'ambient'
                f['parameters']['interaction'].pop('coating', None)
                f['parameters']['interaction'].pop('smm_coating', None)
                if idx < lossy_count:
                    sp = copy.deepcopy(specs[idx])
                    if sp['type'] == 'smm':
                        f['parameters']['interaction']['smm_coating'] = {k: v for k, v in sp.items() if k != 'type'}
                    else:
                        f['parameters']['interaction']['coating'] = sp
                elems.append(f)
            elems.append(det_el)
            base['elements'] = elems
            return base

        has_native = DEFAULT_INSTALL.is_dir() and COMPILER.is_file()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            d = Path(folder)
            policy = WorkspacePolicy.from_config([d])

            # 1) Verify compressed b64z: provenance on 6, 8, and 10 lossy surfaces across text & native
            for n_lossy in (6, 8, 10):
                m_n = make_ten_face_model(n_lossy)
                ex_n = from_model(m_n)
                expected_ids = {f'F{i + 1}' for i in range(n_lossy)}
                prov_lines = encode_coating_provenance(ex_n['metadata']['coating_transfer'])
                self.assertTrue(prov_lines)
                self.assertIn('b64z:', prov_lines[0])
                self.assertLess(sum(len(ln) for ln in prov_lines), 1800)
                self.assertEqual(set(decode_coating_provenance(prov_lines)), expected_ids)

                z_txt = d / f'lossy_{n_lossy}_text.zmx'
                build_zmx_text(ex_n, z_txt, strict=False)
                insp_txt = _call_tool('ope_inspect_system', dict(
                    input_path=str(z_txt), out_dir=str(d / f'insp_txt_{n_lossy}'),
                    engine='text', render_plots=False, run_performance=False, coherence='independent',
                ), policy)
                self.assertEqual(insp_txt['verification_tiers']['exchange_coatings']['status'], 'lossy')
                self.assertEqual(
                    {r['surface_id'] for r in insp_txt['verification_tiers']['exchange_coatings']['affected_surfaces']},
                    expected_ids,
                )

                if has_native and n_lossy == 10:
                    z_nat = d / f'lossy_{n_lossy}_native.zmx'
                    nat_built = run_native('build', z_nat, exchange=ex_n, cache=d / 'zcache', timeout=90)
                    self.assertTrue(nat_built['saved_model_reopen_checked'])
                    self.assertEqual(set(nat_built['exchange']['metadata']['upstream_coating_provenance']), expected_ids)
                    for eng in ('native', 'text'):
                        insp_n = _call_tool('ope_inspect_system', dict(
                            input_path=str(z_nat), out_dir=str(d / f'insp_nat_{n_lossy}_{eng}'),
                            engine=eng, render_plots=False, run_performance=False, coherence='independent',
                        ), policy)
                        self.assertEqual(insp_n['verification_tiers']['exchange_coatings']['status'], 'lossy')
                        self.assertEqual(
                            {r['surface_id'] for r in insp_n['verification_tiers']['exchange_coatings']['affected_surfaces']},
                            expected_ids,
                        )

            # 2) Backward compatibility for legacy uncompressed 'b64:' (> 4 KB!) AND raw JSON '{...}', including native disk NOTE 0 bypass
            m10 = make_ten_face_model(10)
            ex10 = from_model(m10)
            rep10 = ex10['metadata']['coating_transfer']
            raw_records = [
                {
                    'surface_id': r['surface_id'], 'zmx_token': r['zmx_token'],
                    'status': r['status'], 'losses': r['losses'],
                    **({'source_type': r['source_type']} if r.get('source_type') is not None else {}),
                    **({'power': r['power']} if r.get('power') is not None else {}),
                }
                for r in rep10['surfaces']
            ]
            raw_json = json.dumps({'v': 1, 'surfaces': raw_records}, ensure_ascii=True, separators=(',', ':'))
            self.assertEqual(set(decode_coating_provenance([f'{PROVENANCE_PREFIX}{raw_json}'])), {f'F{i}' for i in range(1, 11)})
            legacy_b64 = 'b64:' + base64.urlsafe_b64encode(raw_json.encode('utf-8')).decode('ascii')
            legacy_chunks = [legacy_b64[i:i + 120] for i in range(0, len(legacy_b64), 120)]
            legacy_lines = [f'{PROVENANCE_PREFIX}{idx}/{len(legacy_chunks)} {ck}' for idx, ck in enumerate(legacy_chunks, 1)]
            self.assertGreater(sum(len(ln) for ln in legacy_lines), 4200)
            self.assertEqual(set(decode_coating_provenance(legacy_lines)), {f'F{i}' for i in range(1, 11)})

            z_legacy = d / 'legacy_over4kb.zmx'
            z_seed = d / 'lossy_10_text.zmx'
            seed_non_note = [ln for ln in _read_zmx_lines(z_seed) if not ln.strip().upper().startswith('NOTE ')]
            note_hdr = []
            for idx_n, ln in enumerate(legacy_lines):
                if idx_n > 0:
                    note_hdr.append('NOTE 4')
                note_hdr.append(f'NOTE 0 {ln}')
            name_idx = next(i for i, ln in enumerate(seed_non_note) if ln.strip().upper().startswith('NAME'))
            merged_zmx_lines = seed_non_note[:name_idx + 1] + note_hdr + seed_non_note[name_idx + 1:]
            z_legacy.write_bytes(('\ufeff' + '\r\n'.join(merged_zmx_lines) + '\r\n').encode('utf-16-le'))
            if has_native:
                nat_ext_leg = run_native('extract', z_legacy, cache=d / 'zcache', timeout=90)
                self.assertEqual(set(nat_ext_leg['exchange']['metadata']['upstream_coating_provenance']), {f'F{i}' for i in range(1, 11)})

            # 3) Truncated or corrupted provenance NEVER silently returns {} / preserved / 100
            z_clean10 = d / 'lossy_10_text.zmx'
            clean_lines = _read_zmx_lines(z_clean10)
            note0_indices = [i for i, ln in enumerate(clean_lines) if PROVENANCE_PREFIX in ln]
            self.assertGreaterEqual(len(note0_indices), 2)

            # 3a) Delete last provenance chunk
            trunc_lines = [ln for i, ln in enumerate(clean_lines) if i != note0_indices[-1]]
            z_trunc = d / 'truncated_prov.zmx'
            z_trunc.write_bytes(('\ufeff' + '\r\n'.join(trunc_lines) + '\r\n').encode('utf-16-le'))

            # 3b) Corrupt payload bytes inside first provenance chunk
            corrupt_lines = list(clean_lines)
            corrupt_lines[note0_indices[0]] = corrupt_lines[note0_indices[0]][:-6] + '$$BAD!'
            z_corrupt = d / 'corrupt_prov.zmx'
            z_corrupt.write_bytes(('\ufeff' + '\r\n'.join(corrupt_lines) + '\r\n').encode('utf-16-le'))

            for label, bad_zmx in [('trunc', z_trunc), ('corrupt', z_corrupt)]:
                ex_bad = extract_zmx_text(bad_zmx)
                self.assertIn(PROVENANCE_TRUNCATED_ID, ex_bad['metadata']['upstream_coating_provenance'])
                with self.assertRaises(CoatingTransferError):
                    build_zmx_text(ex_bad, d / f'strict_blocked_{label}.zmx', strict=True)
                imp_bad_p = d / f'imp_{label}.ope.json'
                imp_bad = _call_tool('ope_convert_zmx', dict(
                    direction='zmx_to_ope', input_path=str(bad_zmx), out_path=str(imp_bad_p), engine='text',
                ), policy)
                self.assertIn(imp_bad['coating_transfer']['status'], ('unresolved', 'lossy'))
                self.assertFalse(imp_bad['coating_transfer']['strict_ok'])
                insp_bad = _call_tool('ope_inspect_system', dict(
                    input_path=str(bad_zmx), out_dir=str(d / f'insp_{label}'),
                    engine='text', render_plots=False, run_performance=False, coherence='independent',
                ), policy)
                self.assertIn(insp_bad['verification_tiers']['exchange_coatings']['status'], ('unresolved', 'lossy'))
                self.assertLess(insp_bad['quality']['score'], 100)
                self.assertEqual(insp_bad['quality']['overall_status'], 'warn')
                self.assertTrue(any('provenance_truncated' in msg for msg in insp_bad['quality']['issues']))
                reexp_bad = _call_tool('ope_convert_zmx', dict(
                    direction='ope_to_zmx', input_path=str(imp_bad_p), out_path=str(d / f'reexp_{label}.zmx'),
                    engine='text', strict=True,
                ), policy)
                self.assertEqual(reexp_bad['code'], 'COATING_TRANSFER_LOSS')
                ns_bad = merge_zmx_configs_to_nonseq(bad_zmx, engine='text')
                self.assertFalse(ns_bad['metadata']['coating_transfer']['strict_ok'])

    def test_object_and_image_coating_parity_text_and_native(self):
        from ope_optics.exchange_coatings import CoatingTransferError
        from ope_optics.zemax import COMPILER, DEFAULT_INSTALL, run_native
        from ope_optics.zemax_file import extract_zmx_text

        has_native = DEFAULT_INSTALL.is_dir() and COMPILER.is_file()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            d = Path(folder)
            base_m = examples('singlet', fmt='model')
            folded_m = examples('folded_mirror', fmt='model')
            folded_m['elements'].insert(0, dict(
                id='STOP', name='STOP', type='interface', enabled=True,
                position_mm=[0.0, 0.0, 20.0], rotation_deg=[0.0, 0.0, 0.0],
                parameters=dict(
                    geometry=dict(profile='conic', radius_mm=0.0, conic=0.0, asphere=[]),
                    aperture=dict(shape='circle', width_mm=12.0, height_mm=12.0, inner_mm=0.0),
                    interaction=dict(kind='stop', medium_before='ambient', medium_after='ambient'),
                ),
            ))
            folded_m['analysis']['stop_id'] = 'STOP'

            for layout_name, m_src in [('coaxial', base_m), ('3d_folded', folded_m)]:
                ex_clean = from_model(m_src)
                for row_idx, end_tag in [(0, 'obj'), (-1, 'img')]:
                    ex_50 = copy.deepcopy(ex_clean)
                    ex_50['rows'][row_idx]['coating'] = 'I.50'
                    z_t50 = d / f'{layout_name}_{end_tag}_i50_text.zmx'
                    rb_t50 = build_zmx_text(ex_50, z_t50, strict=True)['exchange']
                    self.assertEqual(rb_t50['rows'][row_idx].get('coating'), 'I.50')

                    ex_6 = copy.deepcopy(ex_clean)
                    ex_6['rows'][row_idx]['coating'] = 'I.6'
                    with self.assertRaises(CoatingTransferError):
                        build_zmx_text(ex_6, d / f'{layout_name}_{end_tag}_i6_strict_t.zmx', strict=True)
                    if has_native:
                        from ope_optics.exchange_publish import publish_zmx
                        from ope_optics.exchange_cli import _run_build_zemax
                        with self.assertRaises(CoatingTransferError):
                            publish_zmx(d / f'{layout_name}_{end_tag}_i6_strict_n.zmx', ex_6, _run_build_zemax, engine='native', strict=True, cache=d / 'zcache')

                if has_native:
                    # Verify BOTH OBJECT (rows[0]) and IMAGE (rows[-1]) COAT I.50 in one native build + cross-readback
                    ex_both = copy.deepcopy(ex_clean)
                    ex_both['rows'][0]['coating'] = 'I.50'
                    ex_both['rows'][-1]['coating'] = 'I.50'
                    z_nboth = d / f'{layout_name}_both_i50_native.zmx'
                    rb_nboth = run_native('build', z_nboth, exchange=ex_both, cache=d / 'zcache', timeout=90)['exchange']
                    self.assertEqual(rb_nboth['rows'][0].get('coating'), 'I.50')
                    self.assertEqual(rb_nboth['rows'][-1].get('coating'), 'I.50')
                    rb_tboth = extract_zmx_text(z_nboth)
                    self.assertEqual(rb_tboth['rows'][0].get('coating'), 'I.50')
                    self.assertEqual(rb_tboth['rows'][-1].get('coating'), 'I.50')
                    if layout_name == 'coaxial':
                        ex_img6 = copy.deepcopy(ex_clean)
                        ex_img6['rows'][-1]['coating'] = 'I.6'
                        with self.assertRaisesRegex(RuntimeError, 'not defined in coating file'):
                            run_native('build', d / 'coaxial_img_i6_ns_n.zmx', exchange=ex_img6, cache=d / 'zcache', timeout=90)

                # 3) to_model treats OBJECT and IMAGE coatings symmetrically as unresolved (neither has an active coating operator)
                for tok in ('I.50', 'I.6'):
                    ex_obj = copy.deepcopy(base_m)
                    ex_o = from_model(ex_obj)
                    ex_o['rows'][0]['coating'] = tok
                    ex_i = from_model(ex_obj)
                    ex_i['rows'][-1]['coating'] = tok
                    m_o = to_model(ex_o, cone_half_angle_rad=0.04)
                    m_i = to_model(ex_i, cone_half_angle_rad=0.04)
                    self.assertEqual(m_o['metadata']['coating_transfer']['status'], 'unresolved')
                    self.assertEqual(m_i['metadata']['coating_transfer']['status'], 'unresolved')
                    self.assertEqual(from_model(m_o)['rows'][0].get('coating'), tok)
                    self.assertEqual(from_model(m_i)['rows'][-1].get('coating'), tok)

            # 4) Tilted first active surface (rows[1] = M1 at [45,0,0] relative to OBJECT [0,0,0]) text vs native parity
            tilted_s1 = examples('folded_mirror', fmt='model')
            tilted_s1['analysis']['stop_id'] = 'M1'
            ex_tilt1 = from_model(tilted_s1)
            ex_tilt1['rows'][0]['coating'] = 'I.50'
            ex_tilt1['rows'][-1]['coating'] = 'I.50'
            z_tilt_txt = d / 'tilted_s1_text.zmx'
            rb_tilt_txt = build_zmx_text(ex_tilt1, z_tilt_txt, strict=True)['exchange']
            np.testing.assert_allclose(rb_tilt_txt['rows'][0]['rotation_deg'], [-45.0, 0.0, 0.0], atol=1e-9)
            np.testing.assert_allclose(rb_tilt_txt['rows'][1]['rotation_deg'], [0.0, 0.0, 0.0], atol=1e-9)
            np.testing.assert_allclose(rb_tilt_txt['rows'][2]['rotation_deg'], [-135.0, 0.0, 0.0], atol=1e-9)
            self.assertEqual(rb_tilt_txt['rows'][0].get('coating'), 'I.50')
            self.assertEqual(rb_tilt_txt['rows'][-1].get('coating'), 'I.50')
            m_tilt_imp = to_model(rb_tilt_txt, launch_z_mm=-50.0, beam_diameter_mm=10.0)
            tr_tilt = trace_model(m_tilt_imp, detail='summary')
            self.assertEqual(tr_tilt['counts']['received'], tr_tilt['counts']['released'])
            self.assertEqual(tr_tilt['counts']['received'], 197)
            rb_tilt_txt2 = build_zmx_text(rb_tilt_txt, d / 'tilted_s1_text2.zmx', strict=True)['exchange']
            np.testing.assert_allclose(rb_tilt_txt2['rows'][0]['rotation_deg'], [-45.0, 0.0, 0.0], atol=1e-9)
            if has_native:
                z_tilt_nat = d / 'tilted_s1_native.zmx'
                rb_tilt_nat = run_native('build', z_tilt_nat, exchange=ex_tilt1, cache=d / 'zcache', timeout=90)['exchange']
                np.testing.assert_allclose(rb_tilt_nat['rows'][0]['rotation_deg'], [-45.0, 0.0, 0.0], atol=1e-9)
                rb_tilt_nat2 = run_native('build', d / 'tilted_s1_native2.zmx', exchange=rb_tilt_nat, cache=d / 'zcache', timeout=90)['exchange']
                np.testing.assert_allclose(rb_tilt_nat2['rows'][0]['rotation_deg'], [-45.0, 0.0, 0.0], atol=1e-9)
                rb_cross = extract_zmx_text(z_tilt_nat)
                np.testing.assert_allclose(rb_cross['rows'][0]['rotation_deg'], [-45.0, 0.0, 0.0], atol=1e-9)
                self.assertEqual(rb_cross['rows'][0].get('coating'), 'I.50')
                self.assertEqual(rb_cross['rows'][-1].get('coating'), 'I.50')
                rb_nat_from_txt = run_native('extract', z_tilt_txt, cache=d / 'zcache', timeout=90)['exchange']
                np.testing.assert_allclose(rb_nat_from_txt['rows'][0]['rotation_deg'], [-45.0, 0.0, 0.0], atol=1e-9)

    def test_canonicalize_exchange_coatings_multipass_and_disk_idempotency(self):
        from ope_optics.exchange_coatings import canonicalize_exchange_coatings, exchange_report

        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            src_zmx = d / 'src.zmx'
            build_zmx_text(from_model(examples('singlet', fmt='model')), src_zmx, strict=True)
            imp_ex_path = d / 'imported.exchange.json'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(exchange(['import-zemax', str(src_zmx), '--engine', 'text', '--out', str(imp_ex_path)]), 0)

            imp_ex = json.loads(imp_ex_path.read_text(encoding='utf-8'))
            by_id = {r['id']: r for r in imp_ex['rows']}
            by_id['L1_front']['coating'] = dict(COATING, transmittance=0.50)  # projects to I.50 with R/A/phase loss
            by_id['L1_back']['coating'] = dict(
                type='multilayer',
                layers=[dict(n=1.62, k=0.03, thickness_nm=88.0), dict(n=2.12, k=0.05, thickness_nm=52.0)],
            )  # projects to None with stack loss

            c1, r1 = canonicalize_exchange_coatings(imp_ex)
            c2, r2 = canonicalize_exchange_coatings(c1)
            c3, r3 = canonicalize_exchange_coatings(c2)
            self.assertEqual(r1['status'], 'lossy')
            self.assertFalse(r1['strict_ok'])
            self.assertEqual(r1, r2)
            self.assertEqual(r2, r3)
            self.assertEqual(c1, c2)
            self.assertEqual(c2, c3)

            # Save 3-pass canonicalized exchange JSON to disk and verify CLI `validate` & `export-zemax --strict` still reject
            saved_canon = d / 'canon3.exchange.json'
            saved_canon.write_text(json.dumps(c3), encoding='utf-8')
            buf_val = io.StringIO()
            with contextlib.redirect_stdout(buf_val):
                self.assertEqual(exchange(['validate', str(saved_canon)]), 0)
            val_rep = json.loads(buf_val.getvalue())['coating_transfer']
            self.assertEqual(val_rep['status'], 'lossy')
            self.assertFalse(val_rep['strict_ok'])

            buf_exp = io.StringIO()
            with contextlib.redirect_stdout(buf_exp):
                self.assertEqual(exchange(['export-zemax', str(saved_canon), '--engine', 'text', '--out', str(d / 'blocked.zmx'), '--strict']), 2)
            self.assertEqual(json.loads(buf_exp.getvalue())['code'], 'COATING_TRANSFER_LOSS')

            # Now repair L1_front -> 'I.99' and L1_back -> 'AR': must recompute live to preserved (strict_ok=True)!
            repaired_ex = json.loads(saved_canon.read_text(encoding='utf-8'))
            rep_by_id = {r['id']: r for r in repaired_ex['rows']}
            rep_by_id['L1_front']['coating'] = 'I.99'
            rep_by_id['L1_back']['coating'] = 'AR'
            c_ok, r_ok = canonicalize_exchange_coatings(repaired_ex)
            self.assertEqual(r_ok['status'], 'preserved')
            self.assertTrue(r_ok['strict_ok'])
            self.assertEqual(exchange_report(c_ok)['status'], 'preserved')
            rep_path = d / 'repaired_canon.exchange.json'
            rep_path.write_text(json.dumps(repaired_ex), encoding='utf-8')
            buf_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ok):
                self.assertEqual(exchange(['export-zemax', str(rep_path), '--engine', 'text', '--out', str(d / 'ok.zmx'), '--strict']), 0)
            self.assertEqual(json.loads(buf_ok.getvalue())['coating_transfer']['status'], 'preserved')
