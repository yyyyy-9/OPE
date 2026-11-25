"""One-shot optical system simulation, multi-tier quality grading, and headless report/plot generation."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


from .agent_builder import diagnose_zero_hits
from .geometry_audit import _audit_normalized_model, _coerce_to_normalized_model, load_model_or_zmx


def inspect_system(
    source: str | Path | dict,
    *,
    out_dir: str | Path | None = None,
    coherence: str = 'auto',
    jones_uv: list | None = None,
    run_performance: bool = True,
    render_plots: bool = True,
    check_convergence: bool = False,
    config: int | None = None,
    agf_dir: str | None = None,
    engine: str = 'auto',
    apply_zmx_coatings: bool = True,
    force: bool = True,
) -> dict:
    """One-shot composite system inspection for Agents and interactive users.

    Executes:
      1. Model loading (`.ope.json` or deterministic `.zmx` conversion) & geometry description
      2. Deterministic 3D geometry & topological sequence sanity audit (`audit_optical_geometry`)
      3. Physical trace (`detail='full'` capped safely for display paths + full hits + optional unified `field_trace`)
      4. Sequential `performance` analysis when compatible (gracefully skipped on pure non-sequential splitters)
      5. Concise Markdown summary (`postprocess`)
      6. Headless visual plots (`dashboard.png`, `layout.png`, `detector_<id>.png`, `performance.png`)
    """
    from .api import execute
    from .optical_model import import_model, is_model, normalize, project_model
    from .postprocess import format_markdown, postprocess_result
    from .propagation import display_paths
    from .render import render_detector, render_layout, render_performance, render_system_dashboard

    raw = load_model_or_zmx(
        source,
        config=config,
        agf_dir=agf_dir,
        engine=engine,
        apply_zmx_coatings=apply_zmx_coatings,
    )
    model = _coerce_to_normalized_model(raw)

    geom = execute('geometry', model)

    try:
        geo_audit = _audit_normalized_model(model)
        geo_check: dict[str, Any] = dict(
            status=geo_audit['status'],
            chief_ray_reached_detector=geo_audit.get('chief_ray_reached_detector'),
            fields_audited=geo_audit.get('fields_audited', 1),
            rays_audited=geo_audit.get('rays_audited', 1),
            branches_audited=geo_audit.get('branches_audited', 0),
            findings_count=len(geo_audit.get('findings', [])),
            error_codes=[f['code'] for f in geo_audit.get('findings', []) if f.get('severity') == 'error'],
            warning_codes=[f['code'] for f in geo_audit.get('findings', []) if f.get('severity') == 'warning'],
        )
    except Exception as exc:
        geo_audit = dict(
            schema='ope-geometry-audit-v1',
            status='failed',
            mode=model.get('mode'),
            surfaces_count=0,
            fields_audited=0,
            rays_audited=0,
            branches_audited=0,
            chief_ray_reached_detector=False,
            error_type=type(exc).__name__,
            error=str(exc),
            findings=[dict(severity='error', code='audit_exception', surface_id=None, message=f'{type(exc).__name__}: {exc}')],
            surface_trace=[],
            field_audits=[],
            marginal_ray_summary=dict(launched=0, reached_detector=0, transmission_rate=None, clipped_by_nonstop_optics=0),
            branch_audits=[],
        )
        geo_check = dict(status='failed', error_type=type(exc).__name__, error=str(exc), findings_count=1, error_codes=['audit_exception'], warning_codes=[])

    trace_opts: dict[str, Any] = {'detail': 'full'}
    use_coherence = coherence
    # Check if model has diffusers/FP where coherent phase is undefined -> fallback cleanly to 'independent'
    has_incoherent_el = any(
        e.get('enabled', True) and (
            e.get('type') in ('diffuser', 'fp')
            or (e.get('type') == 'interface' and e.get('parameters', {}).get('interaction', {}).get('kind') in ('diffuser', 'fp'))
        )
        for e in model.get('elements', [])
    )
    if has_incoherent_el and use_coherence in ('auto', 'field_trace', 'coherent'):
        use_coherence = 'independent'

    # For point sources without jones_uv in 'auto' mode, geometric + performance is standard unless explicitly 'field_trace'
    if use_coherence == 'auto' and model['illumination']['kind'] == 'point' and jones_uv is None:
        use_coherence = 'independent'

    trace_opts['spatial_coherence'] = use_coherence
    if jones_uv is not None:
        trace_opts['jones_uv'] = jones_uv
    elif use_coherence in ('coherent', 'field_trace', 'auto') and use_coherence != 'independent':
        # Supply 45-deg balanced linear polarization if birefringent medium present so both o & e modes are excited!
        has_biref = any(v.get('model') == 'birefringent' for v in model.get('media', {}).values())
        trace_opts['jones_uv'] = [[1.0, 0.0], [1.0, 0.0]] if has_biref else [[1.0, 0.0], [0.0, 0.0]]

    coherence_fallback_reason = None
    try:
        trace_res = execute('trace', model, trace_opts)
    except ValueError as exc:
        if coherence == 'auto':
            coherence_fallback_reason = str(exc)
            trace_opts = {'detail': 'full', 'spatial_coherence': 'independent'}
            trace_res = execute('trace', model, trace_opts)
        else:
            raise

    used_coherence = trace_opts.get('spatial_coherence', 'independent')

    # Thin stored paths to <= 360 display paths after full hit extraction so JSON stays compact
    if len(trace_res.get('paths', [])) > 360:
        trace_res['paths'] = display_paths(trace_res['paths'], 360)

    perf_res = None
    perf_skipped_reason = None
    perf_check: dict[str, Any] = dict(status='not_checked', reason='run_performance=False')
    if run_performance:
        try:
            perf_res = execute('performance', model, {'grid_size': 17, 'fft_size': 128, 'defocus_samples': 9})
            failures = perf_res.get('failures') or []
            if failures:
                perf_check = dict(status='partial', analyses=len(perf_res.get('analyses', [])), failures_count=len(failures), reason=f'{len(failures)} field/wavelength performance failure(s)')
            else:
                perf_check = dict(status='passed', analyses=len(perf_res.get('analyses', [])))
        except ValueError as exc:
            perf_skipped_reason = str(exc)
            perf_check = dict(status='not_applicable', error_type='ValueError', reason=perf_skipped_reason)
        except Exception as exc:
            perf_skipped_reason = f'{type(exc).__name__}: {exc}'
            perf_check = dict(status='failed', error_type=type(exc).__name__, error=str(exc), reason=perf_skipped_reason)

    trace_summary = postprocess_result(trace_res)
    zero_hits = diagnose_zero_hits(model, trace_res)
    if zero_hits:
        trace_summary['zero_hit_diagnostics'] = zero_hits

    if not check_convergence:
        conv_res: dict[str, Any] = dict(
            schema='ope-coherent-convergence-v1',
            status='not_checked',
            converged=None,
            reason='Coherent convergence check was not requested (check_convergence=False).',
        )
    elif used_coherence not in ('coherent', 'field_trace', 'auto'):
        conv_res = dict(
            schema='ope-coherent-convergence-v1',
            status='not_applicable',
            converged=None,
            reason=f'Coherent convergence check is not applicable in {used_coherence!r} trace mode.',
        )
    else:
        from .interferometry import check_coherent_convergence
        try:
            raw_conv = check_coherent_convergence(
                model,
                jones_uv=trace_opts.get('jones_uv'),
                spatial_coherence=used_coherence,
            )
            conv_res = dict(raw_conv, status='passed' if raw_conv.get('converged') else 'not_converged')
        except Exception as exc:
            conv_res = dict(
                schema='ope-coherent-convergence-v1',
                status='failed',
                converged=False,
                error_type=type(exc).__name__,
                error=str(exc),
                reason=f'Coherent convergence check failed ({type(exc).__name__}): {exc}',
            )

    # Structured verification checks and deterministic quality score (0..100)
    budget_audit = trace_summary.get('budget_audit') or {}
    closure_err = abs(float(budget_audit.get('closure_error', 0.0) or 0.0))
    trans_eff = float(budget_audit.get('transmission_efficiency', 0.0) or 0.0)
    energy_check = dict(
        status='failed' if closure_err > 1e-3 else ('warning' if closure_err > 1e-6 else 'passed'),
        closure_error=closure_err,
        transmission_efficiency=trans_eff,
    )
    det_list = trace_summary.get('detectors') or []
    zero_det_ids = [d['detector_id'] for d in det_list if int(d.get('count', 0)) == 0]
    det_check = dict(
        status='zero_hits' if zero_det_ids else ('no_detectors' if not det_list else 'passed'),
        total_detectors=len(det_list),
        zero_hit_detectors=zero_det_ids,
    )
    coh_check = dict(
        status='fallback_independent' if coherence_fallback_reason else ('passed' if used_coherence != 'independent' else 'incoherent'),
        requested=coherence,
        used=used_coherence,
        reason=coherence_fallback_reason,
    )
    interf_rows = trace_summary.get('interference') or []
    audit_statuses = [r.get('truncation_audit', {}).get('status') for r in interf_rows if isinstance(r.get('truncation_audit'), dict)]
    if not audit_statuses:
        trunc_check: dict[str, Any] = dict(status='not_applicable')
    elif 'passivity_violated' in audit_statuses:
        trunc_check = dict(status='passivity_violated', affected_rows=audit_statuses.count('passivity_violated'))
    elif 'truncation_warning' in audit_statuses:
        trunc_check = dict(status='truncation_warning', affected_rows=audit_statuses.count('truncation_warning'))
    else:
        trunc_check = dict(status='within_bound', checked_rows=len(audit_statuses))

    conv_check = dict(
        status=conv_res['status'],
        converged=conv_res.get('converged'),
        recommended_max_events=conv_res.get('recommended_max_events'),
        reason=conv_res.get('reason'),
    )
    if conv_res['status'] == 'failed':
        conv_check['error_type'] = conv_res.get('error_type')
        conv_check['error'] = conv_res.get('error')

    from .spatial_coherence import coherent_omitted_power_breakdown

    omitted_acct = coherent_omitted_power_breakdown(trace_res.get('budget'))
    checks = dict(
        geometry_sanity=geo_check,
        energy_closure=energy_check,
        detector_reception=det_check,
        coherence_trace=coh_check,
        truncation_audit=trunc_check,
        coherent_convergence=conv_check,
        performance=perf_check,
    )

    # Explicit 4-tier verification breakdown separating model geometry validity from numerical credibility
    ray_samples_launched = int((trace_res.get('counts') or {}).get('released', 0) or 0)
    det_pixel_counts = {
        str(r['detector_id']): int(np.sum(np.asarray(r.get('valid_pixels', []), dtype=bool)))
        for r in interf_rows
        if r.get('valid_pixels') is not None
    }
    if ray_samples_launched == 0:
        samp_status = 'not_applicable'
        samp_note = 'No rays were released.'
    elif (ray_samples_launched < 9 and model['illumination'].get('kind') != 'point') or any(v < 4 for v in det_pixel_counts.values()):
        samp_status = 'warning'
        samp_note = f'Low sampling density (released={ray_samples_launched}, valid_pixels={det_pixel_counts}); refine ray/pixel grid to confirm convergence.'
    else:
        samp_status = 'not_checked'
        samp_note = f'Single sampling resolution traced (released={ray_samples_launched}); run a ray/pixel grid refinement sweep to confirm sampling convergence.'

    if trunc_check['status'] == 'passivity_violated':
        pt_status = 'passivity_violated'
    elif conv_check['status'] in ('failed', 'not_converged'):
        pt_status = conv_check['status']
    elif trunc_check['status'] == 'truncation_warning':
        pt_status = 'truncation_warning'
    elif conv_check['status'] == 'passed' and trunc_check['status'] in ('within_bound', 'not_applicable'):
        pt_status = 'verified_converged'
    elif trunc_check['status'] == 'within_bound':
        pt_status = 'within_bound_unverified_sweep'
    else:
        pt_status = 'not_applicable'

    passivity_ok_all = (trunc_check['status'] != 'passivity_violated') and (conv_res.get('status') != 'not_converged' or all(s.get('passivity_ok', True) for s in (conv_res.get('steps') or [])))
    if energy_check['status'] == 'failed' or not passivity_ok_all or perf_check['status'] == 'failed':
        phys_status = 'failed'
    elif energy_check['status'] == 'warning' or perf_check['status'] == 'partial':
        phys_status = 'warning'
    else:
        phys_status = 'internal_checks_passed'

    verification_tiers = dict(
        geometry_sanity=dict(
            status=geo_check['status'],
            fields_audited=geo_audit.get('fields_audited', 1),
            rays_audited=geo_audit.get('rays_audited', 1),
            branches_audited=geo_audit.get('branches_audited', 0),
            findings_count=geo_check['findings_count'],
            note='Multi-field, marginal-ray, and branch 3D optical geometry/sequence sanity check.',
        ),
        sampling_convergence=dict(
            status=samp_status,
            ray_samples_launched=ray_samples_launched,
            detector_valid_pixels=det_pixel_counts,
            note=samp_note,
        ),
        path_truncation=dict(
            status=pt_status,
            truncated_power=omitted_acct['truncated_power'],
            untraced_reflection_power=omitted_acct['untraced_reflection_power'],
            omitted_incoherent_power=omitted_acct['omitted_incoherent_power'],
            total_untraced_power=omitted_acct['total_untraced_power'],
            omitted_power_definition=omitted_acct['omitted_power_definition'],
            convergence_sweep_status=conv_check['status'],
        ),
        physics_benchmark=dict(
            status=phys_status,
            energy_closure_status=energy_check['status'],
            closure_error=closure_err,
            passivity_ok=bool(passivity_ok_all),
            sequential_iq_status=perf_check['status'],
            external_reference_verified=False,
            note='Internal conservation & sequential IQ checks only; external native/analytic benchmark was not executed in this call.',
        ),
    )

    from .exchange_coatings import inspection_report
    exchange_check = inspection_report(model)
    verification_tiers['exchange_coatings'] = exchange_check

    score = 100
    issues: list[str] = []
    if geo_check['status'] == 'failed':
        score -= 45
        for f in geo_audit.get('findings', []):
            if f.get('severity') == 'error':
                issues.append(f"[{f.get('code')}] {f.get('message')}")
    elif geo_check['status'] == 'warning':
        score -= 15
        for f in geo_audit.get('findings', []):
            if f.get('severity') == 'warning':
                issues.append(f"[{f.get('code')}] {f.get('message')}")
    if det_check['status'] == 'zero_hits':
        score -= 35
        issues.append(f'zero_hits on detector(s): {zero_det_ids}')
    if energy_check['status'] == 'failed':
        score -= 25
        issues.append(f'energy_closure_error={closure_err:.3e}')
    elif energy_check['status'] == 'warning':
        score -= 5
        issues.append(f'energy_closure_warning={closure_err:.3e}')
    if trunc_check['status'] == 'passivity_violated':
        score -= 30
        issues.append('coherent passivity violated (P_coh > P_launched); increase tracing.max_events')
    elif trunc_check['status'] == 'truncation_warning':
        score -= 15
        issues.append('coherent truncation amplitude error bound > 1%')
    if conv_check['status'] == 'failed':
        score -= 25
        issues.append(f'coherent_convergence check failed: {conv_check.get("error")}')
    elif conv_check['status'] == 'not_converged':
        score -= 25
        issues.append(f'coherent_convergence not converged (recommended max_events={conv_check.get("recommended_max_events")})')
    if perf_check['status'] == 'failed':
        score -= 15
        issues.append(f'performance check failed: {perf_check.get("error")}')
    if coh_check['status'] == 'fallback_independent':
        score -= 10
        issues.append(f'coherence auto fell back to independent: {coherence_fallback_reason}')
    if det_list and trans_eff < 0.05 and det_check['status'] != 'zero_hits':
        score -= 10
        issues.append(f'low transmission efficiency ({trans_eff * 100:.2f}%)')
    if exchange_check['affected_surfaces']:
        score -= 15 if exchange_check['status'] == 'lossy' else 10
        for surf in exchange_check['affected_surfaces']:
            sid = surf.get('surface_id', '?')
            tok = surf.get('zmx_token') or 'none'
            st = surf.get('status', 'lossy')
            lost_props = ', '.join(dict.fromkeys(
                str(l.get('property')) for l in (surf.get('losses') or []) if isinstance(l, dict) and l.get('property')
            )) or 'unspecified coating fidelity loss'
            origin = 'upstream ZMX export coating loss' if surf.get('upstream_export_loss') else 'ZMX coating transfer issue'
            issues.append(f'[coating_{st}] {sid} (COAT {tok}): {origin} — {lost_props}')

    score = max(0, min(100, int(score)))
    grade = 'A' if score >= 90 else ('B' if score >= 80 else ('C' if score >= 70 else ('D' if score >= 55 else 'F')))
    has_fail = (
        geo_check['status'] == 'failed'
        or det_check['status'] == 'zero_hits'
        or energy_check['status'] == 'failed'
        or trunc_check['status'] == 'passivity_violated'
        or conv_check['status'] in ('failed', 'not_converged')
        or perf_check['status'] == 'failed'
    )
    overall_status = 'fail' if has_fail else ('warn' if issues else 'pass')
    unverified_dims: list[str] = []
    if exchange_check['affected_surfaces']:
        unverified_dims.append('exchange_coatings')
    if samp_status in ('not_checked', 'warning'):
        unverified_dims.append('sampling_convergence')
    if pt_status == 'within_bound_unverified_sweep':
        unverified_dims.append('path_truncation_sweep')
    unverified_dims.append('external_physics_benchmark')
    numerical_fail = (
        det_check['status'] == 'zero_hits'
        or energy_check['status'] == 'failed'
        or trunc_check['status'] == 'passivity_violated'
        or conv_check['status'] in ('failed', 'not_converged')
        or perf_check['status'] == 'failed'
    )
    numerical_credibility = 'untrusted' if numerical_fail else ('provisional' if (unverified_dims or issues) else 'verified')
    quality = dict(
        score_scope='workflow and internal checks', score=score,
        grade=grade,
        overall_status=overall_status,
        geometry_valid=(geo_check['status'] == 'passed'),
        geometry_status=geo_check['status'],
        numerical_credibility=numerical_credibility,
        unverified_dimensions=unverified_dims,
        issues=issues,
    )

    tiers_md = '\n'.join([
        f"## Numerical credibility · {numerical_credibility}",
        '',
        '### Verification Tiers (Geometry vs Numerical Credibility)',
        '| Dimension | Status | Key Detail |',
        '|---|---|---|',
        f"| Model Geometry Sanity | `{verification_tiers['geometry_sanity']['status']}` | fields={geo_audit.get('fields_audited', 1)}, rays={geo_audit.get('rays_audited', 1)}, branches={geo_audit.get('branches_audited', 0)}, findings={geo_check['findings_count']} |",
        f"| Sampling Convergence | `{verification_tiers['sampling_convergence']['status']}` | released={ray_samples_launched} ({samp_note}) |",
        f"| Path Truncation / Coherence | `{verification_tiers['path_truncation']['status']}` | omitted(truncated)={omitted_acct['omitted_incoherent_power']:.4g}, untraced_refl={omitted_acct['untraced_reflection_power']:.4g}, sweep=`{conv_check['status']}` |",
        f"| ZMX coating transfer | `{exchange_check['status']}` | affected surfaces: {', '.join(r['surface_id'] for r in exchange_check['affected_surfaces']) or 'none'} |",
        f"| Physics Benchmark / Conservation | `{verification_tiers['physics_benchmark']['status']}` | closure_err={closure_err:.3e}, passivity_ok=`{passivity_ok_all}`, external_ref=`False` |",
        '',
        f"- **Geometry Valid**: `{quality['geometry_valid']}` | **Numerical Credibility**: `{quality['numerical_credibility']}` | **Unverified Dimensions**: `{unverified_dims}`",
    ])

    md_sections = [tiers_md]
    if exchange_check['affected_surfaces']:
        coat_lines = [
            '### ZMX Coating Transfer Warnings',
            '| Surface | COAT Token | Status | Lost / Unresolved Properties |',
            '|---|---|---|---|',
        ]
        for surf in exchange_check['affected_surfaces']:
            loss_desc = '; '.join(
                f"`{l.get('property')}` ({l.get('source')} -> {l.get('destination')})"
                for l in (surf.get('losses') or []) if isinstance(l, dict)
            ) or (surf.get('note') or 'unspecified')
            coat_lines.append(
                f"| `{surf.get('surface_id', '?')}` | `{surf.get('zmx_token') or 'none'}` | `{surf.get('status', 'lossy')}` | {loss_desc} |"
            )
        md_sections.append('\n'.join(coat_lines))
    if geo_audit['status'] != 'passed':
        md_sections.append(format_markdown(geo_audit).strip())
    md_sections.append(format_markdown(trace_summary).strip())
    if coherence_fallback_reason:
        md_sections.append(f"> **Warning (Coherence Fallback)**: Requested `{coherence}`, fell back to `independent` ({coherence_fallback_reason}).")
    if conv_res['status'] in ('passed', 'not_converged', 'failed', 'not_applicable'):
        md_sections.append(format_markdown(conv_res).strip())
    if perf_res is not None:
        md_sections.append(format_markdown(postprocess_result(perf_res)).strip())
    elif perf_check['status'] == 'failed':
        md_sections.append(f"> **Error**: Sequential `performance` check **FAILED** ({perf_skipped_reason}).")
    elif perf_skipped_reason:
        md_sections.append(f"> Note: Sequential `performance` not applicable ({perf_skipped_reason}).")
    markdown_report = '\n\n'.join(md_sections) + '\n'

    written_files = []
    if out_dir is not None:
        od = Path(out_dir)
        if od.exists() and not force and any(od.iterdir()):
            raise FileExistsError(f'Output directory not empty; use --force: {od}')
        od.mkdir(parents=True, exist_ok=True)

        def _save_json(name: str, obj: Any):
            fp = od / name
            txt = json.dumps(obj, ensure_ascii=True, indent=2, allow_nan=False) + '\n'
            fp.write_text(txt, encoding='utf-8')
            written_files.append(dict(kind='json', name=name, path=str(fp.resolve()), bytes=fp.stat().st_size))

        _save_json('model.ope.json', model)
        _save_json('geometry_audit.json', geo_audit)
        _save_json('trace.json', trace_res)
        if conv_res['status'] != 'not_checked':
            _save_json('convergence.json', conv_res)
        if perf_res is not None:
            _save_json('performance.json', perf_res)
        rep_p = od / 'report.md'
        rep_p.write_text(markdown_report, encoding='utf-8')
        written_files.append(dict(kind='markdown', name='report.md', path=str(rep_p.resolve()), bytes=rep_p.stat().st_size))

        if render_plots:
            dash = render_system_dashboard(model, trace_res, od / 'dashboard.png', perf_doc=perf_res)
            written_files.append(dict(kind='plot_dashboard', **dash))
            lay = render_layout(model, trace_res, od / 'layout.png')
            written_files.append(dict(kind='plot_layout', **lay))
            for d in trace_res.get('detectors', []):
                if d.get('count', 0) > 0 or any(r.get('detector_id') == d['id'] for r in trace_res.get('interference', [])):
                    det_plot = render_detector(trace_res, od / f"detector_{d['id']}.png", detector_id=d['id'])
                    written_files.append(dict(kind='plot_detector', detector_id=d['id'], **det_plot))
            if perf_res is not None:
                p_plot = render_performance(perf_res, od / 'performance.png')
                written_files.append(dict(kind='plot_performance', **p_plot))

    perf_summary = None
    if perf_res is not None:
        p_an = perf_res.get('analyses') or []
        spot_vals = [float(a['spot']['rms_radius_mm']) for a in p_an if a.get('spot', {}).get('rms_radius_mm') is not None]
        opd_vals = [float(a['wavefront']['rms_nm']) for a in p_an if a.get('wavefront', {}).get('rms_nm') is not None]
        perf_summary = dict(
            analyses_count=len(p_an),
            worst_spot_rms_mm=max(spot_vals) if spot_vals else None,
            worst_opd_rms_nm=max(opd_vals) if opd_vals else None,
            failures_count=len(perf_res.get('failures') or []),
        )

    return dict(
        schema='ope-system-inspection-v1',
        model_id=model.get('id'),
        model_name=model.get('name'),
        surfaces_count=len(geom.get('surfaces') or geom.get('frame', {}).get('model', {}).get('stages') or geom.get('frame', {}).get('model', {}).get('surfaces') or []),
        coherence_mode_used=used_coherence,
        verification_tiers=verification_tiers,
        quality=quality,
        checks=checks,
        geometry_audit=geo_audit,
        budget=budget_audit,
        detectors=det_list,
        zero_hit_diagnostics=zero_hits,
        interference=interf_rows,
        convergence_status=conv_res['status'],
        convergence=conv_res,
        channel_operators=[
            op
            for row in trace_res.get('interference', [])
            for op in row.get('channel_operators', [])
        ],
        performance_available=perf_res is not None,
        performance_status=perf_check['status'],
        performance_skipped_reason=perf_skipped_reason,
        performance_summary=perf_summary,
        markdown_report=markdown_report,
        files=written_files,
    )
