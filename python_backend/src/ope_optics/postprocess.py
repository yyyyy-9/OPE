"""Structured guide and quantitative result post-processing for CLI and AI agents."""
import csv
import io
import json
import numpy as np


def _guide_payload():
    from .mcp_server import TOOLS
    return dict(
        schema='ope-cli-guide-v1',
        conventions=dict(
            authoritative_model='ope-optical-model-v1 (also accepts ope-optical-project-v1 using active_model_id)',
            units=dict(length='mm', wavelength='nm', spectral_width_and_scan='pm', rotation_deg='deg (active Rz @ Ry @ Rx)', divergence='mrad, legacy full angle or illumination.extended.width'),
            aperture_difference='OPE aperture width_mm/height_mm are FULL dimensions (circle diameter), NOT Zemax semi-diameters',
            signed_distance='Prescription spacing T is signed projection onto surface normal (not OPL); set interaction.virtual_propagation=true when stepping virtually backwards to a refracting/reflecting/detector surface',
        ),
        workflow=[
            r'0. Discover exact flags for any single command in compact JSON: optics.cmd schema <command> (or `optics.cmd schema` to list all commands; use `.\optics.cmd` in PowerShell)',
            '1. One-shot system simulation + report + PNG plots: optics.cmd inspect <model.json|sys.zmx> --coherence auto --out-dir out_inspect --force',
            '2. Inspect or generate a model archetype: optics.cmd examples keplerian_expander --format model --out model.json --force (or `optics.cmd capabilities --summary`)',
            '3. Build & align 3D optical systems semantically (no manual Euler math): optics.cmd add-element model.json --type lens --focal-mm 60 --after M1 --spacing-mm 40 --out m2.json --force && optics.cmd auto-focus m2.json --out m3.json --force',
            '4. Edit safely on a copy by element ID: optics.cmd patch model.json --set /elements/@L1/parameters/thickness_mm=3.5 --out m_edit.json --force',
            '5. Unified field trace across caustics & tilted planes: optics.cmd trace m_edit.json --coherence field_trace --plot --out-dir out_trace --force',
            '6. Verify multi-reflection coherent convergence: optics.cmd convergence m_edit.json --events 6,10,16 --format markdown',
            '7. Post-process interferometry (multi-config superposition, .npz archive, route remix, FTPSI): optics.cmd interferometry cavity.zmx --mode sequential_superposition --configs 1,2,3 --out-plot fringes.png --force',
            '8. Extract metrics without custom parsing: optics.cmd postprocess out_trace/result.json --format markdown',
            '9. Headless plot rendering (any JSON): optics.cmd render out_trace/result.json --out dashboard.png --force',
            f'10. Native STDIO MCP server for AI clients ({len(TOOLS)} tools, workspace sandbox): optics-mcp.cmd --workdir <dir> (or python -m ope_optics.mcp_server)',
        ],
        zemax_workflow=[
            '1. Read-only ZMX inspection (configs, MCE operands, glasses, ignored rows): optics.cmd exchange inspect-zmx multi.zmx',
            '2. Split multi-config .zmx into clean independent single-config .zmx files (strips HIDE/IGNR ignored rows): optics.cmd exchange split-configs multi.zmx --out-dir out_split --force (or standalone `exchange strip-ignored`)',
            '3. Deterministic ZMX -> OPE conversion with automatic DIAM=0 sequential ray-envelope aperture healing & 3D geometry audit (NEVER hand-parse .zmx coordinates in LLM text): optics.cmd exchange zmx-to-ope sys.zmx --config 1 --engine text --out sys.ope.json --force',
            '4. Multi-config cavity physical non-sequential merge: optics.cmd exchange zmx-to-nonseq cavity.zmx --detector-placement cavity_inline --ar-upstream --out cav_ns.ope.json --force',
            '5. Fast standalone 3D vertex/aperture/sequence sanity check: optics.cmd audit sys.ope.json --format markdown (or MCP ope_audit_geometry)',
            '6. Direct one-step OPE -> ZMX with strict coating gate & lossless MFE passthrough: optics.cmd exchange ope-to-zmx sys.ope.json --engine text --strict --out sys_out.zmx --force',
            '7. Compare OPE vs OpticStudio ray-by-ray (when ZOS-API is installed): optics.cmd exchange compare sys.zmx --wave 1 --grid 9 --out cmp.json --force',
        ],
        cli_tips=[
            'Extended sources: optics.cmd schema source or MCP ope_source. See docs/EXTENDED_SOURCES.md. Use --model-out for a portable model and --out for diagnostics.',
            'All file-taking commands accept the input path EITHER positionally (`trace model.json`) OR via `--input model.json`.',
            'On Windows PowerShell / cmd.exe, prefer native flags (`--coherence field_trace`) or `--options-file opts.json` instead of nested escaped JSON in `--options`.',
            'Avoid flooding LLM context with large stdout JSON: pass `--out <file>` / `--out-dir <dir>`, or pass `--compact` / `--max-stdout-kb 32` on `trace`, `geometry`, `inspect`, `performance`, and `capabilities`.',
        ],
        result_field_map={
            'ope-optical-trace-v1': {
                'budget': 'Launched, detected, escaped, absorbed, truncated, untraced_reflection, functional_rejection (verify energy balance)',
                'counts': 'released, paths, processed, source_truncated, received, spawned',
                'detectors': 'Aggregate per-detector count, weight, centroid_mm [u,v], rms_radius_mm across all fields/wavelengths',
                'interference': 'With jones_uv and spatial_coherence=coherent: per-wavelength pixel_power[v][u], valid_pixels[v][u], physical detector size, and single-field summaries. Export CSV with --kind interference or binary per-route complex fields with --kind interference_npz; analyze with postprocess <file.npz>.',
                'hits': 'All detector hit samples under --detail hits/display/full: detector_id, field_id, wavelength_nm, u_mm, v_mm, position_mm [X,Y,Z], direction, weight, pixel [u,v], opl_mm, field {re,im}',
                'paths': 'All paths if --detail full, or stratified <=360 display paths if --detail display (empty for hits/summary)',
            },
            'ope-performance-v1': {
                'analyses': 'List per (field_id, wavelength_nm): spot.rms_radius_mm, wavefront.{rms_nm,pv_nm}, image_na, pupil_coverage, psf.{available,reason}',
                'fields': 'Per-field MTF (geometric/diffraction tangential/sagittal) and through_focus defocus sweep',
                'distortion_and_seidel': 'distortion.points[] and seidel_basis OPD polynomial fit',
            },
            'ope-optical-description-v1': {
                'frame.model.surfaces': 'Compiled ordered optical surfaces with global position_mm, rotation_deg, radius_mm, aperture, media',
                'frame.model.bodies': 'Closed glass volumes between refracting/mirror surfaces (display-only)',
            },
        },
        postprocess_tips=[
            'Use postprocess on any trace result to get per-(detector, field_id, wavelength_nm) spot RMS, R50/R80/R95, chief ray position/direction/OPL, coherent pixel interference contrast, and route signatures.',
            'Do not average or trust paths[] length for counts under --detail display; always read detectors[] / hits[] or postprocess.',
        ],
    )


def guide_data(topic='all'):
    payload = _guide_payload()
    if topic in ('all', None):
        return payload
    key_map = dict(overview='workflow', modeling='conventions', results='result_field_map', zemax='zemax_workflow', postprocess='postprocess_tips')
    if topic not in key_map:
        raise ValueError('Unknown guide topic: ' + str(topic))
    return {'schema':'ope-cli-guide-v1','topic':topic,'conventions':payload['conventions'],key_map[topic]:payload[key_map[topic]]}


def _encircled_radii(du, dv, weights, fractions=(0.5, 0.8, 0.95)):
    if not len(du) or weights.sum() <= 0:
        return {f'r{int(f * 100)}_mm': None for f in fractions}
    r = np.hypot(du, dv)
    order = np.argsort(r)
    r_sorted = r[order]
    cum = np.cumsum(weights[order]) / weights.sum()
    out = {}
    for f in fractions:
        idx = int(np.searchsorted(cum, f, side='left'))
        idx = min(idx, len(r_sorted) - 1)
        out[f'r{int(f * 100)}_mm'] = float(r_sorted[idx])
    return out


def _spot_group(hits):
    """Same centroid, RMS and encircled-energy conventions for every hit group."""
    from .analysis import spot_statistics
    weights=np.asarray([h['weight'] for h in hits],float)
    uv=np.asarray([[h['u_mm'],h['v_mm']] for h in hits],float)
    xyz=np.asarray([h['position_mm'] for h in hits],float)
    # Legacy zero-total groups retain the arithmetic location, with zero radiometric weight.
    average_weights=weights if weights.sum()>0 else None
    spot=spot_statistics(uv,average_weights)
    delta=uv-np.asarray(spot['centroid_mm'])
    limits=dict(u_bounds_mm=[float(uv[:,0].min()),float(uv[:,0].max())],
                v_bounds_mm=[float(uv[:,1].min()),float(uv[:,1].max())])
    group=dict(count=len(hits),weight=float(weights.sum()),centroid_uv_mm=spot['centroid_mm'],
               rms_radius_mm=spot['rms_radius_mm'],**_encircled_radii(delta[:,0],delta[:,1],weights),
               global_centroid_mm=np.average(xyz,axis=0,weights=average_weights).tolist())
    return group,average_weights,limits


def _summarize_trace(doc, *, detector=None, field=None, wavelength_nm=None, surface=None, top=10):
    hits = doc.get('hits', [])
    if detector is not None:
        hits = [h for h in hits if h['detector_id'] == detector]
    if field is not None:
        hits = [h for h in hits if h.get('field_id') == field]
    if wavelength_nm is not None:
        hits = [h for h in hits if abs(float(h['wavelength_nm']) - float(wavelength_nm)) <= 1e-6]

    counts = doc.get('counts', {})
    budget = doc.get('budget', {})
    launched = float(budget.get('launched', 0.) or 0.)
    non_launch = sum(float(v) for k, v in budget.items() if k != 'launched') if budget else 0.
    budget_audit = dict(
        launched_weight=launched,
        detected_weight=float(budget.get('detected', 0.)),
        escaped_weight=float(budget.get('escaped', 0.)),
        absorbed_weight=float(budget.get('absorbed', 0.)),
        truncated_weight=float(budget.get('truncated', 0.)),
        untraced_reflection_weight=float(budget.get('untraced_reflection', 0.)),
        functional_rejection_weight=float(budget.get('functional_rejection', 0.)),
        error_weight=float(budget.get('error', 0.)),
        closure_error=float(launched - non_launch) if budget else 0.,
        transmission_efficiency=(float(budget.get('detected', 0.)) / launched) if launched > 0 else 0.,
        all_paths_kept=(len(doc.get('paths', [])) == counts.get('paths', len(doc.get('paths', [])))),
        stored_paths=len(doc.get('paths', [])),
        total_paths=counts.get('paths', len(doc.get('paths', []))),
        source_truncated_count=counts.get('source_truncated', 0),
        warnings=doc.get('warnings', []),
    )

    det_groups = {}
    for h in hits:
        det_groups.setdefault(h['detector_id'], []).append(h)
    detectors_out = []
    for det_id, items in sorted(det_groups.items()):
        group,_,bounds = _spot_group(items)
        detectors_out.append(dict(detector_id=det_id, **group, **bounds,
                                  fraction_of_launched=group['weight']/launched if launched>0 else 0.))
    # Ensure declared empty detectors remain visible if unfiltered
    if detector is None and field is None and wavelength_nm is None:
        seen = {d['detector_id'] for d in detectors_out}
        for d in doc.get('detectors', []):
            if d['id'] not in seen:
                detectors_out.append(dict(detector_id=d['id'], count=d.get('count', 0), weight=d.get('weight', 0.),
                                          fraction_of_launched=0., centroid_uv_mm=d.get('centroid_mm'), rms_radius_mm=d.get('rms_radius_mm'),
                                          r50_mm=None, r80_mm=None, r95_mm=None, u_bounds_mm=None, v_bounds_mm=None, global_centroid_mm=None))

    fw_groups = {}
    path_by_id = {p['id']: p for p in doc.get('paths', [])}
    for h in hits:
        key = (h['detector_id'], str(h.get('field_id', 'field_0')), float(h['wavelength_nm']))
        fw_groups.setdefault(key, []).append(h)
    by_field_wavelength = []
    for (det_id, fid, lam), items in sorted(fw_groups.items()):
        group, weights, _ = _spot_group(items)
        cu,cv = group['centroid_uv_mm']
        centers = [h for h in items if h.get('pupil_center')]
        def distance_key(hit):
            return ((hit['u_mm']-cu)**2+(hit['v_mm']-cv)**2,-hit['weight'],hit.get('source_id',0),hit.get('ray_id',''))
        chief = min(centers or items,key=distance_key)
        chief_opl = chief.get('opl_mm')
        if chief_opl is None:
            matched_path = path_by_id.get(chief.get('ray_id'))
            if matched_path is not None and matched_path.get('opl_available', True):
                chief_opl = matched_path.get('opl_mm')
        chief_out = dict(method='launch_pupil_center' if centers else 'nearest_centroid_proxy',source_id=chief.get('source_id'), uv_mm=[chief['u_mm'], chief['v_mm']],
                         position_mm=chief['position_mm'], direction=chief['direction'],
                         opl_mm=chief_opl, weight=chief['weight'])
        directions=np.asarray([h['direction'] for h in items],float)
        by_field_wavelength.append(dict(detector_id=det_id,field_id=fid,wavelength_nm=lam,**group,
            mean_direction=np.average(directions,axis=0,weights=weights).tolist(),chief_ray=chief_out))

    from .coherent import detector_contrasts
    recorded = doc.get('interference')
    if recorded is None:
        interference = detector_contrasts(hits)
    else:
        interference = []
        for row in recorded:
            if detector is not None and row['detector_id'] != detector:
                continue
            if wavelength_nm is not None and abs(row['wavelength_nm'] - wavelength_nm) > 1e-6:
                continue
            if field is None:
                interference.append({k:v for k,v in row.items() if k not in ('pixel_power','valid_pixels','field_summaries')})
            elif row.get('spatial_coherence') in ('coherent', 'field_trace', 'auto'):
                for sample in row['field_summaries']:
                    if sample['field_id'] == field:
                        interference.append(dict(sample, detector_id=row['detector_id'], wavelength_nm=row['wavelength_nm'], spatial_coherence=row['spatial_coherence']))
        if field is not None and not any(row.get('spatial_coherence') in ('coherent', 'field_trace', 'auto') for row in recorded):
            interference = detector_contrasts(hits)

    routes = []
    paths = doc.get('paths', [])
    if paths:
        r_map = {}
        for p in paths:
            evs = [e for e in p.get('events', []) if e.get('accepted', True)]
            sig = tuple((e['surface_id'], e['interaction']) for e in evs)
            if not sig:
                continue
            row = r_map.setdefault(sig, dict(count=0, weight=0., detectors=set(), seq=[dict(surface_id=s, interaction=a) for s, a in sig]))
            row['count'] += 1
            row['weight'] += float(p.get('weight', 0.))
            for h in [e for e in evs if e['interaction'] == 'detector']:
                row['detectors'].add(h['surface_id'])
        ordered = sorted(r_map.values(), key=lambda x: (-x['weight'], -x['count']))[:max(1, int(top))]
        routes = [dict(route_index=i + 1, count=r['count'], weight=r['weight'], detectors=sorted(r['detectors']),
                       surface_ids=[s['surface_id'] for s in r['seq']], tracing_sequence=r['seq']) for i, r in enumerate(ordered)]

    surfaces_out = []
    if paths and (surface is not None or budget_audit['all_paths_kept']):
        s_map = {}
        for p in paths:
            for e in p.get('events', []):
                sid = e['surface_id']
                if surface is not None and sid != surface:
                    continue
                row = s_map.setdefault(sid, dict(accepted=0, clipped=0, positions=[], opls=[], weights=[]))
                if e.get('accepted', True):
                    row['accepted'] += 1
                    row['positions'].append(e['position_mm'])
                    if e.get('opl_mm') is not None:
                        row['opls'].append(float(e['opl_mm']))
                    row['weights'].append(float(e.get('weight', 0.)))
                else:
                    row['clipped'] += 1
        for sid, row in s_map.items():
            pts = np.array(row['positions'], float) if row['positions'] else None
            surfaces_out.append(dict(
                surface_id=sid, accepted_count=row['accepted'], clipped_count=row['clipped'],
                total_weight=float(sum(row['weights'])),
                xyz_min_mm=pts.min(axis=0).tolist() if pts is not None else None,
                xyz_max_mm=pts.max(axis=0).tolist() if pts is not None else None,
                opl_min_mm=min(row['opls']) if row['opls'] else None,
                opl_max_mm=max(row['opls']) if row['opls'] else None,
            ))

    zero_hits = []
    model_doc = doc.get('model') or (doc.get('execution', {}).get('request', {}).get('document') if isinstance(doc.get('execution'), dict) else None)
    if model_doc and any(d['count'] == 0 for d in detectors_out):
        from .agent_tools import diagnose_zero_hits
        try:
            zero_hits = diagnose_zero_hits(model_doc, doc)
        except Exception:
            zero_hits = []

    out_summary = dict(
        schema='ope-postprocess-v1',
        source_schema=doc.get('schema', 'ope-optical-trace-v1'),
        filters=dict(detector=detector, field=field, wavelength_nm=wavelength_nm, surface=surface),
        budget_audit=budget_audit,
        detectors=detectors_out,
        by_field_wavelength=by_field_wavelength,
        interference=interference,
        routes=routes,
        surfaces=surfaces_out,
    )
    if zero_hits:
        out_summary['zero_hit_diagnostics'] = zero_hits
    return out_summary


def _summarize_performance(doc, *, field=None, wavelength_nm=None):
    analyses = doc.get('analyses', [])
    if field is not None:
        analyses = [a for a in analyses if a.get('field_id') == field]
    if wavelength_nm is not None:
        analyses = [a for a in analyses if abs(float(a['wavelength_nm']) - float(wavelength_nm)) <= 1e-6]
    rows = []
    for a in analyses:
        psf = a.get('psf', {})
        rows.append(dict(
            field_id=a['field_id'], wavelength_nm=a['wavelength_nm'],
            spot_rms_mm=a['spot']['rms_radius_mm'], centroid_mm=a['spot'].get('centroid_mm'),
            opd_rms_nm=a['wavefront']['rms_nm'], opd_pv_nm=a['wavefront']['pv_nm'],
            image_na=a.get('image_na'), pupil_coverage=a.get('pupil_coverage'),
            psf_available=psf.get('available', True), psf_reason=psf.get('reason'),
        ))
    tf_best = []
    for f in doc.get('fields', []):
        if field is not None and f['field_id'] != field:
            continue
        tf = f.get('through_focus', {})
        dz = tf.get('defocus_mm', [])
        mtf = f.get('mtf', {})
        freqs = mtf.get('frequency_lp_mm', [])
        entry = dict(field_id=f['field_id'], mtf_max_freq_lp_mm=freqs[-1] if freqs else None)
        for key in ('diffraction_tangential', 'diffraction_sagittal', 'geometric_tangential', 'geometric_sagittal'):
            vals = mtf.get(key)
            if vals:
                entry[key + '_mid'] = vals[len(vals) // 2]
            tvals = tf.get(key)
            if tvals and dz and all(v is not None for v in tvals):
                best_i = max(range(len(tvals)), key=lambda idx: tvals[idx])
                entry['best_' + key] = dict(defocus_mm=dz[best_i], mtf=tvals[best_i])
        tf_best.append(entry)
    return dict(
        schema='ope-postprocess-v1', source_schema='ope-performance-v1',
        stop_id=doc.get('stop_id'), sampling=doc.get('sampling'),
        analyses=rows, fields=tf_best,
        distortion=doc.get('distortion'), failures=doc.get('failures', []), warnings=doc.get('warnings', []),
    )


def _summarize_geometry(doc):
    model = doc.get('frame', {}).get('model', {})
    surfaces = model.get('surfaces', [])
    out = []
    for i, s in enumerate(surfaces):
        pos = np.asarray(s['position_mm'], float)
        nvec = np.asarray(s.get('f', {}).get('n', [0., 0., 1.]), float)
        gap = float(np.dot(np.asarray(surfaces[i + 1]['position_mm'], float) - pos, nvec)) if i + 1 < len(surfaces) else 0.0
        out.append(dict(
            index=i, id=s['id'], element_id=s.get('element_id'), kind=s.get('kind'),
            position_mm=s['position_mm'], rotation_deg=s['rotation_deg'],
            radius_mm=s.get('radius_mm', 0.), conic=s.get('conic', 0.),
            axial_step_along_normal_mm=gap, aperture=s.get('aperture'),
            medium_before=s.get('medium_before'), medium_after=s.get('medium_after'),
            virtual_propagation=s.get('virtual_propagation', False),
        ))
    return dict(
        schema='ope-postprocess-v1', source_schema=doc.get('schema'),
        valid=doc.get('valid', True), mode=doc.get('model', {}).get('mode'),
        surface_count=len(out), body_count=len(model.get('bodies', [])),
        surfaces=out, warnings=doc.get('warnings', []),
    )


def postprocess_result(raw, *, detector=None, field=None, wavelength_nm=None, surface=None, top=10):
    doc = raw.get('data', raw) if isinstance(raw, dict) and 'ok' in raw and 'data' in raw else raw
    schema = doc.get('schema') or doc.get('schema_version')
    if schema == 'ope-optical-trace-v1':
        return _summarize_trace(doc, detector=detector, field=field, wavelength_nm=wavelength_nm, surface=surface, top=top)
    if schema == 'ope-performance-v1':
        return _summarize_performance(doc, field=field, wavelength_nm=wavelength_nm)
    if schema in ('ope-optical-description-v1', 'ope-validation-v1'):
        return _summarize_geometry(doc)
    if schema == 'ope-scan-v1':
        scan = doc.get('scan', {})
        return dict(schema='ope-postprocess-v1', source_schema=schema, peak=scan.get('peak'), fwhm_pm=scan.get('fwhm_pm'),
                    points_count=len(scan.get('points', [])), warnings=doc.get('warnings', []))
    if schema == 'ope-wave-result-v1':
        return dict(schema='ope-postprocess-v1', source_schema=schema, metrics=doc.get('metrics'), grid=doc.get('grid'),
                    reference_lambda_nm=doc.get('reference_lambda_nm'), warnings=doc.get('warnings', []))
    if schema == 'ope-compensation-v1':
        return dict(schema='ope-postprocess-v1', source_schema=schema, execution_status=doc.get('execution_status'),
                    convergence=doc.get('convergence'), objective_before_nm2=doc.get('objective_before_nm2'),
                    objective_after_nm2=doc.get('objective_after_nm2'), coeff_nm=doc.get('coeff_nm'))
    if schema in ('ope-coherent-convergence-v1', 'ope-geometry-audit-v1'):
        return dict(schema='ope-postprocess-v1', source_schema=schema, **{k: v for k, v in doc.items() if k != 'schema'})
    raise ValueError('Unsupported result schema for postprocess: ' + str(schema))


def _append_polarization_markdown(lines, entries):
    """Render a compact Markdown Stokes/DoP/virtual-analyzer table when polarization data is present."""
    valid_rows = [row for row in entries if isinstance(row.get('polarization'), dict) and row['polarization'].get('aperture_dop') is not None]
    if not valid_rows:
        return
    lines.extend([
        '',
        '## Polarization / Stokes Summary',
        '| Detector | Wave nm | Normalized (s1, s2, s3) | Aperture DoP | Pixel DoP | psi deg | chi deg | Max Analyzer Vis |',
        '|---|---:|---|---:|---:|---:|---:|---:|',
    ])
    for row in valid_rows:
        pol = row['polarization']
        ns = pol.get('normalized_stokes') or [0.0, 0.0, 0.0]
        ns_str = f"({ns[0]:+.4f}, {ns[1]:+.4f}, {ns[2]:+.4f})"
        psi_str = '—' if pol.get('orientation_deg') is None else f"{pol['orientation_deg']:+.2f}"
        chi_str = '—' if pol.get('ellipticity_deg') is None else f"{pol['ellipticity_deg']:+.2f}"
        av = pol.get('analyzer_visibility') or {}
        av_max = av.get('max')
        av_str = '—' if av_max is None else f"{av_max:.4f} (@{av.get('best_angle_deg', 0):.0f}°)"
        wave_s = 'poly' if row.get('wavelength_nm') is None else f"{row['wavelength_nm']:g}"
        lines.append(
            f"| {row.get('detector_id', '—')} | {wave_s} | {ns_str} | {pol['aperture_dop']:.4f} | "
            f"{pol['mean_pixel_dop']:.4f} | {psi_str} | {chi_str} | {av_str} |"
        )


def format_markdown(summary):
    src = summary.get('source_schema') or summary.get('schema')
    lines = [f"# OPE Postprocess Summary (`{src}`)", '']
    if src == 'ope-optical-trace-v1':
        b = summary['budget_audit']
        lines.append(f"- **Budget**: launched={b['launched_weight']:.6g}, detected={b['detected_weight']:.6g} ({b['transmission_efficiency']*100:.2f}%), escaped={b['escaped_weight']:.6g}, absorbed={b['absorbed_weight']:.6g}, truncated={b['truncated_weight']:.6g}, closure_error={b['closure_error']:.3e}")
        lines.append(f"- **Paths**: stored={b['stored_paths']}/{b['total_paths']} ({'ALL' if b['all_paths_kept'] else 'DISPLAY SAMPLED'})")
        lines.extend(['', '## Detectors', '| Detector | Hits | Weight | Centroid (u,v) mm | RMS mm | R50 mm | R80 mm | R95 mm |', '|---|---:|---:|---|---:|---:|---:|---:|'])
        for d in summary['detectors']:
            uv = f"({d['centroid_uv_mm'][0]:.6g}, {d['centroid_uv_mm'][1]:.6g})" if d['centroid_uv_mm'] else '-'
            fmt_num = lambda x: f"{x:.6g}" if x is not None else '-'
            lines.append(f"| {d['detector_id']} | {d['count']} | {d['weight']:.6g} | {uv} | {fmt_num(d['rms_radius_mm'])} | {fmt_num(d['r50_mm'])} | {fmt_num(d['r80_mm'])} | {fmt_num(d['r95_mm'])} |")
        if summary.get('zero_hit_diagnostics'):
            lines.extend(['', '## Zero-Hit Ray Diagnostics'])
            for diag in summary['zero_hit_diagnostics']:
                lines.append(f"- **{diag['detector_id']}**: {diag['summary']}")
                if diag.get('suggested_fix'):
                    lines.append(f"  - *Suggested fix*: {diag['suggested_fix']}")
        if summary['by_field_wavelength']:
            lines.extend(['', '## By Field & Wavelength (with Chief Ray)', '| Detector | Field | Wave nm | Hits | RMS mm | Reference | Ray (u,v) mm | Ray (L,M,N) | Ray OPL mm |', '|---|---|---:|---:|---:|---|---|---|---:|'])
            for g in summary['by_field_wavelength']:
                c = g['chief_ray']
                cuv = f"({c['uv_mm'][0]:.7g}, {c['uv_mm'][1]:.7g})"
                ck = f"({c['direction'][0]:.6g}, {c['direction'][1]:.6g}, {c['direction'][2]:.6g})"
                copl = f"{c['opl_mm']:.7f}" if c['opl_mm'] is not None else '-'
                lines.append(f"| {g['detector_id']} | {g['field_id']} | {g['wavelength_nm']:g} | {g['count']} | {g['rms_radius_mm']:.6g} | {c['method']} | {cuv} | {ck} | {copl} |")
        if summary['interference']:
            lines.extend(['', '## Coherent / Field-Traced Interference', '| Detector | Wave nm | Mode | Coherent Power | Incoherent Power | Peak Pixel | Visibility | Truncation Audit |', '|---|---:|---|---:|---:|---:|---:|---|'])
            ch_ops = []
            audit_warnings = []
            for x in summary['interference']:
                visibility = '—' if x['fringe_visibility'] is None else f"{x['fringe_visibility']:.4f}"
                aud = x.get('truncation_audit') or {}
                aud_status = aud.get('status', '—')
                if aud.get('warning'):
                    audit_warnings.append(f"- **Warning ({x['detector_id']}@{x['wavelength_nm']:g}nm)**: {aud['warning']}")
                lines.append(f"| {x['detector_id']} | {x['wavelength_nm']:g} | {x.get('spatial_coherence', 'independent')} | {x['coherent_total_power']:.6g} | {x['incoherent_total_power']:.6g} | {x['peak_pixel_intensity']:.6g} | {visibility} | `{aud_status}` |")
                for op in x.get('channel_operators', []):
                    ch_ops.append((x['detector_id'], x['wavelength_nm'], op))
            if audit_warnings:
                lines.extend(['', *audit_warnings])
            _append_polarization_markdown(lines, summary['interference'])
            if ch_ops:
                lines.extend(['', '## Field-Tracing Channel Resolver', '| Detector | Wave nm | Field | Operator | Power | Fresnel N | Max Inc deg | Maslov | Route |', '|---|---:|---|---|---:|---:|---:|---:|---|'])
                for det_id, wv, op in ch_ops:
                    lines.append(f"| {det_id} | {wv:g} | {op['field_id']} | `{op['operator']}` | {op['power']:.6g} | {op['fresnel_number']:.3g} | {op['max_incidence_deg']:.2f} | {op.get('upstream_maslov', 0)} | `{op['route']}` |")
        if summary['routes']:
            lines.extend(['', '## Top Routes', '| # | Hits | Weight | Detectors | Sequence |', '|---:|---:|---:|---|---|'])
            for r in summary['routes']:
                lines.append(f"| {r['route_index']} | {r['count']} | {r['weight']:.6g} | {', '.join(r['detectors'])} | {' -> '.join(r['surface_ids'])} |")
    elif src == 'ope-geometry-audit-v1':
        lines.append(
            f"- **Status**: `{summary.get('status')}` (mode=`{summary.get('mode')}`, surfaces={summary.get('surfaces_count')}, "
            f"fields_audited={summary.get('fields_audited', 1)}, rays_audited={summary.get('rays_audited', 1)}, "
            f"branches_audited={summary.get('branches_audited', 0)}, chief_ray_reached_detector=`{summary.get('chief_ray_reached_detector')}`)"
        )
        ms = summary.get('marginal_ray_summary')
        if ms and ms.get('launched', 0) > 0:
            tr_pct = '—' if ms.get('transmission_rate') is None else f"{100.0 * ms['transmission_rate']:.1f}%"
            lines.append(f"- **Marginal Beam-Edge Rays**: {ms.get('reached_detector')}/{ms.get('launched')} reached detector ({tr_pct}), nonstop clips={ms.get('clipped_by_nonstop_optics', 0)}")
        findings = summary.get('findings') or []
        if findings:
            lines.extend(['', '## Geometry & Sequence Sanity Findings'])
            for f in findings:
                lines.append(f"- **[{str(f.get('severity', 'error')).upper()}] `{f.get('code')}`** (surface `{f.get('surface_id')}`): {f.get('message')}")
        fa = summary.get('field_audits') or []
        if len(fa) > 1:
            lines.extend(['', '## Multi-Field Audit Summary', '| Field | Tilt deg | Chief Det | Marginal Det | Max Offset mm | Worst Inc deg | Findings |', '|---|---|---|---:|---:|---:|---:|'])
            for row in fa:
                lines.append(
                    f"| {row['field_id']} | {row.get('tilt_deg')} | `{row.get('chief_reached_detector')}` | "
                    f"{row.get('marginal_rays_reached_detector', 0)}/{row.get('marginal_rays_launched', 0)} | "
                    f"{float(row.get('max_chief_offset_mm', 0.0)):.3f} | {float(row.get('worst_chief_incidence_deg', 0.0)):.2f} | {row.get('findings_count', 0)} |"
                )
        ba = summary.get('branch_audits') or []
        if ba:
            lines.extend(['', '## Non-Sequential Branch Audit', '| Branch | Weight | Term | Detector | Steps | Max Offset mm | Status | Route |', '|---|---:|---|---|---:|---:|---|---|'])
            for row in ba:
                lines.append(
                    f"| {row['branch_id']} | {row['weight']:.4g} | `{row['termination']}` | `{row.get('detector_id') or '—'}` | "
                    f"{row['steps']} | {float(row.get('max_offset_mm', 0.0)):.3f} | `{row['status']}` | `{row['route_signature']}` |"
                )
        trace_rows = summary.get('surface_trace') or []
        if trace_rows:
            lines.extend(['', '## Chief-Ray Surface Alignment Trace', '| Surface | Kind | Hit XYZ mm | Vertex XYZ mm | Offset mm | Semi-Ap mm | Step t mm | Inc deg | Accepted |', '|---|---|---|---|---:|---:|---:|---:|---|'])
            for tr in trace_rows:
                lines.append(
                    f"| {tr['surface_id']} | {tr['kind']} | {tr['hit_xyz_mm']} | {tr['vertex_xyz_mm']} | "
                    f"{tr['offset_mm']:.3f} | {tr['semi_aperture_mm']:.3f} | {tr['step_t_mm']:.3f} | {tr['incidence_deg']:.2f} | `{tr['accepted']}` |"
                )
    elif src == 'ope-coherent-convergence-v1':
        st_code = summary.get('status') or ('passed' if summary.get('converged') else 'not_converged')
        if st_code in ('failed', 'not_checked', 'not_applicable'):
            lines.append(f"- **Status**: `{st_code}`")
            if summary.get('error_type'):
                lines.append(f"- **Error Type**: `{summary['error_type']}`")
            lines.append(f"- **Details**: {summary.get('reason') or summary.get('error') or '—'}")
        else:
            lines.append(f"- **Status**: `{st_code}` (`converged={summary.get('converged')}`, recommended `max_events={summary.get('recommended_max_events')}`)")
            lines.append(f"- **Detector**: `{summary.get('detector_id')}` (`{summary.get('spatial_coherence')}`)")
            lines.append(f"- **Summary**: {summary.get('reason')}")
            lines.extend(['', '## Coherent Path-Truncation Convergence Sweep', '| max_events | Routes | Coherent Power | Incoherent Power | Visibility | ΔPower Rel | ΔVis | Intensity L2 | Phase RMS rad | Passivity |', '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
            fmt = lambda v: '—' if v is None else f"{v:.4g}"
            for st in summary.get('steps', []):
                vis = '—' if st.get('fringe_visibility') is None else f"{st['fringe_visibility']:.5f}"
                p_ok = 'PASS' if st.get('passivity_ok') else 'VIOLATED'
                lines.append(f"| {st['max_events']} | {st['route_count']} | {st['coherent_total_power']:.6f} | {st['incoherent_total_power']:.6f} | {vis} | {fmt(st.get('delta_power_rel'))} | {fmt(st.get('delta_visibility'))} | {fmt(st.get('intensity_l2_rel'))} | {fmt(st.get('rms_phase_diff_rad'))} | `{p_ok}` |")
    elif src == 'ope-performance-v1':
        lines.extend(['## Image Quality by Field & Wavelength', '| Field | Wave nm | Spot RMS mm | OPD RMS nm | OPD PV nm | Image NA | Pupil Cov | PSF Available |', '|---|---:|---:|---:|---:|---:|---:|---|'])
        for a in summary['analyses']:
            lines.append(f"| {a['field_id']} | {a['wavelength_nm']:g} | {a['spot_rms_mm']:.6g} | {a['opd_rms_nm']:.6g} | {a['opd_pv_nm']:.6g} | {a['image_na']:.5f} | {a['pupil_coverage']:.4f} | {a['psf_available']} |")
    elif src in ('ope-optical-description-v1', 'ope-validation-v1'):
        lines.extend(['## Optical Surface Table', '| # | ID | Kind | Position mm | Rotation deg | Radius mm | Step mm | Media |', '|---:|---|---|---|---|---:|---:|---|'])
        for s in summary['surfaces']:
            med = f"{s.get('medium_before') or ''}->{s.get('medium_after') or ''}"
            lines.append(f"| {s['index']} | {s['id']} | {s['kind']} | {s['position_mm']} | {s['rotation_deg']} | {s['radius_mm']:g} | {s['axial_step_along_normal_mm']:.4f} | {med} |")
    elif src == 'ope-interference-archive-v1':
        lines.append(f"- **Detector**: `{summary['detector_id']}` (`{summary['pixels_xy'][0]} x {summary['pixels_xy'][1]}`, quadrature=`{summary.get('quadrature_mode', 'pixel_center')}`)")
        lines.append(f"- **Routes ({len(summary['route_labels'])})**: " + ', '.join(f"`{r}`" for r in summary['route_labels']))
        lines.extend(['', '## Monochromatic Fringe Analysis', '| Wave nm | Coherent Power | Incoherent Power | Visibility | RMS Contrast | Carrier lp/mm | Pitch mm | Angle deg |', '|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for w in summary['wavelength_analyses']:
            vis = '—' if w['michelson_visibility'] is None else f"{w['michelson_visibility']:.5f}"
            rmsc = '—' if w['rms_contrast'] is None else f"{w['rms_contrast']:.5f}"
            cf = '—' if not w['carrier_detected'] else f"{w['carrier_frequency_lp_mm']:.5f}"
            cp = '—' if not w['carrier_detected'] else f"{w['fringe_pitch_mm']:.5f}"
            ca = '—' if not w['carrier_detected'] else f"{w['fringe_angle_deg']:.2f}"
            lines.append(f"| {w['wavelength_nm']:g} | {w['coherent_total_power']:.6g} | {w['incoherent_total_power']:.6g} | {vis} | {rmsc} | {cf} | {cp} | {ca} |")
        if summary.get('polychromatic_summary'):
            p = summary['polychromatic_summary']
            pvis = '—' if p['michelson_visibility'] is None else f"{p['michelson_visibility']:.5f}"
            ppitch = '—' if not p['carrier_detected'] else f"{p['fringe_pitch_mm']:.5f}"
            lines.extend(['', f"- **Polychromatic Combined**: power={p['coherent_total_power']:.6g}, visibility={pvis}, pitch_mm={ppitch}"])
        pol_entries = [dict(w, detector_id=summary['detector_id']) for w in summary['wavelength_analyses']]
        if summary.get('polychromatic_summary'):
            pol_entries.append(dict(summary['polychromatic_summary'], detector_id=summary['detector_id'], wavelength_nm=None))
        _append_polarization_markdown(lines, pol_entries)
    else:
        lines.append('```json\n' + json.dumps(summary, ensure_ascii=False, indent=2) + '\n```')
    return '\n'.join(lines) + '\n'


def _local_transverse_frame(direction):
    """Build deterministic right-handed orthonormal frame (u_hat, v_hat, k_hat) around ray direction k_hat."""
    k = np.asarray(direction, dtype=np.float64)
    kn = float(np.linalg.norm(k))
    k = k / max(kn, 1e-30)
    ref = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - float(ref @ k) * k
    u /= max(float(np.linalg.norm(u)), 1e-30)
    v = np.cross(k, u)
    return np.column_stack((u, v, k))


def inspect_route_evolution(doc, *, detector_id=None, field_id=None, wavelength_nm=None, top=10):
    """Extract step-by-step physical state evolution along each detected optical route.

    For every top route (selecting the pupil-center or highest-weight representative ray), reports at every surface:
    position, incoming/outgoing direction, deflection angle, OPL & delta_OPL, weight & relative transmission,
    complex field phase & delta_phase, and local transverse polarization ellipse (s1, s2, s3, psi_deg, chi_deg, dop).
    """
    import math
    from .polarization import stokes_from_field, stokes_to_ellipse

    paths = doc.get('paths') or []
    if not paths:
        raise ValueError('inspect_route_evolution requires trace paths (run trace with detail="full" or "display")')

    groups = {}
    for p in paths:
        if field_id is not None and p.get('field_id') != field_id:
            continue
        if wavelength_nm is not None and abs(float(p.get('wavelength_nm', 0.0)) - float(wavelength_nm)) > 1e-6:
            continue
        evs = [e for e in (p.get('events') or []) if e.get('accepted', True)]
        if not evs:
            continue
        det_evs = [e for e in evs if e.get('interaction') == 'detector']
        if detector_id is not None and not any(e.get('surface_id') == detector_id or e.get('element_id') == detector_id for e in det_evs):
            continue
        sig = tuple((e['surface_id'], e['interaction']) for e in evs)
        row = groups.setdefault(sig, dict(weight=0.0, count=0, paths=[]))
        row['weight'] += float(p.get('weight', 0.0))
        row['count'] += 1
        row['paths'].append(p)

    ordered = sorted(groups.items(), key=lambda kv: (-kv[1]['weight'], -kv[1]['count']))[:max(1, int(top))]
    routes_out = []
    for r_idx, (sig, info) in enumerate(ordered, 1):
        # Pick representative ray: prefer highest-weight ray closest to median source_id (pupil center)
        s_ids = sorted(int(p.get('source_id', 0)) for p in info['paths'])
        med_sid = s_ids[len(s_ids) // 2]
        rep = min(info['paths'], key=lambda p: (abs(int(p.get('source_id', 0)) - med_sid), -float(p.get('weight', 0.0))))
        evs = [e for e in (rep.get('events') or []) if e.get('accepted', True)]
        steps = []
        prev_opl = 0.0
        prev_w = float(rep.get('input_weight', rep.get('weight', 1.0)) or 1.0)
        prev_vec = None
        for step_i, ev in enumerate(evs):
            k_in = np.asarray(ev['direction_in'], dtype=np.float64)
            k_out = np.asarray(ev['direction_out'], dtype=np.float64)
            cos_def = float(np.clip(np.dot(k_in, k_out) / max(1e-30, float(np.linalg.norm(k_in) * np.linalg.norm(k_out))), -1.0, 1.0))
            deflection_deg = float(math.degrees(math.acos(cos_def)))
            opl_cur = ev.get('opl_mm')
            d_opl = (float(opl_cur) - prev_opl) if opl_cur is not None else None
            if opl_cur is not None:
                prev_opl = float(opl_cur)
            w_cur = float(ev.get('weight', 0.0))
            rel_t = (w_cur / prev_w) if prev_w > 1e-30 else None
            prev_w = w_cur

            pol_info = None
            phase_rad = None
            d_phase_rad = None
            f_obj = ev.get('field')
            if isinstance(f_obj, dict) and f_obj.get('re') is not None and f_obj.get('im') is not None:
                vec = np.asarray(f_obj['re'], dtype=np.float64) + 1j * np.asarray(f_obj['im'], dtype=np.float64)
                frame_k = _local_transverse_frame(k_out)
                st = stokes_from_field(vec, detector_frame=frame_k)
                ell = stokes_to_ellipse(st)
                pol_info = dict(
                    normalized_stokes=[float(ell['s1']), float(ell['s2']), float(ell['s3'])],
                    orientation_deg=float(ell['psi_deg']),
                    ellipticity_deg=float(ell['chi_deg']),
                    dop=float(ell['dop']),
                )
                # Dominant component phase and complex overlap phase increment relative to previous station
                e_loc = vec @ frame_k
                dom_i = 0 if abs(e_loc[0]) >= abs(e_loc[1]) else 1
                if abs(e_loc[dom_i]) > 1e-30:
                    phase_rad = float(math.atan2(e_loc[dom_i].imag, e_loc[dom_i].real))
                if prev_vec is not None:
                    ov = complex(np.vdot(prev_vec, vec))
                    if abs(ov) > 1e-30:
                        d_phase_rad = float(math.atan2(ov.imag, ov.real))
                prev_vec = vec

            steps.append(dict(
                step=step_i + 1,
                surface_id=ev['surface_id'],
                element_id=ev.get('element_id', ev['surface_id']),
                interaction=ev['interaction'],
                position_mm=ev['position_mm'],
                direction_in=ev['direction_in'],
                direction_out=ev['direction_out'],
                deflection_deg=deflection_deg,
                index_before=ev.get('index_before'),
                index_after=ev.get('index_after'),
                opl_mm=opl_cur,
                delta_opl_mm=d_opl,
                weight=w_cur,
                relative_transmission=rel_t,
                field_available=f_obj is not None,
                phase_rad=phase_rad,
                delta_phase_rad=d_phase_rad,
                polarization=pol_info,
            ))

        routes_out.append(dict(
            route_index=r_idx,
            route_label=' -> '.join(f'{s}:{a}' for s, a in sig),
            count=info['count'],
            weight=info['weight'],
            representative_ray_id=rep.get('id'),
            wavelength_nm=float(rep.get('wavelength_nm', 0.0)),
            field_id=rep.get('field_id', 'field_0'),
            steps=steps,
        ))

    return dict(
        schema='ope-route-evolution-v1',
        route_count=len(routes_out),
        routes=routes_out,
    )


def format_csv(summary):
    stream = io.StringIO(newline='')
    w = csv.writer(stream)
    src = summary.get('source_schema')
    if src == 'ope-optical-trace-v1':
        w.writerow(['detector_id', 'field_id', 'wavelength_nm', 'count', 'weight', 'centroid_u_mm', 'centroid_v_mm',
                    'rms_radius_mm', 'r50_mm', 'r80_mm', 'r95_mm', 'chief_u_mm', 'chief_v_mm', 'chief_X_mm', 'chief_Y_mm', 'chief_Z_mm',
                    'chief_L', 'chief_M', 'chief_N', 'chief_opl_mm', 'reference_method'])
        for g in summary['by_field_wavelength']:
            c = g['chief_ray']
            w.writerow([g['detector_id'], g['field_id'], g['wavelength_nm'], g['count'], g['weight'], *g['centroid_uv_mm'],
                        g['rms_radius_mm'], g['r50_mm'], g['r80_mm'], g['r95_mm'], *c['uv_mm'], *c['position_mm'], *c['direction'], c['opl_mm'], c['method']])
    elif src == 'ope-performance-v1':
        w.writerow(['field_id', 'wavelength_nm', 'spot_rms_mm', 'opd_rms_nm', 'opd_pv_nm', 'image_na', 'pupil_coverage', 'psf_available'])
        for a in summary['analyses']:
            w.writerow([a['field_id'], a['wavelength_nm'], a['spot_rms_mm'], a['opd_rms_nm'], a['opd_pv_nm'], a['image_na'], a['pupil_coverage'], a['psf_available']])
    elif src in ('ope-optical-description-v1', 'ope-validation-v1'):
        w.writerow(['index', 'id', 'kind', 'X_mm', 'Y_mm', 'Z_mm', 'Rx_deg', 'Ry_deg', 'Rz_deg', 'radius_mm', 'axial_step_mm', 'medium_before', 'medium_after', 'virtual_propagation'])
        for s in summary['surfaces']:
            w.writerow([s['index'], s['id'], s['kind'], *s['position_mm'], *s['rotation_deg'], s['radius_mm'], s['axial_step_along_normal_mm'], s['medium_before'], s['medium_after'], s['virtual_propagation']])
    else:
        raise ValueError('CSV postprocess formatting is available for trace, performance, and geometry results')
    return stream.getvalue()
