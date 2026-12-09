"""Deterministic 3D optical geometry/sequence sanity auditing and CLI self-healing error diagnostics."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


from .agent_builder import _clean_float, _probe_chief_ray


def diagnose_cli_error(exc: Exception, doc: dict | None = None) -> dict[str, Any]:
    """Attach structured self-healing hints (`hint`, `suggested_fix`) to solver/CLI errors."""
    from .cli_schema import CliUsageError
    from .exchange_coatings import CoatingTransferError

    if isinstance(exc, CliUsageError):
        return exc.to_error_dict()
    if isinstance(exc, CoatingTransferError):
        return dict(
            code='COATING_TRANSFER_LOSS',
            message=str(exc),
            coating_transfer=exc.report,
            hint='Strict coating gate blocked lossy, conflicting, or non-default-COATING.DAT surface coatings.',
            suggested_fix='Inspect `coating_transfer.surfaces` to repair conflicting/unsupported faces, or omit `--strict` (CLI) / `strict=true` (MCP) to write a projected ZMX carrying embedded loss provenance.',
        )
    msg = str(exc)
    if isinstance(exc, UnicodeDecodeError):
        return dict(
            code='INVALID_JSON',
            message=msg,
            hint='Input file is not valid UTF-8 JSON. If it is a Zemax .zmx file (often UTF-16LE), use zmx-to-ope / inspect / ope_convert_zmx(direction="zmx_to_ope") instead.',
        )
    if isinstance(exc, json.JSONDecodeError):
        return dict(
            code='INVALID_JSON',
            message=msg,
            hint='Failed to parse JSON input or --options payload (common when passing inline JSON quotes through Windows .cmd/PowerShell).',
            suggested_fix='Write the JSON object to a UTF-8 file and pass `--options-file opts.json`, or validate the input JSON syntax.',
        )
    code = 'IO_ERROR' if isinstance(exc, OSError) else 'INVALID_ARGUMENT'
    hint = None
    suggested_fix = None

    elem_ids = []
    media_ids = []
    if isinstance(doc, dict):
        m = doc
        if m.get('schema') == 'ope-optical-project-v1' and m.get('models'):
            aid = m.get('active_model_id')
            m = next((x for x in m['models'] if x.get('id') == aid), m['models'][0])
        elem_ids = [e.get('id') for e in m.get('elements', []) if isinstance(e, dict) and e.get('id')]
        media_ids = list((m.get('media') or {}).keys())

    low = msg.lower()
    if isinstance(exc, FileNotFoundError) or 'no such file or directory' in low:
        hint = 'Input file path was not found. Verify relative/absolute path and working directory.'
        suggested_fix = 'Check the file path, or generate a starter model via `optics.cmd examples singlet --format model --out model.ope.json --force`.'
    elif 'opticstudio system update failed' in low or 'not defined in coating file' in low:
        code = 'ZEMAX_CATALOG_ERROR'
        hint = 'OpticStudio rejected a COAT or GLAS name missing from its local default catalog.'
        suggested_fix = 'Pass `--engine text` (CLI) / `engine="text"` (MCP) for license-free pure-Python import (unregistered COAT names are flagged `unresolved` without corrupting glass indices), or use default COATING.DAT names (AR, I.0, I.05, I.50, I.95, I.98, I.99, I.995, I.99999999).'
    elif 'set analysis.stop_id' in low or '--stop-id' in low:
        hint = f'Sequential ZMX export requires an interior STOP surface ID. Available element IDs: {elem_ids or ["<inspect geometry>"]}.'
        suggested_fix = f'Pass `--stop-id <ID>` (CLI) / `stop_id="<ID>"` (MCP) with an interior surface ID from {elem_ids}' if elem_ids else 'Run `optics.cmd geometry <model.json> --compact` to list interior surface IDs, then pass `--stop-id <ID>`.'
    elif 'cone-half-angle-rad' in low or 'launch-z-mm' in low:
        hint = 'Direct `exchange to-ope` requires explicit OPE launch sampling parameters for finite/infinite object conjugates.'
        suggested_fix = 'Use `optics.cmd exchange zmx-to-ope <file.zmx> --out model.ope.json` (auto-infers launch geometry), or pass `--cone-half-angle-rad` / `--launch-z-mm` + `--beam-diameter-mm`.'
    elif 'unknown example' in low or 'unknown template' in low:
        hint = 'Template/example ID was not recognized.'
        suggested_fix = 'Run `optics.cmd examples --format model` (CLI) or `ope_capabilities(detail="summary")` (MCP) to list valid template IDs.'
    elif 'caustic' in low or 'folded footprint' in low:
        hint = 'Strict geometric ray-tube coherence failed at a focal caustic. Switch spatial_coherence to "field_trace" or "auto" (or wave handoff mode="asr") to automatically bridge caustics via semi-analytical/ASR diffraction.'
        suggested_fix = 'Pass `--coherence field_trace` (or `--coherence auto`).'
    elif 'paraxial incidence' in low or '0.1 rad' in low or 'forward parallel target' in low:
        hint = 'Target plane tilt exceeds the strict 0.1 rad paraxial ray-tube limit. Use spatial_coherence="field_trace" (or wave method="asr" / handoff mode="asr") for arbitrary 3D tilted planes.'
        suggested_fix = 'Pass `--coherence field_trace` (or put `{"method": "asr"}` in `--options-file opts.json`).'
    elif 'unknown glass medium' in low or 'unknown medium' in low:
        hint = f'Element references an undefined medium_id. Defined media in this model: {media_ids or ["ambient"]}.'
        suggested_fix = 'Add the medium under /media/<id> first, or set medium_id to one of the defined media.'
    elif 'no element/model with id' in low:
        hint = f'JSON Pointer @ID did not match any element. Available element IDs: {elem_ids}.'
        suggested_fix = f'Use /elements/@<ID>/... with one of {elem_ids}.'
    elif 'output exists' in low or 'output directory not empty' in low:
        hint = 'OPE protects existing output files and non-empty directories against accidental overwrite.'
        suggested_fix = 'Choose a fresh output path, or pass --force (CLI) / force=true (MCP) to overwrite explicitly.'
    elif 'surfaces intersect or nonpositive edge thickness' in low:
        hint = 'Curved lens center thickness is too thin for its diameter and radii, causing front/back surfaces to cross near the rim.'
        suggested_fix = 'Increase parameters/thickness_mm or reduce parameters/diameter_mm.'
    elif 'full-aperture coherence requires jones_uv' in low:
        hint = 'spatial_coherence="coherent" requires an explicit incident polarization vector jones_uv (or use spatial_coherence="field_trace" which defaults to linear u-polarization).'
        suggested_fix = 'Pass `--coherence field_trace`, or write `{"spatial_coherence": "coherent", "jones_uv": [[1, 0], [0, 0]]}` to opts.json and pass `--options-file opts.json`.'
    elif 'extrapolation' in low or ('wavelength' in low and 'cover' in low):
        hint = 'Active wavelength lies outside the dispersion range of a declared catalog/table material.'
        suggested_fix = 'Update illumination.lambda_nm / illumination.wavelengths_nm together, or add wavelength-index pairs to media.'
    elif 'multi-configuration operand' in low or 'chief ray solve' in low:
        hint = 'The .zmx file contains a Zemax MCE or solve directive that cannot be evaluated without OpticStudio.'
        suggested_fix = 'Run `optics.cmd exchange inspect-zmx <file.zmx>` to inspect unsupported directives, bake the active config in Zemax, or pass `--engine native` if OpticStudio is installed.'

    out = dict(code=code, message=msg)
    if hint:
        out['hint'] = hint
    if suggested_fix:
        out['suggested_fix'] = suggested_fix
    if elem_ids:
        out['available_element_ids'] = elem_ids
    return out


def _audit_ray_events(
    events: list[dict[str, Any]],
    p_src: np.ndarray,
    k_src: np.ndarray,
    surfaces: list[dict[str, Any]],
    surf_map: dict[str, dict[str, Any]],
    elem_map: dict[str, dict[str, Any]],
    *,
    field_id: str = 'field_0',
    ray_role: str = 'chief',
    branch_label: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit one ray/branch event sequence for off-aperture hits, backward steps, clipping, and grazing angles."""
    from .models import rotation_xyz

    findings: list[dict[str, Any]] = []
    surface_trace: list[dict[str, Any]] = []

    prev_p = p_src.copy()
    prev_k = k_src.copy()
    prev_id = 'SOURCE'
    prev_kind = 'source'
    prev_real_p = p_src.copy()
    prev_real_k = k_src.copy()
    prev_real_id = 'SOURCE'
    ctx_prefix = f"[{field_id}/{ray_role}" + (f"/{branch_label}] " if branch_label else "] ")
    is_primary_chief = (ray_role == 'chief' and branch_label is None)

    for ev in events:
        sid = str(ev.get('surface_id', ''))
        s_desc = surf_map.get(sid, {})
        el_obj = elem_map.get(s_desc.get('element_id') or ev.get('element_id'))
        el_type = str(el_obj.get('type', '')) if el_obj else ''
        kind = str(s_desc.get('interaction') or s_desc.get('kind') or ev.get('interaction') or '')
        is_virtual = bool(
            s_desc.get('virtual_propagation', False)
            or (el_obj and (el_obj.get('parameters', {}).get('interaction') or {}).get('virtual_propagation', False))
        )
        is_terminal_det = (bool(surfaces) and sid == surfaces[-1]['id'] and kind == 'detector')

        origin = np.asarray(s_desc.get('position_mm', ev['position_mm']), dtype=np.float64)
        rot_deg = s_desc.get('rotation_deg')
        if rot_deg is not None:
            R_s = rotation_xyz(rot_deg)
            u_ax, v_ax, n_ax = R_s[:, 0], R_s[:, 1], R_s[:, 2]
        else:
            f_obj = s_desc.get('f') or {}
            u_ax = np.asarray(f_obj.get('u', [1.0, 0.0, 0.0]), dtype=np.float64)
            v_ax = np.asarray(f_obj.get('v', [0.0, 1.0, 0.0]), dtype=np.float64)
            n_ax = np.asarray(f_obj.get('n', s_desc.get('normal', [0.0, 0.0, 1.0])), dtype=np.float64)

        hit_p = np.asarray(ev['position_mm'], dtype=np.float64)
        accepted = bool(ev.get('accepted', True))
        denom_n = float(np.dot(prev_k, n_ax))
        if not accepted and np.allclose(hit_p, prev_p, atol=1e-9) and abs(denom_n) > 1e-9:
            step_t = float(np.dot(origin - prev_p, n_ax) / denom_n)
            hit_p = prev_p + step_t * prev_k
        else:
            step_t = float(np.dot(hit_p - prev_p, prev_k))
        dp_surf = hit_p - origin
        u_loc = float(np.dot(dp_surf, u_ax))
        v_loc = float(np.dot(dp_surf, v_ax))
        r_loc = math.hypot(u_loc, v_loc)

        inc_cos = float(np.clip(abs(denom_n), 0.0, 1.0))
        inc_deg = math.degrees(math.acos(inc_cos))

        ap = s_desc.get('aperture') or {}
        ap_shape = str(ap.get('shape', 'unbounded'))
        half_w = 0.5 * float(ap.get('width_mm', 0.0) or 0.0)
        half_h = 0.5 * float(ap.get('height_mm', 0.0) or 0.0)
        half_in = 0.5 * float(ap.get('inner_mm', 0.0) or 0.0)
        semi_ap = max(half_w, half_h)

        surface_trace.append(dict(
            surface_id=sid,
            kind=kind,
            hit_xyz_mm=[_clean_float(x) for x in hit_p],
            vertex_xyz_mm=[_clean_float(x) for x in origin],
            local_uv_mm=[_clean_float(u_loc), _clean_float(v_loc)],
            offset_mm=round(r_loc, 4),
            semi_aperture_mm=round(semi_ap, 4),
            aperture_shape=ap_shape,
            step_t_mm=round(step_t, 4),
            incidence_deg=round(inc_deg, 3),
            virtual_propagation=is_virtual,
            accepted=accepted,
        ))

        # 1. Vertex / declared clear-aperture offset check (catches unbounded mirrors/plates shifted off-beam!)
        if semi_ap > 0.505:
            scale_tol = 1.08 if is_primary_chief else 1.15
            if ap_shape in ('rectangle', 'ellipse'):
                off_ap = (abs(u_loc) > half_w * scale_tol + 0.5) or (abs(v_loc) > half_h * scale_tol + 0.5)
            else:
                off_ap = r_loc > semi_ap * scale_tol + 0.5
            if off_ap:
                code_ap = (
                    'chief_ray_off_surface_aperture'
                    if is_primary_chief
                    else ('branch_off_surface_aperture' if branch_label else 'marginal_ray_off_surface_aperture')
                )
                sev_ap = 'error' if is_primary_chief else 'warning'
                findings.append(dict(
                    severity=sev_ap,
                    code=code_ap,
                    surface_id=sid,
                    field_id=field_id,
                    ray_role=ray_role,
                    message=(
                        f"{'' if is_primary_chief else ctx_prefix}"
                        f"{'Chief' if is_primary_chief else ray_role.capitalize()} ray hit surface '{sid}' at {[round(float(x), 2) for x in hit_p]}, offset by {r_loc:.2f} mm "
                        f"from surface vertex {[round(float(x), 2) for x in origin]} (exceeds declared semi-aperture {semi_ap:.2f} mm). "
                        "Component position or upstream fold/tilt angle is misaligned."
                    ),
                    details=dict(
                        field_id=field_id,
                        ray_role=ray_role,
                        branch=branch_label,
                        hit_xyz_mm=[_clean_float(x) for x in hit_p],
                        vertex_xyz_mm=[_clean_float(x) for x in origin],
                        local_uv_mm=[_clean_float(u_loc), _clean_float(v_loc)],
                        offset_mm=round(r_loc, 4),
                        semi_aperture_mm=round(semi_ap, 4),
                        aperture_shape=ap_shape,
                    ),
                ))

        # 2. Backward propagation / disordered surface sequence check
        backstep_flagged = False
        if step_t < -1e-2:
            net_real_t = float(np.dot(hit_p - prev_real_p, prev_real_k))
            if kind == 'mirror':
                backstep_flagged = True
                findings.append(dict(
                    severity='error',
                    code='virtual_mirror_hit' if is_primary_chief else 'branch_or_marginal_virtual_mirror_hit',
                    surface_id=sid,
                    field_id=field_id,
                    ray_role=ray_role,
                    message=(
                        f"{'' if is_primary_chief else ctx_prefix}"
                        f"Ray stepped backward (t={step_t:.2f} mm) from '{prev_id}' to mirror '{sid}'; "
                        "mirror lies behind the propagating beam (check thickness sign or upstream fold angle)."
                    ),
                    details=dict(field_id=field_id, ray_role=ray_role, branch=branch_label, from_surface_id=prev_id, step_t_mm=round(step_t, 4)),
                ))
            elif kind != 'reference' and not is_virtual:
                if not (prev_kind == 'reference' and net_real_t >= -1e-2):
                    backstep_flagged = True
                    findings.append(dict(
                        severity='error',
                        code='unexpected_backward_propagation' if is_primary_chief else 'branch_or_marginal_backward_propagation',
                        surface_id=sid,
                        field_id=field_id,
                        ray_role=ray_role,
                        message=(
                            f"{'' if is_primary_chief else ctx_prefix}"
                            f"Ray stepped backward (t={step_t:.2f} mm) from '{prev_id}' to '{sid}' without virtual_propagation=True; "
                            "sequential surface order contradicts 3D spatial order."
                        ),
                        details=dict(field_id=field_id, ray_role=ray_role, branch=branch_label, from_surface_id=prev_id, step_t_mm=round(step_t, 4)),
                    ))
            elif kind != 'reference' and is_virtual and not is_terminal_det:
                if net_real_t < -0.1:
                    backstep_flagged = True
                    findings.append(dict(
                        severity='error',
                        code='interior_virtual_backstep',
                        surface_id=sid,
                        field_id=field_id,
                        ray_role=ray_role,
                        message=(
                            f"{'' if is_primary_chief else ctx_prefix}"
                            f"Interior surface '{sid}' sits {abs(net_real_t):.2f} mm BEHIND upstream physical surface '{prev_real_id}' "
                            f"along the beam direction (step t={step_t:.2f} mm); check thickness sign or surface order."
                        ),
                        details=dict(field_id=field_id, ray_role=ray_role, previous_real_surface_id=prev_real_id, net_real_step_mm=round(net_real_t, 4), step_t_mm=round(step_t, 4)),
                    ))

        # 3. Clipped ray check (chief ray always error unless annular hole; marginal clipping handled at field level)
        if not accepted and not backstep_flagged and is_primary_chief:
            is_annular_hole = (ap_shape == 'annular' and r_loc <= half_in + 1e-3)
            if not is_annular_hole:
                findings.append(dict(
                    severity='error',
                    code='chief_ray_clipped',
                    surface_id=sid,
                    field_id=field_id,
                    ray_role=ray_role,
                    message=(
                        f"{'' if field_id == 'field_0' else f'[{field_id}] '}"
                        f"Chief ray was clipped at surface '{sid}' (local hit uv={[round(float(u_loc), 2), round(float(v_loc), 2)]} mm, "
                        f"aperture={ap_shape} {2 * half_w:.2f}x{2 * half_h:.2f} mm)."
                    ),
                ))

        # 4. Near-grazing refractive/detector incidence check
        if accepted and kind in ('refract', 'detector') and inc_deg > 82.0 and el_type != 'stop':
            findings.append(dict(
                severity='error' if (is_primary_chief and inc_deg > 87.0) else 'warning',
                code='near_grazing_incidence',
                surface_id=sid,
                field_id=field_id,
                ray_role=ray_role,
                message=f"{'' if is_primary_chief else ctx_prefix}{ray_role.capitalize()} ray strikes {kind} surface '{sid}' at extreme grazing angle ({inc_deg:.2f} deg > 82 deg); check surface rotation/tilt.",
                details=dict(field_id=field_id, ray_role=ray_role, branch=branch_label, incidence_deg=round(inc_deg, 3)),
            ))

        if accepted:
            k_out = np.asarray(ev.get('direction_out', prev_k), dtype=np.float64)
            k_out /= max(float(np.linalg.norm(k_out)), 1e-15)
            prev_p, prev_k, prev_id, prev_kind = hit_p, k_out, sid, kind
            if kind != 'reference':
                prev_real_p, prev_real_k, prev_real_id = hit_p, k_out, sid

    return findings, surface_trace


def _probe_field_rays(model: dict, field_obj: dict[str, Any], *, samples_xy: int = 1, fresnel_split: bool = False) -> dict[str, Any]:
    """Trace a compact single-field ray bundle (1 chief ray or 3x3 marginal+chief bundle) for geometry auditing."""
    from .optical_model import normalize as normalize_model, project_model
    from .propagation import trace_model

    probe = copy.deepcopy(project_model(model))
    lam0 = float((probe['illumination'].get('wavelengths_nm') or [probe['illumination'].get('lambda_nm', 550.0)])[0])
    # Layout probes follow the nominal field axis, independent of source quadrature.
    if probe['illumination'].pop('extended', None) is not None:
        probe['illumination'].update(divergence_x_mrad=0., divergence_y_mrad=0.)
    probe['illumination'].update(
        sampling='grid',
        samples_x=int(samples_xy),
        samples_y=int(samples_xy),
        wavelength_count=1,
        lambda_nm=lam0,
        wavelengths_nm=[lam0],
        wavelength_weights=[1.0],
        fields=[copy.deepcopy(field_obj)],
    )
    if samples_xy == 1:
        probe['illumination']['divergence_x_mrad'] = 0.0
        probe['illumination']['divergence_y_mrad'] = 0.0
    probe['tracing']['fresnel_split'] = bool(fresnel_split)
    probe['tracing']['max_paths'] = 512 if fresnel_split else 256
    if fresnel_split:
        probe['tracing']['max_events'] = min(int(probe['tracing'].get('max_events', 20)), 20)
        probe['tracing']['min_relative_weight'] = max(float(probe['tracing'].get('min_relative_weight', 5e-4)), 5e-4)
    probe = normalize_model(probe)
    if probe['mode'] == 'sequential' and not any(
        e['enabled'] and (e['type'] == 'detector' or (e['type'] == 'interface' and e['parameters']['interaction']['kind'] == 'detector'))
        for e in probe['elements']
    ):
        probe['mode'] = 'nonsequential'
    return trace_model(probe, detail='full', spatial_coherence='independent')


def _audit_normalized_model(model: dict) -> dict[str, Any]:
    """Deterministic multi-field, multi-ray, and non-sequential branch 3D geometry & topological sanity audit."""
    from .api import execute
    from .models import rotation_xyz

    geom = execute('geometry', model)
    surfaces = geom.get('surfaces') or geom.get('frame', {}).get('model', {}).get('surfaces') or []
    if not surfaces:
        return dict(
            schema='ope-geometry-audit-v1',
            status='warning',
            mode=model.get('mode'),
            surfaces_count=0,
            fields_audited=0,
            rays_audited=0,
            branches_audited=0,
            chief_ray_reached_detector=False,
            findings=[dict(
                severity='warning',
                code='empty_system',
                surface_id=None,
                message='Model has no enabled optical surfaces.',
            )],
            surface_trace=[],
            field_audits=[],
            marginal_ray_summary=dict(launched=0, reached_detector=0, clipped_by_nonstop_optics=0),
            branch_audits=[],
        )

    elem_map = {e['id']: e for e in model.get('elements', [])}
    surf_map = {s['id']: s for s in surfaces}
    det_surfaces = [s for s in surfaces if (s.get('interaction') or s.get('kind')) == 'detector']
    stop_surf_ids = {
        s['id'] for s in surfaces
        if (s.get('interaction') or s.get('kind')) == 'stop'
        or (elem_map.get(s.get('element_id'), {}).get('type') == 'stop')
    }
    has_annular = (
        any((s.get('aperture') or {}).get('shape') == 'annular' for s in surfaces)
        or model.get('illumination', {}).get('shape') == 'annular'
    )

    src = model['illumination']
    all_fields = list(src.get('fields') or [])
    if not all_fields:
        all_fields = [dict(id='field_0', offset_mm=[0.0, 0.0, 0.0], tilt_deg=[0.0, 0.0], roll_deg=0.0, weight=1.0)]
    audited_fields = all_fields[:12]

    findings: list[dict[str, Any]] = []
    primary_surface_trace: list[dict[str, Any]] = []
    field_audits: list[dict[str, Any]] = []
    primary_chief_reached_det: bool | None = None
    total_rays_audited = 0
    total_marg_launched = 0
    total_marg_reached = 0
    total_marg_clipped_nonstop = 0

    def _field_origin_dir(f_obj: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        p0 = np.asarray(src.get('position') if src.get('position') is not None else src.get('position_mm', [0.0, 0.0, 0.0]), dtype=np.float64)
        rot = rotation_xyz(src.get('rotation') if src.get('rotation') is not None else src.get('rotation_deg', [0.0, 0.0, 0.0]))
        k0 = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        p0 = p0 + np.asarray(f_obj.get('offset_mm', [0.0, 0.0, 0.0]), dtype=np.float64)
        tilt = f_obj.get('tilt_deg', [0.0, 0.0])
        if any(abs(float(x)) > 1e-12 for x in tilt):
            k0 = rot @ rotation_xyz([float(tilt[0]), float(tilt[1]), float(f_obj.get('roll_deg', 0.0))]) @ np.array([0.0, 0.0, 1.0])
        k0 = k0 / max(float(np.linalg.norm(k0)), 1e-15)
        return p0, k0

    def _path_reached_det(p_obj: dict[str, Any]) -> bool:
        if p_obj.get('termination') in ('detected', 'received'):
            return True
        for ev in p_obj.get('events', []):
            if ev.get('accepted', True):
                s_k = surf_map.get(str(ev.get('surface_id', '')), {}).get('interaction') or surf_map.get(str(ev.get('surface_id', '')), {}).get('kind')
                if s_k == 'detector' or ev.get('interaction') == 'detector':
                    return True
        return False

    for f_idx, f_obj in enumerate(audited_fields):
        fid = str(f_obj.get('id', f'field_{f_idx}'))
        p_src, k_src = _field_origin_dir(f_obj)
        f_findings_start = len(findings)

        # 1) Chief ray for this field
        if f_idx == 0:
            probe = _probe_chief_ray(model)
            chief_events = probe.get('events') or []
            chief_segments = probe.get('segments') or []
            chief_hits_count = int(probe.get('hits_count', 0) or 0)
            chief_term = probe.get('termination', 'escaped')
        else:
            f_res = _probe_field_rays(model, f_obj, samples_xy=1, fresnel_split=False)
            f_paths = f_res.get('paths') or []
            best_p = max(
                f_paths,
                key=lambda p: (_path_reached_det(p), float(p.get('weight', 0.0)), len(p.get('events', []))),
            ) if f_paths else {}
            chief_events = best_p.get('events') or []
            chief_segments = best_p.get('segments') or []
            chief_hits_count = len(f_res.get('hits', []))
            chief_term = best_p.get('termination', 'no_paths')
        total_rays_audited += 1

        c_findings, c_trace = _audit_ray_events(
            chief_events, p_src, k_src, surfaces, surf_map, elem_map,
            field_id=fid, ray_role='chief',
        )
        findings.extend(c_findings)
        if f_idx == 0:
            primary_surface_trace = c_trace

        hit_det_ids = [
            str(ev['surface_id'])
            for ev in chief_events
            if ev.get('accepted', True) and (
                (surf_map.get(str(ev.get('surface_id', '')), {}).get('interaction') or surf_map.get(str(ev.get('surface_id', '')), {}).get('kind')) == 'detector'
                or ev.get('interaction') == 'detector'
            )
        ]
        probe_detected = bool(hit_det_ids) or chief_term in ('detected', 'received') or chief_hits_count > 0
        chief_reached = probe_detected if det_surfaces else None
        if f_idx == 0:
            primary_chief_reached_det = chief_reached

        if model.get('mode') == 'sequential' and not has_annular and (chief_events or not chief_segments):
            visited_acc = {str(ev['surface_id']) for ev in chief_events if ev.get('accepted', True)}
            missing = [s['id'] for s in surfaces if s['id'] not in visited_acc]
            if missing:
                findings.append(dict(
                    severity='error',
                    code='incomplete_sequential_path',
                    surface_id=missing[0],
                    field_id=fid,
                    ray_role='chief',
                    message=f"{'' if f_idx == 0 else f'[{fid}] '}Sequential chief ray failed to traverse all prescription surfaces (missed/stopped at: {missing[:5]}).",
                    details=dict(field_id=fid, unreached_surfaces=missing),
                ))

        if det_surfaces and not probe_detected and not has_annular:
            target_det_id = model.get('analysis', {}).get('detector_id') or det_surfaces[-1]['id']
            det_desc = surf_map.get(target_det_id, det_surfaces[-1])
            p_det = np.asarray(det_desc['position_mm'], dtype=np.float64)
            acc_evs = [e for e in chief_events if e.get('accepted', True)]
            if acc_evs:
                last_ev = acc_evs[-1]
                prev_p = np.asarray(last_ev['position_mm'], dtype=np.float64)
                prev_k = np.asarray(last_ev.get('direction_out', k_src), dtype=np.float64)
                prev_k /= max(float(np.linalg.norm(prev_k)), 1e-15)
                prev_id = str(last_ev.get('surface_id', 'SOURCE'))
            else:
                prev_p, prev_k, prev_id = p_src, k_src, 'SOURCE'
            delta = p_det - prev_p
            t_cl = max(0.0, float(np.dot(delta, prev_k)))
            miss_mm = float(np.linalg.norm((prev_p + t_cl * prev_k) - p_det))
            findings.append(dict(
                severity='error',
                code='chief_ray_missed_detector',
                surface_id=det_desc['id'],
                field_id=fid,
                ray_role='chief',
                message=(
                    f"{'' if f_idx == 0 else f'[{fid}] '}Chief ray exited '{prev_id}' in direction {[round(float(x), 4) for x in prev_k]} and missed detector "
                    f"'{det_desc['id']}' at {[round(float(x), 2) for x in p_det]} by {miss_mm:.2f} mm."
                ),
                details=dict(
                    field_id=fid,
                    exit_surface_id=prev_id,
                    exit_position_mm=[_clean_float(x) for x in prev_p],
                    exit_direction=[_clean_float(x) for x in prev_k],
                    detector_position_mm=[_clean_float(x) for x in p_det],
                    miss_distance_mm=round(miss_mm, 4),
                ),
            ))

        # 2) Multi-ray marginal / beam-edge audit for this field (fast 3x3 bundle)
        marg_launched = 0
        marg_reached = 0
        marg_nonstop_clips: dict[str, int] = {}
        marg_stop_clips = 0
        try:
            m_res = _probe_field_rays(model, f_obj, samples_xy=3, fresnel_split=False)
            m_paths = m_res.get('paths') or []
            seen_codes_field: set[tuple[str, str | None]] = set()
            for p_idx, mp in enumerate(m_paths):
                # Recover true launch origin and launch direction from segments[0] (a_mm -> b_mm)
                segs = mp.get('segments') or []
                if segs and isinstance(segs[0], dict) and 'a_mm' in segs[0]:
                    mp_p0 = np.asarray(segs[0]['a_mm'], dtype=np.float64)
                    if 'b_mm' in segs[0]:
                        seg_d = np.asarray(segs[0]['b_mm'], dtype=np.float64) - mp_p0
                        seg_n = float(np.linalg.norm(seg_d))
                        mp_k0 = (seg_d / seg_n) if seg_n > 1e-12 else k_src
                    else:
                        mp_k0 = k_src
                else:
                    mp_p0 = np.asarray(mp.get('origin_mm', p_src), dtype=np.float64)
                    mp_k0 = np.asarray(mp.get('launch_direction', k_src), dtype=np.float64)
                    kn = float(np.linalg.norm(mp_k0))
                    mp_k0 = (mp_k0 / kn) if kn > 1e-12 else k_src
                # Skip the chief (pupil-center) ray already audited above so marginal_rays strictly tracks beam-edge rays
                is_center_ray = bool(mp.get('pupil_center')) or (
                    float(np.linalg.norm(mp_p0 - p_src)) < 1e-7 and float(np.linalg.norm(mp_k0 - k_src)) < 1e-7
                )
                if is_center_ray:
                    continue
                marg_launched += 1
                total_rays_audited += 1
                total_marg_launched += 1
                reached = _path_reached_det(mp)
                if reached:
                    marg_reached += 1
                    total_marg_reached += 1
                mp_evs = mp.get('events') or []
                m_find, _ = _audit_ray_events(
                    mp_evs, mp_p0, mp_k0, surfaces, surf_map, elem_map,
                    field_id=fid, ray_role=f'marginal_{p_idx}',
                )
                for mf in m_find:
                    dedup_key = (mf['code'], mf.get('surface_id'))
                    if dedup_key not in seen_codes_field:
                        seen_codes_field.add(dedup_key)
                        findings.append(mf)
                for ev in mp_evs:
                    if not ev.get('accepted', True):
                        csid = str(ev.get('surface_id', ''))
                        if csid in stop_surf_ids:
                            marg_stop_clips += 1
                            break
                        if csid:
                            marg_nonstop_clips[csid] = marg_nonstop_clips.get(csid, 0) + 1
                            total_marg_clipped_nonstop += 1
                            break
            if det_surfaces and probe_detected and marg_launched > 0 and marg_reached == 0 and marg_stop_clips == 0 and not has_annular:
                if marg_nonstop_clips:
                    worst_sid = max(marg_nonstop_clips.items(), key=lambda kv: kv[1])[0]
                    findings.append(dict(
                        severity='warning',
                        code='marginal_rays_fully_clipped',
                        surface_id=worst_sid,
                        field_id=fid,
                        ray_role='marginal',
                        message=(
                            f"[{fid}] Chief ray reached detector, but all {marg_launched} beam-edge marginal rays were clipped "
                            f"(primarily at non-stop surface '{worst_sid}'). Clear aperture may be severely undersized for the beam."
                        ),
                        details=dict(field_id=fid, marginal_launched=marg_launched, marginal_reached=marg_reached, clipped_by_surface=marg_nonstop_clips),
                    ))
                else:
                    target_det_id = model.get('analysis', {}).get('detector_id') or det_surfaces[-1]['id']
                    findings.append(dict(
                        severity='warning',
                        code='marginal_rays_missed_detector',
                        surface_id=target_det_id,
                        field_id=fid,
                        ray_role='marginal',
                        message=(
                            f"[{fid}] Chief ray reached detector, but all {marg_launched} beam-edge marginal rays bypassed optics or missed detectors. "
                            "Check beam width vs element/detector apertures."
                        ),
                        details=dict(field_id=fid, marginal_launched=marg_launched, marginal_reached=marg_reached),
                    ))
        except Exception:
            pass

        field_audits.append(dict(
            field_id=fid,
            tilt_deg=list(f_obj.get('tilt_deg', [0.0, 0.0])),
            offset_mm=list(f_obj.get('offset_mm', [0.0, 0.0, 0.0])),
            chief_reached_detector=chief_reached,
            marginal_rays_launched=marg_launched,
            marginal_rays_reached_detector=marg_reached,
            marginal_transmission_rate=round(marg_reached / marg_launched, 4) if marg_launched > 0 else None,
            findings_count=len(findings) - f_findings_start,
            max_chief_offset_mm=max((float(r['offset_mm']) for r in c_trace), default=0.0),
            worst_chief_incidence_deg=max((float(r['incidence_deg']) for r in c_trace), default=0.0),
        ))

    # 3) Non-sequential multi-branch audit (when nonsequential or splitters/fresnel_split/birefringent active)
    branch_audits: list[dict[str, Any]] = []
    has_split_optics = (
        model.get('mode') == 'nonsequential'
        or bool(model.get('tracing', {}).get('fresnel_split'))
        or any(e.get('enabled', True) and e.get('type') == 'splitter' for e in model.get('elements', []))
        or any(v.get('model') == 'birefringent' for v in (model.get('media') or {}).values())
    )
    if has_split_optics:
        try:
            f0 = audited_fields[0]
            p0, k0 = _field_origin_dir(f0)
            b_res = _probe_field_rays(model, f0, samples_xy=1, fresnel_split=bool(model.get('tracing', {}).get('fresnel_split')))
            b_paths = sorted(b_res.get('paths') or [], key=lambda p: -float(p.get('weight', 0.0)))
            seen_sigs: set[tuple[tuple[str, str], ...]] = set()
            seen_branch_codes: set[tuple[str, str | None]] = set()
            for bp in b_paths:
                evs = bp.get('events') or []
                sig = tuple((str(e.get('surface_id', '')), str(e.get('interaction', ''))) for e in evs if e.get('accepted', True))
                if not sig or sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                if len(branch_audits) >= 16:
                    break
                b_idx = len(branch_audits) + 1
                b_label = f'B{b_idx}'
                b_find, b_trace = _audit_ray_events(
                    evs, p0, k0, surfaces, surf_map, elem_map,
                    field_id=str(f0.get('id', 'field_0')), ray_role='branch', branch_label=b_label,
                )
                for bf in b_find:
                    dk = (bf['code'], bf.get('surface_id'))
                    if dk not in seen_branch_codes:
                        seen_branch_codes.add(dk)
                        findings.append(bf)
                hit_det = next(
                    (
                        str(e.get('surface_id'))
                        for e in reversed(evs)
                        if e.get('accepted', True) and (
                            (surf_map.get(str(e.get('surface_id', '')), {}).get('interaction') or surf_map.get(str(e.get('surface_id', '')), {}).get('kind')) == 'detector'
                            or e.get('interaction') == 'detector'
                        )
                    ),
                    None,
                )
                branch_audits.append(dict(
                    branch_id=b_label,
                    weight=round(float(bp.get('weight', 0.0)), 6),
                    termination=str(bp.get('termination', 'escaped')),
                    detector_id=hit_det,
                    steps=len(sig),
                    route_signature=' -> '.join(f'{s}:{a}' for s, a in sig[:8]) + (' -> ...' if len(sig) > 8 else ''),
                    max_offset_mm=max((float(r['offset_mm']) for r in b_trace), default=0.0),
                    status='failed' if any(f['severity'] == 'error' for f in b_find) else ('warning' if b_find else 'passed'),
                ))
        except Exception:
            pass

    has_err = any(f['severity'] == 'error' for f in findings)
    has_warn = any(f['severity'] == 'warning' for f in findings)
    status = 'failed' if has_err else ('warning' if has_warn else 'passed')

    return dict(
        schema='ope-geometry-audit-v1',
        status=status,
        mode=model.get('mode'),
        surfaces_count=len(surfaces),
        fields_audited=len(field_audits),
        rays_audited=total_rays_audited,
        branches_audited=len(branch_audits),
        chief_ray_reached_detector=primary_chief_reached_det,
        findings=findings,
        surface_trace=primary_surface_trace,
        field_audits=field_audits,
        marginal_ray_summary=dict(
            launched=total_marg_launched,
            reached_detector=total_marg_reached,
            transmission_rate=round(total_marg_reached / total_marg_launched, 4) if total_marg_launched > 0 else None,
            clipped_by_nonstop_optics=total_marg_clipped_nonstop,
        ),
        branch_audits=branch_audits,
    )


def _coerce_to_normalized_model(raw: dict) -> dict:
    from .optical_model import import_model, is_model, normalize, project_model

    doc = raw['scene'] if isinstance(raw, dict) and raw.get('schema') == 'ope-v03' and 'scene' in raw else raw
    doc = project_model(doc)
    return normalize(doc) if is_model(doc) else import_model(doc)


def audit_optical_geometry(
    source: str | Path | dict,
    *,
    config: int | None = None,
    agf_dir: str | None = None,
    engine: str = 'auto',
) -> dict[str, Any]:
    """Deterministically verify 3D component vertex alignment, clear-aperture centering, and sequential ray-crossing order."""
    raw = load_model_or_zmx(source, config=config, agf_dir=agf_dir, engine=engine)
    model = _coerce_to_normalized_model(raw)
    return _audit_normalized_model(model)


def load_model_or_zmx(
    source: str | Path | dict,
    *,
    config: int | None = None,
    agf_dir: str | None = None,
    engine: str = 'auto',
    apply_zmx_coatings: bool = True,
) -> dict:
    """Load an OPE JSON model/project/scene OR deterministically convert & geometry-audit a .zmx file in one step."""
    if isinstance(source, dict):
        return copy.deepcopy(source)
    p = Path(source)
    if p.suffix.lower() == '.zmx':
        from .exchange_cli import _auto_model_defaults, _run_extract_zemax
        from .exchange_model import to_model

        kw = {'config': int(config)} if config is not None else {}
        ex = _run_extract_zemax(p, engine=engine, agf_dir=agf_dir, **kw)
        defaults = _auto_model_defaults(ex)
        use_poly = len(ex.get('wavelengths_nm', [])) > 1
        model = to_model(
            ex,
            launch_z_mm=defaults['launch_z_mm'],
            cone_half_angle_rad=defaults['cone_half_angle_rad'],
            beam_diameter_mm=defaults['beam_diameter_mm'],
            polychromatic=use_poly, apply_zmx_coatings=apply_zmx_coatings,
        )
        model.setdefault('metadata', {})['geometry_audit'] = _audit_normalized_model(model)
        return model
    return json.loads(p.read_text(encoding='utf-8-sig').lstrip('\ufeff'))
