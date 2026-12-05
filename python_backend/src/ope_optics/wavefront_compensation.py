"""Differentiable and Fermat-based multi-field Zernike phase & freeform sag wavefront compensation.

Generalizes OPE's sequential aperture-stop Zernike phase optimizer:
- Supports `ope-optical-model-v1` (finite-conjugate objectives, collimated/afocal expanders, 3D folded/reflective paths)
- Supports arbitrary Fringe / Noll / OSA Zernike order (e.g. 9, 16, 25, 36, 37 Fringe modes)
- Supports two physical actuator mechanisms via PyTorch-free Fermat/Newton solvers, exact bidirectional back-trace, or CPU PyTorch float64 L-BFGS:
  1) `actuator='phase'`: internal pupil phase plate (adds exact OPD + generalized Snell eikonal ray deflection)
  2) `actuator='zernike_sag'`: deformable mirror or corrective freeform lens surface (exact 3D intersection + Snell/reflection)
"""
from dataclasses import replace
import copy
import hashlib
import json
import math
import numpy as np

from .arrays import Arrays
from .core import TraceResult
from .interactions import advance_opl, reflect, snell, grating_batch
from .io import system_from_dict, system_to_dict
from .models import Aperture, Rays, Surface, System, rotation_xyz
from .optical_model import import_model, native_document, normalize, project_model
from .execution import options as execution_options
from .pupil_state import sample_pupil_state, resolve_stop, reference_distance, referenced_path, _image_local_frame
from .surface_ops import inside, _intersection
from .surface_primitives import eval_zernike_sag_grad, has_freeform_terms, intersect_general_surface


def _trace_differentiable(system: System, rays: Rays, *, virtual_ids=(), actuator_id=None,
                          actuator_mode='phase', coeff_nm=None, zernike_indexing='fringe',
                          norm_radius_mm=None, backend='numpy', capture_actuators=False,
                          multi_actuators=None, check_apertures=True, record_history=False):
    """Differentiable 3D sequential tracer supporting single/multi-plane Zernike phase & freeform sag actuators."""
    ops = Arrays(backend)
    xp = ops.xp
    virtual = set(virtual_ids)
    o = ops.array(rays.position_mm)
    k = ops.unit(ops.array(rays.direction))
    count = len(o)
    w = ops.array(np.ones(count) if rays.weight is None else rays.weight)
    opl = ops.array(np.zeros(count) if rays.opl_mm is None else rays.opl_mm)
    pupil = ops.array(ops.detach(o[:, :2]) if rays.pupil_xy_mm is None else rays.pupil_xy_mm)
    live = w > 0
    status = w * 0
    records = []

    act_map = {}
    if multi_actuators:
        act_map.update(multi_actuators)
    elif actuator_id is not None:
        act_map[actuator_id] = dict(
            mode=actuator_mode,
            coeff_nm=coeff_nm,
            indexing=zernike_indexing,
            norm_radius_mm=norm_radius_mm,
        )
    captured = {}

    touching = set()
    prev_orig = None
    for face in system.surfaces:
        if face.kind == 'reference':
            continue
        orig_np = np.asarray(face.origin_mm, dtype=np.float64)
        if prev_orig is not None and np.linalg.norm(orig_np - prev_orig) < 1e-6:
            touching.add(face.id)
        prev_orig = orig_np

    for s in system.surfaces:
        origin = ops.array(s.origin_mm)
        rot = ops.array(rotation_xyz(s.rotation_deg))
        lo = (o - origin) @ rot
        lk = k @ rot
        if s.kind == 'reference':
            good = abs(lk[:, 2]) > 1e-12
            safe = xp.where(good, lk[:, 2], lk[:, 2] * 0.0 + 1.0)
            t = -lo[:, 2] / safe
            p = lo + t[:, None] * lk
            hit = inside(p[:, 0], p[:, 1], s.aperture) if check_apertures else good
            status = xp.where(live & (~good), status * 0 + 2, status)
            live = live & good
            status = xp.where(live & (~hit), status * 0 + 1, status)
            live = live & hit
            if record_history:
                records.append({
                    'id': s.id,
                    'position_mm': p @ rot.T + origin,
                    'direction': k,
                    'opl_mm': opl + s.n_before * t,
                    'valid': live,
                    'virtual': True,
                })
            continue

        c = ops.array(0.0 if s.radius_mm == 0 else 1.0 / s.radius_mm)
        conic = ops.array(s.conic)
        a = ops.array(s.asphere)
        prof = getattr(s, 'profile', 'conic')
        act_cfg = act_map.get(s.id)
        is_sag_act = (act_cfg is not None and act_cfg['mode'] == 'zernike_sag' and act_cfg['coeff_nm'] is not None)
        if is_sag_act:
            base_z = getattr(s, 'zernike_coeff_mm', ())
            delta_z = act_cfg['coeff_nm'] * 1e-6
            if len(base_z):
                m_len = max(len(base_z), int(delta_z.shape[0]))
                if backend == 'torch':
                    import torch
                    base_t = torch.zeros(m_len, dtype=torch.float64)
                    base_t[:len(base_z)] = torch.tensor(base_z, dtype=torch.float64)
                    if int(delta_z.shape[0]) < m_len:
                        pad = torch.zeros(m_len - int(delta_z.shape[0]), dtype=torch.float64)
                        delta_z = torch.cat([delta_z, pad])
                    z_coeff_mm = base_t + delta_z
                else:
                    merged_z = np.zeros(m_len, dtype=np.float64)
                    merged_z[:len(base_z)] += np.asarray(base_z, dtype=np.float64)
                    merged_z[:len(delta_z)] += np.asarray(delta_z, dtype=np.float64)
                    z_coeff_mm = merged_z
            else:
                z_coeff_mm = delta_z
        else:
            z_coeff_mm = getattr(s, 'zernike_coeff_mm', ())
        z_rad = float(
            (act_cfg['norm_radius_mm'] if act_cfg and act_cfg.get('norm_radius_mm') else 0.0)
            or getattr(s, 'zernike_radius_mm', 0.0)
            or max(s.aperture.width_mm, s.aperture.height_mm) * 0.5
        )
        z_idx = act_cfg['indexing'] if is_sag_act else getattr(s, 'zernike_indexing', 'fringe')
        g_sag = getattr(s, 'grid_sag', None)

        if is_sag_act or has_freeform_terms(s) or prof in ('cylinder_u', 'cylinder_v') or (s.id in virtual) or (s.id in touching):
            p, t, n, good = intersect_general_surface(
                lo, lk, c, conic, a,
                profile=prof,
                zernike_coeff_mm=z_coeff_mm,
                zernike_radius_mm=z_rad,
                zernike_indexing=z_idx,
                grid_sag=g_sag,
                signed=(s.id in virtual),
                touching=(s.id in touching),
                ops=ops,
            )
        else:
            p, t, n, good = _intersection(lo, lk, c, conic, a, ops)

        hit = inside(p[:, 0], p[:, 1], s.aperture) if check_apertures else good
        if s.kind == 'block' and check_apertures:
            hit = ~hit
        status = xp.where(live & (~good), status * 0 + 2, status)
        live = live & good
        status = xp.where(live & (~hit), status * 0 + 1, status)
        live = live & hit
        opl = advance_opl(opl, s.n_before, t)
        lk_in = lk

        if act_cfg is not None and act_cfg['mode'] == 'phase' and act_cfg['coeff_nm'] is not None:
            r_norm = float(act_cfg.get('norm_radius_mm') or s.phase_radius_mm or max(s.aperture.width_mm, s.aperture.height_mm) * 0.5)
            w_mm, gx, gy = eval_zernike_sag_grad(p[:, 0], p[:, 1], act_cfg['coeff_nm'] * 1e-6, r_norm, indexing=act_cfg['indexing'], ops=ops)
            opl = opl + w_mm
            px = s.n_before * lk[:, 0] + gx
            py = s.n_before * lk[:, 1] + gy
            disc = s.n_before ** 2 - px * px - py * py
            ev = disc <= 1e-14
            status = xp.where(live & ev, status * 0 + 4, status)
            live = live & (~ev)
            sgn = xp.where(lk[:, 2] >= 0, lk[:, 2] * 0.0 + 1.0, lk[:, 2] * 0.0 - 1.0)
            lk = ops.stack([px, py, sgn * xp.sqrt(ops.clip(disc, 1e-30, float('inf')))]) / s.n_before
        elif s.kind == 'refract':
            transmitted, tir = snell(lk, n, s.n_before, s.n_after, ops, tir_epsilon=1e-14)
            status = xp.where(live & tir, status * 0 + 3, status)
            live = live & (~tir)
            lk = transmitted
        elif s.kind == 'mirror':
            lk = reflect(lk, n, ops)
        elif s.kind == 'grating':
            phi = math.radians(s.groove_angle_deg)
            lk, prop = grating_batch(
                lk, n, [math.cos(phi), math.sin(phi), 0.0],
                system.wavelength_nm, s.grooves_mm, s.order, s.n_before, ops,
                index_out=s.n_after, transmitted=(s.grating_mode == 'transmission'),
            )
            status = xp.where(live & (~prop), status * 0 + 5, status)
            live = live & prop
        elif s.kind == 'phase' and len(s.phase_coeff_nm) == 8:
            from .phase import evaluate_phase
            ph_mm, gx, gy = evaluate_phase(p[:, 0], p[:, 1], ops.array(s.phase_coeff_nm), s.phase_radius_mm, ops)
            opl = opl + ph_mm
            px = s.n_before * lk[:, 0] + gx
            py = s.n_before * lk[:, 1] + gy
            disc = s.n_before ** 2 - px * px - py * py
            ev = disc <= 1e-14
            status = xp.where(live & ev, status * 0 + 4, status)
            live = live & (~ev)
            sgn = xp.where(lk[:, 2] >= 0, lk[:, 2] * 0.0 + 1.0, lk[:, 2] * 0.0 - 1.0)
            lk = ops.stack([px, py, sgn * xp.sqrt(ops.clip(disc, 1e-30, float('inf')))]) / s.n_before
        elif s.kind == 'phase' and len(s.phase_coeff_nm) not in (0, 8):
            r_norm = float(s.phase_radius_mm or max(s.aperture.width_mm, s.aperture.height_mm) * 0.5)
            w_mm, gx, gy = eval_zernike_sag_grad(
                p[:, 0], p[:, 1], ops.array(s.phase_coeff_nm) * 1e-6, r_norm,
                indexing=getattr(s, 'zernike_indexing', 'fringe'), ops=ops,
            )
            opl = opl + w_mm
            px = s.n_before * lk[:, 0] + gx
            py = s.n_before * lk[:, 1] + gy
            disc = s.n_before ** 2 - px * px - py * py
            ev = disc <= 1e-14
            status = xp.where(live & ev, status * 0 + 4, status)
            live = live & (~ev)
            sgn = xp.where(lk[:, 2] >= 0, lk[:, 2] * 0.0 + 1.0, lk[:, 2] * 0.0 - 1.0)
            lk = ops.stack([px, py, sgn * xp.sqrt(ops.clip(disc, 1e-30, float('inf')))]) / s.n_before

        if capture_actuators and act_cfg is not None and backend == 'numpy':
            p_np = np.asarray(p, dtype=np.float64)
            li_np = np.asarray(lk_in, dtype=np.float64)
            lo_np = np.asarray(lk, dtype=np.float64)
            if act_cfg['mode'] == 'phase':
                obliq = np.ones(len(p_np), dtype=np.float64)
            else:
                # Exact Fermat first-order OPD sensitivity to local +z surface sag displacement:
                # d(OPL) / d(delta_z) = n_before * k_in_z - n_after * k_out_z
                n_out_eff = s.n_before if s.kind == 'mirror' else s.n_after
                obliq = s.n_before * li_np[:, 2] - n_out_eff * lo_np[:, 2]
            captured[s.id] = dict(
                hit_xy_mm=p_np[:, :2].copy(),
                hit_xyz_mm=p_np.copy(),
                lk_in=li_np.copy(),
                lk_out=lo_np.copy(),
                obliquity=obliq,
            )

        o = p @ rot.T + origin
        k = lk @ rot.T
        if record_history:
            rec = {'id': s.id, 'position_mm': o, 'direction': k, 'opl_mm': opl, 'valid': live}
            if s.id in virtual:
                rec['virtual_step'] = True
            records.append(rec)

    out = dict(
        position_mm=o, direction=k, opl_mm=opl, valid=live, weight=xp.where(live, w, w * 0.0),
        status=status, pupil_xy_mm=pupil, output_index=system.surfaces[-1].n_after, ops=ops,
    )
    if capture_actuators:
        out['captured'] = captured
    if record_history:
        out['history'] = tuple(records)
    return out


def trace_general_phase_system(system: System, rays: Rays, *, virtual_ids=(), backend='numpy',
                               history=True, strict=False, check_apertures=True) -> TraceResult:
    """Sequential trace adapter for systems containing general 1..64-term Zernike phase surfaces."""
    tr = _trace_differentiable(
        system, rays, virtual_ids=virtual_ids, backend=backend,
        check_apertures=check_apertures, record_history=history,
    )
    if strict and not bool(tr['ops'].xp.all(tr['valid'])):
        raise ValueError('ray failed during general Zernike phase sequential trace')
    return TraceResult(
        tr['position_mm'], tr['direction'], tr['opl_mm'], tr['weight'], tr['valid'],
        tr['status'], tr['pupil_xy_mm'], tr['output_index'],
        tr.get('history', ()), backend,
    )


def _wavefront_opd_nm(traced, chief_traced, pupil_info):
    """Same receiver-frame reference and piston removal as the aimed STOP performance analysis."""
    ops = traced['ops']
    basis = ops.array(pupil_info['image_basis'])
    origin = ops.array(pupil_info['image_origin'])
    p = (traced['position_mm'] - origin) @ basis
    k = traced['direction'] @ basis
    center = (chief_traced['position_mm'][0] - origin) @ basis
    chief = ops.unit(chief_traced['direction'][0] @ basis)
    n = float(traced['output_index'])
    opl = traced['opl_mm']
    afocal = pupil_info['afocal']
    if not afocal:
        cross = ops.xp.linalg.cross(k, chief[None, :] + k*0) if ops.torch else np.cross(k, chief)
        na_over_n = ops.xp.sqrt(ops.sum(cross*cross).max())
        radius, _ = reference_distance(p-center, k-chief, pupil_info['stop_radius_mm'], na_over_n, ops)
        step = (-radius-p[:,2])/k[:,2]
        p = p + step[:,None]*k
        opl = opl + n*step
    path = referenced_path(p,k,opl,n,center,chief,afocal,ops)
    return (path-path.mean())*1e6


def _insert_auto_phase_surface(system: System, stop_id: str) -> tuple[System, Surface, int]:
    """Insert a planar phase surface at or immediately adjacent to stop_id in 3D space."""
    faces = list(system.surfaces)
    stop_idx = next((i for i, s in enumerate(faces) if s.id == stop_id), 0)
    stop_s = faces[stop_idx]
    if stop_s.kind in ('stop', 'plane', 'reference'):
        radius = 0.5 * max(stop_s.aperture.width_mm, stop_s.aperture.height_mm)
        rot_st = rotation_xyz(stop_s.rotation_deg)
        offset_mm = 0.05
        if stop_idx + 1 < len(faces):
            gap_next = float(np.linalg.norm(np.asarray(faces[stop_idx + 1].origin_mm, float) - np.asarray(stop_s.origin_mm, float)))
            offset_mm = min(0.05, 0.25 * max(1e-3, gap_next))
        ph_orig = tuple((np.asarray(stop_s.origin_mm, float) + offset_mm * rot_st[:, 2]).tolist())
        ph = Surface(
            'compensation_phase',
            kind='phase',
            origin_mm=ph_orig,
            rotation_deg=stop_s.rotation_deg,
            n_before=stop_s.n_after,
            n_after=stop_s.n_after,
            aperture=Aperture(shape='circle', width_mm=2.0 * radius, height_mm=2.0 * radius),
            phase_radius_mm=radius,
        )
        insert_at = min(len(faces) - 1, stop_idx + 1)
        faces.insert(insert_at, ph)
        return replace(system, surfaces=tuple(faces)), ph, insert_at

    # Otherwise find homogeneous gap nearest stop_s in 3D, preferring ambient/air gaps over solid glass interiors
    best_air = None
    best_any = None
    p_stop = np.asarray(stop_s.origin_mm, dtype=float)
    n_amb = float(system.input_index)
    for slot, (a, b) in enumerate(zip(faces, faces[1:])):
        if a.kind == 'reference' or b.kind == 'reference':
            continue
        if abs(a.n_after - b.n_before) > 1e-12:
            continue
        pa = np.asarray(a.origin_mm, dtype=float)
        pb = np.asarray(b.origin_mm, dtype=float)
        gap = float(np.linalg.norm(pb - pa))
        if gap > 0.1:
            mid = 0.5 * (pa + pb)
            dist = float(np.linalg.norm(mid - p_stop))
            rad = 0.5 * max(a.aperture.width_mm, b.aperture.width_mm)
            cand = (dist, mid, a.rotation_deg, a.n_after, rad, slot + 1)
            is_air = abs(a.n_after - n_amb) <= 1e-6 and not (a.id.endswith('_front') and b.id.endswith('_back'))
            if is_air and (best_air is None or cand[0] < best_air[0]):
                best_air = cand
            if best_any is None or cand[0] < best_any[0]:
                best_any = cand
    best = best_air if best_air is not None else best_any
    if best is None:
        raise ValueError('No safe internal homogeneous gap found for automatic phase-plate insertion; specify surface_id explicitly')
    _, mid, rot, n_med, rad, slot = best
    ph = Surface(
        'compensation_phase',
        kind='phase',
        origin_mm=tuple(mid.tolist()),
        rotation_deg=rot,
        n_before=n_med,
        n_after=n_med,
        aperture=Aperture(shape='circle', width_mm=2.0 * rad, height_mm=2.0 * rad),
        phase_radius_mm=rad,
    )
    faces.insert(slot, ph)
    return replace(system, surfaces=tuple(faces)), ph, slot


def _zernike_basis_matrix(xs, ys, zernike_terms: int, norm_radius_mm: float, indexing: str = 'fringe') -> np.ndarray:
    """Evaluate N x M Zernike basis matrix (dimensionless, i.e., nm OPD per 1 nm coeff)."""
    ops_np = Arrays('numpy')
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    B = np.empty((len(x_arr), zernike_terms), dtype=np.float64)
    eye = np.eye(zernike_terms, dtype=np.float64)
    for k in range(zernike_terms):
        w_val, _, _ = eval_zernike_sag_grad(x_arr, y_arr, eye[k], norm_radius_mm, indexing=indexing, ops=ops_np)
        B[:, k] = np.asarray(w_val, dtype=np.float64)
    return B


def _opd_sign_for_pupil(pupil_meta: dict) -> float:
    """Return +1: both afocal planar and p_chief-centered spherical OPD increase by +dOPL under +phase."""
    return 1.0


def compensate_wavefront(raw_document, options=None, progress=None):
    """Run unified multi-field wavefront compensation via direct-Newton, direct-Fermat, exact bidirectional back-trace, or PyTorch/SciPy L-BFGS."""
    opt = execution_options('compensate', options)
    if opt.get('basis') == 'legacy8':
        raise ValueError('Use api.execute for the legacy8 fixed-exit-pupil basis')
    model = normalize(import_model(project_model(raw_document), mode='sequential'))
    method, iterations = opt['method'], opt['max_iterations']
    grid_size, pupil_fraction = opt['grid_size'], opt['pupil_fraction']
    scope, regularization = opt['pupil_scope'], opt['regularization']
    zernike_terms, zernike_indexing = opt['zernike_terms'], opt['zernike_indexing']
    actuator, surface_id = opt['actuator'], opt['surface_id']
    freeze_piston_tilt, warm_start = opt['freeze_piston_tilt'], opt['warm_start']
    field_index = opt['field_index']

    if method not in ('direct-fermat', 'direct-newton', 'bidirectional', 'torch-lbfgs', 'scipy-lbfgs'):
        raise ValueError(f'Unknown optimization method: {method}')
    if actuator not in ('phase', 'zernike_sag'):
        raise ValueError("actuator must be 'phase' or 'zernike_sag'")
    if method == 'bidirectional' and actuator != 'phase':
        raise ValueError("method='bidirectional' requires actuator='phase' (exact bidirectional Fermat phase back-trace)")
    if not 1 <= zernike_terms <= 64:
        raise ValueError('zernike_terms must be in 1..64')

    doc = native_document(model)
    base_sys = system_from_dict(doc)
    virtual_ids = tuple(doc.get('virtual_surfaces', ()))
    source = model['illumination']
    declared_stop = model['analysis'].get('stop_id')
    stop_id = resolve_stop(base_sys, source, declared_stop, virtual_ids)

    insert_index = None
    auto_inserted_phase = False
    if actuator == 'phase':
        if surface_id:
            target_surf = next((s for s in base_sys.surfaces if s.id == surface_id), None)
            if target_surf is None:
                raise ValueError(f'Unknown actuator surface_id: {surface_id}')
            work_sys = base_sys
            insert_index = next(i for i, s in enumerate(work_sys.surfaces) if s.id == surface_id)
        else:
            existing_ph = next((s for s in base_sys.surfaces if s.kind == 'phase'), None)
            if existing_ph is not None:
                target_surf = existing_ph
                work_sys = base_sys
                insert_index = next(i for i, s in enumerate(work_sys.surfaces) if s.id == existing_ph.id)
            else:
                work_sys, target_surf, insert_index = _insert_auto_phase_surface(base_sys, stop_id)
                auto_inserted_phase = True
        act_id = target_surf.id
        default_r = target_surf.phase_radius_mm if target_surf.phase_radius_mm > 1.0 else 0.5 * max(target_surf.aperture.width_mm, target_surf.aperture.height_mm)
        norm_r = float(opt.get('norm_radius_mm') or default_r)
    else:
        if not surface_id:
            raise ValueError("actuator='zernike_sag' requires an explicit surface_id (mirror or refractive interface)")
        target_surf = next((s for s in base_sys.surfaces if s.id == surface_id), None)
        if target_surf is None or target_surf.kind not in ('refract', 'mirror'):
            raise ValueError(f"Surface {surface_id!r} must be a 'refract' or 'mirror' surface for zernike_sag actuation")
        work_sys = base_sys
        act_id = target_surf.id
        insert_index = next(i for i, s in enumerate(work_sys.surfaces) if s.id == surface_id)
        norm_r = float(opt.get('norm_radius_mm') or 0.5 * max(target_surf.aperture.width_mm, target_surf.aperture.height_mm))

    # A phase actuator replaces the phase law on an existing plate. Never
    # silently replace refraction/reflection or apply the old phase twice.
    if actuator == 'phase' and not auto_inserted_phase:
        if target_surf.kind != 'phase':
            raise ValueError('Select an existing phase surface or use automatic insertion')
        target_surf = replace(target_surf, phase_coeff_nm=())
        faces = list(work_sys.surfaces)
        faces[insert_index] = target_surf
        work_sys = replace(work_sys, surfaces=tuple(faces))

    # Sample fixed aimed pupil bundles for each active field at primary wavelength
    stop_face = next(s for s in work_sys.surfaces if s.id == stop_id)
    zero_np = np.zeros(zernike_terms, dtype=np.float64)
    sampling = dict(grid_size=grid_size, pupil_fraction=pupil_fraction, pupil_scope=scope, pupil_sampling='aimed_stop')
    bundles = []
    for source_index, f_row in enumerate(source['fields']):
        f_wt = float(f_row.get('weight', 1.0))
        if f_wt <= 0:
            continue
        sampled = sample_pupil_state(
            work_sys, source, f_row, stop_id=stop_id, virtual_ids=virtual_ids,
            afocal_hint=bool(model.get('metadata', {}).get('afocal_image_space')), **sampling)
        launch = sampled.launch
        mask = sampled.valid
        if mask.sum() < 4:
            raise ValueError(f"Field {f_row['id']}: fewer than 4 valid pupil rays ({mask.sum()}/{len(mask)}, {scope})")
        valid_rays, chief_ray = launch.select(mask), launch.chief
        counts = dict(requested=len(mask), geometric=int(launch.geometric.sum()),
                      illuminated=int((launch.geometric & launch.illuminated).sum()), used=int(mask.sum()),
                      weight_per_sample=1./int(mask.sum()), grid_indices=sampled.grid_indices[mask].tolist())
        pupil_meta = dict(afocal=sampled.afocal, reference_radius_mm=sampled.pupil['exit_z_mm'],
                          stop_radius_mm=max(stop_face.aperture.width_mm,stop_face.aperture.height_mm)/2)
        tr0 = _trace_differentiable(
            work_sys, valid_rays, virtual_ids=virtual_ids, actuator_id=act_id,
            actuator_mode=actuator, coeff_nm=zero_np, zernike_indexing=zernike_indexing,
            norm_radius_mm=norm_r, backend='numpy',
        )
        ch0 = _trace_differentiable(
            work_sys, chief_ray, virtual_ids=virtual_ids, actuator_id=act_id,
            actuator_mode=actuator, coeff_nm=zero_np, zernike_indexing=zernike_indexing,
            norm_radius_mm=norm_r, backend='numpy',
        )
        if not np.all(tr0['valid']):
            raise ValueError(f"Field {f_row['id']}: retrace lost a valid pupil sample")
        origin, basis = _image_local_frame(work_sys.surfaces[-1], ch0['direction'][0])
        pupil_meta.update(image_origin=origin, image_basis=basis)
        opd0 = _wavefront_opd_nm(tr0, ch0, pupil_meta)
        bundles.append(dict(
            field_id=f_row['id'], source_index=source_index, sampling=counts,
            weight=f_wt,
            rays=valid_rays,
            chief_ray=chief_ray,
            pupil_meta=pupil_meta,
            baseline_valid=np.asarray(tr0['valid'], dtype=bool),
            before_opd_nm=np.asarray(opd0, dtype=np.float64),
            before_rms_nm=float(np.sqrt(np.mean(opd0 ** 2))),
            before_pv_nm=float(np.ptp(opd0)),
        ))

    # Active Zernike indices: piston Z1 (index 0) never changes OPD, freeze index 0 (and optionally tilt 1,2)
    frozen_indices = {0} | ({1, 2} if freeze_piston_tilt else set())
    active_mask_np = np.array([0.0 if i in frozen_indices else 1.0 for i in range(zernike_terms)], dtype=np.float64)
    active_idx = np.flatnonzero(active_mask_np > 0.5)
    if not bundles:
        raise ValueError('At least one positive-weight field is required')
    total_fw = sum(b['weight'] for b in bundles)

    def _eval_numpy_all(c_vec):
        loss_val = float(np.sum((c_vec * active_mask_np) ** 2)) * regularization
        opds = []
        caps = []
        for b in bundles:
            tr = _trace_differentiable(
                work_sys, b['rays'], virtual_ids=virtual_ids, actuator_id=act_id,
                actuator_mode=actuator, coeff_nm=c_vec, zernike_indexing=zernike_indexing,
                norm_radius_mm=norm_r, backend='numpy', capture_actuators=True,
            )
            ch = _trace_differentiable(
                work_sys, b['chief_ray'], virtual_ids=virtual_ids, actuator_id=act_id,
                actuator_mode=actuator, coeff_nm=c_vec, zernike_indexing=zernike_indexing,
                norm_radius_mm=norm_r, backend='numpy', capture_actuators=True,
            )
            if not np.array_equal(tr['valid'], b['baseline_valid']) or not bool(ch['valid'][0]):
                raise ValueError('Actuator excursion changed pupil clipping; increase regularization or reduce step')
            opd_v = np.asarray(_wavefront_opd_nm(tr, ch, b['pupil_meta']), dtype=np.float64)
            loss_val += float(np.mean(opd_v ** 2)) * (b['weight'] / total_fw)
            opds.append(opd_v)
            caps.append(tr['captured'][act_id])
        return loss_val, opds, caps

    def _fermat_jacobian(c_cur, opds_cur, caps_cur):
        """Assemble exact Fermat pupil-mapping Gauss-Newton Jacobian and negative gradient on active Zernike modes."""
        A_blocks = []
        r_blocks = []
        for b, opd_v, cap in zip(bundles, opds_cur, caps_cur):
            sign = _opd_sign_for_pupil(b['pupil_meta'])
            B_full = _zernike_basis_matrix(cap['hit_xy_mm'][:, 0], cap['hit_xy_mm'][:, 1], zernike_terms, norm_r, zernike_indexing)
            J = (sign * cap['obliquity'])[:, None] * B_full[:, active_idx]
            J = J - np.mean(J, axis=0, keepdims=True)
            sw = math.sqrt((b['weight'] / total_fw) / max(1, len(opd_v)))
            A_blocks.append(J * sw)
            r_blocks.append(-opd_v * sw)
        A = np.vstack(A_blocks)
        rhs = np.concatenate(r_blocks)
        g = A.T @ rhs - regularization * c_cur[active_idx]
        # True gradient magnitude of ||e(c)||^2 + lambda||c||^2 at c_cur: grad = -2 * g
        grad_cur = float(2.0 * np.max(np.abs(g))) if len(g) else 0.0
        return A, rhs, g, grad_cur

    def _solve_gn_step(A, g, mu: float = 0.0):
        H = A.T @ A + (regularization + mu) * np.eye(len(active_idx))
        try:
            dc_act = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            dc_act = np.linalg.lstsq(H, g, rcond=None)[0]
        dc = np.zeros(zernike_terms, dtype=np.float64)
        dc[active_idx] = dc_act
        return dc

    def _fermat_linear_step(c_cur, opds_cur, caps_cur):
        A, _, g, grad_cur = _fermat_jacobian(c_cur, opds_cur, caps_cur)
        return _solve_gn_step(A, g, 0.0), grad_cur

    zero_c = np.zeros(zernike_terms, dtype=np.float64)
    before_loss, opds0, caps0 = _eval_numpy_all(zero_c)
    direct_coeff, direct_grad = _fermat_linear_step(zero_c, opds0, caps0)
    evaluations = 0
    bidirectional_metrics = None
    step_inf = 0.0
    n_iters = 1

    if method == 'bidirectional':
        b_bt = next((b for b in bundles if b['source_index'] == field_index), None)
        if b_bt is None:
            raise ValueError(f'field_index {field_index} must refer to a positive-weight field in the source')
        r_ref_bt = float(b_bt['pupil_meta']['reference_radius_mm'] or 0.)
        if b_bt['pupil_meta'].get('afocal', False) or not math.isfinite(r_ref_bt) or abs(r_ref_bt) > 1e8:
            raise ValueError("method='bidirectional' requires a finite-conjugate focusing image target")
        ch_bt = _trace_differentiable(work_sys, b_bt['chief_ray'], virtual_ids=virtual_ids, backend='numpy')
        p_img_bt = np.asarray(ch_bt['position_mm'][0], dtype=np.float64)
        obj_orig_bt = np.asarray(b_bt['chief_ray'].position_mm[0], dtype=np.float64)
        bt_res = bidirectional_backtrace_phase(
            work_sys, obj_orig_bt, p_img_bt, act_id, b_bt['rays'],
            zernike_terms=zernike_terms, zernike_indexing=zernike_indexing,
            norm_radius_mm=norm_r, virtual_ids=virtual_ids, ref_radius_mm=abs(r_ref_bt),
            freeze_piston_tilt=freeze_piston_tilt,
        )
        backend_name = 'numpy-cpu-float64'
        engine_name = 'wavefront-bidirectional-fermat-v1'
        coeff_nm = np.asarray(bt_res['coeff_nm'], dtype=np.float64)
        after_loss, _, _ = _eval_numpy_all(coeff_nm)
        evaluations = 1
        n_iters = 1
        grad_max = float(bt_res['snell_gradient_rms_rad'])
        aim_tol = 1e-8
        converged = bool(math.isfinite(bt_res['max_backward_aim_error_mm']) and bt_res['max_backward_aim_error_mm'] <= aim_tol)
        termination = 'exact_bidirectional_fermat' if converged else 'backward_aim_tolerance_exceeded'
        optimizer_info = dict(
            iterations=1, iteration_limit=1, termination=termination,
            gradient_converged=converged, warm_start=False,
            backward_aim_error_mm=float(bt_res['max_backward_aim_error_mm']),
        )
        convergence_info = dict(
            converged=converged, criterion='max_backward_aim_error_mm', tolerance=aim_tol,
            gradient_max=grad_max, reason=termination,
            max_backward_aim_error_mm=float(bt_res['max_backward_aim_error_mm']),
        )
        # All fixed-target diagnostics use the same applied coefficients, including frozen tilt.
        excluded = {'schema','coeff_nm','hit_xy_mm','exact_phi_nm','before_opd_nm','after_opd_nm'}
        bidirectional_metrics = dict(field_index=field_index, field_id=b_bt['field_id'],
                                     **{k:v for k,v in bt_res.items() if k not in excluded})
    elif method in ('direct-fermat', 'direct-newton'):
        backend_name = 'numpy-cpu-float64'
        engine_name = 'wavefront-direct-fermat-v1'
        tol_step = 1e-6
        if method == 'direct-fermat':
            coeff_nm = direct_coeff.copy()
            after_loss, cur_opds, cur_caps = _eval_numpy_all(coeff_nm)
            evaluations = 1
            n_iters = 1
            _, grad_max = _fermat_linear_step(coeff_nm, cur_opds, cur_caps)
            converged = True
            termination = 'direct_closed_form'
            step_inf = 0.0
        else:
            # Monotone-descent Gauss-Newton with backtracking + Levenberg-Marquardt damping from zero baseline
            coeff_nm = zero_c.copy()
            after_loss = before_loss
            cur_opds = opds0
            cur_caps = caps0
            evaluations = 0
            n_iters = 0
            converged = False
            termination = 'iteration_budget'
            step_inf = float('inf')
            grad_max = direct_grad
            while True:
                A_k, _, g_k, g_est = _fermat_jacobian(coeff_nm, cur_opds, cur_caps)
                dc = _solve_gn_step(A_k, g_k, 0.0)
                step_inf = float(np.max(np.abs(dc)))
                grad_max = g_est
                if step_inf <= tol_step:
                    converged = True
                    termination = 'fixed_point_tolerance'
                    break
                if n_iters >= max(1, iterations):
                    converged = False
                    termination = 'iteration_budget'
                    break
                accepted = False
                # 1) Undamped Gauss-Newton backtracking (fast 1-eval acceptance on well-conditioned problems)
                alpha = 1.0
                for _ in range(7):
                    cand = coeff_nm + alpha * dc
                    try:
                        cand_loss, cand_opds, cand_caps = _eval_numpy_all(cand)
                        evaluations += 1
                    except ValueError:
                        alpha *= 0.5
                        continue
                    if cand_loss <= after_loss + (0.0 if n_iters == 0 else 1e-15):
                        coeff_nm, after_loss, cur_opds, cur_caps = cand, cand_loss, cand_opds, cand_caps
                        n_iters += 1
                        accepted = True
                        break
                    alpha *= 0.5
                # 2) Levenberg-Marquardt damping fallback for ill-conditioned high-order bases or strong ray deflection
                if not accepted and len(active_idx) > 0:
                    diag_max = max(float(np.max(np.diag(A_k.T @ A_k))), 1.0)
                    for mu_scale in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e5):
                        dc_lm = _solve_gn_step(A_k, g_k, mu_scale * diag_max)
                        if float(np.max(np.abs(dc_lm))) <= 1e-15:
                            continue
                        for alpha_lm in (1.0, 0.5):
                            cand = coeff_nm + alpha_lm * dc_lm
                            try:
                                cand_loss, cand_opds, cand_caps = _eval_numpy_all(cand)
                                evaluations += 1
                            except ValueError:
                                continue
                            if cand_loss < after_loss:
                                coeff_nm, after_loss, cur_opds, cur_caps = cand, cand_loss, cand_opds, cand_caps
                                n_iters += 1
                                accepted = True
                                break
                        if accepted:
                            break
                if not accepted:
                    converged = False
                    termination = 'line_search_stopped'
                    break
                if progress:
                    progress({'phase': 'wavefront_inverse', 'evaluations': evaluations, 'loss_nm2': after_loss})
        optimizer_info = dict(
            iterations=n_iters,
            iteration_limit=max(1, iterations) if method == 'direct-newton' else 1,
            termination=termination,
            gradient_converged=converged,
            warm_start=warm_start,
            last_step_nm=step_inf,
        )
        convergence_info = dict(
            converged=converged,
            criterion='direct_fermat_closed_form' if method == 'direct-fermat' else 'max_abs_coeff_step_nm',
            tolerance=tol_step,
            gradient_max=grad_max,
            reason=termination,
            last_step_nm=step_inf,
        )
    else:
        import torch
        torch.set_num_threads(1)
        backend_name = 'torch-cpu-float64'
        engine_name = 'wavefront-torch-autograd-v2'
        active_mask_t = torch.tensor(active_mask_np, dtype=torch.float64)
        init_np = np.zeros(zernike_terms, dtype=np.float64)
        if warm_start:
            try:
                if _eval_numpy_all(direct_coeff)[0] < before_loss:
                    init_np = direct_coeff.copy()
            except ValueError:
                pass
        theta = torch.tensor(init_np, dtype=torch.float64, requires_grad=True)

        def objective(raw_coeff):
            coeff = raw_coeff * active_mask_t
            loss = (coeff.square().sum()) * regularization
            for b in bundles:
                tr = _trace_differentiable(
                    work_sys, b['rays'], virtual_ids=virtual_ids, actuator_id=act_id,
                    actuator_mode=actuator, coeff_nm=coeff, zernike_indexing=zernike_indexing,
                    norm_radius_mm=norm_r, backend='torch',
                )
                ch = _trace_differentiable(
                    work_sys, b['chief_ray'], virtual_ids=virtual_ids, actuator_id=act_id,
                    actuator_mode=actuator, coeff_nm=coeff, zernike_indexing=zernike_indexing,
                    norm_radius_mm=norm_r, backend='torch',
                )
                if not np.array_equal(tr['valid'].detach().numpy(), b['baseline_valid']) or not bool(ch['valid'].detach().numpy()[0]):
                    raise ValueError('Actuator excursion changed pupil clipping; increase regularization or reduce step')
                opd_t = _wavefront_opd_nm(tr, ch, b['pupil_meta'])
                loss = loss + opd_t.square().mean() * (b['weight'] / total_fw)
            return loss

        solved = None
        optimizer = None
        if method == 'torch-lbfgs':
            optimizer = torch.optim.LBFGS(
                [theta], lr=1.0, max_iter=iterations, history_size=12,
                line_search_fn='strong_wolfe', tolerance_grad=1e-8, tolerance_change=1e-14,
            )

            def closure():
                nonlocal evaluations
                optimizer.zero_grad(set_to_none=True)
                loss = objective(theta)
                loss.backward()
                evaluations += 1
                if progress:
                    progress({'phase': 'wavefront_inverse', 'evaluations': evaluations, 'loss_nm2': float(loss.detach())})
                return loss

            optimizer.step(closure)
        else:
            from scipy.optimize import minimize

            def fn(x):
                nonlocal evaluations
                t_in = torch.tensor(x, dtype=torch.float64, requires_grad=True)
                loss = objective(t_in)
                grad = torch.autograd.grad(loss, t_in)[0]
                evaluations += 1
                return float(loss.detach()), grad.detach().numpy()

            solved = minimize(fn, init_np, jac=True, method='L-BFGS-B', options={'maxiter': iterations, 'gtol': 1e-8, 'ftol': 1e-14})
            theta = torch.tensor(solved.x, dtype=torch.float64, requires_grad=True)

        after_loss = float(objective(theta).detach())
        grad_final = torch.autograd.grad(objective(theta), theta)[0]
        coeff_nm = (theta.detach().numpy() * active_mask_np)
        grad_max = float(np.max(np.abs(grad_final.detach().numpy() * active_mask_np)))
        tol_grad = 1e-7
        converged = bool(math.isfinite(grad_max) and grad_max <= tol_grad)
        if optimizer is not None:
            st = optimizer.state[theta]
            n_iters = int(st.get('n_iter', 0))
            termination = 'gradient_tolerance' if converged else ('iteration_budget' if n_iters >= iterations else 'optimizer_stopped')
            optimizer_info = dict(
                iterations=n_iters, iteration_limit=iterations, termination=termination,
                gradient_converged=converged, warm_start=warm_start,
            )
        else:
            n_iters = int(solved.nit)
            termination = str(solved.message)
            optimizer_info = dict(
                iterations=n_iters, iteration_limit=iterations, termination=termination,
                success=bool(solved.success), gradient_converged=converged, warm_start=warm_start,
            )
        convergence_info = dict(
            converged=converged, criterion='max_abs_gradient', tolerance=tol_grad,
            gradient_max=grad_max,
            reason='gradient_tolerance' if converged else ('iteration_limit' if n_iters >= iterations else 'optimizer_stopped'),
        )

    field_rows = []
    for b in bundles:
        tr1 = _trace_differentiable(
            work_sys, b['rays'], virtual_ids=virtual_ids, actuator_id=act_id,
            actuator_mode=actuator, coeff_nm=coeff_nm, zernike_indexing=zernike_indexing,
            norm_radius_mm=norm_r, backend='numpy',
        )
        ch1 = _trace_differentiable(
            work_sys, b['chief_ray'], virtual_ids=virtual_ids, actuator_id=act_id,
            actuator_mode=actuator, coeff_nm=coeff_nm, zernike_indexing=zernike_indexing,
            norm_radius_mm=norm_r, backend='numpy',
        )
        opd1 = np.asarray(_wavefront_opd_nm(tr1, ch1, b['pupil_meta']), dtype=np.float64)
        field_rows.append(dict(
            field_id=b['field_id'], field_index=b['source_index'], sampling=b['sampling'],
            weight=b['weight'],
            before_rms_nm=b['before_rms_nm'],
            after_rms_nm=float(np.sqrt(np.mean(opd1 ** 2))),
            before_pv_nm=b['before_pv_nm'],
            after_pv_nm=float(np.ptp(opd1)),
            pupil_xy_mm=np.asarray(b['rays'].pupil_xy_mm, dtype=float).tolist(),
            before_opd_nm=b['before_opd_nm'].tolist(),
            after_opd_nm=opd1.tolist(),
        ))

    # Build a normalized, immediately retraceable compensated_model for BOTH 'phase' and 'zernike_sag'!
    compensated_model = copy.deepcopy(model)
    applied_to_model = False
    phase_surface_dict = None
    if actuator == 'zernike_sag':
        # If target surface is part of a composite element (e.g. lens/plate/mirror), materialize ONLY that element into explicit interfaces
        if not any(el['id'] == act_id and el['type'] == 'interface' for el in compensated_model['elements']):
            from .conventions import INTERFACE_DEFAULTS
            env_mid = compensated_model['environment']['medium_id']
            new_elements = []
            for elem in compensated_model['elements']:
                matches = [s for s in work_sys.surfaces if s.id == elem['id'] or s.id.startswith(elem['id'] + '_')]
                if any(s.id == act_id for s in matches) and elem['type'] != 'interface':
                    glass_mid = elem.get('parameters', {}).get('medium_id', env_mid)
                    for idx_s, s_sub in enumerate(matches):
                        m_before = env_mid if idx_s == 0 else glass_mid
                        m_after = glass_mid if (s_sub.kind == 'refract' and idx_s == 0 and len(matches) > 1) else env_mid
                        if s_sub.kind != 'refract':
                            m_before = m_after = env_mid
                        sub_p = copy.deepcopy(INTERFACE_DEFAULTS)
                        sub_p['geometry'].update(
                            profile=getattr(s_sub, 'profile', 'conic'),
                            radius_mm=float(s_sub.radius_mm),
                            conic=float(s_sub.conic),
                            asphere=[float(v) for v in s_sub.asphere],
                            zernike_indexing=getattr(s_sub, 'zernike_indexing', 'fringe'),
                            zernike_radius_mm=float(getattr(s_sub, 'zernike_radius_mm', 0.0)),
                            zernike_coeff_mm=[float(v) for v in getattr(s_sub, 'zernike_coeff_mm', ())],
                        )
                        sub_p['aperture'].update(
                            shape=s_sub.aperture.shape,
                            width_mm=float(s_sub.aperture.width_mm),
                            height_mm=float(s_sub.aperture.height_mm),
                            inner_mm=float(s_sub.aperture.inner_mm),
                        )
                        sub_p['interaction'].update(
                            kind=s_sub.kind,
                            medium_before=m_before,
                            medium_after=m_after,
                        )
                        new_elements.append(dict(
                            id=s_sub.id,
                            name=s_sub.id,
                            type='interface',
                            enabled=True,
                            position_mm=[float(v) for v in s_sub.origin_mm],
                            rotation_deg=[float(v) for v in s_sub.rotation_deg],
                            parameters=sub_p,
                        ))
                else:
                    new_elements.append(elem)
            compensated_model['elements'] = new_elements
        for elem in compensated_model['elements']:
            if elem['id'] == act_id and elem['type'] == 'interface':
                g = elem['parameters']['geometry']
                existing = np.asarray(g.get('zernike_coeff_mm', []), dtype=float)
                merged = np.zeros(max(len(existing), len(coeff_nm)), dtype=float)
                if len(existing):
                    merged[:len(existing)] += existing
                merged[:len(coeff_nm)] += coeff_nm * 1e-6
                g['profile'] = 'zernike'
                g['zernike_indexing'] = zernike_indexing
                g['zernike_radius_mm'] = norm_r
                g['zernike_coeff_mm'] = merged.tolist()
                applied_to_model = True
                break
    else:
        # Store 1-based Zernike [Z1..ZN] phase coefficients; pad length 8 -> 9 with trailing 0.0
        # so len(phase_coeff_nm) != 8 unambiguously distinguishes Zernike basis from legacy 8-term phase.py!
        stored_phase_coeff = coeff_nm.tolist()
        if len(stored_phase_coeff) == 8:
            stored_phase_coeff = stored_phase_coeff + [0.0]
        existing_el = next((el for el in compensated_model['elements'] if el['id'] == act_id and el['type'] == 'interface'), None)
        if existing_el is not None:
            existing_el['parameters']['geometry']['zernike_indexing'] = zernike_indexing
            existing_el['parameters']['interaction']['kind'] = 'phase'
            existing_el['parameters']['interaction']['phase_radius_mm'] = norm_r
            existing_el['parameters']['interaction']['phase_coeff_nm'] = stored_phase_coeff
            applied_to_model = True
        else:
            from .conventions import INTERFACE_DEFAULTS
            # Map the compiled predecessor to its physical owner, including disabled rows.
            from .optical_model import describe
            owners = {s['id']:s['element_id'] for s in describe(model, meshes=False)['surfaces']}
            prev_id = owners[work_sys.surfaces[insert_index-1].id]
            el_slot = next(i+1 for i,el in enumerate(compensated_model['elements']) if el['id']==prev_id)
            prev_el = compensated_model['elements'][el_slot-1]
            med_id = compensated_model['environment']['medium_id']
            if prev_el['type'] == 'interface':
                med_id = prev_el['parameters']['interaction'].get('medium_after', med_id)
            p_params = copy.deepcopy(INTERFACE_DEFAULTS)
            p_params['geometry'].update(profile='conic', radius_mm=0.0, conic=0.0, asphere=[], zernike_indexing=zernike_indexing)
            p_params['aperture'].update(
                shape=target_surf.aperture.shape,
                width_mm=float(target_surf.aperture.width_mm),
                height_mm=float(target_surf.aperture.height_mm),
                inner_mm=float(target_surf.aperture.inner_mm),
            )
            p_params['interaction'].update(
                kind='phase',
                medium_before=med_id,
                medium_after=med_id,
                phase_radius_mm=norm_r,
                phase_coeff_nm=stored_phase_coeff,
            )
            new_phase_el = dict(
                id=act_id,
                name='补偿相位面',
                type='interface',
                enabled=True,
                position_mm=[float(v) for v in target_surf.origin_mm],
                rotation_deg=[float(v) for v in target_surf.rotation_deg],
                parameters=p_params,
            )
            compensated_model['elements'].insert(el_slot, new_phase_el)
            applied_to_model = True
        ph_surf_obj = replace(
            target_surf,
            kind='phase',
            phase_radius_mm=norm_r,
            phase_coeff_nm=tuple(stored_phase_coeff),
            zernike_indexing=zernike_indexing,
        )
        phase_surface_dict = system_to_dict(System((ph_surf_obj,), work_sys.wavelength_nm, target_surf.n_before))['surfaces'][0]

    if not applied_to_model:
        raise RuntimeError(f'Failed to write actuator {actuator!r} on surface {act_id!r} into compensated_model')
    analysis = compensated_model['analysis']
    analysis['stop_id'] = stop_id
    analysis['performance_options'] = {**analysis.get('performance_options', {}), **sampling}
    if analysis['performance_options'].get('fft_size', 256) < 2*(grid_size-1):
        analysis['performance_options']['fft_size'] = 128
    compensated_model = normalize(compensated_model)
    written = system_from_dict(native_document(compensated_model))
    if [s.id for s in written.surfaces] != [s.id for s in work_sys.surfaces]:
        raise ValueError('Written surface order differs from the solved route. Choose an explicit actuator on this route.')

    linear_rms_nm = float(math.sqrt(max(0.0, _eval_numpy_all(direct_coeff)[0] - regularization * float(np.sum(direct_coeff ** 2)))))
    nonlinear_rms_nm = float(math.sqrt(max(0.0, after_loss - regularization * float(np.sum(coeff_nm ** 2)))))

    out_payload = dict(
        schema_version='ope-compensation-v1',
        stop_id=stop_id, stop_selection='declared' if declared_stop else 'limiting_aperture',
        sampling=sampling, wavelength_nm=work_sys.wavelength_nm,
        reference='Chief-centered receiver-frame eikonal, piston removed, uniform weights on fixed launch samples',
        replay_performance_options=analysis['performance_options'],
        engine=engine_name,
        method=method,
        backend=backend_name,
        warm_start=warm_start,
        actuator=dict(
            mode=actuator,
            surface_id=act_id,
            insert_index=insert_index,
            auto_inserted=auto_inserted_phase, origin_mm=list(target_surf.origin_mm),
            zernike_indexing=zernike_indexing,
            zernike_terms=zernike_terms,
            norm_radius_mm=norm_r,
            freeze_piston_tilt=freeze_piston_tilt,
        ),
        phase_insert_index=insert_index if actuator == 'phase' else None,
        phase_surface=phase_surface_dict,
        coeff_nm=coeff_nm.tolist(),
        coeff_mm=(coeff_nm * 1e-6).tolist(),
        direct_fermat_coeff_nm=direct_coeff.tolist(),
        objective_before_nm2=before_loss,
        objective_after_nm2=after_loss,
        rms_before_nm=float(math.sqrt(max(0.0, before_loss))),
        rms_after_nm=nonlinear_rms_nm,
        regularization=regularization,
        gradient_max=grad_max,
        closure_evaluations=evaluations,
        converged=converged,
        convergence=convergence_info,
        optimizer=optimizer_info,
        status='completed',
        execution_status='completed',
        fields=field_rows,
        held_out=[],
        linear_comparison=dict(
            coeff_nm=direct_coeff.tolist(),
            linear_coeff_retraced_rms_nm=linear_rms_nm,
            nonlinear_retraced_rms_nm=nonlinear_rms_nm,
        ),
        compensated_model=compensated_model,
        scope='Unified multi-field direct-Fermat / direct-Newton / bidirectional back-trace / PyTorch autograd wavefront compensation',
    )
    if bidirectional_metrics is not None:
        out_payload['bidirectional_metrics'] = bidirectional_metrics
    return out_payload


def _target_metrics(trace, target, normal, radius, include=None):
    """Compare actual intercepts and infinite ray lines against the same fixed target."""
    valid = np.asarray(trace['valid'], bool)
    if include is not None:
        valid = valid & include
    if not valid.any():
        raise ValueError('No valid rays reached the receiver for fixed-target verification')
    delta = np.asarray(trace['position_mm'])[valid] - target
    k = np.asarray(trace['direction'])[valid]
    along = np.sum(delta*k, axis=1)
    closest = delta - along[:,None]*k
    transverse = delta - (delta @ normal)[:,None]*normal
    def rms_um(v):
        return float(np.sqrt(np.mean(np.sum(v*v,axis=1))))*1e3
    disc = radius**2 - np.sum(closest*closest,axis=1)
    if np.any(disc < 0):
        raise ValueError('Reference sphere misses verification rays. Increase ref_radius_mm')
    step = -along - np.sqrt(disc)
    path = np.asarray(trace['opl_mm'])[valid] + trace['output_index']*step
    opd = (path-path.mean())*1e6
    return dict(opd_nm=opd.tolist(), rms_nm=float(np.sqrt(np.mean(opd**2))),
                image_plane_spot_rms_um=rms_um(transverse),
                closest_approach_rms_um=rms_um(closest),
                spot_rms_um=rms_um(transverse), received_rays=int(valid.sum()))


def bidirectional_backtrace_phase(
    system: System,
    obj_origin_mm,
    img_target_mm,
    phase_surface_id: str,
    rays_forward: Rays,
    *,
    zernike_terms: int = 37,
    zernike_indexing: str = 'fringe',
    norm_radius_mm: float | None = None,
    virtual_ids=(),
    aim_tol_mm: float = 1e-10,
    ref_radius_mm: float = 100.0,
    freeze_piston_tilt: bool = False,
) -> dict:
    """Exact single-field nonlinear phase compensation via bidirectional (forward + backward) Fermat ray tracing.

    Traces rays FORWARD from object point `obj_origin_mm` to `phase_surface_id` to obtain exact incoming OPL_front(x_s, y_s),
    and simultaneously traces an ideal spherical wave BACKWARD from `img_target_mm` through the reversed rear lens group
    to hit the EXACT same coordinates (x_s, y_s) on `phase_surface_id` to obtain exact outgoing OPL_rear_ideal(x_s, y_s).
    By Fermat's Principle & the eikonal equation, the exact zero-aberration nonlinear compensation phase is:
        Phi_exact(x_s, y_s) = -(OPL_front(x_s, y_s) + OPL_rear_ideal(x_s, y_s)) + const
    whose transverse gradient automatically satisfies generalized Snell's law n_s*(k_out_ideal - k_in).
    """
    faces = list(system.surfaces)
    ph_idx = next((i for i, s in enumerate(faces) if s.id == phase_surface_id), None)
    if ph_idx is None:
        raise ValueError(f'Unknown phase_surface_id: {phase_surface_id!r}')
    ph = faces[ph_idx]
    rot_ph = rotation_xyz(ph.rotation_deg)
    orig_ph = np.asarray(ph.origin_mm, dtype=np.float64)
    r_norm = float(norm_radius_mm or ph.phase_radius_mm or 0.5 * max(ph.aperture.width_mm, ph.aperture.height_mm))

    # 1. Forward trace from object to phase plane
    front_sys = System(tuple(faces[:ph_idx + 1]), system.wavelength_nm, system.input_index)
    v_front = tuple(v for v in virtual_ids if v in {s.id for s in front_sys.surfaces})
    tr_f = _trace_differentiable(front_sys, rays_forward, virtual_ids=v_front, backend='numpy')
    ok_f = np.asarray(tr_f['valid'], dtype=bool)
    if int(np.sum(ok_f)) < 4:
        raise ValueError('Fewer than 4 valid forward rays reached the phase plane')
    p_fwd_w = np.asarray(tr_f['position_mm'], dtype=np.float64)[ok_f]
    k_fwd_w = np.asarray(tr_f['direction'], dtype=np.float64)[ok_f]
    opl_front = np.asarray(tr_f['opl_mm'], dtype=np.float64)[ok_f]
    hit_loc_f = (p_fwd_w - orig_ph[None, :]) @ rot_ph
    targets_xy = hit_loc_f[:, :2]
    k_in_loc = k_fwd_w @ rot_ph

    # 2. Construct exact reversed rear system: from image point backward through rear lenses to phase plane!
    rear_faces = []
    for s in reversed(faces[ph_idx + 1:-1]):
        if s.kind == 'refract':
            rear_faces.append(replace(s, n_before=s.n_after, n_after=s.n_before))
        else:
            rear_faces.append(s)
    # Final target plane in backward trace is the phase surface itself (unclipped during shooting)
    ph_target = replace(
        ph,
        kind='plane',
        n_before=ph.n_after,
        n_after=ph.n_after,
        aperture=Aperture(shape='unbounded', width_mm=ph.aperture.width_mm, height_mm=ph.aperture.height_mm),
    )
    rear_faces.append(ph_target)
    img_n = float(faces[-1].n_before)
    rear_sys = System(tuple(rear_faces), system.wavelength_nm, img_n)
    v_rear = tuple(v for v in virtual_ids if v in {s.id for s in rear_sys.surfaces})

    # Seed backward launch slopes from nominal full forward trace (exact opposite of rays arriving at image!)
    tr_nom = _trace_differentiable(system, rays_forward, virtual_ids=virtual_ids, backend='numpy')
    k_img_nom = np.asarray(tr_nom['direction'], dtype=np.float64)[ok_f]
    p_img = np.asarray(img_target_mm, dtype=np.float64)
    # Backward rays start at p_img and travel along -k_img_nom (so kz < 0 for +z systems)
    k_seed = -k_img_nom
    kz_sign = -1.0 if float(np.median(k_seed[:, 2])) < 0.0 else 1.0
    kz_abs = np.maximum(1e-12, np.abs(k_seed[:, 2]))
    slopes = np.column_stack([k_seed[:, 0] / kz_abs, k_seed[:, 1] / kz_abs])

    def _trace_bwd(sl):
        dirs = np.column_stack([sl[:, 0], sl[:, 1], np.full(len(sl), kz_sign, dtype=np.float64)])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pos = np.broadcast_to(p_img[None, :], dirs.shape).copy()
        rays_b = Rays(pos, dirs, opl_mm=np.zeros(len(sl), dtype=np.float64))
        tr_b = _trace_differentiable(rear_sys, rays_b, virtual_ids=v_rear, backend='numpy')
        loc_b = (np.asarray(tr_b['position_mm'], dtype=np.float64) - orig_ph[None, :]) @ rot_ph
        return loc_b[:, :2], tr_b

    # Vectorized 2D Newton aiming so backward rays from P_img land on EXACT forward hit points targets_xy!
    eps = 1e-5
    max_aim_err = float('inf')
    tr_b = None
    for _ in range(16):
        xy_b, tr_b = _trace_bwd(slopes)
        err = xy_b - targets_xy
        max_aim_err = float(np.max(np.linalg.norm(err, axis=1)))
        if max_aim_err <= aim_tol_mm:
            break
        xy_dx, _ = _trace_bwd(slopes + np.array([eps, 0.0]))
        xy_dy, _ = _trace_bwd(slopes + np.array([0.0, eps]))
        j00 = (xy_dx[:, 0] - xy_b[:, 0]) / eps
        j10 = (xy_dx[:, 1] - xy_b[:, 1]) / eps
        j01 = (xy_dy[:, 0] - xy_b[:, 0]) / eps
        j11 = (xy_dy[:, 1] - xy_b[:, 1]) / eps
        det = j00 * j11 - j01 * j10
        safe_det = np.where(np.abs(det) > 1e-18, det, 1.0)
        dsx = (j11 * err[:, 0] - j01 * err[:, 1]) / safe_det
        dsy = (-j10 * err[:, 0] + j00 * err[:, 1]) / safe_det
        step = np.column_stack([dsx, dsy])
        step_norm = np.linalg.norm(step, axis=1)
        scale = np.maximum(1.0, step_norm / 0.15)
        slopes = slopes - step / scale[:, None]

    ok_b = np.asarray(tr_b['valid'], dtype=bool)
    if ok_b.sum() < 4:
        raise ValueError('Fewer than four valid reverse rays for the phase fit')
    opl_rear = np.asarray(tr_b['opl_mm'], dtype=np.float64)
    k_bwd_w = np.asarray(tr_b['direction'], dtype=np.float64)
    k_out_ideal_loc = (-k_bwd_w) @ rot_ph  # reverse backward direction to obtain forward ideal outgoing ray

    # 3. EXACT nonlinear Fermat phase (zero small-aberration approximation!)
    exact_phi_nm = -(opl_front + opl_rear) * 1e6
    exact_phi_nm = exact_phi_nm - float(np.mean(exact_phi_nm[ok_b]))

    # 4. Project exact Fermat phase onto Zernike basis (and check generalized Snell gradient agreement!)
    B = _zernike_basis_matrix(targets_xy[ok_b, 0], targets_xy[ok_b, 1], zernike_terms, r_norm, zernike_indexing)
    coeff_nm, *_ = np.linalg.lstsq(B, exact_phi_nm[ok_b], rcond=None)
    coeff_nm[0] = 0.0  # piston does not affect wavefront or ray deflection
    normal = rotation_xyz(faces[-1].rotation_deg)[:,2]
    def verify(coeff):
        traced = _trace_differentiable(
            system, rays_forward, virtual_ids=virtual_ids, actuator_id=phase_surface_id,
            actuator_mode='phase', coeff_nm=coeff, zernike_indexing=zernike_indexing,
            norm_radius_mm=r_norm, backend='numpy')
        return _target_metrics(traced, p_img, normal, ref_radius_mm, ok_f)

    extra = {}
    if freeze_piston_tilt and np.any(abs(coeff_nm[1:3]) > 1e-12):
        extra['unmasked_after_rms_nm'] = verify(coeff_nm)['rms_nm']
        extra['unmasked_basis_projection_rms_nm'] = float(np.std(B @ coeff_nm - exact_phi_nm[ok_b]))
    if freeze_piston_tilt:
        coeff_nm[1:3] = 0.
    fit_resid_nm = float(np.std(B @ coeff_nm - exact_phi_nm[ok_b]))

    # Verify generalized Snell gradient: grad(Phi) == n_s * (k_out_ideal_xy - k_in_xy)
    _, gx_fit, gy_fit = eval_zernike_sag_grad(
        targets_xy[ok_b, 0], targets_xy[ok_b, 1], coeff_nm * 1e-6, r_norm, indexing=zernike_indexing, ops=Arrays('numpy')
    )
    req_gx = ph.n_before * (k_out_ideal_loc[ok_b, 0] - k_in_loc[ok_b, 0])
    req_gy = ph.n_before * (k_out_ideal_loc[ok_b, 1] - k_in_loc[ok_b, 1])
    snell_grad_rms = float(np.sqrt(np.mean((gx_fit - req_gx) ** 2 + (gy_fit - req_gy) ** 2)))

    # 5. Forward nonlinear verification trace through FULL system with generalized Snell phase plate!
    tr_before = _trace_differentiable(system, rays_forward, virtual_ids=virtual_ids, backend='numpy')
    before = _target_metrics(tr_before, p_img, normal, ref_radius_mm, ok_f)
    after = verify(coeff_nm)
    return dict(
        schema='ope-bidirectional-backtrace-v1', freeze_piston_tilt_applied=freeze_piston_tilt, **extra,
        phase_surface_id=phase_surface_id,
        zernike_terms=zernike_terms,
        zernike_indexing=zernike_indexing,
        norm_radius_mm=r_norm,
        valid_rays=int(np.sum(ok_b)),
        max_backward_aim_error_mm=max_aim_err,
        exact_phi_nm=exact_phi_nm.tolist(),
        hit_xy_mm=targets_xy.tolist(),
        coeff_nm=coeff_nm.tolist(),
        basis_projection_rms_nm=fit_resid_nm,
        snell_gradient_rms_rad=snell_grad_rms,
        target_mm=p_img.tolist(), reference_radius_mm=float(ref_radius_mm),
        spot_reference='Receiver-local transverse intercepts about the fixed target',
        **{'before_'+key:value for key,value in before.items()},
        **{'after_'+key:value for key,value in after.items()},
    )

