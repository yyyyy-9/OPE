"""FlexWave-style differentiable multi-field Zernike phase & freeform sag compensation.

Generalizes OPE's original aperture-stop Zernike phase optimizer:
- Supports `ope-optical-model-v1` (finite-conjugate objectives, collimated/afocal expanders, 3D folded/reflective paths)
- Supports arbitrary Fringe / Noll / OSA Zernike order (e.g. 9, 16, 25, 36, 37 Fringe modes)
- Supports two physical actuator mechanisms via PyTorch float64 L-BFGS autograd:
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
from .interactions import advance_opl, reflect, snell, grating_batch
from .io import system_from_dict, system_to_dict
from .models import Aperture, Rays, Surface, System, rotation_xyz
from .optical_model import import_model, native_document, normalize, project_model
from .pupil_state import sample_pupil_state
from .surface_ops import inside, _intersection
from .surface_primitives import eval_zernike_sag_grad, has_freeform_terms, intersect_general_surface


def _trace_differentiable(system: System, rays: Rays, *, virtual_ids=(), actuator_id=None,
                          actuator_mode='phase', coeff_nm=None, zernike_indexing='fringe',
                          norm_radius_mm=None, backend='numpy'):
    """Differentiable 3D sequential tracer supporting high-order Zernike phase & freeform sag actuators."""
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
            live = live & good & inside(p[:, 0], p[:, 1], s.aperture)
            continue

        c = ops.array(0.0 if s.radius_mm == 0 else 1.0 / s.radius_mm)
        conic = ops.array(s.conic)
        a = ops.array(s.asphere)
        prof = getattr(s, 'profile', 'conic')
        is_sag_act = (s.id == actuator_id and actuator_mode == 'zernike_sag' and coeff_nm is not None)
        z_coeff_mm = (coeff_nm * 1e-6) if is_sag_act else getattr(s, 'zernike_coeff_mm', ())
        z_rad = float(norm_radius_mm or getattr(s, 'zernike_radius_mm', 0.0) or max(s.aperture.width_mm, s.aperture.height_mm) * 0.5)
        z_idx = zernike_indexing if is_sag_act else getattr(s, 'zernike_indexing', 'fringe')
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

        hit = inside(p[:, 0], p[:, 1], s.aperture)
        if s.kind == 'block':
            hit = ~hit
        live = live & good & hit
        opl = advance_opl(opl, s.n_before, t)

        if s.id == actuator_id and actuator_mode == 'phase' and coeff_nm is not None:
            r_norm = float(norm_radius_mm or s.phase_radius_mm or max(s.aperture.width_mm, s.aperture.height_mm) * 0.5)
            w_mm, gx, gy = eval_zernike_sag_grad(p[:, 0], p[:, 1], coeff_nm * 1e-6, r_norm, indexing=zernike_indexing, ops=ops)
            opl = opl + w_mm
            px = s.n_before * lk[:, 0] + gx
            py = s.n_before * lk[:, 1] + gy
            disc = s.n_before ** 2 - px * px - py * py
            ev = disc <= 1e-14
            live = live & (~ev)
            sgn = xp.where(lk[:, 2] >= 0, lk[:, 2] * 0.0 + 1.0, lk[:, 2] * 0.0 - 1.0)
            lk = ops.stack([px, py, sgn * xp.sqrt(ops.clip(disc, 1e-30, float('inf')))]) / s.n_before
        elif s.kind == 'refract':
            transmitted, tir = snell(lk, n, s.n_before, s.n_after, ops, tir_epsilon=1e-14)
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
            live = live & prop
        elif s.kind == 'phase' and len(s.phase_coeff_nm) == 8:
            from .phase import evaluate_phase
            ph_mm, gx, gy = evaluate_phase(p[:, 0], p[:, 1], ops.array(s.phase_coeff_nm), s.phase_radius_mm, ops)
            opl = opl + ph_mm
            px = s.n_before * lk[:, 0] + gx
            py = s.n_before * lk[:, 1] + gy
            disc = s.n_before ** 2 - px * px - py * py
            live = live & (disc > 1e-14)
            sgn = xp.where(lk[:, 2] >= 0, lk[:, 2] * 0.0 + 1.0, lk[:, 2] * 0.0 - 1.0)
            lk = ops.stack([px, py, sgn * xp.sqrt(ops.clip(disc, 1e-30, float('inf')))]) / s.n_before

        o = p @ rot.T + origin
        k = lk @ rot.T

    return dict(position_mm=o, direction=k, opl_mm=opl, valid=live, output_index=system.surfaces[-1].n_after, ops=ops)


def _wavefront_opd_nm(traced, chief_traced, wavelength_nm: float, pupil_info: dict):
    """Differentiable exit-sphere or afocal-plane OPD (nm, piston removed) on valid rays."""
    ops = traced['ops']
    xp = ops.xp
    n_img = float(traced['output_index'])
    p = traced['position_mm']
    k = traced['direction']
    opl = traced['opl_mm']

    p_chief = chief_traced['position_mm'][0]
    k_chief = chief_traced['direction'][0]
    opl_chief = chief_traced['opl_mm'][0]

    if pupil_info.get('afocal', False):
        # Planar wavefront perpendicular to chief ray through p_chief
        proj = ops.sum((p - p_chief[None, :]) * k_chief[None, :], axis=1)
        raw_mm = (opl - n_img * proj) - opl_chief
    else:
        r_ref = float(pupil_info['reference_radius_mm'])
        if not math.isfinite(r_ref) or abs(r_ref) > 1e8:
            proj = ops.sum((p - p_chief[None, :]) * k_chief[None, :], axis=1)
            raw_mm = (opl - n_img * proj) - opl_chief
        else:
            # Center of exit pupil sphere lies along chief ray at distance -r_ref from image hit
            # Note: in OPE convention, reference_radius_mm = exit_z - image_z (negative when exit pupil is before image)
            center = p_chief + float(r_ref) * k_chief
            dp = p - center[None, :]
            # Distance s along k from p to sphere |p + s k - center|^2 = r_ref^2
            b = ops.sum(dp * k, axis=1)
            c_q = ops.sum(dp * dp, axis=1) - r_ref * r_ref
            disc = ops.clip(b * b - c_q, 0.0, float('inf'))
            root = xp.sqrt(disc)
            s1 = -b + root
            s2 = -b - root
            s_sphere = xp.where(abs(s1) < abs(s2), s1, s2)
            opl_sphere = opl + n_img * s_sphere
            raw_mm = -(opl_sphere - opl_chief)

    opd_nm = raw_mm * 1e6
    return opd_nm - ops.sum(opd_nm) / max(1, int(opd_nm.shape[0]))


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

    # Otherwise find homogeneous gap nearest stop_s in 3D
    best = None
    p_stop = np.asarray(stop_s.origin_mm, dtype=float)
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
            if best is None or cand[0] < best[0]:
                best = cand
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


def compensate_flexwave(raw_document, options=None, progress=None):
    """Run FlexWave multi-field PyTorch L-BFGS compensation on an `ope-optical-model-v1`."""
    import torch
    torch.set_num_threads(1)
    opt = dict(options or {})
    model = normalize(import_model(project_model(raw_document), mode='sequential'))

    method = opt.get('method', 'torch-lbfgs')
    iterations = int(opt.get('max_iterations', 35))
    grid_size = int(opt.get('grid_size', 11))
    pupil_fraction = float(opt.get('pupil_fraction', 0.95))
    regularization = float(opt.get('regularization', 1e-8))
    zernike_terms = int(opt.get('zernike_terms', 16))
    zernike_indexing = str(opt.get('zernike_indexing', 'fringe'))
    actuator = str(opt.get('actuator', 'phase'))
    surface_id = opt.get('surface_id')
    freeze_piston_tilt = bool(opt.get('freeze_piston_tilt', False))

    if actuator not in ('phase', 'zernike_sag'):
        raise ValueError("actuator must be 'phase' or 'zernike_sag'")
    if not 1 <= zernike_terms <= 64:
        raise ValueError('zernike_terms must be in 1..64')

    doc = native_document(model)
    base_sys = system_from_dict(doc)
    virtual_ids = tuple(doc.get('virtual_surfaces', ()))
    stop_id = model['analysis'].get('stop_id') or next((s.id for s in base_sys.surfaces[:-1] if s.kind != 'reference'), base_sys.surfaces[0].id)

    insert_index = None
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
        act_id = target_surf.id
        norm_r = float(opt.get('norm_radius_mm') or target_surf.phase_radius_mm if target_surf.phase_radius_mm > 1.0 else 0.5 * max(target_surf.aperture.width_mm, target_surf.aperture.height_mm))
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

    # Sample fixed aimed pupil bundles for each active field at primary wavelength
    from .pupil_state import _source_frame
    from .sequential_trace import trace_sequential_system
    from .workflow import sample_grid

    source = model['illumination']
    lam = float(source['lambda_nm'])
    finite = (source['kind'] == 'point')
    stop_at = next(i for i, s in enumerate(work_sys.surfaces) if s.id == stop_id)
    stop_face = work_sys.surfaces[stop_at]
    rot_stop = rotation_xyz(stop_face.rotation_deg)
    pos_stop = np.asarray(stop_face.origin_mm, dtype=float)
    sys_before_stop = System(work_sys.surfaces[:stop_at + 1], work_sys.wavelength_nm, work_sys.input_index)
    v_before = tuple(v for v in virtual_ids if v in {s.id for s in sys_before_stop.surfaces})

    def aim_launch_bundle(f_row, targets_uv):
        origin, plane_rot, launch_rot = _source_frame(source, f_row)
        dir0 = launch_rot[:, 2]

        def make_rays(param):
            if finite:
                kl = np.column_stack([param, np.ones(len(param))])
                kl /= np.linalg.norm(kl, axis=1, keepdims=True)
                dirs = kl @ launch_rot.T
                pos = np.broadcast_to(origin, dirs.shape).copy()
                opl0 = np.zeros(len(param))
            else:
                pos = np.column_stack([param, np.zeros(len(param))]) @ plane_rot.T + origin
                dirs = np.broadcast_to(dir0, pos.shape).copy()
                opl0 = work_sys.input_index * ((pos - origin) @ dir0)
            return Rays(pos, dirs, opl_mm=opl0, pupil_xy_mm=targets_uv if len(param) == len(targets_uv) else None)

        def map_stop(param):
            res = trace_sequential_system(sys_before_stop, make_rays(param), virtual_ids=v_before, strict=False, check_apertures=False)
            uv = ((np.asarray(res.position_mm, float) - pos_stop) @ rot_stop)[:, :2]
            return uv, np.asarray(res.valid, bool)

        seed = np.zeros((1, 2))
        eps = 1e-4 if finite else 1e-5
        c0, _ = map_stop(seed)
        jac0 = np.column_stack([(map_stop(seed + np.eye(2)[d] * eps)[0][0] - c0[0]) / eps for d in range(2)])
        param = seed + (targets_uv - c0[0]) @ np.linalg.inv(jac0).T
        for _ in range(14):
            mapped, good = map_stop(param)
            res_err = mapped - targets_uv
            if good.all() and np.max(np.linalg.norm(res_err, axis=1)) <= 1e-8:
                break
            jac = np.stack([(map_stop(param + np.eye(2)[d] * eps)[0] - map_stop(param - np.eye(2)[d] * eps)[0]) / (2.0 * eps) for d in range(2)], axis=2)
            step = np.linalg.solve(jac, res_err[..., None])[..., 0]
            lim = 0.2 if finite else 100.0
            param -= step / np.maximum(1.0, np.linalg.norm(step, axis=1) / lim)[:, None]
        return make_rays(param)

    bundles = []
    for f_row in source['fields']:
        f_wt = float(f_row.get('weight', 1.0))
        if f_wt <= 0:
            continue
        sampled = sample_pupil_state(
            work_sys, source, f_row, stop_id=stop_id, grid_size=grid_size,
            pupil_fraction=pupil_fraction, pupil_sampling='normalized_stop', virtual_ids=virtual_ids,
        )
        t_norm, _, _ = sample_grid(grid_size, 1.0, pupil_fraction)
        targets_stop = np.column_stack([t_norm[:, 0] * (stop_face.aperture.width_mm * 0.5), t_norm[:, 1] * (stop_face.aperture.height_mm * 0.5)])
        all_launch = aim_launch_bundle(f_row, targets_stop)
        chief_ray = aim_launch_bundle(f_row, np.zeros((1, 2)))

        # Baseline zero-actuation trace to identify unclipped training rays
        zero_np = np.zeros(zernike_terms, dtype=np.float64)
        tr_all = _trace_differentiable(
            work_sys, all_launch, virtual_ids=virtual_ids, actuator_id=act_id,
            actuator_mode=actuator, coeff_nm=zero_np, zernike_indexing=zernike_indexing,
            norm_radius_mm=norm_r, backend='numpy',
        )
        valid_mask = np.asarray(tr_all['valid'], dtype=bool)
        if int(np.sum(valid_mask)) < 4:
            raise ValueError(f"Field {f_row['id']}: fewer than 4 valid pupil rays ({int(np.sum(valid_mask))})")

        valid_rays = Rays(
            np.asarray(all_launch.position_mm, dtype=np.float64)[valid_mask],
            np.asarray(all_launch.direction, dtype=np.float64)[valid_mask],
            opl_mm=np.asarray(all_launch.opl_mm, dtype=np.float64)[valid_mask],
            pupil_xy_mm=targets_stop[valid_mask],
        )
        p_info = sampled.pupil
        exit_z = p_info.get('exit_z_mm')
        if sampled.afocal or exit_z is None:
            ref_r = float('inf')
        elif p_info.get('general_3d'):
            ref_r = float(exit_z)
        else:
            ref_r = float(exit_z - sampled.chief_image_mm[2])
        pupil_meta = dict(
            afocal=bool(sampled.afocal),
            exit_z_mm=exit_z,
            exit_radius_mm=p_info.get('exit_radius_mm'),
            reference_radius_mm=ref_r,
        )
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
        opd0 = _wavefront_opd_nm(tr0, ch0, lam, pupil_meta)
        bundles.append(dict(
            field_id=f_row['id'],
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
    active_mask_t = torch.tensor(active_mask_np, dtype=torch.float64)

    total_fw = sum(b['weight'] for b in bundles)
    theta = torch.zeros(zernike_terms, dtype=torch.float64, requires_grad=True)
    evaluations = 0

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
            opd_t = _wavefront_opd_nm(tr, ch, lam, b['pupil_meta'])
            loss = loss + opd_t.square().mean() * (b['weight'] / total_fw)
        return loss

    before_loss = float(objective(theta).detach())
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
                progress({'phase': 'flexwave_inverse', 'evaluations': evaluations, 'loss_nm2': float(loss.detach())})
            return loss

        optimizer.step(closure)
    elif method == 'scipy-lbfgs':
        from scipy.optimize import minimize

        def fn(x):
            nonlocal evaluations
            t_in = torch.tensor(x, dtype=torch.float64, requires_grad=True)
            loss = objective(t_in)
            grad = torch.autograd.grad(loss, t_in)[0]
            evaluations += 1
            return float(loss.detach()), grad.detach().numpy()

        solved = minimize(fn, np.zeros(zernike_terms), jac=True, method='L-BFGS-B', options={'maxiter': iterations, 'gtol': 1e-8, 'ftol': 1e-14})
        theta = torch.tensor(solved.x, dtype=torch.float64, requires_grad=True)
    else:
        raise ValueError(f'Unknown optimization method: {method}')

    after_loss = float(objective(theta).detach())
    grad_final = torch.autograd.grad(objective(theta), theta)[0]
    coeff_nm = (theta.detach().numpy() * active_mask_np)
    grad_max = float(np.max(np.abs(grad_final.detach().numpy() * active_mask_np)))
    converged = bool(math.isfinite(grad_max) and grad_max <= 1e-6)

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
        opd1 = np.asarray(_wavefront_opd_nm(tr1, ch1, lam, b['pupil_meta']), dtype=np.float64)
        field_rows.append(dict(
            field_id=b['field_id'],
            weight=b['weight'],
            before_rms_nm=b['before_rms_nm'],
            after_rms_nm=float(np.sqrt(np.mean(opd1 ** 2))),
            before_pv_nm=b['before_pv_nm'],
            after_pv_nm=float(np.ptp(opd1)),
            pupil_xy_mm=np.asarray(b['rays'].pupil_xy_mm, dtype=float).tolist(),
            before_opd_nm=b['before_opd_nm'].tolist(),
            after_opd_nm=opd1.tolist(),
        ))

    # Build a ready-to-use compensated model copy when actuator == 'zernike_sag'
    compensated_model = copy.deepcopy(model)
    if actuator == 'zernike_sag':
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

    return dict(
        schema_version='ope-compensation-v1',
        engine='flexwave-torch-autograd-v2',
        method=method,
        backend='torch-cpu-float64',
        actuator=dict(
            mode=actuator,
            surface_id=act_id,
            insert_index=insert_index,
            zernike_indexing=zernike_indexing,
            zernike_terms=zernike_terms,
            norm_radius_mm=norm_r,
            freeze_piston_tilt=freeze_piston_tilt,
        ),
        coeff_nm=coeff_nm.tolist(),
        coeff_mm=(coeff_nm * 1e-6).tolist(),
        objective_before_nm2=before_loss,
        objective_after_nm2=after_loss,
        rms_before_nm=float(math.sqrt(max(0.0, before_loss))),
        rms_after_nm=float(math.sqrt(max(0.0, after_loss - regularization * float(np.sum(coeff_nm ** 2))))),
        regularization=regularization,
        gradient_max=grad_max,
        closure_evaluations=evaluations,
        converged=converged,
        status='completed',
        execution_status='completed',
        fields=field_rows,
        compensated_model=compensated_model if actuator == 'zernike_sag' else None,
        scope='FlexWave multi-field nonlinear sequential re-trace with exact Zernike phase/freeform PyTorch autograd',
    )
