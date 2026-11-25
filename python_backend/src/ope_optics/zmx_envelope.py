"""Sequential ray-envelope solver for DIAM=0 surfaces and return-leg glass intersection diagnostics."""
import copy
import math
import numpy as np
from .zmx_agf import _fmt, _reflect_vec, _snell_vec

def _envelope_pupil_samples(n_grid, n_rim):
    """Build normalized circular pupil samples (rim + uniform interior disk grid)."""
    ang = np.linspace(0.0, 2.0 * math.pi, int(n_rim), endpoint=False)
    rim = np.column_stack([np.cos(ang), np.sin(ang)])
    gx = np.linspace(-1.0, 1.0, int(n_grid))
    xx, yy = np.meshgrid(gx, gx)
    mask = (xx * xx + yy * yy) <= 1.0 + 1e-12
    grid = np.column_stack([xx[mask], yy[mask]])
    return np.vstack([rim, grid])


def resolve_missing_diam_apertures(exchange, *, rel_tol=1e-4):
    """Solve true multi-field x multi-wavelength sequential beam-envelope clear semi-diameters
    for active surfaces imported with DIAM=0 (Automatic / unbounded without explicit aperture).

    Shared across sequential (`--config N` / `to_model`) and non-sequential (`merge_zmx_configs_to_nonseq`)
    paths. Mutates `exchange` in place and attaches `exchange['metadata']['aperture_healing']` with exact
    provenance (`sequential_envelope` or `heuristic_fallback`) whenever any DIAM=0 surface is present.
    """
    rows = exchange.get('rows') or []
    target_indices = [
        i for i in range(1, len(rows))
        if float(rows[i].get('semi_diameter_mm', 0.0) or 0.0) <= 1e-12
        and rows[i].get('native_aperture_type', 'None') in ('None', 'FloatingAperture')
    ]
    if not target_indices:
        return None

    target_ids = {rows[i]['id'] for i in target_indices}
    cfg = exchange['configuration']
    waves_nm = [float(w) for w in exchange['wavelengths_nm']]
    active_fields = [f for f in cfg['fields'] if float(f.get('weight', 1.0)) > 0.0]
    if not active_fields:
        active_fields = list(cfg['fields'])

    solved_by_id = {}
    sampling_used = None
    max_conv_rel_diff = None
    trace_error = None

    try:
        from dataclasses import replace as _dc_replace
        from .interchange import to_ope
        from .io import system_from_dict
        from .models import Rays, rotation_xyz
        from .pupil_aiming import aim_at_stop
        from .sequential_trace import trace_sequential_system

        ex_trace = copy.deepcopy(exchange)
        for ti in target_indices:
            ex_trace['rows'][ti]['aperture']['shape'] = 'unbounded'

        finite_obj = rows[0]['thickness_mm'] is not None
        ap_type = cfg['aperture_type']
        ap_val = float(cfg['aperture_value'])
        stop_id = cfg['stop_id']
        stop_row = next((r for r in rows[1:] if r['id'] == stop_id), rows[1])
        stop_sd = float(stop_row.get('semi_diameter_mm', 0.0) or 0.0)
        if stop_sd <= 1e-12:
            stop_sd = ap_val * 0.5 if ap_val > 0.0 else 1.0

        # Compute safe launch plane clearance ahead of S1 for infinite-object systems
        s1_row = rows[1]
        s1_rad = abs(float(s1_row.get('radius_mm', 0.0) or 0.0))
        r_ref = ap_val * 0.5 if ap_type == 'EntrancePupilDiameter' else stop_sd
        if s1_rad > 1e-12 and r_ref > 0.0:
            sag_est = (r_ref * r_ref / s1_rad) if s1_rad > r_ref else r_ref
            launch_z = -max(1.0, min(50.0, sag_est + 1.0))
        else:
            launch_z = -1.0

        # Pre-compile per-wavelength sequential systems and chief/pupil launch geometry once
        wave_setups = []
        for w_idx, w_nm in enumerate(waves_nm):
            doc = to_ope(ex_trace, w_nm, launch_z_mm=None if finite_obj else launch_z)
            sys_w = system_from_dict(doc)
            virt_w = set(doc.get('virtual_surfaces', ()))
            s1 = sys_w.surfaces[0]
            r0 = rotation_xyz(rows[0].get('rotation_deg') or [0.0, 0.0, 0.0])
            p0 = np.asarray(rows[0].get('position_mm') or [0.0, 0.0, 0.0], dtype=float)
            rot_map = {s.id: rotation_xyz(s.rotation_deg) for s in sys_w.surfaces}
            orig_map = {s.id: np.asarray(s.origin_mm, dtype=float) for s in sys_w.surfaces}
            stop_idx = next((idx for idx, s in enumerate(sys_w.surfaces) if s.id == stop_id), 0)

            r_ep = ap_val * 0.5
            if not finite_obj and ap_type == 'FloatByStopSize':
                r_ep = stop_sd
                # If curved/refractive surfaces precede STOP, refine entrance pupil radius to hit stop_sd
                prefix_has_power = any(
                    abs(float(s.radius_mm)) > 1e-12 or any(abs(c) > 0.0 for c in s.asphere)
                    for s in sys_w.surfaces[:stop_idx]
                )
                if stop_idx > 0 and prefix_has_power and stop_sd > 1e-12:
                    prefix_sys = _dc_replace(sys_w, surfaces=sys_w.surfaces[:stop_idx + 1])
                    pref_virt = virt_w.intersection(s.id for s in prefix_sys.surfaces)
                    plane_0 = orig_map[s1.id] + r0[:, 2] * launch_z
                    d_axis = np.array([0.0, 0.0, 1.0])
                    c0 = aim_at_stop(sys_w, stop_id, r0, d_axis, plane_0, virt_w)
                    r_try = stop_sd
                    for _ in range(3):
                        p_m = plane_0 + c0 + r_try * r0[:, 1]
                        res_m = trace_sequential_system(
                            prefix_sys, Rays([p_m], [r0 @ d_axis]),
                            virtual_ids=pref_virt, history=True, check_apertures=False, strict=False,
                        )
                        if not bool(res_m.valid[0]):
                            break
                        loc_st = (np.asarray(res_m.history[-1]['position_mm'][0], float) - orig_map[stop_id]) @ rot_map[stop_id]
                        r_hit = float(math.hypot(loc_st[0], loc_st[1]))
                        if r_hit <= 1e-12:
                            break
                        r_try = r_try * (stop_sd / r_hit)
                    if r_try > 1e-12 and math.isfinite(r_try):
                        r_ep = r_try

            field_launches = []
            if not finite_obj:
                if cfg['field_type'] != 'Angle':
                    raise ValueError(f"Unsupported field_type {cfg['field_type']!r} for infinite-object envelope trace")
                plane = orig_map[s1.id] + r0[:, 2] * launch_z
                for f in active_fields:
                    fx, fy = float(f['x']), float(f['y'])
                    d_loc = np.array([math.tan(math.radians(fx)), math.tan(math.radians(fy)), 1.0], dtype=float)
                    d_loc /= float(np.linalg.norm(d_loc))
                    chief_shift = aim_at_stop(sys_w, stop_id, r0, d_loc, plane, virt_w)
                    field_launches.append(('inf', plane + chief_shift, r0 @ d_loc, r0, r_ep))
            else:
                if cfg['field_type'] != 'ObjectHeight':
                    raise ValueError(f"Unsupported field_type {cfg['field_type']!r} for finite-object envelope trace")
                n0 = float(rows[0]['indices_after'][w_idx])
                for f in active_fields:
                    fx, fy = float(f['x']), float(f['y'])
                    p_obj = p0 + r0 @ np.array([fx, fy, 0.0], dtype=float)
                    if ap_type == 'ObjectSpaceNA':
                        sin_max = min(0.9999, ap_val / max(n0, 1e-12))
                        field_launches.append(('na', p_obj, None, r0, sin_max))
                    else:
                        tgt_id = stop_id if ap_type == 'FloatByStopSize' else s1.id
                        r_tgt = stop_sd if ap_type == 'FloatByStopSize' else (ap_val * 0.5)
                        field_launches.append(('aim_disk', p_obj, orig_map[tgt_id], rot_map[tgt_id], r_tgt))
            wave_setups.append((sys_w, virt_w, orig_map, rot_map, field_launches))

        def _eval_level(n_grid, n_rim):
            pts_norm = _envelope_pupil_samples(n_grid, n_rim)
            max_r = {sid: 0.0 for sid in target_ids}
            for sys_w, virt_w, orig_map, rot_map, field_launches in wave_setups:
                for kind_l, base_p, aux, frame_l, scale_l in field_launches:
                    if kind_l == 'inf':
                        pos = (
                            base_p[None, :]
                            + (pts_norm[:, 0:1] * scale_l) * frame_l[:, 0][None, :]
                            + (pts_norm[:, 1:2] * scale_l) * frame_l[:, 1][None, :]
                        )
                        dirs = np.broadcast_to(aux[None, :], pos.shape).copy()
                    elif kind_l == 'na':
                        lx = pts_norm[:, 0] * scale_l
                        ly = pts_norm[:, 1] * scale_l
                        lz = np.sqrt(np.maximum(1.0 - lx * lx - ly * ly, 1e-12))
                        dirs = np.column_stack([lx, ly, lz]) @ frame_l.T
                        pos = np.broadcast_to(base_p[None, :], dirs.shape).copy()
                    else:
                        tgt_pts = (
                            aux[None, :]
                            + (pts_norm[:, 0:1] * scale_l) * frame_l[:, 0][None, :]
                            + (pts_norm[:, 1:2] * scale_l) * frame_l[:, 1][None, :]
                        )
                        vec = tgt_pts - base_p[None, :]
                        nrm = np.linalg.norm(vec, axis=1, keepdims=True)
                        dirs = vec / np.maximum(nrm, 1e-30)
                        pos = np.broadcast_to(base_p[None, :], dirs.shape).copy()
                    res = trace_sequential_system(
                        sys_w, Rays(pos, dirs),
                        virtual_ids=virt_w, history=True, check_apertures=True, strict=False,
                    )
                    for s, rec in zip(sys_w.surfaces, res.history):
                        if s.id not in target_ids:
                            continue
                        valid = np.asarray(rec['valid'], dtype=bool)
                        if not np.any(valid):
                            continue
                        loc = (np.asarray(rec['position_mm'], float)[valid] - orig_map[s.id][None, :]) @ rot_map[s.id]
                        rad = float(np.max(np.hypot(loc[:, 0], loc[:, 1])))
                        if rad > max_r[s.id]:
                            max_r[s.id] = rad
            return max_r

        # Adaptive convergence check: coarse (9x9+32rim) -> fine (17x17+64rim), refine to (33x33+128rim) if > rel_tol
        r_coarse = _eval_level(9, 32)
        r_fine = _eval_level(17, 64)
        sampling_used = '17x17+64rim'
        rel_diffs = [
            abs(r_fine[sid] - r_coarse[sid]) / max(r_fine[sid], 1e-9)
            for sid in target_ids if r_fine[sid] > 1e-9
        ]
        max_conv_rel_diff = max(rel_diffs) if rel_diffs else 0.0
        if max_conv_rel_diff > rel_tol:
            r_prev = r_fine
            r_fine = _eval_level(33, 128)
            sampling_used = '33x33+128rim'
            rel_diffs = [
                abs(r_fine[sid] - r_prev[sid]) / max(r_fine[sid], 1e-9)
                for sid in target_ids if r_fine[sid] > 1e-9
            ]
            max_conv_rel_diff = max(rel_diffs) if rel_diffs else 0.0
        solved_by_id = r_fine
    except Exception as exc:
        trace_error = str(exc)

    # Apply solved envelope radii (or explicit heuristic fallback with diagnostic warning if tracing failed)
    healed_surfaces = []
    warnings_out = []
    any_fallback = False
    ap_val_fallback = float(cfg.get('aperture_value', 0.0) or 0.0) * 0.5
    last_good_sd = ap_val_fallback if ap_val_fallback > 1e-9 else 0.0

    for i in range(1, len(rows)):
        r = rows[i]
        cur_sd = float(r.get('semi_diameter_mm', 0.0) or 0.0)
        if i not in target_indices:
            if cur_sd > 1e-9:
                last_good_sd = cur_sd
            continue
        sid = r['id']
        env_sd = float(solved_by_id.get(sid, 0.0) or 0.0)
        if env_sd > 1e-9 and math.isfinite(env_sd):
            method = 'sequential_envelope'
            new_sd = env_sd
        else:
            any_fallback = True
            # Search nearest positive semi-diameter (upstream first, then downstream)
            fb_sd = last_good_sd
            if fb_sd <= 1e-9:
                fb_sd = next(
                    (float(rows[j].get('semi_diameter_mm', 0.0) or 0.0)
                     for j in range(i + 1, len(rows))
                     if float(rows[j].get('semi_diameter_mm', 0.0) or 0.0) > 1e-9),
                    0.0,
                )
            if fb_sd > 1e-9:
                new_sd = fb_sd * 1.08
                method = 'heuristic_fallback'
            else:
                new_sd = 0.5
                method = 'placeholder_1mm'
            msg = (
                f"Surface '{sid}' (native S{r.get('native_surface', i)}) had DIAM=0 and ray-envelope tracing "
                f"produced no valid footprint ({trace_error or 'rays clipped upstream'}); "
                f"used {method} diameter {2.0 * new_sd:.4f} mm."
            )
            warnings_out.append(msg)

        r['semi_diameter_mm'] = _fmt(new_sd)
        r['aperture']['width_mm'] = _fmt(2.0 * new_sd)
        r['aperture']['height_mm'] = _fmt(2.0 * new_sd)
        if r.get('native_aperture_type') == 'FloatingAperture':
            r['aperture']['shape'] = 'circle'
        last_good_sd = new_sd
        healed_surfaces.append(dict(
            id=sid,
            native_surface=r.get('native_surface'),
            source_diam_mm=0.0,
            solved_semi_diameter_mm=round(new_sd, 9),
            solved_diameter_mm=round(2.0 * new_sd, 9),
            method=method,
            reason='missing_source_diam_zero',
        ))

    healing_report = dict(
        status='partial_fallback' if any_fallback else 'healed',
        count=len(healed_surfaces),
        method='heuristic_fallback' if (any_fallback and all(s['method'] != 'sequential_envelope' for s in healed_surfaces)) else ('mixed' if any_fallback else 'sequential_envelope'),
        sampling=sampling_used,
        max_convergence_rel_diff=round(float(max_conv_rel_diff), 9) if max_conv_rel_diff is not None else None,
        surfaces=healed_surfaces,
        warnings=warnings_out,
    )
    exchange.setdefault('metadata', {})['aperture_healing'] = healing_report
    return healing_report


def _diagnose_return_glass_intersections(ex_c, config_idx):
    """Trace a real 3D chief + cardinal marginal ray bundle along the sequential return leg and
    check whether returning rays intersect any upstream refractive glass surface within its actual
    finite aperture or registered semi-diameter without that surface appearing on the return leg.

    Returns a neutral diagnostic dict (`code='sequential_missing_return_glass_pass'`, `severity='info'`)
    when actual traced return rays hit an omitted upstream glass interface, or `None` when the
    returning bundle physically clears all upstream glass interfaces (e.g., tilted off-axis mirror).
    """
    from .interchange import vertices
    from .models import rotation_xyz

    rows_c = ex_c.get('rows') or []
    mir_indices = [i for i, r in enumerate(rows_c) if r.get('role') == 'mirror']
    if not mir_indices or len(rows_c) < 3:
        return None
    mir_idx = mir_indices[-1]

    # Build 3D pose (origin, rotation matrix) for every active sequential row
    has_3d = any(r.get('position_mm') is not None for r in rows_c[1:])
    zz = None if has_3d else vertices(ex_c)
    poses = []
    for i, r in enumerate(rows_c):
        if r.get('position_mm') is not None:
            p_i = np.asarray(r['position_mm'], dtype=np.float64)
        else:
            p_i = np.array([0.0, 0.0, float(zz[i]) if zz is not None else 0.0], dtype=np.float64)
        R_i = rotation_xyz(r.get('rotation_deg', [0.0, 0.0, 0.0])) if r.get('rotation_deg') is not None else np.eye(3, dtype=np.float64)
        poses.append((p_i, R_i))

    # Collect refractive interfaces already present on the return leg (mir_idx+1 .. -2)
    after_refract_poses = [
        poses[i] for i in range(mir_idx + 1, len(rows_c) - 1)
        if rows_c[i].get('role') == 'refract'
    ]

    # Candidate upstream refractive glass surfaces not already traversed on the return leg
    candidates = []
    for idx_b in range(1, mir_idx):
        rb = rows_c[idx_b]
        if rb.get('role') != 'refract':
            continue
        n_prev = float(rows_c[idx_b - 1]['indices_after'][0])
        n_cur = float(rb['indices_after'][0])
        if max(n_prev, n_cur) <= 1.01:
            continue
        pb, Rb = poses[idx_b]
        nb = Rb[:, 2]
        already_traversed = False
        for pa, Ra in after_refract_poses:
            if float(np.linalg.norm(pb - pa)) < 1e-3:
                cos_ang = float(np.clip(abs(float(np.dot(nb, Ra[:, 2]))), 0.0, 1.0))
                if math.degrees(math.acos(cos_ang)) < 0.005:
                    already_traversed = True
                    break
        if not already_traversed:
            candidates.append(idx_b)
    if not candidates:
        return None

    def _intersect_row(p, k, row_idx):
        p_s, R_s = poses[row_idx]
        row = rows_c[row_idx]
        pl = R_s.T @ (p - p_s)
        kl = R_s.T @ k
        if abs(float(kl[2])) < 1e-12:
            return None
        t = -float(pl[2]) / float(kl[2])
        rad = float(row.get('radius_mm', 0.0) or 0.0)
        conic = float(row.get('conic', 0.0) or 0.0)
        even_terms = [
            (int(c['power']), float(c['value']))
            for c in (row.get('even_coefficients') or ())
            if abs(float(c['value'])) > 0.0
        ]
        if abs(rad) > 1e-12 or even_terms:
            curv = 0.0 if abs(rad) <= 1e-12 else 1.0 / rad
            dsag_dr2 = 0.0
            for _ in range(10):
                u = float(pl[0] + t * kl[0])
                v = float(pl[1] + t * kl[1])
                z = float(pl[2] + t * kl[2])
                r2 = u * u + v * v
                arg = 1.0 - (1.0 + conic) * curv * curv * r2
                if arg <= 1e-12:
                    return None
                sq = math.sqrt(arg)
                sag = (curv * r2) / (1.0 + sq)
                dsag_dr2 = curv / (2.0 * sq)
                for pwr, coeff in even_terms:
                    m = pwr // 2
                    sag += coeff * (r2 ** m)
                    if m >= 1:
                        dsag_dr2 += coeff * m * (r2 ** (m - 1))
                f_val = z - sag
                df_dt = float(kl[2]) - dsag_dr2 * 2.0 * (u * float(kl[0]) + v * float(kl[1]))
                if abs(df_dt) < 1e-15:
                    break
                dt = f_val / df_dt
                t -= dt
                if abs(dt) < 1e-12:
                    break
            u = float(pl[0] + t * kl[0])
            v = float(pl[1] + t * kl[1])
            n_loc = np.array([-2.0 * u * dsag_dr2, -2.0 * v * dsag_dr2, 1.0], dtype=np.float64)
            n_loc /= max(float(np.linalg.norm(n_loc)), 1e-30)
            n_world = R_s @ n_loc
        else:
            u = float(pl[0] + t * kl[0])
            v = float(pl[1] + t * kl[1])
            n_world = R_s[:, 2]
        return t, p + t * k, (u, v), n_world

    def _row_ap_radius_and_test(u, v, row):
        ap = row.get('aperture') or {}
        sh = ap.get('shape', 'unbounded')
        w = float(ap.get('width_mm', 0.0) or 0.0)
        h = float(ap.get('height_mm', 0.0) or 0.0)
        inner = float(ap.get('inner_mm', 0.0) or 0.0)
        sd = float(row.get('semi_diameter_mm', 0.0) or 0.0)
        r = math.hypot(u, v)
        if sh == 'circle':
            rad_ap = 0.5 * w
            return (r <= rad_ap + 1e-6), rad_ap
        if sh == 'annular':
            rad_ap = 0.5 * w
            return (0.5 * inner - 1e-6 <= r <= rad_ap + 1e-6), rad_ap
        if sh == 'rectangle':
            hx, hy = 0.5 * w, 0.5 * h
            return (abs(u) <= hx + 1e-6 and abs(v) <= hy + 1e-6), math.hypot(hx, hy)
        if sh == 'ellipse':
            hx, hy = max(0.5 * w, 1e-12), max(0.5 * h, 1e-12)
            return ((u / hx) ** 2 + (v / hy) ** 2 <= 1.0 + 1e-6), max(hx, hy)
        if sd > 1e-9:
            return (r <= sd + 1e-6), sd
        return False, 0.0

    # Construct primary-field 5-ray probe bundle (chief + 4 cardinal marginal rays)
    cfg = ex_c.get('configuration') or {}
    fields = cfg.get('fields') or [dict(x='0', y='0', weight='1')]
    fx = float(fields[0].get('x', 0.0) or 0.0)
    fy = float(fields[0].get('y', 0.0) or 0.0)
    ap_type = str(cfg.get('aperture_type', 'EntrancePupilDiameter'))
    ap_val = float(cfg.get('aperture_value', 0.0) or 0.0)
    p0, R0 = poses[0]
    p1, R1 = poses[1]
    u1, v1 = R1[:, 0], R1[:, 1]
    s1_ap = rows_c[1].get('aperture') or {}
    s1_sd = float(rows_c[1].get('semi_diameter_mm', 0.0) or 0.0)
    s1_lim = 0.5 * min(float(s1_ap.get('width_mm', 0.0) or 0.0), float(s1_ap.get('height_mm', 0.0) or 0.0)) if s1_ap.get('shape') != 'unbounded' else s1_sd
    finite_obj = rows_c[0].get('thickness_mm') is not None

    if ap_type == 'EntrancePupilDiameter' and ap_val > 0.0:
        r_probe = 0.5 * ap_val
    elif ap_type == 'ObjectSpaceNA' and finite_obj and ap_val > 0.0:
        na_c = min(0.99, ap_val)
        dz01 = abs(float(np.dot(p1 - p0, R1[:, 2])))
        r_probe = dz01 * na_c / math.sqrt(max(1e-12, 1.0 - na_c * na_c))
    elif ap_type == 'FloatByStopSize':
        stop_id = cfg.get('stop_id')
        stop_row = next((r for r in rows_c[1:] if r.get('id') == stop_id), rows_c[1])
        st_ap = stop_row.get('aperture') or {}
        st_sd = float(stop_row.get('semi_diameter_mm', 0.0) or 0.0)
        r_probe = 0.5 * min(float(st_ap.get('width_mm', 0.0) or 0.0), float(st_ap.get('height_mm', 0.0) or 0.0)) if st_ap.get('shape') != 'unbounded' else st_sd
    else:
        r_probe = s1_sd
    if s1_lim > 1e-6 and r_probe > s1_lim:
        r_probe = 0.95 * s1_lim

    offsets = [(0.0, 0.0)]
    if r_probe > 1e-6:
        offsets.extend([(r_probe, 0.0), (-r_probe, 0.0), (0.0, r_probe), (0.0, -r_probe)])

    rays = []
    for du, dv in offsets:
        if finite_obj:
            p_obj = p0 + R0 @ np.array([fx, fy, 0.0], dtype=np.float64)
            p_tgt = p1 + du * u1 + dv * v1
            d_vec = p_tgt - p_obj
            d_len = float(np.linalg.norm(d_vec))
            if d_len <= 1e-12:
                continue
            rays.append((p_obj, d_vec / d_len))
        else:
            tx = math.tan(math.radians(fx))
            ty = math.tan(math.radians(fy))
            d_loc = np.array([tx, ty, 1.0], dtype=np.float64)
            d_loc /= float(np.linalg.norm(d_loc))
            k0 = R1 @ d_loc
            p_start = p1 + du * u1 + dv * v1 - 1e-3 * k0
            rays.append((p_start, k0))

    # Forward-trace each probe ray through rows_c[1..mir_idx]
    at_mirror = []
    for p_cur, k_cur in rays:
        ok = True
        for j in range(1, mir_idx + 1):
            hit = _intersect_row(p_cur, k_cur, j)
            if hit is None:
                ok = False
                break
            _, p_cur, _, n_w = hit
            rj = rows_c[j]
            role_j = rj.get('role')
            if role_j == 'mirror':
                k_cur = _reflect_vec(k_cur, n_w)
            elif role_j == 'refract':
                nb = float(rows_c[j - 1]['indices_after'][0])
                na = float(rj['indices_after'][0])
                if abs(nb - na) > 1e-13:
                    k_cur = _snell_vec(k_cur, n_w, nb, na)
        if ok:
            at_mirror.append((p_cur, k_cur))
    if not at_mirror:
        return None

    # Step along the sequential return leg (mir_idx -> ... -> image) and test upstream glass intersections
    cand_hits = {idx_b: [] for idx_b in candidates}
    total_traced = len(at_mirror)
    for p_cur, k_cur in at_mirror:
        for step in range(mir_idx, len(rows_c) - 1):
            next_idx = step + 1
            hit_next = _intersect_row(p_cur, k_cur, next_idx)
            if hit_next is None:
                break
            t_seg, p_next, _, n_next = hit_next
            if t_seg > 1e-3:
                for idx_b in candidates:
                    hit_b = _intersect_row(p_cur, k_cur, idx_b)
                    if hit_b is None:
                        continue
                    t_b, _, (u_b, v_b), _ = hit_b
                    if 1e-3 < t_b < (t_seg - 1e-3):
                        inside, ap_r = _row_ap_radius_and_test(u_b, v_b, rows_c[idx_b])
                        if inside:
                            cand_hits[idx_b].append((math.hypot(u_b, v_b), ap_r))
            p_cur = p_next
            if next_idx < len(rows_c) - 1:
                rn = rows_c[next_idx]
                role_n = rn.get('role')
                if role_n == 'mirror':
                    k_cur = _reflect_vec(k_cur, n_next)
                elif role_n == 'refract':
                    nb = float(rows_c[next_idx - 1]['indices_after'][0])
                    na = float(rn['indices_after'][0])
                    if abs(nb - na) > 1e-13:
                        k_cur = _snell_vec(k_cur, n_next, nb, na)

    skipped = []
    hit_details = []
    for idx_b in candidates:
        radii = cand_hits[idx_b]
        if radii:
            rb = rows_c[idx_b]
            skipped.append(rb['id'])
            hit_details.append(dict(
                id=rb['id'],
                hit_rays=len(radii),
                total_rays=total_traced,
                min_radius_mm=round(min(r for r, _ in radii), 6),
                max_radius_mm=round(max(r for r, _ in radii), 6),
                aperture_radius_mm=round(radii[0][1], 6),
                aperture_type=rb.get('native_aperture_type', 'None'),
            ))
    if not skipped:
        return None
    mir_id = rows_c[mir_idx]['id']
    img_id = rows_c[-1]['id']
    return dict(
        code='sequential_missing_return_glass_pass',
        severity='info',
        config=int(config_idx),
        surface_id=mir_id,
        skipped_interfaces=skipped,
        hit_details=hit_details,
        message=(
            f"Config {config_idx}: traced return ray bundle from '{mir_id}' to '{img_id}' geometrically "
            f"intersects upstream glass interface(s) {skipped} within their registered aperture/semi-diameter "
            f"without listing them on the sequential return leg. If '{img_id}' is a mathematical reference plane "
            f"or return light is picked off upstream, the sequential prescription does not require extra return "
            f"surfaces; in a merged non-sequential model, rays physically interact with any element they intersect."
        ),
    )
