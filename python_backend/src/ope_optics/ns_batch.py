"""Vectorized Struct-of-Arrays (SoA) Wavefront-Batch Non-Sequential Ray Tracer.

Replaces Python per-ray dict loops with C-speed NumPy array wavefront queues:
- Generates up to 10^6+ source rays directly in SoA arrays (grid / hexapolar, Halton divergence)
- Vectorized (N_active, M_objects) bounding-sphere culling per bounce
- Vectorized intersections for planes, curved mirrors, lenses/plates (conic, asphere, cylinder,
  wedge, Zernike freeform, bicubic GridSag), 5-face prisms, stops, blocks, gratings, thin lenses & MLAs
- Integrated 3D uniaxial birefringent crystal o/e splitting + walk-off and Sharma RK4 GRIN solids
- Vectorized detector pixel binning (`np.bincount`), route cataloging, and stratified display capture
"""
import math
import numpy as np

from . import coherent
from .coated_interface import coated_response, coating_spec
from .anisotropic_grin import (
    birefringent_indices,
    eval_grin_n_and_grad,
    grin_base_index,
    propagate_grin_rk4,
    refract_birefringent_batch,
    refract_from_birefringent_to_isotropic,
)
from .arrays import Arrays
from .dispersion import refractive_index as disp_index
from .interactions import fresnel, grating_batch, reflect, snell
from .models import rotation_xyz
from .scene import EPS, compile_scene, frame
from .surface_ops import conic_candidates, sag_gradient
from .surface_primitives import eval_surface_sag_grad, has_freeform_terms, intersect_general_surface

NP_OPS = Arrays('numpy')


def _radical_inverse_vec(indices: np.ndarray, base: int) -> np.ndarray:
    """Vectorized Van der Corput radical inverse matching `nonsequential.radical(i, base)`."""
    n = indices.astype(np.int64).copy()
    out = np.zeros(len(n), dtype=np.float64)
    inv_b = 1.0 / float(base)
    factor = inv_b
    while np.any(n > 0):
        rem = n % base
        out += factor * rem
        n //= base
        factor *= inv_b
    return out


def source_rays_soa(compiled_model, *, max_rays: int = None):
    """Generate initial ray wavefront in Struct-of-Arrays format matching `nonsequential.source_rays`."""
    source = compiled_model['scene']['source']
    from .illumination import fields as parse_fields, spectral_samples

    has_multi = any(k in source for k in ('fields', 'wavelengths_nm')) or source.get('sampling') == 'hexapolar'
    field_list = parse_fields(source) if has_multi else [dict(id='field_0', offset_mm=[0., 0., 0.], tilt_deg=[0., 0.], weight=1.)]
    total_fw = sum(float(f['weight']) for f in field_list)
    spectrum = spectral_samples(source)
    base_rot = rotation_xyz(source['rotation'])

    if source.get('sampling') == 'hexapolar':
        from .workflow import hex_directions
        hex_dirs = hex_directions(source.get('rings', 6), source.get('cone_half_angle_rad', 0.06))
        n_spatial = len(hex_dirs)
        pupil_center_spatial = np.zeros(n_spatial, dtype=bool)
        pupil_center_spatial[0] = True
    else:
        nx, ny = int(source['samples_x']), int(source['samples_y'])

        def coord_1d(n):
            if n == 1:
                return np.array([0.0], dtype=np.float64)
            idx = np.arange(n, dtype=np.float64)
            if source['shape'] != 'rectangle' and (n % 2 == 0):
                return 2.0 * (idx + 0.5) / n - 1.0
            return 2.0 * idx / (n - 1) - 1.0

        xs = coord_1d(nx)
        ys = coord_1d(ny)
        xx, yy = np.meshgrid(xs, ys)
        xf = xx.ravel()
        yf = yy.ravel()
        grid_serial = np.arange(1, nx * ny + 1, dtype=np.int64)
        if source['shape'] != 'rectangle':
            keep = (xf * xf + yf * yf) <= 1.0 + 1e-10
            xf = xf[keep]
            yf = yf[keep]
            grid_serial = grid_serial[keep]
        if len(xf) == 0:
            raise ValueError('Source has no finite spatial samples')
        n_spatial = len(xf)
        pupil_center_spatial = (np.abs(xf) < 1e-15) & (np.abs(yf) < 1e-15)

        if source['kind'] == 'point':
            ax = xf * (source['divergence_x_mrad'] * 0.0005)
            ay = yf * (source['divergence_y_mrad'] * 0.0005)
            local_pts = np.zeros((n_spatial, 3), dtype=np.float64)
        else:
            ax = (_radical_inverse_vec(grid_serial, 2) - 0.5) * (source['divergence_x_mrad'] * 0.001)
            ay = (_radical_inverse_vec(grid_serial, 3) - 0.5) * (source['divergence_y_mrad'] * 0.001)
            local_pts = np.column_stack([xf * (source['width_mm'] * 0.5), yf * (source['height_mm'] * 0.5), np.zeros(n_spatial)])
        local_dirs = np.column_stack([np.tan(ax), np.tan(ay), np.ones(n_spatial)])
        local_dirs /= np.linalg.norm(local_dirs, axis=1, keepdims=True)

    P_parts, K_parts, W_parts, lam_parts, fidx_parts, pcenter_parts, sp_parts = [], [], [], [], [], [], []
    field_ids = [f['id'] for f in field_list]

    for fi, f_row in enumerate(field_list):
        fw_norm = float(f_row['weight']) / total_fw
        if fw_norm <= 0.0:
            continue
        f_pos = np.asarray(source['position'], dtype=np.float64) + np.asarray(f_row['offset_mm'], dtype=np.float64)
        tilt_rot = rotation_xyz([*f_row['tilt_deg'], f_row.get('roll_deg', 0.0)])
        shifts = {float(e['wavelength_nm']): np.asarray(e['offset_mm'], dtype=np.float64) for e in f_row.get('wavelength_offsets', [])}

        if source.get('sampling') == 'hexapolar':
            dirs_world = hex_dirs @ (base_rot @ tilt_rot).T
            pts_base = np.broadcast_to(f_pos, (n_spatial, 3)).copy()
        else:
            pts_base = local_pts @ base_rot.T + f_pos
            dirs_world = local_dirs @ base_rot.T
            if any(f_row['tilt_deg']) or f_row.get('roll_deg', 0.0):
                rot_op = base_rot @ tilt_rot @ base_rot.T
                dirs_world = dirs_world @ rot_op.T
                dirs_world /= np.linalg.norm(dirs_world, axis=1, keepdims=True)

        for lam, w_spec in spectrum:
            ray_w = (float(w_spec) / n_spatial) * fw_norm
            if ray_w <= 0.0:
                continue
            pts_w = pts_base.copy()
            for w_key, delta_xyz in shifts.items():
                if abs(w_key - lam) < 1e-9:
                    pts_w = pts_w + delta_xyz
                    break
            P_parts.append(pts_w)
            K_parts.append(dirs_world.copy())
            W_parts.append(np.full(n_spatial, ray_w, dtype=np.float64))
            lam_parts.append(np.full(n_spatial, float(lam), dtype=np.float64))
            fidx_parts.append(np.full(n_spatial, fi, dtype=np.int32))
            pcenter_parts.append(pupil_center_spatial.copy())
            sp_parts.append(np.arange(1, n_spatial + 1, dtype=np.int64))

    P = np.concatenate(P_parts, axis=0)
    K = np.concatenate(K_parts, axis=0)
    W = np.concatenate(W_parts, axis=0)
    lam = np.concatenate(lam_parts, axis=0)
    fidx = np.concatenate(fidx_parts, axis=0)
    pcenter = np.concatenate(pcenter_parts, axis=0)
    spatial_id = np.concatenate(sp_parts, axis=0)
    total_released = len(P)
    launched_power = float(np.sum(W))
    source_id = np.arange(1, total_released + 1, dtype=np.int64)

    truncated_power = 0.0
    rejected_count = 0
    if max_rays is not None and total_released > max_rays:
        truncated_power = float(np.sum(W[max_rays:]))
        rejected_count = int(total_released - max_rays)
        P = P[:max_rays]
        K = K[:max_rays]
        W = W[:max_rays]
        lam = lam[:max_rays]
        fidx = fidx[:max_rays]
        pcenter = pcenter[:max_rays]
        spatial_id = spatial_id[:max_rays]
        source_id = source_id[:max_rays]

    return dict(
        P=P, K=K, W=W, W0=W.copy(), lam=lam, field_idx=fidx, field_ids=field_ids,
        pupil_center=pcenter, spatial_id=spatial_id, source_id=source_id,
        total_released=total_released, launched_power=launched_power,
        source_truncated_power=truncated_power, source_rejected_count=rejected_count,
    )


def _hit_plane_batch(P: np.ndarray, K: np.ndarray, st: dict):
    """Vectorized finite-aperture plane intersection."""
    sf = st['f']
    p0 = sf['p']
    n_vec = sf['n']
    u_vec = sf['u']
    v_vec = sf['v']
    den = K @ n_vec
    ok = np.abs(den) >= 1e-14
    safe_den = np.where(ok, den, 1.0)
    t = ((p0 - P) @ n_vec) / safe_den
    ok = ok & (t > EPS)
    hp = P + t[:, None] * K
    rel = hp - p0
    u = rel @ u_vec
    v = rel @ v_vec
    hw = 0.5 * st['w']
    hh = 0.5 * st['h']
    if st.get('circle'):
        inside = (u * u + v * v) <= (hw * hw + EPS)
    else:
        inside = (np.abs(u) <= hw + EPS) & (np.abs(v) <= hh + EPS)
    ok = ok & inside
    normals = np.broadcast_to(n_vec, P.shape).copy()
    return t, hp, normals, u, v, np.zeros(len(P), dtype=bool), ok


def _hit_curved_face_batch(P: np.ndarray, K: np.ndarray, st: dict, diameter: float,
                           clip_frame: dict = None, clip_radius: float = None):
    """Vectorized curved/planar conic/asphere/cylinder/Zernike/GridSag face intersection."""
    sf = st['f']
    sr = sf['r']
    sp = sf['p']
    lo = (P - sp) @ sr
    lk = K @ sr
    R = float(st.get('radius', 0.0))
    conic = float(st.get('conic', 0.0))
    asph = tuple(st.get('asphere', ()))
    prof = st.get('profile', 'sphere')
    z_coeff = st.get('zernike_coeff_mm', ())
    z_rad = float(st.get('zernike_radius_mm', 0.5 * diameter))
    z_idx = st.get('zernike_indexing', 'fringe')
    g_sag = st.get('grid_sag')
    c = 0.0 if R == 0.0 else 1.0 / R

    has_asph = any(asph)
    if R == 0.0 and not has_asph and not has_freeform_terms(st):
        den = lk[:, 2]
        ok = np.abs(den) > 1e-14
        t = -lo[:, 2] / np.where(ok, den, 1.0)
        ok = ok & (t > EPS)
        lp = lo + t[:, None] * lk
        ln = np.zeros_like(lp)
        ln[:, 2] = 1.0
    elif not has_asph and prof in ('sphere', 'conic') and not has_freeform_terms(st):
        # Fast exact implicit conic roots (handles both entering and internal rays!)
        cands, disc = conic_candidates(lo, lk, c, conic, NP_OPS)
        t = np.full(len(P), np.inf, dtype=np.float64)
        for cand in cands:
            pt = lo + cand[:, None] * lk
            zsag, _, _, real = sag_gradient(pt[:, 0], pt[:, 1], c, conic, (), NP_OPS)
            valid_c = (disc >= 0.0) & (cand > EPS) & real & (np.abs(pt[:, 2] - zsag) < 2e-8) & np.isfinite(cand)
            t = np.where(valid_c & (cand < t), cand, t)
        ok = np.isfinite(t)
        t = np.where(ok, t, 0.0)
        lp = lo + t[:, None] * lk
        _, gx, gy, _ = sag_gradient(lp[:, 0], lp[:, 1], c, conic, (), NP_OPS)
        inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
        ln = np.column_stack([-gx * inv, -gy * inv, inv])
    else:
        lp, t, ln, ok = intersect_general_surface(
            lo, lk, c, conic, asph,
            profile=prof,
            zernike_coeff_mm=z_coeff,
            zernike_radius_mm=z_rad,
            zernike_indexing=z_idx,
            grid_sag=g_sag,
            signed=False,
            ops=NP_OPS,
        )
        ok = np.asarray(ok, dtype=bool) & (t > EPS)

    hp = P + t[:, None] * K
    wn = ln @ sr.T
    if clip_frame is not None and clip_radius is not None:
        cl = (hp - clip_frame['p']) @ clip_frame['r']
        rq = cl[:, 0] ** 2 + cl[:, 1] ** 2
        half = float(clip_radius)
        in_ap = rq <= half * half + EPS
        is_edge = np.abs(np.sqrt(np.maximum(0.0, rq)) - half) < EPS
    else:
        half = 0.5 * float(diameter)
        if st.get('circle', True):
            rq = lp[:, 0] ** 2 + lp[:, 1] ** 2
            in_ap = rq <= half * half + EPS
            is_edge = np.abs(np.sqrt(np.maximum(0.0, rq)) - half) < EPS
        else:
            hw, hh = 0.5 * st['w'], 0.5 * st['h']
            in_ap = (np.abs(lp[:, 0]) <= hw + EPS) & (np.abs(lp[:, 1]) <= hh + EPS)
            is_edge = (np.abs(np.abs(lp[:, 0]) - hw) < EPS) | (np.abs(np.abs(lp[:, 1]) - hh) < EPS)
    ok = ok & in_ap
    return t, hp, wn, lp[:, 0], lp[:, 1], is_edge, ok


def _hit_solid_lens_plate_batch(P: np.ndarray, K: np.ndarray, obj):
    """Vectorized 3-stage watertight intersection (front, wedged/unwedged back, barrel cylinder) for lens/plate."""
    v = obj.params
    diam = float(v['diameter_mm'])
    a = 0.5 * diam
    front, back, edge_st = obj.stages[:3]
    wedged = bool(getattr(obj, '_wedged', False))
    search_back = diam / max(0.2, abs(float(back['f']['n'] @ obj.f['n']))) if wedged else diam

    t0, hp0, n0, u0, v0, ed0, ok0 = _hit_curved_face_batch(P, K, front, diam)
    n0 = -n0  # Outward normal on front face points toward -z_local

    t1, hp1, n1, u1, v1, ed1, ok1 = _hit_curved_face_batch(
        P, K, back, search_back,
        clip_frame=(obj.f if wedged else None),
        clip_radius=(a if wedged else None),
    )

    # Cylindrical barrel edge: x_loc^2 + y_loc^2 = a^2 between z_front and z_back
    sr = obj.f['r']
    sp = obj.f['p']
    lo = (P - sp) @ sr
    lk = K @ sr
    A = lk[:, 0] ** 2 + lk[:, 1] ** 2
    B = 2.0 * (lo[:, 0] * lk[:, 0] + lo[:, 1] * lk[:, 1])
    C = lo[:, 0] ** 2 + lo[:, 1] ** 2 - a * a
    disc = B * B - 4.0 * A * C
    has_q = (A > 1e-20) & (disc >= 0.0)
    root = np.sqrt(np.maximum(0.0, disc))
    safe_A = np.where(A > 1e-20, A, 1.0)
    r1 = (-B - root) / (2.0 * safe_A)
    r2 = (-B + root) / (2.0 * safe_A)

    t_face_min = np.minimum(np.where(ok0, t0, np.inf), np.where(ok1, t1, np.inf))
    te = np.full(len(P), np.inf, dtype=np.float64)
    hpe = np.zeros_like(P)
    ne = np.zeros_like(P)
    for tc in (r1, r2):
        cand_ok = has_q & (tc > EPS) & (tc < te) & (tc <= t_face_min + 2.0 * EPS)
        if not np.any(cand_ok):
            continue
        idx = np.flatnonzero(cand_ok)
        uc = lo[idx, 0] + tc[idx] * lk[idx, 0]
        vc = lo[idx, 1] + tc[idx] * lk[idx, 1]
        zc = lo[idx, 2] + tc[idx] * lk[idx, 2]
        cf = 0.0 if front['radius'] == 0 else 1.0 / front['radius']
        zf, _, _, rf = eval_surface_sag_grad(
            uc, vc, cf, front['conic'], front['asphere'],
            profile=front['profile'], zernike_coeff_mm=front.get('zernike_coeff_mm', ()),
            zernike_radius_mm=front.get('zernike_radius_mm', a), zernike_indexing=front.get('zernike_indexing', 'fringe'),
            grid_sag=front.get('grid_sag'), ops=NP_OPS,
        )
        hpc = P[idx] + tc[idx, None] * K[idx]
        if wedged:
            lb = (hpc - back['f']['p']) @ back['f']['r']
            cb = 0.0 if back['radius'] == 0 else 1.0 / back['radius']
            zb_lim, _, _, rb = eval_surface_sag_grad(
                lb[:, 0], lb[:, 1], cb, back['conic'], back['asphere'],
                profile=back['profile'], zernike_coeff_mm=back.get('zernike_coeff_mm', ()),
                zernike_radius_mm=back.get('zernike_radius_mm', a), zernike_indexing=back.get('zernike_indexing', 'fringe'),
                grid_sag=back.get('grid_sag'), ops=NP_OPS,
            )
            z_in = rf & rb & (zc >= zf - EPS) & (lb[:, 2] <= zb_lim + EPS)
        else:
            cb = 0.0 if back['radius'] == 0 else 1.0 / back['radius']
            zb, _, _, rb = eval_surface_sag_grad(
                uc, vc, cb, back['conic'], back['asphere'],
                profile=back['profile'], zernike_coeff_mm=back.get('zernike_coeff_mm', ()),
                zernike_radius_mm=back.get('zernike_radius_mm', a), zernike_indexing=back.get('zernike_indexing', 'fringe'),
                grid_sag=back.get('grid_sag'), ops=NP_OPS,
            )
            z_in = rf & rb & (zc >= zf - EPS) & (zc <= v['thickness_mm'] + zb + EPS)
        good_idx = idx[z_in]
        if len(good_idx):
            te[good_idx] = tc[good_idx]
            hpe[good_idx] = hpc[z_in]
            ln_e = np.column_stack([uc[z_in], vc[z_in], np.zeros(np.sum(z_in))])
            ln_e /= np.maximum(1e-30, np.linalg.norm(ln_e, axis=1, keepdims=True))
            ne[good_idx] = ln_e @ sr.T

    oke = np.isfinite(te)
    # Pick minimum positive distance among (front=0, back=1, edge=2)
    t_cand = np.column_stack([
        np.where(ok0, t0, np.inf),
        np.where(ok1, t1, np.inf),
        np.where(oke, te, np.inf),
    ])
    order = np.argsort(t_cand, axis=1)
    best_slot = order[:, 0]
    second_slot = order[:, 1]
    t_best = t_cand[np.arange(len(P)), best_slot]
    t_second = t_cand[np.arange(len(P)), second_slot]
    ok_any = np.isfinite(t_best)

    hp_all = np.stack([hp0, hp1, hpe], axis=1)
    n_all = np.stack([n0, n1, ne], axis=1)
    u_all = np.column_stack([u0, u1, np.zeros(len(P))])
    v_all = np.column_stack([v0, v1, np.zeros(len(P))])
    ed_all = np.column_stack([ed0, ed1, np.zeros(len(P), dtype=bool)])

    row_i = np.arange(len(P))
    hp_out = hp_all[row_i, best_slot]
    n_out = n_all[row_i, best_slot]
    u_out = u_all[row_i, best_slot]
    v_out = v_all[row_i, best_slot]
    both_fin = ok_any & np.isfinite(t_second)
    dt_pair = np.where(both_fin, np.abs(np.where(both_fin, t_best, 0.0) - np.where(both_fin, t_second, 1.0)), 1.0)
    edge_out = ed_all[row_i, best_slot] | (both_fin & (dt_pair < EPS))
    return t_best, hp_out, n_out, u_out, v_out, best_slot, edge_out, ok_any


def _hit_prism_batch(P: np.ndarray, K: np.ndarray, obj):
    """Vectorized 5-face convex triangular prism intersection."""
    faces = obj._prism  # tuple of (ox, oy, oz, nx, ny, nz, stage, n_vec)
    origins = np.array([[f[0], f[1], f[2]] for f in faces], dtype=np.float64)  # (5, 3)
    normals = np.array([[f[3], f[4], f[5]] for f in faces], dtype=np.float64)  # (5, 3)

    # den: (N, 5), num: (N, 5)
    den = K @ normals.T
    # (origins[None, :, :] - P[:, None, :]) . normals -> sum over last axis
    num = np.sum((origins[None, :, :] - P[:, None, :]) * normals[None, :, :], axis=-1)
    valid_den = np.abs(den) >= 1e-14
    t_mat = num / np.where(valid_den, den, 1.0)
    cand = valid_den & (t_mat > EPS)

    t_best = np.full(len(P), np.inf, dtype=np.float64)
    face_best = np.zeros(len(P), dtype=np.int32)
    edge_best = np.zeros(len(P), dtype=bool)
    hp_best = np.zeros_like(P)

    for fi in range(len(faces)):
        mask = cand[:, fi] & (t_mat[:, fi] < t_best + 2.0 * EPS)
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        tf = t_mat[idx, fi]
        qp = P[idx] + tf[:, None] * K[idx]
        # Check half-spaces (qp - origins[j]) . normals[j] <= 1e-6 for all 5 faces
        dists = np.sum((qp[:, None, :] - origins[None, :, :]) * normals[None, :, :], axis=-1)
        inside = np.all(dists <= 1e-6, axis=1)
        in_idx = idx[inside]
        if not len(in_idx):
            continue
        t_in = tf[inside]
        near_edges = np.sum(np.abs(dists[inside]) < EPS, axis=1) > 1
        tie = np.isfinite(t_best[in_idx]) & (np.abs(t_in - t_best[in_idx]) < EPS)
        better = t_in < t_best[in_idx] - EPS
        edge_best[in_idx] = np.where(tie, True, np.where(better, near_edges, edge_best[in_idx]))
        upd = better | (~np.isfinite(t_best[in_idx]))
        u_idx = in_idx[upd]
        t_best[u_idx] = t_in[upd]
        face_best[u_idx] = fi
        hp_best[u_idx] = qp[inside][upd]

    ok = np.isfinite(t_best)
    n_out = normals[face_best]
    u_out = np.zeros(len(P), dtype=np.float64)
    v_out = np.zeros(len(P), dtype=np.float64)
    if np.any(ok):
        for fi, st_row in enumerate(faces):
            m = ok & (face_best == fi)
            if np.any(m):
                sf = st_row[6]['f']
                rel = hp_best[m] - sf['p']
                u_out[m] = rel @ sf['u']
                v_out[m] = rel @ sf['v']
    return t_best, hp_best, n_out, u_out, v_out, face_best, edge_best, ok


def _hit_curved_grating_batch(P: np.ndarray, K: np.ndarray, o):
    """Vectorized intersection for spherical/conic or quadratic cylinder/astigmatic gratings."""
    p = o.params
    st0 = o.stages[0]
    if abs(float(p.get('radius_mm', 0.0))) > 1e-12:
        diam_g = math.hypot(float(st0['w']), float(st0['h']))
        return _hit_curved_face_batch(P, K, st0, diam_g)
    # Quadratic cylinder / astigmatism perturbation: z = a * (4 u^2 / w^2 + sy * 4 v^2 / h^2)
    sf = st0['f']
    sr = sf['r']
    sp = sf['p']
    a_c = float(p['surface_coefficient_nm']) * 1e-6
    sy = -1.0 if p['surface_mode'] == 'astigmatism' else 0.0
    w = float(st0['w'])
    h = float(st0['h'])
    hw, hh = 0.5 * w, 0.5 * h
    lo = (P - sp) @ sr
    lk = K @ sr
    cx = 4.0 / (w * w)
    cy = 4.0 * sy / (h * h)
    qa = -a_c * (cx * lk[:, 0] ** 2 + cy * lk[:, 1] ** 2)
    qb = lk[:, 2] - 2.0 * a_c * (cx * lo[:, 0] * lk[:, 0] + cy * lo[:, 1] * lk[:, 1])
    qc = lo[:, 2] - a_c * (cx * lo[:, 0] ** 2 + cy * lo[:, 1] ** 2)
    lin = np.abs(qa) < 1e-18
    disc = qb * qb - 4.0 * qa * qc
    has_r = (~lin) & (disc >= 0.0)
    sq = np.sqrt(np.maximum(0.0, disc))
    safe_a = np.where(lin, 1.0, qa)
    safe_b = np.where(np.abs(qb) > 1e-18, qb, 1.0)
    t_lin = np.where(lin & (np.abs(qb) > 1e-18), -qc / safe_b, np.inf)
    t1 = np.where(has_r, (-qb - sq) / (2.0 * safe_a), np.inf)
    t2 = np.where(has_r, (-qb + sq) / (2.0 * safe_a), np.inf)
    t_best = np.full(len(P), np.inf, dtype=np.float64)
    for cand in (t_lin, t1, t2):
        u_c = lo[:, 0] + cand * lk[:, 0]
        v_c = lo[:, 1] + cand * lk[:, 1]
        valid = np.isfinite(cand) & (cand > EPS) & (np.abs(u_c) <= hw + EPS) & (np.abs(v_c) <= hh + EPS)
        t_best = np.where(valid & (cand < t_best), cand, t_best)
    ok = np.isfinite(t_best)
    t_use = np.where(ok, t_best, 0.0)
    lp = lo + t_use[:, None] * lk
    u_o = lp[:, 0]
    v_o = lp[:, 1]
    du = 2.0 * a_c * cx * u_o
    dv = 2.0 * a_c * cy * v_o
    inv = 1.0 / np.sqrt(du * du + dv * dv + 1.0)
    ln = np.column_stack([-du * inv, -dv * inv, inv])
    hp = P + t_use[:, None] * K
    wn = ln @ sr.T
    is_edge = (np.abs(np.abs(u_o) - hw) < EPS) | (np.abs(np.abs(v_o) - hh) < EPS)
    return t_use, hp, wn, u_o, v_o, is_edge, ok


def can_use_soa(model_dict: dict) -> bool:
    """Return True if all enabled elements are supported by the vectorized SoA engine."""
    unsupported = {'diffuser', 'fp', 'ideal_group'}
    if model_dict.get('tracing', {}).get('sequence'):
        return False
    for elem in model_dict.get('elements', []):
        if not elem.get('enabled', True):
            continue
        if elem['type'] in unsupported:
            return False
    return True


def trace_scene_soa(model_dict: dict, *, jones_uv=None, spatial=False, capture_hits=True,
                    display_limit: int = 240, progress=None):
    """Execute full non-sequential wavefront-queue SoA ray tracing on a normalized `OpticalModel`."""
    from .optical_model import physical_scene
    scene_raw = physical_scene(model_dict)
    compiled = compile_scene(scene_raw)
    settings = compiled['scene']['settings']
    objects = compiled['objects']
    n_objs = len(objects)
    max_paths = int(settings['max_paths'])
    max_events = int(settings['max_events'])
    max_dist = float(settings['max_distance_mm'])
    min_rel_w = float(settings['min_relative_weight'])
    fresnel_split = bool(settings.get('fresnel_split', True))
    ambient_n = float(settings['ambient_index'])

    media_defs = model_dict.get('media', {})
    elem_by_id = {e['id']: e for e in model_dict['elements'] if e['enabled']}
    obj_med_def = {}
    for o in objects:
        el = elem_by_id.get(o.id)
        if el and o.solid:
            mid = el['parameters'].get('medium_id')
            obj_med_def[o.id] = media_defs.get(mid, {'model': 'constant', 'index': o.params.get('index', 1.5)})

    src = source_rays_soa(compiled, max_rays=max_paths)
    N0 = len(src['P'])
    branches_used = N0
    spawned_count = 0
    processed_count = 0
    path_limit_rejected = src['source_rejected_count']

    budget = dict(
        launched=src['launched_power'],
        detected=0.0,
        absorbed=0.0,
        escaped=0.0,
        truncated=src['source_truncated_power'],
        untraced_reflection=0.0,
        functional_rejection=0.0,
        error=0.0,
    )
    warnings = []

    def warn(msg):
        if msg not in warnings:
            warnings.append(msg)

    # Check initial containment inside solids
    med_idx = np.full(N0, -1, dtype=np.int32)  # -1 = ambient, 0..n_objs-1 = solid object index
    for oi, o in enumerate(objects):
        if not o.solid:
            continue
        # Fast bounding check before exact contains
        bs = o._bs
        if bs is not None:
            dp = src['P'] - np.array(bs[:3])
            near = np.sum(dp * dp, axis=1) <= bs[4]
        else:
            near = np.ones(N0, dtype=bool)
        for ri in np.flatnonzero(near):
            if o.contains(src['P'][ri]):
                if med_idx[ri] >= 0:
                    raise ValueError('Source inside overlapping/nested solids')
                med_idx[ri] = oi

    launch = coherent.LaunchField(compiled['scene']['source'], jones_uv) if jones_uv is not None else None
    E_init = None
    if launch is not None:
        E_init = np.zeros((N0, 3), dtype=np.complex128)
        for fi, fid in enumerate(src['field_ids']):
            m = src['field_idx'] == fi
            if not np.any(m):
                continue
            k_sub = src['K'][m]
            ax = launch.axes[fid]
            u = ax[None, :, 0] - np.sum(ax[None, :, 0] * k_sub, axis=1, keepdims=True) * k_sub
            un = np.linalg.norm(u, axis=1, keepdims=True)
            u_fb = np.cross(np.broadcast_to(ax[:, 1], k_sub.shape), k_sub)
            u = np.where(un > 1e-12, u, u_fb)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            v = np.cross(k_sub, u)
            E_init[m] = np.sqrt(src['W'][m])[:, None] * (launch.jones[0] * u + launch.jones[1] * v)

    splitters = {o.id: coherent.splitter_coefficients(o.params, o.id) for o in objects if o.type == 'splitter' and coating_spec(o.params) is None} if launch else {}

    # Map stage IDs to integer codes for O(1) route hashing
    stage_list = []
    stage_id_map = {}
    mapping = scene_raw.get('metadata', {}).get('component_surface_ids', {})
    for oi, o in enumerate(objects):
        for si, st in enumerate(o.stages):
            ids_m = mapping.get(o.id)
            if ids_m:
                suf = st['id'].rsplit('_', 1)[-1]
                canon_sid = ids_m[1] if suf == 'back' and len(ids_m) > 1 else ids_m[0]
            else:
                canon_sid = st['id']
            code = len(stage_list)
            stage_list.append((canon_sid, o.id, st))
            stage_id_map[(oi, si)] = code

    route_signatures = [()]  # route_code 0 = empty prefix
    route_sig_to_code = {(): 0}

    def advance_route_codes(prev_codes: np.ndarray, stage_code: int, interaction_label: str) -> np.ndarray:
        uniq = np.unique(prev_codes)
        out_codes = np.empty_like(prev_codes)
        for uc in uniq:
            new_sig = route_signatures[int(uc)] + ((stage_list[stage_code][0], interaction_label),)
            nc = route_sig_to_code.get(new_sig)
            if nc is None:
                nc = len(route_signatures)
                route_signatures.append(new_sig)
                route_sig_to_code[new_sig] = nc
            out_codes[prev_codes == uc] = nc
        return out_codes

    # Prepare detector accumulators (vectorized pixel bincounts + moment accumulators!)
    det_acc = {}
    for oi, o in enumerate(objects):
        if o.type == 'detector':
            px = int(o.params['pixels_x'])
            py = int(o.params['pixels_y'])
            det_acc[o.id] = dict(
                name=o.c['name'], px=px, py=py,
                grid_w=np.zeros(px * py, dtype=np.float64),
                hit_count=0, weight_sum=0.0,
                u_chunks=[], v_chunks=[], w_chunks=[],
            )

    hit_records = []
    routes_detected = {}  # route_code -> [detector_id, count, weight]
    display_buckets = {}  # (term_status, route_code) -> list of representative trajectories
    per_bucket_cap = display_limit if display_limit > 2000 else max(32, min(96, display_limit // 3))
    max_display_buckets = max(256, display_limit * 2)

    # Prepack bounding spheres for fast (N, M) vectorized culling
    bs_centers = np.zeros((n_objs, 3), dtype=np.float64)
    bs_rad = np.zeros(n_objs, dtype=np.float64)
    bs_rad2 = np.zeros(n_objs, dtype=np.float64)
    has_bs = np.zeros(n_objs, dtype=bool)
    for oi, o in enumerate(objects):
        if o._bs is not None:
            bs_centers[oi] = o._bs[:3]
            bs_rad[oi] = o._bs[3]
            bs_rad2[oi] = o._bs[4]
            has_bs[oi] = True

    # Refractive index cache
    n_cache = {}

    def eval_iso_n(oi: int, lam_val: float) -> float:
        if oi < 0:
            return ambient_n
        key = (oi, lam_val)
        v = n_cache.get(key)
        if v is None:
            o = objects[oi]
            mdef = obj_med_def.get(o.id)
            if mdef and mdef.get('model') == 'grin':
                v = grin_base_index(mdef, lam_val)
            elif mdef and mdef.get('model') == 'birefringent':
                v = birefringent_indices(mdef, lam_val)[0]
            else:
                v = float(disp_index(o.params['material'], lam_val, o.params['index']))
            n_cache[key] = v
        return v

    # Active wavefront state
    keep_disp = display_limit > 0
    need_ray_ids = bool(capture_hits or spatial or keep_disp)
    disp_stride = max(1, N0 // max(1, display_limit // 2)) if keep_disp and N0 > display_limit else 1
    track_mask = np.zeros(N0, dtype=bool)
    if keep_disp and N0 > 0:
        track_mask[::disp_stride] = True
    tracked_segs = [[ ] for _ in range(N0)] if keep_disp else None
    tracked_evts = [[ ] for _ in range(N0)] if keep_disp else None

    state = dict(
        P=src['P'], K=src['K'], W=src['W'], W0=src['W0'], lam=src['lam'],
        opl=np.zeros(N0, dtype=np.float64), opl_valid=np.ones(N0, dtype=bool),
        travelled=np.zeros(N0, dtype=np.float64), med=med_idx,
        q_biref=np.zeros((N0, 3), dtype=np.float64), has_q_biref=np.zeros(N0, dtype=bool),
        n_ray_biref=np.zeros(N0, dtype=np.float64),
        route_code=np.zeros(N0, dtype=np.int32),
        field_idx=src['field_idx'], pupil_center=src['pupil_center'],
        source_id=src['source_id'], suffix=(np.full(N0, '', dtype=object) if need_ray_ids else None),
        E=E_init,
        track_id=(np.where(track_mask, np.arange(N0, dtype=np.int64), -1) if keep_disp else None),
        spatial_evts=([[] for _ in range(N0)] if spatial else None),
    )

    def record_finished_display(sub_state, mask_f, term_status):
        if not keep_disp:
            return
        idxs = np.flatnonzero(mask_f & (sub_state['track_id'] >= 0))
        if len(idxs) == 0:
            return
        rcs = sub_state['route_code'][idxs]
        for rc_u in np.unique(rcs):
            rc_int = int(rc_u)
            bkey = (term_status, rc_int)
            bucket = display_buckets.get(bkey)
            if bucket is None:
                if len(display_buckets) >= max_display_buckets:
                    continue
                bucket = []
                display_buckets[bkey] = bucket
            rem = per_bucket_cap - len(bucket)
            if rem <= 0:
                continue
            rc_idxs = idxs[rcs == rc_u]
            if len(rc_idxs) > rem:
                pick = np.linspace(0, len(rc_idxs) - 1, rem).astype(int)
                rc_idxs = rc_idxs[pick]
            for idx in rc_idxs:
                tid = int(sub_state['track_id'][idx])
                bucket.append(dict(
                    id=f"s{int(sub_state['source_id'][idx])}{sub_state['suffix'][idx]}",
                    source_id=int(sub_state['source_id'][idx]),
                    field_id=src['field_ids'][int(sub_state['field_idx'][idx])],
                    wavelength_nm=float(sub_state['lam'][idx]),
                    input_weight=float(sub_state['W0'][idx]),
                    weight=float(sub_state['W'][idx]),
                    position_mm=sub_state['P'][idx].tolist(),
                    direction=sub_state['K'][idx].tolist(),
                    valid=term_status not in ('error', 'no_order'),
                    termination=term_status,
                    opl_mm=(float(sub_state['opl'][idx]) if sub_state['opl_valid'][idx] else None),
                    opl_available=bool(sub_state['opl_valid'][idx]),
                    segments=list(tracked_segs[tid]),
                    events=list(tracked_evts[tid]),
                ))

    def subset_state(st_d, idx_arr):
        out = {}
        for k, val in st_d.items():
            if val is None:
                out[k] = None
            elif isinstance(val, list):
                out[k] = [list(val[i]) for i in idx_arr]
            else:
                out[k] = val[idx_arr].copy()
        return out

    def append_suffix(arr, tag: str):
        if arr is None:
            return None
        return np.array([s + tag for s in arr], dtype=object)

    def clone_tracked(tids):
        if not keep_disp or tids is None:
            return tids
        out_t = np.full(len(tids), -1, dtype=np.int64)
        track_cap = display_limit * 16
        for ii, old_t in enumerate(tids):
            if old_t >= 0 and len(tracked_segs) < track_cap:
                new_t = len(tracked_segs)
                tracked_segs.append(list(tracked_segs[int(old_t)]))
                tracked_evts.append(list(tracked_evts[int(old_t)]))
                out_t[ii] = new_t
        return out_t

    unique_waves = sorted(set(float(x) for x in np.unique(state['lam'])))

    for step in range(max_events):
        N = len(state['P'])
        if N == 0:
            break
        processed_count += N
        if progress:
            progress(dict(phase='trace', completed=step, total=max_events))

        # Relative weight cutoff check
        rel_ok = (state['W'] / np.maximum(1e-300, state['W0'])) >= min_rel_w
        rel_ok = rel_ok & (state['W'] > 0.0)
        if not np.all(rel_ok):
            cut = ~rel_ok
            budget['truncated'] += float(np.sum(state['W'][cut]))
            record_finished_display(state, cut, 'limit')
            state = subset_state(state, np.flatnonzero(rel_ok))
            N = len(state['P'])
            if N == 0:
                break

        P = state['P']
        K = state['K']
        rem_dist = max_dist - state['travelled']

        # --- Special interior step for rays currently inside a GRIN solid ---
        in_grin_mask = np.zeros(N, dtype=bool)
        for oi, o in enumerate(objects):
            if o.solid and obj_med_def.get(o.id, {}).get('model') == 'grin':
                in_grin_mask |= (state['med'] == oi)

        # Find nearest object hit across all N active rays
        best_t = np.full(N, np.inf, dtype=np.float64)
        best_obj = np.full(N, -1, dtype=np.int32)
        best_stage_sub = np.zeros(N, dtype=np.int32)
        best_hp = np.zeros_like(P)
        best_n = np.zeros_like(P)
        best_u = np.zeros(N, dtype=np.float64)
        best_v = np.zeros(N, dtype=np.float64)
        best_edge = np.zeros(N, dtype=bool)
        ambig = np.zeros(N, dtype=bool)

        # Vectorized (N, M) bounding-sphere culling
        if n_objs > 0:
            # dp: (N, M, 3) -> chunked if N is huge to keep peak RAM tiny (< 64 MB)!
            CHUNK = 65536
            cand_masks = [np.zeros(N, dtype=bool) for _ in range(n_objs)]
            for c0 in range(0, N, CHUNK):
                c1 = min(N, c0 + CHUNK)
                Pc = P[c0:c1]
                Kc = K[c0:c1]
                lim_c = rem_dist[c0:c1, None] + 2.0 * EPS
                dp = bs_centers[None, :, :] - Pc[:, None, :]  # (C, M, 3)
                proj = np.sum(dp * Kc[:, None, :], axis=-1)   # (C, M)
                d2_perp = np.sum(dp * dp, axis=-1) - proj * proj
                cull_ok = (~has_bs[None, :]) | ((proj + bs_rad[None, :] > EPS) & (proj - bs_rad[None, :] <= lim_c) & (d2_perp <= bs_rad2[None, :]))
                for oi in range(n_objs):
                    cand_masks[oi][c0:c1] = cull_ok[:, oi]

            for oi, o in enumerate(objects):
                c_idx = np.flatnonzero(cand_masks[oi] & (~in_grin_mask))
                if len(c_idx) == 0:
                    continue
                Ps = P[c_idx]
                Ks = K[c_idx]
                typ = o.type
                if typ in ('lens', 'plate'):
                    to, hpo, no, uo, vo, ssub, edo, oko = _hit_solid_lens_plate_batch(Ps, Ks, o)
                elif typ == 'prism':
                    to, hpo, no, uo, vo, ssub, edo, oko = _hit_prism_batch(Ps, Ks, o)
                elif typ in ('mirror', 'splitter') and (o.params['radius_mm'] or any(o.params.get(f'a{k}', 0) for k in (4, 6, 8, 10, 12, 14, 16)) or has_freeform_terms(o.stages[0])):
                    st0 = o.stages[0]
                    diam_m = o.params['diameter_mm'] if o.params['shape'] == 'circle' else math.hypot(o.params['width_mm'], o.params['height_mm'])
                    to, hpo, no, uo, vo, edo, oko = _hit_curved_face_batch(Ps, Ks, st0, diam_m)
                    ssub = np.zeros(len(Ps), dtype=np.int32)
                elif typ == 'grating' and (o.params.get('surface_mode', 'flat') != 'flat' or abs(float(o.params.get('radius_mm', 0.0))) > 1e-12):
                    to, hpo, no, uo, vo, edo, oko = _hit_curved_grating_batch(Ps, Ks, o)
                    ssub = np.zeros(len(Ps), dtype=np.int32)
                else:
                    to, hpo, no, uo, vo, edo, oko = _hit_plane_batch(Ps, Ks, o.stages[0])
                    ssub = np.zeros(len(Ps), dtype=np.int32)

                hit_local = np.flatnonzero(oko)
                if len(hit_local) == 0:
                    continue
                g_idx = c_idx[hit_local]
                tg = to[hit_local]
                cur_b = best_t[g_idx]
                tie = np.isfinite(cur_b) & (np.abs(tg - cur_b) <= EPS) & (best_obj[g_idx] != oi)
                better = tg < cur_b - EPS
                ambig[g_idx] = np.where(better, False, ambig[g_idx] | tie)
                upd = better
                if np.any(upd):
                    ug = g_idx[upd]
                    uh = hit_local[upd]
                    best_t[ug] = tg[upd]
                    best_obj[ug] = oi
                    best_stage_sub[ug] = ssub[uh]
                    best_hp[ug] = hpo[uh]
                    best_n[ug] = no[uh]
                    best_u[ug] = uo[uh]
                    best_v[ug] = vo[uh]
                    best_edge[ug] = edo[uh]

        # Handle GRIN interior curved-ray RK4 propagation for rays inside a GRIN lens/plate!
        grin_opl_override = np.zeros(N, dtype=np.float64)
        grin_n_exit = np.zeros(N, dtype=np.float64)
        if np.any(in_grin_mask):
            for oi, o in enumerate(objects):
                if not (o.solid and obj_med_def.get(o.id, {}).get('model') == 'grin'):
                    continue
                g_rays = np.flatnonzero(state['med'] == oi)
                if len(g_rays) == 0:
                    continue
                mdef = obj_med_def[o.id]
                gcfg = mdef['grin_profile']
                sr = o.f['r']
                sp = o.f['p']
                front_st, back_st = o.stages[:2]
                wedged = bool(getattr(o, '_wedged', False))
                for w_val in unique_waves:
                    gw = g_rays[np.abs(state['lam'][g_rays] - w_val) < 1e-9]
                    if len(gw) == 0:
                        continue
                    nb = grin_base_index(mdef, w_val)
                    r0_loc = (P[gw] - sp) @ sr
                    k0_loc = K[gw] @ sr
                    # Determine whether rays travel forward toward back_st or backward toward front_st
                    fwd = k0_loc[:, 2] >= 0.0
                    for dir_flag, target_st, st_slot in ((True, back_st, 1), (False, front_st, 0)):
                        sub = gw[fwd == dir_flag]
                        if len(sub) == 0:
                            continue
                        r_sub = (P[sub] - sp) @ sr
                        k_sub = K[sub] @ sr
                        t_approx = float(o.params['thickness_mm'])
                        tsf = target_st['f']
                        R_rel = sr.T @ tsf['r']
                        p_rel = (tsf['p'] - sp) @ sr
                        c_t = 0.0 if target_st['radius'] == 0 else 1.0 / target_st['radius']

                        def exit_res_fn(r_g):
                            # Transform GRIN local coords r_g into target_st local coords
                            lt = (r_g - p_rel) @ R_rel
                            zt, gxt, gyt, real_t = eval_surface_sag_grad(
                                lt[:, 0], lt[:, 1], c_t, target_st['conic'], target_st['asphere'],
                                profile=target_st['profile'], zernike_coeff_mm=target_st.get('zernike_coeff_mm', ()),
                                zernike_radius_mm=target_st.get('zernike_radius_mm', 0.5 * o.params['diameter_mm']),
                                zernike_indexing=target_st.get('zernike_indexing', 'fringe'),
                                grid_sag=target_st.get('grid_sag'), ops=NP_OPS,
                            )
                            f_v = lt[:, 2] - zt
                            grad_lt = np.column_stack([-gxt, -gyt, np.ones_like(gxt)])
                            grad_g = grad_lt @ R_rel.T
                            return f_v, grad_g, real_t

                        rk_out = propagate_grin_rk4(r_sub, k_sub, nb, gcfg, exit_res_fn, t_approx, ops=NP_OPS)
                        ok_rk = np.asarray(rk_out['valid'], dtype=bool)
                        r_end_loc = rk_out['r_exit_grin']
                        in_rad = (r_end_loc[:, 0] ** 2 + r_end_loc[:, 1] ** 2) <= (0.5 * o.params['diameter_mm']) ** 2 + EPS
                        ok_rk = ok_rk & in_rad
                        hp_w = r_end_loc @ sr.T + sp
                        kw_end = rk_out['k_exit_grin'] @ sr.T
                        nw_end = rk_out['normal_exit_grin'] @ sr.T
                        if st_slot == 0:
                            nw_end = -nw_end
                        lt_end = (hp_w - tsf['p']) @ tsf['r']
                        best_t[sub] = np.where(ok_rk, rk_out['arc_mm'], np.inf)
                        best_obj[sub] = np.where(ok_rk, oi, -1)
                        best_stage_sub[sub] = st_slot
                        best_hp[sub] = hp_w
                        best_n[sub] = nw_end
                        best_u[sub] = lt_end[:, 0]
                        best_v[sub] = lt_end[:, 1]
                        state['K'][sub] = np.where(ok_rk[:, None], kw_end, state['K'][sub])
                        grin_opl_override[sub] = rk_out['opl_mm']
                        grin_n_exit[sub] = rk_out['n_exit']
                        if np.any(~ok_rk):
                            # Hit cylindrical barrel wall inside GRIN -> absorb/error
                            bad_g = sub[~ok_rk]
                            best_t[bad_g] = 0.5 * t_approx
                            best_obj[bad_g] = oi
                            best_stage_sub[bad_g] = 2
                            best_hp[bad_g] = P[bad_g] + 0.5 * t_approx * K[bad_g]

        # Current isotropic / birefringent refractive index for free-flight segment
        n1_vec = np.empty(N, dtype=np.float64)
        for oi in np.unique(state['med']):
            m_oi = state['med'] == oi
            if oi < 0:
                n1_vec[m_oi] = ambient_n
            else:
                for w_val in unique_waves:
                    mw = m_oi & (np.abs(state['lam'] - w_val) < 1e-9)
                    if np.any(mw):
                        n1_vec[mw] = eval_iso_n(int(oi), w_val)
        n_opl_rate = np.where(state['has_q_biref'], state['n_ray_biref'], n1_vec)

        # 1) Escaped rays (no hit or best_t > rem_dist)
        escaped = (~np.isfinite(best_t)) | (best_t > rem_dist)
        if np.any(escaped):
            esc_i = np.flatnonzero(escaped)
            d_esc = np.maximum(0.0, rem_dist[esc_i])
            end_p = P[esc_i] + d_esc[:, None] * K[esc_i]
            if keep_disp:
                for jj, ii in enumerate(esc_i):
                    tid = int(state['track_id'][ii])
                    if tid >= 0:
                        tracked_segs[tid].append(dict(a_mm=P[ii].tolist(), b_mm=end_p[jj].tolist(), kind='free'))
            state['P'][esc_i] = end_p
            state['opl'][esc_i] += n_opl_rate[esc_i] * d_esc
            budget['escaped'] += float(np.sum(state['W'][esc_i]))
            record_finished_display(state, escaped, 'escaped')

        # 2) Ambiguous / coincident solid-edge rays
        err_mask = (~escaped) & (ambig | best_edge)
        if np.any(err_mask):
            budget['error'] += float(np.sum(state['W'][err_mask]))
            warn('Coincident surfaces or ambiguous edges stopped affected rays.')
            record_finished_display(state, err_mask, 'error')

        live_idx = np.flatnonzero((~escaped) & (~err_mask))
        if len(live_idx) == 0:
            break

        # Advance all surviving rays to their hit points!
        state = subset_state(state, live_idx)
        t_hit = best_t[live_idx]
        obj_hit = best_obj[live_idx]
        sub_hit = best_stage_sub[live_idx]
        hp_hit = best_hp[live_idx]
        n_hit = best_n[live_idx]
        u_hit = best_u[live_idx]
        v_hit = best_v[live_idx]
        n1_hit = n1_vec[live_idx]
        n_rate_hit = n_opl_rate[live_idx]
        g_opl_hit = grin_opl_override[live_idx]
        g_nexit_hit = grin_n_exit[live_idx]

        P_prev = state['P'].copy()
        K_in_all = state['K'].copy()
        d_opl = np.where(g_opl_hit > 0.0, g_opl_hit, n_rate_hit * t_hit)
        state['P'] = hp_hit
        state['opl'] += d_opl
        state['travelled'] += t_hit
        if state['E'] is not None:
            state['E'] = coherent.propagate(state['E'], d_opl, state['lam'])
        if keep_disp:
            for ii in range(len(state['P'])):
                tid = int(state['track_id'][ii])
                if tid >= 0:
                    tracked_segs[tid].append(dict(a_mm=P_prev[ii].tolist(), b_mm=hp_hit[ii].tolist(), kind='free'))

        # Group surviving rays by hit object for clean vectorized surface physics
        next_chunks = []

        def push_chunk(st_chunk):
            if len(st_chunk['P']) > 0:
                next_chunks.append(st_chunk)

        for oi in np.unique(obj_hit):
            m_indices = np.flatnonzero(obj_hit == oi)
            o = objects[int(oi)]
            typ = o.type
            p = o.params
            sub_s = subset_state(state, m_indices)
            nh = n_hit[m_indices]
            uh = u_hit[m_indices]
            vh = v_hit[m_indices]
            ss = sub_hit[m_indices]
            n1s = np.where(g_nexit_hit[m_indices] > 0.0, g_nexit_hit[m_indices], n1_hit[m_indices])
            kin_s = K_in_all[m_indices]

            # --- Block / Stop ---
            if typ == 'block':
                budget['absorbed'] += float(np.sum(sub_s['W']))
                record_finished_display(sub_s, np.ones(len(m_indices), dtype=bool), 'absorbed')
                continue

            if typ == 'stop':
                sh = p['shape']
                if sh == 'rectangle':
                    open_m = (np.abs(uh) <= 0.5 * p['opening_width_mm'] + EPS) & (np.abs(vh) <= 0.5 * p['opening_height_mm'] + EPS)
                elif sh == 'ellipse':
                    open_m = (2.0 * uh / p['opening_width_mm']) ** 2 + (2.0 * vh / p['opening_height_mm']) ** 2 <= 1.0 + EPS
                else:
                    rr = np.hypot(uh, vh)
                    open_m = (rr <= 0.5 * p['opening_mm'] + EPS) & ((sh != 'annular') | (rr >= 0.5 * p['inner_mm'] - EPS))
                if np.any(~open_m):
                    budget['absorbed'] += float(np.sum(sub_s['W'][~open_m]))
                    record_finished_display(sub_s, ~open_m, 'absorbed')
                if np.any(open_m):
                    sc = stage_id_map[(int(oi), 0)]
                    canon_sid = stage_list[sc][0]
                    oi_arr = np.flatnonzero(open_m)
                    open_st = subset_state(sub_s, oi_arr)
                    open_st['route_code'] = advance_route_codes(open_st['route_code'], sc, 'stop')
                    if spatial and open_st['spatial_evts'] is not None:
                        for ii, ai in enumerate(oi_arr):
                            ev_st = dict(
                                surface_id=canon_sid, element_id=o.id,
                                position_mm=open_st['P'][ii].tolist(),
                                direction_in=kin_s[ai].tolist(), direction_out=open_st['K'][ii].tolist(),
                                index_before=float(n1s[ai]), index_after=float(n1s[ai]),
                                accepted=True, interaction='stop',
                                weight=float(open_st['W'][ii]), opl_mm=float(open_st['opl'][ii]),
                            )
                            if open_st['E'] is not None:
                                ev_st.update(coherent.snapshot(open_st['E'][ii], None))
                            open_st['spatial_evts'][ii].append(ev_st)
                    push_chunk(open_st)
                continue

            # --- Detector ---
            if typ == 'detector':
                df_mode = p.get('direction_filter', 'both')
                if df_mode != 'both':
                    k_dot_n = np.sum(sub_s['K'] * nh, axis=1)
                    keep_m = (k_dot_n > 0.0) if df_mode == 'forward' else (k_dot_n < 0.0)
                    pass_i = np.flatnonzero(~keep_m)
                    if len(pass_i):
                        # Non-matching rays pass straight through untouched without recording a hit or changing route
                        push_chunk(subset_state(sub_s, pass_i))
                    det_i = np.flatnonzero(keep_m)
                    if len(det_i) == 0:
                        continue
                    sub_s = subset_state(sub_s, det_i)
                    uh = uh[det_i]
                    vh = vh[det_i]
                    kin_s = kin_s[det_i]
                    n1s = n1s[det_i]
                    m_indices = m_indices[det_i]
                sc = stage_id_map[(int(oi), 0)]
                det_rc = advance_route_codes(sub_s['route_code'], sc, 'detector')
                px = int(p['pixels_x'])
                py = int(p['pixels_y'])
                ix = np.clip(np.floor((uh / p['width_mm'] + 0.5) * px).astype(np.int64), 0, px - 1)
                iy = np.clip(np.floor((vh / p['height_mm'] + 0.5) * py).astype(np.int64), 0, py - 1)
                flat_pix = iy * px + ix
                da = det_acc[o.id]
                da['grid_w'] += np.bincount(flat_pix, weights=sub_s['W'], minlength=px * py)
                da['hit_count'] += len(m_indices)
                da['weight_sum'] += float(np.sum(sub_s['W']))
                da['u_chunks'].append(uh.copy())
                da['v_chunks'].append(vh.copy())
                da['w_chunks'].append(sub_s['W'].copy())

                for rc_u in np.unique(det_rc):
                    m_rc = det_rc == rc_u
                    entry = routes_detected.get(int(rc_u))
                    w_rc = float(np.sum(sub_s['W'][m_rc]))
                    cnt_rc = int(np.sum(m_rc))
                    if entry is None:
                        routes_detected[int(rc_u)] = [o.id, cnt_rc, w_rc]
                    else:
                        entry[1] += cnt_rc
                        entry[2] += w_rc

                if capture_hits or spatial:
                    canon_sid = stage_list[sc][0]
                    for ii in range(len(m_indices)):
                        ray_id_str = f"s{int(sub_s['source_id'][ii])}{sub_s['suffix'][ii]}"
                        h_row = dict(
                            detector_id=o.id,
                            ray_id=ray_id_str,
                            source_id=int(sub_s['source_id'][ii]),
                            wavelength_nm=float(sub_s['lam'][ii]),
                            position_mm=sub_s['P'][ii].tolist(),
                            direction=sub_s['K'][ii].tolist(),
                            weight=float(sub_s['W'][ii]),
                            u_mm=float(uh[ii]),
                            v_mm=float(vh[ii]),
                            pixel=[int(ix[ii]), int(iy[ii])],
                            field_id=src['field_ids'][int(sub_s['field_idx'][ii])],
                            pupil_center=bool(sub_s['pupil_center'][ii]),
                        )
                        if launch is not None:
                            snap = coherent.snapshot(sub_s['E'][ii] if sub_s['E'] is not None else None, None)
                            h_row.update(opl_mm=(float(sub_s['opl'][ii]) if sub_s['opl_valid'][ii] else None), **snap)
                        if spatial and sub_s['spatial_evts'] is not None:
                            ev_det = dict(
                                surface_id=canon_sid, element_id=o.id,
                                position_mm=sub_s['P'][ii].tolist(),
                                direction_in=kin_s[ii].tolist(), direction_out=sub_s['K'][ii].tolist(),
                                index_before=float(n1s[ii]), index_after=float(n1s[ii]),
                                accepted=True, interaction='detector', weight=float(sub_s['W'][ii]),
                                opl_mm=float(sub_s['opl'][ii]),
                            )
                            if launch is not None:
                                ev_det.update(snap)
                            h_row['_spatial_history'] = sub_s['spatial_evts'][ii] + [ev_det]
                        hit_records.append(h_row)

                if p['absorb']:
                    budget['detected'] += float(np.sum(sub_s['W']))
                    sub_s['route_code'] = det_rc
                    record_finished_display(sub_s, np.ones(len(m_indices), dtype=bool), 'detected')
                else:
                    sub_s['route_code'] = det_rc
                    push_chunk(sub_s)
                continue

            # --- Solid (lens / plate / prism, including isotropic, GRIN, and birefringent!) ---
            if o.solid:
                for sub_slot in np.unique(ss):
                    slot_i = np.flatnonzero(ss == sub_slot)
                    st_obj = o.stages[int(sub_slot)]
                    sc = stage_id_map[(int(oi), int(sub_slot))]
                    canon_sid = stage_list[sc][0]
                    s_cur = subset_state(sub_s, slot_i)
                    n_cur = nh[slot_i]
                    u_cur = uh[slot_i]
                    v_cur = vh[slot_i]
                    n1_cur = n1s[slot_i]

                    # Barrel absorption or clear_r aperture clip
                    abs_barrel = (st_obj.get('face') == 'edge') and bool(p.get('absorb_edge', False))
                    clear_r = st_obj.get('clear_r')
                    if abs_barrel:
                        budget['absorbed'] += float(np.sum(s_cur['W']))
                        record_finished_display(s_cur, np.ones(len(slot_i), dtype=bool), 'absorbed')
                        continue
                    if clear_r is not None:
                        clip_m = (u_cur * u_cur + v_cur * v_cur) > (float(clear_r) ** 2 + EPS)
                        if np.any(clip_m):
                            budget['absorbed'] += float(np.sum(s_cur['W'][clip_m]))
                            record_finished_display(s_cur, clip_m, 'absorbed')
                            keep_c = np.flatnonzero(~clip_m)
                            if len(keep_c) == 0:
                                continue
                            s_cur = subset_state(s_cur, keep_c)
                            n_cur = n_cur[keep_c]
                            n1_cur = n1_cur[keep_c]

                    # Check nested solid error & normal consistency
                    nested = (s_cur['med'] >= 0) & (s_cur['med'] != int(oi))
                    exiting = s_cur['med'] == int(oi)
                    dot_kn = np.sum(s_cur['K'] * n_cur, axis=1)
                    mismatch = nested | ((dot_kn > 0.0) != exiting)
                    if np.any(mismatch):
                        budget['error'] += float(np.sum(s_cur['W'][mismatch]))
                        if np.any(nested):
                            warn('Overlapping/nested media unsupported.')
                        record_finished_display(s_cur, mismatch, 'error')
                        ok_m = np.flatnonzero(~mismatch)
                        if len(ok_m) == 0:
                            continue
                        s_cur = subset_state(s_cur, ok_m)
                        n_cur = n_cur[ok_m]
                        n1_cur = n1_cur[ok_m]
                        exiting = exiting[ok_m]

                    mdef = obj_med_def.get(o.id, {})
                    is_biref = mdef.get('model') == 'birefringent'
                    is_grin = mdef.get('model') == 'grin'

                    for ex_flag in (False, True):
                        dir_i = np.flatnonzero(exiting == ex_flag)
                        if len(dir_i) == 0:
                            continue
                        sd = subset_state(s_cur, dir_i)
                        nd = n_cur[dir_i]
                        n1d = n1_cur[dir_i]
                        target_med = -1 if ex_flag else int(oi)

                        # --- Birefringent Solid Entry / Exit ---
                        if is_biref:
                            c_loc = np.asarray(mdef['optic_axis'], dtype=np.float64)
                            c_world = (o.f['r'] @ c_loc) if mdef.get('optic_axis_frame', 'local') == 'local' else c_loc
                            if not ex_flag:
                                # Entering birefringent crystal -> split into 'o' and 'e' wavefronts!
                                for w_val in unique_waves:
                                    wi = np.flatnonzero(np.abs(sd['lam'] - w_val) < 1e-9)
                                    if len(wi) == 0:
                                        continue
                                    sw = subset_state(sd, wi)
                                    nw = nd[wi]
                                    n1w = float(n1d[wi[0]])
                                    no_v, ne_v = birefringent_indices(mdef, w_val)
                                    bi = refract_birefringent_batch(sw['K'], nw, c_world, n_in=n1w, no_out=no_v, ne_out=ne_v)
                                    # Account average Fresnel reflection
                                    R_avg = 0.5 * (bi['o']['R_power'] + bi['e']['R_power'])
                                    if np.any(R_avg > 0.0):
                                        if fresnel_split:
                                            space = max(0, max_paths - branches_used)
                                            r_child = subset_state(sw, np.arange(len(wi)))
                                            r_child['K'] = bi['reflected']
                                            r_child['W'] = sw['W'] * R_avg
                                            r_child['suffix'] = append_suffix(sw['suffix'], 'R')
                                            r_child['route_code'] = advance_route_codes(sw['route_code'], sc, 'Fresnel reflection')
                                            r_child['track_id'] = clone_tracked(sw['track_id'])
                                            if sw['E'] is not None:
                                                r_child['E'], _ = coherent.dielectric(sw['E'], sw['K'], bi['reflected'], sw['K'], nw, n1w, 0.5 * (no_v + ne_v))
                                            admit = min(len(wi), space)
                                            spawned_count += len(wi)
                                            branches_used += admit
                                            if admit < len(wi):
                                                budget['truncated'] += float(np.sum(r_child['W'][admit:]))
                                                path_limit_rejected += (len(wi) - admit)
                                            if admit > 0:
                                                push_chunk(subset_state(r_child, np.arange(admit)))
                                        else:
                                            budget['untraced_reflection'] += float(np.sum(sw['W'] * R_avg))

                                    # Split transmitted beam onto o-mode and e-mode eigen-polarizations!
                                    for mode_tag in ('o', 'e'):
                                        bm = bi[mode_tag]
                                        live_m = np.flatnonzero(~bm['tir'])
                                        if len(live_m) == 0:
                                            continue
                                        mc = subset_state(sw, live_m)
                                        pol_vec = bm['pol'][live_m]
                                        if sw['E'] is not None:
                                            # Project incident electric field onto mode eigen-polarization
                                            E_sub = sw['E'][live_m]
                                            p_inc = np.maximum(1e-300, coherent.power(E_sub))
                                            amp_proj = np.sum(E_sub * pol_vec, axis=1, keepdims=True)
                                            E_mode = np.sqrt(bm['T_power'][live_m])[:, None] * amp_proj * pol_vec
                                            mc['E'] = E_mode
                                            mc['W'] = coherent.power(E_mode) * (sw['W'][live_m] / p_inc)
                                        else:
                                            mc['W'] = sw['W'][live_m] * (0.5 * bm['T_power'][live_m])
                                        mc['K'] = bm['s_ray'][live_m]
                                        mc['med'][:] = int(oi)
                                        mc['q_biref'] = bm['q_vec'][live_m]
                                        mc['has_q_biref'][:] = True
                                        mc['n_ray_biref'] = bm['n_ray'][live_m]
                                        mc['suffix'] = append_suffix(mc['suffix'], 'To' if mode_tag == 'o' else 'Te')
                                        mc['route_code'] = advance_route_codes(mc['route_code'], sc, f'Snell_{mode_tag}')
                                        if mode_tag == 'e':
                                            mc['track_id'] = clone_tracked(mc['track_id'])
                                            space = max(0, max_paths - branches_used)
                                            admit = min(len(live_m), space)
                                            spawned_count += len(live_m)
                                            branches_used += admit
                                            if admit < len(live_m):
                                                budget['truncated'] += float(np.sum(mc['W'][admit:]))
                                                path_limit_rejected += (len(live_m) - admit)
                                            if admit > 0:
                                                push_chunk(subset_state(mc, np.arange(admit)))
                                        else:
                                            push_chunk(mc)
                            else:
                                # Exiting birefringent crystal into ambient using exact phase wavevector q_biref!
                                ex_res = refract_from_birefringent_to_isotropic(sd['K'], sd['q_biref'], nd, ambient_n)
                                R_ex = ex_res['R_power']
                                T_ex = ex_res['T_power']
                                tir_ex = ex_res['tir']
                                budget['untraced_reflection'] += float(np.sum(sd['W'][~tir_ex] * R_ex[~tir_ex]))
                                if np.any(tir_ex):
                                    budget['untraced_reflection'] += float(np.sum(sd['W'][tir_ex]))
                                live_ex = np.flatnonzero(~tir_ex)
                                if len(live_ex):
                                    se = subset_state(sd, live_ex)
                                    k_out_ex = ex_res['k_out'][live_ex]
                                    if se['E'] is not None:
                                        se['E'] = coherent.transport(se['E'], se['K'], k_out_ex) * np.sqrt(T_ex[live_ex])[:, None]
                                    se['K'] = k_out_ex
                                    se['W'] = se['W'] * T_ex[live_ex]
                                    se['med'][:] = -1
                                    se['has_q_biref'][:] = False
                                    se['q_biref'][:] = 0.0
                                    se['suffix'] = append_suffix(se['suffix'], 'T')
                                    se['route_code'] = advance_route_codes(se['route_code'], sc, 'Snell')
                                    push_chunk(se)
                            continue

                        # --- Isotropic or GRIN Boundary Snell + Fresnel ---
                        for w_val in unique_waves:
                            wi = np.flatnonzero(np.abs(sd['lam'] - w_val) < 1e-9)
                            if len(wi) == 0:
                                continue
                            sw = subset_state(sd, wi)
                            nw = nd[wi]
                            if is_grin and not ex_flag:
                                r_hit_loc = (sw['P'] - o.f['p']) @ o.f['r']
                                n2_arr, _ = eval_grin_n_and_grad(r_hit_loc, grin_base_index(mdef, w_val), mdef['grin_profile'], ops=NP_OPS)
                                n1_arr = np.full(len(wi), ambient_n, dtype=np.float64)
                            elif is_grin and ex_flag:
                                n1_arr = n1d[wi]
                                n2_arr = np.full(len(wi), ambient_n, dtype=np.float64)
                            else:
                                n1_s = ambient_n if not ex_flag else eval_iso_n(int(oi), w_val)
                                n2_s = eval_iso_n(int(oi), w_val) if not ex_flag else ambient_n
                                n1_arr = np.full(len(wi), n1_s, dtype=np.float64)
                                n2_arr = np.full(len(wi), n2_s, dtype=np.float64)

                            # Vectorized arbitrary-(n1, n2) 3D Snell + Fresnel / Per-Face Optical Coating (TMM/AR/Scalar/SMM)
                            dot_w = np.sum(sw['K'] * nw, axis=1, keepdims=True)
                            refl_k = sw['K'] - 2.0 * dot_w * nw
                            sgn_n = np.where(dot_w > 0.0, -1.0, 1.0)
                            nn = sgn_n * nw
                            ci = np.clip(-np.sum(sw['K'] * nn, axis=1), 0.0, 1.0)
                            eta = n1_arr / n2_arr
                            s2 = eta * eta * (1.0 - ci * ci)
                            tir_w = s2 > 1.0 - 1e-14
                            ct = np.sqrt(np.maximum(0.0, 1.0 - s2))
                            fac = eta * ci - ct
                            trans_k = eta[:, None] * sw['K'] + fac[:, None] * nn
                            trans_k /= np.maximum(1e-30, np.linalg.norm(trans_k, axis=1, keepdims=True))

                            face_coating = st_obj.get('coating')
                            refl_E = trans_E = None
                            if face_coating is not None:
                                response = coated_response(face_coating, sw['K'], nw, refl_k, trans_k,
                                                           n1_arr, n2_arr, w_val, sw['E'], reverse_layers=ex_flag)
                                R_v, T_v, refl_E, trans_E = response
                                budget['absorbed'] += float(np.sum(sw['W'] * response.absorptance))
                            else:
                                ds = np.maximum(1e-30, n1_arr * ci + n2_arr * ct)
                                dp_f = np.maximum(1e-30, n2_arr * ci + n1_arr * ct)
                                rs = (n1_arr * ci - n2_arr * ct) / ds
                                rp = (n2_arr * ci - n1_arr * ct) / dp_f
                                R_v = np.where(tir_w, 1.0, np.where(np.abs(n1_arr - n2_arr) < 1e-14, 0.0, np.clip(0.5 * (rs * rs + rp * rp), 0.0, 1.0)))
                                T_v = 1.0 - R_v
                                if sw['E'] is not None:
                                    refl_E, trans_E = coherent.dielectric(sw['E'], sw['K'], refl_k, trans_k, nw, n1_arr[:, None], n2_arr[:, None])
                                    p_in = np.maximum(1e-300, coherent.power(sw['E']))
                                    R_v = np.where(tir_w, 1.0, coherent.power(refl_E) / p_in)
                                    T_v = np.where(tir_w, 0.0, coherent.power(trans_E) / p_in)

                            # TIR branch
                            if np.any(tir_w):
                                ti = np.flatnonzero(tir_w)
                                st_tir = subset_state(sw, ti)
                                st_tir['K'] = refl_k[ti]
                                st_tir['W'] = sw['W'][ti] * R_v[ti]
                                if refl_E is not None:
                                    st_tir['E'] = refl_E[ti]
                                st_tir['route_code'] = advance_route_codes(st_tir['route_code'], sc, 'TIR')
                                push_chunk(st_tir)

                            nt_i = np.flatnonzero(~tir_w)
                            if len(nt_i) == 0:
                                continue

                            # Fresnel reflected child wavefront
                            has_r = nt_i[R_v[nt_i] > 0.0]
                            if len(has_r):
                                r_weights = sw['W'][has_r] * R_v[has_r]
                                if fresnel_split:
                                    # Prune sub-threshold reflected rays immediately before consuming max_paths!
                                    worth = (r_weights / np.maximum(1e-300, sw['W0'][has_r])) >= min_rel_w
                                    if np.any(~worth):
                                        budget['truncated'] += float(np.sum(r_weights[~worth]))
                                        spawned_count += int(np.sum(~worth))
                                        branches_used += int(np.sum(~worth))
                                    hr_keep = has_r[worth]
                                    if len(hr_keep):
                                        space = max(0, max_paths - branches_used)
                                        admit = min(len(hr_keep), space)
                                        spawned_count += len(hr_keep)
                                        branches_used += admit
                                        if admit < len(hr_keep):
                                            budget['truncated'] += float(np.sum((sw['W'][hr_keep[admit:]] * R_v[hr_keep[admit:]])))
                                            path_limit_rejected += (len(hr_keep) - admit)
                                        if admit > 0:
                                            adm_i = hr_keep[:admit]
                                            rc_st = subset_state(sw, adm_i)
                                            rc_st['K'] = refl_k[adm_i]
                                            rc_st['W'] = sw['W'][adm_i] * R_v[adm_i]
                                            if refl_E is not None:
                                                rc_st['E'] = refl_E[adm_i]
                                            rc_st['suffix'] = append_suffix(rc_st['suffix'], 'R')
                                            rc_st['route_code'] = advance_route_codes(rc_st['route_code'], sc, 'Fresnel reflection')
                                            rc_st['track_id'] = clone_tracked(rc_st['track_id'])
                                            if spatial and rc_st['spatial_evts'] is not None:
                                                for ii, ai in enumerate(adm_i):
                                                    ev_r = dict(
                                                        surface_id=canon_sid, element_id=o.id,
                                                        position_mm=sw['P'][ai].tolist(),
                                                        direction_in=sw['K'][ai].tolist(), direction_out=refl_k[ai].tolist(),
                                                        index_before=float(n1_arr[ai]), index_after=float(n1_arr[ai]),
                                                        accepted=True, interaction='Fresnel reflection',
                                                        weight=float(rc_st['W'][ii]), opl_mm=float(sw['opl'][ai]),
                                                    )
                                                    if refl_E is not None:
                                                        ev_r.update(coherent.snapshot(refl_E[ai], None))
                                                    rc_st['spatial_evts'][ii].append(ev_r)
                                            push_chunk(rc_st)
                                else:
                                    budget['untraced_reflection'] += float(np.sum(r_weights))

                            # Transmitted primary wavefront
                            tc_st = subset_state(sw, nt_i)
                            tc_st['K'] = trans_k[nt_i]
                            tc_st['W'] = sw['W'][nt_i] * T_v[nt_i]
                            tc_st['med'][:] = target_med
                            if trans_E is not None:
                                tc_st['E'] = trans_E[nt_i]
                            tc_st['suffix'] = append_suffix(tc_st['suffix'], 'T')
                            tc_st['route_code'] = advance_route_codes(tc_st['route_code'], sc, 'Snell')
                            if spatial and tc_st['spatial_evts'] is not None:
                                for ii, ai in enumerate(nt_i):
                                    ev_t = dict(
                                        surface_id=canon_sid, element_id=o.id,
                                        position_mm=sw['P'][ai].tolist(),
                                        direction_in=sw['K'][ai].tolist(), direction_out=trans_k[ai].tolist(),
                                        index_before=float(n1_arr[ai]), index_after=float(n2_arr[ai]),
                                        accepted=True, interaction='Snell',
                                        weight=float(tc_st['W'][ii]), opl_mm=float(sw['opl'][ai]),
                                    )
                                    if trans_E is not None:
                                        ev_t.update(coherent.snapshot(trans_E[ai], None))
                                    tc_st['spatial_evts'][ii].append(ev_t)
                            push_chunk(tc_st)
                continue

            # --- Splitter ---
            if typ == 'splitter':
                sc = stage_id_map[(int(oi), 0)]
                canon_sid = stage_list[sc][0]
                refl_k = reflect(sub_s['K'], nh, NP_OPS)
                coating = coating_spec(p)
                if coating is not None:
                    response = coated_response(coating, sub_s['K'], nh, refl_k, sub_s['K'],
                                               n1s, n1s, sub_s['lam'], sub_s['E'],
                                               reverse_layers=np.sum(sub_s['K'] * nh, axis=1) < 0)
                    R_s, T_s, E_refl, E_tran = response
                    loss_s = response.absorptance
                else:
                    R_s = np.full(len(m_indices), float(p['reflectance']), dtype=np.float64)
                    T_s = np.full(len(m_indices), float(p['transmittance']), dtype=np.float64)
                    loss_s = np.maximum(0.0, 1.0 - R_s - T_s)
                    E_refl = E_tran = None
                    if sub_s['E'] is not None:
                        c_ref, c_trn = splitters[o.id]
                        E_refl = coherent.specular(sub_s['E'], nh, c_ref)
                        E_tran = sub_s['E'] * c_trn

                budget['absorbed'] += float(np.sum(sub_s['W'] * loss_s))
                reflected_ids = np.flatnonzero(R_s > 0.)
                if len(reflected_ids):
                    space = max(0, max_paths - branches_used)
                    admit = min(len(reflected_ids), space)
                    spawned_count += len(reflected_ids)
                    branches_used += admit
                    if admit < len(reflected_ids):
                        budget['truncated'] += float(np.sum((sub_s['W'] * R_s)[reflected_ids[admit:]]))
                        path_limit_rejected += (len(reflected_ids) - admit)
                    if admit > 0:
                        accepted_ids = reflected_ids[:admit]
                        sr_c = subset_state(sub_s, accepted_ids)
                        sr_c['K'] = refl_k[accepted_ids]
                        sr_c['W'] = sub_s['W'][accepted_ids] * R_s[accepted_ids]
                        if E_refl is not None:
                            sr_c['E'] = E_refl[accepted_ids]
                        sr_c['suffix'] = append_suffix(sr_c['suffix'], 'R')
                        sr_c['route_code'] = advance_route_codes(sr_c['route_code'], sc, 'split R')
                        sr_c['track_id'] = clone_tracked(sr_c['track_id'])
                        if spatial and sr_c['spatial_evts'] is not None:
                            for ii, ai in enumerate(accepted_ids):
                                ev_sr = dict(
                                    surface_id=canon_sid, element_id=o.id,
                                    position_mm=sr_c['P'][ii].tolist(),
                                    direction_in=kin_s[ai].tolist(), direction_out=sr_c['K'][ii].tolist(),
                                    index_before=float(n1s[ai]), index_after=float(n1s[ai]),
                                    accepted=True, interaction='split R',
                                    weight=float(sr_c['W'][ii]), opl_mm=float(sr_c['opl'][ii]),
                                )
                                if sr_c['E'] is not None:
                                    ev_sr.update(coherent.snapshot(sr_c['E'][ii], None))
                                sr_c['spatial_evts'][ii].append(ev_sr)
                        push_chunk(sr_c)

                if np.any(T_s > 0.0):
                    ti = np.flatnonzero(T_s > 0.0)
                    st_c = subset_state(sub_s, ti)
                    st_c['W'] = sub_s['W'][ti] * T_s[ti]
                    if E_tran is not None:
                        st_c['E'] = E_tran[ti]
                    st_c['suffix'] = append_suffix(st_c['suffix'], 'T')
                    st_c['route_code'] = advance_route_codes(st_c['route_code'], sc, 'split T')
                    if spatial and st_c['spatial_evts'] is not None:
                        for ii, ai in enumerate(ti):
                            ev_st = dict(
                                surface_id=canon_sid, element_id=o.id,
                                position_mm=st_c['P'][ii].tolist(),
                                direction_in=kin_s[ai].tolist(), direction_out=st_c['K'][ii].tolist(),
                                index_before=float(n1s[ai]), index_after=float(n1s[ai]),
                                accepted=True, interaction='split T',
                                weight=float(st_c['W'][ii]), opl_mm=float(st_c['opl'][ii]),
                            )
                            if st_c['E'] is not None:
                                ev_st.update(coherent.snapshot(st_c['E'][ii], None))
                            st_c['spatial_evts'][ii].append(ev_st)
                    push_chunk(st_c)
                continue

            # --- Mirror & Flat Grating ---
            if typ in ('mirror', 'grating'):
                sc = stage_id_map[(int(oi), 0)]
                canon_sid = stage_list[sc][0]
                st0 = o.stages[0]
                if typ == 'mirror':
                    k_out = reflect(sub_s['K'], nh, NP_OPS)
                    coating = coating_spec(p)
                    if coating is not None:
                        response = coated_response(coating, sub_s['K'], nh, k_out, sub_s['K'],
                                                   n1s, n1s, sub_s['lam'], sub_s['E'])
                        fac = response.reflectance
                        sub_s['E'] = response.reflected_field
                        budget['absorbed'] += float(np.sum(sub_s['W'] * response.absorptance))
                        budget['functional_rejection'] += float(np.sum(sub_s['W'] * response.transmittance))
                    else:
                        fac = float(p['reflectance'])
                        budget['absorbed'] += float(np.sum(sub_s['W'])) * (1.0 - fac)
                        if sub_s['E'] is not None:
                            sub_s['E'] = coherent.specular(sub_s['E'], nh, coherent.coefficient(fac, p['reflection_phase_rad']))
                    sub_s['W'] *= fac
                    sub_s['K'] = k_out
                    sub_s['route_code'] = advance_route_codes(sub_s['route_code'], sc, 'mirror')
                    if spatial and sub_s['spatial_evts'] is not None:
                        for ii in range(len(m_indices)):
                            ev_m = dict(
                                surface_id=canon_sid, element_id=o.id,
                                position_mm=sub_s['P'][ii].tolist(),
                                direction_in=kin_s[ii].tolist(), direction_out=k_out[ii].tolist(),
                                index_before=float(n1s[ii]), index_after=float(n1s[ii]),
                                accepted=True, interaction='mirror',
                                weight=float(sub_s['W'][ii]), opl_mm=float(sub_s['opl'][ii]),
                            )
                            if sub_s['E'] is not None:
                                ev_m.update(coherent.snapshot(sub_s['E'][ii], None))
                            sub_s['spatial_evts'][ii].append(ev_m)
                    push_chunk(sub_s)
                else:
                    sf = st0['f']
                    phi = math.radians(p.get('groove_angle_deg', 90.0))
                    groove = sf['v'] if abs(phi - 0.5 * math.pi) < 1e-12 else (math.cos(phi) * sf['u'] + math.sin(phi) * sf['v'])
                    u0_chord = np.cross(groove, sf['n'])
                    u0_chord /= np.linalg.norm(u0_chord)
                    is_curved_sub = abs(float(p.get('radius_mm', 0.0))) > 1e-12
                    is_quad_fig = p.get('surface_mode', 'flat') != 'flat' and not is_curved_sub
                    trans_g = p['grating_mode'] == 'transmission'
                    for w_val in unique_waves:
                        wi = np.flatnonzero(np.abs(sub_s['lam'] - w_val) < 1e-9)
                        if len(wi) == 0:
                            continue
                        sw = subset_state(sub_s, wi)
                        nw = nh[wi]
                        n1_g = float(n1s[wi[0]])
                        n2_g = float(disp_index(p['material_after'], w_val, p['index_after'])) if trans_g else n1_g
                        if is_curved_sub:
                            # Exact Fermat-stationary local grating vector K_g = G * (u0 - (u0.n)*n) for ruled curved/Rowland gratings
                            dot_un = np.sum(u0_chord[None, :] * nw, axis=1, keepdims=True)
                            u_tan_raw = u0_chord[None, :] - dot_un * nw
                            g_scale = np.linalg.norm(u_tan_raw, axis=1, keepdims=True)  # cos(slope) along dispersion chord
                            u_tan = u_tan_raw / np.maximum(1e-15, g_scale)
                            v_tan = np.cross(nw, u_tan)
                            v_tan /= np.maximum(1e-15, np.linalg.norm(v_tan, axis=1, keepdims=True))
                            shift = (int(p['order']) * w_val * 1e-6 * float(p['grooves_mm']) / n1_g) * g_scale
                            ku = np.sum(sw['K'] * u_tan, axis=1, keepdims=True) + shift
                            kv = np.sum(sw['K'] * v_tan, axis=1, keepdims=True)
                            sign_n = np.where(np.sum(sw['K'] * nw, axis=1, keepdims=True) > 0.0, -1.0, 1.0)
                            if trans_g:
                                ku = ku * (n1_g / n2_g)
                                kv = kv * (n1_g / n2_g)
                                sign_n = -sign_n
                            disc_g = 1.0 - ku * ku - kv * kv
                            prop = (disc_g[:, 0] >= -1e-12)
                            kw_all = ku * u_tan + kv * v_tan + sign_n * np.sqrt(np.clip(disc_g, 0.0, np.inf)) * nw
                            kw_all /= np.maximum(1e-30, np.linalg.norm(kw_all, axis=1, keepdims=True))
                        else:
                            # Transform to stage local frame for grating_batch
                            lk_in = sw['K'] @ sf['r']
                            ln_g = nw @ sf['r']
                            lg_v = [math.cos(phi), math.sin(phi), 0.0]
                            lk_out, prop = grating_batch(
                                lk_in, ln_g, lg_v, w_val, p['grooves_mm'], int(p['order']),
                                n1_g, NP_OPS, index_out=n2_g, transmitted=trans_g,
                            )
                            prop = np.asarray(prop, dtype=bool)
                            kw_all = lk_out @ sf['r'].T
                        if np.any(~prop):
                            budget['error'] += float(np.sum(sw['W'][~prop]))
                            record_finished_display(sw, ~prop, 'no_order')
                        pi = np.flatnonzero(prop)
                        if len(pi) == 0:
                            continue
                        sp_g = subset_state(sw, pi)
                        kw_out = kw_all[pi]
                        fac_g = float(p['transmittance'] if trans_g else p['reflectance'])
                        if sp_g['E'] is not None and p.get('coherent_grating', False) and not is_quad_fig:
                            p_bef = np.maximum(1e-300, coherent.power(sp_g['E']))
                            if is_curved_sub:
                                # Exact chord-ruling phase: phi_g = 2*pi*m*G * ((P - P0) . u0_chord) matches K_g = grad_surf(N)!
                                n_loc = nw[pi]
                                v_loc = groove[None, :] - np.sum(groove[None, :] * n_loc, axis=1, keepdims=True) * n_loc
                                v_loc /= np.maximum(1e-15, np.linalg.norm(v_loc, axis=1, keepdims=True))
                                def _ts(rk):
                                    pr = v_loc - np.sum(v_loc * rk, axis=1, keepdims=True) * rk
                                    rn = np.linalg.norm(pr, axis=1, keepdims=True)
                                    fb = np.cross(n_loc, rk)
                                    fn = np.linalg.norm(fb, axis=1, keepdims=True)
                                    ax = np.eye(3)[np.argmin(np.abs(rk), axis=1)]
                                    fb = np.where(fn > 1e-12, fb, np.cross(rk, ax))
                                    ch = np.where(rn > 1e-12, pr, fb)
                                    return ch / np.maximum(1e-15, np.linalg.norm(ch, axis=1, keepdims=True))
                                s_in_g = _ts(sp_g['K'])
                                p_in_g = np.cross(sp_g['K'], s_in_g)
                                s_out_g = _ts(kw_out)
                                p_out_g = np.cross(s_out_g, kw_out) if not trans_g else np.cross(kw_out, s_out_g)
                                es_g = np.sum(sp_g['E'] * s_in_g, axis=1, keepdims=True)
                                ep_g = np.sum(sp_g['E'] * p_in_g, axis=1, keepdims=True)
                                c_s_g = coherent.coefficient(p['te_efficiency'], p['te_phase_rad'])
                                c_p_g = coherent.coefficient(p['tm_efficiency'], p['tm_phase_rad'])
                                disp_u0 = np.sum((sp_g['P'] - sf['p'][None, :]) * u0_chord[None, :], axis=1)
                                cyc_g = np.remainder(int(p['order']) * float(p['grooves_mm']) * disp_u0, 1.0)
                                sp_g['E'] = np.exp(2j * np.pi * cyc_g)[:, None] * (c_s_g * es_g * s_out_g + c_p_g * ep_g * p_out_g)
                            else:
                                sp_g['E'] = coherent.grating(
                                    sp_g['E'], sp_g['K'], kw_out, sf['n'][None, :], groove[None, :],
                                    sp_g['P'] - sf['p'][None, :],
                                    order=p['order'], grooves_mm=p['grooves_mm'],
                                    te_efficiency=p['te_efficiency'], tm_efficiency=p['tm_efficiency'],
                                    te_phase_rad=p['te_phase_rad'], tm_phase_rad=p['tm_phase_rad'],
                                    mode=p['grating_mode'],
                                )
                            fac_vec = coherent.power(sp_g['E']) / p_bef
                        else:
                            if sp_g['E'] is not None:
                                sp_g['E'] = None
                                warn(f"{o.id}: {'curved functional grating has no declared coherent phase' if is_quad_fig and p.get('coherent_grating', False) else 'no complex optical response for grating'}")
                            fac_vec = np.full(len(pi), fac_g, dtype=np.float64)
                        rej_key = 'functional_rejection' if trans_g else 'absorbed'
                        budget[rej_key] += float(np.sum(sp_g['W'] * (1.0 - fac_vec)))
                        sp_g['W'] = sp_g['W'] * fac_vec
                        sp_g['K'] = kw_out
                        g_lbl = 'grating transmission' if trans_g else 'grating'
                        sp_g['route_code'] = advance_route_codes(sp_g['route_code'], sc, g_lbl)
                        if spatial and sp_g['spatial_evts'] is not None:
                            for ii, ai in enumerate(pi):
                                ev_g = dict(
                                    surface_id=canon_sid, element_id=o.id,
                                    position_mm=sp_g['P'][ii].tolist(),
                                    direction_in=sw['K'][ai].tolist(), direction_out=kw_out[ii].tolist(),
                                    index_before=n1_g, index_after=n2_g,
                                    accepted=True, interaction=g_lbl,
                                    weight=float(sp_g['W'][ii]), opl_mm=float(sp_g['opl'][ii]),
                                )
                                if sp_g['E'] is not None:
                                    ev_g.update(coherent.snapshot(sp_g['E'][ii], None))
                                sp_g['spatial_evts'][ii].append(ev_g)
                        push_chunk(sp_g)
                continue

            # --- Thin Lens & Microlens Array (MLA) ---
            if typ in ('thin_lens', 'mla'):
                sc = stage_id_map[(int(oi), 0)]
                sf = o.stages[0]['f']
                sgn = np.where((sub_s['K'] @ sf['n']) > 0.0, 1.0, -1.0)
                n_loc = sgn[:, None] * sf['n'][None, :]
                u_ax = sf['u'][None, :]
                v_ax = sgn[:, None] * sf['v'][None, :]
                luv_x = uh.copy()
                luv_y = vh * sgn
                if typ == 'mla':
                    cx = np.clip(np.floor(uh / p['pitch_mm'] + 0.5 * p['count_x']).astype(np.int64), 0, int(p['count_x']) - 1)
                    cy = np.clip(np.floor(vh / p['pitch_mm'] + 0.5 * p['count_y']).astype(np.int64), 0, int(p['count_y']) - 1)
                    cen_x = (cx + 0.5 - 0.5 * p['count_x']) * p['pitch_mm']
                    cen_y = (cy + 0.5 - 0.5 * p['count_y']) * p['pitch_mm']
                    luv_x = uh - cen_x
                    luv_y = (vh - cen_y) * sgn
                kn = np.sum(sub_s['K'] * n_loc, axis=1, keepdims=True)
                ku = np.sum(sub_s['K'] * u_ax, axis=1, keepdims=True)
                kv = np.sum(sub_s['K'] * v_ax, axis=1, keepdims=True)
                k_new = n_loc + u_ax * (ku / kn - (luv_x / p['focal_x_mm'])[:, None]) + v_ax * (kv / kn - (luv_y / p['focal_y_mm'])[:, None])
                k_new /= np.linalg.norm(k_new, axis=1, keepdims=True)
                sub_s['K'] = k_new
                sub_s['opl_valid'][:] = False
                if sub_s['E'] is not None:
                    sub_s['E'] = None
                    warn(f"{o.id}: no complex optical response for {typ}")
                sub_s['route_code'] = advance_route_codes(sub_s['route_code'], sc, typ)
                push_chunk(sub_s)
                continue

        # Merge surviving chunks for next bounce
        if not next_chunks:
            state = subset_state(state, np.array([], dtype=np.int64))
            break
        merged = {}
        for k in state.keys():
            if next_chunks[0][k] is None:
                merged[k] = None
            elif isinstance(next_chunks[0][k], list):
                merged[k] = [item for ch in next_chunks for item in ch[k]]
            else:
                merged[k] = np.concatenate([ch[k] for ch in next_chunks], axis=0)
        state = merged
    else:
        # Rays remaining after max_events are truncated at event limit
        if len(state['P']) > 0:
            budget['truncated'] += float(np.sum(state['W']))
            record_finished_display(state, np.ones(len(state['P']), dtype=bool), 'limit')

    if path_limit_rejected:
        warn(f'Branch limit rejected {path_limit_rejected} paths; weights counted as truncated.')
    budget['closure_error'] = budget['launched'] - sum(v for k, v in budget.items() if k != 'launched')

    # Build detectors summary using vectorized statistics!
    from .analysis import spot_statistics
    detectors_out = []
    for e in model_dict['elements']:
        is_det = e['type'] == 'detector' or (e['type'] == 'interface' and e.get('parameters', {}).get('interaction', {}).get('kind') == 'detector')
        if not e['enabled'] or not is_det or e['id'] not in det_acc:
            continue
        da = det_acc[e['id']]
        if da['hit_count'] > 0:
            u_all = np.concatenate(da['u_chunks'])
            v_all = np.concatenate(da['v_chunks'])
            w_all = np.concatenate(da['w_chunks'])
            xy = np.column_stack([u_all, v_all])
            stats = spot_statistics(xy, w_all)
            nz = np.flatnonzero(da['grid_w'] > 0.0)
            px = da['px']
            pixels = [dict(pixel=[int(idx % px), int(idx // px)], weight=float(da['grid_w'][idx])) for idx in nz]
        else:
            stats = spot_statistics(np.zeros((0, 2)), np.zeros(0))
            pixels = []
        detectors_out.append(dict(id=e['id'], name=e['name'], **stats, pixels=pixels))

    # Build routes catalog sorted by descending weight
    routes_sorted = sorted(routes_detected.items(), key=lambda kv: -kv[1][2])[:32]
    routes_out = []
    for r_idx, (rc, (det_id, cnt, wt)) in enumerate(routes_sorted, 1):
        sig = route_signatures[rc]
        entries = [dict(surface_id=sid, interaction=inter) for sid, inter in sig]
        branch = '光栅支路' if any(e['interaction'].startswith('grating') for e in entries) else f'路径{r_idx}'
        routes_out.append(dict(id=f'route_{r_idx}', label=branch, detector_id=det_id, sequence=entries, count=cnt, weight=wt))

    total_received = sum(d['hit_count'] for d in det_acc.values())
    counts_out = dict(
        released=src['total_released'],
        paths=branches_used,
        processed=processed_count,
        source_admitted=N0,
        spawned=spawned_count,
        path_limit_rejected=path_limit_rejected,
        source_rejected=src['source_rejected_count'],
        received=total_received,
    )
    # Stratify display paths by route & power so high-power deeper routes (e.g. test-mirror returns)
    # are never starved by earlier-terminating shorter routes.
    display_out = []
    if keep_disp and display_buckets:
        def _bucket_sort_key(item):
            (tstat, rc_int), plist = item
            is_det = (tstat == 'detected')
            if is_det and rc_int in routes_detected:
                tot_w = float(routes_detected[rc_int][2])
            else:
                tot_w = float(sum(p['weight'] for p in plist))
            return (0 if is_det else 1, -tot_w, rc_int, tstat)

        ordered_buckets = sorted(display_buckets.items(), key=_bucket_sort_key)
        # Keep detected routes prioritized; allocate stratified round-robin slots weighted toward top routes
        # so the dominant physical beam paths always span the full aperture visibly in 2D/3D views.
        sampled_groups = []
        n_b = len(ordered_buckets)
        base_quota = max(1, int(np.ceil(display_limit / max(1, n_b))))
        for rank, ((tstat, rc_int), plist) in enumerate(ordered_buckets):
            # Give top detected routes a richer spatial spread across the aperture
            q = max(base_quota, min(len(plist), 36 if (tstat == 'detected' and rank < 6) else base_quota))
            if len(plist) > q:
                picks = np.linspace(0, len(plist) - 1, q).astype(int)
                sampled_groups.append([plist[i] for i in picks])
            else:
                sampled_groups.append(plist)
        max_len = max(len(g) for g in sampled_groups)
        for i in range(max_len):
            for g in sampled_groups:
                if i < len(g):
                    display_out.append(g[i])
                    if len(display_out) >= display_limit:
                        break
            if len(display_out) >= display_limit:
                break

    return dict(
        paths=display_out,
        hits=hit_records,
        detectors=detectors_out,
        routes=routes_out,
        warnings=warnings,
        counts=counts_out,
        budget=budget,
        engine='soa-wavefront-batch-v1',
        weight_convention='Physical scene Fresnel/functional relative-power weights; vectorized SoA wavefront scheduler.',
    )
