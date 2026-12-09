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
from .scattering_ops import apply_grating_surface_soa, apply_jones_surface_soa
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
from .interactions import reflect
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
    if 'extended' in source:
        from .extended_launch import launch_arrays
        return launch_arrays(source, max_rays=max_rays)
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
        fin = np.isfinite(cand) & (cand > EPS)
        safe_cand = np.where(fin, cand, 0.0)
        u_c = lo[:, 0] + safe_cand * lk[:, 0]
        v_c = lo[:, 1] + safe_cand * lk[:, 1]
        valid = fin & (np.abs(u_c) <= hw + EPS) & (np.abs(v_c) <= hh + EPS)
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


def compile_soa_scene(model_dict: dict) -> tuple[dict, dict]:
    """Precompile physical scene once for reuse across repeated SoA boundary probes."""
    from .optical_model import physical_scene
    scene_raw = physical_scene(model_dict)
    return scene_raw, compile_scene(scene_raw)


def trace_scene_soa(model_dict: dict, *, jones_uv=None, spatial=False, capture_hits=True,
                    display_limit: int = 240, progress=None,
                    custom_src: dict = None, compiled_cache: tuple = None, probe_only: bool = False):
    """Execute full non-sequential wavefront-queue SoA ray tracing on a normalized `OpticalModel`."""
    if compiled_cache is not None:
        scene_raw, compiled = compiled_cache
    else:
        scene_raw, compiled = compile_soa_scene(model_dict)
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
    comp_surf_ids = scene_raw.get('metadata', {}).get('component_surface_ids', {})
    obj_med_def = {}
    for o in objects:
        if not o.solid:
            continue
        el = elem_by_id.get(o.id)
        mid = None
        if el:
            mid = el['parameters'].get('medium_id')
            if mid is None and el['type'] == 'interface':
                mid = el['parameters'].get('interaction', {}).get('medium_after')
        elif o.id in comp_surf_ids:
            for sid in comp_surf_ids[o.id]:
                sel = elem_by_id.get(sid)
                if sel and sel['type'] == 'interface':
                    mid = sel['parameters'].get('interaction', {}).get('medium_after')
                    if mid is not None:
                        break
        obj_med_def[o.id] = media_defs.get(mid, {'model': 'constant', 'index': o.params.get('index', 1.5)})

    src = custom_src if custom_src is not None else source_rays_soa(compiled, max_rays=max_paths)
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
    # These indices address the display history pool, independently of physical
    # source IDs. Reserve slots only for sampled rays, leaving room for their
    # reflected/diffracted descendants even with millions of source samples.
    track_ids = None
    tracked_segs = tracked_evts = None
    if keep_disp:
        tracked = np.arange(0, N0, disp_stride, dtype=np.int64)
        track_ids = np.full(N0, -1, dtype=np.int64)
        track_ids[tracked] = np.arange(len(tracked), dtype=np.int64)
        tracked_segs = [[] for _ in tracked]
        tracked_evts = [[] for _ in tracked]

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
        track_id=track_ids,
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
                row_disp = dict(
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
                )
                if launch is not None:
                    row_disp.update(coherent.snapshot(sub_state['E'][idx] if sub_state['E'] is not None else None, None))
                bucket.append(row_disp)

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

    def record_route_step(st_d, sc: int, elem_id: str, interaction_label: str,
                          k_in: np.ndarray, n_in, n_out, *, suffix_tag: str = None):
        """Atomically advance route signature, optional ray-ID suffix, coherent spatial history, and tracked display events."""
        if suffix_tag is not None:
            st_d['suffix'] = append_suffix(st_d['suffix'], suffix_tag)
        st_d['route_code'] = advance_route_codes(st_d['route_code'], sc, interaction_label)
        want_spatial = bool(spatial and st_d['spatial_evts'] is not None)
        want_disp = bool(keep_disp and st_d['track_id'] is not None)
        if want_spatial or want_disp:
            canon_sid = stage_list[sc][0]
            n_rays = len(st_d['P'])
            n_in_arr = np.broadcast_to(np.asarray(n_in, dtype=np.float64), (n_rays,))
            n_out_arr = np.broadcast_to(np.asarray(n_out, dtype=np.float64), (n_rays,))
            has_E = st_d['E'] is not None
            tids = st_d['track_id'] if want_disp else None
            for ii in range(n_rays):
                tid = int(tids[ii]) if want_disp else -1
                if not want_spatial and tid < 0:
                    continue
                ev = dict(
                    surface_id=canon_sid, element_id=elem_id,
                    position_mm=st_d['P'][ii].tolist(),
                    direction_in=k_in[ii].tolist(), direction_out=st_d['K'][ii].tolist(),
                    index_before=float(n_in_arr[ii]), index_after=float(n_out_arr[ii]),
                    accepted=True, interaction=interaction_label,
                    weight=float(st_d['W'][ii]), opl_mm=float(st_d['opl'][ii]),
                )
                if has_E:
                    ev.update(coherent.snapshot(st_d['E'][ii], None))
                if want_spatial:
                    st_d['spatial_evts'][ii].append(ev)
                if tid >= 0:
                    tracked_evts[tid].append(ev)

    def admit_child_indices(indices: np.ndarray, weights: np.ndarray, w0: np.ndarray = None) -> np.ndarray:
        """Apply optional min-weight pruning and max_paths budget admission, returning admitted subset."""
        nonlocal spawned_count, branches_used, path_limit_rejected
        if len(indices) == 0:
            return indices
        keep_idx = indices
        keep_w = weights
        if w0 is not None:
            worth = (keep_w / np.maximum(1e-300, w0)) >= min_rel_w
            if np.any(~worth):
                n_drop = int(np.sum(~worth))
                budget['truncated'] += float(np.sum(keep_w[~worth]))
                spawned_count += n_drop
                branches_used += n_drop
            keep_idx = keep_idx[worth]
            keep_w = keep_w[worth]
        if len(keep_idx) == 0:
            return keep_idx
        space = max(0, max_paths - branches_used)
        admit = min(len(keep_idx), space)
        spawned_count += len(keep_idx)
        branches_used += admit
        if admit < len(keep_idx):
            budget['truncated'] += float(np.sum(keep_w[admit:]))
            path_limit_rejected += (len(keep_idx) - admit)
        return keep_idx[:admit]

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

        soa_helpers = dict(
            subset_state=subset_state,
            admit_child_indices=admit_child_indices,
            clone_tracked=clone_tracked,
            record_route_step=record_route_step,
            record_finished_display=record_finished_display,
            push_chunk=push_chunk,
            warn=warn,
            budget=budget,
        )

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
            n1s = np.where(g_nexit_hit[m_indices] > 0.0, g_nexit_hit[m_indices], n_rate_hit[m_indices])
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
                    oi_arr = np.flatnonzero(open_m)
                    open_st = subset_state(sub_s, oi_arr)
                    record_route_step(open_st, sc, o.id, 'stop', kin_s[oi_arr], n1s[oi_arr], n1s[oi_arr])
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

                if capture_hits or spatial or keep_disp:
                    canon_sid = stage_list[sc][0]
                    for ii in range(len(m_indices)):
                        tid = int(sub_s['track_id'][ii]) if (keep_disp and sub_s['track_id'] is not None) else -1
                        need_ev = bool((spatial and sub_s['spatial_evts'] is not None) or tid >= 0)
                        snap = coherent.snapshot(sub_s['E'][ii] if sub_s['E'] is not None else None, None) if launch is not None else None
                        ev_det = None
                        if need_ev:
                            ev_det = dict(
                                surface_id=canon_sid, element_id=o.id,
                                position_mm=sub_s['P'][ii].tolist(),
                                direction_in=kin_s[ii].tolist(), direction_out=sub_s['K'][ii].tolist(),
                                index_before=float(n1s[ii]), index_after=float(n1s[ii]),
                                accepted=True, interaction='detector', weight=float(sub_s['W'][ii]),
                                opl_mm=float(sub_s['opl'][ii]),
                            )
                            if snap is not None:
                                ev_det.update(snap)
                            if tid >= 0:
                                tracked_evts[tid].append(ev_det)
                        if capture_hits or spatial:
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
                            if snap is not None:
                                h_row.update(opl_mm=(float(sub_s['opl'][ii]) if sub_s['opl_valid'][ii] else None), **snap)
                            if spatial and sub_s['spatial_evts'] is not None:
                                h_row['_spatial_history'] = sub_s['spatial_evts'][ii] + [ev_det]
                                if not p['absorb']:
                                    sub_s['spatial_evts'][ii].append(ev_det)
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
                            face_coating = st_obj.get('coating')
                            is_ideal_ar = (face_coating is not None and face_coating.get('type') == 'ideal_ar')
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
                                    R_o = np.where(bi['o']['tir'], 1.0, 0.0) if is_ideal_ar else bi['o']['R_power']
                                    R_e = np.where(bi['e']['tir'], 1.0, 0.0) if is_ideal_ar else bi['e']['R_power']
                                    T_o = 1.0 - R_o
                                    T_e = 1.0 - R_e

                                    # Orthonormal transverse eigenmode decomposition for exact energy & phase closure
                                    if sw['E'] is not None:
                                        p_inc = np.maximum(1e-300, coherent.power(sw['E']))
                                        po_raw = bi['o']['pol']
                                        pe_raw = bi['e']['pol']
                                        po_t = po_raw - np.sum(po_raw * sw['K'], axis=1, keepdims=True) * sw['K']
                                        po_t /= np.maximum(1e-30, np.linalg.norm(po_t, axis=1, keepdims=True))
                                        pe_t = pe_raw - np.sum(pe_raw * sw['K'], axis=1, keepdims=True) * sw['K']
                                        pe_t = pe_t - np.sum(pe_t * po_t, axis=1, keepdims=True) * po_t
                                        pe_n = np.linalg.norm(pe_t, axis=1, keepdims=True)
                                        pe_t = np.where(pe_n > 1e-12, pe_t / np.maximum(1e-30, pe_n), np.cross(sw['K'], po_t))
                                        amp_o = np.sum(sw['E'] * po_t, axis=1, keepdims=True)
                                        amp_e = np.sum(sw['E'] * pe_t, axis=1, keepdims=True)
                                        frac_o = np.abs(amp_o[:, 0]) ** 2 / p_inc
                                        frac_e = np.abs(amp_e[:, 0]) ** 2 / p_inc
                                        R_eff = frac_o * R_o + frac_e * R_e
                                        mode_amps = {'o': amp_o, 'e': amp_e}
                                        mode_fracs = {'o': frac_o, 'e': frac_e}
                                    else:
                                        R_eff = 0.5 * (R_o + R_e)
                                        mode_amps = None
                                        mode_fracs = {'o': np.full(len(wi), 0.5), 'e': np.full(len(wi), 0.5)}

                                    if np.any(R_eff > 0.0):
                                        if fresnel_split:
                                            has_br = np.flatnonzero(R_eff > 0.0)
                                            adm_r = admit_child_indices(has_br, sw['W'][has_br] * R_eff[has_br])
                                            if len(adm_r) > 0:
                                                r_child = subset_state(sw, adm_r)
                                                r_child['K'] = bi['reflected'][adm_r]
                                                r_child['W'] = sw['W'][adm_r] * R_eff[adm_r]
                                                r_child['track_id'] = clone_tracked(r_child['track_id'])
                                                if sw['E'] is not None:
                                                    er_raw, _ = coherent.dielectric(
                                                        sw['E'][adm_r], sw['K'][adm_r], bi['reflected'][adm_r],
                                                        sw['K'][adm_r], nw[adm_r], n1w, 0.5 * (no_v + ne_v),
                                                    )
                                                    pr_raw = coherent.power(er_raw)
                                                    r_scale = np.where(pr_raw > 1e-300, np.sqrt(r_child['W'] / np.maximum(1e-300, pr_raw)), 0.0)
                                                    r_child['E'] = er_raw * r_scale[:, None]
                                                record_route_step(r_child, sc, o.id, 'Fresnel reflection',
                                                                  sw['K'][adm_r], n1w, n1w, suffix_tag='R')
                                                push_chunk(r_child)
                                        else:
                                            budget['untraced_reflection'] += float(np.sum(sw['W'] * R_eff))

                                    # Split transmitted beam onto e-mode (cloned child) first, then o-mode (reuses parent track_id)
                                    mode_T = {'o': T_o, 'e': T_e}
                                    for mode_tag in ('e', 'o'):
                                        bm = bi[mode_tag]
                                        T_m = mode_T[mode_tag]
                                        w_all = sw['W'] * mode_fracs[mode_tag] * T_m
                                        active_m = (~bm['tir']) & (w_all > 1e-24 * np.maximum(1e-300, sw['W']))
                                        dust_m = (~bm['tir']) & (~active_m) & (w_all > 0.0)
                                        if np.any(dust_m):
                                            budget['truncated'] += float(np.sum(w_all[dust_m]))
                                        live_m = np.flatnonzero(active_m)
                                        if len(live_m) == 0:
                                            continue
                                        if mode_tag == 'e':
                                            live_m = admit_child_indices(live_m, w_all[live_m])
                                            if len(live_m) == 0:
                                                continue
                                        mc = subset_state(sw, live_m)
                                        pol_vec = bm['pol'][live_m]
                                        if mode_amps is not None:
                                            mc['E'] = np.sqrt(T_m[live_m])[:, None] * mode_amps[mode_tag][live_m] * pol_vec
                                        mc['W'] = w_all[live_m]
                                        mc['K'] = bm['s_ray'][live_m]
                                        mc['med'][:] = int(oi)
                                        mc['q_biref'] = bm['q_vec'][live_m]
                                        mc['has_q_biref'][:] = True
                                        mc['n_ray_biref'] = bm['n_ray'][live_m]
                                        if mode_tag == 'e':
                                            mc['track_id'] = clone_tracked(mc['track_id'])
                                        record_route_step(mc, sc, o.id, f'Snell_{mode_tag}',
                                                          sw['K'][live_m], n1w, bm['n_ray'][live_m],
                                                          suffix_tag=('To' if mode_tag == 'o' else 'Te'))
                                        push_chunk(mc)
                            else:
                                # Exiting birefringent crystal into ambient using exact phase wavevector q_biref!
                                ex_res = refract_from_birefringent_to_isotropic(sd['K'], sd['q_biref'], nd, ambient_n)
                                tir_ex = ex_res['tir']
                                R_ex = np.where(tir_ex, 1.0, 0.0) if is_ideal_ar else ex_res['R_power']
                                T_ex = 1.0 - R_ex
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
                                    record_route_step(se, sc, o.id, 'Snell',
                                                      sd['K'][live_ex], sd['n_ray_biref'][live_ex], ambient_n,
                                                      suffix_tag='T')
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
                                record_route_step(st_tir, sc, o.id, 'TIR', sw['K'][ti], n1_arr[ti], n1_arr[ti])
                                push_chunk(st_tir)

                            nt_i = np.flatnonzero(~tir_w)
                            if len(nt_i) == 0:
                                continue

                            # Fresnel reflected child wavefront
                            has_r = nt_i[R_v[nt_i] > 0.0]
                            if len(has_r):
                                r_weights = sw['W'][has_r] * R_v[has_r]
                                if fresnel_split:
                                    adm_i = admit_child_indices(has_r, r_weights, sw['W0'][has_r])
                                    if len(adm_i) > 0:
                                        rc_st = subset_state(sw, adm_i)
                                        rc_st['K'] = refl_k[adm_i]
                                        rc_st['W'] = sw['W'][adm_i] * R_v[adm_i]
                                        if refl_E is not None:
                                            rc_st['E'] = refl_E[adm_i]
                                        rc_st['track_id'] = clone_tracked(rc_st['track_id'])
                                        record_route_step(rc_st, sc, o.id, 'Fresnel reflection',
                                                          sw['K'][adm_i], n1_arr[adm_i], n1_arr[adm_i], suffix_tag='R')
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
                            record_route_step(tc_st, sc, o.id, 'Snell',
                                              sw['K'][nt_i], n1_arr[nt_i], n2_arr[nt_i], suffix_tag='T')
                            push_chunk(tc_st)
                continue

            # --- Splitter ---
            if typ == 'splitter':
                sc = stage_id_map[(int(oi), 0)]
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
                    accepted_ids = admit_child_indices(reflected_ids, (sub_s['W'] * R_s)[reflected_ids])
                    if len(accepted_ids) > 0:
                        sr_c = subset_state(sub_s, accepted_ids)
                        sr_c['K'] = refl_k[accepted_ids]
                        sr_c['W'] = sub_s['W'][accepted_ids] * R_s[accepted_ids]
                        if E_refl is not None:
                            sr_c['E'] = E_refl[accepted_ids]
                        sr_c['track_id'] = clone_tracked(sr_c['track_id'])
                        record_route_step(sr_c, sc, o.id, 'split R',
                                          kin_s[accepted_ids], n1s[accepted_ids], n1s[accepted_ids], suffix_tag='R')
                        push_chunk(sr_c)

                if np.any(T_s > 0.0):
                    ti = np.flatnonzero(T_s > 0.0)
                    st_c = subset_state(sub_s, ti)
                    st_c['W'] = sub_s['W'][ti] * T_s[ti]
                    if E_tran is not None:
                        st_c['E'] = E_tran[ti]
                    record_route_step(st_c, sc, o.id, 'split T',
                                      kin_s[ti], n1s[ti], n1s[ti], suffix_tag='T')
                    push_chunk(st_c)
                continue

            # --- Ideal Polarization / Zoned Jones Surface ---
            if typ == 'jones':
                sc = stage_id_map[(int(oi), 0)]
                apply_jones_surface_soa(
                    sub_s, uh, vh, kin_s, n1s,
                    o=o, sc=sc, helpers=soa_helpers,
                )
                continue

            # --- Mirror & Unified Grating (flat/curved/VLS/phase_poly/multi-order/zoned/RCWA) ---
            if typ in ('mirror', 'grating'):
                sc = stage_id_map[(int(oi), 0)]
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
                    record_route_step(sub_s, sc, o.id, 'mirror', kin_s, n1s, n1s)
                    push_chunk(sub_s)
                else:
                    apply_grating_surface_soa(
                        sub_s, nh, uh, vh, kin_s, n1s,
                        o=o, sc=sc, unique_waves=unique_waves,
                        disp_index=disp_index, helpers=soa_helpers,
                    )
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
                record_route_step(sub_s, sc, o.id, typ, kin_s, n1s, n1s)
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

    if probe_only:
        return dict(
            hits=hit_records,
            counts=dict(released=src['total_released'], received=len(hit_records),
                        path_limit_rejected=path_limit_rejected),
            warnings=warnings,
        )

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
