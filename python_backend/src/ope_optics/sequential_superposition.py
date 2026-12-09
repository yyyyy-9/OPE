"""Multi-configuration sequential wavefront superposition (vector field & legacy scalar OPL).

Extracted from `interferometry.py` to keep archive quadrature and multi-config sequential
superposition cleanly separated while preserving public re-exports in `interferometry.py`.
"""
from __future__ import annotations

import math
import numpy as np

from .polarization import (
    compute_beam_overlap,
    stokes_from_field,
    summarize_stokes,
)


def _extract_detector_frame(doc, det_sel, hits):
    """Extract global 3D detector plane frame `(origin, u_axis, v_axis, normal, source)` if available.

    Returns `None` only when neither model/detector pose metadata nor 3D hit `position_mm`
    exists (legacy synthetic 2D-only input).
    """
    from .models import rotation_xyz

    def _from_pose(pos, rot_deg, src):
        origin = np.asarray(pos, dtype=np.float64).reshape(3)
        R = rotation_xyz([float(x) for x in rot_deg])
        return dict(
            origin=origin,
            u_axis=R[:, 0].astype(np.float64),
            v_axis=R[:, 1].astype(np.float64),
            normal=R[:, 2].astype(np.float64),
            source=src,
        )

    df = doc.get('detector_frame')
    if isinstance(df, dict):
        pos = df.get('origin_mm', df.get('position_mm'))
        if pos is not None and len(pos) == 3:
            if df.get('rotation_deg') is not None:
                return _from_pose(pos, df['rotation_deg'], 'detector_frame')
            if df.get('u_axis') is not None and df.get('v_axis') is not None:
                u_ax = np.asarray(df['u_axis'], dtype=np.float64).reshape(3)
                v_ax = np.asarray(df['v_axis'], dtype=np.float64).reshape(3)
                u_n = float(np.linalg.norm(u_ax))
                v_n = float(np.linalg.norm(v_ax))
                if u_n > 1e-12 and v_n > 1e-12:
                    u_ax = u_ax / u_n
                    v_ax = v_ax / v_n
                    n_ax = np.cross(u_ax, v_ax)
                    n_n = float(np.linalg.norm(n_ax))
                    if n_n > 1e-12:
                        return dict(
                            origin=np.asarray(pos, dtype=np.float64).reshape(3),
                            u_axis=u_ax,
                            v_axis=v_ax,
                            normal=n_ax / n_n,
                            source='detector_frame',
                        )

    model = doc.get('model')
    if isinstance(model, dict):
        for el in model.get('elements') or ():
            if el.get('id') == det_sel and el.get('position_mm') is not None and el.get('rotation_deg') is not None:
                return _from_pose(el['position_mm'], el['rotation_deg'], 'model.elements')

    for det_entry in doc.get('detectors') or ():
        if det_entry.get('id') == det_sel and det_entry.get('position_mm') is not None and det_entry.get('rotation_deg') is not None:
            return _from_pose(det_entry['position_mm'], det_entry['rotation_deg'], 'detectors')

    pts3 = []
    uv2 = []
    for h in hits:
        p = h.get('position_mm')
        if p is not None and len(p) == 3:
            pts3.append([float(p[0]), float(p[1]), float(p[2])])
            if h.get('u_mm') is not None and h.get('v_mm') is not None:
                uv2.append([float(h['u_mm']), float(h['v_mm'])])
    if pts3:
        P = np.asarray(pts3, dtype=np.float64)
        if len(uv2) == len(pts3) and len(pts3) >= 3:
            A = np.column_stack([np.asarray(uv2, dtype=np.float64), np.ones(len(pts3), dtype=np.float64)])
            if np.linalg.matrix_rank(A) == 3:
                coef, _, _, _ = np.linalg.lstsq(A, P, rcond=None)
                u_ax, v_ax, orig = coef[0], coef[1], coef[2]
                res = float(np.max(np.linalg.norm(A @ coef - P, axis=1)))
                u_n = float(np.linalg.norm(u_ax))
                v_n = float(np.linalg.norm(v_ax))
                if res <= 1e-3 and abs(u_n - 1.0) <= 1e-3 and abs(v_n - 1.0) <= 1e-3 and abs(float(np.dot(u_ax, v_ax))) <= 1e-3:
                    u_ax = u_ax / u_n
                    v_ax = v_ax / v_n
                    n_ax = np.cross(u_ax, v_ax)
                    n_ax = n_ax / max(float(np.linalg.norm(n_ax)), 1e-30)
                    return dict(origin=orig, u_axis=u_ax, v_axis=v_ax, normal=n_ax, source='hits.position_mm_affine')
        if len(pts3) >= 3:
            center = np.mean(P, axis=0)
            Pc = P - center
            _, svals, vt = np.linalg.svd(Pc, full_matrices=False)
            if len(svals) == 3 and svals[1] > 1e-9 and svals[2] <= 1e-3 * max(1.0, float(svals[0])):
                u_ax = vt[0] / float(np.linalg.norm(vt[0]))
                v_ax = vt[1] / float(np.linalg.norm(vt[1]))
                n_ax = np.cross(u_ax, v_ax)
                n_ax = n_ax / max(float(np.linalg.norm(n_ax)), 1e-30)
                return dict(origin=center, u_axis=u_ax, v_axis=v_ax, normal=n_ax, source='hits.position_mm_svd')
        raise ValueError(
            f'Cannot determine a unique planar 3D detector frame from hits.position_mm for detector={det_sel!r}; '
            'include model.elements pose or detector_frame metadata.'
        )
    return None


def _interpolate_carrier_stripped_vector_field(
    pts_uv: np.ndarray,
    fields_xyz: np.ndarray,
    directions_xyz: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    lam_mm: float,
    u0_vec: np.ndarray,
    v0_vec: np.ndarray,
    *,
    n_det: float = 1.0,
    amplitude_scale: float = 1.0,
    phase_offset_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct a 3D complex electric-field density map on (v_ax, u_ax) via carrier-stripped Delaunay transport."""
    from scipy.spatial import Delaunay
    from .spatial_coherence import rasterize_carrier_triangles

    ny, nx = len(v_ax), len(u_ax)
    if len(pts_uv) < 3:
        return (
            np.zeros((ny, nx, 3), dtype=np.complex128),
            np.zeros((ny, nx), dtype=bool),
            np.zeros((ny, nx, 2), dtype=np.float64),
        )

    tri = Delaunay(pts_uv)
    simplices = tri.simplices
    tri_pts = pts_uv[simplices]
    ab = tri_pts[:, 1] - tri_pts[:, 0]
    ac = tri_pts[:, 2] - tri_pts[:, 0]
    areas = 0.5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    total_area = float(np.sum(areas))
    if total_area <= 1e-18:
        return (
            np.zeros((ny, nx, 3), dtype=np.complex128),
            np.zeros((ny, nx), dtype=bool),
            np.zeros((ny, nx, 2), dtype=np.float64),
        )

    density_scale = math.sqrt(len(pts_uv) / total_area) * float(amplitude_scale) * np.exp(1j * float(phase_offset_rad))
    vert_fields = fields_xyz * density_scale
    ku = directions_xyz @ u0_vec
    kv = directions_xyz @ v0_vec
    vert_grad = (2.0 * math.pi * float(n_det) / float(lam_mm)) * np.column_stack((ku, kv))

    return rasterize_carrier_triangles(
        pts_uv, vert_grad, vert_fields, simplices, u_ax, v_ax,
        return_gradient=True, check_overlap=False, min_det2=1e-18,
    )


def _detect_opl_only_risks(trace_docs) -> list[str]:
    """Identify optical mechanisms in trace_docs whose phase/polarization are omitted by scalar OPL-only mode."""
    reasons = []
    has_grating = False
    has_biref = False
    has_jones = False
    has_field = False
    for doc in trace_docs:
        mod = doc.get('model') if isinstance(doc, dict) else None
        if isinstance(mod, dict):
            for el in mod.get('elements') or ():
                if not el.get('enabled', True):
                    continue
                if el.get('type') == 'grating' or (el.get('type') == 'interface' and el.get('parameters', {}).get('interaction', {}).get('kind') == 'grating'):
                    has_grating = True
                if el.get('type') == 'jones':
                    has_jones = True
            for med in (mod.get('media') or {}).values():
                if isinstance(med, dict) and med.get('model') == 'birefringent':
                    has_biref = True
        for h in (doc.get('hits') or ())[:4]:
            if h.get('field') is not None:
                has_field = True
                break
    if has_grating:
        reasons.append('grating groove translation/diffraction phase (-m*G*dx)')
    if has_biref:
        reasons.append('birefringent o/e eigen-polarization and retardance')
    if has_jones:
        reasons.append('local Jones polarization/retardance operator')
    if has_field and not reasons:
        reasons.append('traced vector polarization state and interface/coating Fresnel phase')
    return reasons


def combine_sequential_wavefronts(
    trace_docs,
    *,
    amplitudes=None,
    phase_offsets_rad=None,
    detector_id=None,
    field_id=None,
    wavelength_nm=None,
    grid_size=128,
    u_bounds_mm=None,
    v_bounds_mm=None,
    remove_mean_tilt=False,
    mode='opl',
    aperture_mode='intersection',
    analyzer_angles_deg=None,
):
    """Pure post-processing coherent superposition of multiple sequential configurations on a shared physical (u, v) plane.

    Modes:
      - `mode='opl'` (default, legacy scalar OPL): U_total = sum_k A_k * exp(i * (2*pi*OPL_k/lam + delta_k)).
        Explicitly warns if inputs contain gratings, birefringent media, or traced complex fields.
      - `mode='field'`: exact 3D complex vector superposition E_total = sum_k A_k * exp(i*delta_k) * E_k(u, v)
        reconstructed from traced `hit['field']` with carrier-stripped Delaunay transport — preserving grating
        translation phase (-m*G*dx), reflection/coating phases, and vector polarization (plus Stokes & overlap Gamma_ij).
      - `mode='auto'`: uses `'field'` when all matched hits carry traced `field`, otherwise `'opl'`.

    Aperture integration modes:
      - `aperture_mode='intersection'` (default): evaluates on pixels illuminated by ALL configurations (common-pupil OPD).
      - `aperture_mode='union'`: integrates over the full illuminated/receiver window, keeping each arm's self-power P_k
        even where arms are laterally sheared or completely separated (essential for realistic receiver power & overlap).
    """
    from scipy.interpolate import LinearNDInterpolator
    from .interferometry import analyze_interferogram

    if not trace_docs or len(trace_docs) < 2:
        raise ValueError('combine_sequential_wavefronts requires at least 2 sequential trace results')
    m_mode = str(mode).strip().lower()
    if m_mode not in ('opl', 'field', 'auto'):
        raise ValueError(f"Unsupported superposition mode {mode!r}; choose 'opl', 'field', or 'auto'")
    ap_mode = str(aperture_mode).strip().lower()
    if ap_mode not in ('intersection', 'union'):
        raise ValueError(f"Unsupported aperture_mode {aperture_mode!r}; choose 'intersection' or 'union'")
    n_cfg = len(trace_docs)
    amps = [1.0] * n_cfg if amplitudes is None else [float(a) for a in amplitudes]
    phases = [0.0] * n_cfg if phase_offsets_rad is None else [float(p) for p in phase_offsets_rad]
    if len(amps) != n_cfg or len(phases) != n_cfg:
        raise ValueError('amplitudes and phase_offsets_rad must match length of trace_docs')

    cfg_groups = []
    cfg_frames = []
    cfg_det_ids = []
    common_keys = None
    for ci, doc in enumerate(trace_docs):
        hits = doc.get('hits') or []
        if not hits:
            raise ValueError(f'trace_docs[{ci}] has no detector hits; trace with detail="hits" or "full"')
        det_sel = detector_id or doc.get('selected_detector_id') or hits[0].get('detector_id')
        gmap = {}
        matched_hits = []
        for h in hits:
            if det_sel is not None and h.get('detector_id') != det_sel:
                continue
            if h.get('opl_mm') is None:
                continue
            lam_h = round(float(h['wavelength_nm']), 6)
            fid_h = str(h.get('field_id', 'field_0'))
            if wavelength_nm is not None and abs(lam_h - float(wavelength_nm)) > 1e-4:
                continue
            if field_id is not None and fid_h != str(field_id):
                continue
            gmap.setdefault((lam_h, fid_h), []).append(h)
            matched_hits.append(h)
        if not gmap:
            raise ValueError(f'trace_docs[{ci}] has no matching hits with opl_mm for detector={det_sel!r}, field={field_id!r}, wavelength_nm={wavelength_nm!r}')
        cfg_groups.append(gmap)
        cfg_det_ids.append(det_sel)
        cfg_frames.append(_extract_detector_frame(doc, det_sel, matched_hits))
        keys_set = set(gmap.keys())
        common_keys = keys_set if common_keys is None else (common_keys & keys_set)

    if not common_keys:
        raise ValueError('No shared (wavelength_nm, field_id) pairs across all trace_docs')
    sorted_keys = sorted(common_keys)

    all_have_field = all(
        all(h.get('field') is not None for h in cfg_groups[ci][key])
        for ci in range(n_cfg) for key in sorted_keys
    )
    resolved_mode = 'field' if (m_mode == 'field' or (m_mode == 'auto' and all_have_field)) else 'opl'
    if resolved_mode == 'field' and not all_have_field:
        raise ValueError("mode='field' requires all trace_docs to be traced with polarized jones_uv so hits carry 'field'")

    top_warnings = []
    if resolved_mode == 'opl':
        risks = _detect_opl_only_risks(trace_docs)
        if risks:
            top_warnings.append(
                'mode="opl" reconstructs scalar phase from geometric opl_mm + manual phase_offsets_rad only and ignores: '
                + '; '.join(risks) + '. Pass mode="field" to combine traced 3D complex electric fields directly.'
            )

    has_any_frame = any(fr is not None for fr in cfg_frames)
    has_all_frames = all(fr is not None for fr in cfg_frames)
    if has_any_frame and not has_all_frames:
        missing_idx = [ci for ci, fr in enumerate(cfg_frames) if fr is None]
        raise ValueError(
            f'Mixed 3D detector frame metadata and local-only hits across trace_docs (missing 3D frame on indices {missing_idx}); '
            'all configurations must provide verifiable 3D detector coordinates.'
        )

    frame_checks = []
    ref_frame_out = None
    det_frame_mat = np.eye(3, dtype=np.float64)
    if has_all_frames:
        ref_fr = cfg_frames[0]
        o0, u0, v0, n0 = ref_fr['origin'], ref_fr['u_axis'], ref_fr['v_axis'], ref_fr['normal']
        det_frame_mat = np.column_stack((u0, v0, n0))
        ref_frame_out = dict(
            origin_mm=[round(float(x), 9) for x in o0],
            u_axis=[round(float(x), 9) for x in u0],
            v_axis=[round(float(x), 9) for x in v0],
            normal=[round(float(x), 9) for x in n0],
            source=ref_fr['source'],
        )
        for ci, fr in enumerate(cfg_frames):
            cos_n = float(np.clip(abs(float(np.dot(fr['normal'], n0))), 0.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_n))
            d_orig = fr['origin'] - o0
            axial_mm = abs(float(np.dot(d_orig, n0)))
            lateral_mm = float(np.linalg.norm(d_orig - float(np.dot(d_orig, n0)) * n0))
            if ang_deg > 1e-3:
                raise ValueError(
                    f'trace_docs[{ci}] detector {cfg_det_ids[ci]!r} plane normal differs from trace_docs[0] '
                    f'by {ang_deg:.6f} deg (> 0.001 deg); cross-config wavefront superposition requires coplanar detectors.'
                )
            if axial_mm > 1e-4:
                raise ValueError(
                    f'trace_docs[{ci}] detector {cfg_det_ids[ci]!r} plane is axially offset from trace_docs[0] '
                    f'by {axial_mm:.6f} mm (> 1e-4 mm); cross-config wavefront superposition requires a shared observation plane.'
                )
            frame_checks.append(dict(
                config_index=ci,
                detector_id=cfg_det_ids[ci],
                source=fr['source'],
                normal_angle_deg=round(ang_deg, 6),
                axial_offset_mm=round(axial_mm, 6),
                lateral_origin_shift_mm=round(lateral_mm, 6),
            ))
    else:
        u0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def _hit_shared_uv(ci, h):
        if not has_all_frames:
            return float(h['u_mm']), float(h['v_mm'])
        fr = cfg_frames[ci]
        p3_raw = h.get('position_mm')
        if p3_raw is not None and len(p3_raw) == 3:
            p3 = np.asarray(p3_raw, dtype=np.float64)
        else:
            p3 = fr['origin'] + float(h['u_mm']) * fr['u_axis'] + float(h['v_mm']) * fr['v_axis']
        dp = p3 - o0
        plane_res = abs(float(np.dot(dp, n0)))
        if plane_res > 1e-3:
            raise ValueError(
                f'trace_docs[{ci}] hit {h.get("ray_id")!r} lies {plane_res:.6f} mm off the shared observation plane (> 1e-3 mm).'
            )
        return float(np.dot(dp, u0)), float(np.dot(dp, v0))

    cfg_uv_cache = []
    all_u = []
    all_v = []
    for ci, gmap in enumerate(cfg_groups):
        uv_map = {}
        for key in sorted_keys:
            pts = np.asarray([_hit_shared_uv(ci, h) for h in gmap[key]], dtype=np.float64)
            uv_map[key] = pts
            all_u.extend(pts[:, 0].tolist())
            all_v.extend(pts[:, 1].tolist())
        cfg_uv_cache.append(uv_map)

    u_min, u_max = (float(u_bounds_mm[0]), float(u_bounds_mm[1])) if u_bounds_mm is not None else (min(all_u), max(all_u))
    v_min, v_max = (float(v_bounds_mm[0]), float(v_bounds_mm[1])) if v_bounds_mm is not None else (min(all_v), max(all_v))
    if u_max <= u_min or v_max <= v_min:
        raise ValueError('Invalid physical (u, v) evaluation window for wavefront superposition')

    n_g = max(8, int(grid_size))
    u_ax = np.linspace(u_min, u_max, n_g, dtype=np.float64)
    v_ax = np.linspace(v_min, v_max, n_g, dtype=np.float64)
    uu, vv = np.meshgrid(u_ax, v_ax)
    du = float(u_ax[1] - u_ax[0])
    dv = float(v_ax[1] - v_ax[0])
    wu_1d = np.full(n_g, du, dtype=np.float64)
    wv_1d = np.full(n_g, dv, dtype=np.float64)
    wu_1d[0] *= 0.5
    wu_1d[-1] *= 0.5
    wv_1d[0] *= 0.5
    wv_1d[-1] *= 0.5
    trap_weights = wv_1d[:, None] * wu_1d[None, :]

    per_mode = []
    incoherent_sum = np.zeros((n_g, n_g), dtype=np.float64)
    incoherent_mask = np.zeros((n_g, n_g), dtype=bool)
    by_wave_accum = {}

    for lam_nm, fid in sorted_keys:
        lam_mm = lam_nm * 1e-6
        opl_grids = []
        arm_masks = []
        valid_common = np.ones((n_g, n_g), dtype=bool)
        valid_union = np.zeros((n_g, n_g), dtype=bool)
        for ci, gmap in enumerate(cfg_groups):
            hs = gmap[(lam_nm, fid)]
            pts = cfg_uv_cache[ci][(lam_nm, fid)]
            opls = np.asarray([float(h['opl_mm']) for h in hs], dtype=np.float64)
            og = LinearNDInterpolator(pts, opls, fill_value=np.nan)(uu, vv)
            m_ci = np.isfinite(og)
            arm_masks.append(m_ci)
            valid_common &= m_ci
            valid_union |= m_ci
            opl_grids.append(og)

        eval_mask = valid_union if ap_mode == 'union' else valid_common
        if not np.any(eval_mask):
            per_mode.append(dict(
                wavelength_nm=lam_nm, field_id=fid, valid_pixels=0, common_pixels=0,
                warning='No overlapping physical (u, v) footprint across configurations',
            ))
            continue

        if resolved_mode == 'field':
            arm_fields = []
            arm_grads = []
            field_masks = []
            mean_opls = []
            for ci, gmap in enumerate(cfg_groups):
                hs = gmap[(lam_nm, fid)]
                pts = cfg_uv_cache[ci][(lam_nm, fid)]
                e_hits = np.asarray(
                    [np.asarray(h['field']['re'], dtype=np.float64) + 1j * np.asarray(h['field']['im'], dtype=np.float64) for h in hs],
                    dtype=np.complex128,
                )
                k_hits = np.asarray([h['direction'] for h in hs], dtype=np.float64)
                n_det = 1.0
                mod_ci = trace_docs[ci].get('model') if isinstance(trace_docs[ci], dict) else None
                if isinstance(mod_ci, dict):
                    env_id = (mod_ci.get('environment') or {}).get('medium_id')
                    env_med = (mod_ci.get('media') or {}).get(env_id)
                    if isinstance(env_med, dict) and env_med.get('index') is not None:
                        n_det = float(env_med['index'])
                e_grid, f_cov, g_grid = _interpolate_carrier_stripped_vector_field(
                    pts, e_hits, k_hits, u_ax, v_ax, lam_mm, u0, v0,
                    n_det=n_det, amplitude_scale=amps[ci], phase_offset_rad=phases[ci],
                )
                arm_fields.append(e_grid)
                arm_grads.append(g_grid)
                field_masks.append(f_cov)
                m_ref = valid_common if np.any(valid_common) else f_cov
                mean_opls.append(float(np.mean(opl_grids[ci][m_ref])) if np.any(m_ref) else float(np.mean([h['opl_mm'] for h in hs])))

            common_f = np.logical_and.reduce(field_masks)
            union_f = np.logical_or.reduce(field_masks)
            eval_mask = union_f if ap_mode == 'union' else common_f
            if not np.any(eval_mask):
                per_mode.append(dict(
                    wavelength_nm=lam_nm, field_id=fid, valid_pixels=0, common_pixels=0,
                    warning='No illuminated physical (u, v) footprint across configurations',
                ))
                continue

            max_fringe_per_px = 0.0
            for a_i in range(n_cfg):
                for b_i in range(a_i + 1, n_cfg):
                    ov_ab = field_masks[a_i] & field_masks[b_i] & eval_mask
                    if np.any(ov_ab):
                        dg = arm_grads[b_i][ov_ab] - arm_grads[a_i][ov_ab]
                        fu_px = np.abs(dg[:, 0]) * du / (2.0 * math.pi)
                        fv_px = np.abs(dg[:, 1]) * dv / (2.0 * math.pi)
                        max_fringe_per_px = max(max_fringe_per_px, float(np.max(np.hypot(fu_px, fv_px))))
            aliasing_risk = bool(max_fringe_per_px > 0.45)

            eval_arms = [np.where(eval_mask[..., None], ef, 0.0 + 0.0j) for ef in arm_fields]
            eval_arm_masks = [fm & eval_mask for fm in field_masks]
            field_sum_vec = sum(eval_arms)
            intensity = np.where(eval_mask, np.sum(field_sum_vec.real ** 2 + field_sum_vec.imag ** 2, axis=-1), 0.0)
            stokes_map = np.where(eval_mask[..., None], stokes_from_field(field_sum_vec, detector_frame=det_frame_mat), 0.0)
            pol_summary = summarize_stokes(stokes_map, mask=eval_mask, interior_mask=(common_f if int(np.sum(common_f)) >= 2 else None))
            overlap = compute_beam_overlap(
                eval_arms, eval_arm_masks,
                u_mm=u_ax, v_mm=v_ax,
                cell_weights=trap_weights,
                labels=[f'config_{ci}' for ci in range(n_cfg)],
                detector_frame=det_frame_mat,
                analyzer_angles_deg=analyzer_angles_deg,
            )
            stats = analyze_interferogram(
                intensity, valid_mask=eval_mask, u_mm=u_ax, v_mm=v_ax,
                interior_mask=(common_f if int(np.sum(common_f)) >= 4 else None),
            )
            incoherent_sum += intensity
            incoherent_mask |= eval_mask
            w_acc = by_wave_accum.setdefault(lam_nm, [np.zeros((n_g, n_g), dtype=np.float64), np.zeros((n_g, n_g), dtype=bool), 0])
            w_acc[0] += intensity
            w_acc[1] |= eval_mask
            w_acc[2] += 1

            per_mode.append(dict(
                wavelength_nm=lam_nm,
                field_id=fid,
                phase_source='vector_field',
                aperture_mode=ap_mode,
                valid_pixels=int(np.sum(eval_mask)),
                common_pixels=int(np.sum(common_f)),
                mean_opl_mm=mean_opls,
                relative_opl_mm=[round(m - mean_opls[0], 6) for m in mean_opls],
                max_fringes_per_pixel=round(max_fringe_per_px, 4),
                aliasing_risk=aliasing_risk,
                aliasing_hint=(
                    f'Fringe density ({max_fringe_per_px:.2f} cycles/pixel) exceeds Nyquist (0.5 cycles/pixel); '
                    'zoom into a smaller u_bounds_mm/v_bounds_mm ROI or increase grid_size.'
                    if aliasing_risk else None
                ),
                tilt_removed_slope=None,
                intensity=intensity,
                field_vector=field_sum_vec,
                stokes=stokes_map,
                valid_mask=eval_mask,
                common_mask=common_f,
                interferogram=stats,
                polarization=pol_summary,
                overlap=overlap,
            ))
            continue

        # Scalar OPL superposition mode (legacy compatible)
        tilt_removed_slope = None
        if remove_mean_tilt and int(np.sum(valid_common)) >= 4:
            A_mat = np.column_stack([uu[valid_common], vv[valid_common], np.ones(int(np.sum(valid_common)))])
            coef0, _, _, _ = np.linalg.lstsq(A_mat, opl_grids[0][valid_common], rcond=None)
            base_plane = coef0[0] * uu + coef0[1] * vv + coef0[2]
            tilt_removed_slope = [float(coef0[0]), float(coef0[1])]
            eval_opls = [og - base_plane for og in opl_grids]
        else:
            eval_opls = opl_grids

        max_fringe_per_px = 0.0
        for a_i in range(n_cfg):
            for b_i in range(a_i + 1, n_cfg):
                ov_ab = arm_masks[a_i] & arm_masks[b_i] & eval_mask
                if np.any(ov_ab):
                    diff_opl = np.where(ov_ab, eval_opls[b_i] - eval_opls[a_i], np.nan)
                    d_u = np.abs(np.diff(diff_opl, axis=1)) / lam_mm
                    d_v = np.abs(np.diff(diff_opl, axis=0)) / lam_mm
                    fu = float(np.nanmax(d_u)) if np.any(np.isfinite(d_u)) else 0.0
                    fv = float(np.nanmax(d_v)) if np.any(np.isfinite(d_v)) else 0.0
                    max_fringe_per_px = max(max_fringe_per_px, math.hypot(fu, fv))
        aliasing_risk = bool(max_fringe_per_px > 0.45)

        field_sum = np.zeros((n_g, n_g), dtype=np.complex128)
        scalar_arms_3d = []
        mean_opls = []
        for ci in range(n_cfg):
            m_ci = arm_masks[ci] & eval_mask
            mean_opls.append(float(np.mean(opl_grids[ci][m_ci])) if np.any(m_ci) else float(np.nanmean(opl_grids[ci])))
            cycles = np.where(m_ci, eval_opls[ci] / lam_mm, 0.0)
            frac_cycles = cycles - np.floor(cycles)
            ph = 2.0 * math.pi * frac_cycles + phases[ci]
            arm_c = np.where(m_ci, amps[ci] * np.exp(1j * ph), 0.0 + 0.0j)
            field_sum += arm_c
            e3 = np.zeros((n_g, n_g, 3), dtype=np.complex128)
            e3[..., 0] = arm_c
            scalar_arms_3d.append(e3)

        intensity = np.where(eval_mask, np.abs(field_sum) ** 2, 0.0)
        overlap_opl = compute_beam_overlap(
            scalar_arms_3d,
            [m & eval_mask for m in arm_masks],
            u_mm=u_ax, v_mm=v_ax,
            cell_weights=trap_weights,
            labels=[f'config_{ci}' for ci in range(n_cfg)],
        )
        stats = analyze_interferogram(
            intensity, valid_mask=eval_mask, u_mm=u_ax, v_mm=v_ax,
            interior_mask=(valid_common if int(np.sum(valid_common)) >= 4 else None),
        )
        incoherent_sum += intensity
        incoherent_mask |= eval_mask
        w_acc = by_wave_accum.setdefault(lam_nm, [np.zeros((n_g, n_g), dtype=np.float64), np.zeros((n_g, n_g), dtype=bool), 0])
        w_acc[0] += intensity
        w_acc[1] |= eval_mask
        w_acc[2] += 1

        per_mode.append(dict(
            wavelength_nm=lam_nm,
            field_id=fid,
            phase_source='opl_only',
            aperture_mode=ap_mode,
            valid_pixels=int(np.sum(eval_mask)),
            common_pixels=int(np.sum(valid_common)),
            mean_opl_mm=mean_opls,
            relative_opl_mm=[round(m - mean_opls[0], 6) for m in mean_opls],
            max_fringes_per_pixel=round(max_fringe_per_px, 4),
            aliasing_risk=aliasing_risk,
            aliasing_hint=(
                f'Fringe density ({max_fringe_per_px:.2f} cycles/pixel) exceeds Nyquist (0.5 cycles/pixel); '
                'zoom into a smaller u_bounds_mm/v_bounds_mm ROI or increase grid_size.'
                if aliasing_risk else None
            ),
            tilt_removed_slope=tilt_removed_slope,
            intensity=intensity,
            valid_mask=eval_mask,
            common_mask=valid_common,
            interferogram=stats,
            overlap=overlap_opl,
        ))

    n_modes = max(1, len([m for m in per_mode if m.get('valid_pixels', 0) > 0]))
    incoherent_avg = incoherent_sum / n_modes
    comb_stats = analyze_interferogram(incoherent_avg, valid_mask=incoherent_mask, u_mm=u_ax, v_mm=v_ax) if np.any(incoherent_mask) else None
    wave_stack_waves = sorted(by_wave_accum.keys())
    wave_stack_imgs = np.stack([by_wave_accum[w][0] / max(1, by_wave_accum[w][2]) for w in wave_stack_waves], axis=0) if wave_stack_waves else np.zeros((0, n_g, n_g))

    return dict(
        schema='ope-sequential-wavefront-superposition-v1',
        mode=resolved_mode,
        phase_source='vector_field' if resolved_mode == 'field' else 'opl_only',
        aperture_mode=ap_mode,
        warnings=top_warnings,
        configs_count=n_cfg,
        amplitudes=amps,
        phase_offsets_rad=phases,
        detector_frame_verified=bool(has_all_frames),
        reference_frame=ref_frame_out,
        per_config_frame_checks=frame_checks,
        u_mm=u_ax,
        v_mm=v_ax,
        du_mm=du,
        dv_mm=dv,
        per_mode=per_mode,
        incoherent_combined_intensity=incoherent_avg,
        incoherent_valid_mask=incoherent_mask,
        incoherent_summary=comb_stats,
        wavelengths_nm=wave_stack_waves,
        wavelength_intensity_stack=wave_stack_imgs,
    )
