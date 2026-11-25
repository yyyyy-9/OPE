"""Unified Geometric Field Tracing & Multi-Channel Operator Resolver.

Bridges polarized geometric ray-tube transport (`spatial_coherence.py`) with
arbitrary-plane Angular Spectrum Rearrangement (`asr_diffraction.py`) and
semi-analytical through-caustic diffraction:

1. Decomposes multi-path optical traces into coherent route channels.
2. Tracks topological Maslov / Gouy phase indices across upstream internal relay foci.
3. Automatically diagnoses per-channel caustics, detector obliquity, and aperture-edge
   Fresnel numbers to select between:
   - `geometric_tube_3d`: general 3D oblique ray-tube vector transport (lifting the 0.1 rad cap),
   - `semi_analytical_focus`: pilot-phase-peeled Collins/Talanov propagation across caustics,
   - `debye_vector_asr`: non-paraxial real-pupil Debye-ASR onto arbitrary tilted focal planes,
   - `vector_asr`: full-3D Maxwell ASR between arbitrary tilted planes with edge diffraction.
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.spatial import Delaunay

from .asr_diffraction import (
    TAU,
    _rearrange_and_project,
    grid_axes,
    make_frame,
    propagate_semi_analytical,
    propagate_vector_asr,
)
from .coherent import power as field_power, propagate as propagate_phasor
from .models import rotation_xyz
from .nonsequential import source_rays
from .spatial_coherence import (
    Camera,
    GAUSS_NODES,
    GAUSS_WEIGHTS,
    _cross2,
    _mesh,
    _route_label,
    _stats,
    coherent_truncation_audit,
)


def _flexible_launch_samples(source: dict):
    """Extract launch metadata and cell areas for both collimated grids and general/point sources."""
    groups = defaultdict(list)
    for ray in source_rays({'scene': {'source': source}}):
        groups[(ray.get('field_id', 'field_0'), ray['lambda_nm'])].append(ray)
    frame = rotation_xyz(source['rotation'])
    is_finite_grid = (
        source['kind'] == 'finite'
        and source.get('sampling', 'grid') == 'grid'
        and min(source.get('samples_x', 1), source.get('samples_y', 1)) >= 3
    )
    samples = {}
    if is_finite_grid:
        dimensions = np.array([source['width_mm'], source['height_mm']], dtype=float)
        shape = np.array([source['samples_x'], source['samples_y']], dtype=int)
        rectangle = source['shape'] == 'rectangle'
        step = dimensions / np.maximum(shape - 1 if rectangle else shape - (shape % 2), 1)
        area = float(dimensions.prod() * (1.0 if rectangle else math.pi / 4.0))
        cell_area = float(step.prod())
        for rays in groups.values():
            total_w = sum(r['weight'] for r in rays)
            density = total_w / max(area, 1e-30)
            origin = np.asarray(rays[0]['p'], dtype=float)
            for r in rays:
                disp = np.asarray(r['p'], dtype=float) - origin
                xy = disp @ frame[:, :2]
                idx = tuple(np.rint(xy / step).astype(int))
                eik = float(np.asarray(r['k'], dtype=float) @ disp)
                samples[r['source_id']] = dict(
                    grid_idx=idx,
                    coord2d=xy,
                    p=np.asarray(r['p'], dtype=float),
                    k=np.asarray(r['k'], dtype=float),
                    launch_eikonal=eik,
                    amp_scale=math.sqrt(density / max(r['weight'], 1e-30)),
                    weight=float(r['weight']),
                )
        return samples, cell_area, True

    # Point source or non-grid sampling: parametrize by transverse launch direction cosines (u, v)
    for rays in groups.values():
        ks = np.asarray([r['k'] for r in rays], dtype=float) @ frame
        uvs = ks[:, :2]
        span_u = max(float(np.ptp(uvs[:, 0])), 1e-6)
        span_v = max(float(np.ptp(uvs[:, 1])), 1e-6)
        approx_cell = (span_u * span_v) / max(len(rays), 1)
        for r, uv in zip(rays, uvs):
            samples[r['source_id']] = dict(
                grid_idx=None,
                coord2d=uv,
                p=np.asarray(r['p'], dtype=float),
                k=np.asarray(r['k'], dtype=float),
                launch_eikonal=0.0,
                amp_scale=1.0 / math.sqrt(max(approx_cell, 1e-30)),
                weight=float(r['weight']),
            )
    return samples, approx_cell, False


def _build_triangulation(launch_entries: list[dict], is_grid: bool) -> np.ndarray:
    if is_grid:
        indices = {entry['grid_idx']: i for i, entry in enumerate(launch_entries)}
        if len(indices) == len(launch_entries):
            try:
                return _mesh(indices)
            except ValueError:
                pass
    pts = np.asarray([entry['coord2d'] for entry in launch_entries], dtype=float)
    if len(pts) < 4:
        raise ValueError('Field tracing requires at least 4 non-collinear rays per active route')
    tri = Delaunay(pts)
    return tri.simplices


def _segment_maslov_and_caustic(prev_pts: np.ndarray, curr_pts: np.ndarray, dirs: np.ndarray, triangles: np.ndarray):
    """Analyze one ray-tube propagation segment for focal-line crossings (Maslov index 0, 1, or 2)
    and check whether a caustic sits at the segment endpoint.
    """
    p3 = prev_pts[triangles]   # (T, 3, 3)
    c3 = curr_pts[triangles]   # (T, 3, 3)
    k_mean = dirs[triangles].mean(axis=1)
    k_mean /= np.maximum(np.linalg.norm(k_mean, axis=1, keepdims=True), 1e-15)

    # Orthonormal transverse basis per triangle
    ref = np.where(np.abs(k_mean[:, :1]) < 0.8, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    e1 = np.cross(k_mean, ref)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-15)
    e2 = np.cross(k_mean, e1)

    dp = p3[:, 1:, :] - p3[:, :1, :]   # (T, 2, 3)
    dc = c3[:, 1:, :] - c3[:, :1, :]   # (T, 2, 3)

    P0 = np.stack((np.einsum('tij,tj->ti', dp, e1), np.einsum('tij,tj->ti', dp, e2)), axis=-1)  # (T, 2, 2)
    P1 = np.stack((np.einsum('tij,tj->ti', dc, e1), np.einsum('tij,tj->ti', dc, e2)), axis=-1)  # (T, 2, 2)
    det0 = P0[:, 0, 0] * P0[:, 1, 1] - P0[:, 0, 1] * P0[:, 1, 0]
    det1 = P1[:, 0, 0] * P1[:, 1, 1] - P1[:, 0, 1] * P1[:, 1, 0]

    scale_area = np.maximum(np.abs(det0), np.abs(det1))
    endpoint_singular = bool(np.any(np.abs(det1) <= np.maximum(scale_area * 0.03, 1e-18)))

    # Count eigenvalues of A = (P0 - P1) @ inv(P0) in (1 - tol, inf): each real eigenvalue >= 1 is a focal crossing
    valid0 = np.abs(det0) > 1e-20
    if not np.any(valid0):
        return True, True, 0
    Q = P1[valid0] - P0[valid0]
    P0_v = P0[valid0]
    inv_det = 1.0 / det0[valid0]
    inv_P0 = np.empty_like(P0_v)
    inv_P0[:, 0, 0] = P0_v[:, 1, 1] * inv_det
    inv_P0[:, 0, 1] = -P0_v[:, 0, 1] * inv_det
    inv_P0[:, 1, 0] = -P0_v[:, 1, 0] * inv_det
    inv_P0[:, 1, 1] = P0_v[:, 0, 0] * inv_det
    A = -np.einsum('tij,tjk->tik', Q, inv_P0)
    tr = A[:, 0, 0] + A[:, 1, 1]
    dt = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    disc = tr * tr - 4.0 * dt
    # Real eigenvalues when disc >= -1e-9
    real_mask = disc >= -1e-9 * np.maximum(1.0, tr * tr)
    sqrt_d = np.sqrt(np.maximum(0.0, disc))
    lam1 = 0.5 * (tr + sqrt_d)
    lam2 = 0.5 * (tr - sqrt_d)
    near_end = bool(np.any(real_mask & ((np.abs(lam1 - 1.0) < 0.12) | (np.abs(lam2 - 1.0) < 0.12))))
    crossings = (real_mask & (lam1 > 1.0 + 1e-6)).astype(int) + (real_mask & (lam2 > 1.0 + 1e-6)).astype(int)
    interior_caustic = bool(np.any(crossings > 0) or near_end or endpoint_singular or (det1.min() * det1.max() < 0))
    median_maslov = int(np.median(crossings)) if crossings.size else 0
    return interior_caustic, (near_end or endpoint_singular), median_maslov


def diagnose_channel(hits: list[dict], launch_entries: list[dict], triangles: np.ndarray,
                     camera: Camera, wave_nm: float, total_source_rays: int) -> dict:
    """Inspect ray-tube topology, Fresnel number, and detector incidence to select optimal solver."""
    histories = [h['_spatial_history'] for h in hits]
    n_events = len(histories[0])
    prev = np.asarray([e['p'] for e in launch_entries], dtype=float)

    upstream_maslov = 0
    final_caustic = False
    upstream_endpoint_bad = False

    for step_idx in range(n_events):
        curr = np.asarray([path[step_idx]['position_mm'] for path in histories], dtype=float)
        dirs = np.asarray([path[step_idx]['direction_in'] for path in histories], dtype=float)
        has_c, end_bad, m_idx = _segment_maslov_and_caustic(prev, curr, dirs, triangles)
        if step_idx < n_events - 1:
            upstream_maslov += m_idx
            if end_bad:
                upstream_endpoint_bad = True
        else:
            final_caustic = has_c
            drift_vec = curr - prev
            drift_mm = float(np.mean(np.linalg.norm(drift_vec, axis=1)))
        prev = curr

    uv = np.asarray([[h['u_mm'], h['v_mm']] for h in hits], dtype=float)
    tri_uv = uv[triangles]
    area = _cross2(tri_uv[:, 1] - tri_uv[:, 0], tri_uv[:, 2] - tri_uv[:, 0])
    detector_folded = bool(np.any(np.abs(area) < 1e-16) or (area.min() * area.max() <= 0))

    k_cam = np.asarray([h['direction'] for h in hits], dtype=float) @ camera.frame
    cos_inc = np.abs(k_cam[:, 2])
    max_inc_rad = float(np.arccos(np.clip(np.min(cos_inc), 0.0, 1.0)))

    # Estimate pre-detector beam radius and Fresnel number on final free-space drift
    if n_events >= 2:
        p_exit = np.asarray([path[-2]['position_mm'] for path in histories], dtype=float)
    else:
        p_exit = np.asarray([e['p'] for e in launch_entries], dtype=float)
    span_exit = np.ptp(p_exit, axis=0)
    a_eff = max(0.5 * float(np.hypot(*np.sort(span_exit)[-2:])), 1e-4)
    n_out = float(histories[0][-1]['index_before'])
    lam_mm = wave_nm * 1e-6 / max(n_out, 1.0)
    fresnel_num = (a_eff * a_eff) / max(lam_mm * max(drift_mm, 1e-9), 1e-15)
    clipped = len(hits) < total_source_rays

    # Check intra-triangle residual phase curvature on detector if geometric tube were used
    phase_undersampled = False
    if not final_caustic and not detector_folded:
        grad = (TAU / (wave_nm * 1e-6)) * n_out * k_cam[:, :2]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            l_idx, r_idx = triangles[:, a], triangles[:, b]
            curv = np.linalg.norm(grad[r_idx] - grad[l_idx], axis=1) * np.linalg.norm(uv[r_idx] - uv[l_idx], axis=1)
            if np.any(curv > 0.75 * math.pi):
                phase_undersampled = True
                break

    return dict(
        n_events=n_events,
        upstream_maslov=upstream_maslov,
        upstream_endpoint_bad=upstream_endpoint_bad,
        final_caustic=final_caustic,
        detector_folded=detector_folded,
        phase_undersampled=phase_undersampled,
        max_incidence_rad=max_inc_rad,
        max_incidence_deg=math.degrees(max_inc_rad),
        drift_mm=drift_mm,
        beam_radius_mm=a_eff,
        fresnel_number=fresnel_num,
        aperture_clipped=clipped,
        n_out=n_out,
    )


class GeometricTube3D:
    """General 3D oblique ray-tube coherent branch (lifts the 0.1 rad incidence cap and applies Maslov phase)."""

    def __init__(self, uv, gradient, field, triangles, jacobian, side):
        self.uv = uv
        self.gradient = gradient
        self.field = field
        self.triangles = triangles
        self.jacobian = jacobian
        self.side = side

    @classmethod
    def prepare(cls, hits: list[dict], launch_entries: list[dict], cell_area: float,
                camera: Camera, wave_nm: float, upstream_maslov: int = 0):
        triangles = _build_triangulation(launch_entries, all(e['grid_idx'] is not None for e in launch_entries))
        histories = [h['_spatial_history'] for h in hits]
        uv = np.asarray([[h['u_mm'], h['v_mm']] for h in hits], dtype=float)
        tri_uv = uv[triangles]
        area = _cross2(tri_uv[:, 1] - tri_uv[:, 0], tri_uv[:, 2] - tri_uv[:, 0])
        if np.any(np.abs(area) <= 1e-18) or (area.min() * area.max() <= 0):
            raise ValueError('Folded ray-tube footprint on detector')
        k = np.asarray([h['direction'] for h in hits], dtype=float) @ camera.frame
        if k[:, 2].min() * k[:, 2].max() <= 0 or np.any(np.abs(k[:, 2]) < 0.02):
            raise ValueError('Grazing or opposite-sided incidence on detector')
        n_in = np.asarray([path[0]['index_before'] for path in histories], dtype=float)
        n_out = np.asarray([path[-1]['index_before'] for path in histories], dtype=float)
        gradient = (TAU / (wave_nm * 1e-6)) * n_out[:, None] * k[:, :2]
        raw_field = np.asarray([np.asarray(h['field']['re'], float) + 1j * np.asarray(h['field']['im'], float) for h in hits])
        source_opl = n_in * np.asarray([e['launch_eikonal'] for e in launch_entries], dtype=float)
        maslov_phasor = (-1j) ** (int(upstream_maslov) % 4)
        # Normal radiative power per unit detector area scales with sqrt(cell_area / |area_uv|):
        # note |area_uv| already includes the 1/|cos(theta_det)| geometric footprint stretch!
        weights_launch = np.asarray([e['weight'] for e in launch_entries], dtype=float)
        unit_e = raw_field / np.maximum(np.linalg.norm(raw_field, axis=-1, keepdims=True), 1e-30)
        transmitted_power = np.sum(np.abs(raw_field) ** 2, axis=-1)
        # Scale so |field_vertex|^2 * (cell_area / |area|) * dA_det integrates over triangle |area| to transmitted_power!
        # Specifically, integral_tri (cell_area / |area|) |field_v|^2 dA = cell_area * |field_v|^2 = w_transmitted
        # => |field_v| = sqrt(w_transmitted / cell_area)!
        field = (
            propagate_phasor(unit_e * np.sqrt(transmitted_power / max(cell_area, 1e-30))[:, None], source_opl, wave_nm)
            * maslov_phasor
        )
        return cls(uv, gradient, field, triangles, np.sqrt(cell_area / np.abs(area)), int(np.sign(k[0, 2])))

    def on_grid(self, x: np.ndarray, y: np.ndarray):
        values = np.zeros((len(y), len(x), 3), dtype=np.complex128)
        covered = np.zeros(values.shape[:2], dtype=bool)
        for tri, scale in zip(self.triangles, self.jacobian):
            uv = self.uv[tri]
            low, high = uv.min(axis=0) - 1e-12, uv.max(axis=0) + 1e-12
            ix = slice(np.searchsorted(x, low[0]), np.searchsorted(x, high[0], side='right'))
            iy = slice(np.searchsorted(y, low[1]), np.searchsorted(y, high[1], side='right'))
            if ix.start == ix.stop or iy.start == iy.stop:
                continue
            xx, yy = np.meshgrid(x[ix], y[iy])
            coord = np.stack((xx, yy), axis=-1)
            ab, ac = uv[1] - uv[0], uv[2] - uv[0]
            area = _cross2(ab, ac)
            wb = _cross2(coord - uv[0], ac) / area
            wc = _cross2(ab, coord - uv[0]) / area
            weights = np.stack((1.0 - wb - wc, wb, wc), axis=-1)
            use = (weights.min(axis=-1) >= -1e-10) & ~covered[iy, ix]
            if not use.any():
                continue
            delta = coord[use, None] - uv
            phases = np.einsum('ntc,tc->nt', delta, self.gradient[tri])
            values[iy, ix][use] = scale * (weights[use] * np.exp(1j * phases)) @ self.field[tri]
            covered[iy, ix] |= use
        return values, covered


def _estimate_3d_focus(p_exit: np.ndarray, k_exit: np.ndarray):
    """Closest-approach least-squares 3D focal point of a ray bundle.

    Minimizes sum_i || (I - k_i k_i^T) (p_f - p_i) ||^2.
    Returns (p_focus, signed_mean_distance, is_well_defined_focus).
    """
    n = len(p_exit)
    eye = np.eye(3)
    proj = eye[None, :, :] - k_exit[:, :, None] * k_exit[:, None, :]  # (N, 3, 3)
    A = np.sum(proj, axis=0)
    b = np.einsum('nij,nj->i', proj, p_exit)
    svals = np.linalg.svd(A, compute_uv=False)
    if svals[-1] <= max(1e-7 * n, svals[0] * 1e-6):
        return None, math.inf, False
    p_f = np.linalg.solve(A, b)
    t_vals = np.einsum('ni,ni->n', p_f[None, :] - p_exit, k_exit)
    return p_f, float(np.mean(t_vals)), True


def _reconstruct_channel_diffractive(
    hits: list[dict],
    launch_entries: list[dict],
    triangles: np.ndarray,
    cell_area: float,
    camera: Camera,
    wave_nm: float,
    diag: dict,
    *,
    grid_res: int = 128,
):
    """Extract smooth pre-caustic exit wavefront (unwinding wrapped OPL!) and propagate
    via Semi-Analytical Collins/Talanov or Real-Pupil Vectorial Debye/Planar ASR onto the 3D camera.
    """
    histories = [h['_spatial_history'] for h in hits]
    n_events = diag['n_events']
    n_out = diag['n_out']
    lam_0_mm = wave_nm * 1e-6
    lam_m_mm = lam_0_mm / max(n_out, 1.0)
    k_m = TAU / lam_m_mm

    # 1) Pre-caustic exit station: right after the last optical surface (or source launch if free space)
    if n_events >= 2:
        p_station = np.asarray([path[-2]['position_mm'] for path in histories], dtype=float)
    else:
        p_station = np.asarray([e['p'] for e in launch_entries], dtype=float)

    p_hit = np.asarray([h['position_mm'] for h in hits], dtype=float)
    k_ray = np.asarray([h['direction'] for h in hits], dtype=float)
    k_mean = np.mean(k_ray, axis=0)
    k_mean /= max(np.linalg.norm(k_mean), 1e-15)

    # Build orthonormal exit reference plane P_exit centered on p_station
    p_exit_origin = np.mean(p_station, axis=0)
    # Align exit u/v closely with camera u/v projected orthogonal to k_mean for clean grid correspondence
    u_cand = camera.frame[:, 0] - float(camera.frame[:, 0] @ k_mean) * k_mean
    if np.linalg.norm(u_cand) < 1e-6:
        u_cand = camera.frame[:, 1] - float(camera.frame[:, 1] @ k_mean) * k_mean
    u_exit = u_cand / np.linalg.norm(u_cand)
    v_exit = np.cross(k_mean, u_exit)
    v_exit /= np.linalg.norm(v_exit)
    sf = make_frame(p_exit_origin, u=u_exit, v=v_exit, normal=k_mean)

    # Intersect rays smoothly with P_exit: r_plane = p_station + dt * k_ray
    denom = np.einsum('ni,i->n', k_ray, k_mean)
    dt = np.einsum('ni,i->n', p_exit_origin[None, :] - p_station, k_mean) / denom
    r_plane = p_station + dt[:, None] * k_ray
    xy_exit = (r_plane - p_exit_origin[None, :]) @ sf['R'][:, :2]

    # Exact unwrapped OPL at P_exit (including launch eikonal!)
    n_in = np.asarray([path[0]['index_before'] for path in histories], dtype=float)
    launch_opl = n_in * np.asarray([e['launch_eikonal'] for e in launch_entries], dtype=float)
    opl_hit = np.asarray([h['opl_mm'] for h in hits], dtype=float)
    dist_plane_to_hit = np.einsum('ni,ni->n', p_hit - r_plane, k_ray)
    opl_exit = opl_hit + launch_opl - n_out * dist_plane_to_hit

    # Unwind cumulative propagation phase from hit['field'] to isolate smooth Jones interface vector!
    raw_hit_field = np.asarray([np.asarray(h['field']['re'], float) + 1j * np.asarray(h['field']['im'], float) for h in hits])
    hit_cycles = np.remainder(opl_hit, lam_0_mm) / lam_0_mm
    maslov_phasor = (-1j) ** (int(diag['upstream_maslov']) % 4)
    e_interface = raw_hit_field * np.exp(-1j * TAU * hit_cycles)[:, None] * maslov_phasor

    # Convert ray weights to electric-field amplitude density (power per mm^2 on P_exit)
    tri_xy = xy_exit[triangles]
    tri_area = np.abs(_cross2(tri_xy[:, 1] - tri_xy[:, 0], tri_xy[:, 2] - tri_xy[:, 0]))
    # Vertex area measure: average incident launch-to-exit area ratio around each vertex
    vert_ratio = np.zeros(len(hits), dtype=float)
    vert_count = np.zeros(len(hits), dtype=int)
    ratios = cell_area / np.maximum(tri_area, 1e-24)
    for t_idx, tri in enumerate(triangles):
        for v_i in tri:
            vert_ratio[v_i] += ratios[t_idx]
            vert_count[v_i] += 1
    vert_ratio = np.where(vert_count > 0, vert_ratio / np.maximum(vert_count, 1), 1.0)
    # Since |raw_hit_field[i]|^2 = ray_power_i = density_launch * cell_area * T_i,
    # amplitude density on P_exit is raw_amp / sqrt(cell_area) * sqrt(cell_area / area_exit) = raw_amp / sqrt(area_exit_cell)!
    amp_density_scale = np.sqrt(vert_ratio / max(cell_area, 1e-30))
    e_smooth_vert = e_interface * amp_density_scale[:, None]

    # 2) Build uniform pupil grid on P_exit covering the active footprint + small guard band
    pad_frac = 0.08
    min_xy = xy_exit.min(axis=0)
    max_xy = xy_exit.max(axis=0)
    span_xy = np.maximum(max_xy - min_xy, 1e-3)
    wx = float(span_xy[0] * (1.0 + 2.0 * pad_frac))
    wy = float(span_xy[1] * (1.0 + 2.0 * pad_frac))
    center_xy = 0.5 * (min_xy + max_xy)
    # Shift sf origin to center_xy so grid is centered cleanly
    p_exit_centered = p_exit_origin + center_xy[0] * u_exit + center_xy[1] * v_exit
    sf = make_frame(p_exit_centered, u=u_exit, v=v_exit, normal=k_mean)
    xy_centered = xy_exit - center_xy[None, :]

    # Recompute exact intersection on symmetric centered exit plane (same plane, shifted origin -> opl_exit unchanged!)
    dx_p = wx / max(grid_res - 1, 1)
    dy_p = wy / max(grid_res - 1, 1)
    xg, yg = grid_axes(grid_res, grid_res, dx_p, dy_p, centering='symmetric')
    xxg, yyg = np.meshgrid(xg, yg)
    pts_q = np.column_stack((xxg.ravel(), yyg.ravel()))

    # Interpolate inside exact Delaunay hull of pupil rays (captures hard aperture boundary -> edge diffraction!)
    hull = Delaunay(xy_centered)
    inside_mask = (hull.find_simplex(pts_q) >= 0).reshape(grid_res, grid_res)

    # Check if beam converges toward a 3D focus p_f
    p_focus, t_focus_mean, has_focus = _estimate_3d_focus(r_plane, k_ray)
    tf = make_frame(camera.origin, u=camera.frame[:, 0], v=camera.frame[:, 1], normal=camera.frame[:, 2])
    u_centers = (np.arange(camera.nx, dtype=float) + 0.5) * camera.pitch[0] - 0.5 * camera.size[0]
    v_centers = (np.arange(camera.ny, dtype=float) + 0.5) * camera.pitch[1] - 0.5 * camera.size[1]
    du_cam, dv_cam = float(camera.pitch[0]), float(camera.pitch[1])

    cos_cam_align = float(abs(sf['n'] @ tf['n']))
    cam_dist = float((tf['p'] - sf['p']) @ sf['n'])
    sin_na = float(np.max(np.linalg.norm(k_ray - k_mean[None, :], axis=1)))
    near_focus = bool(has_focus and t_focus_mean > 0.0 and np.linalg.norm(tf['p'] - p_focus) <= max(0.45 * t_focus_mean, 5.0))

    # --- Branch A: Near-focus arbitrary-tilt / high-NA -> Real-Pupil Vectorial Debye-ASR centered at p_focus! ---
    if near_focus and (cos_cam_align < 0.9995 or sin_na > 0.18):
        # Reference spherical distance from r_plane to p_focus strips 99.99% of curvature BEFORE interpolation!
        r_vec = p_focus[None, :] - r_plane
        r_dist = np.linalg.norm(r_vec, axis=1)
        opl_ref = float(np.median(opl_exit + n_out * r_dist))
        # Exact residual wave aberration at p_focus along each ray eikonal:
        aberr_mm = (opl_exit + n_out * np.einsum('ni,ni->n', r_vec, k_ray)) - opl_ref

        # Determine adaptive pupil resolution so defocus phase k * NA^2 * |r_t - p_f| <= pi/2 per sample
        uu_c, vv_c = np.meshgrid([u_centers[0], u_centers[-1]], [v_centers[0], v_centers[-1]])
        corners_t = tf['p'][None, :] + uu_c.ravel()[:, None] * tf['u'][None, :] + vv_c.ravel()[:, None] * tf['v'][None, :]
        max_defoc_dist = float(np.max(np.linalg.norm(corners_t - p_focus[None, :], axis=1)))
        req_res = int(min(max(grid_res, math.ceil(6.0 * max(sin_na, 0.02) * max_defoc_dist / lam_m_mm)), 385))
        dx_f = wx / req_res
        dy_f = wy / req_res
        xf, yf = grid_axes(req_res, req_res, dx_f, dy_f, centering='fft')
        xxf, yyf = np.meshgrid(xf, yf)
        q_pts = np.column_stack((xxf.ravel(), yyf.ravel()))
        in_f = (hull.find_simplex(q_pts) >= 0)

        interp_aberr = CloughTocher2DInterpolator(hull, aberr_mm, fill_value=0.0)
        interp_k = LinearNDInterpolator(hull, k_ray, fill_value=0.0)
        ab_g = interp_aberr(q_pts[in_f])
        k_g = interp_k(q_pts[in_f])
        k_g /= np.maximum(np.linalg.norm(k_g, axis=1, keepdims=True), 1e-15)

        e_g = np.zeros((int(in_f.sum()), 3), dtype=np.complex128)
        for c_i in range(3):
            ic_re = LinearNDInterpolator(hull, e_smooth_vert[:, c_i].real, fill_value=0.0)
            ic_im = LinearNDInterpolator(hull, e_smooth_vert[:, c_i].imag, fill_value=0.0)
            e_g[:, c_i] = ic_re(q_pts[in_f]) + 1j * ic_im(q_pts[in_f])

        # Solid angle element dOmega_q = (dx_f * dy_f * |k . n_exit|) / R_q^2
        r_plane_g = sf['p'][None, :] + q_pts[in_f, 0:1] * sf['u'][None, :] + q_pts[in_f, 1:2] * sf['v'][None, :]
        R_q = np.maximum(np.linalg.norm(p_focus[None, :] - r_plane_g, axis=1), 1e-6)
        cos_exit_q = np.abs(k_g @ sf['n'])
        d_omega = (dx_f * dy_f) * cos_exit_q / (R_q * R_q)

        # Debye spectral weight at p_focus -> target plane tf
        ref_global = TAU * ((opl_ref / lam_0_mm) % 1.0)
        phase_ab = (TAU / lam_0_mm) * ab_g + ref_global
        # W_vec = (-i / lam_m) * E_ray_power_sqrt * sqrt(dOmega):
        # note |e_g| * sqrt(dx_f * dy_f) = sqrt(cell_power_q)!
        cell_amp = e_g * math.sqrt(dx_f * dy_f)
        d_tf = tf['p'] - p_focus
        shift_tf = np.exp(1j * (phase_ab + k_m * (k_g @ d_tf)))
        W_vec = (-1j / lam_m_mm) * cell_amp * (np.sqrt(d_omega) * shift_tf)[:, None]
        B_vec = np.cross(k_g, W_vec)

        f_global = k_g / lam_m_mm
        fu = f_global @ tf['u']
        fv = f_global @ tf['v']
        bins = max(256, min(max(camera.nx, camera.ny) * 3, 768))
        Ex, Ey, Ez, Hx, Hy, Hz = _rearrange_and_project(
            fu, fv,
            [W_vec[:, 0], W_vec[:, 1], W_vec[:, 2], B_vec[:, 0], B_vec[:, 1], B_vec[:, 2]],
            u_centers, v_centers, bins, bins,
        )
        E_det = np.stack((Ex, Ey, Ez), axis=-1)
        H_det = np.stack((Hx, Hy, Hz), axis=-1)
        flux_density = np.abs(np.real(np.cross(E_det, np.conj(H_det))) @ tf['n'])
        # Scale E_det slightly by sqrt(|k_mean . n_t|) so |E_pixel|^2 * du * dv == flux_density * du * dv for coherent multi-route superposition!
        cos_eff = np.sqrt(np.where(
            np.sum(np.abs(E_det) ** 2, axis=-1) > 1e-30,
            flux_density / np.maximum(np.sum(np.abs(E_det) ** 2, axis=-1), 1e-30),
            abs(float(k_mean @ tf['n'])),
        ))
        E_flux_norm = E_det * cos_eff[..., None]
        valid_px = np.ones((camera.ny, camera.nx), dtype=bool)
        return E_flux_norm, valid_px, 'debye_vector_asr'

    # --- Reconstruct smooth full complex field on P_exit by stripping quadratic pilot OPL first! ---
    # Fit quadratic polynomial to unwrapped opl_exit(x, y): c0 + tx*x + ty*y + 0.5*cx*x^2 + 0.5*cy*y^2 + cxy*x*y
    X_fit = np.column_stack((
        np.ones(len(xy_centered)),
        xy_centered[:, 0],
        xy_centered[:, 1],
        0.5 * xy_centered[:, 0] ** 2,
        0.5 * xy_centered[:, 1] ** 2,
        xy_centered[:, 0] * xy_centered[:, 1],
    ))
    beta, *_ = np.linalg.lstsq(X_fit, opl_exit, rcond=None)
    opl_poly_vert = X_fit @ beta
    opl_res_vert = opl_exit - opl_poly_vert

    in_flat = inside_mask.ravel()
    interp_res = CloughTocher2DInterpolator(hull, opl_res_vert, fill_value=0.0)
    opl_res_grid = np.zeros(grid_res * grid_res, dtype=float)
    opl_res_grid[in_flat] = interp_res(pts_q[in_flat])
    opl_poly_grid = (
        beta[0]
        + beta[1] * pts_q[:, 0]
        + beta[2] * pts_q[:, 1]
        + 0.5 * beta[3] * pts_q[:, 0] ** 2
        + 0.5 * beta[4] * pts_q[:, 1] ** 2
        + beta[5] * pts_q[:, 0] * pts_q[:, 1]
    )
    total_opl_grid = (opl_poly_grid + opl_res_grid).reshape(grid_res, grid_res)
    opl_piston = float(beta[0])
    piston_cycles = (opl_piston / lam_0_mm) % 1.0
    phase_grid = TAU * (((total_opl_grid - opl_piston) / lam_0_mm) + piston_cycles)
    phasor_exit = np.where(inside_mask, np.exp(1j * phase_grid), 0.0)

    E_exit_global = np.zeros((grid_res, grid_res, 3), dtype=np.complex128)
    for c_i in range(3):
        ic_re = LinearNDInterpolator(hull, e_smooth_vert[:, c_i].real, fill_value=0.0)
        ic_im = LinearNDInterpolator(hull, e_smooth_vert[:, c_i].imag, fill_value=0.0)
        vals = np.zeros(grid_res * grid_res, dtype=np.complex128)
        vals[in_flat] = ic_re(pts_q[in_flat]) + 1j * ic_im(pts_q[in_flat])
        E_exit_global[:, :, c_i] = vals.reshape(grid_res, grid_res) * phasor_exit

    # --- Branch B: Parallel / coaxial curved caustic channel -> fast Semi-Analytical (Collins/Talanov) through-caustic! ---
    lateral_shift = tf['R'][:, :2].T @ (tf['p'] - (sf['p'] + cam_dist * sf['n']))
    if (diag['final_caustic'] or diag['detector_folded']) and cos_cam_align >= 0.9998 and cam_dist > 1e-6 and np.linalg.norm(lateral_shift) <= 25.0:
        n_prop = tf['n'] if float(sf['n'] @ tf['n']) > 0 else -tf['n']
        p_cam_exit = tf['p'] - float((tf['p'] - sf['p']) @ n_prop) * n_prop
        cam_dist_exact = float((tf['p'] - p_cam_exit) @ n_prop)
        sf_cam = make_frame(p_cam_exit, u=tf['u'], v=tf['v'], normal=n_prop)
        denom_c = np.einsum('ni,i->n', k_ray, n_prop)
        dt_c = np.einsum('ni,i->n', p_cam_exit[None, :] - p_station, n_prop) / denom_c
        r_cam = p_station + dt_c[:, None] * k_ray
        xy_cam = (r_cam - p_cam_exit[None, :]) @ sf_cam['R'][:, :2]
        opl_cam = opl_hit + launch_opl - n_out * np.einsum('ni,ni->n', p_hit - r_cam, k_ray)

        max_ext_x = max(float(np.max(np.abs(xy_cam[:, 0]))) * 1.08, 1e-3)
        max_ext_y = max(float(np.max(np.abs(xy_cam[:, 1]))) * 1.08, 1e-3)
        dx_c = 2.0 * max_ext_x / max(grid_res - 1, 1)
        dy_c = 2.0 * max_ext_y / max(grid_res - 1, 1)
        xc_ax, yc_ax = grid_axes(grid_res, grid_res, dx_c, dy_c, centering='symmetric')
        xxc, yyc = np.meshgrid(xc_ax, yc_ax)
        pts_c = np.column_stack((xxc.ravel(), yyc.ravel()))

        hull_c = Delaunay(xy_cam)
        in_c = (hull_c.find_simplex(pts_c) >= 0)
        X_c = np.column_stack((np.ones(len(xy_cam)), xy_cam[:, 0], xy_cam[:, 1], 0.5 * xy_cam[:, 0] ** 2, 0.5 * xy_cam[:, 1] ** 2))
        b_c, *_ = np.linalg.lstsq(X_c, opl_cam, rcond=None)
        ir_c = CloughTocher2DInterpolator(hull_c, opl_cam - (X_c @ b_c), fill_value=0.0)
        res_c = np.zeros(grid_res * grid_res, dtype=float)
        res_c[in_c] = ir_c(pts_c[in_c])
        ph_env = TAU * ((res_c / lam_0_mm) + ((b_c[0] / lam_0_mm) % 1.0)).reshape(grid_res, grid_res)
        phasor_env = np.where(in_c.reshape(grid_res, grid_res), np.exp(1j * ph_env), 0.0)

        E_out = np.zeros((camera.ny, camera.nx, 3), dtype=np.complex128)
        for c_i in range(3):
            ic_re = LinearNDInterpolator(hull_c, e_smooth_vert[:, c_i].real, fill_value=0.0)
            ic_im = LinearNDInterpolator(hull_c, e_smooth_vert[:, c_i].imag, fill_value=0.0)
            vc = np.zeros(grid_res * grid_res, dtype=np.complex128)
            vc[in_c] = ic_re(pts_c[in_c]) + 1j * ic_im(pts_c[in_c])
            U_env_comp = vc.reshape(grid_res, grid_res) * phasor_env
            sa = propagate_semi_analytical(
                U_env_comp, dx_c, dy_c, cam_dist_exact, wave_nm, index=n_out,
                out_nx=camera.nx, out_ny=camera.ny, out_dx_mm=du_cam, out_dy_mm=dv_cam,
                pilot_tx=float(b_c[1] / n_out), pilot_ty=float(b_c[2] / n_out),
                pilot_cx=float(b_c[3] / n_out), pilot_cy=float(b_c[4] / n_out),
                pilot_already_stripped=True,
                centering='symmetric',
            )
            E_out[:, :, c_i] = sa['field']
        return E_out, np.ones((camera.ny, camera.nx), dtype=bool), 'semi_analytical_focus'

    # --- Branch C: General 3D oblique / off-axis / Fresnel aperture diffraction -> Full Vectorial ASR! ---
    E_local_s = E_exit_global @ sf['R']
    vasr = propagate_vector_asr(
        E_local_s[:, :, 0], E_local_s[:, :, 1], dx_p, dy_p, wave_nm,
        index=n_out, source_frame=sf, target_frame=tf,
        out_nx=camera.nx, out_ny=camera.ny, out_dx_mm=du_cam, out_dy_mm=dv_cam,
        bins_u=max(256, min(camera.nx * 3, 768)), bins_v=max(256, min(camera.ny * 3, 768)),
        centering='symmetric',
    )
    E_det = vasr['E_global']
    flux_density = vasr['normal_flux_density']
    cos_eff = np.sqrt(np.where(
        vasr['intensity'] > 1e-30,
        flux_density / np.maximum(vasr['intensity'], 1e-30),
        abs(float(k_mean @ tf['n'])),
    ))
    return E_det * cos_eff[..., None], np.ones((camera.ny, camera.nx), dtype=bool), 'vector_asr'


def reconstruct_field_trace(
    model: dict,
    trace: dict,
    detector_id: str | None = None,
    *,
    mode: str = 'field_trace',
    archive_out: dict | None = None,
) -> list[dict]:
    """Unified multi-channel field-tracing solver (`mode` in `'field_trace'` or `'auto'`)."""
    if any(trace['counts'].get(k) for k in ('source_truncated', 'source_rejected', 'path_limit_rejected')):
        raise ValueError('Field-traced ray tubes were truncated by max_paths; increase tracing.max_paths')
    source = model['illumination']
    samples, cell_area, is_grid = _flexible_launch_samples(source)
    elements = {e['id']: e for e in model['elements']}
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for hit in trace['hits']:
        if detector_id is not None and hit['detector_id'] != detector_id:
            continue
        if hit.get('field') is None:
            raise ValueError('Missing complex response in coherent path: ' + str(hit.get('field_unavailable_reason')))
        route = tuple((e['surface_id'], e['interaction']) for e in hit['_spatial_history'])
        groups[(hit['detector_id'], hit['wavelength_nm'])][hit['field_id']][route].append(hit)

    rows = []
    det_archives = {}
    for (det_id, wave_nm), fields in sorted(groups.items()):
        camera = Camera.from_element(elements[det_id])
        shape = (camera.ny, camera.nx)
        u_centers = (np.arange(camera.nx, dtype=float) + 0.5) * camera.pitch[0] - 0.5 * camera.size[0]
        v_centers = (np.arange(camera.ny, dtype=float) + 0.5) * camera.pitch[1] - 0.5 * camera.size[1]
        pixel_area = float(camera.pitch.prod())

        image = np.zeros(shape, dtype=float)
        baseline = np.zeros(shape, dtype=float)
        valid = np.zeros(shape, dtype=bool)
        overlap_int = np.zeros(shape, dtype=bool)
        summaries = []
        channel_reports = []
        max_routes = 0

        if archive_out is not None:
            det_entry = det_archives.setdefault(det_id, dict(camera=camera, u_mm=u_centers, v_mm=v_centers, waves=[]))
            wave_routes = {}
            wave_quad_routes = {}
            quad_w_arr = np.asarray([float(wx * wy / 4.0) for _, wy in zip(GAUSS_NODES, GAUSS_WEIGHTS) for _, wx in zip(GAUSS_NODES, GAUSS_WEIGHTS)], dtype=np.float64)

        for field_id, routes in fields.items():
            route_keys = list(routes.keys())
            max_routes = max(max_routes, len(route_keys))
            total_field_rays = sum(1 for s in samples.values()) // max(len(model['illumination'].get('fields', [1])) * len(model['illumination'].get('wavelengths_nm', [1])), 1)

            # Evaluate each channel via its optimal physical operator
            channel_grids = []
            for rk in route_keys:
                r_hits = routes[rk]
                launch_list = [samples[h['source_id']] for h in r_hits]
                if len(r_hits) < 4:
                    continue
                triangles = _build_triangulation(launch_list, is_grid)
                diag = diagnose_channel(r_hits, launch_list, triangles, camera, wave_nm, max(total_field_rays, len(r_hits)))

                need_diffraction = (
                    diag['final_caustic']
                    or diag['detector_folded']
                    or diag['phase_undersampled']
                    or (mode == 'field_trace' and diag['drift_mm'] > 0.5 and (diag['fresnel_number'] < 35.0 or diag['aperture_clipped']))
                    or (diag['fresnel_number'] < 8.0 and diag['drift_mm'] > 0.5)
                )

                if not need_diffraction:
                    try:
                        branch = GeometricTube3D.prepare(
                            r_hits, launch_list, cell_area, camera, wave_nm, upstream_maslov=diag['upstream_maslov']
                        )
                        # Sample with 3x3 Gauss quadrature for sub-pixel fringe precision if geometric, or center grid
                        # Wait: to coherently add geometric_tube_3d with diffractive channels on pixel centers, evaluate on 3x3 subpixels!
                        channel_grids.append(('geometric_tube_3d', rk, branch, None, None, diag))
                        continue
                    except ValueError:
                        pass  # Fallback seamlessly to diffractive propagator!

                E_grid, v_mask, op_name = _reconstruct_channel_diffractive(
                    r_hits, launch_list, triangles, cell_area, camera, wave_nm, diag
                )
                channel_grids.append((op_name, rk, None, E_grid, v_mask, diag))

            if not channel_grids:
                continue

            # Combine all channels of this coherent mode (field_id, wave_nm):
            # If all channels are geometric_tube_3d, use exact 3x3 Gauss pixel quadrature; otherwise evaluate at pixel centers
            all_geom = all(item[0] == 'geometric_tube_3d' for item in channel_grids)
            one = np.zeros(shape, dtype=float)
            sep = np.zeros(shape, dtype=float)
            f_mask = np.zeros(shape, dtype=bool)
            b_masks = []

            if all_geom:
                b_all_list = [np.ones(shape, dtype=bool) for _ in channel_grids]
                b_any_list = [np.zeros(shape, dtype=bool) for _ in channel_grids]
                store_q = bool(archive_out is not None and (len(channel_grids) * camera.nx * camera.ny <= 262144))
                q_buf = [np.zeros((9, *shape, 3), dtype=np.complex128) for _ in channel_grids] if store_q else None
                scale_amp = math.sqrt(pixel_area)
                q_idx = 0
                for ny_node, wy in zip(GAUSS_NODES, GAUSS_WEIGHTS):
                    yg = (np.arange(camera.ny) + 0.5 + 0.5 * ny_node) * camera.pitch[1] - 0.5 * camera.size[1]
                    for nx_node, wx in zip(GAUSS_NODES, GAUSS_WEIGHTS):
                        xg = (np.arange(camera.nx) + 0.5 + 0.5 * nx_node) * camera.pitch[0] - 0.5 * camera.size[0]
                        w_q = pixel_area * wx * wy / 4.0
                        E_sum = np.zeros((*shape, 3), dtype=np.complex128)
                        for ci, (_, _, br, _, _, _) in enumerate(channel_grids):
                            loc, vld = br.on_grid(xg, yg)
                            if store_q:
                                q_buf[ci][q_idx] = loc * scale_amp
                            E_sum += loc
                            sep += w_q * field_power(loc)
                            f_mask |= vld
                            b_any_list[ci] |= vld
                            b_all_list[ci] &= vld
                        one += w_q * field_power(E_sum)
                        q_idx += 1
                ov_mask = (sum(m.astype(int) for m in b_all_list) >= 2) & ~np.logical_or.reduce([a & ~b for a, b in zip(b_any_list, b_all_list)])
                for ci, (op_name, rk, br, _, _, diag) in enumerate(channel_grids):
                    e_center, v_center = br.on_grid(u_centers, v_centers)
                    ch_pwr = float(np.sum(field_power(e_center)) * pixel_area)
                    rlabel = _route_label(rk)
                    channel_reports.append(dict(
                        field_id=field_id, route=rlabel, operator=op_name,
                        power=ch_pwr, fresnel_number=diag['fresnel_number'],
                        max_incidence_deg=diag['max_incidence_deg'], upstream_maslov=diag['upstream_maslov'],
                    ))
                    if archive_out is not None:
                        wave_routes[(field_id, rlabel)] = (e_center * scale_amp, v_center)
                        if store_q:
                            wave_quad_routes[(field_id, rlabel)] = q_buf[ci]
            else:
                E_sum = np.zeros((*shape, 3), dtype=np.complex128)
                for op_name, rk, br, E_grid, v_mask, diag in channel_grids:
                    if br is not None:
                        E_c, v_c = br.on_grid(u_centers, v_centers)
                    else:
                        E_c, v_c = E_grid, v_mask
                    E_sum += E_c
                    ch_p_map = pixel_area * field_power(E_c)
                    sep += ch_p_map
                    f_mask |= v_c
                    b_masks.append(v_c)
                    channel_reports.append(dict(
                        field_id=field_id, route=_route_label(rk), operator=op_name,
                        power=float(np.sum(ch_p_map)), fresnel_number=diag['fresnel_number'],
                        max_incidence_deg=diag['max_incidence_deg'], upstream_maslov=diag['upstream_maslov'],
                        caustic_switched=bool(diag['final_caustic'] or diag['detector_folded']),
                    ))
                    if archive_out is not None:
                        wave_routes[(field_id, _route_label(rk))] = (E_c * math.sqrt(pixel_area), v_c)
                one = pixel_area * field_power(E_sum)
                ov_mask = (sum(m.astype(int) for m in b_masks) >= 2) if len(b_masks) >= 2 else f_mask

            if not f_mask.any():
                f_mask[:] = True
            image += one
            baseline += sep
            valid |= f_mask
            overlap_int |= ov_mask
            summaries.append(dict(
                field_id=field_id,
                samples=sum(map(len, routes.values())),
                routes=len(channel_grids),
                **_stats(one, sep, f_mask, ov_mask, len(channel_grids) >= 2),
            ))

        if archive_out is not None:
            det_entry['waves'].append(dict(
                wavelength_nm=float(wave_nm),
                pixel_power=image,
                incoherent_power=baseline,
                valid_pixels=valid,
                interior_pixels=overlap_int,
                field_ids=list(fields.keys()),
                wave_routes=wave_routes,
                wave_quad_routes=wave_quad_routes if len(wave_quad_routes) == len(wave_routes) and wave_quad_routes else None,
                quad_weights=quad_w_arr,
            ))

        st = _stats(image, baseline, valid, overlap_int, max_routes >= 2)
        audit = coherent_truncation_audit(trace.get('budget'), st['coherent_total_power'], st['incoherent_total_power'])
        rows.append(dict(
            detector_id=det_id,
            wavelength_nm=wave_nm,
            spatial_coherence=mode,
            samples=sum(s['samples'] for s in summaries),
            pixels_xy=[camera.nx, camera.ny],
            detector_size_mm=camera.size.tolist(),
            field_ids=list(fields),
            field_summaries=summaries,
            channel_operators=channel_reports,
            pixel_power=image.tolist(),
            valid_pixels=valid.tolist(),
            **st,
            truncation_audit=audit,
            visibility_scope='Michelson contrast of multi-channel overlap pixels',
            coherence_scope='Unified field tracing: per-route vector [Ex,Ey,Ez] summed coherently per mode; independent modes summed in power',
            pixel_measure='Radiative normal flux power per pixel (automatic operator switching across caustics, oblique planes, and aperture edges)',
        ))

    if archive_out is not None:
        archive_out.update(det_archives)
    return rows
