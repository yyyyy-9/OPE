"""Boundary-resolving ray-tube mesh builder for coherent & field-tracing propagation.

Single source of truth shared by `spatial_coherence.py` (`coherent` mode) and
`field_tracing.py` (`field_trace` / `auto` modes).

Resolves straddling launch-grid edges across all angular modes/fields for a
`(detector, wavelength)` in one batched, deduplicated SoA bisection pass, then
clips straddling cells via Marching Squares into conforming triangles carrying
exact per-triangle launch parallelogram areas `tri_launch_area`.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .feature_discovery import discover_launch_features
from .launch_grid import (
    build_launch_grid_metas,
    mode_groups,
    physical_mode_labels,
    probe_amp_scale,
    trace_soa_probes,
    uniform_reference_source,
)
from .ns_batch import can_use_soa, compile_soa_scene

__all__ = [
    'BISECT_ITERS',
    'ResolvedRouteMesh',
    'build_launch_grid_metas',
    'discover_launch_features',
    'mode_groups',
    'physical_mode_labels',
    'rasterize_triangle_mask',
    'rasterize_triangle_values',
    'resolve_route_meshes',
    'resolve_route_meshes_batch',
    'uniform_reference_source',
]

# 33 bisection iterations -> bracket width 2^-33 ~= 1.164e-10 of one grid step:
# >100x larger than triangle barycentric tolerance (1e-12, preventing double-count
# at exact boundary coordinates) while delivering ~10-11 digit geometric accuracy.
BISECT_ITERS = 33
SNAP_END_TOL = 1e-9
MIN_TRI_LAUNCH_REL = 1e-9


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-15 else v


@dataclass
class ResolvedRouteMesh:
    """Watertight, boundary-fitted ray-tube mesh for one optical route."""
    hits: list[dict]
    launch_p: np.ndarray            # (V, 3) world launch positions
    launch_coord2d: np.ndarray      # (V, 2) 2D coordinates on launch plane (mm)
    launch_eikonal: np.ndarray      # (V,) k . (p - origin) (mm)
    amp_scale: np.ndarray           # (V,) sqrt(density / ray_weight)
    triangles: np.ndarray           # (T, 3) int vertex indices
    tri_launch_area: np.ndarray     # (T,) exact launch-plane parallelogram area |det(s1-s0, s2-s0)| (mm^2)
    base_hit_count: int
    boundary_vertex_count: int


def _triangulate_cell_polygon(
    poly: list[int],
    coord_lookup: list[np.ndarray],
    min_launch_area: float,
    out_tris: list[tuple[int, int, int]],
    out_areas: list[float],
) -> None:
    """Clean consecutive duplicates from a CCW convex polygon and emit non-degenerate fan triangles."""
    cleaned: list[int] = []
    for vid in poly:
        if not cleaned or cleaned[-1] != vid:
            cleaned.append(vid)
    while len(cleaned) > 1 and cleaned[-1] == cleaned[0]:
        cleaned.pop()
    if len(cleaned) < 3:
        return
    v0 = cleaned[0]
    s0 = coord_lookup[v0]
    for k in range(1, len(cleaned) - 1):
        v1, v2 = cleaned[k], cleaned[k + 1]
        if v1 == v2 or v0 == v1 or v0 == v2:
            continue
        s1, s2 = coord_lookup[v1], coord_lookup[v2]
        area2 = abs(float((s1[0] - s0[0]) * (s2[1] - s0[1]) - (s1[1] - s0[1]) * (s2[0] - s0[0])))
        if area2 > min_launch_area:
            out_tris.append((v0, v1, v2))
            out_areas.append(area2)


def _compact_route_mesh(
    hits_all: list[dict],
    p_all: list[np.ndarray],
    coord_all: list[np.ndarray],
    eik_all: list[float],
    amp_all: list[float],
    tris_raw: list[tuple[int, int, int]],
    areas_raw: list[float],
    base_hit_count: int,
) -> ResolvedRouteMesh:
    """Drop unreferenced vertices and pack compact NumPy arrays for one route."""
    if not tris_raw:
        raise ValueError('A coherent branch footprint is under-sampled; refine the 2D launch grid')
    used_old = sorted({v for tri in tris_raw for v in tri})
    remap = {old: new for new, old in enumerate(used_old)}
    tris = np.asarray([[remap[a], remap[b], remap[c]] for a, b, c in tris_raw], dtype=np.int64)
    return ResolvedRouteMesh(
        hits=[hits_all[i] for i in used_old],
        launch_p=np.asarray([p_all[i] for i in used_old], dtype=np.float64),
        launch_coord2d=np.asarray([coord_all[i] for i in used_old], dtype=np.float64),
        launch_eikonal=np.asarray([eik_all[i] for i in used_old], dtype=np.float64),
        amp_scale=np.asarray([amp_all[i] for i in used_old], dtype=np.float64),
        triangles=tris,
        tri_launch_area=np.asarray(areas_raw, dtype=np.float64),
        base_hit_count=base_hit_count,
        boundary_vertex_count=sum(1 for i in used_old if i >= base_hit_count),
    )


def _index_probe_hits(hits: list[dict], detector_id: str) -> dict[tuple[int, tuple], dict]:
    hits_by_key: dict[tuple[int, tuple], dict] = {}
    for hit in hits:
        if hit['detector_id'] != detector_id or hit.get('field') is None:
            continue
        rk = tuple((e['surface_id'], e['interaction']) for e in hit['_spatial_history'])
        key = (int(hit['source_id']) - 1, rk)
        if key not in hits_by_key:
            hits_by_key[key] = hit
    return hits_by_key


def _build_fast_path_meshes(
    route_maps: dict[tuple, dict],
    grid_points: dict,
    min_tri_area: float,
    strict_base_coverage: bool,
    out: dict,
) -> None:
    for rk, rmap in route_maps.items():
        ordered_keys = sorted(rmap)
        key_to_v = {k: i for i, k in enumerate(ordered_keys)}
        hits_l = [rmap[k] for k in ordered_keys]
        p_l = [grid_points[k]['p'] for k in ordered_keys]
        c2_l = [grid_points[k]['coord2d'] for k in ordered_keys]
        eik_l = [grid_points[k]['launch_eikonal'] for k in ordered_keys]
        amp_l = [grid_points[k]['amp_scale'] for k in ordered_keys]
        cells = {(ix + dx, iy + dy) for ix, iy in key_to_v for dx in (-1, 0) for dy in (-1, 0)}
        tris_raw: list[tuple[int, int, int]] = []
        areas_raw: list[float] = []
        for cx, cy in sorted(cells):
            quad = [(cx, cy), (cx + 1, cy), (cx + 1, cy + 1), (cx, cy + 1)]
            corners = [key_to_v[k] for k in quad if k in key_to_v]
            if len(corners) >= 3:
                _triangulate_cell_polygon(corners, c2_l, min_tri_area, tris_raw, areas_raw)
        if not tris_raw or (strict_base_coverage and len({v for t in tris_raw for v in t}) != len(key_to_v)):
            out[rk] = ValueError('A coherent branch footprint is under-sampled; refine the 2D launch grid')
        else:
            out[rk] = _compact_route_mesh(hits_l, p_l, c2_l, eik_l, amp_l, tris_raw, areas_raw, len(hits_l))


def resolve_route_meshes_batch(
    model: dict,
    detector_id: str,
    wave_nm: float,
    field_routes: dict[str, dict[tuple, list[dict]]],
    grid_metas: dict[tuple[str, float], dict],
    *,
    jones_uv=None,
    compiled_cache: list | None = None,
    strict_base_coverage: bool = True,
) -> dict[str, dict[tuple, ResolvedRouteMesh | ValueError]]:
    """Build boundary-fitted conforming ray-tube meshes across ALL fields/angular modes in ONE SoA batch.

    When multiple angular modes straddle boundaries on the same `(detector, wave)`, all modes share
    a single 33-iteration vectorized SoA bisection loop instead of `33 * M` serial Python calls.
    """
    can_soa = bool(jones_uv is not None and model.get('mode') == 'nonsequential' and can_use_soa(model))
    all_out: dict[str, dict[tuple, ResolvedRouteMesh | ValueError]] = {}
    group_ctx: dict[str, dict] = {}
    tasks: list[dict] = []
    field_ids_list: list[str] = []
    pf_to_idx: dict[str, int] = {}

    for group_fid, routes in field_routes.items():
        meta = grid_metas.get((group_fid, float(wave_nm)))
        if meta is None:
            continue
        grid_points = meta['grid_points']
        sid_to_grid = meta['sid_to_grid']
        min_tri_area = float(meta['cell_area']) * MIN_TRI_LAUNCH_REL
        phys_fid = (meta.get('mode_info') or {}).get('field_id', group_fid)
        pf_i = pf_to_idx.get(phys_fid)
        if pf_i is None:
            pf_i = len(field_ids_list)
            pf_to_idx[phys_fid] = pf_i
            field_ids_list.append(phys_fid)

        route_maps: dict[tuple, dict[tuple[int, int], dict]] = {}
        g_out: dict[tuple, ResolvedRouteMesh | ValueError] = {}
        for rk, r_hits in routes.items():
            rmap: dict[tuple[int, int], dict] = {}
            dup = False
            for h in r_hits:
                g_idx = sid_to_grid.get(h['source_id'])
                if g_idx is None:
                    continue
                if g_idx in rmap:
                    dup = True
                    break
                rmap[g_idx] = h
            if dup:
                g_out[rk] = ValueError('Multiple arrivals on the same route and source point')
            else:
                route_maps[rk] = rmap
        all_out[group_fid] = g_out

        launched_edges = []
        for ix, iy in sorted(grid_points):
            if (ix + 1, iy) in grid_points:
                launched_edges.append(((ix, iy), (ix + 1, iy)))
            if (ix, iy + 1) in grid_points:
                launched_edges.append(((ix, iy), (ix, iy + 1)))

        group_tasks: list[dict] = []
        for rk, rmap in route_maps.items():
            for c0, c1 in launched_edges:
                in0 = c0 in rmap
                in1 = c1 in rmap
                if in0 == in1:
                    continue
                c_in, c_out = (c0, c1) if in0 else (c1, c0)
                group_tasks.append(dict(
                    group_fid=group_fid,
                    pf_i=pf_i,
                    nominal_weight=float(meta['nominal_weight']),
                    rk=rk,
                    c_in=c_in,
                    c_out=c_out,
                    c_lo=c0,
                    c_hi=c1,
                    flip=(c_in != c0),
                    t_in=0.0,
                    t_out=1.0,
                    best_hit=rmap[c_in],
                    best_p=grid_points[c_in]['p'],
                    best_k=grid_points[c_in]['k'],
                ))

        if not (group_tasks and can_soa):
            _build_fast_path_meshes(route_maps, grid_points, min_tri_area, strict_base_coverage, g_out)
        else:
            group_ctx[group_fid] = dict(
                meta=meta,
                pf_i=pf_i,
                route_maps=route_maps,
                min_tri_area=min_tri_area,
                out=g_out,
            )
            tasks.extend(group_tasks)

    if not tasks:
        return all_out

    if compiled_cache is not None and compiled_cache:
        c_scene = compiled_cache[0]
    else:
        c_scene = compile_soa_scene(model)
        if compiled_cache is not None:
            compiled_cache.append(c_scene)

    # Batched deduplicated vectorized SoA bisection across ALL active fields/angular modes
    for _ in range(BISECT_ITERS):
        unique_probes: dict[tuple, int] = {}
        probe_p_list: list[np.ndarray] = []
        probe_k_list: list[np.ndarray] = []
        probe_w_list: list[float] = []
        probe_fidx_list: list[int] = []
        task_probe_idx = np.empty(len(tasks), dtype=np.int64)
        for ti, task in enumerate(tasks):
            t_mid = 0.5 * (task['t_in'] + task['t_out'])
            t_canon = (1.0 - t_mid) if task['flip'] else t_mid
            g_fid = task['group_fid']
            pkey = (g_fid, task['c_lo'], task['c_hi'], round(t_canon, 15))
            pidx = unique_probes.get(pkey)
            if pidx is None:
                pidx = len(probe_p_list)
                unique_probes[pkey] = pidx
                gp = group_ctx[g_fid]['meta']['grid_points']
                gp_lo, gp_hi = gp[task['c_lo']], gp[task['c_hi']]
                probe_p_list.append((1.0 - t_canon) * gp_lo['p'] + t_canon * gp_hi['p'])
                k_lo, k_hi = gp_lo['k'], gp_hi['k']
                if np.allclose(k_lo, k_hi, rtol=0.0, atol=1e-15):
                    probe_k_list.append(k_lo)
                else:
                    probe_k_list.append(_unit_vec((1.0 - t_canon) * k_lo + t_canon * k_hi))
                probe_w_list.append(task['nominal_weight'])
                probe_fidx_list.append(task['pf_i'])
            task_probe_idx[ti] = pidx

        hit_map = _index_probe_hits(
            trace_soa_probes(
                model, c_scene, jones_uv,
                np.asarray(probe_p_list, dtype=np.float64),
                np.asarray(probe_k_list, dtype=np.float64),
                np.full(len(probe_p_list), float(wave_nm), dtype=np.float64),
                np.asarray(probe_w_list, dtype=np.float64),
                np.asarray(probe_fidx_list, dtype=np.int32),
                field_ids_list,
            ),
            detector_id,
        )
        for ti, task in enumerate(tasks):
            t_mid = 0.5 * (task['t_in'] + task['t_out'])
            pidx = int(task_probe_idx[ti])
            h_found = hit_map.get((pidx, task['rk']))
            if h_found is not None:
                task['t_in'] = t_mid
                task['best_hit'] = h_found
                task['best_p'] = probe_p_list[pidx]
                task['best_k'] = probe_k_list[pidx]
            else:
                task['t_out'] = t_mid

    edge_result = {(t['group_fid'], t['rk'], t['c_in'], t['c_out']): t for t in tasks}

    # Resolve all saddle cells across all active groups in ONE SoA batch
    saddle_cells: dict[tuple[str, int, int], int] = {}
    saddle_p_list: list[np.ndarray] = []
    saddle_k_list: list[np.ndarray] = []
    saddle_w_list: list[float] = []
    saddle_fidx_list: list[int] = []
    for g_fid, ctx in group_ctx.items():
        gp = ctx['meta']['grid_points']
        w_nom = float(ctx['meta']['nominal_weight'])
        pf_i = ctx['pf_i']
        for rmap in ctx['route_maps'].values():
            cand_cells = {(ix + dx, iy + dy) for ix, iy in rmap for dx in (-1, 0) for dy in (-1, 0)}
            for cx, cy in sorted(cand_cells):
                quad = [(cx, cy), (cx + 1, cy), (cx + 1, cy + 1), (cx, cy + 1)]
                if not all(c in gp for c in quad):
                    continue
                in_f = [c in rmap for c in quad]
                if (in_f[0] and in_f[2] and not in_f[1] and not in_f[3]) or (
                    in_f[1] and in_f[3] and not in_f[0] and not in_f[2]
                ):
                    skey = (g_fid, cx, cy)
                    if skey not in saddle_cells:
                        saddle_cells[skey] = len(saddle_p_list)
                        saddle_p_list.append(0.25 * sum(gp[c]['p'] for c in quad))
                        saddle_k_list.append(_unit_vec(0.25 * sum(gp[c]['k'] for c in quad)))
                        saddle_w_list.append(w_nom)
                        saddle_fidx_list.append(pf_i)

    saddle_hits: dict[tuple[int, tuple], dict] = {}
    if saddle_p_list:
        saddle_hits = _index_probe_hits(
            trace_soa_probes(
                model, c_scene, jones_uv,
                np.asarray(saddle_p_list, dtype=np.float64),
                np.asarray(saddle_k_list, dtype=np.float64),
                np.full(len(saddle_p_list), float(wave_nm), dtype=np.float64),
                np.asarray(saddle_w_list, dtype=np.float64),
                np.asarray(saddle_fidx_list, dtype=np.int32),
                field_ids_list,
            ),
            detector_id,
        )

    # Construct watertight Marching-Squares meshes per group and route
    for g_fid, ctx in group_ctx.items():
        meta = ctx['meta']
        grid_points = meta['grid_points']
        origin = np.asarray(meta['origin'], dtype=np.float64)
        frame_xy = np.asarray(meta['frame'], dtype=np.float64)[:, :2]
        nominal_weight = float(meta['nominal_weight'])
        min_tri_area = ctx['min_tri_area']
        g_out = ctx['out']

        for rk, rmap in ctx['route_maps'].items():
            ordered_keys = sorted(rmap)
            key_to_v = {k: i for i, k in enumerate(ordered_keys)}
            base_count = len(ordered_keys)
            hits_l = [rmap[k] for k in ordered_keys]
            p_l = [grid_points[k]['p'] for k in ordered_keys]
            c2_l = [grid_points[k]['coord2d'] for k in ordered_keys]
            eik_l = [grid_points[k]['launch_eikonal'] for k in ordered_keys]
            amp_l = [grid_points[k]['amp_scale'] for k in ordered_keys]
            edge_vid_cache: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}

            def get_edge_vertex(c_in: tuple[int, int], c_out: tuple[int, int]) -> int:
                ekey = (c_in, c_out)
                cached = edge_vid_cache.get(ekey)
                if cached is not None:
                    return cached
                task = edge_result[(g_fid, rk, c_in, c_out)]
                if float(task['t_in']) < SNAP_END_TOL:
                    vid = key_to_v[c_in]
                else:
                    p_b, k_b = task['best_p'], task['best_k']
                    disp = p_b - origin
                    vid = len(hits_l)
                    hits_l.append(task['best_hit'])
                    p_l.append(p_b)
                    c2_l.append(disp @ frame_xy)
                    eik_l.append(float(k_b @ disp))
                    amp_l.append(float(probe_amp_scale(meta, c2_l[-1], nominal_weight)))
                edge_vid_cache[ekey] = vid
                return vid

            cand_cells = {(ix + dx, iy + dy) for ix, iy in rmap for dx in (-1, 0) for dy in (-1, 0)}
            tris_raw: list[tuple[int, int, int]] = []
            areas_raw: list[float] = []

            for cx, cy in sorted(cand_cells):
                quad = [(cx, cy), (cx + 1, cy), (cx + 1, cy + 1), (cx, cy + 1)]
                launched_ring = [c for c in quad if c in grid_points]
                n_ring = len(launched_ring)
                if n_ring < 3:
                    continue
                in_flags = [c in rmap for c in launched_ring]
                n_in = sum(in_flags)
                if n_in == 0:
                    continue
                if n_in == n_ring:
                    _triangulate_cell_polygon(
                        [key_to_v[c] for c in launched_ring], c2_l, min_tri_area, tris_raw, areas_raw
                    )
                    continue

                if n_ring == 4 and n_in == 2 and (in_flags[0] == in_flags[2]):
                    s_idx = saddle_cells[(g_fid, cx, cy)]
                    s_hit = saddle_hits.get((s_idx, rk))
                    if s_hit is not None:
                        p_c, k_c = saddle_p_list[s_idx], saddle_k_list[s_idx]
                        disp_c = p_c - origin
                        vc = len(hits_l)
                        hits_l.append(s_hit)
                        p_l.append(p_c)
                        c2_l.append(disp_c @ frame_xy)
                        eik_l.append(float(k_c @ disp_c))
                        amp_l.append(float(probe_amp_scale(meta, c2_l[-1], nominal_weight)))
                        ring_poly: list[int] = []
                        for m in range(4):
                            ca, cb = launched_ring[m], launched_ring[(m + 1) % 4]
                            ia, ib = in_flags[m], in_flags[(m + 1) % 4]
                            if ia:
                                ring_poly.append(key_to_v[ca])
                            if ia and not ib:
                                ring_poly.append(get_edge_vertex(ca, cb))
                            elif not ia and ib:
                                ring_poly.append(get_edge_vertex(cb, ca))
                        cleaned_ring: list[int] = []
                        for vid in ring_poly:
                            if not cleaned_ring or cleaned_ring[-1] != vid:
                                cleaned_ring.append(vid)
                        while len(cleaned_ring) > 1 and cleaned_ring[-1] == cleaned_ring[0]:
                            cleaned_ring.pop()
                        if len(cleaned_ring) >= 3:
                            sc_pt = c2_l[vc]
                            for m in range(len(cleaned_ring)):
                                v1, v2 = cleaned_ring[m], cleaned_ring[(m + 1) % len(cleaned_ring)]
                                if v1 == v2:
                                    continue
                                s1, s2 = c2_l[v1], c2_l[v2]
                                a2 = abs(float((s1[0] - sc_pt[0]) * (s2[1] - sc_pt[1]) - (s1[1] - sc_pt[1]) * (s2[0] - sc_pt[0])))
                                if a2 > min_tri_area:
                                    tris_raw.append((vc, v1, v2))
                                    areas_raw.append(a2)
                    else:
                        for m in range(4):
                            if not in_flags[m]:
                                continue
                            ca = launched_ring[m]
                            _triangulate_cell_polygon(
                                [
                                    key_to_v[ca],
                                    get_edge_vertex(ca, launched_ring[(m + 1) % 4]),
                                    get_edge_vertex(ca, launched_ring[(m - 1) % 4]),
                                ],
                                c2_l, min_tri_area, tris_raw, areas_raw,
                            )
                    continue

                poly: list[int] = []
                for m in range(n_ring):
                    ca, cb = launched_ring[m], launched_ring[(m + 1) % n_ring]
                    ia, ib = in_flags[m], in_flags[(m + 1) % n_ring]
                    if ia:
                        poly.append(key_to_v[ca])
                    if ia and not ib:
                        poly.append(get_edge_vertex(ca, cb))
                    elif not ia and ib:
                        poly.append(get_edge_vertex(cb, ca))
                _triangulate_cell_polygon(poly, c2_l, min_tri_area, tris_raw, areas_raw)

            try:
                g_out[rk] = _compact_route_mesh(hits_l, p_l, c2_l, eik_l, amp_l, tris_raw, areas_raw, base_count)
            except ValueError as exc:
                g_out[rk] = exc

    return all_out


def resolve_route_meshes(
    model: dict,
    detector_id: str,
    field_id: str,
    wave_nm: float,
    routes: dict[tuple, list[dict]],
    grid_meta: dict,
    *,
    jones_uv=None,
    compiled_cache: list | None = None,
    strict_base_coverage: bool = True,
) -> dict[tuple, ResolvedRouteMesh | ValueError]:
    """Single-group wrapper around `resolve_route_meshes_batch`."""
    return resolve_route_meshes_batch(
        model,
        detector_id,
        wave_nm,
        {field_id: routes},
        {(field_id, float(wave_nm)): grid_meta},
        jones_uv=jones_uv,
        compiled_cache=compiled_cache,
        strict_base_coverage=strict_base_coverage,
    )[field_id]


def _iter_triangle_bary(xy_pts: np.ndarray, triangles: np.ndarray, x: np.ndarray, y: np.ndarray, tol: float):
    """Shared AABB + barycentric iterator for exact non-convex triangle mesh rasterization."""
    for tri in triangles:
        uv = xy_pts[tri]
        ab = uv[1] - uv[0]
        ac = uv[2] - uv[0]
        area = float(ab[0] * ac[1] - ab[1] * ac[0])
        if abs(area) <= 1e-24:
            continue
        low = uv.min(axis=0) - 1e-12
        high = uv.max(axis=0) + 1e-12
        ix = slice(int(np.searchsorted(x, low[0])), int(np.searchsorted(x, high[0], side='right')))
        iy = slice(int(np.searchsorted(y, low[1])), int(np.searchsorted(y, high[1], side='right')))
        if ix.start == ix.stop or iy.start == iy.stop:
            continue
        xx, yy = np.meshgrid(x[ix], y[iy])
        coord = np.stack((xx, yy), axis=-1)
        wb = _cross2(coord - uv[0], ac) / area
        wc = _cross2(ab, coord - uv[0]) / area
        wa = 1.0 - wb - wc
        inside = np.minimum(np.minimum(wa, wb), wc) >= -tol
        if np.any(inside):
            yield tri, ix, iy, wa, wb, wc, inside


def rasterize_triangle_mask(
    xy_pts: np.ndarray,
    triangles: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    tol: float = 1e-10,
) -> np.ndarray:
    """Exact 2D occupancy mask of a (possibly non-convex or holed) triangle mesh on a (len(y), len(x)) grid."""
    mask = np.zeros((len(y), len(x)), dtype=bool)
    for _tri, ix, iy, _wa, _wb, _wc, inside in _iter_triangle_bary(xy_pts, triangles, x, y, tol):
        mask[iy, ix] |= inside
    return mask


def rasterize_triangle_values(
    xy_pts: np.ndarray,
    values_vert: np.ndarray,
    triangles: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear barycentric interpolation of vertex arrays over a (possibly non-convex) triangle mesh."""
    vals_v = np.asarray(values_vert)
    out = np.zeros((len(y), len(x), *vals_v.shape[1:]), dtype=vals_v.dtype)
    covered = np.zeros((len(y), len(x)), dtype=bool)
    for tri, ix, iy, wa, wb, wc, inside in _iter_triangle_bary(xy_pts, triangles, x, y, tol):
        use = inside & ~covered[iy, ix]
        if not np.any(use):
            continue
        w = np.stack((wa[use], wb[use], wc[use]), axis=-1)
        if vals_v.ndim == 1:
            out[iy, ix][use] = w @ vals_v[tri]
        else:
            out[iy, ix][use] = np.tensordot(w, vals_v[tri], axes=([1], [0]))
        covered[iy, ix] |= use
    return out, covered
