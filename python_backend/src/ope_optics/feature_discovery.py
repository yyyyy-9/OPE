"""Sub-grid mask feature discovery for collimated rectangular launch grids.

Projects known aperture/zone/stop/block features along each angular mode's incident
direction onto the launch plane to seed discovery rays inside intervals that would
otherwise sit wholly between launch columns. Projection seeds discovery only: actual
route membership, fields, and boundary locations come strictly from SoA ray tracing.

All angular modes and wavelengths are batched into a SINGLE vectorized SoA trace call.
"""
from __future__ import annotations

import numpy as np

from .launch_grid import probe_amp_scale, trace_soa_probes
from .ns_batch import can_use_soa, compile_soa_scene


def _mask_features(obj):
    """Yield local (center_uv, half_widths_uv, is_curved) for stops, blocks, detectors, and zones."""
    p = obj.params
    if obj.type == 'stop':
        rectangular = p['shape'] == 'rectangle'
        size = (
            [p['opening_width_mm'], p['opening_height_mm']]
            if p['shape'] in ('rectangle', 'ellipse')
            else [p['opening_mm']] * 2
        )
        yield np.zeros(2), np.asarray(size) / 2.0, not rectangular
        if p['shape'] == 'annular' and p['inner_mm']:
            yield np.zeros(2), np.full(2, p['inner_mm'] / 2.0), True
    elif obj.type in ('block', 'detector'):
        yield np.zeros(2), np.array([p['width_mm'], p['height_mm']]) / 2.0, p.get('shape') == 'circle'
    for z in p.get('zones') or ():
        if z['shape'] == 'rectangle':
            bounds = np.array([
                z.get(axis + '_range_mm', [-p[size] / 2.0, p[size] / 2.0])
                for axis, size in (('u', 'width_mm'), ('v', 'height_mm'))
            ])
            yield bounds.mean(axis=1), (bounds[:, 1] - bounds[:, 0]) / 2.0, False
        elif z['shape'] in ('circle', 'annulus'):
            for name in ('radius_mm', 'outer_radius_mm', 'inner_radius_mm'):
                if z.get(name):
                    yield np.asarray(z['center_mm']), np.full(2, z[name]), True


def _feature_axes(axes: list[np.ndarray], meta: dict, objects: list, k: np.ndarray, budget: int) -> list[np.ndarray]:
    """Compute augmented 1D launch axes seeding strictly interior samples for sub-grid mask features."""
    frame = meta['frame']
    n = frame[:, 2]
    kn = float(k @ n)
    if abs(kn) < 1e-12:
        return axes
    proj = frame[:, :2].T @ (np.eye(3) - np.outer(k, n) / kn)
    low, high = np.array([[a[0], a[-1]] for a in axes]).T
    tol = 1e-10 * (high - low)
    cuts = [[a[0], a[-1]] for a in axes]
    seeds: list[list[float]] = [[], []]
    for obj in objects:
        offset = proj @ (obj.f['p'] - meta['origin'])
        matrix = proj @ obj.f['r'][:, :2]
        for center, half, curved in _mask_features(obj):
            c = offset + matrix @ center
            basis = matrix * half
            span = np.linalg.norm(basis, axis=1) if curved else np.abs(basis).sum(axis=1)
            lo, hi = np.maximum(low, c - span), np.minimum(high, c + span)
            if np.any(hi - lo <= tol):
                continue
            for d in range(2):
                cuts[d].extend([lo[d], hi[d]])
            if curved:
                if any(np.count_nonzero((a > lo[d]) & (a < hi[d])) < 3 for d, a in enumerate(axes)):
                    for d in range(2):
                        seeds[d].extend(np.linspace(lo[d], hi[d], 17)[1:-1])
                continue
            if abs(np.linalg.det(basis)) > np.finfo(float).eps * (np.linalg.norm(basis) ** 2):
                inverse = np.linalg.inv(basis)
                for gradient in inverse:
                    if min(abs(gradient)) <= 1e-10 * max(abs(gradient)):
                        continue
                    for d, a in enumerate(axes):
                        spacing = 0.65 / abs(gradient[d])
                        if spacing >= np.max(np.diff(a)):
                            continue
                        intervals = int(np.ceil((hi[d] - lo[d]) / spacing))
                        if intervals > len(a) + budget:
                            raise ValueError('Oblique mask discovery exceeds max_paths; restrict the region')
                        seeds[d].extend(np.linspace(lo[d], hi[d], intervals + 1))
            if np.all((lo > low + tol) | (hi < high - tol)):
                for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    pt = c + basis @ (np.asarray(signs) * (1.0 - 1e-5))
                    for d in range(2):
                        seeds[d].append(pt[d])
                for d in range(2):
                    inset = (hi[d] - lo[d]) * 1e-5
                    seeds[d].extend([lo[d] + inset, hi[d] - inset, c[d]])

    result = []
    for d, a in enumerate(axes):
        edges = sorted(set(cuts[d]))
        for left, right in zip(edges, edges[1:]):
            if right - left > 2.0 * tol[d] and not np.any((a > left + tol[d]) & (a < right - tol[d])):
                seeds[d].append(0.5 * (left + right))
        extra = []
        for value in sorted(seeds[d]):
            if not low[d] < value < high[d] or (extra and value - extra[-1] <= tol[d]):
                continue
            if np.min(abs(a - value)) > tol[d]:
                extra.append(value)
        result.append(np.sort(np.r_[a, extra]))
    return result


def discover_launch_features(model: dict, trace: dict, grid_metas: dict | None, jones_uv, compiled_cache: list) -> dict:
    """Seed genuine mesh-only discovery probes across all angular modes/wavelengths in ONE SoA batch.

    Leaves raw geometric ray counts, weights, and detector hits untouched.
    """
    if (
        not grid_metas
        or model.get('mode') != 'nonsequential'
        or model['illumination']['shape'] != 'rectangle'
        or jones_uv is None
        or not can_use_soa(model)
    ):
        return trace
    if not compiled_cache:
        compiled_cache.append(compile_soa_scene(model))
    scene = compiled_cache[0]

    p_chunks: list[np.ndarray] = []
    k_chunks: list[np.ndarray] = []
    lam_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    fidx_chunks: list[np.ndarray] = []
    field_ids: list[str] = []
    fid_to_idx: dict[str, int] = {}
    probe_group_fields: list[str] = []
    added = 0

    for (field, wave), meta in grid_metas.items():
        points = meta['grid_points']
        nx, ny = (max(idx[d] for idx in points) + 1 for d in range(2))
        if nx * ny != len(points) or min(nx, ny) < 2 or (0, 0) not in points:
            continue
        k = points[0, 0]['k']
        if any(np.max(abs(pt['k'] - k)) > 1e-12 for pt in points.values()):
            continue
        axes = [
            np.array([points[i, 0]['coord2d'][0] for i in range(nx)]),
            np.array([points[0, j]['coord2d'][1] for j in range(ny)]),
        ]
        budget = model['tracing']['max_paths'] - added
        x, y = _feature_axes(axes, meta, scene[1]['objects'], k, budget)
        count = len(x) * len(y) - len(points)
        if not count:
            continue
        if count > budget:
            raise ValueError('Mask discovery probes exceed max_paths; increase the budget or restrict the region')

        ix, iy = np.searchsorted(x, axes[0]), np.searchsorted(y, axes[1])
        grid = {}
        for (i, j), pt in points.items():
            idx = (int(ix[i]), int(iy[j]))
            grid[idx] = dict(pt, grid_idx=idx)
        new = [(i, j) for i in range(len(x)) for j in range(len(y)) if (i, j) not in grid]
        xy = np.array([(x[i], y[j]) for i, j in new], dtype=np.float64)
        disp = xy @ meta['frame'][:, :2].T
        pos = disp + meta['origin']
        weight = float(meta['nominal_weight'])
        scales = np.broadcast_to(probe_amp_scale(meta, xy, weight), len(new))
        for t, idx in enumerate(new):
            grid[idx] = dict(
                source_id=-(added + t + 1),
                grid_idx=idx,
                p=pos[t],
                k=k,
                coord2d=xy[t],
                launch_eikonal=float(k @ disp[t]),
                amp_scale=float(scales[t]),
                weight=weight,
            )
        meta.update(grid_points=grid, sid_to_grid={p['source_id']: idx for idx, p in grid.items()}, refined=True)

        physical_field = (meta.get('mode_info') or {}).get('field_id', field)
        pf_i = fid_to_idx.get(physical_field)
        if pf_i is None:
            pf_i = len(field_ids)
            fid_to_idx[physical_field] = pf_i
            field_ids.append(physical_field)
        p_chunks.append(pos)
        k_chunks.append(np.broadcast_to(k, pos.shape).copy())
        lam_chunks.append(np.full(count, float(wave), dtype=np.float64))
        w_chunks.append(np.full(count, weight, dtype=np.float64))
        fidx_chunks.append(np.full(count, pf_i, dtype=np.int32))
        probe_group_fields.extend([field] * count)
        added += count

    if not added:
        return trace

    hits = trace_soa_probes(
        model,
        scene,
        jones_uv,
        np.concatenate(p_chunks, axis=0),
        np.concatenate(k_chunks, axis=0),
        np.concatenate(lam_chunks, axis=0),
        np.concatenate(w_chunks, axis=0),
        np.concatenate(fidx_chunks, axis=0),
        field_ids,
    )
    extras = [
        dict(h, field_id=probe_group_fields[int(h['source_id']) - 1], source_id=-int(h['source_id']))
        for h in hits
    ]
    trace.setdefault('warnings', []).append(
        f'Field reconstruction added {added} mask discovery probes. Raw geometric counts '
        'and power use the original launch grid. Check convergence for indirect or curved footprints.'
    )
    return dict(trace, hits=[*trace['hits'], *extras])
