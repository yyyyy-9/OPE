"""Launch-grid metadata, extended-source irradiance scaling, angular-mode grouping, and batched SoA probes.

Shared single source of truth consumed by `spatial_coherence.py`, `field_tracing.py`,
`feature_discovery.py`, `boundary_mesh.py`, and `propagation.py`.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from .models import rotation_xyz
from .nonsequential import source_rays
from .ns_batch import trace_scene_soa


def uniform_reference_source(source: dict) -> dict:
    """Keep angular modes, pose, and sampling; replace only the transverse spatial profile with uniform."""
    ext = dict(source['extended'], spatial='uniform')
    for key in ('waist_mm', 'order', 'intensity_map', 'separable'):
        ext.pop(key, None)
    return dict(source, extended=ext)


def build_launch_grid_metas(source: dict, reference_source: dict | None = None) -> tuple[dict[tuple[str, float], dict], float]:
    """Build per-(mode_or_field_id, wavelength_nm) 2D regular launch grid metadata."""
    groups: dict[tuple[str, float], list[dict]] = defaultdict(list)
    descriptors: dict[str, dict] = {}
    extended = 'extended' in source
    profile = None
    local_xy = None
    irradiance = None
    mean_irradiance = 1.0
    if extended:
        from .extended_source import angular_modes, spatial_intensity, spatial_quadrature
        modes = angular_modes(source)
        if source['extended'].get('spatial', 'uniform') != 'uniform':
            profile = source
            local_xy, area_weights = spatial_quadrature(uniform_reference_source(source))
            irradiance = spatial_intensity(source, local_xy)
            mean_irradiance = float(area_weights @ irradiance)

    for ray in source_rays({'scene': {'source': reference_source or source}}):
        fid = ray.get('field_id', 'field_0')
        group = fid
        if extended:
            idx = ray['angle_mode_index']
            group = f'{fid}/angle[{idx}]'
            if group not in descriptors:
                ax, ay, w = map(float, modes[idx])
                descriptors[group] = dict(
                    field_id=fid,
                    mode_id=group,
                    angle_mode_index=idx,
                    local_x_mrad=ax,
                    local_y_mrad=ay,
                    angular_weight=w,
                )
        groups[(group, float(ray['lambda_nm']))].append(ray)

    frame = rotation_xyz(source['rotation'])
    dimensions = np.array([source['width_mm'], source['height_mm']], dtype=np.float64)
    shape = np.array([source['samples_x'], source['samples_y']], dtype=int)
    rectangle = source['shape'] == 'rectangle'
    step = dimensions / np.maximum(shape - 1 if rectangle else shape - (shape % 2), 1)
    area = float(dimensions.prod() * (1.0 if rectangle else np.pi / 4.0))
    cell_area = float(step.prod())

    metas: dict[tuple[str, float], dict] = {}
    for gkey, rays in groups.items():
        total_w = float(sum(r['weight'] for r in rays))
        density = total_w / max(area, 1e-30)
        origin = np.asarray(rays[0]['p'], dtype=np.float64)
        grid_points: dict[tuple[int, int], dict] = {}
        sid_to_grid: dict[int, tuple[int, int]] = {}
        center_xy = np.zeros(2, dtype=np.float64)
        if profile is not None:
            center_xy = -local_xy[0]
            density /= mean_irradiance
        nominal_density = (density * irradiance) if profile is not None else None
        for n, r in enumerate(rays):
            p_arr = np.asarray(r['p'], dtype=np.float64)
            k_arr = np.asarray(r['k'], dtype=np.float64)
            disp = p_arr - origin
            xy = disp @ frame[:, :2]
            g_idx = tuple(int(v) for v in np.rint(xy / step).astype(int))
            w_r = float(r['weight'])
            flux = density if nominal_density is None else nominal_density[n]
            scale = np.sqrt(flux / (w_r if extended else max(w_r, 1e-30)))
            grid_points[g_idx] = dict(
                source_id=r['source_id'],
                grid_idx=g_idx,
                p=p_arr,
                k=k_arr,
                coord2d=xy,
                launch_eikonal=float(k_arr @ disp),
                amp_scale=float(scale),
                weight=w_r,
            )
            sid_to_grid[r['source_id']] = g_idx
        metas[gkey] = dict(
            grid_points=grid_points,
            sid_to_grid=sid_to_grid,
            cell_area=cell_area,
            origin=origin,
            frame=frame,
            density=density,
            profile=profile,
            center_xy=center_xy,
            mode_info=descriptors.get(gkey[0]),
            nominal_weight=float(rays[0]['weight']),
        )
    return metas, cell_area


def mode_groups(trace: dict, metas: dict | None) -> dict:
    """Relabel reconstruction hits by incoherent angular mode while preserving the original trace dict."""
    if not metas or not any(m.get('mode_info') for m in metas.values()):
        return trace
    lookup = {sid: key for (key, _), meta in metas.items() for sid in meta['sid_to_grid']}
    return dict(trace, hits=[dict(h, field_id=lookup[h['source_id']]) for h in trace['hits']])


def physical_mode_labels(rows: list[dict], detector_archives: dict, metas: dict | None) -> None:
    """Expose physical optical field IDs in live results and attach angular-mode metadata to archives."""
    if not metas:
        return
    info = {key: m['mode_info'] for (key, _), m in metas.items() if m.get('mode_info')}
    if not info:
        return
    for row in rows:
        row['source_modes'] = [info[k] for k in row['field_ids']]
        row['field_ids'] = list(dict.fromkeys(m['field_id'] for m in row['source_modes']))
        for name in ('field_summaries', 'channel_operators', 'undersampled_stray_branches'):
            for item in row.get(name, []):
                item.update(info[item['field_id']])
        row['coherence_scope'] = (
            'Routes sum in complex amplitude within (field, wavelength, angular mode); '
            'distinct modes sum in intensity and Stokes.'
        )
    for entry in detector_archives.values():
        entry['source_modes'] = info


def probe_amp_scale(meta: dict, launch_xy: np.ndarray, weight: float):
    """Evaluate exact amplitude density scale sqrt(I(x,y) / ray_weight) at arbitrary launch coordinates."""
    density = meta['density']
    if meta.get('profile') is not None:
        from .extended_source import spatial_intensity
        density = density * spatial_intensity(meta['profile'], np.atleast_2d(launch_xy) - meta['center_xy'])
        if np.ndim(launch_xy) == 1:
            density = density[0]
    return np.sqrt(density / weight)


def trace_soa_probes(
    model: dict,
    compiled_cache: tuple,
    jones_uv,
    probe_p: np.ndarray,
    probe_k: np.ndarray,
    probe_lam: np.ndarray,
    probe_w: np.ndarray,
    probe_field_idx: np.ndarray,
    field_ids: list[str],
) -> list[dict]:
    """Trace one vectorized SoA batch of probe rays across arbitrary fields, angular modes, and wavelengths."""
    n = len(probe_p)
    if n == 0:
        return []
    w_arr = np.asarray(probe_w, dtype=np.float64)
    custom_src = dict(
        P=np.asarray(probe_p, dtype=np.float64),
        K=np.asarray(probe_k, dtype=np.float64),
        W=w_arr,
        W0=w_arr.copy(),
        lam=np.asarray(probe_lam, dtype=np.float64),
        field_idx=np.asarray(probe_field_idx, dtype=np.int32),
        field_ids=list(field_ids),
        pupil_center=np.zeros(n, dtype=bool),
        spatial_id=np.arange(1, n + 1, dtype=np.int64),
        source_id=np.arange(1, n + 1, dtype=np.int64),
        total_released=n,
        launched_power=float(np.sum(w_arr)),
        source_truncated_power=0.0,
        source_rejected_count=0,
    )
    res = trace_scene_soa(
        model,
        jones_uv=jones_uv,
        spatial=True,
        capture_hits=True,
        display_limit=0,
        custom_src=custom_src,
        compiled_cache=compiled_cache,
        probe_only=True,
    )
    if res['counts']['path_limit_rejected']:
        raise ValueError('Boundary probes exceeded the tracing path budget; increase max_paths')
    return res['hits']
