"""Reconstruct a paraxial camera field from geometric ray tubes.

A mesh belongs to ONE optical route, field and wavelength. Neighbours come from
the source grid, never detector bins. A tube carries its incident area measure
to the camera. Vertex phasors carry interface phase, OPL, and launch eikonal.
This is geometrical field transport on the sampled footprint (no edge diffraction).
"""
from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from .coherent import power, propagate
from .models import rotation_xyz
from .nonsequential import source_rays


MAX_MAP_PIXELS = 1024 * 1024
PARAXIAL_ANGLE_RAD = .1
GAUSS_NODES, GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(3)


def validate_source(source):
    if (source['kind'] != 'finite' or source.get('sampling', 'grid') != 'grid'
            or source['divergence_x_mrad'] or source['divergence_y_mrad']):
        raise ValueError('Full-aperture coherence requires a collimated finite beam on a regular source grid')
    if min(source['samples_x'], source['samples_y']) < 3:
        raise ValueError('Full-aperture coherence requires at least 3 x 3 source samples')


def _launch_samples(source):
    groups = defaultdict(list)
    for ray in source_rays({'scene': {'source': source}}):
        groups[(ray.get('field_id', 'field_0'), ray['lambda_nm'])].append(ray)
    frame = rotation_xyz(source['rotation'])
    dimensions = np.array([source['width_mm'], source['height_mm']])
    shape = np.array([source['samples_x'], source['samples_y']])
    rectangle = source['shape'] == 'rectangle'
    step = dimensions / (shape - 1 if rectangle else shape - shape % 2)
    # Odd ellipse grids include endpoints, even ones sample at half-cell offsets.
    area = dimensions.prod() * (1. if rectangle else np.pi / 4)
    samples = {}
    for rays in groups.values():
        density = sum(ray['weight'] for ray in rays) / area
        origin = rays[0]['p']
        for ray in rays:
            displacement = ray['p'] - origin
            xy = displacement @ frame[:, :2]
            samples[ray['source_id']] = (tuple(np.rint(xy / step).astype(int)), ray['p'],
                                         ray['k'] @ displacement, np.sqrt(density / ray['weight']))
    return samples, float(step.prod())


@dataclass
class Camera:
    nx: int
    ny: int
    size: np.ndarray
    frame: np.ndarray
    origin: np.ndarray

    @classmethod
    def from_element(cls, element):
        params = element['parameters']
        if element['type'] == 'interface':
            if params['geometry']['radius_mm'] or any(params['geometry'].get('asphere', [])):
                raise ValueError('Spatial coherent camera requires a planar detector')
            pixels, aperture = params['detector'], params['aperture']
        else:
            pixels = aperture = params
        nx, ny = pixels['pixels_x'], pixels['pixels_y']
        if nx * ny > MAX_MAP_PIXELS:
            raise ValueError(f'Full-aperture coherent camera map exceeds {MAX_MAP_PIXELS} pixels')
        return cls(nx, ny, np.array([aperture['width_mm'], aperture['height_mm']]),
                   rotation_xyz(element['rotation_deg']), np.asarray(element['position_mm']))

    @property
    def pitch(self):
        return self.size / [self.nx, self.ny]


def _mesh(indices):
    """Triangulate occupied neighbouring cells; preserve holes and disconnected footprints."""
    cells = {(x + dx, y + dy) for x, y in indices for dx in (-1, 0) for dy in (-1, 0)}
    triangles = []
    for x, y in sorted(cells):
        quad = [(x, y), (x+1, y), (x+1, y+1), (x, y+1)]
        corners = [indices[key] for key in quad if key in indices]
        if len(corners) >= 3:
            triangles.append(corners[:3])
            if len(corners) == 4:
                triangles.append([corners[0], corners[2], corners[3]])
    if not triangles or len(set(np.ravel(triangles))) != len(indices):
        raise ValueError('A coherent branch footprint is under-sampled; refine the 2D launch grid')
    return np.asarray(triangles)


def _check_transport(launches, histories, triangles):
    """A tube's signed projected section is quadratic along a straight segment.

    Check the interior extremum too: a point focus can invert both transverse
    axes without changing orientation at either end.
    """
    previous = np.asarray(launches)[triangles]
    for station in zip(*histories, strict=True):
        current = np.asarray([event['position_mm'] for event in station])[triangles]
        direction = np.asarray([event['direction_in'] for event in station])[triangles].mean(axis=1)
        p = previous[:, 1:] - previous[:, :1]
        q = current[:, 1:] - current[:, :1] - p
        def projected(a, b):
            return np.einsum('ij,ij->i', np.cross(a, b), direction)
        c = projected(p[:, 0], p[:, 1])
        b = projected(p[:, 0], q[:, 1]) + projected(q[:, 0], p[:, 1])
        a = projected(q[:, 0], q[:, 1])
        sign = np.sign(c)
        t = np.clip(np.divide(-.5*b, a, out=np.zeros_like(a), where=a!=0), 0, 1)
        floor = np.maximum(abs(c), abs(a+b+c)) * 1e-10
        if np.any((abs(c) <= floor) | (sign*(a+b+c) <= floor) | (sign*((a*t+b)*t+c) <= floor)):
            raise ValueError('Caustic or grazing ray-tube section; use a wave propagator for this route')
        previous = current


def _cross2(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


@dataclass
class Branch:
    uv: np.ndarray
    gradient: np.ndarray
    field: np.ndarray
    triangles: np.ndarray
    jacobian: np.ndarray
    side: int

    @classmethod
    def prepare(cls, hits, samples, cell_area, camera, wave):
        launch = [samples[h['source_id']] for h in hits]
        indices = {entry[0]: i for i, entry in enumerate(launch)}
        if len(indices) != len(hits):
            raise ValueError('Multiple arrivals on the same route and source point')
        triangles = _mesh(indices)
        histories = [hit['_spatial_history'] for hit in hits]
        _check_transport([entry[1] for entry in launch], histories, triangles)
        uv = np.asarray([[hit['u_mm'], hit['v_mm']] for hit in hits])
        local = (np.asarray([hit['position_mm'] for hit in hits]) - camera.origin) @ camera.frame
        if np.max(abs(local[:, 2])) > 1e-7 or not np.allclose(local[:, :2], uv, rtol=0, atol=1e-7):
            raise ValueError('Coherent camera hit coordinates must use one planar detector frame')
        tri_uv = uv[triangles]
        area = _cross2(tri_uv[:, 1]-tri_uv[:, 0], tri_uv[:, 2]-tri_uv[:, 0])
        if np.any(abs(area) < cell_area*1e-12) or (area.min() < 0 < area.max()):
            raise ValueError('Caustic or folded footprint on the coherent detector')
        k = np.asarray([hit['direction'] for hit in hits]) @ camera.frame
        if np.any(abs(k[:, 2]) < np.cos(PARAXIAL_ANGLE_RAD)) or k[:, 2].min()*k[:, 2].max() <= 0:
            raise ValueError('Full-aperture coherence requires paraxial incidence on one detector side (0.1 rad)')
        n_in = np.asarray([path[0]['index_before'] for path in histories])
        n_out = np.asarray([path[-1]['index_before'] for path in histories])
        gradient = (2*np.pi/(wave*1e-6)) * n_out[:, None] * k[:, :2]
        field = np.asarray([np.array(h['field']['re']) + 1j*np.array(h['field']['im']) for h in hits])
        source_opl = n_in * [entry[2] for entry in launch]
        field = propagate(field, source_opl, wave) * np.array([entry[3] for entry in launch])[:, None]
        # Factor out the known local plane-wave carrier. The residual phase and
        # slope variation across each tube must still be resolved.
        for a, b in ((0,1), (1,2), (2,0)):
            left, right = triangles[:, a], triangles[:, b]
            delta = uv[right] - uv[left]
            curvature = np.linalg.norm(gradient[right]-gradient[left], axis=1) * np.linalg.norm(delta, axis=1)
            phase = np.sum(.5*(gradient[left]+gradient[right])*delta, axis=1)
            overlap = np.sum(field[left].conj()*field[right], axis=1)
            nonzero = abs(overlap) > 1e-12*np.sqrt(power(field[left])*power(field[right]))
            if np.any(curvature > np.pi) or np.any(abs(np.angle(overlap[nonzero]*np.exp(-1j*phase[nonzero]))) > np.pi/2):
                raise ValueError('Route phase is under-sampled; refine the source grid')
        return cls(uv, gradient, field, triangles, np.sqrt(cell_area/abs(area)), int(np.sign(k[0, 2])))

    def on_grid(self, x, y, *, return_gradient=False):
        values = np.zeros((len(y), len(x), 3), complex)
        covered = np.zeros(values.shape[:2], bool)
        interior = np.zeros_like(covered)
        grads = np.zeros((len(y), len(x), 2), float) if return_gradient else None
        for tri, scale in zip(self.triangles, self.jacobian):
            uv = self.uv[tri]
            low, high = uv.min(axis=0)-1e-12, uv.max(axis=0)+1e-12
            ix = slice(np.searchsorted(x, low[0]), np.searchsorted(x, high[0], side='right'))
            iy = slice(np.searchsorted(y, low[1]), np.searchsorted(y, high[1], side='right'))
            if ix.start == ix.stop or iy.start == iy.stop:
                continue
            xx, yy = np.meshgrid(x[ix], y[iy])
            coord = np.stack((xx, yy), axis=-1)
            ab, ac = uv[1]-uv[0], uv[2]-uv[0]
            area = _cross2(ab, ac)
            wb, wc = _cross2(coord-uv[0], ac)/area, _cross2(ab, coord-uv[0])/area
            weights = np.stack((1-wb-wc, wb, wc), axis=-1)
            minimum = weights.min(axis=-1)
            if np.any(interior[iy, ix] & (minimum > 1e-9)):
                raise ValueError('Overlapping ray tubes on one route; single-valued detector field required')
            use = (minimum >= -1e-10) & ~covered[iy, ix]
            if not use.any():
                continue
            delta = coord[use, None] - uv
            phases = np.einsum('ntc,tc->nt', delta, self.gradient[tri])
            values[iy, ix][use] = scale * (weights[use]*np.exp(1j*phases)) @ self.field[tri]
            if return_gradient:
                grads[iy, ix][use] = weights[use] @ self.gradient[tri]
            covered[iy, ix] |= use
            interior[iy, ix] |= minimum > 1e-9
        if return_gradient:
            return values, covered, grads
        return values, covered

    def on_points(self, coords_uv):
        """Evaluate reconstructed complex vector field on an arbitrary (M, 2) array of (u, v) points."""
        pts = np.asarray(coords_uv, dtype=np.float64)
        n_pts = len(pts)
        values = np.zeros((n_pts, 3), dtype=np.complex128)
        covered = np.zeros(n_pts, dtype=bool)
        if n_pts == 0:
            return values, covered
        for tri, scale in zip(self.triangles, self.jacobian):
            uv = self.uv[tri]
            low, high = uv.min(axis=0) - 1e-12, uv.max(axis=0) + 1e-12
            cand = (
                (~covered)
                & (pts[:, 0] >= low[0]) & (pts[:, 0] <= high[0])
                & (pts[:, 1] >= low[1]) & (pts[:, 1] <= high[1])
            )
            if not np.any(cand):
                continue
            idx_c = np.flatnonzero(cand)
            c_pts = pts[idx_c]
            ab, ac = uv[1] - uv[0], uv[2] - uv[0]
            area = _cross2(ab, ac)
            wb = _cross2(c_pts - uv[0], ac) / area
            wc = _cross2(ab, c_pts - uv[0]) / area
            weights = np.stack((1.0 - wb - wc, wb, wc), axis=-1)
            minimum = weights.min(axis=-1)
            hit = minimum >= -1e-10
            if not np.any(hit):
                continue
            idx_h = idx_c[hit]
            w_h = weights[hit]
            delta = c_pts[hit, None, :] - uv
            phases = np.einsum('ntc,tc->nt', delta, self.gradient[tri])
            values[idx_h] = scale * (w_h * np.exp(1j * phases)) @ self.field[tri]
            covered[idx_h] = True
        return values, covered


PASSIVITY_REL_TOL = 1e-6
TRUNCATION_REL_WARN_TOL = 0.01
OMITTED_POWER_DEFINITION = (
    'budget.truncated (power dropped by max_events / max_paths / min_relative_weight; '
    'untraced_reflection from fresnel_split=False is tracked separately in untraced_reflection_power '
    'and total_untraced_power)'
)


def coherent_omitted_power_breakdown(budget):
    """Canonical single-source-of-truth omitted-power accounting shared across all coherent checkers."""
    b = budget or {}
    launched = float(b.get('launched', 1.0) or 1.0)
    truncated = max(0.0, float(b.get('truncated', 0.0) or 0.0))
    untraced_refl = max(0.0, float(b.get('untraced_reflection', 0.0) or 0.0))
    return dict(
        launched_power=launched,
        truncated_power=truncated,
        untraced_reflection_power=untraced_refl,
        omitted_incoherent_power=truncated,
        total_untraced_power=truncated + untraced_refl,
        omitted_power_definition=OMITTED_POWER_DEFINITION,
    )


def coherent_truncation_audit(budget, coherent_total_power, incoherent_total_power, *, extra_omitted_power: float = 0.0):
    """Assess coherent path-truncation error bound and passive energy conservation.

    In coherent amplitude summation, truncating even small incoherent power P_rem
    can perturb total coherent intensity by up to 2*sqrt(P_coh * P_rem) + P_rem
    (Cauchy-Schwarz cross-term bound), potentially causing passive reflections to exceed launched power.
    """
    acct = coherent_omitted_power_breakdown(budget)
    launched = acct['launched_power']
    truncated = acct['truncated_power']
    untraced_refl = acct['untraced_reflection_power']
    extra_om = max(0.0, float(extra_omitted_power or 0.0))
    omitted = acct['omitted_incoherent_power'] + extra_om
    p_coh = float(coherent_total_power)
    p_inc = float(incoherent_total_power)
    err_bound = 2.0 * math.sqrt(max(p_coh, 0.0) * omitted) + omitted
    rel_bound = err_bound / max(launched, 1e-30)
    passivity_exceeded = p_coh > launched * (1.0 + PASSIVITY_REL_TOL)
    status = 'passivity_violated' if passivity_exceeded else ('truncation_warning' if rel_bound > TRUNCATION_REL_WARN_TOL else 'within_bound')
    warning = None
    if passivity_exceeded:
        warning = (
            f'Coherent total power ({p_coh:.6g}) exceeds launched power ({launched:.6g}) '
            f'with truncated power {omitted:.4g} (amplitude bound ±{err_bound:.4g}). '
            'Increase tracing.max_events / max_paths or tighten min_relative_weight and run coherent convergence check.'
        )
    elif rel_bound > TRUNCATION_REL_WARN_TOL:
        warning = (
            f'Coherent truncation error bound is ±{100.0 * rel_bound:.2f}% of launched power '
            f'(truncated incoherent power={omitted:.4g}). Increase tracing.max_events or run convergence check.'
        )
    return dict(
        status=status,
        launched_power=launched,
        coherent_total_power=p_coh,
        incoherent_total_power=p_inc,
        truncated_power=truncated,
        untraced_reflection_power=untraced_refl,
        undersampled_stray_power=extra_om,
        omitted_incoherent_power=omitted,
        total_untraced_power=acct['total_untraced_power'] + extra_om,
        omitted_power_definition=OMITTED_POWER_DEFINITION,
        coherent_error_bound=err_bound,
        relative_error_bound=rel_bound,
        passivity_rel_tol=PASSIVITY_REL_TOL,
        passivity_exceeded=passivity_exceeded,
        warning=warning,
    )


def _camera_power(branches, camera, *, capture_quad=False):
    pitch = camera.pitch
    if len({branch.side for branch in branches}) != 1:
        raise ValueError('Cannot combine illumination of opposite detector faces')
    if len(branches) > 1:
        # Only the beat frequency matters for camera sampling; a common tilt cancels.
        gradients = np.concatenate([branch.gradient for branch in branches])
        if np.any(np.ptp(gradients, axis=0)*pitch > np.pi):
            raise ValueError('Interference fringes exceed pixel Nyquist; refine the detector grid')
    shape = (camera.ny, camera.nx)
    summed, separate = np.zeros(shape), np.zeros(shape)
    mask = np.zeros(shape, bool)
    branch_any = [np.zeros(shape, bool) for _ in branches]
    branch_all = [np.ones(shape, bool) for _ in branches]
    pixel_area = float(pitch.prod())
    scale_amp = math.sqrt(pixel_area)
    store_quad = bool(capture_quad and (len(branches) * camera.nx * camera.ny <= 262144))
    quad_fields = [np.zeros((9, *shape, 3), dtype=np.complex128) for _ in branches] if store_quad else None
    quad_weights = []
    q_idx = 0
    for node_y, wy in zip(GAUSS_NODES, GAUSS_WEIGHTS):
        y = (np.arange(camera.ny)+.5+.5*node_y)*pitch[1]-camera.size[1]/2
        for node_x, wx in zip(GAUSS_NODES, GAUSS_WEIGHTS):
            x = (np.arange(camera.nx)+.5+.5*node_x)*pitch[0]-camera.size[0]/2
            field = np.zeros((*shape, 3), complex)
            norm_w = float(wx * wy / 4.0)
            quad_weights.append(norm_w)
            weight = pixel_area * norm_w
            for bi, branch in enumerate(branches):
                local, valid = branch.on_grid(x, y)
                if store_quad:
                    quad_fields[bi][q_idx] = local * scale_amp
                field += local
                separate += weight*power(local)
                mask |= valid
                branch_any[bi] |= valid
                branch_all[bi] &= valid
            summed += weight*power(field)
            q_idx += 1
    if not mask.any():
        raise ValueError('Camera quadrature missed the reconstructed footprint; refine detector sampling')
    full_count = np.zeros(shape, int)
    any_partial = np.zeros(shape, bool)
    for b_any, b_all in zip(branch_any, branch_all):
        full_count += b_all.astype(int)
        any_partial |= (b_any & ~b_all)
    overlap_interior = (full_count >= 2) & ~any_partial
    if capture_quad:
        edge_quad = None
        if not store_quad and np.any(any_partial):
            ey, ex = np.nonzero(any_partial)
            k_edge = len(ey)
            edge_yx = np.stack((ey, ex), axis=-1).astype(np.int32)
            edge_fields = [np.zeros((9, k_edge, 3), dtype=np.complex128) for _ in branches]
            eq_idx = 0
            for node_y in GAUSS_NODES:
                v_q = (ey + 0.5 + 0.5 * node_y) * pitch[1] - camera.size[1] / 2.0
                for node_x in GAUSS_NODES:
                    u_q = (ex + 0.5 + 0.5 * node_x) * pitch[0] - camera.size[0] / 2.0
                    pts_q = np.stack((u_q, v_q), axis=-1)
                    for bi, branch in enumerate(branches):
                        ev, _ = branch.on_points(pts_q)
                        edge_fields[bi][eq_idx] = ev * scale_amp
                    eq_idx += 1
            edge_quad = (edge_yx, edge_fields)
        return summed, separate, mask, overlap_interior, quad_fields, np.asarray(quad_weights, dtype=np.float64), edge_quad
    return summed, separate, mask, overlap_interior


def _stats(image, separate, mask, overlap_interior=None, has_multi_route=True):
    low, high = float(np.min(image[mask])), float(np.max(image[mask]))
    vis = None
    if has_multi_route:
        region = overlap_interior if (overlap_interior is not None and int(overlap_interior.sum()) >= 2) else mask
        if int(region.sum()) >= 2:
            v_low, v_high = float(np.min(image[region])), float(np.max(image[region]))
            if v_high > 0:
                vis = (v_high - v_low) / (v_high + v_low)
    return dict(illuminated_pixels=int(mask.sum()), coherent_total_power=float(image.sum()),
                incoherent_total_power=float(separate.sum()), minimum_pixel_intensity=low, peak_pixel_intensity=high,
                fringe_visibility=vis)


def _route_label(route_tuple):
    return ' -> '.join(f'{sid}:{inter}' for sid, inter in route_tuple)


def reconstruct(model, trace, detector_id=None, archive_out=None):
    if any(trace['counts'].get(key) for key in ('source_truncated', 'source_rejected', 'path_limit_rejected')):
        raise ValueError('Coherent ray tubes were truncated by the path budget; increase max_paths')
    source = model['illumination']
    samples, cell_area = _launch_samples(source)
    elements = {e['id']: e for e in model['elements']}
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for hit in trace['hits']:
        if detector_id is not None and hit['detector_id'] != detector_id:
            continue
        if hit.get('field') is None:
            raise ValueError('Missing complex response in coherent camera path: '+str(hit.get('field_unavailable_reason')))
        route = tuple((e['surface_id'], e['interaction']) for e in hit['_spatial_history'])
        groups[(hit['detector_id'], hit['wavelength_nm'])][hit['field_id']][route].append(hit)
    rows = []
    det_archives = {}
    for (detector, wave), fields in sorted(groups.items()):
        camera = Camera.from_element(elements[detector])
        shape = (camera.ny, camera.nx)
        image, baseline, valid = np.zeros(shape), np.zeros(shape), np.zeros(shape, bool)
        overlap_int = np.zeros(shape, bool)
        summaries = []
        max_routes = 0
        if archive_out is not None:
            u_centers = (np.arange(camera.nx) + .5) * camera.pitch[0] - camera.size[0] / 2.
            v_centers = (np.arange(camera.ny) + .5) * camera.pitch[1] - camera.size[1] / 2.
            det_entry = det_archives.setdefault(detector, dict(camera=camera, u_mm=u_centers, v_mm=v_centers, waves=[]))
            wave_routes = {}
            wave_quad_routes = {}
            wave_grad_routes = {}
            wave_edge_quad_routes = {}
            quad_w_arr = None
        undersampled_stray = []
        omitted_stray_power = 0.0
        for field_id, routes in fields.items():
            route_keys = list(routes.keys())
            group_ray_power = sum(sum(float(h.get('weight', 0.0)) for h in routes[rk]) for rk in route_keys)
            prepared_keys = []
            branches = []
            deferred_strays = []
            for rk in route_keys:
                try:
                    br = Branch.prepare(routes[rk], samples, cell_area, camera, wave)
                except ValueError as exc:
                    if 'footprint is under-sampled' in str(exc):
                        r_pow = sum(float(h.get('weight', 0.0)) for h in routes[rk])
                        if group_ray_power > 0.0 and (r_pow / group_ray_power) < 1e-3:
                            deferred_strays.append((rk, len(routes[rk]), r_pow))
                            continue
                    raise
                prepared_keys.append(rk)
                branches.append(br)
            if not branches:
                raise ValueError('A coherent branch footprint is under-sampled; refine the 2D launch grid')
            for rk, n_h, r_pow in deferred_strays:
                omitted_stray_power += r_pow
                undersampled_stray.append(dict(
                    field_id=field_id,
                    route=_route_label(rk),
                    hits=n_h,
                    power_weight=r_pow,
                ))
            route_keys = prepared_keys
            max_routes = max(max_routes, len(route_keys))
            if archive_out is not None:
                one, separate, mask, ov_mask, q_fields, quad_w_arr, edge_quad = _camera_power(branches, camera, capture_quad=True)
            else:
                one, separate, mask, ov_mask = _camera_power(branches, camera)
            image += one
            baseline += separate
            valid |= mask
            overlap_int |= ov_mask
            summaries.append(dict(field_id=field_id, samples=sum(len(routes[rk]) for rk in route_keys), routes=len(route_keys),
                                  **_stats(one, separate, mask, ov_mask, len(route_keys) >= 2)))
            if archive_out is not None:
                scale_amp = np.sqrt(float(camera.pitch.prod()))
                for bi, (rk, br) in enumerate(zip(route_keys, branches)):
                    rlabel = _route_label(rk)
                    if q_fields is not None:
                        e_grid, v_grid = br.on_grid(u_centers, v_centers)
                        wave_routes[(field_id, rlabel)] = (e_grid * scale_amp, v_grid)
                        wave_quad_routes[(field_id, rlabel)] = q_fields[bi]
                    else:
                        e_grid, v_grid, g_grid = br.on_grid(u_centers, v_centers, return_gradient=True)
                        wave_routes[(field_id, rlabel)] = (e_grid * scale_amp, v_grid)
                        wave_grad_routes[(field_id, rlabel)] = g_grid
                        if edge_quad is not None:
                            wave_edge_quad_routes[(field_id, rlabel)] = (edge_quad[0], edge_quad[1][bi])
        if archive_out is not None:
            q_offsets = np.asarray(
                [[0.5 * nx_n * camera.pitch[0], 0.5 * ny_n * camera.pitch[1]]
                 for ny_n in GAUSS_NODES for nx_n in GAUSS_NODES],
                dtype=np.float64,
            )
            det_entry['waves'].append(dict(
                wavelength_nm=float(wave), pixel_power=image, incoherent_power=baseline,
                valid_pixels=valid, interior_pixels=overlap_int, field_ids=list(fields.keys()),
                wave_routes=wave_routes,
                wave_quad_routes=wave_quad_routes if (wave_quad_routes and len(wave_quad_routes) == len(wave_routes)) else None,
                wave_grad_routes=wave_grad_routes if (wave_grad_routes and len(wave_grad_routes) == len(wave_routes)) else None,
                wave_edge_quad_routes=wave_edge_quad_routes if wave_edge_quad_routes else None,
                quad_weights=quad_w_arr,
                quad_offsets_uv=q_offsets,
            ))
        st = _stats(image, baseline, valid, overlap_int, max_routes >= 2)
        audit = coherent_truncation_audit(trace.get('budget'), st['coherent_total_power'], st['incoherent_total_power'], extra_omitted_power=omitted_stray_power)
        row_out = dict(detector_id=detector, wavelength_nm=wave, spatial_coherence='coherent',
                       samples=sum(s['samples'] for s in summaries), pixels_xy=[camera.nx, camera.ny],
                       detector_size_mm=camera.size.tolist(), field_ids=list(fields), field_summaries=summaries,
                       pixel_power=image.tolist(), valid_pixels=valid.tolist(),
                       **st,
                       truncation_audit=audit,
                       visibility_scope='Michelson contrast of interior multi-branch overlap pixels',
                       coherence_scope='route fields summed within field and wavelength; independent field powers added',
                       pixel_measure='relative power per pixel, 3 x 3 Gauss quadrature over sampled ray-tube footprints')
        if undersampled_stray:
            row_out['undersampled_stray_branches'] = undersampled_stray
        rows.append(row_out)
    if archive_out is not None:
        archive_out.update(det_archives)
    return rows
