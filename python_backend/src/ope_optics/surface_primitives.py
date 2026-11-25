"""Unified surface profile primitives shared by sequential, non-sequential and 3D mesh engines.

Supports:
- Conic & Even Asphere ('conic', 'sphere')
- Cylindrical ('cylinder_u', 'cylinder_v')
- Zernike Freeform Sag ('zernike' or zernike overlay: 'fringe', 'noll', 'osa' up to arbitrary order)
- Bicubic Hermite C1 Grid Sag ('grid_sag' or grid_sag overlay for measured interferometer/FEA maps)

All operators evaluate in pure Cartesian coordinates (no polar 0/0 singularity at the vertex)
and support both NumPy batches and PyTorch float64 autograd via `Arrays`.
"""
from functools import lru_cache
import math
import numpy as np
from .arrays import Arrays
from .surface_ops import sag_gradient, conic_candidates

NP_OPS = Arrays('numpy')
VALID_PROFILES = ('conic', 'sphere', 'cylinder_u', 'cylinder_v', 'zernike', 'grid_sag')
ZERNIKE_SCHEMES = ('fringe', 'noll', 'osa')


@lru_cache(maxsize=64)
def zernike_mode_table(n_terms: int, indexing: str = 'fringe'):
    """Return tuple of (n, m_signed, norm_factor, poly_q_coeffs_high_to_low) for modes 0..n_terms-1.

    Each mode is Z(u, v) = norm * P(q) * H_m(u, v), where q = u^2 + v^2,
    H_0 = 1, H_{+m} = Re((u + i v)^m), H_{-m} = Im((u + i v)^m),
    and P(q) is a polynomial in q of degree (n - |m|) // 2.
    """
    if indexing not in ZERNIKE_SCHEMES:
        raise ValueError(f'Unsupported Zernike indexing {indexing!r}; choose from {ZERNIKE_SCHEMES}')
    if n_terms <= 0:
        return ()

    pairs = []
    if indexing == 'fringe':
        k_f = 0
        while len(pairs) < n_terms:
            if len(pairs) == 36:
                pairs.append((12, 0))
                k_f += 1
                continue
            for m_abs in range(k_f, -1, -1):
                n = 2 * k_f - m_abs
                if m_abs == 0:
                    pairs.append((n, 0))
                else:
                    pairs.append((n, m_abs))
                    if len(pairs) < n_terms:
                        pairs.append((n, -m_abs))
                if len(pairs) >= n_terms:
                    break
            k_f += 1
    elif indexing == 'noll':
        n = 0
        j = 1
        while len(pairs) < n_terms:
            for m_abs in range(n % 2, n + 1, 2):
                if m_abs == 0:
                    pairs.append((n, 0))
                    j += 1
                else:
                    # Noll convention: even j -> +m (cos), odd j -> -m (sin)
                    first_m = m_abs if (j % 2 == 0) else -m_abs
                    pairs.append((n, first_m))
                    j += 1
                    if len(pairs) < n_terms:
                        pairs.append((n, -first_m))
                        j += 1
                if len(pairs) >= n_terms:
                    break
            n += 1
    else:  # OSA/ANSI
        n = 0
        while len(pairs) < n_terms:
            for m in range(-n, n + 1, 2):
                pairs.append((n, m))
                if len(pairs) >= n_terms:
                    break
            n += 1

    out = []
    for n, m in pairs[:n_terms]:
        m_abs = abs(m)
        deg_q = (n - m_abs) // 2
        # p_coeffs[s] multiplies q^(deg_q - s) for s = 0 .. deg_q (Horner order: highest power first)
        p_coeffs = []
        for s in range(deg_q + 1):
            num = ((-1) ** s) * math.factorial(n - s)
            den = math.factorial(s) * math.factorial((n + m_abs) // 2 - s) * math.factorial(deg_q - s)
            p_coeffs.append(float(num) / float(den))
        if indexing == 'fringe':
            norm = 1.0
        else:
            norm = math.sqrt(float(n + 1)) if m_abs == 0 else math.sqrt(float(2 * (n + 1)))
        out.append((n, m, norm, tuple(p_coeffs)))
    return tuple(out)


def zernike_basis_and_grad(x, y, n_terms: int, norm_radius_mm: float, indexing: str = 'fringe', ops=NP_OPS):
    """Evaluate (B, dB/dx, dB/dy) each of shape (..., n_terms) using Cauchy-Riemann Cartesian recurrences."""
    if norm_radius_mm <= 0 or not math.isfinite(norm_radius_mm):
        raise ValueError('Zernike normalization radius must be finite and positive')
    table = zernike_mode_table(int(n_terms), indexing)
    inv_r = 1.0 / float(norm_radius_mm)
    u = x * inv_r
    v = y * inv_r
    q = u * u + v * v
    one = u * 0.0 + 1.0
    zero = u * 0.0
    max_m = max((abs(m) for _, m, _, _ in table), default=0)

    # Azimuthal Cartesian harmonics: C_m + i S_m = (u + i v)^m
    C = [one]
    S = [zero]
    for m in range(1, max_m + 1):
        C.append(u * C[m - 1] - v * S[m - 1])
        S.append(v * C[m - 1] + u * S[m - 1])

    vals, dxs, dys = [], [], []
    for _, m, norm, p_coeffs in table:
        m_abs = abs(m)
        if m == 0:
            H = one
            dH_du = zero
            dH_dv = zero
        elif m > 0:
            H = C[m_abs]
            dH_du = float(m_abs) * C[m_abs - 1]
            dH_dv = -float(m_abs) * S[m_abs - 1]
        else:
            H = S[m_abs]
            dH_du = float(m_abs) * S[m_abs - 1]
            dH_dv = float(m_abs) * C[m_abs - 1]

        # Horner evaluation of P(q) and dP/dq
        P = zero + p_coeffs[0]
        dP_dq = zero
        for c_val in p_coeffs[1:]:
            dP_dq = dP_dq * q + P
            P = P * q + c_val

        vals.append(norm * P * H)
        dZ_du = norm * (2.0 * u * dP_dq * H + P * dH_du)
        dZ_dv = norm * (2.0 * v * dP_dq * H + P * dH_dv)
        dxs.append(dZ_du * inv_r)
        dys.append(dZ_dv * inv_r)

    return ops.stack(vals), ops.stack(dxs), ops.stack(dys)


def eval_zernike_sag_grad(x, y, coeff_mm, norm_radius_mm: float, indexing: str = 'fringe', ops=NP_OPS):
    """Evaluate Zernike sag (mm) and Cartesian gradients (dz/dx, dz/dy) for vector/scalar inputs."""
    c = ops.array(coeff_mm)
    n_terms = int(c.shape[0]) if hasattr(c, 'shape') and len(c.shape) else 0
    if n_terms == 0:
        z0 = x * 0.0
        return z0, z0, z0
    B, dBx, dBy = zernike_basis_and_grad(x, y, n_terms, norm_radius_mm, indexing=indexing, ops=ops)
    return B @ c, dBx @ c, dBy @ c


def _prepare_grid_slopes(z_grid, dx: float, dy: float, ops=NP_OPS):
    """Compute C1 central/one-sided finite-difference nodal derivatives (zx, zy, zxy) on (ny, nx) grid."""
    xp = ops.xp
    ny, nx = z_grid.shape
    if nx >= 3:
        zx_mid = (z_grid[:, 2:] - z_grid[:, :-2]) / (2.0 * dx)
        zx_l = (z_grid[:, 1:2] - z_grid[:, 0:1]) / dx
        zx_r = (z_grid[:, -1:] - z_grid[:, -2:-1]) / dx
        zx = xp.concatenate([zx_l, zx_mid, zx_r], axis=1)
    elif nx == 2:
        s = (z_grid[:, 1:2] - z_grid[:, 0:1]) / dx
        zx = xp.concatenate([s, s], axis=1)
    else:
        zx = z_grid * 0.0

    if ny >= 3:
        zy_mid = (z_grid[2:, :] - z_grid[:-2, :]) / (2.0 * dy)
        zy_b = (z_grid[1:2, :] - z_grid[0:1, :]) / dy
        zy_t = (z_grid[-1:, :] - z_grid[-2:-1, :]) / dy
        zy = xp.concatenate([zy_b, zy_mid, zy_t], axis=0)
    elif ny == 2:
        s = (z_grid[1:2, :] - z_grid[0:1, :]) / dy
        zy = xp.concatenate([s, s], axis=0)
    else:
        zy = z_grid * 0.0

    if nx >= 3:
        zxy_mid = (zy[:, 2:] - zy[:, :-2]) / (2.0 * dx)
        zxy_l = (zy[:, 1:2] - zy[:, 0:1]) / dx
        zxy_r = (zy[:, -1:] - zy[:, -2:-1]) / dx
        zxy = xp.concatenate([zxy_l, zxy_mid, zxy_r], axis=1)
    elif nx == 2:
        s = (zy[:, 1:2] - zy[:, 0:1]) / dx
        zxy = xp.concatenate([s, s], axis=1)
    else:
        zxy = z_grid * 0.0
    return zx, zy, zxy


def validate_grid_sag(grid_spec):
    if grid_spec is None:
        return None
    if not isinstance(grid_spec, dict):
        raise ValueError('grid_sag must be an object')
    nx = int(grid_spec.get('nx', 0))
    ny = int(grid_spec.get('ny', 0))
    dx = float(grid_spec.get('dx_mm', 0.0))
    dy = float(grid_spec.get('dy_mm', 0.0))
    x0 = float(grid_spec.get('x0_mm', 0.0))
    y0 = float(grid_spec.get('y0_mm', 0.0))
    extrapolate = bool(grid_spec.get('extrapolate', False))
    if not (2 <= nx <= 2049 and 2 <= ny <= 2049 and dx > 0 and dy > 0 and all(math.isfinite(v) for v in (dx, dy, x0, y0))):
        raise ValueError('grid_sag requires nx, ny in [2, 2049] and positive finite dx_mm, dy_mm')
    raw_z = np.asarray(grid_spec.get('z_mm', []), dtype=np.float64)
    if raw_z.size != nx * ny or not np.all(np.isfinite(raw_z)):
        raise ValueError(f'grid_sag.z_mm must contain {ny}x{nx} finite values in mm')
    return dict(
        nx=nx,
        ny=ny,
        dx_mm=dx,
        dy_mm=dy,
        x0_mm=x0,
        y0_mm=y0,
        extrapolate=extrapolate,
        z_mm=raw_z.reshape(ny, nx).tolist(),
    )


def eval_grid_sag_grad(x, y, grid_spec, ops=NP_OPS, z_override=None):
    """Evaluate C1 bicubic Hermite spline sag (mm) and exact analytical gradients (dz/dx, dz/dy)."""
    xp = ops.xp
    nx = int(grid_spec['nx'])
    ny = int(grid_spec['ny'])
    dx = float(grid_spec['dx_mm'])
    dy = float(grid_spec['dy_mm'])
    x0 = float(grid_spec.get('x0_mm', 0.0))
    y0 = float(grid_spec.get('y0_mm', 0.0))
    extrapolate = bool(grid_spec.get('extrapolate', False))

    z_grid = ops.array(grid_spec['z_mm']).reshape((ny, nx)) if z_override is None else z_override.reshape((ny, nx))
    zx, zy, zxy = _prepare_grid_slopes(z_grid, dx, dy, ops=ops)

    xmin = x0 - 0.5 * (nx - 1) * dx
    ymin = y0 - 0.5 * (ny - 1) * dy
    fx = (x - xmin) / dx
    fy = (y - ymin) / dy

    in_bounds = (fx >= -1e-9) & (fx <= (nx - 1) + 1e-9) & (fy >= -1e-9) & (fy <= (ny - 1) + 1e-9)
    fx_c = ops.clip(fx, 0.0, float(nx - 1) - 1e-12)
    fy_c = ops.clip(fy, 0.0, float(ny - 1) - 1e-12)

    ix_np = np.floor(np.asarray(ops.detach(fx_c), dtype=np.float64)).astype(np.int64)
    iy_np = np.floor(np.asarray(ops.detach(fy_c), dtype=np.float64)).astype(np.int64)
    ix_np = np.clip(ix_np, 0, nx - 2)
    iy_np = np.clip(iy_np, 0, ny - 2)

    tx = fx_c - ops.array(ix_np.astype(np.float64))
    ty = fy_c - ops.array(iy_np.astype(np.float64))

    # Cubic Hermite basis functions h00, h10, h01, h11 and derivatives
    tx2 = tx * tx
    tx3 = tx2 * tx
    ty2 = ty * ty
    ty3 = ty2 * ty

    h00x = 2.0 * tx3 - 3.0 * tx2 + 1.0
    h10x = tx3 - 2.0 * tx2 + tx
    h01x = -2.0 * tx3 + 3.0 * tx2
    h11x = tx3 - tx2

    dh00x = 6.0 * tx2 - 6.0 * tx
    dh10x = 3.0 * tx2 - 4.0 * tx + 1.0
    dh01x = -6.0 * tx2 + 6.0 * tx
    dh11x = 3.0 * tx2 - 2.0 * tx

    h00y = 2.0 * ty3 - 3.0 * ty2 + 1.0
    h10y = ty3 - 2.0 * ty2 + ty
    h01y = -2.0 * ty3 + 3.0 * ty2
    h11y = ty3 - ty2

    dh00y = 6.0 * ty2 - 6.0 * ty
    dh10y = 3.0 * ty2 - 4.0 * ty + 1.0
    dh01y = -6.0 * ty2 + 6.0 * ty
    dh11y = 3.0 * ty2 - 2.0 * ty

    def gather(arr2d, r_idx, c_idx):
        return arr2d[r_idx, c_idx]

    f00 = gather(z_grid, iy_np, ix_np)
    f10 = gather(z_grid, iy_np, ix_np + 1)
    f01 = gather(z_grid, iy_np + 1, ix_np)
    f11 = gather(z_grid, iy_np + 1, ix_np + 1)

    fx00 = gather(zx, iy_np, ix_np) * dx
    fx10 = gather(zx, iy_np, ix_np + 1) * dx
    fx01 = gather(zx, iy_np + 1, ix_np) * dx
    fx11 = gather(zx, iy_np + 1, ix_np + 1) * dx

    fy00 = gather(zy, iy_np, ix_np) * dy
    fy10 = gather(zy, iy_np, ix_np + 1) * dy
    fy01 = gather(zy, iy_np + 1, ix_np) * dy
    fy11 = gather(zy, iy_np + 1, ix_np + 1) * dy

    fxy00 = gather(zxy, iy_np, ix_np) * (dx * dy)
    fxy10 = gather(zxy, iy_np, ix_np + 1) * (dx * dy)
    fxy01 = gather(zxy, iy_np + 1, ix_np) * (dx * dy)
    fxy11 = gather(zxy, iy_np + 1, ix_np + 1) * (dx * dy)

    # Evaluate H_x^T @ M @ H_y
    c0 = h00x * f00 + h01x * f10 + h10x * fx00 + h11x * fx10
    c1 = h00x * f01 + h01x * f11 + h10x * fx01 + h11x * fx11
    d0 = h00x * fy00 + h01x * fy10 + h10x * fxy00 + h11x * fxy10
    d1 = h00x * fy01 + h01x * fy11 + h10x * fxy01 + h11x * fxy11

    dc0 = dh00x * f00 + dh01x * f10 + dh10x * fx00 + dh11x * fx10
    dc1 = dh00x * f01 + dh01x * f11 + dh10x * fx01 + dh11x * fx11
    dd0 = dh00x * fy00 + dh01x * fy10 + dh10x * fxy00 + dh11x * fxy10
    dd1 = dh00x * fy01 + dh01x * fy11 + dh10x * fxy01 + dh11x * fxy11

    z_val = c0 * h00y + c1 * h01y + d0 * h10y + d1 * h11y
    dz_dx = (dc0 * h00y + dc1 * h01y + dd0 * h10y + dd1 * h11y) / dx
    dz_dy = (c0 * dh00y + c1 * dh01y + d0 * dh10y + d1 * dh11y) / dy

    if not extrapolate:
        zero = z_val * 0.0
        z_val = xp.where(in_bounds, z_val, zero)
        dz_dx = xp.where(in_bounds, dz_dx, zero)
        dz_dy = xp.where(in_bounds, dz_dy, zero)
    return z_val, dz_dx, dz_dy


def has_freeform_terms(spec) -> bool:
    """Return True if a surface/stage dict or Surface dataclass has active Zernike or GridSag terms."""
    if isinstance(spec, dict):
        prof = spec.get('profile', 'conic')
        z_c = spec.get('zernike_coeff_mm') or ()
        g_s = spec.get('grid_sag')
    else:
        prof = getattr(spec, 'profile', 'conic')
        z_c = getattr(spec, 'zernike_coeff_mm', ()) or ()
        g_s = getattr(spec, 'grid_sag', None)
    return prof in ('zernike', 'grid_sag') or bool(len(z_c)) or (g_s is not None)


def eval_surface_sag_grad(x, y, curvature, conic, asphere, *, profile='conic',
                          zernike_coeff_mm=(), zernike_radius_mm=1.0, zernike_indexing='fringe',
                          grid_sag=None, grid_z_override=None, ops=NP_OPS):
    """Unified Cartesian sag & gradient (z, dz/dx, dz/dy, real) across all supported surface profiles."""
    if profile == 'cylinder_u':
        z, gx, _, real = sag_gradient(x, x * 0.0, curvature, conic, asphere, ops)
        gy = x * 0.0
    elif profile == 'cylinder_v':
        z, _, gy, real = sag_gradient(y * 0.0, y, curvature, conic, asphere, ops)
        gx = y * 0.0
    else:
        z, gx, gy, real = sag_gradient(x, y, curvature, conic, asphere, ops)

    if zernike_coeff_mm is not None and (hasattr(zernike_coeff_mm, 'shape') and zernike_coeff_mm.shape[0] > 0 or len(zernike_coeff_mm) > 0):
        zz, zgx, zgy = eval_zernike_sag_grad(x, y, zernike_coeff_mm, zernike_radius_mm, indexing=zernike_indexing, ops=ops)
        z = z + zz
        gx = gx + zgx
        gy = gy + zgy

    if grid_sag is not None or grid_z_override is not None:
        gz, ggx, ggy = eval_grid_sag_grad(x, y, grid_sag, ops=ops, z_override=grid_z_override)
        z = z + gz
        gx = gx + ggx
        gy = gy + ggy

    return z, gx, gy, real


def intersect_general_surface(lo, lk, curvature, conic, asphere, *, profile='conic',
                              zernike_coeff_mm=(), zernike_radius_mm=1.0, zernike_indexing='fringe',
                              grid_sag=None, grid_z_override=None, signed=False, touching=False, ops=NP_OPS):
    """General 3D local-frame intersection with implicit on-shell autograd support."""
    xp = ops.xp

    def residual(t):
        p = lo + t[:, None] * lk
        z, gx, gy, real = eval_surface_sag_grad(
            p[:, 0], p[:, 1], curvature, conic, asphere,
            profile=profile, zernike_coeff_mm=zernike_coeff_mm,
            zernike_radius_mm=zernike_radius_mm, zernike_indexing=zernike_indexing,
            grid_sag=grid_sag, grid_z_override=grid_z_override, ops=ops,
        )
        ft = lk[:, 2] - gx * lk[:, 0] - gy * lk[:, 1]
        return p[:, 2] - z, ft, real

    with ops.no_grad():
        c_det = float(curvature.detach()) if hasattr(curvature, 'detach') else float(np.asarray(curvature))
        k_det = float(conic.detach()) if hasattr(conic, 'detach') else float(np.asarray(conic))
        a_raw = asphere.detach() if hasattr(asphere, 'detach') else asphere
        a_det = tuple(float(v) for v in np.asarray(a_raw).ravel()) if len(asphere) else ()
        z_det = zernike_coeff_mm.detach().cpu().numpy() if hasattr(zernike_coeff_mm, 'detach') else zernike_coeff_mm
        g_det = grid_z_override.detach().cpu().numpy() if (grid_z_override is not None and hasattr(grid_z_override, 'detach')) else grid_z_override

        def residual_det(t):
            p = lo_d + t[:, None] * lk_d
            z, gx, gy, real = eval_surface_sag_grad(
                p[:, 0], p[:, 1], c_det, k_det, a_det,
                profile=profile, zernike_coeff_mm=z_det,
                zernike_radius_mm=zernike_radius_mm, zernike_indexing=zernike_indexing,
                grid_sag=grid_sag, grid_z_override=g_det, ops=NP_OPS,
            )
            ft = lk_d[:, 2] - gx * lk_d[:, 0] - gy * lk_d[:, 1]
            return p[:, 2] - z, ft, real

        lo_d = lo.detach().cpu().numpy() if hasattr(lo, 'detach') else np.asarray(lo, dtype=np.float64)
        lk_d = lk.detach().cpu().numpy() if hasattr(lk, 'detach') else np.asarray(lk, dtype=np.float64)
        kz = np.where(np.abs(lk_d[:, 2]) > 1e-12, lk_d[:, 2], 1.0)
        plane = -lo_d[:, 2] / kz

        # Seed from base conic along active transverse coordinates
        lo_c = lo_d.copy()
        lk_c = lk_d.copy()
        if profile == 'cylinder_u':
            lo_c[:, 1] = 0.0
            lk_c[:, 1] = 0.0
        elif profile == 'cylinder_v':
            lo_c[:, 0] = 0.0
            lk_c[:, 0] = 0.0

        c_float = float(c_det)
        k_float = float(k_det)
        candidates, disc = conic_candidates(lo_c, lk_c, c_float, k_float, NP_OPS)
        t_seed = plane.copy()
        best = np.full_like(plane, np.inf if not signed else np.inf)
        for cand in candidates:
            pt = lo_c + cand[:, None] * lk_c
            base_z, _, _, real_b = sag_gradient(pt[:, 0], pt[:, 1], c_float, k_float, (), NP_OPS)
            front = np.abs(pt[:, 2] - base_z) < 1e-7
            dist_ok = np.isfinite(cand) if signed else (cand > (-1e-7 if touching else 1e-9))
            usable = (disc >= 0) & dist_ok & front & real_b & np.isfinite(cand)
            metric = np.abs(cand) if signed else cand
            use = usable & (metric < best)
            t_seed = np.where(use, cand, t_seed)
            best = np.where(use, metric, best)

        t_np = t_seed
        for _ in range(64):
            f_v, ft_v, _ = residual_det(t_np)
            safe_ft = np.where(np.abs(ft_v) > 1e-12, ft_v, 1.0)
            step = np.clip(f_v / safe_ft, -500.0, 500.0)
            t_np = t_np - step
            if bool(np.all(np.abs(step) < 1e-12)):
                break
        f_v, ft_v, real_v = residual_det(t_np)
        min_t = -float('inf') if signed else (-1e-7 if touching else 1e-9)
        good_np = (t_np > min_t) & (np.abs(f_v) < 1e-8) & (np.abs(ft_v) > 1e-10) & real_v & np.isfinite(t_np)

    # Single implicit differentiation correction step in active backend (preserves exact PyTorch gradients!)
    t = ops.array(t_np)
    good = xp.as_tensor(good_np, dtype=xp.bool) if xp is not np else good_np
    f, ft, _ = residual(t)
    safe = xp.where(good, ft, ft * 0.0 + 1.0)
    t = t - xp.where(good, f / safe, f * 0.0)
    t = xp.where(good, t, t * 0.0)
    p = lo + t[:, None] * lk
    _, gx, gy, _ = eval_surface_sag_grad(
        p[:, 0], p[:, 1], curvature, conic, asphere,
        profile=profile, zernike_coeff_mm=zernike_coeff_mm,
        zernike_radius_mm=zernike_radius_mm, zernike_indexing=zernike_indexing,
        grid_sag=grid_sag, grid_z_override=grid_z_override, ops=ops,
    )
    normal = ops.unit(ops.stack([-gx, -gy, gx * 0.0 + 1.0]))
    return p, t, normal, good


def scalar_sag(x: float, y: float, R: float = 0.0, K: float = 0.0, a=(), profile: str = 'sphere',
               zernike_coeff_mm=(), zernike_radius_mm: float = 1.0, zernike_indexing: str = 'fringe',
               grid_sag=None) -> float:
    """Fast scalar sag evaluation (mm) shared by scene solids, edge barrels and 3D meshes."""
    xa = np.asarray([float(x)], dtype=np.float64)
    ya = np.asarray([float(y)], dtype=np.float64)
    c = 0.0 if not R else 1.0 / float(R)
    z, _, _, real = eval_surface_sag_grad(
        xa, ya, c, float(K), a,
        profile=profile,
        zernike_coeff_mm=zernike_coeff_mm,
        zernike_radius_mm=zernike_radius_mm,
        zernike_indexing=zernike_indexing,
        grid_sag=grid_sag,
        ops=NP_OPS,
    )
    if not bool(real[0]):
        return float('nan')
    return float(z[0])


def freeform_sag_bounds(half_x: float, half_y: float, R: float = 0.0, K: float = 0.0, a=(),
                        profile: str = 'sphere', zernike_coeff_mm=(), zernike_radius_mm: float = 1.0,
                        zernike_indexing: str = 'fringe', grid_sag=None):
    """Conservative sag [lo, hi] interval across aperture [-half_x, half_x] x [-half_y, half_y]."""
    gx = np.linspace(-half_x, half_x, 33)
    gy = np.linspace(-half_y, half_y, 33)
    xx, yy = np.meshgrid(gx, gy)
    c = 0.0 if not R else 1.0 / float(R)
    z, _, _, real = eval_surface_sag_grad(
        xx.ravel(), yy.ravel(), c, float(K), a,
        profile=profile,
        zernike_coeff_mm=zernike_coeff_mm,
        zernike_radius_mm=zernike_radius_mm,
        zernike_indexing=zernike_indexing,
        grid_sag=grid_sag,
        ops=NP_OPS,
    )
    if not np.all(real):
        return float('nan'), float('nan')
    pad = 0.05 * max(1e-3, float(np.ptp(z)))
    return float(np.min(z) - pad), float(np.max(z) + pad)
