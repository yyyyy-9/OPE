"""Unified surface-scattering, generalized grating phase, local Jones, spatial zone,
and external k_parallel-tabulated RCWA/LIVIA channel operators.

Single source of truth shared by schema validation (`scene.py`), fail-fast engine guards
(`propagation.py`), and the vectorized SoA non-sequential propagator (`ns_batch.py`).
All runtime paths operate on NumPy arrays with strict passivity enforcement.
"""
from __future__ import annotations

import copy
import math
import re
import numpy as np

from . import coherent
from .arrays import Arrays
from .interactions import reflect

NP_OPS = Arrays('numpy')
ZONE_ID_RE = re.compile(r'^[a-zA-Z0-9_-]{1,32}$')
JONES_KIND_ALIASES = {
    'bypass': 'bypass',
    'transparent': 'bypass',
    'identity': 'bypass',
    'absorb': 'absorb',
    'block': 'absorb',
    'polarizer': 'polarizer',
    'analyzer': 'polarizer',
    'waveplate': 'waveplate',
    'retarder': 'waveplate',
    'rotator': 'rotator',
    'custom': 'custom',
}
SCATTER_TABLE_AXES = ('k_par_over_k0', 'angle_deg', 'k_par_rad_mm')


def _finite_num(val, name: str, lo: float = -math.inf, hi: float = math.inf) -> float:
    if type(val) not in (int, float) or not math.isfinite(val) or not (lo <= val <= hi):
        raise ValueError(f'{name}: finite number outside allowed range [{lo}, {hi}]')
    return float(val)


def _bool_val(val, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f'{name}: expected boolean')
    return val


def _parse_complex_2x2(raw, name: str) -> tuple[np.ndarray, list]:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (2, 2, 2) or not np.all(np.isfinite(arr)):
        raise ValueError(f'{name}: requires a finite 2x2 matrix of [re, im] pairs')
    return (arr[..., 0] + 1j * arr[..., 1]).astype(np.complex128), arr.tolist()


def check_passive_2x2(j_mat: np.ndarray, name: str, *, tol: float = 1e-9) -> float:
    """Verify spectral norm ||J||_2^2 = lambda_max(J^dagger J) <= 1 for (2,2) or batched (...,2,2)."""
    j = np.asarray(j_mat, dtype=np.complex128)
    gram = np.matmul(np.swapaxes(j.conj(), -1, -2), j)
    herm = 0.5 * (gram + np.swapaxes(gram.conj(), -1, -2))
    eigs = np.linalg.eigvalsh(herm)
    max_eig = float(np.max(eigs))
    if not math.isfinite(max_eig) or max_eig > 1.0 + tol:
        raise ValueError(f'{name}: non-passive Jones operator (max spectral norm = {max_eig:.6g} > 1)')
    return max_eig


def check_passive_sum_2x2(j_mats: list[np.ndarray], name: str, *, tol: float = 1e-9) -> float:
    """Verify combined channel passivity lambda_max(sum_m J_m^dagger J_m) <= 1."""
    if not j_mats:
        return 0.0
    m_tot = np.zeros((2, 2), dtype=np.complex128)
    for jm in j_mats:
        j = np.asarray(jm, dtype=np.complex128)
        m_tot += j.conj().T @ j
    herm = 0.5 * (m_tot + m_tot.conj().T)
    max_eig = float(np.max(np.linalg.eigvalsh(herm)))
    if not math.isfinite(max_eig) or max_eig > 1.0 + tol:
        raise ValueError(
            f'{name}: multi-order grating channels exceed passive energy limit '
            f'(max spectral norm = {max_eig:.6g} > 1)'
        )
    return max_eig


# ---------------------------------------------------------------------------
# 1. Generalized Grating Phase Phi(u, v) & VLS Coeffs
# ---------------------------------------------------------------------------

def validate_vls_coeffs(raw, name: str) -> list[float]:
    if not isinstance(raw, (list, tuple)) or not (1 <= len(raw) <= 16):
        raise ValueError(f'{name}: requires a non-empty list of 1..16 finite VLS polynomial coefficients [h1, h2, ...]')
    return [_finite_num(v, f'{name}[{i}]', -1e9, 1e9) for i, v in enumerate(raw)]


def validate_phase_poly(raw, name: str) -> dict:
    """Validate 2D polynomial phase surface Phi(u, v) = sum c_k u^p v^q (in rad or cycles)."""
    if isinstance(raw, list):
        units = 'rad'
        raw_terms = raw
    elif isinstance(raw, dict):
        units = raw.get('units', 'rad')
        if units not in ('rad', 'cycles'):
            raise ValueError(f'{name}.units must be "rad" or "cycles"')
        raw_terms = raw.get('terms')
    else:
        raise ValueError(f'{name}: expected list of [p, q, coeff] terms or {{"units", "terms"}} object')
    if not isinstance(raw_terms, list) or not (1 <= len(raw_terms) <= 64):
        raise ValueError(f'{name}.terms: expected 1..64 [p, q, coeff] terms')
    terms = []
    for idx, row in enumerate(raw_terms):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f'{name}.terms[{idx}]: expected [p, q, coeff]')
        p_exp, q_exp, c_val = row
        if type(p_exp) is not int or type(q_exp) is not int or p_exp < 0 or q_exp < 0 or (p_exp + q_exp) > 12:
            raise ValueError(f'{name}.terms[{idx}]: exponents (p, q) must be integers >= 0 with p + q <= 12')
        c_f = _finite_num(c_val, f'{name}.terms[{idx}].coeff', -1e12, 1e12)
        terms.append([p_exp, q_exp, c_f])
    return dict(units=units, terms=terms)


def has_generalized_phase(params: dict) -> bool:
    if params.get('vls_coeffs') is not None or params.get('phase_poly') is not None:
        return True
    return abs(float(params.get('phase_origin_rad', 0.0))) > 1e-15


def eval_grating_phase_and_grad(
    u_surf: np.ndarray,
    v_surf: np.ndarray,
    *,
    grooves_mm: float,
    groove_angle_deg: float = 90.0,
    vls_coeffs=None,
    phase_poly=None,
    phase_origin_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact groove-count potential N(u, v) [cycles] and surface gradient (dN/du, dN/dv) [cycles/mm].

    For constant grating (vls_coeffs=None, phase_poly=None, phase_origin_rad=0):
      N(u, v) = G_0 * (u*sin(phi) - v*cos(phi)),
      dN/du = G_0*sin(phi), dN/dv = -G_0*cos(phi).
    Fermat stationary-phase consistency holds identically: k_out,tan = k_in,tan + (m*lambda/n1)*grad_surf(N),
    and coherent spatial phase is exp(2*pi*i * m * N(u, v)).
    """
    u_s = np.asarray(u_surf, dtype=np.float64)
    v_s = np.asarray(v_surf, dtype=np.float64)
    phi = math.radians(float(groove_angle_deg))
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    g0 = float(grooves_mm)
    u_g = u_s * sin_p - v_s * cos_p

    cycles = g0 * u_g + (float(phase_origin_rad) / (2.0 * math.pi))
    g_u = np.full_like(u_s, g0 * sin_p, dtype=np.float64)
    g_v = np.full_like(v_s, -g0 * cos_p, dtype=np.float64)

    if vls_coeffs:
        g_extra = np.zeros_like(u_g)
        ug_pow = u_g.copy()
        for k_idx, hk in enumerate(vls_coeffs, start=1):
            hk_f = float(hk)
            g_extra += hk_f * ug_pow
            ug_next = ug_pow * u_g
            cycles += (hk_f / (k_idx + 1)) * ug_next
            ug_pow = ug_next
        g_u += g_extra * sin_p
        g_v -= g_extra * cos_p

    if phase_poly:
        scale = 1.0 if phase_poly.get('units', 'rad') == 'cycles' else (1.0 / (2.0 * math.pi))
        for p_exp, q_exp, c_val in phase_poly['terms']:
            c_cyc = float(c_val) * scale
            if c_cyc == 0.0:
                continue
            up = np.ones_like(u_s) if p_exp == 0 else (u_s ** p_exp)
            vq = np.ones_like(v_s) if q_exp == 0 else (v_s ** q_exp)
            cycles += c_cyc * up * vq
            if p_exp >= 1:
                up_m1 = np.ones_like(u_s) if p_exp == 1 else (u_s ** (p_exp - 1))
                g_u += (p_exp * c_cyc) * up_m1 * vq
            if q_exp >= 1:
                vq_m1 = np.ones_like(v_s) if q_exp == 1 else (v_s ** (q_exp - 1))
                g_v += (q_exp * c_cyc) * up * vq_m1

    return cycles, g_u, g_v


# ---------------------------------------------------------------------------
# 2. External k_parallel / Angle-Tabulated RCWA / LIVIA Scattering Table
# ---------------------------------------------------------------------------

def _table_matrices_from_spec(table: dict, name: str, nw: int, nc: int) -> tuple[np.ndarray, dict]:
    """Parse complex (Nw, Nc, 2, 2) Jones grid from full `jones` or diagonal TE/TM arrays."""
    has_w = table.get('wavelengths_nm') is not None
    if table.get('jones') is not None:
        raw_j = np.asarray(table['jones'], dtype=np.float64)
        expected = (nw, nc, 2, 2, 2) if has_w else (nc, 2, 2, 2)
        if raw_j.shape != expected or not np.all(np.isfinite(raw_j)):
            raise ValueError(f'{name}.jones: expected finite array of shape {expected}, got {raw_j.shape}')
        j_c = (raw_j[..., 0] + 1j * raw_j[..., 1]).astype(np.complex128)
        if not has_w:
            j_c = j_c[None, ...]
        return j_c, dict(jones=raw_j.tolist())

    # Convenient diagonal TE/TM efficiency + phase table
    eff_shape = (nw, nc) if has_w else (nc,)
    if table.get('te_efficiency') is None or table.get('tm_efficiency') is None:
        raise ValueError(f'{name}: requires either "jones" or ("te_efficiency", "tm_efficiency") arrays')
    te_e = np.asarray(table['te_efficiency'], dtype=np.float64)
    tm_e = np.asarray(table['tm_efficiency'], dtype=np.float64)
    te_p = np.asarray(table.get('te_phase_rad', np.zeros(eff_shape)), dtype=np.float64)
    tm_p = np.asarray(table.get('tm_phase_rad', np.zeros(eff_shape)), dtype=np.float64)
    for key, arr in (('te_efficiency', te_e), ('tm_efficiency', tm_e), ('te_phase_rad', te_p), ('tm_phase_rad', tm_p)):
        if arr.shape != eff_shape or not np.all(np.isfinite(arr)):
            raise ValueError(f'{name}.{key}: expected finite array of shape {eff_shape}, got {arr.shape}')
    if np.any((te_e < 0.0) | (te_e > 1.0)) or np.any((tm_e < 0.0) | (tm_e > 1.0)):
        raise ValueError(f'{name}: te_efficiency and tm_efficiency must be in [0, 1]')
    if not has_w:
        te_e, tm_e, te_p, tm_p = te_e[None, :], tm_e[None, :], te_p[None, :], tm_p[None, :]
    j_c = np.zeros((nw, nc, 2, 2), dtype=np.complex128)
    j_c[:, :, 0, 0] = np.sqrt(te_e) * np.exp(1j * te_p)
    j_c[:, :, 1, 1] = np.sqrt(tm_e) * np.exp(1j * tm_p)
    raw_pairs = np.stack([j_c.real, j_c.imag], axis=-1)
    if not has_w:
        raw_pairs = raw_pairs[0]
    return j_c, dict(jones=raw_pairs.tolist())


def validate_scattering_table(raw, name: str) -> dict:
    """Validate an external RCWA/LIVIA k_parallel (or angle_deg) complex 2x2 Jones scattering table."""
    if not isinstance(raw, dict):
        raise ValueError(f'{name}: scattering_table must be an object')
    axis = raw.get('axis', 'k_par_over_k0')
    if axis not in SCATTER_TABLE_AXES:
        raise ValueError(f'{name}.axis: must be one of {SCATTER_TABLE_AXES}')
    bounds_mode = raw.get('bounds_mode', 'error')
    if bounds_mode not in ('error', 'clamp'):
        raise ValueError(f'{name}.bounds_mode: must be "error" or "clamp"')
    raw_coords = raw.get('coords')
    if not isinstance(raw_coords, (list, tuple)) or not (1 <= len(raw_coords) <= 4096):
        raise ValueError(f'{name}.coords: requires 1..4096 strictly increasing finite numbers')
    coords = [_finite_num(c, f'{name}.coords[{i}]', -1e9, 1e9) for i, c in enumerate(raw_coords)]
    if any(coords[i + 1] <= coords[i] for i in range(len(coords) - 1)):
        raise ValueError(f'{name}.coords: must be strictly increasing')

    waves = None
    nw = 1
    if raw.get('wavelengths_nm') is not None:
        raw_w = raw['wavelengths_nm']
        if not isinstance(raw_w, (list, tuple)) or not (1 <= len(raw_w) <= 512):
            raise ValueError(f'{name}.wavelengths_nm: requires 1..512 strictly increasing numbers in [100, 10000]')
        waves = [_finite_num(w, f'{name}.wavelengths_nm[{i}]', 100.0, 10000.0) for i, w in enumerate(raw_w)]
        if any(waves[i + 1] <= waves[i] for i in range(len(waves) - 1)):
            raise ValueError(f'{name}.wavelengths_nm: must be strictly increasing')
        nw = len(waves)

    j_grid, stored = _table_matrices_from_spec(raw, name, nw, len(coords))
    check_passive_2x2(j_grid, name)

    out = dict(axis=axis, coords=coords, bounds_mode=bounds_mode, **stored)
    if waves is not None:
        out['wavelengths_nm'] = waves
    return out


def _interp_1d_complex_grid(coords: np.ndarray, grid: np.ndarray, q: np.ndarray,
                            bounds_mode: str, label: str) -> np.ndarray:
    """Vectorized 1D linear complex interpolation along axis 0 of `grid` (Nc, 2, 2).

    Linear interpolation in complex (Re, Im) strictly preserves the convex passive unit ball ||J||_2 <= 1.
    """
    n_c = len(coords)
    if n_c == 1:
        if bounds_mode == 'error' and np.any(np.abs(q - coords[0]) > 1e-6):
            raise ValueError(f'{label}: query outside single-point tabulated coordinate {coords[0]:.6g}')
        return np.broadcast_to(grid[0], (len(q), 2, 2)).copy()
    c_min, c_max = float(coords[0]), float(coords[-1])
    if bounds_mode == 'error':
        q_min, q_max = float(np.min(q)), float(np.max(q))
        if q_min < c_min - 1e-9 or q_max > c_max + 1e-9:
            raise ValueError(
                f'{label}: ray coordinate range [{q_min:.6g}, {q_max:.6g}] exceeds tabulated support '
                f'[{c_min:.6g}, {c_max:.6g}] (set bounds_mode="clamp" only if extrapolation clamping is intentional)'
            )
    qc = np.clip(q, c_min, c_max)
    idx_hi = np.clip(np.searchsorted(coords, qc, side='right'), 1, n_c - 1)
    idx_lo = idx_hi - 1
    c_lo = coords[idx_lo]
    c_hi = coords[idx_hi]
    t = (qc - c_lo) / np.maximum(1e-30, c_hi - c_lo)
    return ((1.0 - t)[:, None, None] * grid[idx_lo]) + (t[:, None, None] * grid[idx_hi])


def eval_scattering_table(
    table: dict,
    k_in: np.ndarray,
    u_disp: np.ndarray,
    n_in: float,
    wavelength_nm: float,
    *,
    name: str = 'scattering_table',
) -> np.ndarray:
    """Evaluate vectorized per-ray (N, 2, 2) complex Jones matrix from an RCWA/LIVIA scattering table."""
    coords = np.asarray(table['coords'], dtype=np.float64)
    bounds_mode = table.get('bounds_mode', 'error')
    raw_j = np.asarray(table['jones'], dtype=np.float64)
    j_c = (raw_j[..., 0] + 1j * raw_j[..., 1]).astype(np.complex128)

    # First interpolate in wavelength if tabulated spectrally
    if table.get('wavelengths_nm') is not None:
        waves = np.asarray(table['wavelengths_nm'], dtype=np.float64)
        w = float(wavelength_nm)
        if len(waves) == 1:
            if bounds_mode == 'error' and abs(w - waves[0]) > 1e-6:
                raise ValueError(f'{name}: wavelength {w:.4f} nm != tabulated {waves[0]:.4f} nm')
            j_at_w = j_c[0]
        else:
            w_min, w_max = float(waves[0]), float(waves[-1])
            if bounds_mode == 'error' and (w < w_min - 1e-9 or w > w_max + 1e-9):
                raise ValueError(f'{name}: wavelength {w:.4f} nm outside tabulated [{w_min:.4f}, {w_max:.4f}] nm')
            wc = min(max(w, w_min), w_max)
            wi_hi = int(np.clip(np.searchsorted(waves, wc, side='right'), 1, len(waves) - 1))
            wi_lo = wi_hi - 1
            tw = (wc - waves[wi_lo]) / max(1e-30, waves[wi_hi] - waves[wi_lo])
            j_at_w = (1.0 - tw) * j_c[wi_lo] + tw * j_c[wi_hi]
    else:
        j_at_w = j_c

    ku = np.sum(k_in * u_disp, axis=1)
    axis = table['axis']
    if axis == 'k_par_over_k0':
        q = float(n_in) * ku
    elif axis == 'angle_deg':
        q = np.rad2deg(np.arcsin(np.clip(ku, -1.0, 1.0)))
    else:  # 'k_par_rad_mm'
        q = (2.0 * math.pi / (float(wavelength_nm) * 1e-6)) * float(n_in) * ku

    return _interp_1d_complex_grid(coords, j_at_w, q, bounds_mode, f'{name} ({axis})')


# ---------------------------------------------------------------------------
# 3. Local Passive 2x2 Jones Operator (Polarizer / Waveplate / Rotator / Custom)
# ---------------------------------------------------------------------------

def validate_jones_spec(raw: dict, name: str, defaults: dict | None = None) -> dict:
    """Validate and normalize a local passive 2x2 Jones operator specification."""
    base = dict(
        kind='bypass',
        axis_deg=0.0,
        fast_axis_deg=0.0,
        retardance_waves=0.0,
        angle_deg=0.0,
        transmittance=1.0,
        phase_rad=0.0,
    )
    if defaults:
        for k in base:
            if k in defaults:
                base[k] = defaults[k]
    spec = {**base, **{k: v for k, v in raw.items() if k in (
        'kind', 'axis_deg', 'fast_axis_deg', 'retardance_waves', 'retardance_rad',
        'waveplate_type', 'angle_deg', 'transmittance', 'phase_rad', 'jones', 'matrix', 'reciprocal',
    )}}
    raw_kind = spec.get('kind', 'bypass')
    if (spec.get('jones') is not None or spec.get('matrix') is not None) and raw_kind == 'bypass' and 'kind' not in raw:
        raw_kind = 'custom'
    if not isinstance(raw_kind, str) or raw_kind not in JONES_KIND_ALIASES:
        raise ValueError(f'{name}.kind: unknown Jones operator kind {raw_kind!r}')
    kind = JONES_KIND_ALIASES[raw_kind]
    spec['kind'] = kind

    spec['transmittance'] = _finite_num(spec['transmittance'], f'{name}.transmittance', 0.0, 1.0)
    spec['phase_rad'] = _finite_num(spec['phase_rad'], f'{name}.phase_rad', -1e6, 1e6)
    spec['axis_deg'] = _finite_num(spec['axis_deg'], f'{name}.axis_deg', -1e6, 1e6)
    spec['fast_axis_deg'] = _finite_num(spec['fast_axis_deg'], f'{name}.fast_axis_deg', -1e6, 1e6)
    spec['angle_deg'] = _finite_num(spec['angle_deg'], f'{name}.angle_deg', -1e6, 1e6)
    spec['retardance_waves'] = _finite_num(spec['retardance_waves'], f'{name}.retardance_waves', -1e6, 1e6)

    if spec.get('waveplate_type') is not None:
        wt = str(spec['waveplate_type']).lower()
        if wt not in ('qwp', 'hwp'):
            raise ValueError(f'{name}.waveplate_type: expected "qwp" or "hwp"')
        spec['waveplate_type'] = wt
        if spec.get('retardance_rad') is None and abs(spec['retardance_waves']) <= 1e-15:
            spec['retardance_waves'] = 0.25 if wt == 'qwp' else 0.5
    if spec.get('retardance_rad') is not None:
        spec['retardance_rad'] = _finite_num(spec['retardance_rad'], f'{name}.retardance_rad', -1e6, 1e6)
    if spec.get('reciprocal') is not None:
        spec['reciprocal'] = _bool_val(spec['reciprocal'], f'{name}.reciprocal')

    raw_mat = spec.get('jones', spec.get('matrix'))
    if kind == 'custom':
        if raw_mat is None:
            raise ValueError(f'{name}: kind="custom" requires a 2x2 complex "jones" matrix of [re, im] pairs')
        j_c, j_list = _parse_complex_2x2(raw_mat, f'{name}.jones')
        check_passive_2x2(j_c, name)
        spec['jones'] = j_list
        spec.pop('matrix', None)
    elif raw_mat is not None:
        raise ValueError(f'{name}: "jones"/"matrix" may only be supplied with kind="custom"')

    return spec


def build_jones_matrix(spec: dict, *, reverse_pass: bool = False) -> np.ndarray:
    """Construct exact passive 2x2 complex Jones matrix in the surface local (u, v) basis.

    Phasor convention matches OPE exp(-i*omega*t) propagation exp(+i*k*n*d):
    the slow axis accumulates +retardance relative to the fast axis, so a QWP with fast axis
    at +45 deg turns horizontal [1, 0] into RCP [1, -i]/sqrt(2) (S3 = +1), and a QWP with
    fast axis at 90 deg turns +45 deg linear into RCP — identical to physical quartz plates.
    """
    kind = JONES_KIND_ALIASES[spec.get('kind', 'bypass')]
    phase_fac = complex(math.cos(float(spec.get('phase_rad', 0.0))), math.sin(float(spec.get('phase_rad', 0.0))))
    amp = math.sqrt(float(spec.get('transmittance', 1.0))) * phase_fac

    if kind == 'bypass':
        return amp * np.eye(2, dtype=np.complex128)
    if kind == 'absorb':
        return np.zeros((2, 2), dtype=np.complex128)
    if kind == 'polarizer':
        th = math.radians(float(spec.get('axis_deg', 0.0)))
        c, s = math.cos(th), math.sin(th)
        return amp * np.array([[c * c, c * s], [c * s, s * s]], dtype=np.complex128)
    if kind == 'waveplate':
        th = math.radians(float(spec.get('fast_axis_deg', 0.0)))
        if spec.get('retardance_rad') is not None:
            gamma = float(spec['retardance_rad'])
        else:
            gamma = 2.0 * math.pi * float(spec.get('retardance_waves', 0.0))
        c, s = math.cos(th), math.sin(th)
        ef = np.array([c, s], dtype=np.float64)
        es = np.array([-s, c], dtype=np.float64)
        slow_ph = complex(math.cos(gamma), math.sin(gamma))
        return amp * (np.outer(ef, ef) + slow_ph * np.outer(es, es)).astype(np.complex128)
    if kind == 'rotator':
        ang = math.radians(float(spec.get('angle_deg', 0.0)))
        if reverse_pass and spec.get('reciprocal', False):
            ang = -ang
        c, s = math.cos(ang), math.sin(ang)
        return amp * np.array([[c, -s], [s, c]], dtype=np.complex128)
    if kind == 'custom':
        arr = np.asarray(spec['jones'], dtype=np.float64)
        return phase_fac * (arr[..., 0] + 1j * arr[..., 1]).astype(np.complex128)
    raise ValueError(f'Unsupported Jones kind: {kind!r}')


def apply_jones_batch(E_in, K_in: np.ndarray, sf: dict, spec: dict) -> tuple[np.ndarray | None, np.ndarray]:
    """Apply a local 2x2 Jones operator to a batch of 3D transverse fields (or unpolarized rays).

    Uses a physical-axis-aligned orthonormal transverse basis (e1, e2) orthogonal to K_in so
    normal-incidence forward (+n) and backward (-n) passes share the exact crystal fast/slow axes
    (double-passing a QWP produces an exact HWP).
    """
    n_rays = len(K_in)
    kind = JONES_KIND_ALIASES[spec.get('kind', 'bypass')]
    use_recip = (kind == 'rotator' and bool(spec.get('reciprocal', False)))
    j_fwd = build_jones_matrix(spec, reverse_pass=False)
    j_rev = build_jones_matrix(spec, reverse_pass=True) if use_recip else j_fwd

    if E_in is None:
        # Unpolarized power transmittance = 0.5 * Tr(J^dagger J)
        t_unpol = float(np.clip(0.5 * np.sum(np.abs(j_fwd) ** 2), 0.0, 1.0))
        return None, np.full(n_rays, t_unpol, dtype=np.float64)

    u_s = sf['u'][None, :]
    v_s = sf['v'][None, :]
    e1 = u_s - np.sum(u_s * K_in, axis=1, keepdims=True) * K_in
    e1_n = np.linalg.norm(e1, axis=1, keepdims=True)
    e1_fb = np.cross(K_in, v_s)
    e1 = np.where(e1_n > 1e-12, e1, e1_fb)
    e1 /= np.maximum(1e-15, np.linalg.norm(e1, axis=1, keepdims=True))

    e2 = v_s - np.sum(v_s * K_in, axis=1, keepdims=True) * K_in
    e2 = e2 - np.sum(e2 * e1, axis=1, keepdims=True) * e1
    e2_n = np.linalg.norm(e2, axis=1, keepdims=True)
    e2_fb = np.cross(K_in, e1)
    e2 = np.where(e2_n > 1e-12, e2, e2_fb)
    e2 /= np.maximum(1e-15, np.linalg.norm(e2, axis=1, keepdims=True))

    c1 = np.sum(E_in * e1, axis=1, keepdims=True)
    c2 = np.sum(E_in * e2, axis=1, keepdims=True)

    if use_recip:
        rev_m = (K_in @ sf['n']) < 0.0
        o1 = np.where(rev_m[:, None], j_rev[0, 0] * c1 + j_rev[0, 1] * c2, j_fwd[0, 0] * c1 + j_fwd[0, 1] * c2)
        o2 = np.where(rev_m[:, None], j_rev[1, 0] * c1 + j_rev[1, 1] * c2, j_fwd[1, 0] * c1 + j_fwd[1, 1] * c2)
    else:
        o1 = j_fwd[0, 0] * c1 + j_fwd[0, 1] * c2
        o2 = j_fwd[1, 0] * c1 + j_fwd[1, 1] * c2

    e_out = o1 * e1 + o2 * e2
    p_in = np.maximum(1e-300, coherent.power(E_in))
    frac = np.clip(coherent.power(e_out) / p_in, 0.0, 1.0)
    return e_out, frac


# ---------------------------------------------------------------------------
# 4. Spatial Zones & Multi-Order Grating Table Validators
# ---------------------------------------------------------------------------

def validate_zone_geometry(z: dict, name: str) -> dict:
    """Validate geometric specification of one planar spatial zone."""
    if not isinstance(z, dict):
        raise ValueError(f'{name}: zone must be an object')
    zid = z.get('id')
    if not isinstance(zid, str) or not ZONE_ID_RE.fullmatch(zid):
        raise ValueError(f'{name}.id: must match [a-zA-Z0-9_-]{{1,32}}')
    shape = z.get('shape', 'rectangle')
    if shape not in ('rectangle', 'circle', 'annulus', 'all'):
        raise ValueError(f'{name}.shape: expected rectangle, circle, annulus, or all')
    out = dict(id=zid, shape=shape)
    if shape == 'all':
        return out
    if shape == 'rectangle':
        has_range = ('u_range_mm' in z or 'v_range_mm' in z)
        if has_range:
            for key in ('u_range_mm', 'v_range_mm'):
                if z.get(key) is not None:
                    rng = z[key]
                    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
                        raise ValueError(f'{name}.{key}: expected [min_mm, max_mm]')
                    lo = _finite_num(rng[0], f'{name}.{key}[0]', -1e6, 1e6)
                    hi = _finite_num(rng[1], f'{name}.{key}[1]', -1e6, 1e6)
                    if hi <= lo:
                        raise ValueError(f'{name}.{key}: max must exceed min')
                    out[key] = [lo, hi]
            if 'u_range_mm' not in out and 'v_range_mm' not in out:
                raise ValueError(f'{name}: rectangle zone requires u_range_mm/v_range_mm or width_mm/height_mm')
        else:
            cen = z.get('center_mm', [0.0, 0.0])
            if not isinstance(cen, (list, tuple)) or len(cen) != 2:
                raise ValueError(f'{name}.center_mm: expected [u_mm, v_mm]')
            cu = _finite_num(cen[0], f'{name}.center_mm[0]', -1e6, 1e6)
            cv = _finite_num(cen[1], f'{name}.center_mm[1]', -1e6, 1e6)
            w = _finite_num(z.get('width_mm'), f'{name}.width_mm', 1e-6, 1e6)
            h = _finite_num(z.get('height_mm'), f'{name}.height_mm', 1e-6, 1e6)
            out['u_range_mm'] = [cu - 0.5 * w, cu + 0.5 * w]
            out['v_range_mm'] = [cv - 0.5 * h, cv + 0.5 * h]
    elif shape == 'circle':
        cen = z.get('center_mm', [0.0, 0.0])
        if not isinstance(cen, (list, tuple)) or len(cen) != 2:
            raise ValueError(f'{name}.center_mm: expected [u_mm, v_mm]')
        out['center_mm'] = [_finite_num(cen[0], f'{name}.center_mm[0]', -1e6, 1e6),
                            _finite_num(cen[1], f'{name}.center_mm[1]', -1e6, 1e6)]
        if z.get('radius_mm') is not None:
            r = _finite_num(z['radius_mm'], f'{name}.radius_mm', 1e-6, 1e6)
        elif z.get('diameter_mm') is not None:
            r = 0.5 * _finite_num(z['diameter_mm'], f'{name}.diameter_mm', 1e-6, 1e6)
        else:
            raise ValueError(f'{name}: circle zone requires radius_mm or diameter_mm')
        out['radius_mm'] = r
    elif shape == 'annulus':
        cen = z.get('center_mm', [0.0, 0.0])
        if not isinstance(cen, (list, tuple)) or len(cen) != 2:
            raise ValueError(f'{name}.center_mm: expected [u_mm, v_mm]')
        out['center_mm'] = [_finite_num(cen[0], f'{name}.center_mm[0]', -1e6, 1e6),
                            _finite_num(cen[1], f'{name}.center_mm[1]', -1e6, 1e6)]
        r_in = _finite_num(z.get('inner_radius_mm'), f'{name}.inner_radius_mm', 0.0, 1e6)
        r_out = _finite_num(z.get('outer_radius_mm'), f'{name}.outer_radius_mm', 1e-6, 1e6)
        if r_out <= r_in:
            raise ValueError(f'{name}: outer_radius_mm must exceed inner_radius_mm')
        out['inner_radius_mm'] = r_in
        out['outer_radius_mm'] = r_out
    return out


def classify_zones(uh: np.ndarray, vh: np.ndarray, zones: list[dict]) -> np.ndarray:
    """Vectorized (u, v) spatial zone classification (first matching zone wins; -1 = fallback base)."""
    z_idx = np.full(len(uh), -1, dtype=np.int32)
    unassigned = np.ones(len(uh), dtype=bool)
    for zi, z in enumerate(zones):
        if not np.any(unassigned):
            break
        sh = z['shape']
        if sh == 'all':
            hit = unassigned
        elif sh == 'rectangle':
            m = unassigned.copy()
            if 'u_range_mm' in z:
                u0, u1 = z['u_range_mm']
                m &= (uh >= u0) & (uh <= u1)
            if 'v_range_mm' in z:
                v0, v1 = z['v_range_mm']
                m &= (vh >= v0) & (vh <= v1)
            hit = m
        elif sh == 'circle':
            cu, cv = z['center_mm']
            r2 = float(z['radius_mm']) ** 2
            hit = unassigned & (((uh - cu) ** 2 + (vh - cv) ** 2) <= r2)
        else:  # 'annulus'
            cu, cv = z['center_mm']
            rr2 = (uh - cu) ** 2 + (vh - cv) ** 2
            hit = unassigned & (rr2 >= float(z['inner_radius_mm']) ** 2) & (rr2 <= float(z['outer_radius_mm']) ** 2)
        z_idx[hit] = zi
        unassigned &= ~hit
    return z_idx


def validate_grating_orders_table(raw_orders, ident: str, defaults: dict) -> list[dict]:
    """Single-source validator for multi-order grating channel tables (constant Jones or RCWA scattering_table)."""
    if not isinstance(raw_orders, list) or not (1 <= len(raw_orders) <= 64):
        raise ValueError(f'{ident}.orders must be a non-empty list of 1..64 diffraction orders')
    cleaned = []
    seen = set()
    const_mats = []
    tab_rows = []
    for idx, item in enumerate(raw_orders):
        if isinstance(item, int) and not isinstance(item, bool):
            row = {'order': item}
        elif isinstance(item, dict):
            row = dict(item)
        else:
            raise ValueError(f'{ident}.orders[{idx}] must be an integer order or object')
        m_val = _finite_num(row.get('order'), f'{ident}.orders[{idx}].order', -1000, 1000)
        if m_val != int(m_val):
            raise ValueError(f'{ident}.orders[{idx}].order must be an integer')
        m_int = int(m_val)
        if m_int in seen:
            raise ValueError(f'{ident}.orders: duplicate diffraction order {m_int}')
        seen.add(m_int)
        enabled = _bool_val(row.get('enabled', True), f'{ident}.orders[{idx}].enabled')
        eff_default = row.get('efficiency')
        if eff_default is not None:
            eff_default = _finite_num(eff_default, f'{ident}.orders[{idx}].efficiency', 0.0, 1.0)
        te_eff = _finite_num(
            row.get('te_efficiency', defaults['te_efficiency'] if eff_default is None else eff_default),
            f'{ident}.orders[{idx}].te_efficiency', 0.0, 1.0,
        )
        tm_eff = _finite_num(
            row.get('tm_efficiency', defaults['tm_efficiency'] if eff_default is None else eff_default),
            f'{ident}.orders[{idx}].tm_efficiency', 0.0, 1.0,
        )
        ph_default = row.get('phase_rad')
        if ph_default is not None:
            ph_default = _finite_num(ph_default, f'{ident}.orders[{idx}].phase_rad', -1e6, 1e6)
        te_ph = _finite_num(
            row.get('te_phase_rad', defaults['te_phase_rad'] if ph_default is None else ph_default),
            f'{ident}.orders[{idx}].te_phase_rad', -1e6, 1e6,
        )
        tm_ph = _finite_num(
            row.get('tm_phase_rad', defaults['tm_phase_rad'] if ph_default is None else ph_default),
            f'{ident}.orders[{idx}].tm_phase_rad', -1e6, 1e6,
        )
        out_row = dict(
            order=m_int, enabled=enabled,
            te_efficiency=te_eff, tm_efficiency=tm_eff,
            te_phase_rad=te_ph, tm_phase_rad=tm_ph,
        )
        if row.get('scattering_table') is not None:
            if row.get('jones') is not None:
                raise ValueError(f'{ident}.orders[{idx}]: specify either "jones" or "scattering_table", not both')
            st = validate_scattering_table(row['scattering_table'], f'{ident}.orders[{idx}].scattering_table')
            out_row['scattering_table'] = st
            if enabled:
                tab_rows.append(st)
        elif row.get('jones') is not None:
            j_mat, j_list = _parse_complex_2x2(row['jones'], f'{ident}.orders[{idx}].jones')
            out_row['jones'] = j_list
            if enabled:
                const_mats.append(j_mat)
        else:
            if enabled:
                const_mats.append(np.diag([
                    math.sqrt(te_eff) * complex(math.cos(te_ph), math.sin(te_ph)),
                    math.sqrt(tm_eff) * complex(math.cos(tm_ph), math.sin(tm_ph)),
                ]))
        cleaned.append(out_row)

    if not any(r['enabled'] for r in cleaned):
        raise ValueError(f'{ident}.orders must have at least one enabled diffraction order')

    check_passive_sum_2x2(const_mats, f'{ident}.orders')
    # Cross-order passivity check on every tabulated sample point per shared axis
    if tab_rows:
        axes_present = {t['axis'] for t in tab_rows}
        for ax in axes_present:
            ax_tabs = [t for t in tab_rows if t['axis'] == ax]
            lo_c = max(t['coords'][0] for t in ax_tabs)
            hi_c = min(t['coords'][-1] for t in ax_tabs)
            sample_cs = sorted({c for t in ax_tabs for c in t['coords'] if lo_c - 1e-12 <= c <= hi_c + 1e-12})
            w_tabs = [t for t in ax_tabs if t.get('wavelengths_nm') is not None]
            if w_tabs:
                lo_w = max(t['wavelengths_nm'][0] for t in w_tabs)
                hi_w = min(t['wavelengths_nm'][-1] for t in w_tabs)
                sample_ws = sorted({w for t in w_tabs for w in t['wavelengths_nm'] if lo_w - 1e-12 <= w <= hi_w + 1e-12})
            else:
                sample_ws = [550.0]
            if not sample_cs:
                continue
            q_arr = np.asarray(sample_cs, dtype=np.float64)
            for w_s in sample_ws:
                m_sum = np.zeros((len(q_arr), 2, 2), dtype=np.complex128)
                for cm in const_mats:
                    m_sum += (cm.conj().T @ cm)[None, :, :]
                for t in ax_tabs:
                    raw_j = np.asarray(t['jones'], dtype=np.float64)
                    j_c = (raw_j[..., 0] + 1j * raw_j[..., 1]).astype(np.complex128)
                    if t.get('wavelengths_nm') is not None:
                        ws = np.asarray(t['wavelengths_nm'], dtype=np.float64)
                        if len(ws) == 1:
                            jw = j_c[0]
                        else:
                            wi_hi = int(np.clip(np.searchsorted(ws, w_s, side='right'), 1, len(ws) - 1))
                            wi_lo = wi_hi - 1
                            tw = (w_s - ws[wi_lo]) / max(1e-30, ws[wi_hi] - ws[wi_lo])
                            jw = (1.0 - tw) * j_c[wi_lo] + tw * j_c[wi_hi]
                    else:
                        jw = j_c
                    j_eval = _interp_1d_complex_grid(np.asarray(t['coords'], dtype=np.float64), jw, q_arr, 'clamp', ident)
                    m_sum += np.matmul(np.swapaxes(j_eval.conj(), -1, -2), j_eval)
                herm = 0.5 * (m_sum + np.swapaxes(m_sum.conj(), -1, -2))
                max_e = float(np.max(np.linalg.eigvalsh(herm)))
                if max_e > 1.0 + 1e-9:
                    raise ValueError(
                        f'{ident}.orders: tabulated multi-order channels exceed passive energy limit '
                        f'(max spectral norm = {max_e:.6g} > 1 at axis={ax})'
                    )
    return cleaned


def validate_grating_zones(raw_zones, ident: str, parent_params: dict) -> list[dict]:
    """Validate planar spatial zones on a grating surface."""
    if not isinstance(raw_zones, list) or not (1 <= len(raw_zones) <= 64):
        raise ValueError(f'{ident}.zones must be a non-empty list of 1..64 zones')
    cleaned = []
    seen_ids = set()
    for idx, z in enumerate(raw_zones):
        zname = f'{ident}.zones[{idx}]'
        geom = validate_zone_geometry(z, zname)
        if geom['id'] in seen_ids:
            raise ValueError(f'{ident}.zones: duplicate zone id {geom["id"]!r}')
        seen_ids.add(geom['id'])
        action = z.get('action', 'grating')
        if action not in ('grating', 'bypass', 'absorb', 'mirror'):
            raise ValueError(f'{zname}.action: expected grating, bypass, absorb, or mirror')
        out = dict(**geom, action=action)
        if action == 'absorb':
            pass
        elif action == 'bypass':
            src_j = z.get('jones_spec') if isinstance(z.get('jones_spec'), dict) else z
            if any(k in src_j for k in ('kind', 'axis_deg', 'fast_axis_deg', 'retardance_waves', 'retardance_rad', 'waveplate_type', 'angle_deg', 'jones', 'matrix')):
                out['jones_spec'] = validate_jones_spec(src_j, zname)
            else:
                out['jones_spec'] = validate_jones_spec(
                    dict(kind='bypass', transmittance=src_j.get('transmittance', 1.0), phase_rad=src_j.get('phase_rad', 0.0)),
                    zname,
                )
        elif action == 'mirror':
            out['reflectance'] = _finite_num(z.get('reflectance', parent_params.get('reflectance', 1.0)), f'{zname}.reflectance', 0.0, 1.0)
            out['reflection_phase_rad'] = _finite_num(z.get('reflection_phase_rad', math.pi), f'{zname}.reflection_phase_rad', -1e6, 1e6)
        else:  # 'grating'
            src_g = z.get('grating_params') if isinstance(z.get('grating_params'), dict) else z
            zp = {k: copy.deepcopy(v) for k, v in parent_params.items() if k not in ('zones',)}
            for k in (
                'grooves_mm', 'groove_angle_deg', 'grating_mode', 'order', 'reflectance', 'transmittance',
                'coherent_grating', 'te_efficiency', 'tm_efficiency', 'te_phase_rad', 'tm_phase_rad',
                'phase_origin_rad', 'vls_coeffs', 'phase_poly', 'scattering_table', 'orders',
            ):
                if k in src_g:
                    zp[k] = copy.deepcopy(src_g[k])
            if 'order' in src_g and 'orders' not in src_g:
                zp.pop('orders', None)
            if zp.get('grating_mode', 'reflection') not in ('reflection', 'transmission'):
                raise ValueError(f'{zname}.grating_mode: expected reflection or transmission')
            has_poly = zp.get('phase_poly') is not None
            zp['grooves_mm'] = _finite_num(zp['grooves_mm'], f'{zname}.grooves_mm', 0.0 if has_poly else 0.001, 20000.0)
            zp['groove_angle_deg'] = _finite_num(zp.get('groove_angle_deg', 90.0), f'{zname}.groove_angle_deg', -1e6, 1e6)
            m_v = _finite_num(zp['order'], f'{zname}.order', -1000, 1000)
            if m_v != int(m_v):
                raise ValueError(f'{zname}.order must be an integer')
            zp['order'] = int(m_v)
            for ek in ('reflectance', 'transmittance', 'te_efficiency', 'tm_efficiency'):
                zp[ek] = _finite_num(zp[ek], f'{zname}.{ek}', 0.0, 1.0)
            for pk in ('te_phase_rad', 'tm_phase_rad'):
                zp[pk] = _finite_num(zp[pk], f'{zname}.{pk}', -1e6, 1e6)
            zp['coherent_grating'] = _bool_val(zp.get('coherent_grating', False), f'{zname}.coherent_grating')
            zp['phase_origin_rad'] = _finite_num(zp.get('phase_origin_rad', 0.0), f'{zname}.phase_origin_rad', -1e6, 1e6)
            if zp.get('vls_coeffs') is not None:
                zp['vls_coeffs'] = validate_vls_coeffs(zp['vls_coeffs'], f'{zname}.vls_coeffs')
            if zp.get('phase_poly') is not None:
                zp['phase_poly'] = validate_phase_poly(zp['phase_poly'], f'{zname}.phase_poly')
            if zp.get('scattering_table') is not None:
                zp['scattering_table'] = validate_scattering_table(zp['scattering_table'], f'{zname}.scattering_table')
            if zp.get('orders') is not None:
                zp['orders'] = validate_grating_orders_table(zp['orders'], zname, zp)
            out['grating_params'] = zp
        cleaned.append(out)
    return cleaned


def validate_jones_zones(raw_zones, ident: str, parent_params: dict) -> list[dict]:
    """Validate planar spatial zones on a `jones` polarization element."""
    if not isinstance(raw_zones, list) or not (1 <= len(raw_zones) <= 64):
        raise ValueError(f'{ident}.zones must be a non-empty list of 1..64 zones')
    cleaned = []
    seen_ids = set()
    for idx, z in enumerate(raw_zones):
        zname = f'{ident}.zones[{idx}]'
        geom = validate_zone_geometry(z, zname)
        if geom['id'] in seen_ids:
            raise ValueError(f'{ident}.zones: duplicate zone id {geom["id"]!r}')
        seen_ids.add(geom['id'])
        src_j = z.get('jones_spec') if isinstance(z.get('jones_spec'), dict) else z
        spec = validate_jones_spec(src_j, zname, defaults=parent_params)
        cleaned.append(dict(**geom, jones_spec=spec))
    return cleaned


# ---------------------------------------------------------------------------
# 5. Vectorized SoA Surface Dispatchers (consumed cleanly by ns_batch.py)
# ---------------------------------------------------------------------------

def _apply_single_jones_chunk(
    st_chunk: dict,
    kin_chunk: np.ndarray,
    n1_chunk: np.ndarray,
    *,
    sf: dict,
    spec: dict,
    sc: int,
    elem_id: str,
    label: str,
    suffix_tag: str | None,
    helpers: dict,
):
    e_out, frac = apply_jones_batch(st_chunk['E'], st_chunk['K'], sf, spec)
    loss_w = st_chunk['W'] * np.maximum(0.0, 1.0 - frac)
    helpers['budget']['absorbed'] += float(np.sum(loss_w))
    w_out = st_chunk['W'] * frac
    alive = w_out > 1e-24 * np.maximum(1e-300, st_chunk['W'])
    dead = ~alive
    if np.any(dead):
        helpers['budget']['absorbed'] += float(np.sum(w_out[dead]))
        helpers['record_finished_display'](st_chunk, dead, 'absorbed')
    live_i = np.flatnonzero(alive)
    if len(live_i) == 0:
        return
    out_st = helpers['subset_state'](st_chunk, live_i)
    out_st['W'] = w_out[live_i]
    if e_out is not None:
        out_st['E'] = e_out[live_i]
    helpers['record_route_step'](out_st, sc, elem_id, label, kin_chunk[live_i], n1_chunk[live_i], n1_chunk[live_i], suffix_tag=suffix_tag)
    helpers['push_chunk'](out_st)


def apply_jones_surface_soa(
    sub_s: dict,
    uh: np.ndarray,
    vh: np.ndarray,
    kin_s: np.ndarray,
    n1s: np.ndarray,
    *,
    o,
    sc: int,
    helpers: dict,
):
    """Vectorized SoA handler for a planar `jones` element (uniform or spatially zoned)."""
    p = o.params
    sf = o.stages[0]['f']
    zones = p.get('zones')
    if not zones:
        kind = JONES_KIND_ALIASES[p.get('kind', 'bypass')]
        _apply_single_jones_chunk(
            sub_s, kin_s, n1s,
            sf=sf, spec=p, sc=sc, elem_id=o.id,
            label=f'jones:{kind}', suffix_tag=None, helpers=helpers,
        )
        return

    z_idx = classify_zones(uh, vh, zones)
    for zi in np.unique(z_idx):
        zi_int = int(zi)
        mi = np.flatnonzero(z_idx == zi_int)
        z_st = helpers['subset_state'](sub_s, mi)
        if zi_int >= 0:
            z_obj = zones[zi_int]
            zid = z_obj['id']
            z_spec = z_obj['jones_spec']
        else:
            zid = 'base'
            z_spec = p
        _apply_single_jones_chunk(
            z_st, kin_s[mi], n1s[mi],
            sf=sf, spec=z_spec, sc=sc, elem_id=o.id,
            label=f'jones@{zid}', suffix_tag=f'J@{zid}', helpers=helpers,
        )


def _apply_grating_params_chunk(
    sub_s: dict,
    nh: np.ndarray,
    uh: np.ndarray,
    vh: np.ndarray,
    n1s: np.ndarray,
    *,
    sf: dict,
    p: dict,
    elem_id: str,
    sc: int,
    unique_waves: np.ndarray,
    disp_index,
    zone_id: str | None,
    helpers: dict,
):
    """Unified vectorized grating kernel: handles flat, curved, VLS, 2D phase_poly, multi-order, and RCWA tables."""
    phi = math.radians(float(p.get('groove_angle_deg', 90.0)))
    groove_nom = sf['v'] if abs(phi - 0.5 * math.pi) < 1e-12 else (math.cos(phi) * sf['u'] + math.sin(phi) * sf['v'])
    u0_chord = np.cross(groove_nom, sf['n'])
    u0_chord /= np.linalg.norm(u0_chord)

    is_curved_sub = abs(float(p.get('radius_mm', 0.0))) > 1e-12
    is_quad_fig = (p.get('surface_mode', 'flat') != 'flat') and not is_curved_sub
    trans_g = p['grating_mode'] == 'transmission'
    raw_orders = p.get('orders')
    is_multi_order = raw_orders is not None
    if is_multi_order:
        order_specs = [r for r in raw_orders if r.get('enabled', True)]
    else:
        single = dict(
            order=int(p['order']),
            te_efficiency=float(p['te_efficiency']),
            tm_efficiency=float(p['tm_efficiency']),
            te_phase_rad=float(p['te_phase_rad']),
            tm_phase_rad=float(p['tm_phase_rad']),
            scalar_eff=float(p['transmittance'] if trans_g else p['reflectance']),
        )
        if p.get('scattering_table') is not None:
            single['scattering_table'] = p['scattering_table']
            single.pop('scalar_eff', None)
        order_specs = [single]

    # Evaluate exact surface phase potential N(u, v) [cycles] and gradient (g_u, g_v) [cycles/mm] once for all rays!
    cycles_all, g_u_all, g_v_all = eval_grating_phase_and_grad(
        uh, vh,
        grooves_mm=float(p['grooves_mm']),
        groove_angle_deg=float(p.get('groove_angle_deg', 90.0)),
        vls_coeffs=p.get('vls_coeffs'),
        phase_poly=p.get('phase_poly'),
        phase_origin_rad=float(p.get('phase_origin_rad', 0.0)),
    )
    g_world_all = g_u_all[:, None] * sf['u'][None, :] + g_v_all[:, None] * sf['v'][None, :]
    z_suffix_lbl = f'@{zone_id}' if zone_id is not None else ''

    for w_val in unique_waves:
        wi = np.flatnonzero(np.abs(sub_s['lam'] - w_val) < 1e-9)
        if len(wi) == 0:
            continue
        sw = helpers['subset_state'](sub_s, wi)
        nw = nh[wi]
        cyc_w = cycles_all[wi]
        gw_w = g_world_all[wi]
        # Coordinate-free Fermat projection onto local tangent plane (exact for flat, curved, VLS, and 2D phase_poly!)
        g_tan = gw_w - np.sum(gw_w * nw, axis=1, keepdims=True) * nw
        g_tan_mag = np.linalg.norm(g_tan, axis=1, keepdims=True)
        u_disp_w = np.where(g_tan_mag > 1e-12, g_tan / np.maximum(1e-15, g_tan_mag), u0_chord[None, :])
        v_groove_w = np.cross(nw, u_disp_w)
        v_g_mag = np.linalg.norm(v_groove_w, axis=1, keepdims=True)
        v_groove_w = np.where(v_g_mag > 1e-12, v_groove_w / np.maximum(1e-15, v_g_mag), groove_nom[None, :])

        n1_g = float(n1s[wi[0]])
        n2_g = float(disp_index(p['material_after'], w_val, p['index_after'])) if trans_g else n1_g
        lam_mm = float(w_val) * 1e-6
        k_dot_n = np.sum(sw['K'] * nw, axis=1, keepdims=True)
        k_in_tan = sw['K'] - k_dot_n * nw
        sign_n_base = np.where(k_dot_n > 0.0, -1.0, 1.0)
        if trans_g:
            sign_n_base = -sign_n_base

        used_frac = np.zeros(len(wi), dtype=np.float64)
        any_prop = np.zeros(len(wi), dtype=bool)
        # Process child orders (ord_idx > 0) before ord_idx == 0 so clone_tracked sees pristine parent events
        for ord_idx in range(len(order_specs) - 1, -1, -1):
            ospec = order_specs[ord_idx]
            m_ord = int(ospec['order'])
            k_out_tan = k_in_tan + (m_ord * lam_mm / n1_g) * g_tan
            if trans_g:
                k_out_tan = k_out_tan * (n1_g / n2_g)
            disc_g = 1.0 - np.sum(k_out_tan * k_out_tan, axis=1, keepdims=True)
            prop = (disc_g[:, 0] >= -1e-12)
            kw_all = k_out_tan + sign_n_base * np.sqrt(np.clip(disc_g, 0.0, np.inf)) * nw
            kw_all /= np.maximum(1e-30, np.linalg.norm(kw_all, axis=1, keepdims=True))

            any_prop |= prop
            pi = np.flatnonzero(prop)
            if len(pi) == 0:
                continue
            kw_out = kw_all[pi]

            # Evaluate per-order 2x2 Jones matrix: RCWA/LIVIA scattering_table, constant Jones, or scalar TE/TM
            j_eval = None
            if ospec.get('scattering_table') is not None:
                j_eval = eval_scattering_table(
                    ospec['scattering_table'], sw['K'][pi], u_disp_w[pi], n1_g, w_val,
                    name=f'{elem_id}{z_suffix_lbl}(m={m_ord:+d})',
                )
                fac_scalar_vec = np.clip(0.5 * np.sum(np.abs(j_eval) ** 2, axis=(1, 2)), 0.0, 1.0)
            elif ospec.get('jones') is not None:
                arr_j = np.asarray(ospec['jones'], dtype=np.float64)
                j_eval = (arr_j[..., 0] + 1j * arr_j[..., 1]).astype(np.complex128)
                fac_scalar_vec = np.full(len(pi), float(0.5 * np.sum(np.abs(j_eval) ** 2)), dtype=np.float64)
            elif 'scalar_eff' in ospec:
                fac_scalar_vec = np.full(len(pi), float(ospec['scalar_eff']), dtype=np.float64)
            else:
                fac_scalar_vec = np.full(len(pi), 0.5 * (float(ospec['te_efficiency']) + float(ospec['tm_efficiency'])), dtype=np.float64)

            e_out_pi = None
            if sw['E'] is not None and p.get('coherent_grating', False) and not is_quad_fig:
                e_in_pi = sw['E'][pi]
                p_bef = np.maximum(1e-300, coherent.power(e_in_pi))
                e_out_pi = coherent.grating(
                    e_in_pi, sw['K'][pi], kw_out, nw[pi], v_groove_w[pi],
                    mode=p['grating_mode'],
                    te_efficiency=ospec['te_efficiency'], tm_efficiency=ospec['tm_efficiency'],
                    te_phase_rad=ospec['te_phase_rad'], tm_phase_rad=ospec['tm_phase_rad'],
                    jones_sp=j_eval,
                    spatial_cycles=m_ord * cyc_w[pi],
                )
                fac_vec = coherent.power(e_out_pi) / p_bef
            else:
                if sw['E'] is not None:
                    helpers['warn'](
                        f"{elem_id}: {'curved functional grating has no declared coherent phase' if is_quad_fig and p.get('coherent_grating', False) else 'no complex optical response for grating'}"
                    )
                fac_vec = fac_scalar_vec

            used_frac[pi] += fac_vec
            w_ord = sw['W'][pi] * fac_vec
            keep_loc = np.flatnonzero(w_ord > 1e-24 * np.maximum(1e-300, sw['W'][pi])) if is_multi_order else np.arange(len(pi))
            if is_multi_order and len(keep_loc) < len(pi):
                dust_mask = np.ones(len(pi), dtype=bool)
                dust_mask[keep_loc] = False
                helpers['budget']['truncated'] += float(np.sum(w_ord[dust_mask]))
            if len(keep_loc) == 0:
                continue
            if ord_idx > 0:
                keep_loc = helpers['admit_child_indices'](keep_loc, w_ord[keep_loc])
                if len(keep_loc) == 0:
                    continue
            sel_pi = pi[keep_loc]
            sp_g = helpers['subset_state'](sw, sel_pi)
            sp_g['W'] = w_ord[keep_loc]
            sp_g['K'] = kw_out[keep_loc]
            sp_g['E'] = e_out_pi[keep_loc] if e_out_pi is not None else None
            if ord_idx > 0:
                sp_g['track_id'] = helpers['clone_tracked'](sp_g['track_id'])
            if is_multi_order or zone_id is not None:
                base_lbl = f'grating_T({m_ord:+d})' if trans_g else f'grating({m_ord:+d})'
                g_lbl = f'{base_lbl}{z_suffix_lbl}'
                suf_tag = f'G{m_ord:+d}{z_suffix_lbl}'
            else:
                g_lbl = 'grating transmission' if trans_g else 'grating'
                suf_tag = None
            helpers['record_route_step'](sp_g, sc, elem_id, g_lbl, sw['K'][sel_pi], n1_g, n2_g, suffix_tag=suf_tag)
            helpers['push_chunk'](sp_g)

        if np.any(used_frac > 1.0 + 1e-6):
            raise ValueError(
                f'{elem_id}{z_suffix_lbl}: runtime grating order power sum exceeds passive limit '
                f'(max={float(np.max(used_frac)):.6g} > 1)'
            )
        # Exact passive accounting: evanescent / non-propagating & unallocated diffraction orders
        if np.any(~any_prop):
            no_key = 'functional_rejection' if (is_multi_order or zone_id is not None) else 'error'
            helpers['budget'][no_key] += float(np.sum(sw['W'][~any_prop]))
            helpers['record_finished_display'](sw, ~any_prop, 'no_order')
        if np.any(any_prop):
            rej_key = 'functional_rejection' if (trans_g or is_multi_order or zone_id is not None) else 'absorbed'
            rem_frac = np.maximum(0.0, 1.0 - used_frac[any_prop])
            helpers['budget'][rej_key] += float(np.sum(sw['W'][any_prop] * rem_frac))


def apply_grating_surface_soa(
    sub_s: dict,
    nh: np.ndarray,
    uh: np.ndarray,
    vh: np.ndarray,
    kin_s: np.ndarray,
    n1s: np.ndarray,
    *,
    o,
    sc: int,
    unique_waves: np.ndarray,
    disp_index,
    helpers: dict,
):
    """Vectorized SoA dispatcher for uniform or spatially zoned gratings."""
    p = o.params
    sf = o.stages[0]['f']
    zones = p.get('zones')
    if not zones:
        _apply_grating_params_chunk(
            sub_s, nh, uh, vh, n1s,
            sf=sf, p=p, elem_id=o.id, sc=sc,
            unique_waves=unique_waves, disp_index=disp_index,
            zone_id=None, helpers=helpers,
        )
        return

    z_idx = classify_zones(uh, vh, zones)
    for zi in np.unique(z_idx):
        zi_int = int(zi)
        mi = np.flatnonzero(z_idx == zi_int)
        z_st = helpers['subset_state'](sub_s, mi)
        if zi_int < 0:
            _apply_grating_params_chunk(
                z_st, nh[mi], uh[mi], vh[mi], n1s[mi],
                sf=sf, p=p, elem_id=o.id, sc=sc,
                unique_waves=unique_waves, disp_index=disp_index,
                zone_id='base', helpers=helpers,
            )
            continue
        z_obj = zones[zi_int]
        zid = z_obj['id']
        action = z_obj['action']
        if action == 'absorb':
            helpers['budget']['absorbed'] += float(np.sum(z_st['W']))
            helpers['record_finished_display'](z_st, np.ones(len(mi), dtype=bool), 'absorbed')
        elif action == 'bypass':
            _apply_single_jones_chunk(
                z_st, kin_s[mi], n1s[mi],
                sf=sf, spec=z_obj['jones_spec'], sc=sc, elem_id=o.id,
                label=f'bypass@{zid}', suffix_tag=f'B@{zid}', helpers=helpers,
            )
        elif action == 'mirror':
            fac = float(z_obj['reflectance'])
            nh_z = nh[mi]
            k_out = reflect(z_st['K'], nh_z, NP_OPS)
            helpers['budget']['absorbed'] += float(np.sum(z_st['W'])) * (1.0 - fac)
            if z_st['E'] is not None:
                z_st['E'] = coherent.specular(z_st['E'], nh_z, coherent.coefficient(fac, float(z_obj['reflection_phase_rad'])))
            z_st['W'] *= fac
            z_st['K'] = k_out
            helpers['record_route_step'](z_st, sc, o.id, f'mirror@{zid}', kin_s[mi], n1s[mi], n1s[mi], suffix_tag=f'M@{zid}')
            helpers['push_chunk'](z_st)
        else:  # 'grating'
            _apply_grating_params_chunk(
                z_st, nh[mi], uh[mi], vh[mi], n1s[mi],
                sf=sf, p=z_obj['grating_params'], elem_id=o.id, sc=sc,
                unique_waves=unique_waves, disp_index=disp_index,
                zone_id=zid, helpers=helpers,
            )
