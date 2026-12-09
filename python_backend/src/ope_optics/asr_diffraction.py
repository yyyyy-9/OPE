"""Arbitrary-plane Angular Spectrum Rearrangement (ASR) & Semi-Analytical Diffraction.

Clean-room electromagnetic formulation of scalar and full-3D vectorial diffraction
between arbitrary (parallel, tilted, or orthogonal) planes, plus semi-analytical
quadratic pilot-phase peeling across focal caustics.

Reference:
  Y. Hu, X. Liu, X. Liu, and X. Hao, "Diffraction modeling between arbitrary
  planes using angular spectrum rearrangement," Optica 12(1), 39-45 (2025),
  DOI: 10.1364/OPTICA.544604.
"""
from __future__ import annotations

import math
import numpy as np

from .models import rotation_xyz

TAU = 2.0 * math.pi


def make_frame(position_mm=(0.0, 0.0, 0.0), rotation_deg=(0.0, 0.0, 0.0), *, u=None, v=None, normal=None):
    """Build an orthonormal 3D surface frame dict {p, u, v, n, R}."""
    p = np.asarray(position_mm, dtype=float).reshape(3)
    if u is not None and v is not None and normal is not None:
        R = np.column_stack((
            np.asarray(u, dtype=float).reshape(3),
            np.asarray(v, dtype=float).reshape(3),
            np.asarray(normal, dtype=float).reshape(3),
        ))
    else:
        R = rotation_xyz(rotation_deg)
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(R)):
        raise ValueError('Frame position and orientation must be finite')
    if np.max(np.abs(R.T @ R - np.eye(3))) > 1e-6:
        raise ValueError('Frame basis vectors must be orthonormal')
    return dict(p=p, u=R[:, 0], v=R[:, 1], n=R[:, 2], R=R)


def grid_axes(nx: int, ny: int, dx_mm: float, dy_mm: float, *, centering: str = 'fft'):
    """1D spatial axes (x_mm, y_mm) in mm."""
    if centering == 'symmetric':
        x = (np.arange(nx, dtype=float) - 0.5 * (nx - 1)) * float(dx_mm)
        y = (np.arange(ny, dtype=float) - 0.5 * (ny - 1)) * float(dy_mm)
    else:
        x = (np.arange(nx, dtype=float) - nx / 2.0) * float(dx_mm)
        y = (np.arange(ny, dtype=float) - ny / 2.0) * float(dy_mm)
    return x, y


def _optimal_triple_product(mv: np.ndarray, fw: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Evaluate mv @ fw @ mu with minimum FLOP association order.

    mv: (lv, nv_bins), fw: (nv_bins, nu_bins), mu: (nu_bins, lu).
    """
    lv, n_vb = mv.shape
    _, n_ub = fw.shape
    lu = mu.shape[1]
    cost_left = lv * n_vb * n_ub + lv * n_ub * lu     # (mv @ fw) @ mu
    cost_right = n_vb * n_ub * lu + lv * n_vb * lu    # mv @ (fw @ mu)
    if cost_left <= cost_right:
        return (mv @ fw) @ mu
    return mv @ (fw @ mu)


def _bin_1d_frequencies(f_vals: np.ndarray, amp_weights: np.ndarray, max_bins: int):
    """Partition 1D projected spatial frequencies into <= max_bins bins with amplitude-weighted centroids.

    When the number of distinct frequencies (within 1e-13 * span) is <= max_bins,
    exact unique bins are returned with zero merging loss.
    """
    f_vals = np.asarray(f_vals, dtype=float).ravel()
    amp_weights = np.asarray(amp_weights, dtype=float).ravel()
    n = f_vals.size
    if n == 0:
        return np.zeros(1, dtype=float), np.zeros(0, dtype=np.intp)
    f_min = float(np.min(f_vals))
    f_max = float(np.max(f_vals))
    span = f_max - f_min
    if span <= 1e-15 * max(1.0, abs(f_min), abs(f_max)):
        f_eff = np.array([0.5 * (f_min + f_max)], dtype=float)
        return f_eff, np.zeros(n, dtype=np.intp)

    # Check exact unique count up to machine-relative tolerance first (preserves parallel-plane FFT exactness)
    order = np.argsort(f_vals, kind='mergesort')
    f_sorted = f_vals[order]
    tol_exact = span * 1e-12
    jumps = np.empty(n, dtype=bool)
    jumps[0] = True
    jumps[1:] = np.diff(f_sorted) > tol_exact
    n_unique = int(np.sum(jumps))

    if n_unique <= max_bins:
        bin_sorted = np.cumsum(jumps) - 1
        bin_idx = np.empty(n, dtype=np.intp)
        bin_idx[order] = bin_sorted
        k_bins = n_unique
    else:
        # Uniform sub-Nyquist quantization + empty-bin compaction: O(N) time and bounded max delta_f <= span / (2 * max_bins)
        scaled = (f_vals - f_min) * ((max_bins - 1e-9) / span)
        raw_idx = np.clip(np.floor(scaled).astype(np.intp), 0, max_bins - 1)
        present = np.zeros(max_bins, dtype=bool)
        present[raw_idx] = True
        remap = np.cumsum(present) - 1
        bin_idx = remap[raw_idx]
        k_bins = int(present.sum())

    w_sum = np.bincount(bin_idx, weights=amp_weights, minlength=k_bins)
    fw_sum = np.bincount(bin_idx, weights=amp_weights * f_vals, minlength=k_bins)
    # Fallback unweighted mean for zero-amplitude bins
    cnt = np.bincount(bin_idx, minlength=k_bins)
    f_plain = np.bincount(bin_idx, weights=f_vals, minlength=k_bins) / np.maximum(cnt, 1)
    f_eff = np.where(w_sum > 0.0, fw_sum / np.where(w_sum > 0.0, w_sum, 1.0), f_plain)
    return f_eff, bin_idx


def _rearrange_and_project(fu: np.ndarray, fv: np.ndarray, weights_list: list[np.ndarray],
                           u_mm: np.ndarray, v_mm: np.ndarray, bins_u: int, bins_v: int) -> list[np.ndarray]:
    """Core ASR sparse spectral rearrangement and optimal triple-product synthesis for 1..K components."""
    # Joint amplitude weight across all field components ensures consistent frequency bins when shared,
    # or per-component amplitude weighting for maximal component fidelity when tilted.
    results = []
    u_row = np.asarray(u_mm, dtype=float).reshape(1, -1)
    v_col = np.asarray(v_mm, dtype=float).reshape(-1, 1)
    for comp_w in weights_list:
        amp = np.abs(comp_w)
        peak_amp = float(np.max(amp)) if amp.size else 0.0
        if peak_amp <= 0.0:
            results.append(np.zeros((v_col.shape[0], u_row.shape[1]), dtype=np.complex128))
            continue
        keep = amp >= peak_amp * 1e-10
        fu_k = fu[keep]
        fv_k = fv[keep]
        w_k = comp_w[keep]
        amp_k = amp[keep]
        # Guarantee sub-Nyquist phase accuracy across the full detector span so coarse bin merging
        # never aliases off-center spots or violates Parseval passivity.
        u_reach = max(float(np.max(np.abs(u_row))), 0.5 * float(np.ptp(u_row)), 1e-9)
        v_reach = max(float(np.max(np.abs(v_col))), 0.5 * float(np.ptp(v_col)), 1e-9)
        nyq_u = int(math.ceil(3.0 * float(np.ptp(fu_k)) * u_reach)) if fu_k.size > 1 else 1
        nyq_v = int(math.ceil(3.0 * float(np.ptp(fv_k)) * v_reach)) if fv_k.size > 1 else 1
        eff_bins_u = min(max(int(bins_u), nyq_u), 4096)
        eff_bins_v = min(max(int(bins_v), nyq_v), 4096)
        fu_eff, idx_u = _bin_1d_frequencies(fu_k, amp_k, eff_bins_u)
        fv_eff, idx_v = _bin_1d_frequencies(fv_k, amp_k, eff_bins_v)
        nb_v = fv_eff.size
        nb_u = fu_eff.size
        flat_idx = idx_v * nb_u + idx_u
        fw_re = np.bincount(flat_idx, weights=w_k.real, minlength=nb_v * nb_u).reshape(nb_v, nb_u)
        fw_im = np.bincount(flat_idx, weights=w_k.imag, minlength=nb_v * nb_u).reshape(nb_v, nb_u)
        fw = fw_re + 1j * fw_im
        mv = np.exp(1j * TAU * (v_col @ fv_eff.reshape(1, -1)))
        mu = np.exp(1j * TAU * (fu_eff.reshape(-1, 1) @ u_row))
        results.append(_optimal_triple_product(mv, fw, mu))
    return results


def _choose_spectral_grid(U_components: list[np.ndarray], dx_mm: float, dy_mm: float, lam_mm: float,
                          source_frame: dict, target_frame: dict, u_mm: np.ndarray, v_mm: np.ndarray,
                          oversample: float = 3.0, max_freq_samples: int = 1536):
    """Select exact discrete Fourier grid (n_fx, n_fy) avoiding spatial & transfer-function aliasing."""
    ny, nx = U_components[0].shape
    # Estimate active spectral bandwidth from 2D FFT so smooth paraxial beams do not over-pad unnecessarily
    spec_energy = sum(np.abs(np.fft.fftshift(np.fft.fft2(c))) ** 2 for c in U_components)
    total_e = float(np.sum(spec_energy))
    fx_0 = np.fft.fftshift(np.fft.fftfreq(nx, dx_mm))
    fy_0 = np.fft.fftshift(np.fft.fftfreq(ny, dy_mm))
    fxx_0, fyy_0 = np.meshgrid(fx_0, fy_0)
    fr_0 = np.hypot(fxx_0, fyy_0)
    if total_e > 0.0:
        active = spec_energy >= total_e * 1e-7
        f_act = float(np.max(fr_0[active])) if np.any(active) else (1.0 / (2.0 * max(dx_mm, dy_mm)))
    else:
        f_act = 1.0 / (2.0 * max(dx_mm, dy_mm))
    f_act = min(max(f_act, 2.0 / max(nx * dx_mm, ny * dy_mm)), 0.995 / lam_mm)

    # Project target bounding corners into source local coordinates
    Q = source_frame['R'].T @ target_frame['R']
    d_s = source_frame['R'].T @ (target_frame['p'] - source_frame['p'])
    uu, vv = np.meshgrid([float(u_mm[0]), float(u_mm[-1])], [float(v_mm[0]), float(v_mm[-1])])
    pts_s = d_s[:, None] + Q[:, 0:1] * uu.ravel()[None, :] + Q[:, 1:2] * vv.ravel()[None, :]
    span_xs = float(np.max(np.abs(pts_s[0]))) + 0.5 * nx * dx_mm
    span_ys = float(np.max(np.abs(pts_s[1]))) + 0.5 * ny * dy_mm
    max_zs = max(float(np.max(np.abs(pts_s[2]))), lam_mm)

    cos_min = math.sqrt(max(1.0 - (lam_mm * f_act) ** 2, 0.02))
    df_tf = cos_min / max(lam_mm * max_zs * max(f_act, 1e-9), 1e-12)
    df_x = min(1.0 / max(2.0 * span_xs, nx * dx_mm), df_tf)
    df_y = min(1.0 / max(2.0 * span_ys, ny * dy_mm), df_tf)

    n_fx = int(min(max(nx, math.ceil(oversample / (dx_mm * df_x))), max_freq_samples))
    n_fy = int(min(max(ny, math.ceil(oversample / (dy_mm * df_y))), max_freq_samples))
    # Prevent spatial wrap-around when n_fx/n_fy hits max_freq_samples on small-beam / wide-detector geometries
    # by matching frequency spacing to the detector span while keeping the active beam bandwidth intact.
    dfx_raw = 1.0 / (n_fx * dx_mm)
    dfy_raw = 1.0 / (n_fy * dy_mm)
    dfx_safe = 1.0 / max(2.2 * span_xs, nx * dx_mm)
    dfy_safe = 1.0 / max(2.2 * span_ys, ny * dy_mm)
    dfx = min(dfx_raw, max(dfx_safe, 2.2 * f_act / max(n_fx, 1))) if dfx_raw > dfx_safe else dfx_raw
    dfy = min(dfy_raw, max(dfy_safe, 2.2 * f_act / max(n_fy, 1))) if dfy_raw > dfy_safe else dfy_raw
    return n_fx, n_fy, dfx, dfy, d_s, Q


def _source_spectrum_mtp(U: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray, dx_mm: float, dy_mm: float,
                         fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """Continuous-scaled 2D DFT A0(fy, fx) = sum U(y, x) exp(-i 2pi (x fx + y fy)) dx dy."""
    my = np.exp(-1j * TAU * (fy.reshape(-1, 1) @ y_mm.reshape(1, -1)))
    mx = np.exp(-1j * TAU * (x_mm.reshape(-1, 1) @ fx.reshape(1, -1)))
    return _optimal_triple_product(my, U, mx) * (dx_mm * dy_mm)


def propagate_scalar_asr(
    U0: np.ndarray,
    dx_mm: float,
    dy_mm: float,
    wavelength_nm: float,
    *,
    index: float = 1.0,
    z_mm: float | None = None,
    source_frame: dict | None = None,
    target_frame: dict | None = None,
    tilt_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    out_nx: int | None = None,
    out_ny: int | None = None,
    out_dx_mm: float | None = None,
    out_dy_mm: float | None = None,
    bins_u: int = 600,
    bins_v: int = 600,
    centering: str = 'fft',
    max_freq_samples: int = 1536,
) -> dict:
    """Scalar diffraction between two arbitrary 3D planes using Angular Spectrum Rearrangement."""
    U0 = np.asarray(U0, dtype=np.complex128)
    if U0.ndim != 2:
        raise ValueError('U0 must be a 2D complex array')
    ny, nx = U0.shape
    lam_mm = float(wavelength_nm) * 1e-6 / float(index)
    sf = make_frame() if source_frame is None else source_frame
    if target_frame is None:
        dist = 0.0 if z_mm is None else float(z_mm)
        tf = make_frame(sf['p'] + dist * sf['n'], tilt_deg)
    else:
        tf = target_frame

    lu = int(nx if out_nx is None else out_nx)
    lv = int(ny if out_ny is None else out_ny)
    du = float(dx_mm if out_dx_mm is None else out_dx_mm)
    dv = float(dy_mm if out_dy_mm is None else out_dy_mm)

    x_mm, y_mm = grid_axes(nx, ny, dx_mm, dy_mm, centering=centering)
    u_mm, v_mm = grid_axes(lu, lv, du, dv, centering=centering)

    # Exact identity shortcut when planes, grids, and poses coincide
    same_pose = (np.linalg.norm(tf['p'] - sf['p']) <= 1e-12
                 and np.max(np.abs(tf['R'] - sf['R'])) <= 1e-12
                 and lu == nx and lv == ny and abs(du - dx_mm) <= 1e-15 and abs(dv - dy_mm) <= 1e-15)
    p_in = float(np.sum(np.abs(U0) ** 2) * dx_mm * dy_mm)
    if same_pose:
        return dict(
            field=U0.copy(),
            u_mm=u_mm,
            v_mm=v_mm,
            dx_mm=du,
            dy_mm=dv,
            source_frame=sf,
            target_frame=tf,
            input_power=p_in,
            output_power=p_in,
            spectral_grid=(nx, ny),
            merged_bins=(nx, ny),
            evanescent_removed_fraction=0.0,
            warnings=[],
        )

    n_fx, n_fy, dfx, dfy, d_s, Q = _choose_spectral_grid([U0], dx_mm, dy_mm, lam_mm, sf, tf, u_mm, v_mm, max_freq_samples=max_freq_samples)
    fx = (np.arange(n_fx, dtype=float) - (n_fx // 2)) * dfx
    fy = (np.arange(n_fy, dtype=float) - (n_fy // 2)) * dfy

    A0 = _source_spectrum_mtp(U0, x_mm, y_mm, dx_mm, dy_mm, fx, fy)
    fxx, fyy = np.meshgrid(fx, fy)
    inv_lam2 = 1.0 / (lam_mm * lam_mm)
    fperp2 = fxx * fxx + fyy * fyy
    prop = fperp2 <= inv_lam2
    spec_total = float(np.sum(np.abs(A0) ** 2) * dfx * dfy)
    evan_frac = float(np.sum(np.abs(A0[~prop]) ** 2) * dfx * dfy / spec_total) if spec_total > 0.0 else 0.0

    fx_p = fxx[prop]
    fy_p = fyy[prop]
    fz_p = np.sqrt(np.maximum(0.0, inv_lam2 - fx_p * fx_p - fy_p * fy_p))

    # Translation phase in source frame (preserve sub-wavelength precision via remainder on large z)
    phase_cycles = (
        np.remainder(fx_p * d_s[0], 1.0)
        + np.remainder(fy_p * d_s[1], 1.0)
        + np.remainder(fz_p * d_s[2], 1.0)
    )
    W = A0[prop] * (dfx * dfy) * np.exp(1j * TAU * phase_cycles)

    # Rotate propagating wavevectors into target local frame: f_t = Q^T @ f_s
    fu = Q[0, 0] * fx_p + Q[1, 0] * fy_p + Q[2, 0] * fz_p
    fv = Q[0, 1] * fx_p + Q[1, 1] * fy_p + Q[2, 1] * fz_p

    (U_out,) = _rearrange_and_project(fu, fv, [W], u_mm, v_mm, int(bins_u), int(bins_v))
    cos_axes = float(abs(sf['n'] @ tf['n']))
    p_out = float(np.sum(np.abs(U_out) ** 2) * du * dv * max(cos_axes, 1e-6)) if cos_axes > 1e-3 else float(np.sum(np.abs(U_out) ** 2) * du * dv)
    warnings = []
    if evan_frac > 1e-4:
        warnings.append(f'ASR discarded {evan_frac:.2%} evanescent spectral energy (homogeneous far-from-subwavelength propagation).')
    return dict(
        field=U_out,
        u_mm=u_mm,
        v_mm=v_mm,
        dx_mm=du,
        dy_mm=dv,
        source_frame=sf,
        target_frame=tf,
        input_power=p_in,
        output_power=p_out,
        scalar_integral_power=float(np.sum(np.abs(U_out) ** 2) * du * dv),
        spectral_grid=(n_fx, n_fy),
        merged_bins=(int(bins_u), int(bins_v)),
        evanescent_removed_fraction=evan_frac,
        warnings=warnings,
    )


def propagate_vector_asr(
    Eu0: np.ndarray,
    Ev0: np.ndarray,
    dx_mm: float,
    dy_mm: float,
    wavelength_nm: float,
    *,
    index: float = 1.0,
    z_mm: float | None = None,
    source_frame: dict | None = None,
    target_frame: dict | None = None,
    tilt_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    out_nx: int | None = None,
    out_ny: int | None = None,
    out_dx_mm: float | None = None,
    out_dy_mm: float | None = None,
    bins_u: int = 600,
    bins_v: int = 600,
    centering: str = 'fft',
    max_freq_samples: int = 1024,
) -> dict:
    """Full 3D Maxwell vectorial diffraction between arbitrary planes via ASR.

    Enforces div(E) = 0 -> E_ns(fx, fy) = -(fx * E_us + fy * E_vs) / fz on propagating waves,
    transforms to global Cartesian [Ex, Ey, Ez] AND target local [Eu, Ev, Ew], and computes
    exact Poynting normal flux through the arbitrary target plane.
    """
    Eu0 = np.asarray(Eu0, dtype=np.complex128)
    Ev0 = np.asarray(Ev0, dtype=np.complex128)
    if Eu0.shape != Ev0.shape or Eu0.ndim != 2:
        raise ValueError('Eu0 and Ev0 must have identical 2D shape')
    ny, nx = Eu0.shape
    lam_mm = float(wavelength_nm) * 1e-6 / float(index)
    sf = make_frame() if source_frame is None else source_frame
    tf = make_frame(sf['p'] + (0.0 if z_mm is None else float(z_mm)) * sf['n'], tilt_deg) if target_frame is None else target_frame

    lu = int(nx if out_nx is None else out_nx)
    lv = int(ny if out_ny is None else out_ny)
    du = float(dx_mm if out_dx_mm is None else out_dx_mm)
    dv = float(dy_mm if out_dy_mm is None else out_dy_mm)

    x_mm, y_mm = grid_axes(nx, ny, dx_mm, dy_mm, centering=centering)
    u_mm, v_mm = grid_axes(lu, lv, du, dv, centering=centering)

    n_fx, n_fy, dfx, dfy, d_s, Q = _choose_spectral_grid([Eu0, Ev0], dx_mm, dy_mm, lam_mm, sf, tf, u_mm, v_mm, max_freq_samples=max_freq_samples)
    fx = (np.arange(n_fx, dtype=float) - (n_fx // 2)) * dfx
    fy = (np.arange(n_fy, dtype=float) - (n_fy // 2)) * dfy

    Au = _source_spectrum_mtp(Eu0, x_mm, y_mm, dx_mm, dy_mm, fx, fy)
    Av = _source_spectrum_mtp(Ev0, x_mm, y_mm, dx_mm, dy_mm, fx, fy)
    fxx, fyy = np.meshgrid(fx, fy)
    inv_lam = 1.0 / lam_mm
    inv_lam2 = inv_lam * inv_lam
    fperp2 = fxx * fxx + fyy * fyy
    # Exclude grazing k_z -> 0 singularity cleanly
    prop = fperp2 < inv_lam2 * (1.0 - 1e-7)

    fx_p = fxx[prop]
    fy_p = fyy[prop]
    fz_p = np.sqrt(inv_lam2 - fx_p * fx_p - fy_p * fy_p)

    Au_p = Au[prop]
    Av_p = Av[prop]
    An_p = -(fx_p * Au_p + fy_p * Av_p) / fz_p

    phase_cycles = (
        np.remainder(fx_p * d_s[0], 1.0)
        + np.remainder(fy_p * d_s[1], 1.0)
        + np.remainder(fz_p * d_s[2], 1.0)
    )
    carrier = (dfx * dfy) * np.exp(1j * TAU * phase_cycles)
    Wu_s = Au_p * carrier
    Wv_s = Av_p * carrier
    Wn_s = An_p * carrier

    # Global Cartesian spectral weights E_global = R_s @ [Wu_s, Wv_s, Wn_s]
    Rs = sf['R']
    Wx = Rs[0, 0] * Wu_s + Rs[0, 1] * Wv_s + Rs[0, 2] * Wn_s
    Wy = Rs[1, 0] * Wu_s + Rs[1, 1] * Wv_s + Rs[1, 2] * Wn_s
    Wz = Rs[2, 0] * Wu_s + Rs[2, 1] * Wv_s + Rs[2, 2] * Wn_s

    # Unit wavevectors in global frame for exact Poynting vector H_aux = s_hat x E
    sx = (Rs[0, 0] * fx_p + Rs[0, 1] * fy_p + Rs[0, 2] * fz_p) * lam_mm
    sy = (Rs[1, 0] * fx_p + Rs[1, 1] * fy_p + Rs[1, 2] * fz_p) * lam_mm
    sz = (Rs[2, 0] * fx_p + Rs[2, 1] * fy_p + Rs[2, 2] * fz_p) * lam_mm
    Bx = sy * Wz - sz * Wy
    By = sz * Wx - sx * Wz
    Bz = sx * Wy - sy * Wx

    fu = Q[0, 0] * fx_p + Q[1, 0] * fy_p + Q[2, 0] * fz_p
    fv = Q[0, 1] * fx_p + Q[1, 1] * fy_p + Q[2, 1] * fz_p

    Ex, Ey, Ez, Hx, Hy, Hz = _rearrange_and_project(
        fu, fv, [Wx, Wy, Wz, Bx, By, Bz], u_mm, v_mm, int(bins_u), int(bins_v)
    )
    E_global = np.stack((Ex, Ey, Ez), axis=-1)
    H_global = np.stack((Hx, Hy, Hz), axis=-1)
    # Time-averaged radiative flux normal to target plane: Re(E x H*) . n_t
    poynting_vec = np.real(np.cross(E_global, np.conj(H_global)))
    normal_flux_density = np.abs(poynting_vec @ tf['n'])
    energy_density = np.abs(Ex) ** 2 + np.abs(Ey) ** 2 + np.abs(Ez) ** 2
    E_local = E_global @ tf['R']

    return dict(
        E_global=E_global,
        E_local=E_local,
        intensity=energy_density,
        normal_flux_density=normal_flux_density,
        pixel_power=normal_flux_density * (du * dv),
        u_mm=u_mm,
        v_mm=v_mm,
        dx_mm=du,
        dy_mm=dv,
        source_frame=sf,
        target_frame=tf,
        total_normal_power=float(np.sum(normal_flux_density) * du * dv),
        spectral_grid=(n_fx, n_fy),
        merged_bins=(int(bins_u), int(bins_v)),
    )


def focus_debye_vector_asr(
    *,
    wavelength_nm: float,
    na: float,
    index: float = 1.0,
    focal_mm: float = 1.0,
    pupil_res: int = 129,
    amp: np.ndarray | None = None,
    phase_rad: np.ndarray | None = None,
    jones_uv: tuple[complex, complex] | np.ndarray = (1.0 + 0j, 0.0 + 0j),
    pol_map_uv: np.ndarray | None = None,
    target_frame: dict | None = None,
    tilt_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    defocus_mm: float = 0.0,
    u_mm: np.ndarray | None = None,
    v_mm: np.ndarray | None = None,
    half_span_mm: float = 0.002,
    out_res: int = 101,
    bins_u: int = 256,
    bins_v: int = 256,
    apodization: str = 'sine',
) -> dict:
    """High-NA Richards-Wolf / Debye vectorial focusing onto arbitrary 3D tilted planes via ASR.

    Fixes the Ez matrix association bug in VectorialDiffraction_ASR_AP.m and normalizes
    electric field amplitude to actual input optical power P_in.
    """
    if na <= 0.0 or na >= index:
        raise ValueError(f'Objective NA ({na}) must satisfy 0 < NA < index ({index})')
    lam_mm = float(wavelength_nm) * 1e-6 / float(index)
    fc = float(na) / (float(wavelength_nm) * 1e-6)     # spatial cutoff frequency (cycles / mm)
    fn = float(index) / (float(wavelength_nm) * 1e-6)  # 1 / lam_mm

    p_axis = np.linspace(-1.0, 1.0, int(pupil_res))
    pxx, pyy = np.meshgrid(p_axis, p_axis)
    rho2 = pxx * pxx + pyy * pyy
    inside = rho2 <= 1.0
    sin_max = float(na) / float(index)
    sin_th = np.clip(np.sqrt(np.minimum(rho2, 1.0)) * sin_max, 0.0, 1.0 - 1e-12)
    cos_th = np.sqrt(1.0 - sin_th * sin_th)
    phi = np.arctan2(pyy, pxx)

    amp_grid = np.ones_like(pxx) if amp is None else np.asarray(amp, dtype=float)
    phs_grid = np.zeros_like(pxx) if phase_rad is None else np.asarray(phase_rad, dtype=float)
    if amp_grid.shape != pxx.shape or phs_grid.shape != pxx.shape:
        raise ValueError('amp and phase_rad must match (pupil_res, pupil_res)')

    if pol_map_uv is not None:
        pol = np.asarray(pol_map_uv, dtype=np.complex128)
        px_in, py_in = pol[..., 0], pol[..., 1]
    else:
        j = np.asarray(jones_uv, dtype=np.complex128).reshape(2)
        j = j / max(np.linalg.norm(j), 1e-30)
        px_in = np.full_like(pxx, j[0], dtype=np.complex128)
        py_in = np.full_like(pxx, j[1], dtype=np.complex128)

    # Richards-Wolf spherical polarization rotation (object transverse -> converging ray triad)
    c_p = np.cos(phi)
    s_p = np.sin(phi)
    m11 = 1.0 + (cos_th - 1.0) * (c_p * c_p)
    m12 = (cos_th - 1.0) * c_p * s_p
    m22 = 1.0 + (cos_th - 1.0) * (s_p * s_p)
    # Converging wave k = (-sin_th cos_phi, -sin_th sin_phi, cos_th) -> k . P = 0 requires Pz = +sin_th*(cos_phi*px + sin_phi*py)
    Px = m11 * px_in + m12 * py_in
    Py = m12 * px_in + m22 * py_in
    Pz = sin_th * (c_p * px_in + s_p * py_in)

    # Pupil physical spacing dx_pupil = (focal_mm * sin_max) * (2 / (pupil_res - 1))
    pupil_radius_mm = float(focal_mm) * sin_max
    dp_mm = 2.0 * pupil_radius_mm / max(pupil_res - 1, 1)
    U_in = np.where(inside, amp_grid * np.exp(1j * phs_grid), 0.0)
    p_in = float(np.sum((np.abs(U_in * px_in) ** 2 + np.abs(U_in * py_in) ** 2)[inside]) * dp_mm * dp_mm)

    aaf = np.sqrt(cos_th) if apodization == 'sine' else np.ones_like(cos_th)
    apf = 1.0 / cos_th

    # In frequency space f_x = -sin_th cos_phi / lam_mm -> flip pupil coordinates (rot90 by 180 deg)
    df = 2.0 * fc / max(pupil_res - 1, 1)
    # Physical scaling so Parseval normal flux integrates to input power p_in:
    # A(fx, fy) = -i * focal_mm * lam_mm * U_pupil(-fx, -fy) * aaf / cos_th
    # Let's check units: [focal_mm * lam_mm * (V/mm) * df^2] = [mm * mm * (V/mm) * mm^-2] = V/mm!
    # At focus (u=v=0), for uniform U0: sum = (-i / (lam_mm * focal_mm)) * sum(U0 * dp_mm^2) -> |E(0)|^2 = P * Area / (lam_mm * focal_mm)^2!
    prefactor = -1j * float(focal_mm) * lam_mm * (df * df)
    E0 = prefactor * U_in * aaf * apf
    Ex0 = np.rot90(E0 * Px, 2)
    Ey0 = np.rot90(E0 * Py, 2)
    Ez0 = np.rot90(E0 * Pz, 2)
    inside_f = np.rot90(inside, 2)

    fxy = np.linspace(-fc, fc, int(pupil_res))
    fxx, fyy = np.meshgrid(fxy, fxy)
    fx_p = fxx[inside_f]
    fy_p = fyy[inside_f]
    fz_p = np.sqrt(np.maximum(0.0, fn * fn - fx_p * fx_p - fy_p * fy_p))

    sf = make_frame((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    tf = make_frame((0.0, 0.0, float(defocus_mm)), tilt_deg) if target_frame is None else target_frame
    u_ax = np.linspace(-half_span_mm, half_span_mm, int(out_res)) if u_mm is None else np.asarray(u_mm, dtype=float)
    v_ax = np.linspace(-half_span_mm, half_span_mm, int(out_res)) if v_mm is None else np.asarray(v_mm, dtype=float)
    du = float(u_ax[1] - u_ax[0]) if u_ax.size > 1 else 2.0 * half_span_mm
    dv = float(v_ax[1] - v_ax[0]) if v_ax.size > 1 else 2.0 * half_span_mm

    d_s = tf['p'] - sf['p']
    Q = tf['R']
    phase_d = TAU * (fx_p * d_s[0] + fy_p * d_s[1] + fz_p * d_s[2])
    shift = np.exp(1j * phase_d)

    Wx = Ex0[inside_f] * shift
    Wy = Ey0[inside_f] * shift
    Wz = Ez0[inside_f] * shift

    sx = fx_p * lam_mm
    sy = fy_p * lam_mm
    sz = fz_p * lam_mm
    Bx = sy * Wz - sz * Wy
    By = sz * Wx - sx * Wz
    Bz = sx * Wy - sy * Wx

    fu = Q[0, 0] * fx_p + Q[1, 0] * fy_p + Q[2, 0] * fz_p
    fv = Q[0, 1] * fx_p + Q[1, 1] * fy_p + Q[2, 1] * fz_p

    Ex, Ey, Ez, Hx, Hy, Hz = _rearrange_and_project(
        fu, fv, [Wx, Wy, Wz, Bx, By, Bz], u_ax, v_ax, int(bins_u), int(bins_v)
    )
    E_global = np.stack((Ex, Ey, Ez), axis=-1)
    H_global = np.stack((Hx, Hy, Hz), axis=-1)
    normal_flux = np.abs(np.real(np.cross(E_global, np.conj(H_global))) @ tf['n'])
    intensity = np.abs(Ex) ** 2 + np.abs(Ey) ** 2 + np.abs(Ez) ** 2
    return dict(
        Ex=Ex,
        Ey=Ey,
        Ez=Ez,
        E_global=E_global,
        intensity=intensity,
        normal_flux_density=normal_flux,
        pixel_power=normal_flux * (du * dv),
        u_mm=u_ax,
        v_mm=v_ax,
        dx_mm=du,
        dy_mm=dv,
        input_power=p_in,
        captured_power=float(np.sum(normal_flux) * du * dv),
        target_frame=tf,
    )


def _unwrap_from_center(phase_2d: np.ndarray, axis: int) -> np.ndarray:
    """Unwrap 2D phase differences outward from the central unaliased pixel along `axis`."""
    mid = phase_2d.shape[axis] // 2
    if axis == 1:
        right = np.unwrap(phase_2d[:, mid:], axis=1)
        left = np.unwrap(phase_2d[:, :mid + 1][:, ::-1], axis=1)[:, ::-1]
        return np.concatenate([left[:, :-1], right], axis=1)
    bottom = np.unwrap(phase_2d[mid:, :], axis=0)
    top = np.unwrap(phase_2d[:mid + 1, :][::-1, :], axis=0)[::-1, :]
    return np.concatenate([top[:-1, :], bottom], axis=0)


def estimate_pilot_quadratic(U0: np.ndarray, dx_mm: float, dy_mm: float, lam_mm: float, *, centering: str = 'fft') -> dict:
    """Fit dominant linear tilt (sx, sy) and quadratic curvature (cx=1/Rx, cy=1/Ry) from local phase derivatives.

    Unwraps 1st-difference phase outward from the beam center so even outer zones
    exceeding pi/pixel are recovered cleanly when 2nd differences satisfy k*|c|*dx^2 < pi.
    """
    ny, nx = U0.shape
    x, y = grid_axes(nx, ny, dx_mm, dy_mm, centering=centering)
    k = TAU / lam_mm
    amp2 = np.abs(U0) ** 2
    peak = float(np.max(amp2))
    if peak <= 0.0:
        return dict(tx=0.0, ty=0.0, cx=0.0, cy=0.0)

    # X phase difference: dphi/dx ~ k * (tx + cx * x_mid)
    cross_x = np.conj(U0[:, :-1]) * U0[:, 1:]
    w_x = np.abs(cross_x)
    mask_x = w_x > peak * 1e-4
    if np.any(mask_x):
        dphi_dx = _unwrap_from_center(np.angle(cross_x), axis=1) / dx_mm
        xx_mid = np.broadcast_to(0.5 * (x[:-1] + x[1:])[None, :], cross_x.shape)
        W = w_x[mask_x]
        X_mat = np.column_stack((np.ones_like(W), xx_mid[mask_x]))
        beta_x, *_ = np.linalg.lstsq(X_mat * np.sqrt(W)[:, None], (dphi_dx[mask_x] / k) * np.sqrt(W), rcond=None)
        tx, cx = float(beta_x[0]), float(beta_x[1])
    else:
        tx = cx = 0.0

    # Y phase difference: dphi/dy ~ k * (ty + cy * y_mid)
    cross_y = np.conj(U0[:-1, :]) * U0[1:, :]
    w_y = np.abs(cross_y)
    mask_y = w_y > peak * 1e-4
    if np.any(mask_y):
        dphi_dy = _unwrap_from_center(np.angle(cross_y), axis=0) / dy_mm
        yy_mid = np.broadcast_to(0.5 * (y[:-1] + y[1:])[:, None], cross_y.shape)
        W = w_y[mask_y]
        Y_mat = np.column_stack((np.ones_like(W), yy_mid[mask_y]))
        beta_y, *_ = np.linalg.lstsq(Y_mat * np.sqrt(W)[:, None], (dphi_dy[mask_y] / k) * np.sqrt(W), rcond=None)
        ty, cy = float(beta_y[0]), float(beta_y[1])
    else:
        ty = cy = 0.0

    return dict(tx=tx, ty=ty, cx=cx, cy=cy)


def propagate_semi_analytical(
    U0: np.ndarray,
    dx_mm: float,
    dy_mm: float,
    z_mm: float,
    wavelength_nm: float,
    *,
    index: float = 1.0,
    out_nx: int | None = None,
    out_ny: int | None = None,
    out_dx_mm: float | None = None,
    out_dy_mm: float | None = None,
    pilot_cx: float | None = None,
    pilot_cy: float | None = None,
    pilot_tx: float | None = None,
    pilot_ty: float | None = None,
    pilot_already_stripped: bool = False,
    centering: str = 'fft',
) -> dict:
    """Semi-analytical quadratic pilot-phase peeling propagator (crosses focal caustics cleanly).

    Decomposes U0(x, y) = A_res(x, y) * exp(i k (tx x + ty y + 0.5 cx x^2 + 0.5 cy y^2)).
    When z approaches focus (|1 + z * c| < 0.25) or custom output pitch is given, evaluates
    the exact Huygens-Collins scaled Fourier integral via separable Matrix Triple Product
    with residual chirp (1/z + c) -> 0 at focus, automatically capturing the Gouy phase shift.
    Otherwise uses coordinate-scaled angular spectrum propagation.
    """
    U0 = np.asarray(U0, dtype=np.complex128)
    ny, nx = U0.shape
    lam_mm = float(wavelength_nm) * 1e-6 / float(index)
    k = TAU / lam_mm
    z = float(z_mm)
    lu = int(nx if out_nx is None else out_nx)
    lv = int(ny if out_ny is None else out_ny)
    du = float(dx_mm if out_dx_mm is None else out_dx_mm)
    dv = float(dy_mm if out_dy_mm is None else out_dy_mm)

    x, y = grid_axes(nx, ny, dx_mm, dy_mm, centering=centering)
    u, v = grid_axes(lu, lv, du, dv, centering=centering)
    p_in = float(np.sum(np.abs(U0) ** 2) * dx_mm * dy_mm)
    if abs(z) <= 1e-15 and lu == nx and lv == ny and abs(du - dx_mm) <= 1e-15 and abs(dv - dy_mm) <= 1e-15:
        return dict(field=U0.copy(), u_mm=u, v_mm=v, dx_mm=du, dy_mm=dv, input_power=p_in, output_power=p_in,
                    regime='identity', pilot=dict(tx=0.0, ty=0.0, cx=0.0, cy=0.0), warnings=[])

    if pilot_already_stripped:
        cx = 0.0 if pilot_cx is None else float(pilot_cx)
        cy = 0.0 if pilot_cy is None else float(pilot_cy)
        tx = 0.0 if pilot_tx is None else float(pilot_tx)
        ty = 0.0 if pilot_ty is None else float(pilot_ty)
    else:
        est = estimate_pilot_quadratic(U0, dx_mm, dy_mm, lam_mm, centering=centering)
        cx = est['cx'] if pilot_cx is None else float(pilot_cx)
        cy = est['cy'] if pilot_cy is None else float(pilot_cy)
        tx = est['tx'] if pilot_tx is None else float(pilot_tx)
        ty = est['ty'] if pilot_ty is None else float(pilot_ty)

    xx, yy = np.meshgrid(x, y)
    uu, vv = np.meshgrid(u, v)

    # Check whether residual quadratic chirp in Huygens-Collins integral is well-sampled on (x, y):
    # Residual phase slope at edge: k * |(1/z + cx) * x_max| * dx <= pi
    res_slope_x = abs((1.0 / z + cx) * max(abs(float(x[0])), abs(float(x[-1])))) * k * dx_mm if abs(z) > 0 else math.inf
    res_slope_y = abs((1.0 / z + cy) * max(abs(float(y[0])), abs(float(y[-1])))) * k * dy_mm if abs(z) > 0 else math.inf

    if max(res_slope_x, res_slope_y) <= 0.85 * math.pi:
        # Exact Huygens-Collins integral with stripped pilot curvature -> residual chirp cancels near focus z = -1/c!
        if pilot_already_stripped:
            U_env = U0
        else:
            pilot_phase = k * (tx * xx + ty * yy + 0.5 * cx * xx * xx + 0.5 * cy * yy * yy)
            U_env = U0 * np.exp(-1j * pilot_phase)
        chirp_in = np.exp(1j * k * (tx * xx + ty * yy + 0.5 * (1.0 / z + cx) * xx * xx + 0.5 * (1.0 / z + cy) * yy * yy))
        G = U_env * chirp_in * (dx_mm * dy_mm)
        my = np.exp(-1j * TAU * (v.reshape(-1, 1) @ y.reshape(1, -1)) / (lam_mm * z))
        mx = np.exp(-1j * TAU * (x.reshape(-1, 1) @ u.reshape(1, -1)) / (lam_mm * z))
        global_phase = TAU * ((z / lam_mm) % 1.0)
        chirp_out = (np.exp(1j * global_phase) / (1j * lam_mm * z)) * np.exp(1j * (0.5 * k / z) * (uu * uu + vv * vv))
        U_out = chirp_out * _optimal_triple_product(my, G, mx)
        p_out = float(np.sum(np.abs(U_out) ** 2) * du * dv)
        return dict(
            field=U_out, u_mm=u, v_mm=v, dx_mm=du, dy_mm=dv,
            input_power=p_in, output_power=p_out,
            regime='collins_through_caustic',
            pilot=dict(tx=tx, ty=ty, cx=cx, cy=cy),
            warnings=[],
        )

    # Otherwise use Talanov / Fresnel Coordinate-Scaling Theorem when |mx_scale|, |my_scale| > 0.15
    # (exact for BOTH pre-caustic M > 0 and post-caustic M < 0 with -pi/2 Maslov/Gouy shift per inverted axis!)
    mx_scale = 1.0 + z * cx
    my_scale = 1.0 + z * cy
    if abs(mx_scale) > 0.15 and abs(my_scale) > 0.15 and (abs(cx) + abs(cy) > 1e-9 or pilot_already_stripped):
        if pilot_already_stripped:
            U_env = U0
        else:
            pilot_phase = k * (tx * xx + ty * yy + 0.5 * cx * xx * xx + 0.5 * cy * yy * yy)
            U_env = U0 * np.exp(-1j * pilot_phase)
        n_fx = max(nx * 2, 128)
        n_fy = max(ny * 2, 128)
        fx = (np.arange(n_fx, dtype=float) - (n_fx // 2)) / (n_fx * dx_mm)
        fy = (np.arange(n_fy, dtype=float) - (n_fy // 2)) / (n_fy * dy_mm)
        dfx = 1.0 / (n_fx * dx_mm)
        dfy = 1.0 / (n_fy * dy_mm)
        A_env = _source_spectrum_mtp(U_env, x, y, dx_mm, dy_mm, fx, fy)
        zx_eff = z / mx_scale
        zy_eff = z / my_scale
        tf_x = np.exp(-1j * math.pi * lam_mm * zx_eff * (fx * fx))
        tf_y = np.exp(-1j * math.pi * lam_mm * zy_eff * (fy * fy))
        A_prop = (tf_y[:, None] * A_env * tf_x[None, :]) * (dfx * dfy)
        xi = (u - z * tx) / mx_scale
        eta = (v - z * ty) / my_scale
        mv = np.exp(1j * TAU * (eta.reshape(-1, 1) @ fy.reshape(1, -1)))
        mu = np.exp(1j * TAU * (fx.reshape(-1, 1) @ xi.reshape(1, -1)))
        U_env_out = _optimal_triple_product(mv, A_prop, mu)
        global_phase = TAU * ((z / lam_mm) % 1.0)
        du_shift = uu - z * tx
        dv_shift = vv - z * ty
        gouy_phasor = (-1j) ** (int(mx_scale < 0.0) + int(my_scale < 0.0))
        carrier_out = (
            (gouy_phasor / math.sqrt(abs(mx_scale * my_scale)))
            * np.exp(1j * global_phase)
            * np.exp(1j * k * (
                tx * uu + ty * vv - 0.5 * z * (tx * tx + ty * ty)
                + 0.5 * (cx / mx_scale) * (du_shift * du_shift)
                + 0.5 * (cy / my_scale) * (dv_shift * dv_shift)
            ))
        )
        U_out = carrier_out * U_env_out
        p_out = float(np.sum(np.abs(U_out) ** 2) * du * dv)
        return dict(
            field=U_out, u_mm=u, v_mm=v, dx_mm=du, dy_mm=dv,
            input_power=p_in, output_power=p_out,
            regime='talanov_scaled_asm',
            pilot=dict(tx=tx, ty=ty, cx=cx, cy=cy),
            warnings=[],
        )

    # General exact non-paraxial fallback via ASR
    asr = propagate_scalar_asr(
        U0, dx_mm, dy_mm, wavelength_nm, index=index, z_mm=z,
        out_nx=lu, out_ny=lv, out_dx_mm=du, out_dy_mm=dv, centering=centering,
    )
    return dict(
        field=asr['field'], u_mm=u, v_mm=v, dx_mm=du, dy_mm=dv,
        input_power=p_in, output_power=asr['output_power'],
        regime='asr_exact',
        pilot=dict(tx=tx, ty=ty, cx=cx, cy=cy),
        warnings=asr['warnings'],
    )
