"""Birefringent crystal electrodynamics, GRIN/thermal RK4 ray integration, and external SMM hooks.

1. Uniaxial birefringent crystals (`model='birefringent'`):
   - Exact 3D dispersion-surface quadratic root for extraordinary wavevector q_e
   - Exact Hamilton/Poynting energy-flow vector s_e = (eps @ q_e) / |eps @ q_e| (spatial walk-off)
   - Exact phase OPL rate n_ray = q_e . s_e and boundary tangential wavevector conservation
2. Gradient-Index / thermal lens media (`model='grin'`):
   - Sharma canonical Hamiltonian ODE (dr/dtau = p, dp/dtau = n grad n, dOPL/dtau = n^2)
   - Vectorized 4th-order Runge-Kutta (RK4) + curved-boundary Newton landing (NumPy & PyTorch autograd)
3. External Scattering-Matrix Method (`smm_coating`) complex (r_s, r_p, t_s, t_p) lookup hook.
"""
import math
import numpy as np
from .arrays import Arrays
from .dispersion import refractive_index, sampled_law

NP_OPS = Arrays('numpy')


def validate_birefringent_medium(med: dict) -> dict:
    no = float(med.get('no', med.get('index', 1.5)))
    ne = float(med.get('ne', no))
    if not (math.isfinite(no) and 0.0 < no <= 4.0 and math.isfinite(ne) and 0.0 < ne <= 4.0):
        raise ValueError('Birefringent medium requires no and ne in (0, 4]')
    axis = med.get('optic_axis', [0.0, 0.0, 1.0])
    if not isinstance(axis, (list, tuple)) or len(axis) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in axis):
        raise ValueError('Birefringent medium requires a finite 3D optic_axis')
    norm = math.sqrt(sum(float(v) ** 2 for v in axis))
    if norm <= 1e-12:
        raise ValueError('Birefringent optic_axis must be nonzero')
    frame_kind = str(med.get('optic_axis_frame', 'local'))
    if frame_kind not in ('local', 'global'):
        raise ValueError("optic_axis_frame must be 'local' or 'global'")
    out = dict(med)
    out['no'] = no
    out['ne'] = ne
    out['index'] = no
    out['optic_axis'] = [float(v) / norm for v in axis]
    out['optic_axis_frame'] = frame_kind
    if 'no_samples' in med and med['no_samples'] is not None:
        out['no_samples'] = sampled_law(med['no_samples'])['samples']
    if 'ne_samples' in med and med['ne_samples'] is not None:
        out['ne_samples'] = sampled_law(med['ne_samples'])['samples']
    return out


def birefringent_indices(med: dict, wavelength_nm: float) -> tuple[float, float]:
    no = refractive_index({'model': 'tabulated', 'samples': med['no_samples']}, wavelength_nm) if med.get('no_samples') else float(med.get('no', med['index']))
    ne = refractive_index({'model': 'tabulated', 'samples': med['ne_samples']}, wavelength_nm) if med.get('ne_samples') else float(med.get('ne', med['index']))
    return float(no), float(ne)


def validate_grin_medium(med: dict) -> dict:
    n0 = float(med.get('index', 1.5))
    if not (math.isfinite(n0) and 0.0 < n0 <= 4.0):
        raise ValueError('GRIN medium requires base index in (0, 4]')
    gp = dict(med.get('grin_profile') or {})
    cleaned = dict(
        nr2=float(gp.get('nr2', 0.0)),
        nr4=float(gp.get('nr4', 0.0)),
        nx2=float(gp.get('nx2', 0.0)),
        ny2=float(gp.get('ny2', 0.0)),
        nz1=float(gp.get('nz1', 0.0)),
        nz2=float(gp.get('nz2', 0.0)),
        steps=int(gp.get('steps', 64)),
    )
    if not 4 <= cleaned['steps'] <= 2048:
        raise ValueError('grin_profile.steps must be in [4, 2048]')
    if not all(math.isfinite(v) for k, v in cleaned.items() if k != 'steps'):
        raise ValueError('grin_profile coefficients must be finite')
    out = dict(med)
    out['grin_profile'] = cleaned
    if 'samples' in med and med['samples'] is not None:
        out['samples'] = sampled_law(med['samples'])['samples']
    return out


def grin_base_index(med: dict, wavelength_nm: float) -> float:
    if med.get('samples'):
        return float(refractive_index({'model': 'tabulated', 'samples': med['samples']}, wavelength_nm))
    return float(med['index'])


def refract_birefringent_batch(k_in, normal, c_axis_world, *, n_in: float = 1.0,
                               q_in=None, no_out: float = 1.5, ne_out: float = 1.5):
    """Exact 3D vectorized uniaxial crystal refraction for N rays.

    Parameters
    ----------
    k_in : (N, 3) unit ray directions before boundary
    normal : (N, 3) unit surface normals
    c_axis_world : (3,) or (N, 3) unit crystal optic axis in the same coordinate frame
    n_in : scalar isotropic refractive index before boundary (used when q_in is None)
    q_in : optional (N, 3) exact incident phase wavevector (used when incident medium is birefringent)
    no_out, ne_out : ordinary and extraordinary refractive indices of outgoing crystal

    Returns dict with keys `'o'` and `'e'`, each containing:
      - `s_ray`: (N, 3) unit Poynting energy-flow direction
      - `k_phase`: (N, 3) unit phase normal
      - `q_vec`: (N, 3) phase wavevector (|q_vec| = n_phase)
      - `n_phase`: (N,) phase refractive index
      - `n_ray`: (N,) ray OPL index (q_vec . s_ray)
      - `pol`: (N, 3) real unit electric-field eigen-polarization vector
      - `tir`: (N,) boolean mask
      - `R_power`, `T_power`: (N,) mode Fresnel power reflectance and transmittance
    """
    k_in = np.asarray(k_in, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    c_ax = np.broadcast_to(np.asarray(c_axis_world, dtype=np.float64), k_in.shape).copy()
    c_ax /= np.linalg.norm(c_ax, axis=-1, keepdims=True)

    # Forward-pointing interface normal m_hat such that k_in . m_hat >= 0
    dot_kn = np.sum(k_in * normal, axis=-1, keepdims=True)
    sgn = np.where(dot_kn >= 0.0, 1.0, -1.0)
    m_hat = sgn * normal

    q_inc = (float(n_in) * k_in) if q_in is None else np.asarray(q_in, dtype=np.float64)
    n_inc_eff = np.linalg.norm(q_inc, axis=-1)
    cos_in = np.clip(np.abs(dot_kn[:, 0]), 0.0, 1.0)

    # Conserved tangential wavevector q_par
    q_m = np.sum(q_inc * m_hat, axis=-1, keepdims=True)
    q_par = q_inc - q_m * m_hat
    q_par2 = np.sum(q_par * q_par, axis=-1)

    # --- Ordinary mode (o) ---
    no2 = float(no_out) ** 2
    disc_o = no2 - q_par2
    tir_o = disc_o <= 1e-14
    xi_o = np.sqrt(np.clip(disc_o, 1e-30, None))
    q_o = q_par + xi_o[:, None] * m_hat
    k_o = q_o / float(no_out)
    s_o = k_o.copy()
    n_phase_o = np.full(len(k_in), float(no_out), dtype=np.float64)
    n_ray_o = n_phase_o.copy()

    # Eigen-polarization e_o perpendicular to both k_o and c_ax
    vo = np.cross(k_o, c_ax)
    vo_norm = np.linalg.norm(vo, axis=-1, keepdims=True)
    fallback_ax = np.eye(3)[np.argmin(np.abs(k_o), axis=-1)]
    vo_fb = np.cross(k_o, fallback_ax)
    vo = np.where(vo_norm > 1e-10, vo, vo_fb)
    e_o = vo / np.linalg.norm(vo, axis=-1, keepdims=True)

    # Mode Fresnel transmittance estimate using n_inc_eff and n_phase_o
    cos_o = np.clip(np.sum(k_o * m_hat, axis=-1), 0.0, 1.0)
    rs_o = (n_inc_eff * cos_in - n_phase_o * cos_o) / np.maximum(1e-30, n_inc_eff * cos_in + n_phase_o * cos_o)
    rp_o = (n_phase_o * cos_in - n_inc_eff * cos_o) / np.maximum(1e-30, n_phase_o * cos_in + n_inc_eff * cos_o)
    R_o = np.where(tir_o, 1.0, np.clip(0.5 * (rs_o ** 2 + rp_o ** 2), 0.0, 1.0))

    # --- Extraordinary mode (e) ---
    ne2 = float(ne_out) ** 2
    deps = ne2 - no2
    mc = np.sum(m_hat * c_ax, axis=-1)
    qc = np.sum(q_par * c_ax, axis=-1)

    A = no2 + deps * (mc * mc)
    B = 2.0 * deps * qc * mc
    C = no2 * q_par2 + deps * (qc * qc) - no2 * ne2
    disc_e = B * B - 4.0 * A * C
    tir_e = disc_e <= 1e-14
    # Unconditionally positive Poynting normal flux root: 2 A xi_e + B = +sqrt(disc_e) > 0
    xi_e = (-B + np.sqrt(np.clip(disc_e, 1e-30, None))) / (2.0 * A)
    q_e = q_par + xi_e[:, None] * m_hat
    n_phase_e = np.linalg.norm(q_e, axis=-1)
    k_e = q_e / np.maximum(1e-30, n_phase_e)[:, None]

    # Exact Poynting energy-flow vector S_e || eps @ q_e = no^2 q_e + (ne^2 - no^2)(q_e . c) c
    qe_dot_c = np.sum(q_e * c_ax, axis=-1, keepdims=True)
    eps_qe = no2 * q_e + deps * qe_dot_c * c_ax
    eps_qe_norm = np.linalg.norm(eps_qe, axis=-1, keepdims=True)
    s_e = eps_qe / np.maximum(1e-30, eps_qe_norm)
    n_ray_e = np.sum(q_e * s_e, axis=-1)

    # Exact electric field eigen-polarization E_e = eps^{-1} D_e, with D_e = c - (k_e . c) k_e
    ke_dot_c = np.sum(k_e * c_ax, axis=-1, keepdims=True)
    D_e = c_ax - ke_dot_c * k_e
    inv_no2 = 1.0 / no2
    inv_ne2 = 1.0 / ne2
    De_dot_c = np.sum(D_e * c_ax, axis=-1, keepdims=True)
    E_e = inv_no2 * D_e + (inv_ne2 - inv_no2) * De_dot_c * c_ax
    Ee_norm = np.linalg.norm(E_e, axis=-1, keepdims=True)
    # Degenerate optic-axis fallback: orthogonal to both k_e and e_o
    ee_fb = np.cross(k_e, e_o)
    ee_fb /= np.maximum(1e-30, np.linalg.norm(ee_fb, axis=-1, keepdims=True))
    e_e = np.where(Ee_norm > 1e-10, E_e / np.maximum(1e-30, Ee_norm), ee_fb)

    cos_e = np.clip(np.abs(np.sum(s_e * m_hat, axis=-1)), 0.0, 1.0)
    rs_e = (n_inc_eff * cos_in - n_ray_e * cos_e) / np.maximum(1e-30, n_inc_eff * cos_in + n_ray_e * cos_e)
    rp_e = (n_ray_e * cos_in - n_inc_eff * cos_e) / np.maximum(1e-30, n_ray_e * cos_in + n_inc_eff * cos_e)
    R_e = np.where(tir_e, 1.0, np.clip(0.5 * (rs_e ** 2 + rp_e ** 2), 0.0, 1.0))

    refl = k_in - 2.0 * dot_kn * normal
    return dict(
        reflected=refl,
        o=dict(s_ray=s_o, k_phase=k_o, q_vec=q_o, n_phase=n_phase_o, n_ray=n_ray_o, pol=e_o, tir=tir_o, R_power=R_o, T_power=1.0 - R_o),
        e=dict(s_ray=s_e, k_phase=k_e, q_vec=q_e, n_phase=n_phase_e, n_ray=n_ray_e, pol=e_e, tir=tir_e, R_power=R_e, T_power=1.0 - R_e),
    )


def refract_from_birefringent_to_isotropic(s_in, q_in, normal, n_out: float):
    """Refract rays exiting a birefringent medium (carrying exact phase wavevector q_in) into isotropic n_out."""
    s_in = np.asarray(s_in, dtype=np.float64)
    q_in = np.asarray(q_in, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    dot_sn = np.sum(s_in * normal, axis=-1, keepdims=True)
    m_hat = np.where(dot_sn >= 0.0, 1.0, -1.0) * normal

    q_m = np.sum(q_in * m_hat, axis=-1, keepdims=True)
    q_par = q_in - q_m * m_hat
    q_par2 = np.sum(q_par * q_par, axis=-1)
    disc = float(n_out) ** 2 - q_par2
    tir = disc <= 1e-14
    xi = np.sqrt(np.clip(disc, 1e-30, None))
    q_out = q_par + xi[:, None] * m_hat
    k_out = q_out / float(n_out)

    n_in_eff = np.linalg.norm(q_in, axis=-1)
    cos_in = np.clip(np.abs(dot_sn[:, 0]), 0.0, 1.0)
    cos_out = np.clip(np.sum(k_out * m_hat, axis=-1), 0.0, 1.0)
    rs = (n_in_eff * cos_in - n_out * cos_out) / np.maximum(1e-30, n_in_eff * cos_in + n_out * cos_out)
    rp = (n_out * cos_in - n_in_eff * cos_out) / np.maximum(1e-30, n_out * cos_in + n_in_eff * cos_out)
    R = np.where(tir, 1.0, np.clip(0.5 * (rs ** 2 + rp ** 2), 0.0, 1.0))
    return dict(k_out=k_out, q_out=q_out, tir=tir, R_power=R, T_power=1.0 - R)


def eval_grin_n_and_grad(r_local, n_base: float, grin_cfg: dict, ops=NP_OPS):
    """Evaluate spatially varying index n(u, v, z) and gradient (dn/du, dn/dv, dn/dz) in GRIN local frame."""
    u = r_local[:, 0]
    v = r_local[:, 1]
    z = r_local[:, 2]
    nr2 = float(grin_cfg.get('nr2', 0.0))
    nr4 = float(grin_cfg.get('nr4', 0.0))
    nx2 = float(grin_cfg.get('nx2', 0.0))
    ny2 = float(grin_cfg.get('ny2', 0.0))
    nz1 = float(grin_cfg.get('nz1', 0.0))
    nz2 = float(grin_cfg.get('nz2', 0.0))

    ax2 = nr2 + nx2
    ay2 = nr2 + ny2
    q = u * u + v * v
    n = float(n_base) + nz1 * z + nz2 * z * z + ax2 * (u * u) + ay2 * (v * v) + nr4 * (q * q)
    dn_du = (2.0 * ax2 + 4.0 * nr4 * q) * u
    dn_dv = (2.0 * ay2 + 4.0 * nr4 * q) * v
    dn_dz = u * 0.0 + nz1 + 2.0 * nz2 * z
    grad = ops.stack([dn_du, dn_dv, dn_dz])
    return n, grad


def propagate_grin_rk4(r0_grin, k0_grin, n_base: float, grin_cfg: dict, exit_residual_fn,
                       approx_length_mm: float, ops=NP_OPS):
    """Integrate Sharma canonical Hamiltonian ray ODE across a GRIN medium to a general curved exit surface.

    ODE in dtau = ds / n(r):
      dr / dtau = p,   dp / dtau = n(r) grad n(r),   dOPL / dtau = n(r)^2

    `exit_residual_fn(r_grin)` returns `(F_val, grad_F_grin, real_mask)` where `F_val == 0` on the exit face.
    """
    xp = ops.xp
    steps = max(4, int(grin_cfg.get('steps', 64)))
    n0, _ = eval_grin_n_and_grad(r0_grin, n_base, grin_cfg, ops=ops)
    p = k0_grin * n0[:, None]
    r = r0_grin
    opl = n0 * 0.0
    arc = n0 * 0.0

    # Estimate initial tau span from straight-line distance to exit vertex
    dtau = ops.array(np.full(len(r0_grin), max(1e-6, float(approx_length_mm)) / (float(n_base) * steps), dtype=np.float64))

    def rhs(r_cur, p_cur):
        nc, gc = eval_grin_n_and_grad(r_cur, n_base, grin_cfg, ops=ops)
        return p_cur, nc[:, None] * gc, nc * nc, nc

    for _ in range(steps):
        h = dtau
        h_col = h[:, None]
        dr1, dp1, do1, ds1 = rhs(r, p)
        dr2, dp2, do2, ds2 = rhs(r + 0.5 * h_col * dr1, p + 0.5 * h_col * dp1)
        dr3, dp3, do3, ds3 = rhs(r + 0.5 * h_col * dr2, p + 0.5 * h_col * dp2)
        dr4, dp4, do4, ds4 = rhs(r + h_col * dr3, p + h_col * dp3)
        r = r + (h_col / 6.0) * (dr1 + 2.0 * dr2 + 2.0 * dr3 + dr4)
        p = p + (h_col / 6.0) * (dp1 + 2.0 * dp2 + 2.0 * dp3 + dp4)
        opl = opl + (h / 6.0) * (do1 + 2.0 * do2 + 2.0 * do3 + do4)
        arc = arc + (h / 6.0) * (ds1 + 2.0 * ds2 + 2.0 * ds3 + ds4)

    # Exact curved-surface boundary landing via 6 Newton corrections in tau
    for _ in range(6):
        f_val, grad_f, _ = exit_residual_fn(r)
        nc, gc = eval_grin_n_and_grad(r, n_base, grin_cfg, ops=ops)
        denom = ops.sum(p * grad_f, axis=1)
        safe_den = xp.where(abs(denom) > 1e-12, denom, denom * 0.0 + 1.0)
        delta_tau = -f_val / safe_den
        delta_tau = ops.clip(delta_tau, -2.0 / max(0.1, float(n_base)), 2.0 / max(0.1, float(n_base)))
        dt_col = delta_tau[:, None]
        acc = nc[:, None] * gc
        r_mid = r + 0.5 * dt_col * p
        n_mid, _ = eval_grin_n_and_grad(r_mid, n_base, grin_cfg, ops=ops)
        r = r + dt_col * p + 0.5 * (dt_col * dt_col) * acc
        p = p + dt_col * acc
        opl = opl + delta_tau * (n_mid * n_mid)
        arc = arc + abs(delta_tau) * n_mid

    f_end, grad_f_end, real_end = exit_residual_fn(r)
    n_exit, _ = eval_grin_n_and_grad(r, n_base, grin_cfg, ops=ops)
    good = real_end & (abs(f_end) < 1e-7) & (n_exit > 0.05) & xp.isfinite(opl)
    k_exit = ops.unit(p)
    normal_exit_grin = ops.unit(grad_f_end)
    return dict(
        r_exit_grin=r,
        k_exit_grin=k_exit,
        n_exit=n_exit,
        opl_mm=opl,
        arc_mm=arc,
        normal_exit_grin=normal_exit_grin,
        valid=good,
    )


def eval_smm_coating(smm_spec: dict, cos_in, wavelength_nm: float = None):
    """Interpolate external Scattering-Matrix Method (SMM) complex amplitudes (r_s, r_p, t_s, t_p).

    `smm_spec`:
      - `angles_deg`: 1D monotonically increasing incidence angles in [0, 90]
      - optional `wavelengths_nm`: 1D monotonically increasing wavelengths
      - `r_s`, `r_p`, `t_s`, `t_p`: complex amplitude arrays formatted as `[re, im]` pairs
        with shape `(N_angles, 2)` or `(N_waves, N_angles, 2)`.
    """
    angles = np.asarray(smm_spec['angles_deg'], dtype=np.float64)
    inc_deg = np.rad2deg(np.arccos(np.clip(np.asarray(cos_in, dtype=np.float64), 0.0, 1.0)))

    def parse_complex(key):
        arr = np.asarray(smm_spec[key], dtype=np.float64)
        c_arr = arr[..., 0] + 1j * arr[..., 1]
        if c_arr.ndim == 2 and len(c_arr) == 1:
            c_1d = c_arr[0]
        elif c_arr.ndim == 2 and 'wavelengths_nm' in smm_spec and wavelength_nm is not None:
            waves = np.asarray(smm_spec['wavelengths_nm'], dtype=np.float64)
            w_clamped = float(np.clip(wavelength_nm, waves[0], waves[-1]))
            idx = int(np.searchsorted(waves, w_clamped, side='right')) - 1
            idx = max(0, min(len(waves) - 2, idx))
            t_w = 0.0 if waves[idx + 1] == waves[idx] else (w_clamped - waves[idx]) / (waves[idx + 1] - waves[idx])
            c_1d = (1.0 - t_w) * c_arr[idx] + t_w * c_arr[idx + 1]
        else:
            c_1d = c_arr.reshape(-1)
        flat_inc = inc_deg.ravel()
        re_i = np.interp(flat_inc, angles, c_1d.real)
        im_i = np.interp(flat_inc, angles, c_1d.imag)
        return (re_i + 1j * im_i).reshape(inc_deg.shape)

    return dict(
        r_s=parse_complex('r_s'),
        r_p=parse_complex('r_p'),
        t_s=parse_complex('t_s'),
        t_p=parse_complex('t_p'),
    )


def validate_coating_spec(spec: dict, label: str = 'coating') -> dict:
    """Validate and normalize a per-surface optical coating specification.

    Supported coating types:
      - `ideal_ar`: lossless R=0, T=1 anti-reflection boundary (skips Fresnel splitting)
      - `scalar`: explicit constant `reflectance` (and optional `transmittance`, `reflection_phase_rad`, `transmission_phase_rad`)
      - `multilayer`: exact 2x2 Abeles transfer-matrix stack (`layers`: list of `{n, k=0, thickness_nm}` ordered from air/outer side toward glass/substrate)
      - `smm`: angle/wavelength tabulated Scattering-Matrix Method complex `(r_s, r_p, t_s, t_p)`
    """
    if not isinstance(spec, dict):
        raise ValueError(f'{label} must be an object')
    out = dict(spec)
    ctype = str(out.get('type', '')).strip().lower()
    if not ctype:
        if 'angles_deg' in out and 'r_s' in out:
            ctype = 'smm'
        elif 'layers' in out:
            ctype = 'multilayer'
        elif 'reflectance' in out:
            ctype = 'scalar'
        else:
            raise ValueError(f'{label}: coating requires type in (ideal_ar, scalar, multilayer, smm)')
    out['type'] = ctype
    if ctype == 'ideal_ar':
        res = dict(type='ideal_ar')
        for lk in ('name', 'zmx_name', 'source_coating'):
            if out.get(lk) is not None:
                res[lk] = out[lk]
        return res
    if ctype == 'scalar':
        r = float(out.get('reflectance', 0.0))
        if not math.isfinite(r) or not (0.0 <= r <= 1.0):
            raise ValueError(f'{label}.reflectance must be in [0, 1]')
        t = float(out.get('transmittance', 1.0 - r))
        if not math.isfinite(t) or not (0.0 <= t <= 1.0) or r + t > 1.0 + 1e-12:
            raise ValueError(f'{label}: reflectance + transmittance must be <= 1')
        out['reflectance'] = r
        out['transmittance'] = max(0.0, min(1.0 - r, t))
        for key in ('reflection_phase_rad', 'transmission_phase_rad'):
            if out.get(key) is not None:
                out[key] = float(out[key])
                if not math.isfinite(out[key]):
                    raise ValueError(f'{label}.{key} must be finite')
        return out
    if ctype == 'multilayer':
        raw_layers = out.get('layers')
        if not isinstance(raw_layers, (list, tuple)) or len(raw_layers) == 0:
            raise ValueError(f'{label}.layers must be a non-empty list of layer dicts')
        norm_layers = []
        for idx, lay in enumerate(raw_layers):
            if not isinstance(lay, dict):
                raise ValueError(f'{label}.layers[{idx}] must be an object')
            n_val = float(lay.get('n', lay.get('index', 0.0)))
            k_val = float(lay.get('k', 0.0))
            d_nm = float(lay.get('thickness_nm', -1.0))
            if not math.isfinite(n_val) or n_val <= 0.0:
                raise ValueError(f'{label}.layers[{idx}].n must be > 0')
            if not math.isfinite(k_val) or k_val < 0.0:
                raise ValueError(f'{label}.layers[{idx}].k must be >= 0 (passive under exp(-i*w*t))')
            if not math.isfinite(d_nm) or d_nm < 0.0:
                raise ValueError(f'{label}.layers[{idx}].thickness_nm must be >= 0')
            norm_layers.append(dict(n=n_val, k=k_val, thickness_nm=d_nm))
        out['layers'] = norm_layers
        return out
    if ctype == 'smm':
        for req_k in ('angles_deg', 'r_s', 'r_p', 't_s', 't_p'):
            if req_k not in out:
                raise ValueError(f'{label} (smm) missing required key {req_k!r}')
        angles = np.asarray(out['angles_deg'], dtype=float)
        waves = np.asarray(out.get('wavelengths_nm', []), dtype=float)
        if angles.ndim != 1 or not angles.size or not np.all(np.isfinite(angles)) or np.any(np.diff(angles) <= 0) or angles[0] < 0 or angles[-1] > 90:
            raise ValueError(f'{label}.angles_deg must increase within [0, 90]')
        if 'wavelengths_nm' in out and (waves.ndim != 1 or not waves.size or not np.all(np.isfinite(waves)) or np.any(waves <= 0) or np.any(np.diff(waves) <= 0)):
            raise ValueError(f'{label}.wavelengths_nm must contain increasing positive wavelengths')
        for key in ('r_s', 'r_p', 't_s', 't_p'):
            values = np.asarray(out[key], dtype=float)
            if values.shape not in ((angles.size, 2), (waves.size, angles.size, 2)) or not values.size or not np.all(np.isfinite(values)):
                raise ValueError(f'{label}.{key} must contain a finite complex pair per angle and wavelength')
        if 'reverse' in out:
            if not isinstance(out['reverse'], dict) or 'reverse' in out['reverse']:
                raise ValueError(f'{label}.reverse must be one substrate-side SMM table')
            out['reverse'] = validate_coating_spec({**out['reverse'], 'type': 'smm'}, f'{label}.reverse')
        return out
    raise ValueError(f'{label}: unsupported coating type {ctype!r}')


def eval_tmm_coating(layers: list[dict], n_in, n_out, cos_in, wavelength_nm: float, *, reverse_layers: bool = False) -> dict:
    """Exact vectorized 2x2 Abeles Transfer-Matrix Method (TMM) under exp(-i*omega*t) convention.

    Computes complex reflection and flux-normalized transmission amplitudes `(r_s, r_p, t_s, t_p)`
    matching `coherent.dielectric` polarization basis (`p_in = k_in x s`, `p_ref = k_ref x s`,
    so `r_p = -r_TMM_p` and `|r|^2 + |t|^2 = 1` for lossless stacks at any angle of incidence,
    including evanescent TIR phase shifts).

    `layers` are specified from outer (ambient) side toward inner (substrate) side; pass
    `reverse_layers=True` when light exits the substrate back into ambient so the physical
    stack order is preserved symmetrically.
    """
    n0 = np.asarray(n_in, dtype=np.float64)
    ns = np.asarray(n_out, dtype=np.float64)
    c0 = np.clip(np.asarray(cos_in, dtype=np.float64), 0.0, 1.0)
    n0, ns, c0 = np.broadcast_arrays(n0, ns, c0)
    shape = c0.shape
    n0f = n0.ravel()
    nsf = ns.ravel()
    c0f = c0.ravel()
    n_rays = c0f.size

    sin_in = np.sqrt(np.maximum(0.0, 1.0 - c0f * c0f))
    snell_s = n0f * sin_in  # Real Snell invariant N_0 * sin(theta_0)

    def _cos_complex(N_med):
        c_sq = 1.0 - (snell_s / N_med) ** 2
        c_val = np.sqrt(c_sq.astype(np.complex128))
        # Choose passive decaying branch Im(N * cos) >= 0 (and Re(N * cos) >= 0) under exp(+i kz z - i w t)
        nc = N_med * c_val
        flip = (nc.imag < -1e-15) | ((np.abs(nc.imag) <= 1e-15) & (nc.real < 0.0))
        return np.where(flip, -c_val, c_val)

    cs = _cos_complex(nsf.astype(np.complex128))
    stack = list(reversed(layers)) if reverse_layers else list(layers)
    k0_nm = 2.0 * math.pi / float(wavelength_nm)

    # Initialize 2x2 transfer matrices for s and p polarizations: shape (n_rays,) per entry
    M00_s = np.ones(n_rays, dtype=np.complex128)
    M01_s = np.zeros(n_rays, dtype=np.complex128)
    M10_s = np.zeros(n_rays, dtype=np.complex128)
    M11_s = np.ones(n_rays, dtype=np.complex128)

    M00_p = np.ones(n_rays, dtype=np.complex128)
    M01_p = np.zeros(n_rays, dtype=np.complex128)
    M10_p = np.zeros(n_rays, dtype=np.complex128)
    M11_p = np.ones(n_rays, dtype=np.complex128)

    for lay in stack:
        Nj = complex(float(lay['n']), float(lay.get('k', 0.0)))
        dj = float(lay['thickness_nm'])
        cj = _cos_complex(Nj)
        delta = k0_nm * Nj * dj * cj
        cd = np.cos(delta)
        sd = np.sin(delta)

        eta_s = Nj * cj
        eta_p = Nj / np.where(np.abs(cj) > 1e-15, cj, 1e-15 + 0j)

        a01_s = -1j * sd / np.where(np.abs(eta_s) > 1e-15, eta_s, 1e-15 + 0j)
        a10_s = -1j * eta_s * sd
        n00 = M00_s * cd + M01_s * a10_s
        n01 = M00_s * a01_s + M01_s * cd
        n10 = M10_s * cd + M11_s * a10_s
        n11 = M10_s * a01_s + M11_s * cd
        M00_s, M01_s, M10_s, M11_s = n00, n01, n10, n11

        a01_p = -1j * sd / np.where(np.abs(eta_p) > 1e-15, eta_p, 1e-15 + 0j)
        a10_p = -1j * eta_p * sd
        n00 = M00_p * cd + M01_p * a10_p
        n01 = M00_p * a01_p + M01_p * cd
        n10 = M10_p * cd + M11_p * a10_p
        n11 = M10_p * a01_p + M11_p * cd
        M00_p, M01_p, M10_p, M11_p = n00, n01, n10, n11

    eta0_s = n0f * c0f
    etas_s = nsf * cs
    B_s = M00_s + M01_s * etas_s
    C_s = M10_s + M11_s * etas_s
    D_s = eta0_s * B_s + C_s
    safe_Ds = np.where(np.abs(D_s) > 1e-30, D_s, 1.0 + 0j)
    r_s = (eta0_s * B_s - C_s) / safe_Ds
    tE_s = (2.0 * eta0_s) / safe_Ds

    c0_safe = np.where(c0f > 1e-15, c0f, 1e-15)
    cs_safe = np.where(np.abs(cs) > 1e-15, cs, 1e-15 + 0j)
    eta0_p = n0f / c0_safe
    etas_p = nsf / cs_safe
    B_p = M00_p + M01_p * etas_p
    C_p = M10_p + M11_p * etas_p
    D_p = eta0_p * B_p + C_p
    safe_Dp = np.where(np.abs(D_p) > 1e-30, D_p, 1.0 + 0j)
    # Coherent.py uses p_ref = k_ref x s, which flips relative to p_in at normal incidence -> negate r_TMM_p!
    r_p = -((eta0_p * B_p - C_p) / safe_Dp)
    # Tangential E_x ratio is 2*eta0_p / D_p; convert to total E_p via cos(theta_0) / cos(theta_s)
    tE_p = (c0f / cs_safe) * (2.0 * eta0_p / safe_Dp)

    # Flux-impedance factor: sqrt(Re(n_out cos_out) / (n_in cos_in)); 0 on TIR (purely evanescent)
    num_flux = np.maximum(0.0, (nsf * cs).real)
    den_flux = np.maximum(1e-30, n0f * c0f)
    flux_fac = np.sqrt(num_flux / den_flux)
    is_tir = num_flux <= 1e-15
    t_s = np.where(is_tir, 0.0 + 0j, flux_fac * tE_s)
    t_p = np.where(is_tir, 0.0 + 0j, flux_fac * tE_p)

    return dict(
        r_s=r_s.reshape(shape),
        r_p=r_p.reshape(shape),
        t_s=t_s.reshape(shape),
        t_p=t_p.reshape(shape),
        tir=is_tir.reshape(shape),
    )


def eval_coating_response(coating_spec: dict, n_in, n_out, cos_in, wavelength_nm: float, *, reverse_layers: bool = False) -> dict:
    """Evaluate complex `(r_s, r_p, t_s, t_p)` for any supported per-face coating specification."""
    spec = validate_coating_spec(coating_spec)
    ctype = spec['type']
    c0 = np.clip(np.asarray(cos_in, dtype=np.float64), 0.0, 1.0)
    n0 = np.broadcast_to(np.asarray(n_in, dtype=np.float64), c0.shape)
    ns = np.broadcast_to(np.asarray(n_out, dtype=np.float64), c0.shape)
    sin2_t = (n0 / np.maximum(1e-30, ns)) ** 2 * np.maximum(0.0, 1.0 - c0 * c0)
    tir = sin2_t > 1.0 - 1e-14

    if ctype == 'ideal_ar':
        # Physical TIR still reflects with unit amplitude even on an AR-coated interface
        r_s = np.where(tir, 1.0 + 0j, 0.0 + 0j)
        r_p = np.where(tir, 1.0 + 0j, 0.0 + 0j)
        t_s = np.where(tir, 0.0 + 0j, 1.0 + 0j)
        t_p = np.where(tir, 0.0 + 0j, 1.0 + 0j)
        return dict(r_s=r_s, r_p=r_p, t_s=t_s, t_p=t_p, tir=tir, ideal_ar=True)

    if ctype == 'scalar':
        R = float(spec['reflectance'])
        T = float(spec['transmittance'])
        # Default physical dielectric phase: pi on external (n_in < n_out), 0 on internal (n_in > n_out)
        if spec.get('reflection_phase_rad') is not None:
            ph_r = np.full(c0.shape, float(spec['reflection_phase_rad']), dtype=np.float64)
        else:
            ph_r = np.where(n0 < ns, math.pi, 0.0)
        ph_t = float(spec.get('transmission_phase_rad', 0.0) or 0.0)
        cr = np.sqrt(R) * np.exp(1j * ph_r)
        ct = math.sqrt(T) * complex(math.cos(ph_t), math.sin(ph_t))
        r_s = np.where(tir, 1.0 + 0j, cr)
        r_p = np.where(tir, -1.0 + 0j, -cr)
        t_s = np.where(tir, 0.0 + 0j, np.full(c0.shape, ct, dtype=np.complex128))
        t_p = np.where(tir, 0.0 + 0j, np.full(c0.shape, ct, dtype=np.complex128))
        return dict(r_s=r_s, r_p=r_p, t_s=t_s, t_p=t_p, tir=tir, ideal_ar=False)

    if ctype == 'multilayer':
        res = eval_tmm_coating(spec['layers'], n0, ns, c0, wavelength_nm, reverse_layers=reverse_layers)
        res['ideal_ar'] = False
        return res

    if ctype == 'smm':
        table = spec.get('reverse', spec) if reverse_layers else spec
        res = eval_smm_coating(table, c0, wavelength_nm)
        res['tir'] = tir
        res['ideal_ar'] = False
        return res

    raise ValueError(f'Unsupported coating type: {ctype!r}')
