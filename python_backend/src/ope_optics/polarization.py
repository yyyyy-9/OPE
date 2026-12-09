"""Unified Stokes vector, polarization ellipse, DoP, and virtual analyzer post-processing.

Single source of truth for polarization observables across OPE:
- Phasor convention: exp(-i omega t), matching `coherent.py`.
- Local transverse basis: detector frame columns (u_hat, v_hat, n_hat), right-handed
  with u_hat x v_hat = n_hat.
- Stokes parameters (Born & Wolf / Goldstein optics convention under exp(-i omega t)):
    S0 = |Eu|^2 + |Ev|^2
    S1 = |Eu|^2 - |Ev|^2            (+1: u-linear, -1: v-linear)
    S2 =  2 Re(Eu * conj(Ev))       (+1: +45 deg linear, -1: -45 deg linear)
    S3 =  2 Im(Eu * conj(Ev))       (+1: right-handed circular, -1: left-handed circular)
- Virtual ideal linear analyzer at angle theta (from +u toward +v):
    I(theta) = 0.5 * (S0 + S1 cos(2 theta) + S2 sin(2 theta))
"""
from __future__ import annotations

import math
import numpy as np


POLARIZATION_CONVENTION = (
    'exp(-i*omega*t), detector local right-handed (u, v); '
    'S1=(|Eu|^2-|Ev|^2), S2=2*Re(Eu*conj(Ev)), S3=2*Im(Eu*conj(Ev)) (>0 is RCP)'
)


def stokes_and_longitudinal_from_field(
    field_xyz: np.ndarray,
    detector_frame: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute detector-local 4-component Stokes vector (..., 4) and longitudinal |En|^2 (...)."""
    E = np.asarray(field_xyz, dtype=np.complex128)
    if detector_frame is not None:
        frame = np.asarray(detector_frame, dtype=np.float64)
        E_loc = E @ frame
    else:
        E_loc = E
    eu = E_loc[..., 0]
    ev = E_loc[..., 1]
    en = E_loc[..., 2]
    au2 = eu.real * eu.real + eu.imag * eu.imag
    av2 = ev.real * ev.real + ev.imag * ev.imag
    an2 = en.real * en.real + en.imag * en.imag
    cross = eu * np.conj(ev)
    stokes = np.stack((au2 + av2, au2 - av2, 2.0 * cross.real, 2.0 * cross.imag), axis=-1)
    return stokes, an2


def stokes_from_field(
    field_xyz: np.ndarray,
    detector_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Compute detector-local 4-component Stokes vector [S0, S1, S2, S3] with shape (..., 4)."""
    stokes, _ = stokes_and_longitudinal_from_field(field_xyz, detector_frame=detector_frame)
    return stokes


def stokes_to_ellipse(stokes: np.ndarray) -> dict[str, np.ndarray]:
    """Extract normalized Stokes (s1, s2, s3), DoP, orientation psi_deg, and ellipticity chi_deg."""
    st = np.asarray(stokes, dtype=np.float64)
    s0 = st[..., 0]
    s1_raw = st[..., 1]
    s2_raw = st[..., 2]
    s3_raw = st[..., 3]
    active = s0 > 1e-30
    safe_s0 = np.where(active, s0, 1.0)
    s1 = np.where(active, np.clip(s1_raw / safe_s0, -1.0, 1.0), 0.0)
    s2 = np.where(active, np.clip(s2_raw / safe_s0, -1.0, 1.0), 0.0)
    s3 = np.where(active, np.clip(s3_raw / safe_s0, -1.0, 1.0), 0.0)
    pol_mag = np.sqrt(s1_raw * s1_raw + s2_raw * s2_raw + s3_raw * s3_raw)
    dop = np.where(active, np.clip(pol_mag / safe_s0, 0.0, 1.0), 0.0)
    psi_deg = np.where(active, 0.5 * np.rad2deg(np.arctan2(s2_raw, s1_raw)), 0.0)
    chi_deg = np.where(active, 0.5 * np.rad2deg(np.arcsin(np.clip(s3, -1.0, 1.0))), 0.0)
    ellipticity_ratio = np.tan(np.deg2rad(np.abs(chi_deg)))
    return dict(
        S0=s0,
        S1=s1_raw,
        S2=s2_raw,
        S3=s3_raw,
        s1=s1,
        s2=s2,
        s3=s3,
        dop=dop,
        psi_deg=psi_deg,
        chi_deg=chi_deg,
        ellipticity_ratio=ellipticity_ratio,
    )


def virtual_analyzer(stokes: np.ndarray, angle_deg: float) -> np.ndarray:
    """Ideal linear analyzer transmittance map I(theta) = 0.5 * (S0 + S1 cos 2t + S2 sin 2t)."""
    st = np.asarray(stokes, dtype=np.float64)
    theta2 = math.radians(2.0 * float(angle_deg))
    return np.maximum(0.0, 0.5 * (st[..., 0] + st[..., 1] * math.cos(theta2) + st[..., 2] * math.sin(theta2)))


def virtual_circular_analyzer(stokes: np.ndarray, handedness: str = 'rcp') -> np.ndarray:
    """Ideal circular analyzer transmittance map I = 0.5 * (S0 +/- S3)."""
    st = np.asarray(stokes, dtype=np.float64)
    sign = 1.0 if str(handedness).strip().lower() in ('rcp', 'right', '+') else -1.0
    return np.maximum(0.0, 0.5 * (st[..., 0] + sign * st[..., 3]))


def _visibility(vals: np.ndarray) -> float | None:
    if vals.size < 2:
        return None
    low = float(np.min(vals))
    high = float(np.max(vals))
    if high <= 1e-30:
        return None
    return float((high - low) / (high + low))


def summarize_stokes(
    stokes: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    interior_mask: np.ndarray | None = None,
    longitudinal_power: np.ndarray | None = None,
) -> dict:
    """Produce a compact JSON-serializable polarization & virtual-analyzer summary from Stokes maps."""
    st = np.asarray(stokes, dtype=np.float64)
    if st.shape[-1] != 4:
        raise ValueError('Stokes array must have trailing dimension 4')
    s0 = st[..., 0]
    base_mask = np.ones(s0.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    active = base_mask & (s0 > 1e-30)
    n_active = int(np.sum(active))
    if n_active == 0:
        return dict(
            convention=POLARIZATION_CONVENTION,
            illuminated_pixels=0,
            normalized_stokes=None,
            aperture_dop=None,
            linear_dop=None,
            circular_dop=None,
            mean_pixel_dop=None,
            orientation_deg=None,
            ellipticity_deg=None,
            psi_range_deg=None,
            chi_range_deg=None,
            stokes_spatial_std=None,
            analyzer_visibility=None,
            longitudinal_power_fraction=0.0,
        )

    tot = np.sum(st[active], axis=0)
    tot_s0 = float(tot[0])
    s1_ap = float(np.clip(tot[1] / tot_s0, -1.0, 1.0))
    s2_ap = float(np.clip(tot[2] / tot_s0, -1.0, 1.0))
    s3_ap = float(np.clip(tot[3] / tot_s0, -1.0, 1.0))
    ap_lin = float(min(1.0, math.hypot(s1_ap, s2_ap)))
    ap_circ = float(min(1.0, abs(s3_ap)))
    ap_dop = float(min(1.0, math.sqrt(s1_ap * s1_ap + s2_ap * s2_ap + s3_ap * s3_ap)))
    psi_ap = float(0.5 * math.degrees(math.atan2(s2_ap, s1_ap))) if ap_lin > 1e-9 else None
    chi_ap = float(0.5 * math.degrees(math.asin(max(-1.0, min(1.0, s3_ap)))))

    stat_mask = active
    if interior_mask is not None:
        cand = np.asarray(interior_mask, dtype=bool) & active
        if int(np.sum(cand)) >= 2:
            stat_mask = cand

    ell = stokes_to_ellipse(st[stat_mask])
    s0_stat = ell['S0']
    mean_pix_dop = float(np.sum(s0_stat * ell['dop']) / np.maximum(1e-30, np.sum(s0_stat)))
    lin_pix = np.hypot(ell['s1'], ell['s2']) > 1e-6
    psi_range = [float(np.min(ell['psi_deg'][lin_pix])), float(np.max(ell['psi_deg'][lin_pix]))] if np.any(lin_pix) else None
    chi_range = [float(np.min(ell['chi_deg'])), float(np.max(ell['chi_deg']))]
    stokes_std = [float(np.std(ell['s1'])), float(np.std(ell['s2'])), float(np.std(ell['s3']))]

    ana_vis = None
    if int(np.sum(stat_mask)) >= 2:
        st_sub = st[stat_mask]
        v_map = {f'{ang}deg': _visibility(virtual_analyzer(st_sub, ang)) for ang in (0, 45, 90, 135)}
        best_v = -1.0
        best_ang = 0.0
        for ang in range(0, 180, 15):
            v_cur = _visibility(virtual_analyzer(st_sub, ang))
            if v_cur is not None and v_cur > best_v:
                best_v = v_cur
                best_ang = float(ang)
        v_map['max'] = float(best_v) if best_v >= 0.0 else None
        v_map['best_angle_deg'] = best_ang if best_v >= 0.0 else None
        ana_vis = v_map

    lon_frac = 0.0
    if longitudinal_power is not None:
        lon_sum = float(np.sum(np.asarray(longitudinal_power, dtype=np.float64)[active]))
        lon_frac = lon_sum / max(1e-30, tot_s0 + lon_sum)

    return dict(
        convention=POLARIZATION_CONVENTION,
        illuminated_pixels=n_active,
        normalized_stokes=[s1_ap, s2_ap, s3_ap],
        aperture_dop=ap_dop,
        linear_dop=ap_lin,
        circular_dop=ap_circ,
        mean_pixel_dop=mean_pix_dop,
        orientation_deg=psi_ap,
        ellipticity_deg=chi_ap,
        psi_range_deg=psi_range,
        chi_range_deg=chi_range,
        stokes_spatial_std=stokes_std,
        analyzer_visibility=ana_vis,
        longitudinal_power_fraction=float(lon_frac),
    )


def summarize_hits_polarization(hits: list[dict], detector_frame: np.ndarray | None = None) -> dict:
    """Compute detector-local Stokes polarization summary from independent coherent ray hits.

    Branches sharing `(pixel, field_id, source_id)` sum coherently in complex vector field;
    independent launches and pixels accumulate incoherently in Stokes space.
    """
    launch_fields: dict[tuple, np.ndarray] = {}
    for hit in hits:
        state = hit.get('field')
        if state is None:
            continue
        px = tuple(hit['pixel'])
        key = (px, hit.get('field_id'), hit['source_id'])
        vec = np.asarray(state['re'], dtype=np.float64) + 1j * np.asarray(state['im'], dtype=np.float64)
        prev = launch_fields.get(key)
        launch_fields[key] = vec if prev is None else (prev + vec)
    if not launch_fields:
        return summarize_stokes(np.zeros((0, 4), dtype=np.float64))
    pixel_stokes: dict[tuple, np.ndarray] = {}
    pixel_lon: dict[tuple, float] = {}
    for (px, _, _), vec in launch_fields.items():
        st, lon = stokes_and_longitudinal_from_field(vec, detector_frame=detector_frame)
        prev_st = pixel_stokes.get(px)
        pixel_stokes[px] = st if prev_st is None else (prev_st + st)
        pixel_lon[px] = pixel_lon.get(px, 0.0) + float(lon)
    st_arr = np.asarray(list(pixel_stokes.values()), dtype=np.float64)
    lon_arr = np.asarray(list(pixel_lon.values()), dtype=np.float64)
    return summarize_stokes(st_arr, longitudinal_power=lon_arr)


def compute_beam_overlap(
    arm_fields: list[np.ndarray],
    arm_masks: list[np.ndarray] | None = None,
    *,
    u_mm: np.ndarray | None = None,
    v_mm: np.ndarray | None = None,
    cell_weights: float | np.ndarray = 1.0,
    labels: list[str] | None = None,
    detector_frame: np.ndarray | None = None,
    analyzer_angles_deg: list[float] | None = None,
) -> dict:
    """Compute per-arm powers/centroids/polarization, pairwise complex overlap Gram matrix Gamma_ij,
    mismatch decomposition (spatial x polarization x phase), and optional multi-angle virtual analyzer readouts.

    For complex vector fields E_i(u, v) (shape (ny, nx, 3)) with integration measure dA = cell_weights:
      P_i      = sum |E_i|^2 dA
      Gamma_ij = sum (E_i . conj(E_j)) dA
      gamma_ij = |Gamma_ij| / sqrt(P_i P_j) = eta_spatial * eta_pol * eta_phase
      V_ij     = 2 |Gamma_ij| / (P_i + P_j)
      P_total  = sum_i P_i + 2 sum_{i<j} Re(Gamma_ij)
    """
    n_arms = len(arm_fields)
    if n_arms == 0:
        return dict(arms=[], pairs=[], self_power_sum=0.0, interference_power=0.0, total_power=0.0, analyzers=None)
    arm_labels = [str(labels[i]) if labels and i < len(labels) else f'arm_{i}' for i in range(n_arms)]
    shape = np.asarray(arm_fields[0]).shape[:2]
    w_arr = np.broadcast_to(np.asarray(cell_weights, dtype=np.float64), shape)

    uu = vv = None
    if u_mm is not None and v_mm is not None:
        uu, vv = np.meshgrid(np.asarray(u_mm, dtype=np.float64), np.asarray(v_mm, dtype=np.float64))

    cleaned = []
    masks = []
    arm_powers = []
    arm_centroids = []
    arms_out = []
    e_total = np.zeros((*shape, 3), dtype=np.complex128)
    for i in range(n_arms):
        ei = np.asarray(arm_fields[i], dtype=np.complex128)
        mi = np.asarray(arm_masks[i], dtype=bool) if (arm_masks is not None and arm_masks[i] is not None) else (np.sum(np.abs(ei) ** 2, axis=-1) > 1e-30)
        ei_clean = np.where(mi[..., None], ei, 0.0 + 0.0j)
        cleaned.append(ei_clean)
        masks.append(mi)
        e_total += ei_clean

        pwr_map = np.sum(ei_clean.real ** 2 + ei_clean.imag ** 2, axis=-1) * w_arr
        p_i = float(np.sum(pwr_map))
        arm_powers.append(p_i)

        cent = None
        rms_r = None
        if uu is not None and p_i > 1e-30:
            cu = float(np.sum(pwr_map * uu) / p_i)
            cv = float(np.sum(pwr_map * vv) / p_i)
            cent = [cu, cv]
            rms_r = float(math.sqrt(max(0.0, float(np.sum(pwr_map * ((uu - cu) ** 2 + (vv - cv) ** 2)) / p_i))))
        arm_centroids.append(cent)

        st_i, lon_i = stokes_and_longitudinal_from_field(ei_clean, detector_frame=detector_frame)
        pol_i = summarize_stokes(st_i * w_arr[..., None], mask=mi, longitudinal_power=lon_i * w_arr)
        arms_out.append(dict(
            index=i,
            label=arm_labels[i],
            power=p_i,
            illuminated_pixels=int(np.sum(mi & (pwr_map > 1e-30))),
            centroid_uv_mm=cent,
            rms_radius_mm=rms_r,
            polarization=dict(
                normalized_stokes=pol_i['normalized_stokes'],
                aperture_dop=pol_i['aperture_dop'],
                orientation_deg=pol_i['orientation_deg'],
                ellipticity_deg=pol_i['ellipticity_deg'],
            ),
        ))

    pairs_out = []
    interference_power = 0.0
    for i in range(n_arms):
        ei = cleaned[i]
        norm_i = np.sqrt(np.sum(ei.real ** 2 + ei.imag ** 2, axis=-1))
        for j in range(i + 1, n_arms):
            ej = cleaned[j]
            norm_j = np.sqrt(np.sum(ej.real ** 2 + ej.imag ** 2, axis=-1))
            dot_ij = np.sum(ei * np.conj(ej), axis=-1)
            gamma_c = complex(np.sum(dot_ij * w_arr))
            abs_g = float(abs(gamma_c))
            interference_power += 2.0 * float(gamma_c.real)

            spatial_int = float(np.sum(norm_i * norm_j * w_arr))
            pol_int = float(np.sum(np.abs(dot_ij) * w_arr))
            denom_geo = math.sqrt(max(arm_powers[i] * arm_powers[j], 0.0))
            denom_sum = arm_powers[i] + arm_powers[j]

            coh_deg = (abs_g / denom_geo) if denom_geo > 1e-30 else 0.0
            vis = (2.0 * abs_g / denom_sum) if denom_sum > 1e-30 else 0.0
            eta_sp = (spatial_int / denom_geo) if denom_geo > 1e-30 else 0.0
            eta_pol = (pol_int / spatial_int) if spatial_int > 1e-30 else 0.0
            eta_ph = (abs_g / pol_int) if pol_int > 1e-30 else 0.0

            delta_uv = None
            delta_r = None
            if arm_centroids[i] is not None and arm_centroids[j] is not None:
                du_c = arm_centroids[j][0] - arm_centroids[i][0]
                dv_c = arm_centroids[j][1] - arm_centroids[i][1]
                delta_uv = [du_c, dv_c]
                delta_r = float(math.hypot(du_c, dv_c))

            pairs_out.append(dict(
                i=i,
                j=j,
                labels=[arm_labels[i], arm_labels[j]],
                gamma=[float(gamma_c.real), float(gamma_c.imag)],
                abs_gamma=abs_g,
                phase_rad=float(math.atan2(gamma_c.imag, gamma_c.real)) if abs_g > 1e-30 else 0.0,
                coherence_degree=float(min(1.0, coh_deg)),
                visibility=float(min(1.0, vis)),
                spatial_overlap=float(min(1.0, eta_sp)),
                polarization_overlap=float(min(1.0, eta_pol)),
                phase_coherence=float(min(1.0, eta_ph)),
                centroid_offset_uv_mm=delta_uv,
                centroid_offset_mm=delta_r,
            ))

    self_sum = float(sum(arm_powers))
    total_power = float(np.sum((e_total.real ** 2 + e_total.imag ** 2).sum(axis=-1) * w_arr))

    analyzers_out = None
    if analyzer_angles_deg is not None:
        frame = np.eye(3, dtype=np.float64) if detector_frame is None else np.asarray(detector_frame, dtype=np.float64)
        u_hat, v_hat = frame[:, 0], frame[:, 1]
        analyzers_out = []
        for ang in analyzer_angles_deg:
            rad = math.radians(float(ang))
            p_hat = math.cos(rad) * u_hat + math.sin(rad) * v_hat
            proj = [np.sum(ei * p_hat[None, None, :], axis=-1) for ei in cleaned]
            p_arms_a = [float(np.sum((u.real ** 2 + u.imag ** 2) * w_arr)) for u in proj]
            u_tot = sum(proj)
            p_tot_a = float(np.sum((u_tot.real ** 2 + u_tot.imag ** 2) * w_arr))
            pairs_a = []
            for i in range(n_arms):
                for j in range(i + 1, n_arms):
                    ga = complex(np.sum(proj[i] * np.conj(proj[j]) * w_arr))
                    abs_ga = float(abs(ga))
                    ds_a = p_arms_a[i] + p_arms_a[j]
                    pairs_a.append(dict(
                        i=i, j=j,
                        gamma=[float(ga.real), float(ga.imag)],
                        abs_gamma=abs_ga,
                        phase_rad=float(math.atan2(ga.imag, ga.real)) if abs_ga > 1e-30 else 0.0,
                        visibility=float(min(1.0, 2.0 * abs_ga / ds_a)) if ds_a > 1e-30 else 0.0,
                    ))
            analyzers_out.append(dict(
                angle_deg=float(ang),
                arm_powers=p_arms_a,
                self_power_sum=float(sum(p_arms_a)),
                total_power=p_tot_a,
                interference_power=float(p_tot_a - sum(p_arms_a)),
                pairs=pairs_a,
            ))

    return dict(
        arms=arms_out,
        pairs=pairs_out,
        self_power_sum=self_sum,
        interference_power=float(interference_power),
        total_power=total_power,
        analyzers=analyzers_out,
    )

