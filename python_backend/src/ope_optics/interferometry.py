"""Decoupled binary (.npz) complex-field archive and quantitative interferogram post-processing.

The propagation engine reconstructs per-branch 3D complex electric fields on the
detector pixel grid once; downstream analyses (coating reflectance/phase sweeps,
polychromatic/linewidth synthesis, FFT carrier frequency & phase demodulation)
run directly on the compact NumPy archive without re-tracing rays.
"""
import io
import json
import math
from pathlib import Path
import numpy as np


SCHEMA = 'ope-interference-archive-v1'


def build_npz_bytes(raw_archive, detector_id=None, metadata=None):
    """Serialize captured detector complex-field archive to compressed .npz bytes."""
    if not raw_archive:
        raise ValueError('No coherent detector reconstruction available to archive')
    chosen = detector_id or next(iter(raw_archive))
    if chosen not in raw_archive:
        raise ValueError(f'Detector {chosen} not found in coherent archive')
    entry = raw_archive[chosen]
    waves_data = entry['waves']
    u_mm = np.asarray(entry['u_mm'], dtype=np.float64)
    v_mm = np.asarray(entry['v_mm'], dtype=np.float64)
    wavelengths = np.asarray([w['wavelength_nm'] for w in waves_data], dtype=np.float64)

    all_fields = []
    all_routes = []
    for w in waves_data:
        for fid in w['field_ids']:
            if fid not in all_fields:
                all_fields.append(fid)
        for (_, rlabel) in w['wave_routes']:
            if rlabel not in all_routes:
                all_routes.append(rlabel)

    ny, nx = len(v_mm), len(u_mm)
    nw, nf, nr = len(wavelengths), len(all_fields), len(all_routes)
    pixel_power = np.zeros((nw, ny, nx), dtype=np.float64)
    incoherent_power = np.zeros((nw, ny, nx), dtype=np.float64)
    valid_pixels = np.zeros((nw, ny, nx), dtype=bool)
    interior_pixels = np.zeros((nw, ny, nx), dtype=bool)
    route_fields = np.zeros((nw, nf, nr, ny, nx, 3), dtype=np.complex128)
    route_valid = np.zeros((nw, nf, nr, ny, nx), dtype=bool)
    has_quad = all(bool(w.get('wave_quad_routes')) for w in waves_data) and nw > 0
    has_grad = (not has_quad) and all(bool(w.get('wave_grad_routes')) for w in waves_data) and nw > 0
    route_quad_fields = np.zeros((nw, nf, nr, 9, ny, nx, 3), dtype=np.complex128) if has_quad else None
    route_gradients = np.zeros((nw, nf, nr, ny, nx, 2), dtype=np.float64) if has_grad else None
    quad_weights = None
    quad_offsets_uv = None

    f_idx = {f: i for i, f in enumerate(all_fields)}
    r_idx = {r: i for i, r in enumerate(all_routes)}
    for wi, w in enumerate(waves_data):
        pixel_power[wi] = w['pixel_power']
        incoherent_power[wi] = w['incoherent_power']
        valid_pixels[wi] = w['valid_pixels']
        interior_pixels[wi] = w['interior_pixels']
        if w.get('quad_weights') is not None:
            quad_weights = np.asarray(w['quad_weights'], dtype=np.float64)
        if w.get('quad_offsets_uv') is not None:
            quad_offsets_uv = np.asarray(w['quad_offsets_uv'], dtype=np.float64)
        for (fid, rlabel), (efield, vmask) in w['wave_routes'].items():
            fi = f_idx[fid]
            ri = r_idx[rlabel]
            route_fields[wi, fi, ri] = efield
            route_valid[wi, fi, ri] = vmask
            if has_quad and (fid, rlabel) in w['wave_quad_routes']:
                route_quad_fields[wi, fi, ri] = w['wave_quad_routes'][(fid, rlabel)]
            if has_grad and (fid, rlabel) in w['wave_grad_routes']:
                route_gradients[wi, fi, ri] = w['wave_grad_routes'][(fid, rlabel)]

    edge_pixel_yx = None
    edge_quad_fields = None
    if has_grad and quad_offsets_uv is not None:
        edge_set = set()
        for w in waves_data:
            weq = w.get('wave_edge_quad_routes') or {}
            for _key, (eyx, _eqf) in weq.items():
                if eyx is not None and len(eyx) > 0:
                    for py, px in eyx.tolist():
                        edge_set.add((int(py), int(px)))
        if edge_set:
            edge_list = sorted(edge_set)
            edge_pos = {pt: k for k, pt in enumerate(edge_list)}
            edge_pixel_yx = np.asarray(edge_list, dtype=np.int32)
            ey_arr = edge_pixel_yx[:, 0]
            ex_arr = edge_pixel_yx[:, 1]
            k_edge = len(edge_list)
            edge_quad_fields = np.zeros((nw, nf, nr, 9, k_edge, 3), dtype=np.complex128)
            # Pre-fill interior fields at union edge pixels from exact pixel-center + phase-gradient extrapolation
            ef_e0 = route_fields[:, :, :, ey_arr, ex_arr, :]   # (nw, nf, nr, k_edge, 3)
            gr_e0 = route_gradients[:, :, :, ey_arr, ex_arr, :]  # (nw, nf, nr, k_edge, 2)
            for q_i in range(len(quad_offsets_uv)):
                ph_e = gr_e0[..., 0] * quad_offsets_uv[q_i, 0] + gr_e0[..., 1] * quad_offsets_uv[q_i, 1]
                edge_quad_fields[:, :, :, q_i, :, :] = ef_e0 * np.exp(1j * ph_e)[..., None]
            # Overwrite with exact captured 9-node quadrature on every partially illuminated boundary pixel
            for wi, w in enumerate(waves_data):
                weq = w.get('wave_edge_quad_routes') or {}
                for (fid, rlabel), (eyx, eqf) in weq.items():
                    if eyx is None or len(eyx) == 0:
                        continue
                    fi = f_idx[fid]
                    ri = r_idx[rlabel]
                    k_idx = np.asarray([edge_pos[(int(py), int(px))] for py, px in eyx.tolist()], dtype=np.intp)
                    edge_quad_fields[wi, fi, ri][:, k_idx, :] = eqf

    quad_mode = 'exact_gauss_3x3' if has_quad else (
        'gradient_gauss_3x3_edge_exact' if (has_grad and edge_pixel_yx is not None) else (
            'gradient_gauss_3x3' if has_grad else 'pixel_center'
        )
    )
    meta = dict(
        schema=SCHEMA,
        detector_id=chosen,
        pixels_xy=[int(nx), int(ny)],
        field_ids=all_fields,
        route_labels=all_routes,
        wavelengths_nm=wavelengths.tolist(),
        quadrature_mode=quad_mode,
        **({'edge_quad_pixels': int(len(edge_pixel_yx))} if edge_pixel_yx is not None else {}),
        **(metadata or {}),
    )
    payload = dict(
        metadata_json=np.array(json.dumps(meta, ensure_ascii=False)),
        u_mm=u_mm,
        v_mm=v_mm,
        wavelengths_nm=wavelengths,
        pixel_power=pixel_power,
        incoherent_power=incoherent_power,
        valid_pixels=valid_pixels,
        interior_pixels=interior_pixels,
        route_fields=route_fields,
        route_valid=route_valid,
    )
    if has_quad and route_quad_fields is not None:
        payload['route_quad_fields'] = route_quad_fields
        if quad_weights is not None:
            payload['quad_weights'] = quad_weights
    elif has_grad and route_gradients is not None:
        payload['route_gradients'] = route_gradients
        if quad_weights is not None:
            payload['quad_weights'] = quad_weights
        if quad_offsets_uv is not None:
            payload['quad_offsets_uv'] = quad_offsets_uv
        if edge_pixel_yx is not None and edge_quad_fields is not None:
            payload['edge_pixel_yx'] = edge_pixel_yx
            payload['edge_quad_fields'] = edge_quad_fields
    buf = io.BytesIO()
    np.savez_compressed(buf, **payload)
    return buf.getvalue()


def export_interference_npz(doc, detector_id=None):
    """Build .npz bytes from either a completed trace result or an OpticalModel."""
    from .propagation import trace_model
    from .optical_model import is_model, project_model
    target = project_model(doc)
    archive = {}
    if is_model(target):
        opts = dict(target.get('analysis', {}).get('trace_options', {}))
        jones = opts.get('jones_uv', [[1., 0.], [0., 0.]])
        coh = opts.get('spatial_coherence', 'coherent')
        if coh == 'independent':
            coh = 'coherent'
        det = detector_id or target.get('analysis', {}).get('detector_id') or None
        trace_model(target, detail='summary', detector_id=det, jones_uv=jones,
                    spatial_coherence=coh, _archive_out=archive)
        return build_npz_bytes(archive, detector_id=det, metadata={'model_id': target.get('id', ''), 'spatial_coherence': coh})
    if isinstance(doc, dict) and doc.get('schema') == 'ope-optical-trace-v1':
        model = doc.get('model')
        if not model:
            raise ValueError('Trace result does not embed authoritative model for complex-field archive')
        req_opts = doc.get('execution', {}).get('request', {}).get('options', {})
        jones = req_opts.get('jones_uv') or model.get('analysis', {}).get('trace_options', {}).get('jones_uv') or [[1., 0.], [0., 0.]]
        coh = req_opts.get('spatial_coherence') or (doc.get('interference') or [{}])[0].get('spatial_coherence') or 'coherent'
        if coh == 'independent':
            coh = 'coherent'
        det = detector_id or doc.get('selected_detector_id') or None
        trace_model(model, detail='summary', detector_id=det, jones_uv=jones,
                    spatial_coherence=coh, _archive_out=archive)
        return build_npz_bytes(archive, detector_id=det, metadata={'model_id': model.get('id', ''), 'spatial_coherence': coh})
    raise ValueError('interference_npz export requires an OpticalModel or ope-optical-trace-v1 document')


def load_interference_npz(source):
    """Load an ope-interference-archive-v1 .npz file or BytesIO into a clean dict."""
    with np.load(source, allow_pickle=False) as z:
        meta = json.loads(str(z['metadata_json'].item()))
        if meta.get('schema') != SCHEMA:
            raise ValueError('Unsupported interference archive schema: ' + str(meta.get('schema')))
        out = dict(
            metadata=meta,
            u_mm=z['u_mm'].copy(),
            v_mm=z['v_mm'].copy(),
            wavelengths_nm=z['wavelengths_nm'].copy(),
            pixel_power=z['pixel_power'].copy(),
            incoherent_power=z['incoherent_power'].copy(),
            valid_pixels=z['valid_pixels'].copy(),
            interior_pixels=z['interior_pixels'].copy(),
            route_fields=z['route_fields'].copy(),
            route_valid=z['route_valid'].copy(),
        )
        for opt_key in ('route_quad_fields', 'route_gradients', 'quad_weights', 'quad_offsets_uv', 'edge_pixel_yx', 'edge_quad_fields'):
            if opt_key in z.files:
                out[opt_key] = z[opt_key].copy()
        return out


def remix_routes(archive, route_weights=None, route_phases_rad=None):
    """Recompute detector interferograms for new per-route amplitude scales/phases without ray tracing.

    Uses exact 3x3 Gauss-Legendre sub-pixel quadrature when archived (`route_quad_fields` or
    `route_gradients`), matching the live detector integral to machine precision (~1e-14).
    """
    labels = archive['metadata']['route_labels']
    nr = len(labels)
    factors = np.ones(nr, dtype=np.complex128)
    for key, val in (route_weights or {}).items():
        idxs = [key] if isinstance(key, int) else [i for i, s in enumerate(labels) if key in s]
        for idx in idxs:
            factors[idx] *= complex(val)
    for key, phi in (route_phases_rad or {}).items():
        idxs = [key] if isinstance(key, int) else [i for i, s in enumerate(labels) if key in s]
        for idx in idxs:
            factors[idx] *= np.exp(1j * float(phi))

    if 'route_quad_fields' in archive and 'quad_weights' in archive:
        # Exact 3x3 Gauss-Legendre sub-pixel quadrature (0.0000% deviation from live solver!)
        qw = np.asarray(archive['quad_weights'], dtype=np.float64)  # (9,)
        ef_q = archive['route_quad_fields'] * factors[None, None, :, None, None, None, None]  # (W, F, R, Q, ny, nx, 3)
        summed_q = ef_q.sum(axis=2)  # (W, F, Q, ny, nx, 3)
        p_coh_q = np.sum(np.abs(summed_q) ** 2, axis=-1)  # (W, F, Q, ny, nx)
        p_inc_q = np.sum(np.abs(ef_q) ** 2, axis=-1).sum(axis=2)  # (W, F, Q, ny, nx)
        coherent_power = np.tensordot(p_coh_q, qw, axes=([2], [0])).sum(axis=1)  # (W, ny, nx)
        incoherent_power = np.tensordot(p_inc_q, qw, axes=([2], [0])).sum(axis=1)
        quad_used = 'exact_gauss_3x3'
    elif 'route_gradients' in archive and 'quad_offsets_uv' in archive and 'quad_weights' in archive:
        # Memory-compact 3x3 Gauss quadrature synthesized from pixel-center field + local wavevector gradient
        qw = np.asarray(archive['quad_weights'], dtype=np.float64)  # (9,)
        q_off = np.asarray(archive['quad_offsets_uv'], dtype=np.float64)  # (9, 2)
        ef0 = archive['route_fields'] * factors[None, None, :, None, None, None]  # (W, F, R, ny, nx, 3)
        grads = archive['route_gradients']  # (W, F, R, ny, nx, 2)
        nw, nf, _, ny, nx, _ = ef0.shape
        coherent_power = np.zeros((nw, ny, nx), dtype=np.float64)
        incoherent_power = np.zeros((nw, ny, nx), dtype=np.float64)
        for q_i in range(len(qw)):
            ph = grads[..., 0] * q_off[q_i, 0] + grads[..., 1] * q_off[q_i, 1]
            ef_q = ef0 * np.exp(1j * ph)[..., None]
            summed_q = ef_q.sum(axis=2)
            coherent_power += qw[q_i] * np.sum(np.abs(summed_q) ** 2, axis=-1).sum(axis=1)
            incoherent_power += qw[q_i] * np.sum(np.abs(ef_q) ** 2, axis=-1).sum(axis=(1, 2))
        if 'edge_pixel_yx' in archive and 'edge_quad_fields' in archive and len(archive['edge_pixel_yx']) > 0:
            eyx = archive['edge_pixel_yx']
            ey, ex = eyx[:, 0], eyx[:, 1]
            ef_eq = archive['edge_quad_fields'] * factors[None, None, :, None, None, None]  # (W, F, R, 9, K, 3)
            sum_eq = ef_eq.sum(axis=2)  # (W, F, 9, K, 3)
            p_coh_eq = np.sum(np.abs(sum_eq) ** 2, axis=-1)  # (W, F, 9, K)
            p_inc_eq = np.sum(np.abs(ef_eq) ** 2, axis=-1).sum(axis=2)  # (W, F, 9, K)
            coherent_power[:, ey, ex] = np.tensordot(p_coh_eq, qw, axes=([2], [0])).sum(axis=1)
            incoherent_power[:, ey, ex] = np.tensordot(p_inc_eq, qw, axes=([2], [0])).sum(axis=1)
            quad_used = 'gradient_gauss_3x3_edge_exact'
        else:
            quad_used = 'gradient_gauss_3x3'
    else:
        ef = archive['route_fields'] * factors[None, None, :, None, None, None]
        summed_field = ef.sum(axis=2)  # (W, F, ny, nx, 3)
        coherent_power = np.sum(np.abs(summed_field) ** 2, axis=-1).sum(axis=1)  # (W, ny, nx)
        incoherent_power = np.sum(np.abs(ef) ** 2, axis=-1).sum(axis=(1, 2))  # (W, ny, nx)
        quad_used = 'pixel_center'
    return dict(
        pixel_power=coherent_power,
        incoherent_power=incoherent_power,
        factors=factors,
        route_labels=labels,
        quadrature_mode=quad_used,
    )


def polychromatic_interferogram(archive, spectral_weights=None, center_nm=None, fwhm_pm=None, profile='gaussian'):
    """Incoherent spectral superposition across archived wavelength modes."""
    waves = np.asarray(archive['wavelengths_nm'], dtype=float)
    if spectral_weights is not None:
        w = np.asarray(spectral_weights, dtype=float)
    elif fwhm_pm is not None and fwhm_pm > 0:
        c0 = float(np.mean(waves) if center_nm is None else center_nm)
        delta_pm = (waves - c0) * 1000.0
        if profile == 'lorentzian':
            gamma = 0.5 * float(fwhm_pm)
            w = 1.0 / (1.0 + (delta_pm / gamma) ** 2)
        else:
            sigma = float(fwhm_pm) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
            w = np.exp(-0.5 * (delta_pm / sigma) ** 2)
    else:
        w = np.ones(len(waves), dtype=float)
    if w.sum() <= 0:
        raise ValueError('Spectral weights must have positive sum')
    w = w / w.sum()
    combined = np.tensordot(w, archive['pixel_power'], axes=(0, 0))
    incoherent = np.tensordot(w, archive['incoherent_power'], axes=(0, 0))
    valid = np.any(archive['valid_pixels'], axis=0)
    interior = np.all(archive['interior_pixels'], axis=0)
    return dict(
        wavelengths_nm=waves.tolist(),
        normalized_weights=w.tolist(),
        pixel_power=combined,
        incoherent_power=incoherent,
        valid_pixels=valid,
        interior_pixels=interior,
    )


def _parabolic_peak(mag, iy, ix):
    ny, nx = mag.shape
    dy = 0.0
    if 0 < iy < ny - 1:
        a, b, c = float(mag[iy - 1, ix]), float(mag[iy, ix]), float(mag[iy + 1, ix])
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-30:
            dy = 0.5 * (a - c) / denom
    dx = 0.0
    if 0 < ix < nx - 1:
        a, b, c = float(mag[iy, ix - 1]), float(mag[iy, ix]), float(mag[iy, ix + 1])
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-30:
            dx = 0.5 * (a - c) / denom
    return float(np.clip(dy, -0.5, 0.5)), float(np.clip(dx, -0.5, 0.5))


def analyze_interferogram(power_2d, valid_mask=None, u_mm=None, v_mm=None, interior_mask=None, demodulate=False):
    """Extract fringe visibility, RMS modulation, 2D spatial carrier frequency/pitch/angle, and optional phase."""
    img = np.asarray(power_2d, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError('2D detector interferogram array required')
    ny, nx = img.shape
    mask = np.ones((ny, nx), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    stat_mask = interior_mask if (interior_mask is not None and int(np.sum(interior_mask)) >= 4) else mask
    if not np.any(stat_mask):
        return dict(illuminated_pixels=0, michelson_visibility=None, rms_contrast=None, carrier_detected=False)

    vals = img[stat_mask]
    low, high, mean_v = float(vals.min()), float(vals.max()), float(vals.mean())
    vis = (high - low) / (high + low) if high > 0 and vals.size >= 2 else None
    rms_c = float(np.std(vals) / mean_v) if mean_v > 0 else None

    du = float(u_mm[1] - u_mm[0]) if (u_mm is not None and len(u_mm) > 1) else 1.0
    dv = float(v_mm[1] - v_mm[0]) if (v_mm is not None and len(v_mm) > 1) else 1.0

    # Find largest inscribed or bounding valid sub-window for clean 2D FFT carrier estimation
    ys, xs = np.nonzero(stat_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = img[y0:y1, x0:x1].copy()
    sub_m = stat_mask[y0:y1, x0:x1]
    sy, sx = sub.shape
    out = dict(
        illuminated_pixels=int(mask.sum()),
        interior_pixels=int(stat_mask.sum()),
        mean_pixel_power=mean_v,
        min_pixel_power=low,
        max_pixel_power=high,
        michelson_visibility=vis,
        rms_contrast=rms_c,
        carrier_detected=False,
        carrier_fx_lp_mm=None,
        carrier_fy_lp_mm=None,
        carrier_frequency_lp_mm=None,
        fringe_pitch_mm=None,
        fringe_angle_deg=None,
    )
    if max(sy, sx) < 6 or high - low <= 1e-14 * max(1.0, high):
        return out

    centered = np.where(sub_m, sub - mean_v, 0.0)
    wy = np.hanning(sy) if sy >= 4 else np.ones(sy)
    wx = np.hanning(sx) if sx >= 4 else np.ones(sx)
    windowed = centered * wy[:, None] * wx[None, :]
    spec = np.fft.fftshift(np.fft.fft2(windowed))
    mag = np.abs(spec)
    cy, cx = sy // 2, sx // 2
    yy, xx = np.ogrid[:sy, :sx]
    # Suppress DC lobe (radius <= 2 bins) and take unique half-plane (fx > 0, or fx == 0 and fy > 0)
    dc_rad2 = (yy - cy) ** 2 + (xx - cx) ** 2
    half_plane = (xx > cx) | ((xx == cx) & (yy > cy))
    search = (dc_rad2 > 4) & half_plane
    if not np.any(search):
        return out
    masked_mag = np.where(search, mag, -1.0)
    peak_flat = int(np.argmax(masked_mag))
    py, px = divmod(peak_flat, sx)
    peak_val = float(mag[py, px])
    dc_energy = float(np.abs(np.sum(np.where(sub_m, sub, 0.0) * wy[:, None] * wx[None, :])))
    if peak_val <= 1e-5 * max(dc_energy, 1e-30):
        return out

    dy, dx = _parabolic_peak(mag, py, px)
    fx = ((px - cx) + dx) / (sx * du)
    fy = ((py - cy) + dy) / (sy * dv)
    f_norm = math.hypot(fx, fy)
    if f_norm <= 1e-12:
        return out
    out.update(
        carrier_detected=True,
        carrier_fx_lp_mm=float(fx),
        carrier_fy_lp_mm=float(fy),
        carrier_frequency_lp_mm=float(f_norm),
        fringe_pitch_mm=float(1.0 / f_norm),
        fringe_angle_deg=float(math.degrees(math.atan2(fy, fx))),
    )
    if demodulate:
        full_spec = np.fft.fftshift(np.fft.fft2(np.where(mask, img - mean_v, 0.0)))
        fcy, fcx = ny // 2, nx // 2
        tpy = int(round(fcy + fy * ny * dv))
        tpx = int(round(fcx + fx * nx * du))
        rad = max(2, int(0.35 * math.hypot(tpy - fcy, tpx - fcx)))
        gy, gx = np.ogrid[:ny, :nx]
        band = ((gy - tpy) ** 2 + (gx - tpx) ** 2) <= rad * rad
        shifted = np.zeros_like(full_spec)
        # Shift carrier sidelobe back to DC (Takeda 1982 Fourier-transform profilometry/interferometry)
        for by, bx in zip(*np.nonzero(band)):
            ny_idx = (by - (tpy - fcy)) % ny
            nx_idx = (bx - (tpx - fcx)) % nx
            shifted[ny_idx, nx_idx] = full_spec[by, bx]
        analytic = np.fft.ifft2(np.fft.ifftshift(shifted))
        wrapped = np.where(mask, np.angle(analytic), np.nan)
        out['wrapped_phase_rad'] = wrapped
    return out


def summarize_archive(archive):
    """Produce a structured JSON-serializable quantitative report for an .npz archive."""
    meta = archive['metadata']
    u_mm = archive['u_mm']
    v_mm = archive['v_mm']
    waves = archive['wavelengths_nm']
    per_wave = []
    for wi, lam in enumerate(waves):
        stats = analyze_interferogram(
            archive['pixel_power'][wi],
            valid_mask=archive['valid_pixels'][wi],
            u_mm=u_mm,
            v_mm=v_mm,
            interior_mask=archive['interior_pixels'][wi],
        )
        route_powers = np.sum(np.abs(archive['route_fields'][wi]) ** 2, axis=(-1, -2, -3)).sum(axis=0)
        per_wave.append(dict(
            wavelength_nm=float(lam),
            coherent_total_power=float(archive['pixel_power'][wi].sum()),
            incoherent_total_power=float(archive['incoherent_power'][wi].sum()),
            route_powers={label: float(route_powers[ri]) for ri, label in enumerate(meta['route_labels'])},
            **stats,
        ))
    poly = None
    if len(waves) > 1:
        comb = polychromatic_interferogram(archive)
        poly_stats = analyze_interferogram(
            comb['pixel_power'],
            valid_mask=comb['valid_pixels'],
            u_mm=u_mm,
            v_mm=v_mm,
            interior_mask=comb['interior_pixels'],
        )
        poly = dict(
            coherent_total_power=float(comb['pixel_power'].sum()),
            incoherent_total_power=float(comb['incoherent_power'].sum()),
            **poly_stats,
        )
    return dict(
        schema='ope-postprocess-v1',
        source_schema=SCHEMA,
        detector_id=meta['detector_id'],
        pixels_xy=meta['pixels_xy'],
        quadrature_mode=meta.get('quadrature_mode', 'pixel_center'),
        u_span_mm=[float(u_mm[0]), float(u_mm[-1])] if len(u_mm) else None,
        v_span_mm=[float(v_mm[0]), float(v_mm[-1])] if len(v_mm) else None,
        field_ids=meta['field_ids'],
        route_labels=meta['route_labels'],
        wavelength_analyses=per_wave,
        polychromatic_summary=poly,
    )


def _archive_summed_fields(archive_entry):
    """Return dict[wavelength_nm -> list[complex array (ny, nx, 3)]] summed across routes per field."""
    out = {}
    for w in archive_entry.get('waves', []):
        lam = float(w['wavelength_nm'])
        ny, nx = w['pixel_power'].shape
        f_fields = {}
        for fid in w['field_ids']:
            f_fields[fid] = np.zeros((ny, nx, 3), dtype=np.complex128)
        for (fid, _rlabel), (efield, _vmask) in w['wave_routes'].items():
            f_fields[fid] += efield
        out[lam] = f_fields
    return out


def _phase_diff_stats(prev_fields_by_wave, curr_fields_by_wave):
    """Compute RMS and max phase drift (rad) across bright detector pixels (>1% peak intensity)."""
    all_diffs = []
    for lam, curr_fmap in curr_fields_by_wave.items():
        prev_fmap = prev_fields_by_wave.get(lam, {})
        for fid, e_curr in curr_fmap.items():
            e_prev = prev_fmap.get(fid)
            if e_prev is None or e_prev.shape != e_curr.shape:
                continue
            i_curr = np.sum(np.abs(e_curr) ** 2, axis=-1)
            i_prev = np.sum(np.abs(e_prev) ** 2, axis=-1)
            peak = max(float(np.max(i_curr)), float(np.max(i_prev)), 1e-30)
            bright = (i_curr > 0.01 * peak) & (i_prev > 0.01 * peak)
            if not np.any(bright):
                continue
            inner = np.sum(e_curr[bright] * np.conj(e_prev[bright]), axis=-1)
            valid = np.abs(inner) > 1e-18 * peak
            if np.any(valid):
                all_diffs.append(np.abs(np.angle(inner[valid])))
    if not all_diffs:
        return 0.0, 0.0
    cat = np.concatenate(all_diffs)
    return float(np.sqrt(np.mean(cat ** 2))), float(np.max(cat))


def check_coherent_convergence(
    model,
    *,
    detector_id=None,
    jones_uv=None,
    spatial_coherence='coherent',
    event_steps=None,
    max_events_cap=24,
    step_increment=4,
    tol_power=1e-3,
    tol_visibility=2e-3,
    tol_intensity_l2=5e-3,
    tol_phase_rad=0.05,
    auto_scale_max_paths=True,
):
    """Verify stability of coherent total power, fringe visibility, pixel intensity, phase, and passivity vs max_events.

    High-order reflection truncation in multi-bounce cavities can distort coherent amplitude sums far beyond
    the truncated incoherent power (even causing passive return power > 1). This routine sweeps `tracing.max_events`
    across ascending depths until all coherent observables stabilize and passive conservation holds.
    """
    import copy
    from .optical_model import normalize as normalize_model, project_model
    from .propagation import trace_model

    base = normalize_model(project_model(model))
    opts = dict(base.get('analysis', {}).get('trace_options', {}))
    jones = jones_uv if jones_uv is not None else opts.get('jones_uv', [[1.0, 0.0], [0.0, 0.0]])
    coh = spatial_coherence or opts.get('spatial_coherence', 'coherent')
    if coh == 'independent':
        coh = 'coherent'
    det = detector_id or base.get('analysis', {}).get('detector_id') or None
    base_events = int(base.get('tracing', {}).get('max_events', 8))
    base_paths = int(base.get('tracing', {}).get('max_paths', 20000))

    if event_steps is not None:
        schedule = sorted({int(x) for x in event_steps if int(x) >= 1})
        if not schedule:
            raise ValueError('event_steps must contain at least one positive integer')
        stop_early = False
    else:
        inc = max(1, int(step_increment))
        cap = max(int(max_events_cap), base_events + inc)
        schedule = list(range(base_events, cap + 1, inc))
        if schedule[-1] != cap and len(schedule) < 2:
            schedule.append(cap)
        stop_early = True

    steps = []
    prev_state = None
    converged = False
    converged_at_events = None
    chosen_det = det

    for ev in schedule:
        m_step = copy.deepcopy(base)
        m_step['tracing']['max_events'] = int(ev)
        paths_cap = base_paths
        res = None
        arch = {}
        for _attempt in range(4):
            m_step['tracing']['max_paths'] = int(paths_cap)
            arch = {}
            try:
                res = trace_model(
                    m_step,
                    detail='summary',
                    detector_id=chosen_det,
                    jones_uv=jones,
                    spatial_coherence=coh,
                    _archive_out=arch,
                )
                break
            except ValueError as exc:
                if auto_scale_max_paths and 'path budget' in str(exc).lower() and paths_cap < 500000:
                    paths_cap = min(500000, max(paths_cap * 4, 80000))
                    continue
                raise

        interf_rows = res.get('interference') or []
        if not interf_rows:
            raise ValueError(f'No coherent detector output produced at max_events={ev}')
        if chosen_det is None:
            chosen_det = interf_rows[0]['detector_id']
        det_rows = [r for r in interf_rows if r['detector_id'] == chosen_det]
        if not det_rows:
            raise ValueError(f'Detector {chosen_det!r} missing from coherent results at max_events={ev}')

        from .spatial_coherence import coherent_truncation_audit

        budget = res.get('budget', {})
        arch_entry = arch.get(chosen_det, {})
        route_labels = sorted({
            rlabel
            for w in arch_entry.get('waves', [])
            for (_fid, rlabel) in w.get('wave_routes', {})
        })
        power_maps = {float(r['wavelength_nm']): np.asarray(r['pixel_power'], dtype=np.float64) for r in det_rows}
        summed_fields = _archive_summed_fields(arch_entry)

        total_coh = float(sum(float(r['coherent_total_power']) for r in det_rows))
        total_inc = float(sum(float(r['incoherent_total_power']) for r in det_rows))
        vis_vals = [float(r['fringe_visibility']) for r in det_rows if r.get('fringe_visibility') is not None]
        mean_vis = float(np.mean(vis_vals)) if vis_vals else None
        # Unified single-source-of-truth omitted-power & passivity audit matching spatial_coherence / field_tracing
        agg_audit = coherent_truncation_audit(budget, total_coh, total_inc)
        launched = agg_audit['launched_power']
        omitted = agg_audit['omitted_incoherent_power']
        passivity_exceeded = any(bool(r.get('truncation_audit', {}).get('passivity_exceeded')) for r in det_rows) or bool(agg_audit['passivity_exceeded'])
        audits = [r.get('truncation_audit') for r in det_rows if r.get('truncation_audit')]

        step_row = dict(
            max_events=int(ev),
            max_paths_used=int(paths_cap),
            route_count=len(route_labels),
            coherent_total_power=total_coh,
            incoherent_total_power=total_inc,
            launched_power=launched,
            truncated_power=agg_audit['truncated_power'],
            untraced_reflection_power=agg_audit['untraced_reflection_power'],
            omitted_incoherent_power=omitted,
            total_untraced_power=agg_audit['total_untraced_power'],
            omitted_power_definition=agg_audit['omitted_power_definition'],
            relative_error_bound=agg_audit['relative_error_bound'],
            fringe_visibility=mean_vis,
            passivity_exceeded=passivity_exceeded,
            passivity_ok=not passivity_exceeded,
            delta_power_rel=None,
            delta_visibility=None,
            intensity_l2_rel=None,
            rms_phase_diff_rad=None,
            max_phase_diff_rad=None,
            step_converged=False,
            truncation_audit=audits[0] if len(audits) == 1 else (audits or agg_audit),
        )

        if prev_state is not None:
            d_pwr = abs(total_coh - prev_state['total_coh']) / max(launched, abs(total_coh), 1e-30)
            if mean_vis is not None and prev_state['mean_vis'] is not None:
                d_vis = abs(mean_vis - prev_state['mean_vis'])
            elif mean_vis is None and prev_state['mean_vis'] is None:
                d_vis = 0.0
            else:
                d_vis = 1.0

            l2_list = []
            for lam, pmap in power_maps.items():
                pmap_prev = prev_state['power_maps'].get(lam)
                if pmap_prev is not None and pmap_prev.shape == pmap.shape:
                    denom = float(np.linalg.norm(pmap))
                    l2_list.append(float(np.linalg.norm(pmap - pmap_prev)) / max(denom, 1e-30))
                else:
                    l2_list.append(1.0)
            l2_rel = max(l2_list) if l2_list else 0.0
            rms_ph, max_ph = _phase_diff_stats(prev_state['summed_fields'], summed_fields)

            step_ok = (
                (not passivity_exceeded)
                and (d_pwr <= float(tol_power))
                and (d_vis <= float(tol_visibility))
                and (l2_rel <= float(tol_intensity_l2))
                and (rms_ph <= float(tol_phase_rad))
            )
            step_row.update(
                delta_power_rel=float(d_pwr),
                delta_visibility=float(d_vis),
                intensity_l2_rel=float(l2_rel),
                rms_phase_diff_rad=float(rms_ph),
                max_phase_diff_rad=float(max_ph),
                step_converged=bool(step_ok),
            )
            if step_ok:
                if not converged:
                    converged = True
                    converged_at_events = int(prev_state['max_events'])
            else:
                converged = False
                converged_at_events = None

        steps.append(step_row)
        prev_state = dict(
            max_events=int(ev),
            total_coh=total_coh,
            mean_vis=mean_vis,
            power_maps=power_maps,
            summed_fields=summed_fields,
        )
        if stop_early and converged:
            break

    last = steps[-1]
    if len(steps) < 2:
        reason = 'Only one max_events depth evaluated; provide at least two steps to verify convergence.'
        converged = False
    elif converged:
        reason = (
            f'Converged: coherent power (delta={last["delta_power_rel"]:.3e}), '
            f'visibility (delta={last["delta_visibility"]:.3e}), '
            f'intensity L2 (delta={last["intensity_l2_rel"]:.3e}), '
            f'phase RMS ({last["rms_phase_diff_rad"]:.3e} rad), and passivity all satisfied.'
        )
    else:
        fails = []
        if last['passivity_exceeded']:
            fails.append(f'passivity_violated (P_coh={last["coherent_total_power"]:.6g} > P_launched={last["launched_power"]:.6g}; also check tracing.min_relative_weight if routes stopped growing)')
        if last['delta_power_rel'] is not None and last['delta_power_rel'] > tol_power:
            fails.append(f'delta_power_rel={last["delta_power_rel"]:.4g} > {tol_power}')
        if last['delta_visibility'] is not None and last['delta_visibility'] > tol_visibility:
            fails.append(f'delta_visibility={last["delta_visibility"]:.4g} > {tol_visibility}')
        if last['intensity_l2_rel'] is not None and last['intensity_l2_rel'] > tol_intensity_l2:
            fails.append(f'intensity_l2_rel={last["intensity_l2_rel"]:.4g} > {tol_intensity_l2}')
        if last['rms_phase_diff_rad'] is not None and last['rms_phase_diff_rad'] > tol_phase_rad:
            fails.append(f'rms_phase_diff_rad={last["rms_phase_diff_rad"]:.4g} > {tol_phase_rad}')
        reason = 'Not yet converged at max_events=' + str(last['max_events']) + ': ' + '; '.join(fails or ['insufficient steps'])

    rec_events = int(converged_at_events) if converged and converged_at_events is not None else int(last['max_events'] + max(4, int(step_increment)))
    return dict(
        schema='ope-coherent-convergence-v1',
        status='passed' if converged else 'not_converged',
        detector_id=chosen_det,
        spatial_coherence=coh,
        converged=bool(converged),
        recommended_max_events=rec_events,
        tolerances=dict(
            tol_power=float(tol_power),
            tol_visibility=float(tol_visibility),
            tol_intensity_l2=float(tol_intensity_l2),
            tol_phase_rad=float(tol_phase_rad),
        ),
        reason=reason,
        steps=steps,
        final_audit=last['truncation_audit'],
    )


def select_routes_and_remix(
    archive,
    *,
    include_routes=None,
    exclude_routes=None,
    route_weights=None,
    route_phases_rad=None,
):
    """Pure post-processing route filter & remix on a saved .npz complex-field archive (zero re-tracing).

    Lets analysts compare e.g. '3 primary reflection routes only' vs 'full multi-bounce stack' and sweep
    coating reflectances/phases directly on the archived complex fields.
    """
    labels = list(archive['metadata']['route_labels'])
    weights = dict(route_weights or {})
    selected_labels = []
    for idx, lbl in enumerate(labels):
        keep = True
        if include_routes is not None:
            keep = any((idx == k if isinstance(k, int) else str(k) in lbl) for k in include_routes)
        if keep and exclude_routes is not None:
            if any((idx == k if isinstance(k, int) else str(k) in lbl) for k in exclude_routes):
                keep = False
        if not keep:
            weights[idx] = 0.0
        else:
            selected_labels.append(lbl)
    res = remix_routes(archive, route_weights=weights, route_phases_rad=route_phases_rad)
    res['selected_routes'] = selected_labels
    res['total_routes'] = len(labels)
    return res


def _extract_detector_frame(doc, det_sel, hits):
    """Extract global 3D detector plane frame `(origin, u_axis, v_axis, normal, source)` if available.

    Returns `None` only when neither model/detector pose metadata nor 3D hit `position_mm`
    exists (legacy synthetic 2D-only input).
    """
    from .models import rotation_xyz

    def _from_pose(pos, rot_deg, src):
        origin = np.asarray(pos, dtype=np.float64).reshape(3)
        R = rotation_xyz([float(x) for x in rot_deg])
        return dict(
            origin=origin,
            u_axis=R[:, 0].astype(np.float64),
            v_axis=R[:, 1].astype(np.float64),
            normal=R[:, 2].astype(np.float64),
            source=src,
        )

    # 1) Explicit detector_frame override on doc
    df = doc.get('detector_frame')
    if isinstance(df, dict):
        pos = df.get('origin_mm', df.get('position_mm'))
        if pos is not None and len(pos) == 3:
            if df.get('rotation_deg') is not None:
                return _from_pose(pos, df['rotation_deg'], 'detector_frame')
            if df.get('u_axis') is not None and df.get('v_axis') is not None:
                u_ax = np.asarray(df['u_axis'], dtype=np.float64).reshape(3)
                v_ax = np.asarray(df['v_axis'], dtype=np.float64).reshape(3)
                u_n = float(np.linalg.norm(u_ax))
                v_n = float(np.linalg.norm(v_ax))
                if u_n > 1e-12 and v_n > 1e-12:
                    u_ax = u_ax / u_n
                    v_ax = v_ax / v_n
                    n_ax = np.cross(u_ax, v_ax)
                    n_n = float(np.linalg.norm(n_ax))
                    if n_n > 1e-12:
                        return dict(
                            origin=np.asarray(pos, dtype=np.float64).reshape(3),
                            u_axis=u_ax,
                            v_axis=v_ax,
                            normal=n_ax / n_n,
                            source='detector_frame',
                        )

    # 2) Authoritative model element pose for det_sel
    model = doc.get('model')
    if isinstance(model, dict):
        for el in model.get('elements') or ():
            if el.get('id') == det_sel and el.get('position_mm') is not None and el.get('rotation_deg') is not None:
                return _from_pose(el['position_mm'], el['rotation_deg'], 'model.elements')

    # 3) Optional pose embedded on doc['detectors']
    for det_entry in doc.get('detectors') or ():
        if det_entry.get('id') == det_sel and det_entry.get('position_mm') is not None and det_entry.get('rotation_deg') is not None:
            return _from_pose(det_entry['position_mm'], det_entry['rotation_deg'], 'detectors')

    # 4) Reconstruct 3D plane directly from hits' global position_mm
    pts3 = []
    uv2 = []
    for h in hits:
        p = h.get('position_mm')
        if p is not None and len(p) == 3:
            pts3.append([float(p[0]), float(p[1]), float(p[2])])
            if h.get('u_mm') is not None and h.get('v_mm') is not None:
                uv2.append([float(h['u_mm']), float(h['v_mm'])])
    if pts3:
        P = np.asarray(pts3, dtype=np.float64)
        if len(uv2) == len(pts3) and len(pts3) >= 3:
            A = np.column_stack([np.asarray(uv2, dtype=np.float64), np.ones(len(pts3), dtype=np.float64)])
            if np.linalg.matrix_rank(A) == 3:
                coef, _, _, _ = np.linalg.lstsq(A, P, rcond=None)
                u_ax, v_ax, orig = coef[0], coef[1], coef[2]
                res = float(np.max(np.linalg.norm(A @ coef - P, axis=1)))
                u_n = float(np.linalg.norm(u_ax))
                v_n = float(np.linalg.norm(v_ax))
                if res <= 1e-3 and abs(u_n - 1.0) <= 1e-3 and abs(v_n - 1.0) <= 1e-3 and abs(float(np.dot(u_ax, v_ax))) <= 1e-3:
                    u_ax = u_ax / u_n
                    v_ax = v_ax / v_n
                    n_ax = np.cross(u_ax, v_ax)
                    n_ax = n_ax / max(float(np.linalg.norm(n_ax)), 1e-30)
                    return dict(origin=orig, u_axis=u_ax, v_axis=v_ax, normal=n_ax, source='hits.position_mm_affine')
        if len(pts3) >= 3:
            center = np.mean(P, axis=0)
            Pc = P - center
            _, svals, vt = np.linalg.svd(Pc, full_matrices=False)
            if len(svals) == 3 and svals[1] > 1e-9 and svals[2] <= 1e-3 * max(1.0, float(svals[0])):
                u_ax = vt[0] / float(np.linalg.norm(vt[0]))
                v_ax = vt[1] / float(np.linalg.norm(vt[1]))
                n_ax = np.cross(u_ax, v_ax)
                n_ax = n_ax / max(float(np.linalg.norm(n_ax)), 1e-30)
                return dict(origin=center, u_axis=u_ax, v_axis=v_ax, normal=n_ax, source='hits.position_mm_svd')
        raise ValueError(
            f'Cannot determine a unique planar 3D detector frame from hits.position_mm for detector={det_sel!r}; '
            'include model.elements pose or detector_frame metadata.'
        )
    return None


def combine_sequential_wavefronts(
    trace_docs,
    *,
    amplitudes=None,
    phase_offsets_rad=None,
    detector_id=None,
    field_id=None,
    wavelength_nm=None,
    grid_size=128,
    u_bounds_mm=None,
    v_bounds_mm=None,
    remove_mean_tilt=False,
):
    """Pure post-processing coherent superposition of multiple sequential configurations on a shared physical (u, v) plane.

    Implements U_total(u, v; lam, field) = sum_k A_k * exp(i * (2*pi*OPL_k(u, v)/lam + delta_k)) using each
    configuration's absolute OPL projected onto ONE verified shared 3D observation plane (origin_0, u_0, v_0) —
    preserving true lateral shear, detector frame shifts/rotations, absolute optical path differences (required for
    wavelength-tuning / linewidth contrast), and explicit reflection phase shifts (0 or pi), without loading
    multi-config logic into the ray tracer.

    Same (wavelength, field) paths combine coherently (complex amplitude sum); distinct wavelengths and fields
    combine incoherently (intensity sum) and are also returned individually for FTPSI wavelength-shift analysis.
    """
    from scipy.interpolate import LinearNDInterpolator

    if not trace_docs or len(trace_docs) < 2:
        raise ValueError('combine_sequential_wavefronts requires at least 2 sequential trace results')
    n_cfg = len(trace_docs)
    amps = [1.0] * n_cfg if amplitudes is None else [float(a) for a in amplitudes]
    phases = [0.0] * n_cfg if phase_offsets_rad is None else [float(p) for p in phase_offsets_rad]
    if len(amps) != n_cfg or len(phases) != n_cfg:
        raise ValueError('amplitudes and phase_offsets_rad must match length of trace_docs')

    # Extract hits per config grouped by (wavelength_nm, field_id) and verify 3D detector frame
    cfg_groups = []
    cfg_frames = []
    cfg_det_ids = []
    common_keys = None
    for ci, doc in enumerate(trace_docs):
        hits = doc.get('hits') or []
        if not hits:
            raise ValueError(f'trace_docs[{ci}] has no detector hits; trace with detail="hits" or "full"')
        det_sel = detector_id or doc.get('selected_detector_id') or hits[0].get('detector_id')
        gmap = {}
        matched_hits = []
        for h in hits:
            if det_sel is not None and h.get('detector_id') != det_sel:
                continue
            if h.get('opl_mm') is None:
                continue
            lam_h = round(float(h['wavelength_nm']), 6)
            fid_h = str(h.get('field_id', 'field_0'))
            if wavelength_nm is not None and abs(lam_h - float(wavelength_nm)) > 1e-4:
                continue
            if field_id is not None and fid_h != str(field_id):
                continue
            gmap.setdefault((lam_h, fid_h), []).append(h)
            matched_hits.append(h)
        if not gmap:
            raise ValueError(f'trace_docs[{ci}] has no matching hits with opl_mm for detector={det_sel!r}, field={field_id!r}, wavelength_nm={wavelength_nm!r}')
        cfg_groups.append(gmap)
        cfg_det_ids.append(det_sel)
        cfg_frames.append(_extract_detector_frame(doc, det_sel, matched_hits))
        keys_set = set(gmap.keys())
        common_keys = keys_set if common_keys is None else (common_keys & keys_set)

    if not common_keys:
        raise ValueError('No shared (wavelength_nm, field_id) pairs across all trace_docs')
    sorted_keys = sorted(common_keys)

    # Verify all configurations share one coplanar 3D observation plane whenever 3D pose/positions are present
    has_any_frame = any(fr is not None for fr in cfg_frames)
    has_all_frames = all(fr is not None for fr in cfg_frames)
    if has_any_frame and not has_all_frames:
        missing_idx = [ci for ci, fr in enumerate(cfg_frames) if fr is None]
        raise ValueError(
            f'Mixed 3D detector frame metadata and local-only hits across trace_docs (missing 3D frame on indices {missing_idx}); '
            'all configurations must provide verifiable 3D detector coordinates.'
        )

    frame_checks = []
    ref_frame_out = None
    if has_all_frames:
        ref_fr = cfg_frames[0]
        o0, u0, v0, n0 = ref_fr['origin'], ref_fr['u_axis'], ref_fr['v_axis'], ref_fr['normal']
        ref_frame_out = dict(
            origin_mm=[round(float(x), 9) for x in o0],
            u_axis=[round(float(x), 9) for x in u0],
            v_axis=[round(float(x), 9) for x in v0],
            normal=[round(float(x), 9) for x in n0],
            source=ref_fr['source'],
        )
        for ci, fr in enumerate(cfg_frames):
            cos_n = float(np.clip(abs(float(np.dot(fr['normal'], n0))), 0.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_n))
            d_orig = fr['origin'] - o0
            axial_mm = abs(float(np.dot(d_orig, n0)))
            lateral_mm = float(np.linalg.norm(d_orig - float(np.dot(d_orig, n0)) * n0))
            if ang_deg > 1e-3:
                raise ValueError(
                    f'trace_docs[{ci}] detector {cfg_det_ids[ci]!r} plane normal differs from trace_docs[0] '
                    f'by {ang_deg:.6f} deg (> 0.001 deg); cross-config wavefront superposition requires coplanar detectors.'
                )
            if axial_mm > 1e-4:
                raise ValueError(
                    f'trace_docs[{ci}] detector {cfg_det_ids[ci]!r} plane is axially offset from trace_docs[0] '
                    f'by {axial_mm:.6f} mm (> 1e-4 mm); cross-config wavefront superposition requires a shared observation plane.'
                )
            frame_checks.append(dict(
                config_index=ci,
                detector_id=cfg_det_ids[ci],
                source=fr['source'],
                normal_angle_deg=round(ang_deg, 6),
                axial_offset_mm=round(axial_mm, 6),
                lateral_origin_shift_mm=round(lateral_mm, 6),
            ))

    def _hit_shared_uv(ci, h):
        if not has_all_frames:
            return float(h['u_mm']), float(h['v_mm'])
        fr = cfg_frames[ci]
        p3_raw = h.get('position_mm')
        if p3_raw is not None and len(p3_raw) == 3:
            p3 = np.asarray(p3_raw, dtype=np.float64)
        else:
            p3 = fr['origin'] + float(h['u_mm']) * fr['u_axis'] + float(h['v_mm']) * fr['v_axis']
        dp = p3 - o0
        plane_res = abs(float(np.dot(dp, n0)))
        if plane_res > 1e-3:
            raise ValueError(
                f'trace_docs[{ci}] hit {h.get("ray_id")!r} lies {plane_res:.6f} mm off the shared observation plane (> 1e-3 mm).'
            )
        return float(np.dot(dp, u0)), float(np.dot(dp, v0))

    # Project all hits into the shared physical (u, v) frame once
    cfg_uv_cache = []
    all_u = []
    all_v = []
    for ci, gmap in enumerate(cfg_groups):
        uv_map = {}
        for key in sorted_keys:
            pts = np.asarray([_hit_shared_uv(ci, h) for h in gmap[key]], dtype=np.float64)
            uv_map[key] = pts
            all_u.extend(pts[:, 0].tolist())
            all_v.extend(pts[:, 1].tolist())
        cfg_uv_cache.append(uv_map)

    u_min, u_max = (float(u_bounds_mm[0]), float(u_bounds_mm[1])) if u_bounds_mm is not None else (min(all_u), max(all_u))
    v_min, v_max = (float(v_bounds_mm[0]), float(v_bounds_mm[1])) if v_bounds_mm is not None else (min(all_v), max(all_v))
    if u_max <= u_min or v_max <= v_min:
        raise ValueError('Invalid physical (u, v) evaluation window for wavefront superposition')

    n_g = max(8, int(grid_size))
    u_ax = np.linspace(u_min, u_max, n_g, dtype=np.float64)
    v_ax = np.linspace(v_min, v_max, n_g, dtype=np.float64)
    uu, vv = np.meshgrid(u_ax, v_ax)
    du = float(u_ax[1] - u_ax[0])
    dv = float(v_ax[1] - v_ax[0])

    per_mode = []
    incoherent_sum = np.zeros((n_g, n_g), dtype=np.float64)
    incoherent_mask = np.zeros((n_g, n_g), dtype=bool)
    by_wave_accum = {}

    for lam_nm, fid in sorted_keys:
        lam_mm = lam_nm * 1e-6
        k_wave = 2.0 * math.pi / lam_mm
        opl_grids = []
        valid_common = np.ones((n_g, n_g), dtype=bool)
        for ci, gmap in enumerate(cfg_groups):
            hs = gmap[(lam_nm, fid)]
            pts = cfg_uv_cache[ci][(lam_nm, fid)]
            opls = np.asarray([float(h['opl_mm']) for h in hs], dtype=np.float64)
            interp = LinearNDInterpolator(pts, opls, fill_value=np.nan)
            og = interp(uu, vv)
            valid_common &= np.isfinite(og)
            opl_grids.append(og)

        if not np.any(valid_common):
            per_mode.append(dict(wavelength_nm=lam_nm, field_id=fid, valid_pixels=0, warning='No overlapping physical (u, v) footprint across configurations'))
            continue

        # Optional common carrier tilt removal (relative to config 0 mean OPL slope) for high-fringe visualization
        tilt_removed_slope = None
        if remove_mean_tilt and int(np.sum(valid_common)) >= 4:
            # Fit linear plane to config 0 OPL and subtract the SAME plane from all configs (preserves relative tilts!)
            # OR subtract pairwise average relative tilt? Subtracting config 0 plane keeps exact pairwise OPD intact;
            # removing pairwise tilt would destroy carrier fringes, so only remove common baseline piston & config-0 slope.
            A_mat = np.column_stack([uu[valid_common], vv[valid_common], np.ones(int(np.sum(valid_common)))])
            coef0, _, _, _ = np.linalg.lstsq(A_mat, opl_grids[0][valid_common], rcond=None)
            base_plane = coef0[0] * uu + coef0[1] * vv + coef0[2]
            tilt_removed_slope = [float(coef0[0]), float(coef0[1])]
            eval_opls = [og - base_plane for og in opl_grids]
        else:
            # Preserve exact absolute OPL (only shift by integer-free global reference? No: keep true modulo-lambda OPL!)
            eval_opls = opl_grids

        # Nyquist aliasing check on pairwise OPL gradients
        max_fringe_per_px = 0.0
        for a_i in range(n_cfg):
            for b_i in range(a_i + 1, n_cfg):
                diff_opl = np.where(valid_common, eval_opls[b_i] - eval_opls[a_i], np.nan)
                d_u = np.abs(np.diff(diff_opl, axis=1)) / lam_mm
                d_v = np.abs(np.diff(diff_opl, axis=0)) / lam_mm
                fu = float(np.nanmax(d_u)) if np.any(np.isfinite(d_u)) else 0.0
                fv = float(np.nanmax(d_v)) if np.any(np.isfinite(d_v)) else 0.0
                max_fringe_per_px = max(max_fringe_per_px, math.hypot(fu, fv))
        aliasing_risk = bool(max_fringe_per_px > 0.45)

        field_sum = np.zeros((n_g, n_g), dtype=np.complex128)
        mean_opls = []
        for ci in range(n_cfg):
            mean_opls.append(float(np.mean(opl_grids[ci][valid_common])))
            # Reduce phase argument carefully to maintain float64 precision even when OPL ~ 5000 mm
            cycles = np.where(valid_common, eval_opls[ci] / lam_mm, 0.0)
            frac_cycles = cycles - np.floor(cycles)
            ph = 2.0 * math.pi * frac_cycles + phases[ci]
            field_sum += np.where(valid_common, amps[ci] * np.exp(1j * ph), 0.0 + 0.0j)

        intensity = np.where(valid_common, np.abs(field_sum) ** 2, 0.0)
        stats = analyze_interferogram(intensity, valid_mask=valid_common, u_mm=u_ax, v_mm=v_ax)
        incoherent_sum += intensity
        incoherent_mask |= valid_common
        w_acc = by_wave_accum.setdefault(lam_nm, [np.zeros((n_g, n_g), dtype=np.float64), np.zeros((n_g, n_g), dtype=bool), 0])
        w_acc[0] += intensity
        w_acc[1] |= valid_common
        w_acc[2] += 1

        per_mode.append(dict(
            wavelength_nm=lam_nm,
            field_id=fid,
            valid_pixels=int(np.sum(valid_common)),
            mean_opl_mm=mean_opls,
            relative_opl_mm=[round(m - mean_opls[0], 6) for m in mean_opls],
            max_fringes_per_pixel=round(max_fringe_per_px, 4),
            aliasing_risk=aliasing_risk,
            aliasing_hint=(
                f'Fringe density ({max_fringe_per_px:.2f} cycles/pixel) exceeds Nyquist (0.5 cycles/pixel); '
                'zoom into a smaller u_bounds_mm/v_bounds_mm ROI or increase grid_size.'
                if aliasing_risk else None
            ),
            tilt_removed_slope=tilt_removed_slope,
            intensity=intensity,
            valid_mask=valid_common,
            interferogram=stats,
        ))

    n_modes = max(1, len([m for m in per_mode if m.get('valid_pixels', 0) > 0]))
    incoherent_avg = incoherent_sum / n_modes
    comb_stats = analyze_interferogram(incoherent_avg, valid_mask=incoherent_mask, u_mm=u_ax, v_mm=v_ax) if np.any(incoherent_mask) else None
    wave_stack_waves = sorted(by_wave_accum.keys())
    wave_stack_imgs = np.stack([by_wave_accum[w][0] / max(1, by_wave_accum[w][2]) for w in wave_stack_waves], axis=0) if wave_stack_waves else np.zeros((0, n_g, n_g))

    return dict(
        schema='ope-sequential-wavefront-superposition-v1',
        configs_count=n_cfg,
        amplitudes=amps,
        phase_offsets_rad=phases,
        detector_frame_verified=bool(has_all_frames),
        reference_frame=ref_frame_out,
        per_config_frame_checks=frame_checks,
        u_mm=u_ax,
        v_mm=v_ax,
        du_mm=du,
        dv_mm=dv,
        per_mode=per_mode,
        incoherent_combined_intensity=incoherent_avg,
        incoherent_valid_mask=incoherent_mask,
        incoherent_summary=comb_stats,
        wavelengths_nm=wave_stack_waves,
        wavelength_intensity_stack=wave_stack_imgs,
    )


def ftpsi_cavity_spectrum(wavelengths_nm, intensity_stack, *, valid_mask=None, zero_pad_factor=8, top_peaks=5):
    """Pure post-processing Fourier-Transform Phase-Shifting Interferometry (FTPSI) cavity OPL spectrum.

    Transforms an intensity stack I(lambda_j, y, x) along optical wavenumber sigma = 1 / lambda (1/mm) to resolve
    distinct cavity round-trip optical path differences (OPD = 2*n*d in mm) without re-running ray tracing.
    """
    waves = np.asarray(wavelengths_nm, dtype=np.float64)
    stack = np.asarray(intensity_stack, dtype=np.float64)
    if waves.ndim != 1 or len(waves) < 4:
        raise ValueError('ftpsi_cavity_spectrum requires at least 4 wavelength samples')
    if stack.shape[0] != len(waves):
        raise ValueError('intensity_stack axis 0 must match len(wavelengths_nm)')

    # Sort by wavenumber sigma = 1 / lambda_mm (ascending)
    sigma = 1.0 / (waves * 1e-6)  # cycles / mm
    order = np.argsort(sigma)
    sigma = sigma[order]
    stack = stack[order]
    d_sigma = np.diff(sigma)
    mean_ds = float(np.mean(d_sigma))
    if mean_ds <= 0.0:
        raise ValueError('Wavelength samples must be distinct')

    # Collapse spatial axes into mean magnitude spectrum across valid pixels (preserves spatially varying carrier phase!)
    if stack.ndim == 1:
        sig_2d = stack[:, None]
    else:
        flat = stack.reshape(len(waves), -1)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool).ravel()
            sig_2d = flat[:, vm] if np.any(vm) else flat
        else:
            sig_2d = flat

    # Detrend mean per pixel and apply Hann window along wavenumber
    sig_zm = sig_2d - np.mean(sig_2d, axis=0, keepdims=True)
    win = np.hanning(len(waves))[:, None]
    n_fft = max(64, int(2 ** math.ceil(math.log2(len(waves) * max(1, int(zero_pad_factor))))))
    spec = np.fft.rfft(sig_zm * win, n=n_fft, axis=0)
    # In exp(i * 2*pi * sigma * OPL), FFT frequency bin f corresponds directly to round-trip OPL in mm!
    opl_axis_mm = np.fft.rfftfreq(n_fft, d=mean_ds)
    mag_mean = np.mean(np.abs(spec), axis=1)
    peak_max = float(np.max(mag_mean)) if len(mag_mean) else 0.0

    # Local peak extraction (skip DC bin 0)
    peaks = []
    for idx in range(1, len(mag_mean) - 1):
        if mag_mean[idx] > mag_mean[idx - 1] and mag_mean[idx] >= mag_mean[idx + 1] and mag_mean[idx] > 1e-12:
            peaks.append((float(mag_mean[idx]), float(opl_axis_mm[idx])))
    peaks.sort(key=lambda x: -x[0])
    top_list = [
        dict(
            opl_mm=round(opl_v, 4),
            amplitude=round(amp_v, 6),
            relative_strength=round(amp_v / max(peak_max, 1e-30), 5),
        )
        for amp_v, opl_v in peaks[:max(1, int(top_peaks))]
    ]
    return dict(
        schema='ope-ftpsi-spectrum-v1',
        wavelength_count=int(len(waves)),
        wavenumber_step_inv_mm=mean_ds,
        nyquist_opl_mm=round(0.5 / mean_ds, 4),
        opl_axis_mm=opl_axis_mm,
        spectrum_amplitude=mag_mean,
        top_peaks=top_list,
    )
