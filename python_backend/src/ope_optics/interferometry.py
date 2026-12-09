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

from .polarization import (
    stokes_from_field,
    stokes_to_ellipse,
    summarize_stokes,
    virtual_analyzer,
)
from .sequential_superposition import (
    _detect_opl_only_risks,
    _extract_detector_frame,
    _interpolate_carrier_stripped_vector_field,
    combine_sequential_wavefronts,
)


SCHEMA = 'ope-interference-archive-v1'


def _check_mode_quadrature(waves):
    """v1 stores one common base quadrature and one common edge quadrature."""
    methods=set()
    weights=set()
    for wave in waves:
        name = ('quad' if wave.get('wave_quad_routes') else
                'grad' if wave.get('wave_grad_routes') else None)
        methods.add(name)
        qw=wave.get('quad_weights')
        if qw is not None:
            weights.add(tuple(qw))
        if name=='quad' and any(len(v)!=len(qw) for v in wave['wave_quad_routes'].values()):
            raise ValueError('Angular modes used different pixel quadratures. Export individual modes separately.')
        edge=wave.get('edge_quad_weights')
        if any(edge is None or e.shape[0]!=len(edge)
               for _,e in (wave.get('wave_edge_quad_routes') or {}).values()):
            raise ValueError('Angular modes used different edge quadratures. Export individual modes separately.')
    if len(methods)!=1 or None in methods or len(weights)!=1:
        raise ValueError('Angular-mode archive requires common resolved pixel quadrature; export individual modes separately.')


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

    if entry.get('source_modes'):
        _check_mode_quadrature(waves_data)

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
    det_frame = np.asarray(entry['camera'].frame, dtype=np.float64) if entry.get('camera') is not None else np.eye(3, dtype=np.float64)
    pixel_power = np.zeros((nw, ny, nx), dtype=np.float64)
    incoherent_power = np.zeros((nw, ny, nx), dtype=np.float64)
    stokes = np.zeros((nw, ny, nx, 4), dtype=np.float64)
    has_stokes = all(w.get('stokes') is not None for w in waves_data) and nw > 0
    valid_pixels = np.zeros((nw, ny, nx), dtype=bool)
    interior_pixels = np.zeros((nw, ny, nx), dtype=bool)
    route_fields = np.zeros((nw, nf, nr, ny, nx, 3), dtype=np.complex128)
    route_valid = np.zeros((nw, nf, nr, ny, nx), dtype=bool)
    has_quad = all(bool(w.get('wave_quad_routes')) for w in waves_data) and nw > 0
    has_grad = (not has_quad) and all(bool(w.get('wave_grad_routes')) for w in waves_data) and nw > 0
    n_quad_nodes = 0
    if has_quad:
        for w in waves_data:
            sample_q = next(iter(w['wave_quad_routes'].values()))
            n_q_w = int(sample_q.shape[0])
            if n_quad_nodes == 0:
                n_quad_nodes = n_q_w
            elif n_quad_nodes != n_q_w:
                has_quad = False
                break
    route_quad_fields = np.zeros((nw, nf, nr, n_quad_nodes, ny, nx, 3), dtype=np.complex128) if has_quad else None
    route_gradients = np.zeros((nw, nf, nr, ny, nx, 2), dtype=np.float64) if has_grad else None
    quad_weights = None
    edge_quad_weights = None
    quad_offsets_uv = None

    f_idx = {f: i for i, f in enumerate(all_fields)}
    r_idx = {r: i for i, r in enumerate(all_routes)}
    for wi, w in enumerate(waves_data):
        pixel_power[wi] = w['pixel_power']
        incoherent_power[wi] = w['incoherent_power']
        if has_stokes:
            stokes[wi] = w['stokes']
        valid_pixels[wi] = w['valid_pixels']
        interior_pixels[wi] = w['interior_pixels']
        if w.get('quad_weights') is not None:
            quad_weights = np.asarray(w['quad_weights'], dtype=np.float64)
        if w.get('edge_quad_weights') is not None:
            edge_quad_weights = np.asarray(w['edge_quad_weights'], dtype=np.float64)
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
    if has_quad or has_grad:
        edge_set = set()
        n_eq_nodes = 0
        for w in waves_data:
            weq = w.get('wave_edge_quad_routes') or {}
            for _key, (eyx, eqf) in weq.items():
                if eyx is not None and len(eyx) > 0:
                    if n_eq_nodes == 0:
                        n_eq_nodes = int(eqf.shape[0])
                    for py, px in eyx.tolist():
                        edge_set.add((int(py), int(px)))
        if edge_set and n_eq_nodes > 0:
            edge_list = sorted(edge_set)
            edge_pos = {pt: k for k, pt in enumerate(edge_list)}
            edge_pixel_yx = np.asarray(edge_list, dtype=np.int32)
            ey_arr = edge_pixel_yx[:, 0]
            ex_arr = edge_pixel_yx[:, 1]
            k_edge = len(edge_list)
            edge_active = np.zeros((nw, nf, k_edge), dtype=bool)
            edge_quad_fields = np.zeros((nw, nf, nr, n_eq_nodes, k_edge, 3), dtype=np.complex128)
            # Pre-fill interior routes at union edge pixels cleanly (exact phase-gradient when 9-node, else pixel-center)
            ef_e0 = route_fields[:, :, :, ey_arr, ex_arr, :]   # (nw, nf, nr, k_edge, 3)
            if has_grad and quad_offsets_uv is not None and len(quad_offsets_uv) == n_eq_nodes:
                gr_e0 = route_gradients[:, :, :, ey_arr, ex_arr, :]  # (nw, nf, nr, k_edge, 2)
                for q_i in range(n_eq_nodes):
                    ph_e = gr_e0[..., 0] * quad_offsets_uv[q_i, 0] + gr_e0[..., 1] * quad_offsets_uv[q_i, 1]
                    edge_quad_fields[:, :, :, q_i, :, :] = ef_e0 * np.exp(1j * ph_e)[..., None]
            else:
                edge_quad_fields[:, :, :, :, :, :] = ef_e0[:, :, :, None, :, :]
            # Overwrite with exact captured sub-pixel quadrature on every partially illuminated boundary pixel
            for wi, w in enumerate(waves_data):
                weq = w.get('wave_edge_quad_routes') or {}
                for (fid, rlabel), (eyx, eqf) in weq.items():
                    if eyx is None or len(eyx) == 0 or int(eqf.shape[0]) != n_eq_nodes:
                        continue
                    fi = f_idx[fid]
                    ri = r_idx[rlabel]
                    k_idx = np.asarray([edge_pos[(int(py), int(px))] for py, px in eyx.tolist()], dtype=np.intp)
                    edge_active[wi, fi, k_idx] = True
                    edge_quad_fields[wi, fi, ri][:, k_idx, :] = eqf
            if edge_quad_weights is None or len(edge_quad_weights) != n_eq_nodes:
                if quad_weights is not None and len(quad_weights) == n_eq_nodes:
                    edge_quad_weights = quad_weights.copy()
                else:
                    edge_quad_weights = np.full(n_eq_nodes, 1.0 / n_eq_nodes, dtype=np.float64)

    if has_quad:
        is_gauss_9 = (
            n_quad_nodes == 9
            and quad_weights is not None
            and len(quad_weights) == 9
            and abs(float(quad_weights[0]) - (25.0 / 324.0)) < 1e-6
        )
        quad_mode = 'exact_gauss_3x3' if is_gauss_9 else 'exact_subpixel_quad'
    elif has_grad and edge_pixel_yx is not None:
        quad_mode = 'gradient_gauss_3x3_edge_exact'
    elif has_grad:
        quad_mode = 'gradient_gauss_3x3'
    else:
        quad_mode = 'pixel_center'
    meta = dict(
        schema=SCHEMA,
        detector_id=chosen,
        pixels_xy=[int(nx), int(ny)],
        field_ids=all_fields,
        **({'source_modes': [entry['source_modes'][fid] for fid in all_fields]} if entry.get('source_modes') else {}),
        route_labels=all_routes,
        wavelengths_nm=wavelengths.tolist(),
        quadrature_mode=quad_mode,
        **({'edge_quad_pixels': int(len(edge_pixel_yx)), 'edge_quad_nodes': int(edge_quad_fields.shape[3])} if edge_pixel_yx is not None and edge_quad_fields is not None else {}),
        **(metadata or {}),
    )
    if not has_stokes and nw > 0:
        stokes = stokes_from_field(route_fields.sum(axis=2), detector_frame=det_frame).sum(axis=1)
    payload = dict(
        metadata_json=np.array(json.dumps(meta, ensure_ascii=False)),
        u_mm=u_mm,
        v_mm=v_mm,
        wavelengths_nm=wavelengths,
        detector_frame=det_frame,
        pixel_power=pixel_power,
        incoherent_power=incoherent_power,
        stokes=stokes,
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
        payload['edge_active'] = edge_active
        payload['edge_pixel_yx'] = edge_pixel_yx
        payload['edge_quad_fields'] = edge_quad_fields
        if edge_quad_weights is not None:
            payload['edge_quad_weights'] = edge_quad_weights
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
        for opt_key in (
            'detector_frame', 'stokes', 'route_quad_fields', 'route_gradients',
            'quad_weights', 'quad_offsets_uv', 'edge_pixel_yx', 'edge_active', 'edge_quad_fields', 'edge_quad_weights',
        ):
            if opt_key in z.files:
                out[opt_key] = z[opt_key].copy()
        return out


def _archive_quadrature_info(archive) -> tuple[str, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Single source of truth identifying archive quadrature mode, base weights, edge coordinates, and edge weights."""
    has_edge = (
        'edge_pixel_yx' in archive
        and 'edge_quad_fields' in archive
        and len(archive['edge_pixel_yx']) > 0
    )
    eyx = np.asarray(archive['edge_pixel_yx'], dtype=np.intp) if has_edge else None

    if 'route_quad_fields' in archive and 'quad_weights' in archive:
        qw = np.asarray(archive['quad_weights'], dtype=np.float64)
        meta_qm = (archive.get('metadata') or {}).get('quadrature_mode')
        is_gauss_9 = (len(qw) == 9 and abs(float(qw[0]) - (25.0 / 324.0)) < 1e-6)
        q_mode = meta_qm if meta_qm in ('exact_gauss_3x3', 'exact_subpixel_quad') else ('exact_gauss_3x3' if is_gauss_9 else 'exact_subpixel_quad')
    elif 'route_gradients' in archive and 'quad_offsets_uv' in archive and 'quad_weights' in archive:
        qw = np.asarray(archive['quad_weights'], dtype=np.float64)
        q_mode = 'gradient_gauss_3x3_edge_exact' if has_edge else 'gradient_gauss_3x3'
    else:
        qw = np.asarray([1.0], dtype=np.float64)
        q_mode = 'pixel_center'

    ew = None
    if has_edge:
        if 'edge_quad_weights' in archive and archive['edge_quad_weights'] is not None:
            ew = np.asarray(archive['edge_quad_weights'], dtype=np.float64)
        else:
            n_eq = int(archive['edge_quad_fields'].shape[3])
            ew = qw if len(qw) == n_eq else np.full(n_eq, 1.0 / n_eq, dtype=np.float64)
    return q_mode, qw, eyx, ew


def _iter_base_quad_nodes(archive, wi: int, fi: int, route_idx: np.ndarray, factors: np.ndarray, qw: np.ndarray):
    """Yield `(weight_q, ef_q)` of shape `(n_sel, ny, nx, 3)` for every base pixel quadrature node."""
    if 'route_quad_fields' in archive and 'quad_weights' in archive:
        rqf = archive['route_quad_fields'][wi, fi, route_idx]  # (R, Q, ny, nx, 3)
        for q_i in range(len(qw)):
            yield float(qw[q_i]), rqf[:, q_i] * factors[:, None, None, None]
    elif 'route_gradients' in archive and 'quad_offsets_uv' in archive and 'quad_weights' in archive:
        ef0 = archive['route_fields'][wi, fi, route_idx] * factors[:, None, None, None]  # (R, ny, nx, 3)
        grads = archive['route_gradients'][wi, fi, route_idx]  # (R, ny, nx, 2)
        q_off = np.asarray(archive['quad_offsets_uv'], dtype=np.float64)
        for q_i in range(len(qw)):
            ph = grads[..., 0] * q_off[q_i, 0] + grads[..., 1] * q_off[q_i, 1]
            yield float(qw[q_i]), ef0 * np.exp(1j * ph)[..., None]
    else:
        yield 1.0, archive['route_fields'][wi, fi, route_idx] * factors[:, None, None, None]


def archive_stokes(archive) -> np.ndarray:
    """Return detector-local Stokes tensor (nw, ny, nx, 4) from an archive, computing via unified quadrature if absent."""
    if 'stokes' in archive and archive['stokes'] is not None:
        return np.asarray(archive['stokes'], dtype=np.float64)
    return remix_routes(archive)['stokes']


def apply_virtual_analyzer(archive, angle_deg: float, *, wavelength_index: int = 0) -> dict:
    """Apply an ideal linear analyzer at `angle_deg` (from detector +u toward +v) to an archive without re-tracing."""
    st_all = archive_stokes(archive)
    st_w = st_all[int(wavelength_index)]
    intensity = virtual_analyzer(st_w, angle_deg)
    stats = analyze_interferogram(
        intensity,
        valid_mask=archive['valid_pixels'][int(wavelength_index)],
        u_mm=archive['u_mm'],
        v_mm=archive['v_mm'],
        interior_mask=archive['interior_pixels'][int(wavelength_index)],
    )
    return dict(
        angle_deg=float(angle_deg),
        wavelength_nm=float(archive['wavelengths_nm'][int(wavelength_index)]),
        pixel_power=intensity,
        **stats,
    )


def analyze_polarization(archive, *, wavelength_index: int = 0) -> dict:
    """Extract 2D Stokes/ellipse maps (S0..S3, s1..s3, dop, psi_deg, chi_deg) and compact summary for an archive."""
    wi = int(wavelength_index)
    st_w = archive_stokes(archive)[wi]
    maps = stokes_to_ellipse(st_w)
    summary = summarize_stokes(
        st_w,
        mask=archive['valid_pixels'][wi],
        interior_mask=archive['interior_pixels'][wi],
    )
    return dict(wavelength_nm=float(archive['wavelengths_nm'][wi]), summary=summary, **maps)


def analyze_route_overlap(
    archive,
    *,
    include_routes=None,
    exclude_routes=None,
    wavelength_index: int = 0,
    field_index: int | str = 0,
    analyzer_angles_deg=None,
) -> dict:
    """Compute multi-route complex overlap Gram matrix Gamma_ij, mismatch breakdown, and virtual analyzer readouts
    directly on a saved .npz complex-field archive using the exact same sub-pixel quadrature measure as live
    detector integration and `remix_routes`.

    Pass `field_index='all'` (or `None`) to aggregate incoherently across all independent fields/angular modes
    while preserving full coherent superposition within each mode (matching `remix_routes` and `virtual_analyzer`).
    """
    wi = int(wavelength_index)
    nf = int(archive['route_fields'].shape[1])
    agg_all = (field_index is None) or (isinstance(field_index, str) and field_index.strip().lower() == 'all')
    if agg_all:
        field_indices = list(range(nf))
        field_label = 'all'
    else:
        fi_single = int(field_index)
        if not (0 <= fi_single < nf):
            raise ValueError(f'field_index {fi_single} out of range [0, {nf - 1}]')
        field_indices = [fi_single]
        field_label = archive['metadata']['field_ids'][fi_single]

    labels = list(archive['metadata']['route_labels'])
    sel_indices = []
    sel_labels = []
    for ri, lbl in enumerate(labels):
        keep = True
        if include_routes is not None:
            keep = any((ri == k if isinstance(k, int) else str(k) in lbl) for k in include_routes)
        if keep and exclude_routes is not None:
            if any((ri == k if isinstance(k, int) else str(k) in lbl) for k in exclude_routes):
                keep = False
        if keep:
            sel_indices.append(ri)
            sel_labels.append(lbl)

    q_mode, qw, eyx, ew = _archive_quadrature_info(archive)
    det_frame = archive.get('detector_frame')
    u_ax = np.asarray(archive['u_mm'], dtype=np.float64)
    v_ax = np.asarray(archive['v_mm'], dtype=np.float64)
    ny, nx = len(v_ax), len(u_ax)
    uu, vv = np.meshgrid(u_ax, v_ax)
    n_arms = len(sel_indices)
    if n_arms == 0:
        empty_res = dict(
            wavelength_nm=float(archive['wavelengths_nm'][wi]),
            field_id=field_label,
            selected_routes=[],
            quadrature_mode=q_mode,
            arms=[],
            pairs=[],
            self_power_sum=0.0,
            interference_power=0.0,
            total_power=0.0,
            analyzers=[] if analyzer_angles_deg is not None else None,
        )
        if agg_all:
            empty_res['modes_aggregated'] = len(field_indices)
        return empty_res

    sel_arr = np.asarray(sel_indices, dtype=np.intp)
    ones_fac = np.ones(n_arms, dtype=np.complex128)

    # Accumulate per-arm pixel power & Stokes maps, pairwise Gram/spatial/pol overlaps, total coherent power,
    # and optional analyzer readouts on the EXACT same (interior + edge) sub-pixel quadrature nodes.
    arm_p_map = np.zeros((n_arms, ny, nx), dtype=np.float64)
    arm_st_map = np.zeros((n_arms, ny, nx, 4), dtype=np.float64)
    arm_active_px = np.zeros((n_arms, ny, nx), dtype=bool)
    gamma_mat = np.zeros((n_arms, n_arms), dtype=np.complex128)
    spatial_mat = np.zeros((n_arms, n_arms), dtype=np.float64)
    pol_mat = np.zeros((n_arms, n_arms), dtype=np.float64)
    total_power = 0.0

    frame_mat = np.eye(3, dtype=np.float64) if det_frame is None else np.asarray(det_frame, dtype=np.float64)
    u_hat, v_hat = frame_mat[:, 0], frame_mat[:, 1]
    an_angles = [float(a) for a in analyzer_angles_deg] if analyzer_angles_deg is not None else None
    an_phats = [math.cos(math.radians(a)) * u_hat + math.sin(math.radians(a)) * v_hat for a in an_angles] if an_angles is not None else []
    n_an = len(an_phats)
    an_arm_p = np.zeros((n_an, n_arms), dtype=np.float64)
    an_tot_p = np.zeros(n_an, dtype=np.float64)
    an_gamma = np.zeros((n_an, n_arms, n_arms), dtype=np.complex128)

    for fi in field_indices:
        interior_px = np.ones((ny, nx), dtype=bool)
        edge_active = slice(None)
        has_edge = False
        ey = ex = None
        if eyx is not None and ew is not None:
            if 'edge_active' in archive:
                edge_active = archive['edge_active'][wi, fi]
                has_edge = bool(np.any(edge_active))
            else:
                has_edge = len(eyx) > 0
            if has_edge:
                ey, ex = eyx[edge_active].T
                interior_px[ey, ex] = False

        def _accum_node(ef_r: np.ndarray, w_q: float, *, is_edge: bool):
            nonlocal total_power
            if not is_edge:
                ef_use = ef_r[:, interior_px, :]
                p_r_full = np.sum(ef_r.real ** 2 + ef_r.imag ** 2, axis=-1)
                arm_p_map[:, interior_px] += w_q * p_r_full[:, interior_px]
                arm_active_px[:, interior_px] |= (p_r_full[:, interior_px] > 0.0)
                st_r = stokes_from_field(ef_use, detector_frame=det_frame)
                arm_st_map[:, interior_px, :] += w_q * st_r
            else:
                ef_use = ef_r
                p_e = np.sum(ef_use.real ** 2 + ef_use.imag ** 2, axis=-1)
                arm_p_map[:, ey, ex] += w_q * p_e
                arm_active_px[:, ey, ex] |= (p_e > 0.0)
                st_e = stokes_from_field(ef_use, detector_frame=det_frame)
                arm_st_map[:, ey, ex, :] += w_q * st_e

            if ef_use.shape[1] == 0:
                return
            e_tot = ef_use.sum(axis=0)
            total_power += w_q * float(np.sum(e_tot.real ** 2 + e_tot.imag ** 2))
            norms = np.sqrt(np.sum(ef_use.real ** 2 + ef_use.imag ** 2, axis=-1))
            for i in range(n_arms):
                ei = ef_use[i]
                ni = norms[i]
                for j in range(i + 1, n_arms):
                    dot_ij = np.sum(ei * np.conj(ef_use[j]), axis=-1)
                    gamma_mat[i, j] += w_q * complex(np.sum(dot_ij))
                    spatial_mat[i, j] += w_q * float(np.sum(ni * norms[j]))
                    pol_mat[i, j] += w_q * float(np.sum(np.abs(dot_ij)))
            for ai, p_hat in enumerate(an_phats):
                proj = np.sum(ef_use * p_hat[None, None, :], axis=-1)
                an_arm_p[ai] += w_q * np.sum(proj.real ** 2 + proj.imag ** 2, axis=-1)
                u_tot = proj.sum(axis=0)
                an_tot_p[ai] += w_q * float(np.sum(u_tot.real ** 2 + u_tot.imag ** 2))
                for i in range(n_arms):
                    for j in range(i + 1, n_arms):
                        an_gamma[ai, i, j] += w_q * complex(np.sum(proj[i] * np.conj(proj[j])))

        for w_q, ef_q in _iter_base_quad_nodes(archive, wi, fi, sel_arr, ones_fac, qw):
            _accum_node(ef_q, w_q, is_edge=False)

        if has_edge:
            eqf_all = archive['edge_quad_fields'][wi, fi, sel_arr]
            for q_i in range(len(ew)):
                _accum_node(eqf_all[:, q_i, edge_active], float(ew[q_i]), is_edge=True)

    # Assemble standard overlap summary identical in schema to polarization.compute_beam_overlap
    arms_out = []
    arm_powers = []
    arm_centroids = []
    route_valid_agg = np.any(archive['route_valid'][wi, field_indices], axis=0)
    for i in range(n_arms):
        p_map = arm_p_map[i]
        p_i = float(np.sum(p_map))
        arm_powers.append(p_i)
        m_i = arm_active_px[i] | (route_valid_agg[sel_indices[i]] & (p_map > 0.0))
        if p_i > 1e-30:
            cu = float(np.sum(p_map * uu) / p_i)
            cv = float(np.sum(p_map * vv) / p_i)
            rms_r = float(math.sqrt(max(0.0, float(np.sum(p_map * ((uu - cu) ** 2 + (vv - cv) ** 2)) / p_i))))
            centroid = [cu, cv]
        else:
            centroid = None
            rms_r = None
        arm_centroids.append(centroid)
        arms_out.append(dict(
            index=i,
            label=sel_labels[i],
            power=p_i,
            illuminated_pixels=int(np.sum(m_i)),
            centroid_uv_mm=centroid,
            rms_radius_mm=rms_r,
            polarization=summarize_stokes(arm_st_map[i], mask=m_i),
        ))

    pairs_out = []
    interference_power = 0.0
    for i in range(n_arms):
        for j in range(i + 1, n_arms):
            gamma_c = complex(gamma_mat[i, j])
            abs_g = float(abs(gamma_c))
            interference_power += 2.0 * float(gamma_c.real)
            spatial_int = float(spatial_mat[i, j])
            pol_int = float(pol_mat[i, j])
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
                i=i, j=j,
                labels=[sel_labels[i], sel_labels[j]],
                gamma=[float(gamma_c.real), float(gamma_c.imag)],
                abs_gamma=abs_g,
                phase_rad=float(math.atan2(gamma_c.imag, gamma_c.real)) if abs_g > 1e-30 else 0.0,
                coherence_degree=float(min(1.0, coh_deg)),
                visibility=float(min(1.0, vis)),
                spatial_overlap=float(min(1.0, eta_sp)),
                polarization_overlap=float(min(1.0, eta_pol)),
                phase_coherence=float(min(1.0, eta_ph)),
                centroid_shift_uv_mm=delta_uv,
                centroid_shift_mm=delta_r,
            ))

    analyzers_out = None
    if an_angles is not None:
        analyzers_out = []
        for ai, ang in enumerate(an_angles):
            p_arms_a = [float(x) for x in an_arm_p[ai]]
            p_tot_a = float(an_tot_p[ai])
            pairs_a = []
            for i in range(n_arms):
                for j in range(i + 1, n_arms):
                    ga = complex(an_gamma[ai, i, j])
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
                angle_deg=ang,
                arm_powers=p_arms_a,
                self_power_sum=float(sum(p_arms_a)),
                total_power=p_tot_a,
                interference_power=float(p_tot_a - sum(p_arms_a)),
                pairs=pairs_a,
            ))

    res_out = dict(
        wavelength_nm=float(archive['wavelengths_nm'][wi]),
        field_id=field_label,
        selected_routes=sel_labels,
        quadrature_mode=q_mode,
        arms=arms_out,
        pairs=pairs_out,
        self_power_sum=float(sum(arm_powers)),
        interference_power=float(interference_power),
        total_power=float(total_power),
        analyzers=analyzers_out,
    )
    if agg_all:
        res_out['modes_aggregated'] = len(field_indices)
        res_out['field_ids'] = list(archive['metadata']['field_ids'])
    return res_out


def remix_routes(archive, route_weights=None, route_phases_rad=None):
    """Recompute detector interferograms for new per-route amplitude scales/phases without ray tracing.

    Consumes the exact same sub-pixel quadrature measure (`exact_gauss_3x3`, `exact_subpixel_quad`,
    `gradient_gauss_3x3_edge_exact`, `gradient_gauss_3x3`, or `pixel_center`) as live integration
    and `analyze_route_overlap`, guaranteeing machine-precision cross-interface consistency.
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

    det_frame = archive.get('detector_frame')
    q_mode, qw, eyx, ew = _archive_quadrature_info(archive)
    nw, nf, _, ny, nx, _ = archive['route_fields'].shape
    all_idx = np.arange(nr, dtype=np.intp)
    coherent_power = np.zeros((nw, ny, nx), dtype=np.float64)
    incoherent_power = np.zeros((nw, ny, nx), dtype=np.float64)
    stokes = np.zeros((nw, ny, nx, 4), dtype=np.float64)

    for wi in range(nw):
        for fi in range(nf):
            # Each independent angular mode has its own partial pixels. Keep
            # other modes on their original interior quadrature at those pixels.
            partial = None if eyx is None else (
                archive['edge_active'][wi,fi] if 'edge_active' in archive
                else np.ones(len(eyx),dtype=bool))
            has_partial = partial is not None and partial.any()
            if has_partial:
                ey,ex = eyx[partial].T
            def accumulate(ef_q, weight, edge):
                summed = ef_q.sum(axis=0)
                out = (np.sum(abs(summed)**2,axis=-1), np.sum(abs(ef_q)**2,axis=(0,-1)),
                       stokes_from_field(summed,detector_frame=det_frame))
                for dest,plane in zip((coherent_power,incoherent_power,stokes),out):
                    if edge:
                        dest[wi,ey,ex] += weight*plane
                    else:
                        if has_partial:
                            plane[ey,ex] = 0.
                        dest[wi] += weight*plane
            for w_q, ef_q in _iter_base_quad_nodes(archive, wi, fi, all_idx, factors, qw):
                accumulate(ef_q,w_q,False)
            if has_partial:
                for i,w_q in enumerate(ew):
                    ef=archive['edge_quad_fields'][wi,fi,:,i][:,partial,:]
                    accumulate(ef*factors[:,None,None],float(w_q),True)

    return dict(
        pixel_power=coherent_power,
        incoherent_power=incoherent_power,
        stokes=stokes,
        factors=factors,
        route_labels=labels,
        quadrature_mode=q_mode,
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
    combined_stokes = np.tensordot(w, archive_stokes(archive), axes=(0, 0))
    valid = np.any(archive['valid_pixels'], axis=0)
    interior = np.all(archive['interior_pixels'], axis=0)
    return dict(
        wavelengths_nm=waves.tolist(),
        normalized_weights=w.tolist(),
        pixel_power=combined,
        incoherent_power=incoherent,
        stokes=combined_stokes,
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
    st_all = archive_stokes(archive)
    per_wave = []
    for wi, lam in enumerate(waves):
        stats = analyze_interferogram(
            archive['pixel_power'][wi],
            valid_mask=archive['valid_pixels'][wi],
            u_mm=u_mm,
            v_mm=v_mm,
            interior_mask=archive['interior_pixels'][wi],
        )
        pol = summarize_stokes(
            st_all[wi],
            mask=archive['valid_pixels'][wi],
            interior_mask=archive['interior_pixels'][wi],
        )
        route_powers = np.sum(np.abs(archive['route_fields'][wi]) ** 2, axis=(-1, -2, -3)).sum(axis=0)
        per_wave.append(dict(
            wavelength_nm=float(lam),
            coherent_total_power=float(archive['pixel_power'][wi].sum()),
            incoherent_total_power=float(archive['incoherent_power'][wi].sum()),
            route_powers={label: float(route_powers[ri]) for ri, label in enumerate(meta['route_labels'])},
            polarization=pol,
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
        poly_pol = summarize_stokes(
            comb['stokes'],
            mask=comb['valid_pixels'],
            interior_mask=comb['interior_pixels'],
        )
        poly = dict(
            coherent_total_power=float(comb['pixel_power'].sum()),
            incoherent_total_power=float(comb['incoherent_power'].sum()),
            polarization=poly_pol,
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
