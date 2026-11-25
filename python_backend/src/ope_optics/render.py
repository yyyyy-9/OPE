"""Headless publication-grade optical rendering engine (PNG & SVG).

Uses thread-safe object-oriented `matplotlib.figure.Figure` + `FigureCanvasAgg`
(no global pyplot state or GUI display server required) to render:
  - 2D optical bench layouts with curved surfaces, glass bodies, tilted detectors, and stratified rays
  - Detector irradiance, coherent interference fringes, and field-traced focal PSFs with u/v profiles
  - Sequential image-quality dashboards (Spot, Wavefront OPD, MTF, Through-Focus)
  - Scalar/ASR wave intensity & wrapped phase maps
  - All-in-one system simulation overview dashboards (`dashboard.png`)
"""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np


_FONTS_CONFIGURED = False


def _configure_fonts():
    global _FONTS_CONFIGURED
    if _FONTS_CONFIGURED:
        return
    import matplotlib
    sans = ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Noto Sans CJK SC', 'DejaVu Sans']
    mono = ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Noto Sans CJK SC', 'Cascadia Mono', 'DejaVu Sans Mono']
    matplotlib.rcParams['font.sans-serif'] = sans + [f for f in matplotlib.rcParams.get('font.sans-serif', []) if f not in sans]
    matplotlib.rcParams['font.monospace'] = mono + [f for f in matplotlib.rcParams.get('font.monospace', []) if f not in mono]
    matplotlib.rcParams['axes.unicode_minus'] = False
    _FONTS_CONFIGURED = True


def _new_figure(figsize=(10, 6), dpi=150):
    _configure_fonts()
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=figsize, dpi=dpi, facecolor='#0f172a')
    FigureCanvasAgg(fig)
    return fig


def _style_ax(ax, title: str = '', xlabel: str = '', ylabel: str = ''):
    ax.set_facecolor('#1e293b')
    for spine in ax.spines.values():
        spine.set_color('#475569')
    ax.tick_params(colors='#cbd5e1', labelsize=8.5)
    ax.grid(True, color='#334155', linestyle='--', linewidth=0.5, alpha=0.6)
    if title:
        ax.set_title(title, color='#f8fafc', fontsize=10, fontweight='bold', pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color='#cbd5e1', fontsize=8.5)
    if ylabel:
        ax.set_ylabel(ylabel, color='#cbd5e1', fontsize=8.5)


def _save_fig(fig, out_path: str | Path) -> dict:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(p), dpi=fig.dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    return dict(path=str(p.resolve()), bytes=p.stat().st_size)


def _choose_projection(stages: list[dict], paths: list[dict]) -> tuple[str, int, int]:
    """Select XZ (2, 0) or YZ (2, 1) plane with largest transverse folding/spread."""
    pts = []
    for s in stages:
        if 'f' in s and 'p' in s['f']:
            pts.append(np.asarray(s['f']['p'], dtype=float))
        elif 'position_mm' in s:
            pts.append(np.asarray(s['position_mm'], dtype=float))
    for path in paths[:80]:
        for ev in path.get('events', []):
            if 'position_mm' in ev:
                pts.append(np.asarray(ev['position_mm'], dtype=float))
    if not pts:
        return 'XZ', 2, 0
    arr = np.asarray(pts, dtype=float)
    span_x = float(np.ptp(arr[:, 0]))
    span_y = float(np.ptp(arr[:, 1]))
    if span_y > span_x * 1.25:
        return 'YZ', 2, 1
    return 'XZ', 2, 0


def _stage_profile_points(stage: dict, axis_h: int, axis_v: int, n_pts: int = 65) -> tuple[np.ndarray, np.ndarray]:
    """Sample a 2D cross-section of a compiled optical stage (`frame.model.stages`) in global coordinates."""
    from .surface_primitives import scalar_sag

    f = stage['f']
    pos = np.asarray(f['p'], dtype=float)
    R = np.column_stack((
        np.asarray(f['u'], dtype=float),
        np.asarray(f['v'], dtype=float),
        np.asarray(f['n'], dtype=float),
    ))
    w = float(stage.get('w', 20.0))
    h = float(stage.get('h', w))
    # Project transverse view direction into stage local (u, v)
    view_dir = np.zeros(3, dtype=float)
    view_dir[axis_v] = 1.0
    du = float(R[:, 0] @ view_dir)
    dv = float(R[:, 1] @ view_dir)
    norm_uv = math.hypot(du, dv)
    if norm_uv < 1e-6:
        du, dv = (1.0, 0.0) if axis_v == 0 else (0.0, 1.0)
    else:
        du /= norm_uv
        dv /= norm_uv
    half_ap = 0.5 * math.hypot(w * du, h * dv)
    s_param = np.linspace(-half_ap, half_ap, n_pts)
    xs = s_param * du
    ys = s_param * dv

    rad = float(stage.get('radius', 0.0) or 0.0)
    conic = float(stage.get('conic', 0.0) or 0.0)
    asph = tuple(stage.get('asphere', ()) or ())
    prof = str(stage.get('profile', 'conic') or 'conic')
    z_coeff = tuple(stage.get('zernike_coeff_mm', ()) or ())
    z_rad = float(stage.get('zernike_radius_mm', half_ap) or max(half_ap, 1.0))
    z_idx = str(stage.get('zernike_indexing', 'fringe') or 'fringe')
    gsag = stage.get('grid_sag')

    zs = np.array([
        scalar_sag(float(x), float(y), rad, conic, asph, prof, z_coeff, z_rad, z_idx, gsag)
        for x, y in zip(xs, ys)
    ], dtype=float)
    local_pts = np.column_stack((xs, ys, zs))
    world_pts = pos[None, :] + local_pts @ R.T
    return world_pts[:, axis_h], world_pts[:, axis_v]


def _draw_layout_on_ax(ax, model: dict, trace_result: dict | None, projection: str = 'auto'):
    from .optical_model import describe, is_model, import_model

    om = model if is_model(model) else import_model(model)
    desc = describe(om)
    frame_model = desc.get('frame', {}).get('model', {})
    stages = frame_model.get('stages', [])
    paths = (trace_result or {}).get('paths', [])

    if projection == 'auto':
        proj_name, ax_h, ax_v = _choose_projection(stages, paths)
    elif projection.upper() == 'YZ':
        proj_name, ax_h, ax_v = 'YZ', 2, 1
    elif projection.upper() == 'XY':
        proj_name, ax_h, ax_v = 'XY', 0, 1
    else:
        proj_name, ax_h, ax_v = 'XZ', 2, 0

    axis_names = ['X (mm)', 'Y (mm)', 'Z (mm)']
    _style_ax(ax, f"Optical Layout ({proj_name}) - {om.get('name', om.get('id', 'Model'))}",
              axis_names[ax_h], axis_names[ax_v])

    # Pair solid lens / plate front+back surfaces (ignoring cylindrical rim edges) to shade glass bodies
    by_comp = {}
    for st in stages:
        cid = st.get('componentId') or st.get('id', '')
        by_comp.setdefault(cid, []).append(st)

    elem_by_id = {e['id']: e for e in om.get('elements', [])}
    kind_colors = {
        'refract': '#38bdf8',
        'lens': '#38bdf8',
        'plate': '#38bdf8',
        'prism': '#38bdf8',
        'mirror': '#f472b6',
        'grating': '#c084fc',
        'splitter': '#fbbf24',
        'detector': '#4ade80',
        'plane': '#2dd4bf',
        'stop': '#94a3b8',
        'block': '#64748b',
        'phase': '#fb923c',
    }

    label_anchors = []
    for cid, group in by_comp.items():
        el = elem_by_id.get(cid, {})
        el_type = el.get('type', group[0].get('type', 'refract'))
        is_inline_det = (el_type == 'detector' and not el.get('parameters', {}).get('absorb', True))
        optical_faces = [
            s for s in group
            if not s.get('blocked', False)
            and s.get('type') not in ('edge', 'side', 'rim', 'cylinder', 'barrel', 'absorb')
            and not str(s.get('id', '')).endswith(('_edge', '_rim', '_side'))
        ]
        if not optical_faces:
            optical_faces = group

        # Fill glass volume between front and back refractive faces
        if len(optical_faces) >= 2 and el_type in ('lens', 'plate', 'prism'):
            h1, v1 = _stage_profile_points(optical_faces[0], ax_h, ax_v)
            h2, v2 = _stage_profile_points(optical_faces[1], ax_h, ax_v)
            poly_h = np.concatenate([h1, h2[::-1], [h1[0]]])
            poly_v = np.concatenate([v1, v2[::-1], [v1[0]]])
            ax.fill(poly_h, poly_v, color='#38bdf8', alpha=0.28, zorder=3)
            ax.plot(poly_h, poly_v, color='#7dd3fc', linewidth=1.4, zorder=4)
            top_i = int(np.argmax(poly_v))
            label_anchors.append((float(np.mean(poly_h)), float(poly_v[top_i]), cid, '#7dd3fc'))
            continue

        col = '#2dd4bf' if is_inline_det else kind_colors.get(el_type, '#e2e8f0')
        all_h, all_v = [], []
        for s in optical_faces:
            hs, vs = _stage_profile_points(s, ax_h, ax_v)
            # For tiny focal monitors (e.g. 0.12 mm tall on a 30 mm tall layout), draw a visible tick marker
            if float(np.ptp(vs)) < 0.8 and float(np.ptp(hs)) < 0.8:
                p_c = np.asarray(s['f']['p'], dtype=float)
                ax.scatter([p_c[ax_h]], [p_c[ax_v]], s=42, marker='D', color=col, edgecolors='#0f172a', linewidth=0.8, zorder=6)
                all_h.append(p_c[ax_h])
                all_v.append(p_c[ax_v])
            else:
                ls = '--' if (is_inline_det or s.get('type') in ('plane', 'reference')) else '-'
                lw = 2.2 if el_type in ('mirror', 'detector', 'grating', 'splitter') else 1.5
                ax.plot(hs, vs, color=col, linestyle=ls, linewidth=lw, zorder=4)
                all_h.extend(hs.tolist())
                all_v.extend(vs.tolist())
        if all_h:
            label_anchors.append((float(np.mean(all_h)), float(np.max(all_v)), cid, col))

    # Draw ray paths color-coded by field_id / route
    palette = ['#fde047', '#60a5fa', '#f87171', '#34d399', '#e879f9', '#fb923c']
    field_map = {}
    src_pos = np.asarray(om.get('illumination', {}).get('position', [0.0, 0.0, 0.0]), dtype=float)
    for path in paths[:240]:
        fid = str(path.get('field_id', 'field_0'))
        if fid not in field_map:
            field_map[fid] = palette[len(field_map) % len(palette)]
        col = field_map[fid]
        evs = path.get('events', [])
        if not evs:
            continue
        pts = []
        if 'launch_position_mm' in path:
            pts.append(np.asarray(path['launch_position_mm'], dtype=float))
        else:
            p0 = np.asarray(evs[0]['position_mm'], dtype=float)
            k0 = np.asarray(evs[0].get('direction_in', [0.0, 0.0, 1.0]), dtype=float)
            d0 = float((p0 - src_pos) @ k0)
            if 0.0 < d0 < 1e5:
                pts.append(p0 - d0 * k0)
        for ev in evs:
            if 'position_mm' in ev:
                pts.append(np.asarray(ev['position_mm'], dtype=float))
        if len(pts) >= 2:
            arr = np.asarray(pts, dtype=float)
            is_ghost = any(ev.get('interaction') == 'FresnelR' for ev in evs)
            ax.plot(
                arr[:, ax_h], arr[:, ax_v],
                color='#fb7185' if is_ghost else col,
                alpha=0.32 if is_ghost else 0.58,
                linewidth=0.7 if is_ghost else 0.9,
                linestyle=':' if is_ghost else '-',
                zorder=2.5,
            )

    # Add generous vertical headroom and place non-overlapping element labels
    ax.autoscale_view()
    ylo, yhi = ax.get_ylim()
    yspan = max(yhi - ylo, 1.0)
    ax.set_ylim(ylo - 0.10 * yspan, yhi + 0.18 * yspan)
    label_anchors.sort(key=lambda item: item[0])
    xlo, xhi = ax.get_xlim()
    xspan = max(xhi - xlo, 1.0)
    last_x = -1e18
    tier = 0
    for lx, ly, txt, col in label_anchors:
        if abs(lx - last_x) < 0.10 * xspan:
            tier = (tier + 1) % 2
        else:
            tier = 0
        last_x = lx
        ax.annotate(
            txt, (lx, ly),
            xytext=(0, 6 + 11 * tier), textcoords='offset points',
            ha='center', va='bottom', color=col, fontsize=7.8, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='#0f172a', edgecolor=col, alpha=0.78, linewidth=0.6),
            zorder=7,
        )
    ax.set_aspect('auto')


def _draw_detector_on_axes(ax_2d, ax_prof, trace_doc: dict, detector_id: str | None = None, *, compact: bool = False):
    """Plot 2D detector map (coherent pixel_power OR geometric spot/irradiance) + centroid u/v slice profiles."""
    detectors = trace_doc.get('detectors', [])
    det_id = detector_id or trace_doc.get('selected_detector_id') or (detectors[0]['id'] if detectors else '')
    det_meta = next((d for d in detectors if d['id'] == det_id), None)

    inter_rows = [r for r in trace_doc.get('interference', []) if r.get('detector_id') == det_id and 'pixel_power' in r]
    if inter_rows:
        img = sum(np.asarray(r['pixel_power'], dtype=float) for r in inter_rows)
        w_mm, h_mm = inter_rows[0]['detector_size_mm']
        nx, ny = inter_rows[0]['pixels_xy']
        u_ax = np.linspace(-0.5 * w_mm + 0.5 * w_mm / nx, 0.5 * w_mm - 0.5 * w_mm / nx, nx)
        v_ax = np.linspace(-0.5 * h_mm + 0.5 * h_mm / ny, 0.5 * h_mm - 0.5 * h_mm / ny, ny)
        uu, vv = np.meshgrid(u_ax, v_ax)
        tot = float(np.sum(img))
        peak = float(np.max(img))

        # Use intensity-weighted centroid for slicing (avoids random edge ties on flat-top / Fresnel rings)
        if tot > 0.0:
            cu = float(np.sum(img * uu) / tot)
            cv = float(np.sum(img * vv) / tot)
            c_idx = int(np.argmin(np.abs(u_ax - cu)))
            r_idx = int(np.argmin(np.abs(v_ax - cv)))
        else:
            cu = cv = 0.0
            r_idx, c_idx = ny // 2, nx // 2

        # Auto-zoom onto tight focal spots (when active signal > 0.5% peak covers < 30% of detector span)
        zoomed = False
        active = img >= peak * 5e-3 if peak > 0.0 else np.zeros_like(img, dtype=bool)
        if np.any(active):
            act_u_span = float(np.ptp(uu[active]))
            act_v_span = float(np.ptp(vv[active]))
            act_r = max(act_u_span, act_v_span, 3.0 * max(w_mm / nx, h_mm / ny)) * 1.4
            if act_r < 0.35 * min(w_mm, h_mm):
                zoomed = True
                half_z = min(max(act_r, 6.0 * max(w_mm / nx, h_mm / ny)), 0.5 * min(w_mm, h_mm))
            else:
                half_z = None
        else:
            half_z = None

        extent = [-0.5 * w_mm, 0.5 * w_mm, -0.5 * h_mm, 0.5 * h_mm]
        im = ax_2d.imshow(img, origin='lower', extent=extent, cmap='inferno', aspect='equal')
        if zoomed and half_z is not None:
            ax_2d.set_xlim(cu - half_z, cu + half_z)
            ax_2d.set_ylim(cv - half_z, cv + half_z)
        cb = ax_2d.figure.colorbar(im, ax=ax_2d, fraction=0.046, pad=0.04)
        cb.ax.tick_params(colors='#cbd5e1', labelsize=7.5)
        ops = inter_rows[0].get('channel_operators', [])
        op_tag = ops[0]['operator'] if ops else inter_rows[0].get('spatial_coherence', 'coherent')
        pwr = sum(float(r.get('coherent_total_power', 0.0)) for r in inter_rows)
        vis = inter_rows[0].get('fringe_visibility')
        vis_txt = f" | V={vis:.3f}" if vis is not None else ''
        zoom_txt = ' (zoom)' if zoomed else ''
        title_2d = f"{det_id} [{op_tag}]{zoom_txt}\nP={pwr:.4g}{vis_txt}" if compact else f"Detector `{det_id}` [{op_tag}]{zoom_txt}  P={pwr:.4g}{vis_txt}"
        _style_ax(ax_2d, title_2d, 'u (mm)', 'v (mm)')
        if compact:
            ax_2d.title.set_fontsize(8.8)

        title_p = f"{det_id} Centroid Slices" if compact else f"`{det_id}` Centroid Cross-Sections"
        _style_ax(ax_prof, title_p, 'Position (mm)', 'Pixel Power')
        if compact:
            ax_prof.title.set_fontsize(8.8)
        ax_prof.plot(u_ax, img[r_idx, :], color='#38bdf8', linewidth=1.4, label=f'u (v={v_ax[r_idx]:.3g})')
        ax_prof.plot(v_ax, img[:, c_idx], color='#fb923c', linewidth=1.2, linestyle='--', label=f'v (u={u_ax[c_idx]:.3g})')
        if zoomed and half_z is not None:
            ax_prof.set_xlim(min(cu, cv) - half_z, max(cu, cv) + half_z)
        ax_prof.legend(loc='upper right', facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=7.2, framealpha=0.85)
        return

    hits = [h for h in trace_doc.get('hits', []) if h.get('detector_id') == det_id]
    _style_ax(ax_2d, f"{det_id} Geometric Irradiance", 'u (mm)', 'v (mm)')
    _style_ax(ax_prof, f"{det_id} Marginal Profiles", 'u / v (mm)', 'Weight')
    if not hits:
        ax_2d.text(0.5, 0.5, f'No ray hits on {det_id}', transform=ax_2d.transAxes, ha='center', va='center', color='#94a3b8')
        return
    us = np.asarray([h['u_mm'] for h in hits], dtype=float)
    vs = np.asarray([h['v_mm'] for h in hits], dtype=float)
    ws = np.asarray([h['weight'] for h in hits], dtype=float)
    span = max(float(np.ptp(us)), float(np.ptp(vs)), 1e-3) * 0.65
    cu = float(np.average(us, weights=ws)) if ws.sum() > 0 else float(np.mean(us))
    cv = float(np.average(vs, weights=ws)) if ws.sum() > 0 else float(np.mean(vs))
    bins = min(max(int(math.sqrt(len(hits))), 24), 96)
    rng = [[cu - span, cu + span], [cv - span, cv + span]]
    hist, ue, ve = np.histogram2d(us, vs, bins=bins, range=rng, weights=ws)
    im = ax_2d.imshow(hist.T, origin='lower', extent=[ue[0], ue[-1], ve[0], ve[-1]], cmap='viridis', aspect='equal')
    cb = ax_2d.figure.colorbar(im, ax=ax_2d, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors='#cbd5e1', labelsize=7.5)
    if len(hits) <= 2500:
        ax_2d.scatter(us, vs, s=4, c='#fde047', alpha=0.45, edgecolors='none')
    rms = det_meta.get('rms_radius_mm') if det_meta else None
    if rms and rms > 0:
        th = np.linspace(0, 2 * math.pi, 128)
        ax_2d.plot(cu + rms * np.cos(th), cv + rms * np.sin(th), color='#f43f5e', linestyle='--', linewidth=1.2, label=f'RMS={rms:.4g}mm')
        ax_2d.legend(loc='upper right', facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=7.2)
    ax_2d.set_title(f"{det_id} (N={len(hits)}, P={ws.sum():.4g})", color='#f8fafc', fontsize=9.0 if compact else 10.0, fontweight='bold')

    u_mid = 0.5 * (ue[:-1] + ue[1:])
    v_mid = 0.5 * (ve[:-1] + ve[1:])
    ax_prof.plot(u_mid, hist.sum(axis=1), color='#38bdf8', linewidth=1.4, label='u marginal')
    ax_prof.plot(v_mid, hist.sum(axis=0), color='#fb923c', linewidth=1.2, linestyle='--', label='v marginal')
    ax_prof.legend(loc='upper right', facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=7.2)


def render_layout(model: dict, trace_result: dict | None = None, out_path: str | Path = 'layout.png', projection: str = 'auto') -> dict:
    """Render 2D optical bench cross-section + stratified ray bundle."""
    if trace_result is None:
        from .api import execute
        try:
            trace_result = execute('trace', model, {'detail': 'display'})
        except Exception:
            trace_result = None
    fig = _new_figure(figsize=(11, 5.2), dpi=150)
    ax = fig.add_subplot(1, 1, 1)
    _draw_layout_on_ax(ax, model, trace_result, projection=projection)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def render_detector(trace_doc: dict, out_path: str | Path, detector_id: str | None = None) -> dict:
    """Render 2D detector irradiance / coherent fringes / focal PSF + cross-sections."""
    fig = _new_figure(figsize=(10.5, 4.6), dpi=150)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    _draw_detector_on_axes(ax1, ax2, trace_doc, detector_id=detector_id)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def render_performance(perf_doc: dict, out_path: str | Path) -> dict:
    """Render 4-panel sequential image-quality dashboard (Spot, OPD, MTF, Through-Focus)."""
    fig = _new_figure(figsize=(11.5, 8.5), dpi=150)
    ax_spot = fig.add_subplot(2, 2, 1)
    ax_opd = fig.add_subplot(2, 2, 2)
    ax_mtf = fig.add_subplot(2, 2, 3)
    ax_tf = fig.add_subplot(2, 2, 4)

    analyses = perf_doc.get('analyses', [])
    colors = ['#38bdf8', '#fb923c', '#4ade80', '#e879f9', '#fde047']

    # 1) Spot Diagram
    _style_ax(ax_spot, 'Spot Diagram (Relative to Centroid)', 'du (um)', 'dv (um)')
    for idx, a in enumerate(analyses[:5]):
        pts = np.asarray(a.get('spot_xy_mm') or a.get('spot', {}).get('points_mm', []), dtype=float)
        cen = np.asarray(a.get('spot', {}).get('centroid_mm', [0.0, 0.0]), dtype=float)
        if len(pts):
            du_um = (pts[:, 0] - cen[0]) * 1e3
            dv_um = (pts[:, 1] - cen[1]) * 1e3
            lbl = f"{a['field_id']}@{a['wavelength_nm']:g}nm (RMS={a['spot']['rms_radius_mm']*1e3:.2f}um)"
            ax_spot.scatter(du_um, dv_um, s=7, color=colors[idx % len(colors)], alpha=0.75, label=lbl)
    if analyses:
        na = float(analyses[0].get('image_na', 0.0) or 0.0)
        lam_um = float(analyses[0].get('wavelength_nm', 550.0)) * 1e-3
        if na > 1e-5:
            airy_um = 0.61 * lam_um / na
            th = np.linspace(0, 2 * math.pi, 128)
            ax_spot.plot(airy_um * np.cos(th), airy_um * np.sin(th), color='#f8fafc', linestyle='--', linewidth=1.1, label=f'Airy R={airy_um:.2f}um')
        if ax_spot.has_data():
            ax_spot.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=7)
    ax_spot.set_aspect('equal', adjustable='datalim')

    # 2) Wavefront OPD Map (primary analysis)
    _style_ax(ax_opd, 'Exit-Pupil Wavefront OPD', 'Pupil x (mm)', 'Pupil y (mm)')
    if analyses:
        wf = analyses[0].get('wavefront', {})
        opd_vals = np.asarray(wf.get('opd_nm', []), dtype=float)
        valid_m = np.asarray(wf.get('valid', []), dtype=bool)
        pxy = np.asarray(wf.get('pupil_xy_mm', []), dtype=float)
        if len(opd_vals) and len(pxy) == len(opd_vals) and valid_m.any():
            sc = ax_opd.scatter(pxy[valid_m, 0], pxy[valid_m, 1], c=opd_vals[valid_m], cmap='RdBu_r', s=20)
            cb = fig.colorbar(sc, ax=ax_opd, fraction=0.046, pad=0.04)
            cb.ax.tick_params(colors='#cbd5e1', labelsize=7.5)
            ax_opd.set_aspect('equal', adjustable='datalim')
            ax_opd.set_title(f"Wavefront OPD (RMS={wf.get('rms_nm', 0):.2f} nm, PV={wf.get('pv_nm', 0):.2f} nm)", color='#f8fafc', fontsize=9.5, fontweight='bold')

    # 3) MTF Curves
    _style_ax(ax_mtf, 'Modulation Transfer Function (MTF)', 'Spatial Frequency (lp/mm)', 'Modulation')
    fields_list = perf_doc.get('fields', [])
    for idx, f_entry in enumerate(fields_list[:4]):
        col = colors[idx % len(colors)]
        mtf = f_entry.get('mtf', {})
        freqs = mtf.get('frequency_lp_mm') or mtf.get('frequencies_lp_mm', [])
        diff_t = mtf.get('diffraction_tangential') or mtf.get('geometric_tangential')
        diff_s = mtf.get('diffraction_sagittal') or mtf.get('geometric_sagittal')
        if freqs and diff_t:
            ax_mtf.plot(freqs, diff_t, color=col, linewidth=1.4, label=f"{f_entry['field_id']} T")
        if freqs and diff_s:
            ax_mtf.plot(freqs, diff_s, color=col, linewidth=1.2, linestyle='--', label=f"{f_entry['field_id']} S")
    ax_mtf.set_ylim(0.0, 1.05)
    if ax_mtf.lines:
        ax_mtf.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=7)

    # 4) Through-Focus MTF
    _style_ax(ax_tf, 'Through-Focus MTF Response', 'Defocus dz (mm)', 'Modulation')
    for idx, f_entry in enumerate(fields_list[:4]):
        tf = f_entry.get('through_focus', {})
        dz = tf.get('defocus_mm') or tf.get('offsets_mm') or []
        mtf_t = tf.get('diffraction_tangential') or tf.get('geometric_tangential')
        if dz and mtf_t and any(v is not None for v in mtf_t):
            y_vals = [np.nan if v is None else float(v) for v in mtf_t]
            ax_tf.plot(dz, y_vals, color=colors[idx % len(colors)], linewidth=1.4, label=f"{f_entry['field_id']} T @{tf.get('frequency_lp_mm', '')}lp/mm")
    if ax_tf.lines:
        ax_tf.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=7)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def render_wave(wave_doc: dict, out_path: str | Path) -> dict:
    """Render scalar / ASR wave intensity, wrapped phase, and central slices."""
    g = wave_doc['grid']
    nx, ny = int(g['nx']), int(g['ny'])
    dx, dy = float(g['dx_mm']), float(g['dy_mm'])
    fld = wave_doc.get('field')
    if not fld:
        raise ValueError('Wave result has no field array; run wave with detail="field"')
    U = (np.asarray(fld['re'], dtype=float) + 1j * np.asarray(fld['im'], dtype=float)).reshape(ny, nx)
    I = np.abs(U) ** 2
    phs = np.angle(U)
    ext = [-0.5 * nx * dx, 0.5 * nx * dx, -0.5 * ny * dy, 0.5 * ny * dy]

    fig = _new_figure(figsize=(13.0, 4.3), dpi=150)
    ax_i = fig.add_subplot(1, 3, 1)
    ax_p = fig.add_subplot(1, 3, 2)
    ax_s = fig.add_subplot(1, 3, 3)

    im1 = ax_i.imshow(I, origin='lower', extent=ext, cmap='inferno', aspect='equal')
    fig.colorbar(im1, ax=ax_i, fraction=0.046, pad=0.04).ax.tick_params(colors='#cbd5e1', labelsize=7.5)
    _style_ax(ax_i, f"Wave Intensity (P={wave_doc['metrics']['power']:.4g})", 'u (mm)', 'v (mm)')

    mask_sig = I >= float(np.max(I)) * 1e-4
    phs_masked = np.where(mask_sig, phs, np.nan)
    im2 = ax_p.imshow(phs_masked, origin='lower', extent=ext, cmap='twilight', vmin=-math.pi, vmax=math.pi, aspect='equal')
    fig.colorbar(im2, ax=ax_p, fraction=0.046, pad=0.04).ax.tick_params(colors='#cbd5e1', labelsize=7.5)
    _style_ax(ax_p, 'Wrapped Phase (rad)', 'u (mm)', 'v (mm)')

    u_ax = (np.arange(nx) - 0.5 * nx) * dx
    v_ax = (np.arange(ny) - 0.5 * ny) * dy
    _style_ax(ax_s, 'Central Intensity Slices', 'u / v (mm)', 'Irradiance')
    ax_s.plot(u_ax, I[ny // 2, :], color='#38bdf8', linewidth=1.4, label='u-slice (v=0)')
    ax_s.plot(v_ax, I[:, nx // 2], color='#fb923c', linewidth=1.2, linestyle='--', label='v-slice (u=0)')
    ax_s.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=7.5)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def render_system_dashboard(model: dict, trace_doc: dict, out_path: str | Path, perf_doc: dict | None = None) -> dict:
    """Render an all-in-one system overview dashboard PNG (Layout + Monitors/Detectors + Budget/Metrics)."""
    detectors = [
        d for d in trace_doc.get('detectors', [])
        if d.get('count', 0) > 0 or any(r.get('detector_id') == d['id'] for r in trace_doc.get('interference', []))
    ]
    if not detectors:
        detectors = trace_doc.get('detectors', [])[:1]
    # Order detectors along the element list (input -> intermediate monitors -> output)
    order_map = {e['id']: i for i, e in enumerate(model.get('elements', []))}
    detectors.sort(key=lambda d: order_map.get(d['id'], 999))
    shown_dets = detectors[:3]
    n_det = max(len(shown_dets), 1)

    if n_det == 1:
        fig = _new_figure(figsize=(13.5, 8.6), dpi=150)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.05, 1.0], hspace=0.32, wspace=0.26)
        ax_layout = fig.add_subplot(gs[0, 0])
        ax_info = fig.add_subplot(gs[0, 1])
        ax_det_pairs = [(fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))]
    else:
        # Multi-detector clean 3-row stack: Row 0 = Layout + Audit; Row 1 = 2D Maps; Row 2 = Centroid Slices
        fig = _new_figure(figsize=(15.0, 11.4), dpi=150)
        gs = fig.add_gridspec(3, n_det * 3, height_ratios=[1.22, 1.05, 0.72], hspace=0.40, wspace=0.58)
        split_c = n_det * 2
        ax_layout = fig.add_subplot(gs[0, :split_c])
        ax_info = fig.add_subplot(gs[0, split_c:])
        ax_det_pairs = [
            (fig.add_subplot(gs[1, i * 3:(i + 1) * 3]), fig.add_subplot(gs[2, i * 3:(i + 1) * 3]))
            for i in range(n_det)
        ]

    _draw_layout_on_ax(ax_layout, model, trace_doc)

    _style_ax(ax_info, 'System Audit & Diagnostics')
    ax_info.set_xticks([])
    ax_info.set_yticks([])
    b = trace_doc.get('budget', {})
    launched = float(b.get('launched', 0.0) or 1.0)
    detected = float(b.get('detected', 0.0))
    refl = float(b.get('untraced_reflection', 0.0))
    absorbed = float(b.get('absorbed', 0.0))
    escaped = float(b.get('escaped', 0.0))
    m_name = str(model.get('name', model.get('id', 'System')))
    if len(m_name) > 34:
        m_name = m_name[:31] + '...'
    lines = [
        f"Model:  {m_name}",
        f"Mode:   {trace_doc.get('mode', model.get('mode', 'auto'))}",
        f"Rays:   {trace_doc.get('counts', {}).get('released', 0)} launched, {trace_doc.get('counts', {}).get('received', 0)} hits",
        f"Power:  det={detected:.4g} ({100*detected/max(launched,1e-30):.1f}%)",
        f"        refl={refl:.4g}, abs={absorbed:.4g}, esc={escaped:.4g}",
    ]
    inter_by_det = {r['detector_id']: r for r in trace_doc.get('interference', [])}
    for d in shown_dets:
        r = inter_by_det.get(d['id'])
        if not r:
            continue
        ops = [c['operator'] for c in r.get('channel_operators', [])]
        op_str = ops[0] if ops else r.get('spatial_coherence', '')
        op_short = op_str.replace('semi_analytical_focus', 'sa_focus').replace('geometric_tube_3d', 'geom_3d')
        maslov = r.get('channel_operators', [{}])[0].get('upstream_maslov', 0) if r.get('channel_operators') else 0
        m_tag = f" M={maslov}" if maslov else ''
        lines.append(f"{d['id']}: {op_short}{m_tag} P={r['coherent_total_power']:.4g}")
    if perf_doc and perf_doc.get('analyses'):
        a0 = perf_doc['analyses'][0]
        na0 = float(a0.get('image_na', 0.0) or 0.0)
        rms_um = a0['spot']['rms_radius_mm'] * 1e3
        if na0 < 0.005 and rms_um > 500.0:
            lines.append("Output: Collimated / Afocal beam")
        else:
            lines.append(f"SeqIQ:  RMS={rms_um:.2f}um, OPD={a0['wavefront']['rms_nm']:.1f}nm")
    ax_info.text(
        0.05, 0.94, '\n'.join(lines),
        transform=ax_info.transAxes, va='top', ha='left',
        color='#e2e8f0', fontsize=8.0, family='monospace',
        linespacing=1.48, clip_on=True,
    )

    for d, (ax_d, ax_p) in zip(shown_dets, ax_det_pairs):
        _draw_detector_on_axes(ax_d, ax_p, trace_doc, detector_id=d['id'], compact=(n_det > 1))

    fig.subplots_adjust(left=0.06, right=0.97, top=0.95, bottom=0.06)
    return _save_fig(fig, out_path)


def planned_render_paths(doc: dict, out_target: str | Path, *, detector_id: str | None = None) -> list[Path]:
    """Return every output file path that render_any() will create for `doc` and `out_target`."""
    schema = doc.get('schema', '')
    p = Path(out_target)
    is_dir = p.suffix.lower() not in ('.png', '.svg', '.pdf', '.jpg')
    if schema == 'ope-optical-trace-v1':
        if is_dir:
            paths: list[Path] = []
            if 'model' in doc:
                paths.append(p / 'dashboard.png')
                paths.append(p / 'layout.png')
            dets = [detector_id] if detector_id else [d['id'] for d in doc.get('detectors', [])]
            for did in dets:
                paths.append(p / f'detector_{did}.png')
            return paths
        return [p]
    if schema == 'ope-performance-v1':
        return [(p / 'performance.png') if is_dir else p]
    if schema == 'ope-wave-result-v1':
        return [(p / 'wave_field.png') if is_dir else p]
    return [(p / 'layout.png') if is_dir else p]


def render_any(
    doc: dict,
    out_target: str | Path,
    *,
    detector_id: str | None = None,
    projection: str = 'auto',
    overwrite: bool = True,
) -> list[dict]:
    """Dispatch any OPE model or result document to the appropriate visual plot(s)."""
    planned = planned_render_paths(doc, out_target, detector_id=detector_id)
    if not overwrite:
        existing = [fp for fp in planned if fp.exists()]
        if existing:
            raise FileExistsError(
                'Output file(s) already exist; pass force=true / --force or choose a new path: '
                + ', '.join(str(x) for x in existing)
            )
    schema = doc.get('schema', '')
    p = Path(out_target)
    is_dir = p.suffix.lower() not in ('.png', '.svg', '.pdf', '.jpg')
    outputs = []
    if schema == 'ope-optical-trace-v1':
        if is_dir:
            p.mkdir(parents=True, exist_ok=True)
            if 'model' in doc:
                outputs.append(render_system_dashboard(doc['model'], doc, p / 'dashboard.png'))
                outputs.append(render_layout(doc['model'], doc, p / 'layout.png', projection=projection))
            dets = [detector_id] if detector_id else [d['id'] for d in doc.get('detectors', [])]
            for did in dets:
                outputs.append(render_detector(doc, p / f'detector_{did}.png', detector_id=did))
        else:
            if detector_id:
                outputs.append(render_detector(doc, p, detector_id=detector_id))
            elif 'model' in doc:
                outputs.append(render_system_dashboard(doc['model'], doc, p))
            else:
                outputs.append(render_detector(doc, p))
    elif schema == 'ope-performance-v1':
        target = (p / 'performance.png') if is_dir else p
        outputs.append(render_performance(doc, target))
    elif schema == 'ope-wave-result-v1':
        target = (p / 'wave_field.png') if is_dir else p
        outputs.append(render_wave(doc, target))
    else:
        # Assume model / project / scene -> render layout
        target = (p / 'layout.png') if is_dir else p
        outputs.append(render_layout(doc, None, target, projection=projection))
    return outputs
