"""High-level interferometry post-processing workflows (superposition, .npz archive, route remix, FTPSI)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


from .geometry_audit import load_model_or_zmx


def _save_interferometry_plot(plot_path: Path, *, kind: str, data: dict[str, Any], title: str = '', force: bool = False) -> dict[str, Any]:
    """Render a compact headless PNG for interferometry post-processing outputs (fringe map or FTPSI spectrum)."""
    p = Path(plot_path)
    if p.exists() and not force:
        raise FileExistsError(f'Output exists; pass force=true or choose a new path: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=130)
    if kind == 'fringe':
        img = np.asarray(data['intensity'], dtype=np.float64)
        u_mm = np.asarray(data['u_mm'], dtype=np.float64)
        v_mm = np.asarray(data['v_mm'], dtype=np.float64)
        valid = data.get('valid_mask')
        shown = np.where(np.asarray(valid, dtype=bool), img, np.nan) if valid is not None else img
        extent = [float(u_mm[0]), float(u_mm[-1]), float(v_mm[0]), float(v_mm[-1])] if (len(u_mm) >= 2 and len(v_mm) >= 2) else None
        im = ax.imshow(shown, origin='lower', extent=extent, aspect='auto', cmap='inferno')
        fig.colorbar(im, ax=ax, label='Intensity / Relative Power')
        ax.set_xlabel('u (mm)')
        ax.set_ylabel('v (mm)')
        ax.set_title(title or 'Interferogram')
    else:
        opl = np.asarray(data['opl_axis_mm'], dtype=np.float64)
        amp = np.asarray(data['spectrum_amplitude'], dtype=np.float64)
        ax.plot(opl, amp, lw=1.5, color='#1f77b4')
        for pk in (data.get('top_peaks') or [])[:5]:
            ax.axvline(float(pk['opl_mm']), color='#d62728', ls='--', lw=0.9, alpha=0.7)
        ax.set_xlabel('Round-Trip Cavity OPL (mm)')
        ax.set_ylabel('FTPSI Magnitude')
        ax.set_title(title or 'FTPSI Cavity OPL Spectrum')
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return dict(path=str(p.resolve()), bytes=p.stat().st_size)


def analyze_interferometry_tool(
    mode: str,
    *,
    input_path: str | Path | None = None,
    input_paths: list[str | Path] | None = None,
    configs: list[int] | None = None,
    amplitudes: list[float] | None = None,
    phase_offsets_rad: list[float] | None = None,
    detector_id: str | None = None,
    field_id: str | None = None,
    wavelength_nm: float | None = None,
    grid_size: int = 128,
    u_bounds_mm: list[float] | None = None,
    v_bounds_mm: list[float] | None = None,
    remove_mean_tilt: bool = False,
    samples_x: int | None = None,
    coherence: str = 'coherent',
    superposition_mode: str = 'auto',
    aperture_mode: str = 'intersection',
    analyzer_angles_deg: list[float] | None = None,
    jones_uv: list[list[float]] | None = None,
    include_routes: list[str | int] | None = None,
    exclude_routes: list[str | int] | None = None,
    route_weights: dict[str, float] | None = None,
    route_phases_rad: dict[str, float] | None = None,
    wavelength_index: int = 0,
    field_index: int = 0,
    max_routes: int = 16,
    wavelength_sweep_nm: list[float] | None = None,
    zero_pad_factor: int = 8,
    top_peaks: int = 5,
    agf_dir: str | Path | None = None,
    engine: str = 'auto',
    out_path: str | Path | None = None,
    out_plot_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Unified high-level post-processing interferometry entry point for CLI and MCP agents.

    Keeps post-processing strictly decoupled from the ray-tracing engine while exposing:
      - `sequential_superposition`: coherent superposition of multi-config `.zmx` or sequential trace results on a shared (u, v) plane (defaults to `superposition_mode='auto'` so traced complex fields automatically retain grating/polarization phase)
      - `export_npz`: export exact sub-pixel quadrature complex-field `.npz` archive from a trace JSON or model/.zmx
      - `remix_routes`: zero-retrace route filtering and coating amplitude/phase remix on an `.npz` archive
      - `route_overlap`: multi-arm complex overlap Gram matrix Gamma_ij, spatial/polarization/phase mismatch breakdown, and multi-angle virtual analyzer readouts on an `.npz` archive (exact same quadrature measure as live & remix!)
      - `route_evolution`: step-by-step surface position, deflection, OPL, weight, phase, and local transverse Stokes evolution along detected routes
      - `ftpsi_spectrum`: Fourier-Transform Phase-Shifting Interferometry (FTPSI) cavity OPL spectrum from `.npz`, JSON stack, or multi-config `.zmx` sweep
    """
    from .api import execute
    from .api_cli import write as atomic_write
    from .interferometry import (
        analyze_interferogram,
        analyze_route_overlap,
        combine_sequential_wavefronts,
        export_interference_npz,
        ftpsi_cavity_spectrum,
        load_interference_npz,
        select_routes_and_remix,
        summarize_archive,
    )
    from .postprocess import inspect_route_evolution

    m_key = str(mode).strip().lower()
    valid_modes = ('sequential_superposition', 'export_npz', 'remix_routes', 'route_overlap', 'route_evolution', 'ftpsi_spectrum')
    if m_key not in valid_modes:
        raise ValueError(f'Unsupported interferometry mode {mode!r}; choose from {valid_modes}')

    # Upfront overwrite protection before running any computation
    for target_p in (out_path, out_plot_path):
        if target_p is not None and Path(target_p).exists() and not force:
            raise FileExistsError(f'Output exists; pass force=true or choose a new path: {target_p}')

    def _trace_seq_docs():
        docs = []
        source_labels = []
        if input_paths:
            for ip in input_paths:
                p = Path(ip)
                if p.suffix.lower() == '.zmx':
                    mod = load_model_or_zmx(p, agf_dir=agf_dir, engine=engine)
                    if samples_x is not None and mod.get('illumination', {}).get('sampling') != 'hexapolar':
                        mod['illumination']['samples_x'] = int(samples_x)
                        mod['illumination']['samples_y'] = int(samples_x)
                    tr_opts = {'detail': 'hits'}
                    if jones_uv is not None:
                        tr_opts['jones_uv'] = jones_uv
                    docs.append(execute('trace', mod, tr_opts))
                else:
                    raw = json.loads(p.read_text(encoding='utf-8-sig'))
                    if isinstance(raw, dict) and raw.get('hits') and not raw.get('elements'):
                        docs.append(raw)
                    else:
                        if samples_x is not None and raw.get('illumination', {}).get('sampling') != 'hexapolar':
                            raw = copy.deepcopy(raw)
                            raw['illumination']['samples_x'] = int(samples_x)
                            raw['illumination']['samples_y'] = int(samples_x)
                        tr_opts = {'detail': 'hits'}
                        if jones_uv is not None:
                            tr_opts['jones_uv'] = jones_uv
                        docs.append(execute('trace', raw, tr_opts))
                source_labels.append(p.name)
            return docs, source_labels
        if input_path is None:
            raise ValueError(f'{m_key} requires input_path (.zmx) or input_paths ([...])')
        p = Path(input_path)
        if p.suffix.lower() != '.zmx':
            raise ValueError(f'{m_key} with single input_path expects a multi-config .zmx file (or pass input_paths with >=2 files)')
        from .zemax_file import inspect_zmx_configs
        info = inspect_zmx_configs(p)
        cfg_list = [int(c) for c in configs] if configs else list(range(1, max(1, int(info['total_configs'])) + 1))
        if len(cfg_list) < 2:
            raise ValueError(f'Multi-config superposition requires >=2 configs (got {cfg_list})')
        for c in cfg_list:
            mod = load_model_or_zmx(p, config=c, agf_dir=agf_dir, engine=engine)
            if samples_x is not None and mod.get('illumination', {}).get('sampling') != 'hexapolar':
                mod['illumination']['samples_x'] = int(samples_x)
                mod['illumination']['samples_y'] = int(samples_x)
            docs.append(execute('trace', mod, {'detail': 'hits'}))
            source_labels.append(f'{p.name}#cfg{c}')
        return docs, source_labels

    if m_key == 'sequential_superposition':
        docs, labels = _trace_seq_docs()
        sup = combine_sequential_wavefronts(
            docs,
            amplitudes=amplitudes,
            phase_offsets_rad=phase_offsets_rad,
            detector_id=detector_id,
            field_id=field_id,
            wavelength_nm=wavelength_nm,
            grid_size=int(grid_size),
            u_bounds_mm=tuple(u_bounds_mm) if u_bounds_mm is not None else None,
            v_bounds_mm=tuple(v_bounds_mm) if v_bounds_mm is not None else None,
            remove_mean_tilt=bool(remove_mean_tilt),
            mode=superposition_mode,
            aperture_mode=aperture_mode,
            analyzer_angles_deg=analyzer_angles_deg,
        )
        modes_compact = []
        for pm in sup.get('per_mode', []):
            entry = {k: v for k, v in pm.items() if k not in ('intensity', 'valid_mask', 'common_mask', 'field_vector', 'stokes')}
            if isinstance(entry.get('interferogram'), dict):
                entry['interferogram'] = {k: v for k, v in entry['interferogram'].items() if k != 'wrapped_phase_rad'}
            modes_compact.append(entry)
        summary = dict(
            schema='ope-interferometry-sequential-superposition-v1',
            mode=m_key,
            superposition_mode=sup.get('mode', 'opl'),
            phase_source=sup.get('phase_source', 'opl_only'),
            aperture_mode=sup.get('aperture_mode', 'intersection'),
            warnings=sup.get('warnings', []),
            sources=labels,
            configs_count=sup['configs_count'],
            amplitudes=sup['amplitudes'],
            phase_offsets_rad=sup['phase_offsets_rad'],
            grid_size=int(len(sup['u_mm'])),
            u_span_mm=[float(sup['u_mm'][0]), float(sup['u_mm'][-1])],
            v_span_mm=[float(sup['v_mm'][0]), float(sup['v_mm'][-1])],
            wavelengths_nm=sup['wavelengths_nm'],
            per_mode=modes_compact,
            incoherent_summary=sup.get('incoherent_summary'),
        )
        if out_plot_path is not None:
            plot_img = sup['incoherent_combined_intensity']
            plot_mask = sup['incoherent_valid_mask']
            if sup.get('per_mode') and sup['per_mode'][0].get('intensity') is not None and len(sup['per_mode']) == 1:
                plot_img = sup['per_mode'][0]['intensity']
                plot_mask = sup['per_mode'][0]['valid_mask']
            summary['plot'] = _save_interferometry_plot(
                Path(out_plot_path),
                kind='fringe',
                data=dict(intensity=plot_img, valid_mask=plot_mask, u_mm=sup['u_mm'], v_mm=sup['v_mm']),
                title=f'Sequential Wavefront Superposition ({len(labels)} configs)',
                force=force,
            )
        if out_path is not None:
            out_p = Path(out_path)
            if out_p.suffix.lower() == '.npz':
                out_p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out_p,
                    u_mm=sup['u_mm'],
                    v_mm=sup['v_mm'],
                    wavelengths_nm=np.asarray(sup['wavelengths_nm'], dtype=np.float64),
                    wavelength_intensity_stack=sup['wavelength_intensity_stack'],
                    incoherent_combined_intensity=sup['incoherent_combined_intensity'],
                    incoherent_valid_mask=sup['incoherent_valid_mask'],
                    metadata_json=np.asarray(json.dumps(summary, ensure_ascii=True)),
                )
                summary['written'] = dict(path=str(out_p.resolve()), bytes=out_p.stat().st_size)
            else:
                summary['written'] = atomic_write(str(out_p), json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False) + '\n', force)
        return summary

    if m_key == 'export_npz':
        if input_path is None:
            raise ValueError('export_npz requires input_path (model .ope.json, .zmx, or coherent trace result .json)')
        if out_path is None:
            raise ValueError('export_npz requires out_path (.npz)')

        def _prep_model_for_npz(doc_m):
            m_copy = copy.deepcopy(doc_m)
            t_opts = m_copy.setdefault('analysis', {}).setdefault('trace_options', {})
            t_opts['spatial_coherence'] = coherence
            t_opts.setdefault('jones_uv', [[1.0, 0.0], [0.0, 0.0]])
            return m_copy

        p = Path(input_path)
        if p.suffix.lower() == '.zmx':
            model_doc = load_model_or_zmx(p, config=int(configs[0]) if configs else None, agf_dir=agf_dir, engine=engine)
            target_doc = _prep_model_for_npz(model_doc)
        else:
            raw = json.loads(p.read_text(encoding='utf-8-sig'))
            if isinstance(raw, dict) and raw.get('schema') == 'ope-optical-trace-v1':
                target_doc = raw
            else:
                target_doc = _prep_model_for_npz(raw)
        blob = export_interference_npz(target_doc, detector_id=detector_id)
        written = atomic_write(str(out_path), blob, force)
        arch = load_interference_npz(written['path'])
        rep = summarize_archive(arch)
        return dict(
            schema='ope-interferometry-export-npz-v1',
            mode=m_key,
            written=written,
            archive_summary=rep,
        )

    if m_key == 'remix_routes':
        if input_path is None:
            raise ValueError('remix_routes requires input_path (.npz complex-field archive)')
        if Path(input_path).suffix.lower() != '.npz':
            raise ValueError(
                f"remix_routes expects a complex-field .npz archive produced by mode='export_npz' (got {Path(input_path).name!r})."
            )
        arch = load_interference_npz(input_path)
        rw = None
        if route_weights:
            rw = {int(k) if str(k).isdigit() else str(k): float(v) for k, v in route_weights.items()}
        rp = None
        if route_phases_rad:
            rp = {int(k) if str(k).isdigit() else str(k): float(v) for k, v in route_phases_rad.items()}
        remixed = select_routes_and_remix(
            arch,
            include_routes=include_routes,
            exclude_routes=exclude_routes,
            route_weights=rw,
            route_phases_rad=rp,
        )
        u_mm = arch['u_mm']
        v_mm = arch['v_mm']
        waves = arch['wavelengths_nm']
        valid_arr = remixed.get('valid_pixels', arch['valid_pixels'])
        per_wave = []
        for wi, lam in enumerate(waves):
            pp = remixed['pixel_power'][wi]
            ip = remixed['incoherent_power'][wi]
            vm = valid_arr[wi]
            stats = analyze_interferogram(pp, valid_mask=vm, u_mm=u_mm, v_mm=v_mm)
            per_wave.append(dict(
                wavelength_nm=float(lam),
                coherent_total_power=float(pp.sum()),
                incoherent_total_power=float(ip.sum()),
                **stats,
            ))
        summary = dict(
            schema='ope-interferometry-remix-routes-v1',
            mode=m_key,
            detector_id=arch['metadata'].get('detector_id'),
            quadrature_mode=remixed.get('quadrature_mode'),
            selected_routes=remixed['selected_routes'],
            total_routes=remixed['total_routes'],
            wavelength_analyses=per_wave,
        )
        if out_plot_path is not None and len(waves) >= 1:
            summary['plot'] = _save_interferometry_plot(
                Path(out_plot_path),
                kind='fringe',
                data=dict(intensity=remixed['pixel_power'][0], valid_mask=valid_arr[0], u_mm=u_mm, v_mm=v_mm),
                title=f"Remixed Interferogram ({len(remixed['selected_routes'])}/{remixed['total_routes']} routes, {float(waves[0]):g} nm)",
                force=force,
            )
        if out_path is not None:
            summary['written'] = atomic_write(str(out_path), json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False) + '\n', force)
        return summary

    if m_key == 'route_overlap':
        if input_path is None:
            raise ValueError('route_overlap requires input_path (.npz complex-field archive)')
        if Path(input_path).suffix.lower() != '.npz':
            raise ValueError(
                f"route_overlap expects a complex-field .npz archive produced by mode='export_npz' (got {Path(input_path).name!r})."
            )
        arch = load_interference_npz(input_path)
        fi_arg = (
            'all'
            if (field_index is None or (isinstance(field_index, str) and field_index.strip().lower() == 'all'))
            else int(field_index)
        )
        ov = analyze_route_overlap(
            arch,
            include_routes=include_routes,
            exclude_routes=exclude_routes,
            wavelength_index=int(wavelength_index),
            field_index=fi_arg,
            analyzer_angles_deg=analyzer_angles_deg,
        )
        summary = dict(
            schema='ope-interferometry-route-overlap-v1',
            mode=m_key,
            detector_id=arch['metadata'].get('detector_id'),
            **ov,
        )
        if out_path is not None:
            summary['written'] = atomic_write(str(out_path), json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False) + '\n', force)
        return summary

    if m_key == 'route_evolution':
        if input_path is None:
            raise ValueError('route_evolution requires input_path (trace result .json, model .ope.json, or .zmx)')
        p_ev = Path(input_path)
        if p_ev.suffix.lower() == '.zmx':
            mod = load_model_or_zmx(p_ev, agf_dir=agf_dir, engine=engine)
            tr_opts = {'detail': 'display', 'jones_uv': jones_uv if jones_uv is not None else [[1.0, 0.0], [0.0, 0.0]]}
            doc_ev = execute('trace', mod, tr_opts)
        else:
            raw_ev = json.loads(p_ev.read_text(encoding='utf-8-sig'))
            if isinstance(raw_ev, dict) and raw_ev.get('schema') == 'ope-optical-trace-v1':
                doc_ev = raw_ev
            else:
                tr_opts = {'detail': 'display', 'jones_uv': jones_uv if jones_uv is not None else [[1.0, 0.0], [0.0, 0.0]]}
                doc_ev = execute('trace', raw_ev, tr_opts)
        evo = inspect_route_evolution(doc_ev, detector_id=detector_id, field_id=field_id, wavelength_nm=wavelength_nm, top=int(max_routes))
        summary = dict(mode=m_key, **evo)
        if out_path is not None:
            summary['written'] = atomic_write(str(out_path), json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False) + '\n', force)
        return summary

    # m_key == 'ftpsi_spectrum'
    if input_path is None and not input_paths:
        raise ValueError('ftpsi_spectrum requires input_path (.npz archive, .ope.json model, JSON stack, or .zmx) or input_paths (split single-config .zmx list)')

    def _build_sweep_waves(ref_nm):
        if wavelength_sweep_nm is not None:
            if len(wavelength_sweep_nm) != 3:
                raise ValueError('wavelength_sweep_nm must be [start_nm, stop_nm, count]')
            w0, w1, cnt = float(wavelength_sweep_nm[0]), float(wavelength_sweep_nm[1]), int(round(wavelength_sweep_nm[2]))
            if cnt < 4:
                raise ValueError('wavelength_sweep_nm count must be >= 4')
            sig_grid = np.linspace(1.0 / w1, 1.0 / w0, cnt, dtype=np.float64)
            return (1.0 / sig_grid)[::-1]
        sig_grid = np.linspace(1.0 / (ref_nm + 0.25), 1.0 / (ref_nm - 0.25), 64, dtype=np.float64)
        return (1.0 / sig_grid)[::-1]

    p = Path(input_path) if input_path is not None else None
    valid_mask = None
    if input_paths or (p is not None and p.suffix.lower() == '.zmx'):
        docs, _labels = _trace_seq_docs()
        w_ref = float(docs[0]['hits'][0]['wavelength_nm'])
        sweep_waves = _build_sweep_waves(w_ref)
        base_sup = combine_sequential_wavefronts(
            docs,
            amplitudes=amplitudes,
            phase_offsets_rad=phase_offsets_rad,
            detector_id=detector_id,
            field_id=field_id,
            wavelength_nm=wavelength_nm,
            grid_size=min(int(grid_size), 48),
            u_bounds_mm=tuple(u_bounds_mm) if u_bounds_mm is not None else None,
            v_bounds_mm=tuple(v_bounds_mm) if v_bounds_mm is not None else None,
            remove_mean_tilt=False,
        )
        pm0 = next((m for m in base_sup['per_mode'] if m.get('valid_pixels', 0) > 0), None)
        if pm0 is None:
            raise ValueError('No overlapping valid pixels across configs for FTPSI spectrum')
        mean_opls = np.asarray(pm0['mean_opl_mm'], dtype=np.float64)
        amps_v = np.asarray(base_sup['amplitudes'], dtype=np.float64)
        phs_v = np.asarray(base_sup['phase_offsets_rad'], dtype=np.float64)
        waves_arr = sweep_waves
        lam_mm = waves_arr[:, None] * 1e-6
        cyc = mean_opls[None, :] / lam_mm
        frac = cyc - np.floor(cyc)
        field = np.sum(amps_v[None, :] * np.exp(1j * (2.0 * math.pi * frac + phs_v[None, :])), axis=1)
        stack_arr = np.abs(field) ** 2
    elif p.suffix.lower() == '.npz':
        with np.load(p, allow_pickle=False) as z:
            if 'wavelength_intensity_stack' in z:
                waves_arr = z['wavelengths_nm'].astype(np.float64)
                stack_arr = z['wavelength_intensity_stack'].astype(np.float64)
                valid_mask = z['incoherent_valid_mask'].astype(bool) if 'incoherent_valid_mask' in z else None
            else:
                arch = load_interference_npz(p)
                waves_arr = arch['wavelengths_nm']
                stack_arr = arch['pixel_power']
                valid_mask = np.all(arch['valid_pixels'], axis=0) if arch['valid_pixels'].ndim == 3 else arch['valid_pixels']
    else:
        raw = json.loads(p.read_text(encoding='utf-8-sig'))
        if 'wavelength_intensity_stack' in raw and 'wavelengths_nm' in raw:
            waves_arr = np.asarray(raw['wavelengths_nm'], dtype=np.float64)
            stack_arr = np.asarray(raw['wavelength_intensity_stack'], dtype=np.float64)
            if 'valid_mask' in raw and raw['valid_mask'] is not None:
                valid_mask = np.asarray(raw['valid_mask'], dtype=bool)
        elif raw.get('schema') == 'ope-optical-model-v1' or 'elements' in raw:
            import io as _io
            from .optical_model import normalize as _norm_model, project_model as _proj_model
            target_doc = _norm_model(_proj_model(raw))
            t_opts = target_doc.setdefault('analysis', {}).setdefault('trace_options', {})
            t_opts['spatial_coherence'] = coherence
            t_opts.setdefault('jones_uv', [[1.0, 0.0], [0.0, 0.0]])
            w_ref = float(wavelength_nm) if wavelength_nm is not None else float(target_doc['illumination'].get('lambda_nm', 632.8))
            sweep_waves = _build_sweep_waves(w_ref)
            if field_id is not None:
                f_keep = [f for f in target_doc['illumination'].get('fields', []) if f.get('id') == field_id]
                if not f_keep:
                    raise ValueError(f'Unknown field_id {field_id!r} in model for ftpsi_spectrum')
                target_doc['illumination']['fields'] = f_keep
            elif len(target_doc['illumination'].get('fields', [])) > 1:
                target_doc['illumination']['fields'] = [target_doc['illumination']['fields'][0]]
            if samples_x is not None:
                target_doc['illumination']['samples_x'] = int(samples_x)
                target_doc['illumination']['samples_y'] = int(samples_x)
            # Trace dispersive coherent sweep in chunks (respecting LIMITS['wavelengths'] and keeping memory bounded)
            from .illumination import LIMITS as _ILLUM_LIMITS
            chunk_size = max(1, int(_ILLUM_LIMITS.get('wavelengths', 8)))
            base_mp = int(target_doc['tracing'].get('max_paths', 80000))
            chunk_waves = []
            chunk_stacks = []
            chunk_masks = []
            for start_i in range(0, len(sweep_waves), chunk_size):
                sub_w = sweep_waves[start_i:start_i + chunk_size]
                sub_doc = copy.deepcopy(target_doc)
                sub_doc['illumination']['lambda_nm'] = float(sub_w[0])
                sub_doc['illumination']['wavelengths_nm'] = [float(w) for w in sub_w]
                sub_doc['illumination']['wavelength_weights'] = [1.0] * len(sub_w)
                sub_doc['tracing']['max_paths'] = max(base_mp, len(sub_w) * 4000)
                blob = export_interference_npz(sub_doc, detector_id=detector_id)
                arch = load_interference_npz(_io.BytesIO(blob))
                chunk_waves.append(arch['wavelengths_nm'])
                chunk_stacks.append(arch['pixel_power'])
                vm_sub = np.all(arch['valid_pixels'], axis=0) if arch['valid_pixels'].ndim == 3 else arch['valid_pixels']
                chunk_masks.append(vm_sub)
            waves_arr = np.concatenate(chunk_waves, axis=0)
            stack_arr = np.concatenate(chunk_stacks, axis=0)
            valid_mask = np.logical_and.reduce(chunk_masks) if len(chunk_masks) > 1 else chunk_masks[0]
        else:
            raise ValueError(
                'ftpsi_spectrum JSON input must either contain {"wavelengths_nm", "wavelength_intensity_stack"} or be an OPE optical model (.ope.json).'
            )

    ft = ftpsi_cavity_spectrum(
        waves_arr,
        stack_arr,
        valid_mask=valid_mask,
        zero_pad_factor=int(zero_pad_factor),
        top_peaks=int(top_peaks),
    )
    summary = dict(
        schema='ope-interferometry-ftpsi-v1',
        mode=m_key,
        wavelength_count=ft['wavelength_count'],
        wavelength_range_nm=[float(np.min(waves_arr)), float(np.max(waves_arr))],
        wavenumber_step_inv_mm=ft['wavenumber_step_inv_mm'],
        nyquist_opl_mm=ft['nyquist_opl_mm'],
        top_peaks=ft['top_peaks'],
    )
    if out_plot_path is not None:
        summary['plot'] = _save_interferometry_plot(
            Path(out_plot_path),
            kind='ftpsi',
            data=ft,
            title=f'FTPSI Cavity OPL Spectrum ({ft["wavelength_count"]} waves)',
            force=force,
        )
    if out_path is not None:
        summary['written'] = atomic_write(str(out_path), json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False) + '\n', force)
    return summary
