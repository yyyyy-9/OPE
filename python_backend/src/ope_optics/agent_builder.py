"""Semantic 3D optical system construction, chief-ray alignment, auto-focus, and templates."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


_COMMON_MATERIALS: dict[str, dict[str, Any]] = {
    'n-bk7': dict(id='bk7', name='N-BK7', model='constant', index=1.5168),
    'bk7': dict(id='bk7', name='N-BK7', model='constant', index=1.5168),
    'fused_silica': dict(id='fused_silica', name='Fused Silica', model='constant', index=1.4585),
    'fusedsilica': dict(id='fused_silica', name='Fused Silica', model='constant', index=1.4585),
    'sio2': dict(id='fused_silica', name='Fused Silica', model='constant', index=1.4585),
    'caf2': dict(id='caf2', name='CaF2', model='constant', index=1.4338),
    'sf11': dict(id='sf11', name='N-SF11', model='constant', index=1.7847),
    'mgf2': dict(id='mgf2', name='MgF2', model='constant', index=1.3777),
    'calcite': dict(id='calcite', name='Calcite', model='birefringent', index=1.6584, no=1.6584, ne=1.4864, optic_axis=[1.0, 0.0, 1.0], optic_axis_frame='local'),
    'quartz': dict(id='quartz', name='Crystal Quartz', model='birefringent', index=1.54425, no=1.54425, ne=1.55336, optic_axis=[1.0, 0.0, 0.0], optic_axis_frame='local'),
}


def _clean_float(val: float) -> float:
    v = float(val)
    return 0.0 if abs(v) < 1e-12 else round(v, 9)


def _rotation_matrix_to_active_deg(R: np.ndarray) -> list[float]:
    """Invert OPE active rotation R = Rz(z) @ Ry(y) @ Rx(x) back to [Rx_deg, Ry_deg, Rz_deg]."""
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    y = math.asin(sy)
    cy = math.cos(y)
    if abs(cy) > 1e-8:
        x = math.atan2(float(R[2, 1]), float(R[2, 2]))
        z = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        z = 0.0
        if R[2, 0] < 0.0:
            x = math.atan2(float(R[0, 1]), float(R[1, 1]))
        else:
            x = math.atan2(float(-R[0, 1]), float(R[1, 1]))
    return [_clean_float(math.degrees(x)), _clean_float(math.degrees(y)), _clean_float(math.degrees(z))]


def _aligned_rotation_deg(k_dir: np.ndarray, tilt_deg: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0)) -> list[float]:
    """Build OPE active [Rx, Ry, Rz] deg aligning local +n to k_dir, then applying relative tilt_deg."""
    from .models import rotation_xyz

    n = np.asarray(k_dir, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    if n_norm <= 1e-15:
        n = np.array([0.0, 0.0, 1.0])
    else:
        n = n / n_norm

    if abs(float(n[1])) < 0.99:
        u = np.cross(np.array([0.0, 1.0, 0.0]), n)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
    else:
        u = np.array([1.0, 0.0, 0.0])
        v = np.cross(n, u)
        v /= np.linalg.norm(v)
        u = np.cross(v, n)

    R_base = np.column_stack((u, v, n))
    t = [float(x) for x in tilt_deg]
    R = R_base @ rotation_xyz(t) if any(abs(x) > 1e-12 for x in t) else R_base
    return _rotation_matrix_to_active_deg(R)


def _source_chief_ray(model: dict) -> tuple[np.ndarray, np.ndarray]:
    from .models import rotation_xyz

    src = model['illumination']
    p0 = np.asarray(src.get('position') if src.get('position') is not None else src.get('position_mm', [0.0, 0.0, 0.0]), dtype=np.float64)
    rot = rotation_xyz(src.get('rotation') if src.get('rotation') is not None else src.get('rotation_deg', [0.0, 0.0, 0.0]))
    k0 = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fields = src.get('fields') or []
    if fields:
        f0 = fields[0]
        p0 = p0 + np.asarray(f0.get('offset_mm', [0.0, 0.0, 0.0]), dtype=np.float64)
        tilt = f0.get('tilt_deg', [0.0, 0.0])
        if any(abs(float(x)) > 1e-12 for x in tilt):
            k0 = rot @ rotation_xyz([float(tilt[0]), float(tilt[1]), float(f0.get('roll_deg', 0.0))]) @ np.array([0.0, 0.0, 1.0])
    k0 = k0 / max(float(np.linalg.norm(k0)), 1e-15)
    return p0, k0


def _probe_chief_ray(model: dict, *, after_id: str | None = None, branch: str = 'primary', ignore_detectors: bool = False) -> dict[str, Any]:
    """Trace a single on-axis chief ray to discover actual 3D exit pose after upstream optics."""
    from .optical_model import normalize as normalize_model, project_model
    from .propagation import trace_model

    base = project_model(model)
    if after_id in ('SOURCE', 'source') or not base.get('elements'):
        p_src, k_src = _source_chief_ray(base)
        return dict(
            position_mm=p_src.tolist(),
            direction=k_src.tolist(),
            last_surface_id='SOURCE',
            last_element_id='SOURCE',
            hit_after=True,
            termination='source',
            events=[],
        )

    base = normalize_model(base)
    p_src, k_src = _source_chief_ray(base)

    probe = copy.deepcopy(base)
    # Single-ray chief probe
    lam0 = float((probe['illumination'].get('wavelengths_nm') or [probe['illumination'].get('lambda_nm', 550.0)])[0])
    # Layout probes follow the nominal field axis, independent of source quadrature.
    if probe['illumination'].pop('extended', None) is not None:
        probe['illumination'].update(divergence_x_mrad=0., divergence_y_mrad=0.)
    probe['illumination'].update(
        sampling='grid',
        samples_x=1,
        samples_y=1,
        divergence_x_mrad=0.0,
        divergence_y_mrad=0.0,
        wavelength_count=1,
        lambda_nm=lam0,
        wavelengths_nm=[lam0],
        wavelength_weights=[1.0],
    )
    if probe['illumination'].get('fields'):
        probe['illumination']['fields'] = [probe['illumination']['fields'][0]]
    probe['tracing']['fresnel_split'] = False
    probe['tracing']['max_paths'] = 256

    elems = probe['elements']
    if after_id is not None:
        idx = next((i for i, e in enumerate(elems) if e['id'] == after_id), None)
        if idx is None:
            avail = [e['id'] for e in elems]
            raise ValueError(f'No element with id {after_id!r}. Available: {avail} (or use "SOURCE").')
        # Keep elements up to and including after_id; make detector non-absorbing so exit direction stays intact
        kept = copy.deepcopy(elems[: idx + 1])
        if kept[-1]['type'] == 'detector':
            kept[-1]['parameters']['absorb'] = False
        probe['elements'] = kept
    elif ignore_detectors:
        for e in probe['elements']:
            if e['type'] == 'detector' or (e['type'] == 'interface' and e.get('parameters', {}).get('interaction', {}).get('kind') == 'detector'):
                e['enabled'] = False

    if not any(e.get('enabled', True) for e in probe['elements']):
        return dict(
            position_mm=p_src.tolist(),
            direction=k_src.tolist(),
            last_surface_id='SOURCE',
            last_element_id='SOURCE',
            hit_after=(after_id is None),
            termination='escaped',
            events=[],
        )

    probe = normalize_model(probe)
    # For single-ray probe, force non-sequential if sequential fails or has no detector
    if probe['mode'] == 'sequential' and not any(
        e['enabled'] and (e['type'] == 'detector' or (e['type'] == 'interface' and e['parameters']['interaction']['kind'] == 'detector'))
        for e in probe['elements']
    ):
        probe['mode'] = 'nonsequential'

    res = trace_model(probe, detail='full', spatial_coherence='independent')
    paths = res.get('paths', [])
    if not paths:
        return dict(
            position_mm=p_src.tolist(),
            direction=k_src.tolist(),
            last_surface_id='SOURCE',
            last_element_id='SOURCE',
            hit_after=False,
            termination='no_paths',
            events=[],
        )

    def _matches_branch(path_obj: dict) -> bool:
        if branch == 'primary' or not after_id:
            return True
        evs = [e for e in path_obj.get('events', []) if e.get('element_id') == after_id or str(e.get('surface_id', '')).startswith(after_id)]
        if not evs:
            return False
        inter = str(evs[-1].get('interaction', '')).lower()
        if branch.upper() == 'R':
            return ('split r' in inter) or ('reflect' in inter) or ('mirror' in inter) or ('tir' in inter)
        if branch.upper() == 'T':
            return ('split t' in inter) or ('snell' in inter) or ('trans' in inter)
        return True

    def _has_after(path_obj: dict) -> bool:
        if not after_id:
            return True
        return any(
            e.get('accepted', True) and (e.get('element_id') == after_id or e.get('surface_id') == after_id or str(e.get('surface_id', '')).startswith(after_id + '_'))
            for e in path_obj.get('events', [])
        )

    candidates = [p for p in paths if _has_after(p) and _matches_branch(p)]
    if not candidates:
        candidates = [p for p in paths if _has_after(p)] or paths
    if after_id is None and not ignore_detectors:
        best = max(
            candidates,
            key=lambda p: (
                p.get('termination') in ('detected', 'received') or any(e.get('interaction') == 'detector' and e.get('accepted', True) for e in p.get('events', [])),
                float(p.get('weight', 0.0)),
                len(p.get('events', [])),
            ),
        )
    else:
        best = max(candidates, key=lambda p: (float(p.get('weight', 0.0)), len(p.get('events', []))))

    evs = best.get('events', [])
    accepted_evs = [e for e in evs if e.get('accepted', True)]
    if after_id is not None:
        after_evs = [
            e for e in accepted_evs
            if e.get('element_id') == after_id or e.get('surface_id') == after_id or str(e.get('surface_id', '')).startswith(after_id + '_')
        ]
        if after_evs:
            ev = after_evs[-1]
            k_out = np.asarray(ev.get('direction_out', best.get('direction', k_src)), dtype=np.float64)
            k_out /= max(float(np.linalg.norm(k_out)), 1e-15)
            return dict(
                position_mm=[_clean_float(x) for x in ev['position_mm']],
                direction=[_clean_float(x) for x in k_out],
                last_surface_id=ev.get('surface_id'),
                last_element_id=ev.get('element_id'),
                hit_after=True,
                termination=best.get('termination', 'escaped'),
                events=evs,
            )

    if accepted_evs:
        ev = accepted_evs[-1]
        k_out = np.asarray(ev.get('direction_out', best.get('direction', k_src)), dtype=np.float64)
        k_out /= max(float(np.linalg.norm(k_out)), 1e-15)
        return dict(
            position_mm=[_clean_float(x) for x in ev['position_mm']],
            direction=[_clean_float(x) for x in k_out],
            last_surface_id=ev.get('surface_id'),
            last_element_id=ev.get('element_id'),
            hit_after=(after_id is None),
            termination=best.get('termination', 'escaped'),
            events=evs,
        )

    if best.get('segments') and best.get('valid', True):
        k_out = np.asarray(best.get('direction', k_src), dtype=np.float64)
        k_out /= max(float(np.linalg.norm(k_out)), 1e-15)
        return dict(
            position_mm=[_clean_float(x) for x in best.get('position_mm', p_src)],
            direction=[_clean_float(x) for x in k_out],
            last_surface_id=after_id or 'BIREFRINGENT_PATH',
            last_element_id=after_id or 'BIREFRINGENT_PATH',
            hit_after=True,
            termination=best.get('termination', 'escaped'),
            events=evs,
            segments=best.get('segments', []),
            hits_count=len(res.get('hits', [])),
        )

    return dict(
        position_mm=p_src.tolist(),
        direction=k_src.tolist(),
        last_surface_id=evs[-1].get('surface_id') if evs else 'SOURCE',
        last_element_id=evs[-1].get('element_id') if evs else 'SOURCE',
        hit_after=False,
        termination=best.get('termination', 'clipped_or_failed'),
        events=evs,
    )


def _ensure_material(model: dict, material: str | None, index: float | None, optic_axis: list[float] | None = None) -> tuple[str, float]:
    """Ensure a named or custom-index medium exists in model['media'] and return (medium_id, ref_index)."""
    media = model.setdefault('media', {})
    if index is not None:
        idx_val = float(index)
        mid = material if (material and material not in ('ambient',)) else f'glass_{str(round(idx_val, 4)).replace(".", "_")}'
        if mid not in media or media[mid].get('index') != idx_val:
            media[mid] = dict(name=f'{mid} n={idx_val:g}', model='constant', index=idx_val)
        return mid, idx_val

    mat_key = (material or 'N-BK7').strip()
    if mat_key in media:
        m = media[mat_key]
        return mat_key, float(m.get('index', m.get('no', 1.5)))

    low = mat_key.lower().replace(' ', '_')
    if low in _COMMON_MATERIALS:
        spec = copy.deepcopy(_COMMON_MATERIALS[low])
        mid = spec.pop('id')
        if optic_axis is not None and spec.get('model') == 'birefringent':
            spec['optic_axis'] = [float(x) for x in optic_axis]
        if mid not in media:
            media[mid] = spec
        return mid, float(media[mid].get('index', media[mid].get('no', 1.5)))

    raise ValueError(
        f'Unknown material {material!r}. Pass an existing media key {list(media.keys())}, '
        f'a built-in preset {sorted(_COMMON_MATERIALS.keys())}, or an explicit numeric index.'
    )


def _solve_symmetric_lens(focal_mm: float, n: float, diameter_mm: float, thickness_mm: float | None) -> tuple[float, float, float]:
    """Solve exact thick-lens symmetric radii (R1=-R2=R) for target EFL with safe positive edge thickness."""
    f = float(focal_mm)
    if abs(f) < 1e-6:
        raise ValueError('focal_mm must be non-zero')
    if n <= 1.0 + 1e-6:
        raise ValueError(f'Lens refractive index must exceed 1.0 (got {n})')

    t = float(thickness_mm) if thickness_mm is not None else max(3.0, round(0.16 * float(diameter_mm), 3))
    semi = 0.5 * float(diameter_mm)

    for _ in range(3):
        disc = 1.0 - t / (n * f)
        if disc <= 0.05:
            # Thin fallback when thickness is large compared to f
            R = 2.0 * (n - 1.0) * f
        else:
            R = (n - 1.0) * f * (1.0 + math.sqrt(disc))
        if f > 0.0 and abs(R) > semi * 1.02:
            sag = abs(R) - math.sqrt(R * R - semi * semi)
            edge_t = t - 2.0 * sag
            if edge_t < 1.0 and thickness_mm is None:
                t = round(2.0 * sag + 1.5, 3)
                continue
        break
    if abs(R) <= semi * 1.005:
        raise ValueError(
            f'Requested focal_mm={f} with diameter_mm={diameter_mm} (n={n}) produces |R|={abs(R):.3f} <= D/2={semi:.3f}. '
            'Reduce diameter_mm or increase |focal_mm|.'
        )
    return _clean_float(R), _clean_float(-R), _clean_float(t)


def _coerce_coating_arg(val, label='coating'):
    if val is None:
        return None
    from .anisotropic_grin import validate_coating_spec
    if isinstance(val, str):
        from .zemax_file import parse_zmx_coating_to_ope
        parsed = parse_zmx_coating_to_ope(val)
        if parsed is None:
            raise ValueError(
                f'Unrecognized {label} shorthand {val!r}; pass a coating dict '
                '(ideal_ar / scalar / multilayer / smm) or Zemax COAT token (ideal_ar, AR, I.96, I.50, I.0)'
            )
        return validate_coating_spec(parsed, label)
    return validate_coating_spec(val, label)


def add_element(
    model: dict,
    *,
    elem_type: str,
    elem_id: str | None = None,
    name: str | None = None,
    after: str | None = None,
    spacing_mm: float = 20.0,
    branch: str = 'primary',
    auto_align_to_chief_ray: bool = True,
    position_mm: list[float] | None = None,
    rotation_deg: list[float] | None = None,
    tilt_deg: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    diameter_mm: float = 25.0,
    width_mm: float | None = None,
    height_mm: float | None = None,
    thickness_mm: float | None = None,
    focal_mm: float | None = None,
    radius1_mm: float | None = None,
    radius2_mm: float | None = None,
    radius_mm: float | None = None,
    conic: float = 0.0,
    material: str | None = None,
    index: float | None = None,
    inline: bool = False,
    direction_filter: str | None = None,
    coating: dict | str | None = None,
    coating_front: dict | str | None = None,
    coating_back: dict | str | None = None,
    wedge_x_deg: float = 0.0,
    wedge_y_deg: float = 0.0,
    reflectance: float | None = None,
    transmittance: float | None = None,
    grooves_mm: float = 600.0,
    order: int = 1,
    groove_angle_deg: float = 0.0,
    grating_mode: str = 'reflection',
    coherent_grating: bool = False,
    te_efficiency: float | None = None,
    tm_efficiency: float | None = None,
    te_phase_rad: float = 0.0,
    tm_phase_rad: float = 0.0,
    orders: list | None = None,
    vls_coeffs: list[float] | None = None,
    phase_poly: list | dict | None = None,
    phase_origin_rad: float | None = None,
    scattering_table: dict | None = None,
    zones: list[dict] | None = None,
    jones_kind: str = 'bypass',
    axis_deg: float = 0.0,
    fast_axis_deg: float = 0.0,
    retardance_waves: float = 0.0,
    retardance_rad: float | None = None,
    waveplate_type: str | None = None,
    angle_deg: float = 0.0,
    phase_rad: float = 0.0,
    jones_matrix: list | None = None,
    reciprocal: bool | None = None,
    opening_mm: float | None = None,
    pixels_x: int = 81,
    pixels_y: int = 81,
    optic_axis: list[float] | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """High-level semantic builder for adding an optical component without manual 3D Euler math.

    Traces the actual upstream chief ray from `after` (or the last non-detector element / SOURCE),
    places the new element at `spacing_mm` downstream along that ray, aligns its local normal to the
    chief ray (composed with optional relative `tilt_deg`), auto-registers common glasses, and solves
    exact thick-lens radii when `focal_mm` is supplied.
    """
    from .optical_model import normalize as normalize_model, project_model
    from .scene import DEFAULTS

    m = project_model(copy.deepcopy(model))
    if m.get('elements'):
        m = normalize_model(m)
    else:
        m.setdefault('elements', [])
        m.setdefault('media', {'ambient': dict(name='Air n=1', model='constant', index=1.0)})
        m.setdefault('analysis', {})
    kind = str(elem_type).strip().lower()
    supported = ('lens', 'cylindrical_lens', 'mirror', 'plate', 'birefringent_plate', 'splitter', 'stop', 'grating', 'jones', 'detector')
    if kind not in supported:
        raise ValueError(f'Unsupported elem_type {elem_type!r}; choose from {supported}')

    # Resolve reference upstream element for automatic placement/alignment
    ref_after = after
    if ref_after is None and position_mm is None:
        non_dets = [e['id'] for e in m['elements'] if e.get('enabled', True) and e['type'] != 'detector']
        ref_after = non_dets[-1] if non_dets else 'SOURCE'

    probe = None
    if position_mm is None or (rotation_deg is None and auto_align_to_chief_ray):
        probe = _probe_chief_ray(m, after_id=ref_after or 'SOURCE', branch=branch)
        p_ref = np.asarray(probe['position_mm'], dtype=np.float64)
        k_ref = np.asarray(probe['direction'], dtype=np.float64)
    else:
        p_ref = np.zeros(3)
        k_ref = np.array([0.0, 0.0, 1.0])

    pos = [_clean_float(x) for x in position_mm] if position_mm is not None else [_clean_float(x) for x in (p_ref + float(spacing_mm) * k_ref)]
    if rotation_deg is not None:
        rot = [_clean_float(x) for x in rotation_deg]
    elif auto_align_to_chief_ray:
        rot = _aligned_rotation_deg(k_ref, tilt_deg)
    else:
        rot = [_clean_float(x) for x in tilt_deg]

    # Auto-assign unique element ID
    existing_ids = {e['id'] for e in m['elements']}
    prefix_map = dict(lens='L', cylindrical_lens='CYL', mirror='M', plate='P', birefringent_plate='BP', splitter='BS', stop='STOP', grating='G', jones='J', detector='CCD')
    if elem_id:
        if elem_id in existing_ids:
            raise ValueError(f'Element id {elem_id!r} already exists in model')
        eid = elem_id
    else:
        pref = prefix_map[kind]
        idx_n = 1
        while f'{pref}{idx_n}' in existing_ids:
            idx_n += 1
        eid = f'{pref}{idx_n}'

    w_mm = float(width_mm if width_mm is not None else diameter_mm)
    h_mm = float(height_mm if height_mm is not None else diameter_mm)
    mat_used = None
    real_type = kind

    c_base = _coerce_coating_arg(coating, 'coating')
    c_front = _coerce_coating_arg(coating_front, 'coating_front')
    c_back = _coerce_coating_arg(coating_back, 'coating_back')

    if kind in ('lens', 'cylindrical_lens'):
        real_type = 'lens'
        mat_used, n_val = _ensure_material(m, material or 'N-BK7', index)
        prof = profile or ('cylinder_u' if kind == 'cylindrical_lens' else 'sphere')
        if focal_mm is not None and radius1_mm is None and radius2_mm is None:
            if prof in ('cylinder_u', 'cylinder_v'):
                # Plano-convex/concave cylinder: R1 = (n-1)*f, R2 = 0
                r1 = _clean_float((n_val - 1.0) * float(focal_mm))
                r2 = 0.0
                t_val = float(thickness_mm) if thickness_mm is not None else max(3.0, round(0.15 * float(diameter_mm), 3))
            else:
                r1, r2, t_val = _solve_symmetric_lens(focal_mm, n_val, diameter_mm, thickness_mm)
        else:
            r1 = float(radius1_mm if radius1_mm is not None else 100.0)
            r2 = float(radius2_mm if radius2_mm is not None else -100.0)
            t_val = float(thickness_mm if thickness_mm is not None else 4.0)
        params = dict(
            diameter_mm=float(diameter_mm), thickness_mm=float(t_val),
            radius1_mm=r1, radius2_mm=r2,
            conic1=0.0, conic2=0.0,
            a4_1=0.0, a6_1=0.0, a8_1=0.0, a10_1=0.0,
            a4_2=0.0, a6_2=0.0, a8_2=0.0, a10_2=0.0,
            profile=prof, medium_id=mat_used, absorb_edge=True,
            wedge_x_deg=float(wedge_x_deg), wedge_y_deg=float(wedge_y_deg),
        )
        if c_base is not None:
            params['coating'] = copy.deepcopy(c_base)
        if c_front is not None:
            params['coating_front'] = copy.deepcopy(c_front)
        if c_back is not None:
            params['coating_back'] = copy.deepcopy(c_back)
    elif kind in ('plate', 'birefringent_plate'):
        real_type = 'plate'
        default_mat = 'calcite' if kind == 'birefringent_plate' else 'N-BK7'
        mat_used, _ = _ensure_material(m, material or default_mat, index, optic_axis=optic_axis)
        params = dict(
            diameter_mm=float(diameter_mm),
            thickness_mm=float(thickness_mm if thickness_mm is not None else 5.0),
            medium_id=mat_used,
            absorb_edge=True,
            wedge_x_deg=float(wedge_x_deg),
            wedge_y_deg=float(wedge_y_deg),
        )
        if c_base is not None:
            params['coating'] = copy.deepcopy(c_base)
        if c_front is not None:
            params['coating_front'] = copy.deepcopy(c_front)
        if c_back is not None:
            params['coating_back'] = copy.deepcopy(c_back)
    elif kind == 'mirror':
        params = copy.deepcopy(DEFAULTS['mirror'])
        eff_r = radius_mm if radius_mm is not None else radius1_mm
        params.update(
            shape='circle' if width_mm is None and height_mm is None else 'rectangle',
            diameter_mm=float(diameter_mm),
            width_mm=w_mm,
            height_mm=h_mm,
            reflectance=float(1.0 if reflectance is None else reflectance),
            radius_mm=float(0.0 if eff_r is None else eff_r),
            conic=float(conic),
        )
        if profile is not None:
            params['profile'] = str(profile)
    elif kind == 'splitter':
        r_val = float(0.5 if reflectance is None else reflectance)
        t_val = float(max(0.0, 1.0 - r_val) if transmittance is None else transmittance)
        params = copy.deepcopy(DEFAULTS['splitter'])
        params.update(width_mm=w_mm, height_mm=h_mm, reflectance=r_val, transmittance=t_val)
        if c_base is not None:
            params['coating'] = copy.deepcopy(c_base)
    elif kind == 'stop':
        op_mm = float(opening_mm if opening_mm is not None else min(10.0, 0.5 * float(diameter_mm)))
        outer = max(float(diameter_mm), op_mm + 4.0)
        params = copy.deepcopy(DEFAULTS['stop'])
        params.update(shape='circle', width_mm=outer, height_mm=outer, opening_mm=op_mm)
    elif kind == 'grating':
        params = copy.deepcopy(DEFAULTS['grating'])
        for legacy_k in ('material_before', 'material_after', 'index_before', 'index_after'):
            params.pop(legacy_k, None)
        eff_r = radius_mm if radius_mm is not None else radius1_mm
        params.update(
            width_mm=w_mm, height_mm=h_mm,
            grooves_mm=float(grooves_mm), order=int(order),
            groove_angle_deg=float(groove_angle_deg),
            grating_mode=str(grating_mode),
            reflectance=float(1.0 if reflectance is None else reflectance),
            radius_mm=float(0.0 if eff_r is None else eff_r),
            conic=float(conic),
            profile=str(profile or params.get('profile', 'sphere')),
            coherent_grating=bool(coherent_grating),
            te_phase_rad=float(te_phase_rad),
            tm_phase_rad=float(tm_phase_rad),
            medium_before_id=m.get('environment', {}).get('medium_id', 'ambient'),
            medium_after_id=m.get('environment', {}).get('medium_id', 'ambient'),
        )
        if te_efficiency is not None:
            params['te_efficiency'] = float(te_efficiency)
        if tm_efficiency is not None:
            params['tm_efficiency'] = float(tm_efficiency)
        if orders is not None:
            params['orders'] = copy.deepcopy(orders)
        if vls_coeffs is not None:
            params['vls_coeffs'] = [float(c) for c in vls_coeffs]
        if phase_poly is not None:
            params['phase_poly'] = copy.deepcopy(phase_poly)
        if phase_origin_rad is not None:
            params['phase_origin_rad'] = float(phase_origin_rad)
        if scattering_table is not None:
            params['scattering_table'] = copy.deepcopy(scattering_table)
        if zones is not None:
            params['zones'] = copy.deepcopy(zones)
    elif kind == 'jones':
        params = copy.deepcopy(DEFAULTS['jones'])
        params.update(
            shape='rectangle',
            width_mm=w_mm,
            height_mm=h_mm,
            diameter_mm=max(w_mm, h_mm),
            kind=str(jones_kind),
            axis_deg=float(axis_deg),
            fast_axis_deg=float(fast_axis_deg),
            retardance_waves=float(retardance_waves),
            angle_deg=float(angle_deg),
            transmittance=float(1.0 if transmittance is None else transmittance),
            phase_rad=float(phase_rad),
        )
        if retardance_rad is not None:
            params['retardance_rad'] = float(retardance_rad)
        if waveplate_type is not None:
            params['waveplate_type'] = str(waveplate_type)
        if jones_matrix is not None:
            params['jones'] = copy.deepcopy(jones_matrix)
        if reciprocal is not None:
            params['reciprocal'] = bool(reciprocal)
        if zones is not None:
            params['zones'] = copy.deepcopy(zones)
    elif kind == 'detector':
        params = copy.deepcopy(DEFAULTS['detector'])
        dir_f = str(direction_filter or 'both').strip().lower()
        if dir_f not in ('both', 'forward', 'backward'):
            raise ValueError(f"direction_filter must be 'both', 'forward', or 'backward' (got {direction_filter!r})")
        params.update(
            shape='rectangle',
            width_mm=w_mm,
            height_mm=h_mm,
            pixels_x=int(pixels_x),
            pixels_y=int(pixels_y),
            absorb=not bool(inline),
            direction_filter=dir_f,
        )

    elem = dict(
        id=eid,
        name=str(name or eid),
        type=real_type,
        enabled=True,
        position_mm=pos,
        rotation_deg=rot,
        parameters=params,
    )

    # Insert right after `after` if explicitly given and found, otherwise append
    if after and any(e['id'] == after for e in m['elements']):
        ins_idx = next(i for i, e in enumerate(m['elements']) if e['id'] == after) + 1
        m['elements'].insert(ins_idx, elem)
    else:
        m['elements'].append(elem)

    if real_type == 'detector' and (not m.get('analysis', {}).get('detector_id') or not inline):
        m.setdefault('analysis', {})['detector_id'] = eid
    if m.get('mode') == 'sequential' and real_type in ('lens', 'plate', 'mirror', 'splitter', 'stop', 'grating', 'jones', 'detector'):
        # Solid components run in physical nonsequential mode seamlessly
        m['mode'] = 'nonsequential'

    m = normalize_model(m)
    return dict(
        schema='ope-element-added-v1',
        model=m,
        added=dict(
            id=eid,
            type=real_type,
            position_mm=pos,
            rotation_deg=rot,
            aligned_to_chief_ray=bool(auto_align_to_chief_ray and rotation_deg is None),
            reference_after=ref_after,
            branch=branch,
            material_id=mat_used,
            parameters_summary={
                k: params[k]
                for k in (
                    'diameter_mm', 'width_mm', 'height_mm', 'thickness_mm',
                    'radius1_mm', 'radius2_mm', 'radius_mm', 'conic', 'profile',
                    'absorb', 'direction_filter', 'opening_mm',
                    'coating', 'coating_front', 'coating_back',
                    'wedge_x_deg', 'wedge_y_deg',
                    'grooves_mm', 'order', 'grating_mode', 'coherent_grating',
                )
                if k in params and params[k] is not None
            },
        ),
    )


def auto_focus_detector(
    model: dict,
    *,
    detector_id: str | None = None,
    defocus_mm: float = 0.0,
    tilt_deg: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    align_normal: bool = True,
) -> dict[str, Any]:
    """Automatically place a detector at the 3D best focus (or chief-ray center if collimated) and align its normal."""
    from .field_tracing import _estimate_3d_focus
    from .optical_model import normalize as normalize_model, project_model
    from .propagation import trace_model

    m = normalize_model(project_model(copy.deepcopy(model)))
    det_elems = [
        e for e in m['elements']
        if e.get('enabled', True) and (
            e['type'] == 'detector'
            or (e['type'] == 'interface' and e.get('parameters', {}).get('interaction', {}).get('kind') == 'detector')
        )
    ]
    if not det_elems:
        raise ValueError('Model has no enabled detector to focus')

    target_id = detector_id or m.get('analysis', {}).get('detector_id') or det_elems[-1]['id']
    target_elem = next((e for e in det_elems if e['id'] == target_id), None)
    if target_elem is None:
        raise ValueError(f'Detector {target_id!r} not found; enabled detectors: {[e["id"] for e in det_elems]}')
    target_idx = next(i for i, e in enumerate(m['elements']) if e['id'] == target_id)

    # Probe exiting ray bundle from all enabled optics strictly upstream of target_elem
    probe = copy.deepcopy(m)
    probe['mode'] = 'nonsequential'
    probe['tracing']['fresnel_split'] = False
    for idx, e in enumerate(probe['elements']):
        is_det = e['type'] == 'detector' or (e['type'] == 'interface' and e.get('parameters', {}).get('interaction', {}).get('kind') == 'detector')
        if idx >= target_idx or is_det:
            e['enabled'] = False

    # Use modest ray grid for fast, accurate 3D focus fitting
    src = probe['illumination']
    if src.get('sampling') != 'hexapolar':
        src['samples_x'] = max(7, min(int(src.get('samples_x', 9)), 15))
        src['samples_y'] = max(7, min(int(src.get('samples_y', 9)), 15))
    lam0 = float((src.get('wavelengths_nm') or [src.get('lambda_nm', 550.0)])[0])
    src.update(wavelength_count=1, lambda_nm=lam0, wavelengths_nm=[lam0], wavelength_weights=[1.0])
    if src.get('fields'):
        src['fields'] = [src['fields'][0]]

    probe = normalize_model(probe)
    res = trace_model(probe, detail='full', spatial_coherence='independent')
    paths = [p for p in res.get('paths', []) if p.get('valid', True) and p.get('weight', 0.0) > 0.0 and p.get('termination') in ('escaped', 'end_of_sequence')]
    if not paths:
        raise ValueError(f'No valid rays exit upstream optics before detector {target_id!r}; check upstream apertures and alignment.')

    # Group exiting rays by dominant surface sequence so beamsplitter branches don't mix
    seq_groups: dict[tuple, list[dict]] = {}
    for p in paths:
        sig = tuple((ev['surface_id'], ev['interaction']) for ev in p.get('events', []) if ev.get('accepted', True))
        seq_groups.setdefault(sig, []).append(p)
    best_group = max(seq_groups.values(), key=lambda grp: sum(float(x.get('weight', 0.0)) for x in grp))

    pts = []
    dirs = []
    ws = []
    for p in best_group:
        acc = [ev for ev in p.get('events', []) if ev.get('accepted', True)]
        if acc:
            pts.append(acc[-1]['position_mm'])
            dirs.append(acc[-1].get('direction_out', p['direction']))
        else:
            pts.append(p['position_mm'])
            dirs.append(p['direction'])
        ws.append(float(p.get('weight', 1.0)))

    P_arr = np.asarray(pts, dtype=np.float64)
    K_arr = np.asarray(dirs, dtype=np.float64)
    K_arr /= np.maximum(np.linalg.norm(K_arr, axis=1, keepdims=True), 1e-15)
    W_arr = np.asarray(ws, dtype=np.float64)
    W_arr /= max(float(W_arr.sum()), 1e-30)

    k_mean = np.sum(W_arr[:, None] * K_arr, axis=0)
    k_mean /= max(float(np.linalg.norm(k_mean)), 1e-15)
    p_mean = np.sum(W_arr[:, None] * P_arr, axis=0)

    p_focus, t_focus, has_focus = _estimate_3d_focus(P_arr, K_arr)
    if has_focus and t_focus > 0.2 and t_focus < 10000.0:
        p_target = p_focus + float(defocus_mm) * k_mean
        focus_mode = '3d_least_squares_focus'
        axial_dist = float(t_focus + float(defocus_mm))
    else:
        old_pos = np.asarray(target_elem['position_mm'], dtype=np.float64)
        proj = float(np.dot(old_pos - p_mean, k_mean))
        axial_dist = max(proj, 25.0) + float(defocus_mm)
        p_target = p_mean + axial_dist * k_mean
        focus_mode = 'chief_ray_centered_collimated'

    new_pos = [_clean_float(x) for x in p_target]
    new_rot = _aligned_rotation_deg(k_mean, tilt_deg) if align_normal else list(target_elem['rotation_deg'])

    target_elem['position_mm'] = new_pos
    target_elem['rotation_deg'] = new_rot
    m = normalize_model(m)

    # Quick verification trace on the updated model
    ver = trace_model(m, detail='summary', detector_id=target_id, spatial_coherence='independent')
    det_row = next((d for d in ver.get('detectors', []) if d['id'] == target_id), {})

    return dict(
        schema='ope-auto-focus-v1',
        model=m,
        detector_id=target_id,
        focus_mode=focus_mode,
        position_mm=new_pos,
        rotation_deg=new_rot,
        mean_direction=[_clean_float(x) for x in k_mean],
        axial_distance_from_last_surface_mm=_clean_float(axial_dist),
        defocus_mm=float(defocus_mm),
        verification=dict(
            hits_count=int(det_row.get('count', 0)),
            weight=float(det_row.get('weight', 0.0)),
            centroid_mm=det_row.get('centroid_mm'),
            rms_radius_mm=det_row.get('rms_radius_mm'),
        ),
    )


def diagnose_zero_hits(model: dict, trace_res: dict) -> list[dict[str, Any]]:
    """Diagnose every enabled detector that received 0 hits by probing where the chief ray actually went."""
    detectors = trace_res.get('detectors', [])
    empty_dets = [d for d in detectors if int(d.get('count', 0)) == 0]
    if not empty_dets:
        return []

    elem_map = {e['id']: e for e in model.get('elements', []) if e.get('enabled', True)}
    try:
        probe = _probe_chief_ray(model, ignore_detectors=True)
    except Exception as exc:
        return [
            dict(
                detector_id=d['id'],
                summary=f"Detector {d['id']} received 0 hits (chief-ray probe failed: {exc}).",
                suggested_fix='Inspect upstream element positions, apertures, and source orientation.',
            )
            for d in empty_dets
        ]

    p_exit = np.asarray(probe['position_mm'], dtype=np.float64)
    k_exit = np.asarray(probe['direction'], dtype=np.float64)
    k_exit /= max(float(np.linalg.norm(k_exit)), 1e-15)
    last_surf = probe.get('last_surface_id', 'SOURCE')
    term = probe.get('termination', 'unknown')

    out = []
    for d in empty_dets:
        did = d['id']
        elem = elem_map.get(did)
        if elem is None:
            continue
        p_det = np.asarray(elem['position_mm'], dtype=np.float64)
        delta = p_det - p_exit
        t_closest = max(0.0, float(np.dot(delta, k_exit)))
        p_closest = p_exit + t_closest * k_exit
        miss_mm = float(np.linalg.norm(p_closest - p_det))
        behind = float(np.dot(delta, k_exit)) < 0.0

        if term in ('absorbed', 'clipped_or_failed', 'error'):
            summary = (
                f"Detector `{did}` received 0 hits: chief ray terminated ({term}) at surface `{last_surf}` "
                f"near {probe['position_mm']} before reaching the detector."
            )
            fix = f"Check aperture/edge clearance or alignment at upstream surface `{last_surf}`."
        elif behind:
            summary = (
                f"Detector `{did}` at {elem['position_mm']} is BEHIND the exiting chief ray from `{last_surf}` "
                f"(exit={probe['position_mm']}, dir={probe['direction']}; separation={miss_mm:.2f} mm)."
            )
            fix = f"Run `optics.cmd auto-focus <model.json> --detector {did} --out fixed.json` (or MCP `ope_auto_focus`) to move and align `{did}` onto the beam."
        else:
            summary = (
                f"Detector `{did}` at {elem['position_mm']} missed the exiting chief ray from `{last_surf}` "
                f"(exit={probe['position_mm']}, dir={probe['direction']}) by {miss_mm:.2f} mm "
                f"(closest ray point={[_clean_float(x) for x in p_closest]})."
            )
            fix = f"Run `optics.cmd auto-focus <model.json> --detector {did} --out fixed.json` (or MCP `ope_auto_focus`) to center and align `{did}` automatically."

        out.append(dict(
            detector_id=did,
            termination=term,
            last_surface_id=last_surf,
            exit_position_mm=probe['position_mm'],
            exit_direction=probe['direction'],
            detector_position_mm=elem['position_mm'],
            closest_ray_point_mm=[_clean_float(x) for x in p_closest],
            miss_distance_mm=round(miss_mm, 6),
            summary=summary,
            suggested_fix=fix,
        ))
    return out


def extra_system_templates() -> dict[str, dict]:
    """System-level benchmark/starter archetypes for multi-element physical simulation."""
    from .conventions import UNITS
    from .optical_model import normalize
    from .scene import CATALOG, DEFAULTS

    def base(ident: str, name: str, mode: str = 'nonsequential'):
        return dict(
            schema='ope-optical-model-v1',
            id=ident,
            name=name,
            units=copy.deepcopy(UNITS),
            mode=mode,
            environment=dict(medium_id='ambient'),
            media=dict(
                ambient=dict(name='Air n=1', model='constant', index=1.0),
                bk7=dict(name='N-BK7 n=1.5168', model='constant', index=1.5168),
            ),
            illumination=copy.deepcopy(CATALOG['source_defaults']),
            elements=[],
            tracing=copy.deepcopy(CATALOG['trace_defaults']),
            analysis={},
            metadata=dict(purpose='Agent system-level simulation archetype'),
        )

    def solid_lens(eid, name, z_mm, d_mm, t_mm, r1, r2, profile='sphere', rot=None):
        return dict(
            id=eid, name=name, type='lens', enabled=True,
            position_mm=[0.0, 0.0, float(z_mm)],
            rotation_deg=list(rot or [0.0, 0.0, 0.0]),
            parameters=dict(
                diameter_mm=float(d_mm), thickness_mm=float(t_mm),
                radius1_mm=float(r1), radius2_mm=float(r2),
                conic1=0.0, conic2=0.0,
                a4_1=0.0, a6_1=0.0, a8_1=0.0, a10_1=0.0,
                a4_2=0.0, a6_2=0.0, a8_2=0.0, a10_2=0.0,
                profile=profile, medium_id='bk7', absorb_edge=True,
                wedge_x_deg=0.0, wedge_y_deg=0.0,
            ),
        )

    def det(eid, name, pos, width, height, px=81, py=81, absorb=True, rot=None):
        p = copy.deepcopy(DEFAULTS['detector'])
        p.update(shape='rectangle', width_mm=float(width), height_mm=float(height), pixels_x=int(px), pixels_y=int(py), absorb=bool(absorb))
        return dict(id=eid, name=name, type='detector', enabled=True, position_mm=list(pos), rotation_deg=list(rot or [0.0, 0.0, 0.0]), parameters=p)

    # 1) Keplerian 2x expander with inline non-absorbing monitors (before lens, at internal focal caustic, and collimated 2x output)
    kep = base('keplerian_expander', 'Keplerian 2x Beam Expander with Focal Monitor')
    kep['illumination'].update(shape='circle', width_mm=8.0, height_mm=8.0, samples_x=25, samples_y=25, lambda_nm=532.0, wavelengths_nm=[532.0], wavelength_weights=[1.0])
    kep['tracing']['fresnel_split'] = False
    kep['elements'] = [
        det('MON_IN', 'Input Monitor', [0.0, 0.0, 10.0], 12.0, 12.0, px=65, py=65, absorb=False),
        solid_lens('L1', 'Objective f~50mm', 25.0, 16.0, 3.0, 51.68, -51.68),
        det('MON_FOCUS', 'Focal Caustic Monitor', [0.0, 0.0, 77.28], 0.12, 0.12, px=81, py=81, absorb=False),
        solid_lens('L2', 'Collimator f~100mm', 177.2, 32.0, 4.5, 103.36, -103.36),
        det('CCD_OUT', 'Expanded Output CCD', [0.0, 0.0, 225.0], 24.0, 24.0, px=81, py=81, absorb=True),
    ]
    kep['analysis']['detector_id'] = 'CCD_OUT'

    # 2) Focusing objective onto a 35-degree tilted sensor right through the focal caustic
    tilt_foc = base('focusing_tilted_sensor', 'Focusing Lens onto 35-deg Tilted Focal Sensor')
    tilt_foc['illumination'].update(shape='circle', width_mm=10.0, height_mm=10.0, samples_x=17, samples_y=17, lambda_nm=632.8, wavelengths_nm=[632.8], wavelength_weights=[1.0])
    tilt_foc['tracing']['fresnel_split'] = False
    tilt_foc['elements'] = [
        solid_lens('L_OBJ', 'Focusing Singlet', 20.0, 14.0, 2.5, 82.688, -82.688),
        det('CCD_TILT', '35-deg Tilted Sensor', [0.0, 0.0, 100.85], 0.24, 0.16, px=101, py=81, absorb=True, rot=[0.0, 35.0, 0.0]),
    ]
    tilt_foc['analysis']['detector_id'] = 'CCD_TILT'

    # 3) Hard circular stop Fresnel aperture-edge diffraction bench
    fres = base('fresnel_aperture_bench', 'Circular Stop Near-Field Fresnel Diffraction Bench')
    fres['illumination'].update(shape='rectangle', width_mm=6.0, height_mm=6.0, samples_x=33, samples_y=33, lambda_nm=632.8, wavelengths_nm=[632.8], wavelength_weights=[1.0])
    stop_p = copy.deepcopy(DEFAULTS['stop'])
    stop_p.update(shape='circle', width_mm=12.0, height_mm=12.0, opening_mm=2.0)
    fres['elements'] = [
        dict(id='AP_STOP', name='2mm Circular Aperture', type='stop', enabled=True, position_mm=[0.0, 0.0, 15.0], rotation_deg=[0.0, 0.0, 0.0], parameters=stop_p),
        det('CCD_FRESNEL', 'Fresnel Diffraction Plane', [0.0, 0.0, 265.0], 4.0, 4.0, px=101, py=101, absorb=True),
    ]
    fres['analysis']['detector_id'] = 'CCD_FRESNEL'

    # 4) Uniaxial Calcite polarization walk-off beam displacer
    biref = base('birefringent_displacer', 'Calcite o/e Polarization Walk-Off Displacer')
    biref['media']['calcite'] = dict(name='Calcite 589nm', model='birefringent', index=1.6584, no=1.6584, ne=1.4864, optic_axis=[1.0, 0.0, 1.0], optic_axis_frame='local')
    biref['illumination'].update(shape='circle', width_mm=1.2, height_mm=1.2, samples_x=11, samples_y=11, lambda_nm=589.3, wavelengths_nm=[589.3], wavelength_weights=[1.0])
    biref['tracing']['fresnel_split'] = False
    biref['elements'] = [
        dict(id='CALCITE', name='10mm Calcite Plate', type='plate', enabled=True, position_mm=[0.0, 0.0, 15.0], rotation_deg=[0.0, 0.0, 0.0],
             parameters=dict(diameter_mm=20.0, thickness_mm=10.0, medium_id='calcite', absorb_edge=True, wedge_x_deg=0.0, wedge_y_deg=0.0)),
        det('CCD_POL', 'Dual o/e Beam Sensor', [0.0, 0.0, 40.0], 6.0, 4.0, px=96, py=64, absorb=True),
    ]
    biref['analysis']['detector_id'] = 'CCD_POL'

    # 5) Crossed cylindrical anamorphic laser beam shaper
    cyl = base('cylindrical_shaper', 'Anamorphic Crossed Cylindrical Beam Shaper')
    cyl['illumination'].update(shape='circle', width_mm=6.0, height_mm=6.0, samples_x=15, samples_y=15, lambda_nm=532.0, wavelengths_nm=[532.0], wavelength_weights=[1.0])
    cyl['tracing']['fresnel_split'] = False
    cyl['elements'] = [
        solid_lens('CYL_X', 'Cylinder U Lens', 20.0, 16.0, 3.0, 51.68, 0.0, profile='cylinder_u'),
        solid_lens('CYL_Y', 'Cylinder V Lens', 45.0, 16.0, 3.0, 103.36, 0.0, profile='cylinder_v'),
        det('MON_LINE_X', 'X Line Focus Monitor', [0.0, 0.0, 121.0], 10.0, 10.0, px=81, py=81, absorb=False),
        det('CCD_ASTIG', 'Astigmatic Output Sensor', [0.0, 0.0, 246.0], 12.0, 12.0, px=81, py=81, absorb=True),
    ]
    cyl['analysis']['detector_id'] = 'CCD_ASTIG'

    return {k: normalize(v) for k, v in (
        ('keplerian_expander', kep),
        ('focusing_tilted_sensor', tilt_foc),
        ('fresnel_aperture_bench', fres),
        ('birefringent_displacer', biref),
        ('cylindrical_shaper', cyl),
    )}
