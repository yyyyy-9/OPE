"""General-purpose OPE optical model -> Zemax OpticStudio Native Non-Sequential (MODE NSC) compiler & exporter.

Architecture:
- `compile_ope_to_nsc_spec(model, ...)` is 100% pure Python (portable, license-free, unit-testable on any OS):
  it converts any normalized OPE model (`ope-optical-model-v1`, sequential or nonsequential, explicit `interface`
  surfaces or high-level `lens`/`plate`/`mirror`/`splitter`/`detector`/`block` components) into a canonical,
  validated `ope-zmx-nsc-spec-v1` dictionary describing native OpticStudio NCE objects, exact 3D poses,
  solid glass volumes (including analytical `Cylinder2Volume` for tilted/wedged plates), materials, coatings,
  source polarization, and one-sided coherent detector settings.
- `export_ope_to_zmx_nsc(model, out_path, ...)` invokes the generic `build_nsc` operation in `zemax_bridge.cs`
  via `ope_optics.zemax.run_native_nsc()`, verifies saved NCE object readback, and atomically publishes `.zmx`
  (plus optional native `INSCRayTrace` coherent/incoherent detector readout and `.ZRD` route audit).
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np

from .exchange_coatings import (
    STANDARD_ZEMAX_COATING_DAT_DEFINED,
    catalog_loss_for_token,
    format_ope_coating_to_zmx,
)
from .models import rotation_xyz
from .optical_model import import_model, medium_index, normalize as normalize_model
from .zmx_agf import _clean_zero, _rx, _ry, _rz

SCHEMA = 'ope-zmx-nsc-spec-v1'

# Built-in OPE scene material aliases -> canonical OpticStudio catalog names
_BUILTIN_ZEMAX_GLASS = {
    'bk7': ('N-BK7', 'SCHOTT'),
    'n-bk7': ('N-BK7', 'SCHOTT'),
    'silica': ('F_SILICA', 'MISC'),
    'fused_silica': ('F_SILICA', 'MISC'),
    'sf11': ('N-SF11', 'SCHOTT'),
    'n-sf11': ('N-SF11', 'SCHOTT'),
    'caf2': ('CAF2', 'IRGN'),
}


def matrix_from_nsc_tilt_xyz(tilts_deg) -> np.ndarray:
    """Return 3x3 global orientation matrix for Zemax NSC default intrinsic X -> Y -> Z tilts (Order=0).

    Columns of the returned matrix are the object's local (x, y, z) unit axes expressed in global coordinates.
    """
    tx, ty, tz = (float(tilts_deg[0]), float(tilts_deg[1]), float(tilts_deg[2]))
    return _rx(tx) @ _ry(ty) @ _rz(tz)


def nsc_tilt_xyz_from_matrix(rot_mat) -> list[float]:
    """Decompose a 3x3 proper rotation matrix into Zemax NSC default intrinsic X -> Y -> Z tilts (degrees).

    Satisfies `matrix_from_nsc_tilt_xyz(nsc_tilt_xyz_from_matrix(R)) == R` up to floating-point precision.
    """
    R = np.asarray(rot_mat, dtype=np.float64)
    sy = float(np.clip(R[0, 2], -1.0, 1.0))
    ty = math.asin(sy)
    cy = math.cos(ty)
    if abs(cy) > 1e-10:
        tx = math.atan2(-float(R[1, 2]), float(R[2, 2]))
        tz = math.atan2(-float(R[0, 1]), float(R[0, 0]))
    else:
        tz = 0.0
        tx = math.atan2(float(R[2, 1]), float(R[1, 1]))
    return [_clean_zero(math.degrees(tx)), _clean_zero(math.degrees(ty)), _clean_zero(math.degrees(tz))]


def _clean_vec(vec) -> list[float]:
    return [_clean_zero(float(v)) for v in vec]


def _resolve_material_spec(model: dict[str, Any], medium_id: str, catalog_set: list[str]) -> dict[str, Any]:
    """Resolve an OPE medium entry to a Zemax NSC material descriptor (catalog or ModelGlass)."""
    med = model['media'].get(medium_id)
    if med is None:
        raise ValueError(f'Unknown medium_id {medium_id!r} in model media table')

    zm = med.get('zemax_material')
    if isinstance(zm, dict):
        zmodel = str(zm.get('model', '')).strip().lower()
        if zmodel == 'catalog' and zm.get('name'):
            cat = Path(str(zm.get('catalog') or '')).stem.upper()
            if cat and cat not in catalog_set:
                catalog_set.append(cat)
            return dict(kind='catalog', name=str(zm['name']).strip(), catalog=cat)
        if zmodel == 'model_glass':
            return dict(
                kind='model_glass',
                nd=float(zm['nd']),
                vd=float(zm.get('vd', 0.0)),
                dpgf=float(zm.get('dpgf', 0.0)),
            )

    m_model = str(med.get('model', 'constant')).strip().lower()
    if m_model in _BUILTIN_ZEMAX_GLASS:
        gname, gcat = _BUILTIN_ZEMAX_GLASS[m_model]
        if gcat not in catalog_set:
            catalog_set.append(gcat)
        return dict(kind='catalog', name=gname, catalog=gcat)

    # Catalog name stored directly as medium.name? Only trust explicit catalog metadata; otherwise use exact ModelGlass
    # at primary wavelength so refractive index matches OPE at the design wavelength without guessing glass catalogs.
    n_pri = float(medium_index(model, medium_id))
    if abs(n_pri - 1.0) <= 1e-12:
        return dict(kind='air', name='')
    return dict(kind='model_glass', nd=n_pri, vd=0.0, dpgf=0.0)


def _resolve_coating_token(
    surface_id: str,
    coating_spec: Any,
    *,
    default_token: str = '',
    strict: bool = False,
    transfers: list[dict[str, Any]],
) -> str:
    """Resolve an OPE coating spec to a canonical OpticStudio COATING.DAT token and record transfer status."""
    if coating_spec is None:
        return default_token
    tok = format_ope_coating_to_zmx(coating_spec)
    if not tok:
        if strict:
            raise ValueError(
                f'Strict NSC coating export rejected unrepresentable coating at {surface_id!r}: {coating_spec!r}'
            )
        transfers.append(dict(
            surface_id=surface_id,
            zmx_token='',
            status='lossy',
            losses=[dict(property='coating', source=coating_spec, destination='bare_fresnel')],
        ))
        return default_token
    loss = catalog_loss_for_token(tok, for_export=True)
    if loss is not None:
        if strict:
            raise ValueError(
                f'Strict NSC coating export rejected non-default COATING.DAT token {tok!r} at {surface_id!r}; '
                f'allowed built-in tokens: {sorted(STANDARD_ZEMAX_COATING_DAT_DEFINED)}'
            )
        transfers.append(dict(surface_id=surface_id, zmx_token=tok, status='lossy', losses=[loss]))
    else:
        transfers.append(dict(surface_id=surface_id, zmx_token=tok, status='preserved', losses=[]))
    return tok


def _extract_polarization(model: dict[str, Any]) -> dict[str, Any]:
    """Extract Jones polarization vector from model analysis.trace_options or illumination."""
    trace_opts = (model.get('analysis') or {}).get('trace_options') or {}
    jones = trace_opts.get('jones_uv') or (model.get('illumination') or {}).get('jones_uv')
    if isinstance(jones, (list, tuple)) and len(jones) == 2:
        def _cpx(v):
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return complex(float(v[0]), float(v[1]))
            return complex(float(v), 0.0)
        ex, ey = _cpx(jones[0]), _cpx(jones[1])
        mag = math.hypot(abs(ex), abs(ey))
        if mag > 1e-12:
            ex /= mag
            ey /= mag
            jx = abs(ex)
            jy = abs(ey)
            x_ph = math.degrees(math.atan2(ex.imag, ex.real)) if jx > 1e-12 else 0.0
            y_ph = math.degrees(math.atan2(ey.imag, ey.real)) if jy > 1e-12 else 0.0
            return dict(
                unpolarized=False,
                jx=_clean_zero(jx),
                jy=_clean_zero(jy),
                x_phase_deg=_clean_zero(x_ph),
                y_phase_deg=_clean_zero(y_ph),
                convert_thin_film_phase=True,
            )
    return dict(
        unpolarized=False,
        jx=1.0,
        jy=0.0,
        x_phase_deg=0.0,
        y_phase_deg=0.0,
        convert_thin_film_phase=True,
    )


def _auto_detector_polarization(pol: dict[str, Any], override: int | None) -> tuple[int, str | None]:
    """Select DetectorRectangle Polarization flag so coherent reflection pi phase shifts are preserved.

    In OpticStudio DetectorRectangle, Polarization=0 computes scalar -k*OPL only (dropping Fresnel/mirror pi shifts).
    For linear X (Jx>0, Jy==0) or linear Y (Jy>0, Jx==0) polarized sources, Polarization=1 (Ex) or 2 (Ey) is required
    for physically exact polarized coherent interference.
    """
    if override is not None:
        return int(override), None
    if pol.get('unpolarized'):
        return 0, 'Unpolarized source: DetectorRectangle Polarization=0 (scalar OPL sum).'
    jx = abs(float(pol.get('jx', 0.0)))
    jy = abs(float(pol.get('jy', 0.0)))
    if jx > 1e-9 and jy <= 1e-9:
        return 1, None
    if jy > 1e-9 and jx <= 1e-9:
        return 2, None
    return 0, 'Elliptical/diagonal source polarization: DetectorRectangle Polarization=0 selected; verify component phases.'


def _aperture_semi_extents(ap: dict[str, Any]) -> tuple[str, float, float, float]:
    shape = str(ap.get('shape', 'circle')).lower()
    w = float(ap.get('width_mm', 25.0))
    h = float(ap.get('height_mm', w))
    inner = float(ap.get('inner_mm', 0.0))
    return shape, 0.5 * w, 0.5 * h, 0.5 * inner


def _asphere_padded_r4_to_r16(asph_list) -> list[float]:
    """Convert OPE asphere list [a4, a6, ..., a16] into 7-element float list [a4, a6, a8, a10, a12, a14, a16]."""
    out = [0.0] * 7
    for idx, val in enumerate(asph_list or ()):
        if idx >= 7:
            if abs(float(val)) > 0.0:
                raise ValueError(f'OpticStudio EvenAsphereLens supports up to r^16 (got extra asphere term index {idx})')
            continue
        out[idx] = float(val)
    return out


def _compile_paired_glass_volume(
    model: dict[str, Any],
    el_front: dict[str, Any],
    el_back: dict[str, Any],
    catalog_set: list[str],
    transfers: list[dict[str, Any]],
    *,
    strict: bool,
) -> dict[str, Any]:
    """Compile a front/back refractive `interface` pair enclosing a glass medium into an exact native NSC solid."""
    pf = el_front['parameters']
    pb = el_back['parameters']
    gf, gb = pf['geometry'], pb['geometry']
    af, ab = pf['aperture'], pb['aperture']
    inf, inb = pf['interaction'], pb['interaction']

    p1 = np.asarray(el_front['position_mm'], dtype=np.float64)
    p2 = np.asarray(el_back['position_mm'], dtype=np.float64)
    R1_mat = rotation_xyz(el_front['rotation_deg'])
    R2_mat = rotation_xyz(el_back['rotation_deg'])
    n1 = R1_mat[:, 2]
    n2 = R2_mat[:, 2]

    # Ensure back face normal points in the same general half-space as front face normal
    if float(np.dot(n1, n2)) < 0.0:
        n2 = -n2

    cos_ang = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
    tilt_between_deg = math.degrees(math.acos(cos_ang))
    # Exact axial thickness where the back plane crosses the front normal axis
    thickness = float(np.dot(p2 - p1, n2) / max(float(np.dot(n1, n2)), 1e-12))
    if thickness <= 0.0:
        raise ValueError(
            f'Invalid non-positive axial thickness ({thickness:.6g} mm) between paired interfaces '
            f'{el_front["id"]!r} and {el_back["id"]!r}'
        )

    mat_spec = _resolve_material_spec(model, inf['medium_after'], catalog_set)
    coat_f = _resolve_coating_token(el_front['id'], inf.get('coating'), strict=strict, transfers=transfers)
    coat_b = _resolve_coating_token(el_back['id'], inb.get('coating'), strict=strict, transfers=transfers)

    sh_f, hxf, hyf, _ = _aperture_semi_extents(af)
    sh_b, hxb, hyb, _ = _aperture_semi_extents(ab)
    sd1 = max(hxf, hyf)
    sd2 = max(hxb, hyb)
    edge_r = max(sd1, sd2)

    rad1 = float(gf.get('radius_mm', 0.0))
    rad2 = float(gb.get('radius_mm', 0.0))
    con1 = float(gf.get('conic', 0.0))
    con2 = float(gb.get('conic', 0.0))
    asph1 = _asphere_padded_r4_to_r16(gf.get('asphere'))
    asph2 = _asphere_padded_r4_to_r16(gb.get('asphere'))
    is_flat = (
        abs(rad1) == 0.0 and abs(rad2) == 0.0
        and abs(con1) == 0.0 and abs(con2) == 0.0
        and not any(abs(v) > 0.0 for v in asph1)
        and not any(abs(v) > 0.0 for v in asph2)
    )
    has_asph = any(abs(v) > 0.0 for v in asph1) or any(abs(v) > 0.0 for v in asph2)

    common_id = f'{el_front["id"]}__{el_back["id"]}'
    tilts = nsc_tilt_xyz_from_matrix(R1_mat)
    pos = _clean_vec(p1)

    if is_flat and tilt_between_deg >= 1e-5:
        # Exact analytical tilted/wedged solid plate -> Cylinder2Volume (or RectangularVolume if rectangular)
        n2_loc = R1_mat.T @ n2
        back_ang_x = math.degrees(math.atan2(-float(n2_loc[0]), float(n2_loc[2])))
        back_ang_y = math.degrees(math.atan2(-float(n2_loc[1]), float(n2_loc[2])))
        if sh_f == 'rectangle' and sh_b == 'rectangle':
            return dict(
                source_ids=[el_front['id'], el_back['id']],
                nsc_type='RectangularVolume',
                comment=f'{common_id} (Wedged Plate)',
                position_mm=pos,
                tilt_xyz_deg=tilts,
                material=mat_spec,
                parameters=dict(
                    x1_half_width_mm=hxf,
                    y1_half_width_mm=hyf,
                    z_length_mm=thickness,
                    x2_half_width_mm=hxb,
                    y2_half_width_mm=hyb,
                    front_x_angle_deg=0.0,
                    front_y_angle_deg=0.0,
                    rear_x_angle_deg=_clean_zero(back_ang_x),
                    rear_y_angle_deg=_clean_zero(back_ang_y),
                ),
                face_coatings=dict(Side='ABSORB', Front=coat_f, Back=coat_b),
            )
        return dict(
            source_ids=[el_front['id'], el_back['id']],
            nsc_type='Cylinder2Volume',
            comment=f'{common_id} (Analytical Wedged Plate, {tilt_between_deg * 60.0:.3f} arcmin)',
            position_mm=pos,
            tilt_xyz_deg=tilts,
            material=mat_spec,
            parameters=dict(
                radius_a_mm=edge_r,
                z_length_mm=thickness,
                front_angle_x_deg=0.0,
                front_angle_y_deg=0.0,
                back_angle_x_deg=_clean_zero(back_ang_x),
                back_angle_y_deg=_clean_zero(back_ang_y),
            ),
            face_coatings=dict(Side='ABSORB', Front=coat_f, Back=coat_b),
        )

    if not is_flat and tilt_between_deg >= 1e-4:
        raise ValueError(
            f'Curved lens pair ({el_front["id"]!r}, {el_back["id"]!r}) has non-parallel face tilt '
            f'{tilt_between_deg:.4f} deg; OpticStudio StandardLens/EvenAsphereLens requires coaxial faces.'
        )

    if is_flat and sh_f == 'rectangle' and sh_b == 'rectangle':
        return dict(
            source_ids=[el_front['id'], el_back['id']],
            nsc_type='RectangularVolume',
            comment=f'{common_id} (Parallel Plate)',
            position_mm=pos,
            tilt_xyz_deg=tilts,
            material=mat_spec,
            parameters=dict(
                x1_half_width_mm=hxf,
                y1_half_width_mm=hyf,
                z_length_mm=thickness,
                x2_half_width_mm=hxb,
                y2_half_width_mm=hyb,
                front_x_angle_deg=0.0,
                front_y_angle_deg=0.0,
                rear_x_angle_deg=0.0,
                rear_y_angle_deg=0.0,
            ),
            face_coatings=dict(Side='ABSORB', Front=coat_f, Back=coat_b),
        )

    if has_asph:
        return dict(
            source_ids=[el_front['id'], el_back['id']],
            nsc_type='EvenAsphereLens',
            comment=f'{common_id} (Even Asphere Lens)',
            position_mm=pos,
            tilt_xyz_deg=tilts,
            material=mat_spec,
            parameters=dict(
                radius1_mm=rad1,
                conic1=con1,
                clear1_mm=sd1,
                edge1_mm=edge_r,
                thickness_mm=thickness,
                radius2_mm=rad2,
                conic2=con2,
                clear2_mm=sd2,
                edge2_mm=edge_r,
                asphere1_r4_to_r16=asph1,
                asphere2_r4_to_r16=asph2,
            ),
            face_coatings=dict(Side='ABSORB', Front=coat_f, Back=coat_b),
        )

    return dict(
        source_ids=[el_front['id'], el_back['id']],
        nsc_type='StandardLens',
        comment=f'{common_id} (Standard Lens)',
        position_mm=pos,
        tilt_xyz_deg=tilts,
        material=mat_spec,
        parameters=dict(
            radius1_mm=rad1,
            conic1=con1,
            clear1_mm=sd1,
            edge1_mm=edge_r,
            thickness_mm=thickness,
            radius2_mm=rad2,
            conic2=con2,
            clear2_mm=sd2,
            edge2_mm=edge_r,
        ),
        face_coatings=dict(Side='ABSORB', Front=coat_f, Back=coat_b),
    )


def _compile_detector_obj(
    el: dict[str, Any],
    *,
    is_interface: bool,
    pol: dict[str, Any],
    detector_half_width_mm: float | None,
    detector_half_height_mm: float | None,
    detector_pixels: int | None,
    detector_data_type: int | None,
    detector_polarization: int | None,
    warnings: list[str],
) -> dict[str, Any]:
    p = el['parameters']
    if is_interface:
        ap = p.get('aperture') or {}
        det_cfg = p.get('detector') or {}
        w = float(ap.get('width_mm', 25.0))
        h = float(ap.get('height_mm', w))
        px = int(det_cfg.get('pixels_x', 128))
        py = int(det_cfg.get('pixels_y', 128))
        absorb = True
        dir_filter = str(det_cfg.get('direction_filter', 'both')).lower()
    else:
        w = float(p.get('width_mm', 25.0))
        h = float(p.get('height_mm', w))
        px = int(p.get('pixels_x', 128))
        py = int(p.get('pixels_y', 128))
        absorb = bool(p.get('absorb', True))
        dir_filter = str(p.get('direction_filter', 'both')).lower()

    hx = float(detector_half_width_mm) if detector_half_width_mm is not None else 0.5 * w
    hy = float(detector_half_height_mm) if detector_half_height_mm is not None else 0.5 * h
    if detector_pixels is not None:
        px = py = int(detector_pixels)

    R_ope = rotation_xyz(el['rotation_deg'])
    if dir_filter == 'backward':
        # Transparent one-sided monitor catching rays traveling along -n_ope (returning rays):
        # Flip local +Z by 180 deg around local X so returning rays enter Front face (+Z_nsc), and set Material="".
        R_nsc = R_ope @ _rx(180.0)
        front_only = 1
        mat = dict(kind='air', name='')
    elif dir_filter == 'forward':
        R_nsc = R_ope
        front_only = 1
        mat = dict(kind='absorb', name='ABSORB') if absorb else dict(kind='air', name='')
    else:
        R_nsc = R_ope
        front_only = 0
        mat = dict(kind='absorb', name='ABSORB') if absorb else dict(kind='air', name='')

    det_pol, pol_warn = _auto_detector_polarization(pol, detector_polarization)
    if pol_warn:
        warnings.append(f'{el["id"]}: {pol_warn}')
    data_type = int(detector_data_type) if detector_data_type is not None else 1  # 1 = Coherent Irradiance

    return dict(
        source_ids=[el['id']],
        nsc_type='DetectorRectangle',
        comment=f'{el["id"]} ({el.get("name", "Detector")})',
        position_mm=_clean_vec(el['position_mm']),
        tilt_xyz_deg=nsc_tilt_xyz_from_matrix(R_nsc),
        material=mat,
        parameters=dict(
            x_half_width_mm=hx,
            y_half_width_mm=hy,
            pixels_x=px,
            pixels_y=py,
            data_type=data_type,
            color=2,  # Greyscale
            front_only=front_only,
            polarization=det_pol,
            direction_filter=dir_filter,
        ),
        face_coatings={},
    )


def _compile_high_level_component(
    model: dict[str, Any],
    el: dict[str, Any],
    catalog_set: list[str],
    transfers: list[dict[str, Any]],
    warnings: list[str],
    *,
    strict: bool,
) -> dict[str, Any]:
    """Compile high-level OPE workbench components (lens, plate, mirror, splitter, block)."""
    typ = el['type']
    p = el['parameters']
    R_mat = rotation_xyz(el['rotation_deg'])
    pos = _clean_vec(el['position_mm'])
    tilts = nsc_tilt_xyz_from_matrix(R_mat)

    if typ in ('lens', 'plate'):
        mat_spec = _resolve_material_spec(model, p['medium_id'], catalog_set)
        common_coat = p.get('coating', p.get('smm_coating'))
        coat_f = _resolve_coating_token(f'{el["id"]}.front', p.get('coating_front', common_coat), strict=strict, transfers=transfers)
        coat_b = _resolve_coating_token(f'{el["id"]}.back', p.get('coating_back', common_coat), strict=strict, transfers=transfers)
        side_coat = 'ABSORB' if bool(p.get('absorb_edge', True)) else ''
        diam = float(p['diameter_mm'])
        thick = float(p['thickness_mm'])
        wx = float(p.get('wedge_x_deg', 0.0))
        wy = float(p.get('wedge_y_deg', 0.0))
        wedged = abs(wx) > 1e-9 or abs(wy) > 1e-9

        if typ == 'plate':
            if wedged:
                n_back_loc = rotation_xyz([wx, wy, 0.0])[:, 2]
                back_ang_x = math.degrees(math.atan2(-float(n_back_loc[0]), float(n_back_loc[2])))
                back_ang_y = math.degrees(math.atan2(-float(n_back_loc[1]), float(n_back_loc[2])))
                return dict(
                    source_ids=[el['id']],
                    nsc_type='Cylinder2Volume',
                    comment=f'{el["id"]} (Wedged Plate)',
                    position_mm=pos,
                    tilt_xyz_deg=tilts,
                    material=mat_spec,
                    parameters=dict(
                        radius_a_mm=0.5 * diam,
                        z_length_mm=thick,
                        front_angle_x_deg=0.0,
                        front_angle_y_deg=0.0,
                        back_angle_x_deg=_clean_zero(back_ang_x),
                        back_angle_y_deg=_clean_zero(back_ang_y),
                    ),
                    face_coatings=dict(Side=side_coat, Front=coat_f, Back=coat_b),
                )
            return dict(
                source_ids=[el['id']],
                nsc_type='CylinderVolume',
                comment=f'{el["id"]} (Plate)',
                position_mm=pos,
                tilt_xyz_deg=tilts,
                material=mat_spec,
                parameters=dict(front_r_mm=0.5 * diam, back_r_mm=0.5 * diam, z_length_mm=thick),
                face_coatings=dict(Side=side_coat, Front=coat_f, Back=coat_b),
            )

        if wedged:
            raise ValueError(f'Wedged curved lens {el["id"]!r} is not supported by OpticStudio StandardLens/EvenAsphereLens')
        asph1 = [float(p.get(f'a{k}_1', 0.0)) for k in (4, 6, 8, 10, 12, 14, 16)]
        asph2 = [float(p.get(f'a{k}_2', 0.0)) for k in (4, 6, 8, 10, 12, 14, 16)]
        has_asph = any(abs(v) > 0.0 for v in asph1) or any(abs(v) > 0.0 for v in asph2)
        c1 = 0.5 * float(p.get('clear_diameter1_mm') or diam)
        c2 = 0.5 * float(p.get('clear_diameter2_mm') or diam)
        edge = 0.5 * diam
        params = dict(
            radius1_mm=float(p.get('radius1_mm', 0.0)),
            conic1=float(p.get('conic1', 0.0)),
            clear1_mm=c1,
            edge1_mm=edge,
            thickness_mm=thick,
            radius2_mm=float(p.get('radius2_mm', 0.0)),
            conic2=float(p.get('conic2', 0.0)),
            clear2_mm=c2,
            edge2_mm=edge,
        )
        if has_asph:
            params['asphere1_r4_to_r16'] = asph1
            params['asphere2_r4_to_r16'] = asph2
        return dict(
            source_ids=[el['id']],
            nsc_type='EvenAsphereLens' if has_asph else 'StandardLens',
            comment=f'{el["id"]} ({el.get("name", "Lens")})',
            position_mm=pos,
            tilt_xyz_deg=tilts,
            material=mat_spec,
            parameters=params,
            face_coatings=dict(Side=side_coat, Front=coat_f, Back=coat_b),
        )

    if typ == 'mirror':
        shape = str(p.get('shape', 'circle')).lower()
        max_ap = 0.5 * float(p.get('diameter_mm', 25.0)) if shape == 'circle' else 0.5 * max(float(p.get('width_mm', 25.0)), float(p.get('height_mm', 25.0)))
        coat_spec = p.get('coating', p.get('smm_coating'))
        if coat_spec is None:
            refl = float(p.get('reflectance', 1.0))
            default_coat = 'I.0' if refl >= 1.0 - 1e-9 else format_ope_coating_to_zmx(dict(type='scalar', reflectance=refl, transmittance=max(0.0, 1.0 - refl))) or 'I.0'
            coat = default_coat
        else:
            coat = _resolve_coating_token(el['id'], coat_spec, default_token='I.0', strict=strict, transfers=transfers)
        return dict(
            source_ids=[el['id']],
            nsc_type='StandardSurface',
            comment=f'{el["id"]} (Mirror)',
            position_mm=pos,
            tilt_xyz_deg=tilts,
            material=dict(kind='mirror', name='MIRROR'),
            parameters=dict(
                radius_mm=float(p.get('radius_mm', 0.0)),
                conic=float(p.get('conic', 0.0)),
                max_aperture_mm=max_ap,
                min_aperture_mm=0.0,
            ),
            face_coatings=dict(All=coat),
        )

    if typ == 'splitter':
        shape = str(p.get('shape', 'rectangle')).lower()
        max_ap = 0.5 * float(p.get('diameter_mm', 30.0)) if shape == 'circle' else 0.5 * math.hypot(float(p.get('width_mm', 30.0)), float(p.get('height_mm', 30.0)))
        coat_spec = p.get('coating', p.get('smm_coating'))
        if coat_spec is None:
            coat_spec = dict(type='scalar', reflectance=float(p.get('reflectance', 0.5)), transmittance=float(p.get('transmittance', 0.5)))
        coat = _resolve_coating_token(el['id'], coat_spec, strict=strict, transfers=transfers)
        return dict(
            source_ids=[el['id']],
            nsc_type='StandardSurface',
            comment=f'{el["id"]} (Beamsplitter)',
            position_mm=pos,
            tilt_xyz_deg=tilts,
            material=dict(kind='air', name=''),
            parameters=dict(
                radius_mm=float(p.get('radius_mm', 0.0)),
                conic=float(p.get('conic', 0.0)),
                max_aperture_mm=max_ap,
                min_aperture_mm=0.0,
            ),
            face_coatings=dict(All=coat),
        )

    if typ == 'block':
        max_ap = 0.5 * max(float(p.get('width_mm', 12.0)), float(p.get('height_mm', 12.0)))
        return dict(
            source_ids=[el['id']],
            nsc_type='StandardSurface',
            comment=f'{el["id"]} (Absorbing Block)',
            position_mm=pos,
            tilt_xyz_deg=tilts,
            material=dict(kind='absorb', name='ABSORB'),
            parameters=dict(radius_mm=0.0, conic=0.0, max_aperture_mm=max_ap, min_aperture_mm=0.0),
            face_coatings={},
        )

    raise ValueError(
        f'OPE element {el["id"]!r} of type {typ!r} is not yet supported by generic Zemax NSC export; '
        f'supported types: interface (refract/mirror/splitter/detector/block), lens, plate, mirror, splitter, detector, block.'
    )


def compile_ope_to_nsc_spec(
    model_raw: dict[str, Any],
    *,
    analysis_rays: int = 100000,
    layout_rays: int = 21,
    wave_number: int = 1,
    coherence_length_mm: float = 0.0,
    sampling_method: str = 'Sobol',
    source_shape: str | None = None,
    source_half_width_mm: float | None = None,
    source_half_height_mm: float | None = None,
    detector_half_width_mm: float | None = None,
    detector_half_height_mm: float | None = None,
    detector_pixels: int | None = None,
    detector_data_type: int | None = None,
    detector_polarization: int | None = None,
    min_relative_intensity: float | None = None,
    max_intersections: int | None = None,
    max_segments: int | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Compile any normalized OPE model into a validated `ope-zmx-nsc-spec-v1` OpticStudio NSC prescription."""
    model = normalize_model(import_model(copy.deepcopy(model_raw)))
    ambient_id = model['environment']['medium_id']
    ill = model['illumination']
    if 'extended' in ill:
        raise ValueError('NSC export cannot preserve illumination.extended. Choose a conventional source on a copy before geometry export.')
    tracing = model['tracing']

    # Wavelengths
    raw_waves = list(ill.get('wavelengths_nm') or [])
    if not raw_waves:
        raw_waves = [float(ill['lambda_nm'])]
    waves_nm = [float(w) for w in raw_waves]
    raw_weights = list(ill.get('wavelength_weights') or [])
    wave_weights = [float(raw_weights[i]) if i < len(raw_weights) else 1.0 for i in range(len(waves_nm))]
    if not (1 <= int(wave_number) <= len(waves_nm)):
        raise ValueError(f'wave_number {wave_number} out of range 1..{len(waves_nm)}')

    pol = _extract_polarization(model)
    catalog_set = ['SCHOTT', 'CDGM', 'CORNING', 'MISC']
    transfers: list[dict[str, Any]] = []
    warnings: list[str] = []
    objects: list[dict[str, Any]] = []

    # 1. Source object
    p_src = ill.get('position') if ill.get('position') is not None else ill.get('position_mm', [0.0, 0.0, 0.0])
    r_src = ill.get('rotation') if ill.get('rotation') is not None else ill.get('rotation_deg', [0.0, 0.0, 0.0])
    R_src = rotation_xyz(r_src)
    src_kind = str(ill.get('kind', 'finite')).lower()
    eff_shape = str(source_shape or ill.get('shape', 'circle')).lower()
    src_hx = float(source_half_width_mm) if source_half_width_mm is not None else 0.5 * float(ill.get('width_mm', 10.0))
    src_hy = float(source_half_height_mm) if source_half_height_mm is not None else 0.5 * float(ill.get('height_mm', ill.get('width_mm', 10.0)))

    if src_kind == 'point':
        div_mrad = max(float(ill.get('divergence_x_mrad', 0.0)), float(ill.get('divergence_y_mrad', 0.0)))
        cone_deg = math.degrees(0.5 * div_mrad * 1e-3) if div_mrad > 0 else 5.0
        src_obj = dict(
            source_ids=['__source__'],
            nsc_type='SourcePoint',
            comment='OPE_SOURCE (Point)',
            position_mm=_clean_vec(p_src),
            tilt_xyz_deg=nsc_tilt_xyz_from_matrix(R_src),
            material=dict(kind='air', name=''),
            parameters=dict(
                cone_angle_deg=cone_deg,
                layout_rays=int(layout_rays),
                analysis_rays=int(analysis_rays),
                power=1.0,
                wave_number=int(wave_number),
                coherence_length_mm=float(coherence_length_mm),
                sampling_method=str(sampling_method),
                polarization=copy.deepcopy(pol),
            ),
            face_coatings={},
        )
    else:
        nsc_src_type = 'SourceRectangle' if eff_shape == 'rectangle' else 'SourceEllipse'
        src_obj = dict(
            source_ids=['__source__'],
            nsc_type=nsc_src_type,
            comment=f'OPE_SOURCE ({eff_shape}, {2*src_hx:.3g}x{2*src_hy:.3g}mm)',
            position_mm=_clean_vec(p_src),
            tilt_xyz_deg=nsc_tilt_xyz_from_matrix(R_src),
            material=dict(kind='air', name=''),
            parameters=dict(
                x_half_width_mm=src_hx,
                y_half_width_mm=src_hy,
                source_distance_mm=0.0,
                layout_rays=int(layout_rays),
                analysis_rays=int(analysis_rays),
                power=1.0,
                wave_number=int(wave_number),
                coherence_length_mm=float(coherence_length_mm),
                sampling_method=str(sampling_method),
                polarization=copy.deepcopy(pol),
            ),
            face_coatings={},
        )
    objects.append(src_obj)

    # 2. Optical elements (pair consecutive refractive interfaces sharing an interior glass medium)
    active_elems = [el for el in model['elements'] if el.get('enabled', True)]
    i = 0
    while i < len(active_elems):
        el = active_elems[i]
        typ = el['type']

        if typ == 'detector':
            objects.append(_compile_detector_obj(
                el, is_interface=False, pol=pol,
                detector_half_width_mm=detector_half_width_mm,
                detector_half_height_mm=detector_half_height_mm,
                detector_pixels=detector_pixels,
                detector_data_type=detector_data_type,
                detector_polarization=detector_polarization,
                warnings=warnings,
            ))
            i += 1
            continue

        if typ != 'interface':
            objects.append(_compile_high_level_component(
                model, el, catalog_set, transfers, warnings, strict=strict,
            ))
            i += 1
            continue

        # Explicit `interface` element
        p = el['parameters']
        inter = p['interaction']
        kind = str(inter['kind']).lower()
        if kind == 'detector':
            objects.append(_compile_detector_obj(
                el, is_interface=True, pol=pol,
                detector_half_width_mm=detector_half_width_mm,
                detector_half_height_mm=detector_half_height_mm,
                detector_pixels=detector_pixels,
                detector_data_type=detector_data_type,
                detector_polarization=detector_polarization,
                warnings=warnings,
            ))
            i += 1
            continue

        if kind == 'mirror':
            g = p['geometry']
            _, hx, hy, inner = _aperture_semi_extents(p['aperture'])
            coat = _resolve_coating_token(el['id'], inter.get('coating'), default_token='I.0', strict=strict, transfers=transfers)
            objects.append(dict(
                source_ids=[el['id']],
                nsc_type='StandardSurface',
                comment=f'{el["id"]} (Mirror)',
                position_mm=_clean_vec(el['position_mm']),
                tilt_xyz_deg=nsc_tilt_xyz_from_matrix(rotation_xyz(el['rotation_deg'])),
                material=dict(kind='mirror', name='MIRROR'),
                parameters=dict(
                    radius_mm=float(g.get('radius_mm', 0.0)),
                    conic=float(g.get('conic', 0.0)),
                    max_aperture_mm=max(hx, hy),
                    min_aperture_mm=inner,
                ),
                face_coatings=dict(All=coat),
            ))
            i += 1
            continue

        if kind in ('stop', 'reference', 'plane'):
            warnings.append(f'Skipped non-physical reference/stop interface {el["id"]!r} ({kind}) in NSC solid export.')
            i += 1
            continue

        if kind == 'block':
            _, hx, hy, inner = _aperture_semi_extents(p['aperture'])
            objects.append(dict(
                source_ids=[el['id']],
                nsc_type='StandardSurface',
                comment=f'{el["id"]} (Block)',
                position_mm=_clean_vec(el['position_mm']),
                tilt_xyz_deg=nsc_tilt_xyz_from_matrix(rotation_xyz(el['rotation_deg'])),
                material=dict(kind='absorb', name='ABSORB'),
                parameters=dict(radius_mm=0.0, conic=0.0, max_aperture_mm=max(hx, hy), min_aperture_mm=inner),
                face_coatings={},
            ))
            i += 1
            continue

        if kind == 'refract':
            mb = inter['medium_before']
            ma = inter['medium_after']
            if mb == ambient_id and ma != ambient_id:
                # Find matching exit interface (glass -> ambient)
                if i + 1 < len(active_elems):
                    nxt = active_elems[i + 1]
                    if (
                        nxt['type'] == 'interface'
                        and str(nxt['parameters']['interaction']['kind']).lower() == 'refract'
                        and nxt['parameters']['interaction']['medium_before'] == ma
                        and nxt['parameters']['interaction']['medium_after'] == ambient_id
                    ):
                        objects.append(_compile_paired_glass_volume(
                            model, el, nxt, catalog_set, transfers, strict=strict,
                        ))
                        i += 2
                        continue
                raise ValueError(
                    f'Unpaired glass entry interface {el["id"]!r} ({mb} -> {ma}); '
                    f'Zemax NSC requires closed solid volumes (matching exit interface {ma} -> {ambient_id} immediately following).'
                )
            if mb == ambient_id and ma == ambient_id:
                # Thin air-to-air coated splitter / dummy refractor
                g = p['geometry']
                _, hx, hy, inner = _aperture_semi_extents(p['aperture'])
                coat = _resolve_coating_token(el['id'], inter.get('coating'), strict=strict, transfers=transfers)
                objects.append(dict(
                    source_ids=[el['id']],
                    nsc_type='StandardSurface',
                    comment=f'{el["id"]} (Thin Interface)',
                    position_mm=_clean_vec(el['position_mm']),
                    tilt_xyz_deg=nsc_tilt_xyz_from_matrix(rotation_xyz(el['rotation_deg'])),
                    material=dict(kind='air', name=''),
                    parameters=dict(
                        radius_mm=float(g.get('radius_mm', 0.0)),
                        conic=float(g.get('conic', 0.0)),
                        max_aperture_mm=max(hx, hy),
                        min_aperture_mm=inner,
                    ),
                    face_coatings=dict(All=coat) if coat else {},
                ))
                i += 1
                continue
            raise ValueError(
                f'Unsupported interface medium transition at {el["id"]!r}: {mb!r} -> {ma!r} '
                f'(cemented multi-glass doublets must be grouped or separated by a thin air gap for NSC export).'
            )

        raise ValueError(f'Unsupported interface interaction kind {kind!r} at {el["id"]!r} for Zemax NSC export.')

    # 3. NSC trace limits
    eff_min_rel = float(min_relative_intensity) if min_relative_intensity is not None else max(float(tracing.get('min_relative_weight', 1e-6)), 1e-7)
    eff_max_int = int(max_intersections) if max_intersections is not None else max(200, int(tracing.get('max_events', 30)) * 4)
    eff_max_seg = int(max_segments) if max_segments is not None else max(400, eff_max_int * 2)

    return dict(
        schema=SCHEMA,
        model_id=model['id'],
        name=model['name'],
        wavelengths_nm=waves_nm,
        wavelength_weights=wave_weights,
        primary_wavelength_index=int(wave_number),
        glass_catalogs=catalog_set,
        polarization=pol,
        nsc_settings=dict(
            max_intersections_per_ray=eff_max_int,
            max_segments_per_ray=eff_max_seg,
            min_relative_ray_intensity=eff_min_rel,
            min_absolute_ray_intensity=1e-12,
            simple_ray_splitting=False,
            glue_distance_mm=1e-7,
            split_nsc_rays=bool(tracing.get('fresnel_split', True)),
            use_polarization=True,
        ),
        objects=objects,
        coating_transfer=dict(
            direction='ope_to_zmx_nsc',
            surfaces=transfers,
            preserved=sum(1 for t in transfers if t['status'] == 'preserved'),
            lossy=sum(1 for t in transfers if t['status'] == 'lossy'),
        ),
        warnings=warnings,
    )


def export_ope_to_zmx_nsc(
    model_raw: dict[str, Any],
    out_path: str | Path,
    *,
    trace: bool = False,
    zrd_summary: bool = False,
    detector_csv_dir: str | Path | None = None,
    install=None,
    cache=None,
    timeout: int = 300,
    force: bool = False,
    **spec_kwargs,
) -> dict[str, Any]:
    """Compile an OPE optical model to native OpticStudio `MODE NSC` `.zmx` via ZOS-API with readback verification."""
    out_p = Path(out_path)
    if out_p.exists() and not force:
        raise FileExistsError(f'Output exists; use force=True: {out_p}')
    spec = compile_ope_to_nsc_spec(model_raw, **spec_kwargs)
    from .zemax import DEFAULT_INSTALL, run_native_nsc

    res = run_native_nsc(
        spec,
        out_p,
        trace=bool(trace or zrd_summary or detector_csv_dir is not None),
        zrd_summary=bool(zrd_summary),
        detector_csv_dir=detector_csv_dir,
        install=install or DEFAULT_INSTALL,
        cache=cache,
        timeout=timeout,
    )
    return dict(
        schema='ope-zmx-nsc-export-v1',
        path=str(out_p.resolve()),
        engine='zosapi-native-nsc',
        saved_model_reopen_checked=bool(res.get('saved_model_reopen_checked', True)),
        objects_count=len(spec['objects']),
        coating_transfer=spec['coating_transfer'],
        warnings=spec['warnings'],
        nsc_spec=spec,
        readback=res.get('readback'),
        ray_trace=res.get('ray_trace'),
        detectors=res.get('detectors'),
        zrd_routes=res.get('zrd_routes'),
        connection=res.get('connection'),
    )
