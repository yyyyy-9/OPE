"""Checked UTF-16LE Zemax (.zmx) prescription writer with lossless MFE and coating-provenance passthrough."""
import copy
from pathlib import Path
import numpy as np

from .exchange_coatings import (
    encode_coating_provenance,
    format_ope_coating_to_zmx,
    strip_provenance_notes,
    verify_coating_provenance,
)
from .exchange_publish import prepare_zmx_export, staged_file
from .zmx_agf import _matrix_from_ope_euler, _ope_euler_from_matrix


def build_zmx_text(exchange_raw, out_path, *, agf_dir=None, strict=False):
    """Publish a UTF-16LE prescription only after the staged file passes readback."""
    prepared = prepare_zmx_export(exchange_raw, strict=strict)
    with staged_file(out_path) as stage:
        result = _write_checked_zmx(prepared, stage, agf_dir=agf_dir)
    result['coating_transfer'] = prepared.coating_transfer
    result['exchange']['metadata']['coating_transfer'] = prepared.coating_transfer
    return result


def _cb_parm(item, long_key, short_key, default=0.0):
    return float(item[long_key]) if long_key in item else float(item.get(short_key, default))


def _emit_header(ex, all_notes):
    cfg = ex['configuration']
    meta = ex.get('metadata', {})
    waves_nm = [float(w) for w in ex['wavelengths_nm']]
    weights = meta.get('wavelength_weights', meta.get('native_wavelength_weights', [1.0] * len(waves_nm)))
    primary = int(meta.get('native_primary_wavelength_index', 1))
    afocal = 1 if meta.get('afocal_image_space') else 0
    ft_code = {'Angle': 0, 'ObjectHeight': 1, 'ParaxialImageHeight': 2, 'RealImageHeight': 3}.get(cfg['field_type'], 0)
    fn_code = 1 if cfg.get('field_normalization') == 'Rectangular' else 0
    raim_code = {'Off': 0, 'Paraxial': 1, 'Real': 2}.get(cfg.get('ray_aiming', 'Off'), 0)
    ropd_code = {'Absolute': 0, 'Infinity': 1, 'ExitPupil': 2, 'Absolute2': 3}.get(meta.get('native_reference_opd', 'ExitPupil'), 2)

    note_lines_out = []
    for idx_n, ln in enumerate(all_notes):
        if idx_n > 0:
            note_lines_out.append('NOTE 4')
        note_lines_out.append(f'NOTE 0 {ln}')
    out = [
        'VERS 250606 315 20120530 20120530',
        'MODE SEQ',
        f'NAME {ex.get("name", "")}',
        *note_lines_out,
        'UNIT MM X W X CM MR CPMM LU',
    ]
    ap_t = cfg['aperture_type']
    ap_v = float(cfg['aperture_value'])
    if ap_t == 'EntrancePupilDiameter':
        out.append(f'ENPD {ap_v:.14g}')
    elif ap_t == 'ObjectSpaceNA':
        out.append(f'OBNA {ap_v:.14g}')
    else:
        out.append('FLOA')
    out.append(
        f'ENVD {float(meta.get("native_temperature_c", 20.0)):g} '
        f'{float(meta.get("native_pressure", 1.0)):g} {1 if meta.get("adjust_index_to_environment") else 0}'
    )
    gcat_list = []
    for cat in list(meta.get('native_glass_catalogs') or []) + ['SCHOTT', 'CDGM', 'CORNING', 'MISC']:
        c_u = str(cat).strip().upper()
        if c_u and c_u not in gcat_list:
            gcat_list.append(c_u)
    out.append('GCAT ' + ' '.join(gcat_list))
    out.append(f'RAIM 0 {raim_code} 1 1 {1 if cfg.get("robust_ray_aiming") else 0} 0 0 0 0 1')
    out.append('SDMA 0 1 0')
    fields = cfg['fields']
    out.append(f'FTYP {ft_code} 0 {len(fields)} {len(waves_nm)} {fn_code} 0 {afocal} 2')
    out.append(f'ROPD {ropd_code}')
    out.append('XFLN ' + ' '.join(str(float(f['x'])) for f in fields))
    out.append('YFLN ' + ' '.join(str(float(f['y'])) for f in fields))
    out.append('FWGN ' + ' '.join(str(float(f['weight'])) for f in fields))
    for wi, w_nm in enumerate(waves_nm, 1):
        wt = float(weights[wi - 1]) if wi - 1 < len(weights) else 1.0
        out.append(f'WAVM {wi} {w_nm / 1000.0:.16g} {wt:g}')
    out.append(f'PWAV {primary}')
    return out


def _emit_glas(role, mat, indices_after):
    if role == 'mirror':
        return '  GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0'
    if role in ('object', 'image', 'reference'):
        if mat and mat.get('model') == 'catalog' and mat.get('name'):
            return f'  GLAS {mat["name"]} 0 0 1.5 40 0 0 0 0 0 0'
        if mat and mat.get('model') == 'model_glass':
            return f'  GLAS ___BLANK 1 0 {float(mat["nd"]):.17g} {float(mat["vd"]):.17g} {float(mat.get("dpgf", 0.0)):.17g} 0 0 0 0'
        n_ref = float(indices_after[0]) if indices_after else 1.0
        if role in ('object', 'reference') and abs(n_ref - 1.0) > 1e-12:
            return f'  GLAS ___BLANK 1 0 {n_ref:.17g} 0 0 0 0 0 0'
        return None
    m_model = (mat or {}).get('model', 'constant')
    if m_model == 'catalog' and mat.get('name'):
        return f'  GLAS {mat["name"]} 0 0 1.5 40 0 0 0 0 0 0'
    if m_model == 'model_glass':
        return f'  GLAS ___BLANK 1 0 {float(mat["nd"]):.17g} {float(mat["vd"]):.17g} {float(mat.get("dpgf", 0.0)):.17g} 0 0 0 0'
    n_val = float(indices_after[0]) if indices_after else 1.0
    if abs(n_val - 1.0) <= 1e-12:
        return None
    return f'  GLAS ___BLANK 1 0 {n_val:.17g} 0 0 0 0 0 0'


def _emit_aperture(ap, sd, dec=None, native_ap_type=None):
    dx = float(dec[0]) if dec else 0.0
    dy = float(dec[1]) if dec else 0.0
    sh = ap['shape']
    w, h, inner = float(ap['width_mm']), float(ap['height_mm']), float(ap.get('inner_mm', 0.0))
    if sh == 'unbounded':
        return ['  FLAP'] if (native_ap_type == 'FloatingAperture' and sd <= 1e-12) else []
    if sh in ('circle', 'annular'):
        if native_ap_type == 'FloatingAperture' and inner == 0.0 and abs(dx) + abs(dy) == 0.0:
            return ['  FLAP']
        return [f'  CLAP {inner / 2.0:.14g} {w / 2.0:.14g} {dx:.14g} {dy:.14g}']
    if sh == 'rectangle':
        return [f'  SQAP {w / 2.0:.14g} {h / 2.0:.14g} {dx:.14g} {dy:.14g}']
    if sh == 'ellipse':
        return [f'  ELAP {w / 2.0:.14g} {h / 2.0:.14g} {dx:.14g} {dy:.14g}']
    return ['  FLAP']


def _emit_coordbrk_body(item, *, ignored=False):
    hide_flag = 1 if ignored else 0
    return [
        f'  COMM {item["id"]}',
        '  TYPE COORDBRK',
        f'  HIDE 0 0 0 0 0 {hide_flag} 0 0 0 0 0 0 0',
        f'  PARM 1 {_cb_parm(item, "decenter_x_mm", "dx"):.16g}',
        f'  PARM 2 {_cb_parm(item, "decenter_y_mm", "dy"):.16g}',
        f'  PARM 3 {_cb_parm(item, "tilt_x_deg", "rx"):.16g}',
        f'  PARM 4 {_cb_parm(item, "tilt_y_deg", "ry"):.16g}',
        f'  PARM 5 {_cb_parm(item, "tilt_z_deg", "rz"):.16g}',
        f'  PARM 6 {int(item.get("order", 0))}',
        f'  DISZ {float(item.get("thickness_mm", 0.0)):.16g}',
    ]


def _emit_ignored_surface_body(ig):
    """Serialize a dormant (HIDE/IGNR) surface once for both native-layout and anchored-3D emitters."""
    if ig['type'] == 'CoordinateBreak':
        return _emit_coordbrk_body(ig, ignored=True)
    st = 'EVENASPH' if ig['type'] == 'EvenAspheric' else 'STANDARD'
    rad = float(ig.get('radius_mm', 0.0))
    curv = 0.0 if rad == 0.0 else 1.0 / rad
    lines = [
        f'  COMM {ig["id"]}',
        f'  TYPE {st}',
        f'  CURV {curv:.18g} 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        f'  CONI {float(ig.get("conic", 0.0)):.16g}',
        f'  DISZ {float(ig.get("thickness_mm", 0.0)):.16g}',
    ]
    if st == 'EVENASPH':
        cmap = {int(t['power']) // 2: float(t['value']) for t in ig.get('even_coefficients', [])}
        lines.extend(f'  PARM {p_i} {cmap.get(p_i, 0.0):.16g}' for p_i in range(1, 9))
    gl = _emit_glas(ig.get('role', 'refract'), ig.get('material'), ig.get('indices_after', [1.0]))
    if gl:
        lines.append(gl)
    sd_ig = float(ig.get('semi_diameter_mm', 0.0))
    lines.append(f'  DIAM {sd_ig:.14g} 1 0 0 1 ""')
    if 'aperture' in ig:
        lines.extend(_emit_aperture(ig['aperture'], sd_ig, ig.get('native_aperture_decenter_mm'), ig.get('native_aperture_type')))
    ct_ig = _emit_coat(ig)
    if ct_ig:
        lines.append(ct_ig)
    return lines


def _emit_surface_geometry(r):
    ext = r.get('ope_surface_extension') or {}
    rad = float(r['radius_mm'])
    curv = 0.0 if rad == 0.0 else 1.0 / rad
    lines = []
    if ext.get('kind') == 'grating':
        grooves_mm = float(ext.get('grooves_mm', 600.0))
        order = int(ext.get('order', 1))
        g_ang = float(ext.get('groove_angle_deg', 180.0)) % 360.0
        if abs(g_ang - 180.0) <= 1e-6:
            g_sign = 1
        elif abs(g_ang) <= 1e-6 or abs(g_ang - 360.0) <= 1e-6:
            g_sign = -1
        else:
            raise ValueError(
                f"Zemax DGRATING requires grooves along local X (groove_angle_deg=180 or 0); "
                f"rotate surface Rz instead at surface {r['id']} (got {g_ang:g} deg)"
            )
        lines.extend(['  TYPE DGRATING', f'  CURV {curv:.18g} 0 0 0 0 ""', '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0'])
        if float(r['conic']) != 0.0:
            lines.append(f'  CONI {float(r["conic"]):.16g}')
        lines.extend([f'  PARM 1 {grooves_mm / 1000.0:.16g}', f'  PARM 2 {int(g_sign * order)}'])
        return lines
    if ext.get('profile') == 'zernike':
        z_idx = str(ext.get('zernike_indexing', 'fringe')).lower()
        if z_idx == 'fringe':
            st = 'FZERNIKE'
        elif z_idx == 'noll':
            st = 'SZERNIKE'
        else:
            raise ValueError(
                f"Zemax supports Fringe (FZERNIKE) and Standard/Noll (SZERNIKE) Zernike indexing, not {z_idx!r} at surface {r['id']}"
            )
        coeffs = [float(v) for v in (ext.get('zernike_coeff_mm') or ())]
        norm_r = float(ext.get('zernike_radius_mm') or float(r.get('semi_diameter_mm', 1.0)) or 1.0)
        lines.extend([f'  TYPE {st}', f'  CURV {curv:.18g} 0 0 0 0 ""', '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0'])
        if float(r['conic']) != 0.0:
            lines.append(f'  CONI {float(r["conic"]):.16g}')
        lines.extend([f'  XDAT 1 {len(coeffs)}', f'  XDAT 2 {norm_r:.16g}'])
        lines.extend(f'  XDAT {2 + zk} {zc:.16g}' for zk, zc in enumerate(coeffs, 1))
        return lines
    if ext.get('profile') in ('cylinder_u', 'cylinder_v'):
        lines.append('  TYPE TOROIDAL')
        if ext['profile'] == 'cylinder_u':
            lines.extend(['  CURV 0 0 0 0 0 ""', '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0'])
            if float(r['conic']) != 0.0:
                lines.append(f'  CONI {float(r["conic"]):.16g}')
            lines.append(f'  PARM 2 {rad:.16g}')
        else:
            lines.extend([f'  CURV {curv:.18g} 0 0 0 0 ""', '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0'])
            if float(r['conic']) != 0.0:
                lines.append(f'  CONI {float(r["conic"]):.16g}')
            lines.append('  PARM 2 0')
        return lines
    st = 'EVENASPH' if r['surface_type'] == 'even_asphere' else 'STANDARD'
    lines.extend([f'  TYPE {st}', f'  CURV {curv:.18g} 0 0 0 0 ""', '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0'])
    if float(r['conic']) != 0.0:
        lines.append(f'  CONI {float(r["conic"]):.16g}')
    if st == 'EVENASPH':
        cmap = {int(t['power']) // 2: float(t['value']) for t in r.get('even_coefficients', [])}
        lines.extend(f'  PARM {p_i} {cmap.get(p_i, 0.0):.16g}' for p_i in range(1, 9))
    return lines


def _diam_solve_code(cfg, r, *, is_obj=False):
    if is_obj:
        return 0
    if cfg['aperture_type'] == 'FloatByStopSize' and r['id'] == cfg['stop_id']:
        return 1
    if r['aperture']['shape'] == 'unbounded' and r.get('native_semi_diameter_solve') == 'Automatic':
        return 0
    return 1


def _emit_coat(r):
    tok = format_ope_coating_to_zmx(r.get('coating'))
    return f'  COAT {tok}' if tok else None


def _emit_native_layout(out, ex):
    rows, cfg, meta = ex['rows'], ex['configuration'], ex.get('metadata', {})
    gref = int(meta.get('global_reference_surface', 1))
    out.append(f'GLRS {gref} 0')
    breaks = {int(b['native_surface']): b for b in meta.get('coordinate_breaks', [])}
    ignored = {int(ig['native_surface']): ig for ig in meta.get('ignored_surfaces', [])}
    active = {int(r['native_surface']): r for r in rows}
    total_n = len(rows) + len(breaks) + len(ignored)
    origins = []
    for s_idx in range(total_n):
        origins.append(s_idx)
        out.append(f'SURF {s_idx}')
        if s_idx in breaks:
            out.extend(_emit_coordbrk_body(breaks[s_idx], ignored=False))
        elif s_idx in ignored:
            out.extend(_emit_ignored_surface_body(ignored[s_idx]))
        else:
            r = active[s_idx]
            out.append(f'  COMM {r["id"]}')
            if r['id'] == cfg['stop_id']:
                out.append('  STOP')
            out.extend(_emit_surface_geometry(r))
            nt = r.get('native_thickness_mm', r.get('thickness_mm'))
            out.append('  DISZ INFINITY' if nt is None else f'  DISZ {float(nt):.16g}')
            gl = _emit_glas(r['role'], r.get('material'), r.get('indices_after', [1.0]))
            if gl:
                out.append(gl)
            sd = float(r['semi_diameter_mm'])
            out.append(f'  DIAM {sd:.14g} {_diam_solve_code(cfg, r, is_obj=(s_idx == 0))} 0 0 1 ""')
            if s_idx > 0:
                out.extend(_emit_aperture(r['aperture'], sd, r.get('native_aperture_decenter_mm'), r.get('native_aperture_type')))
            ct = _emit_coat(r)
            if ct:
                out.append(ct)
    return origins


def _emit_synthetic_layout(out, ex):
    rows, cfg, meta = ex['rows'], ex['configuration'], ex.get('metadata', {})
    r0 = rows[0]
    has_3d = (
        any(r.get('position_mm') is not None or r.get('rotation_deg') is not None for r in rows[1:])
        or (r0.get('rotation_deg') is not None and np.max(np.abs(_matrix_from_ope_euler(r0['rotation_deg']) - np.eye(3))) > 1e-10)
    )
    glrs_line_idx = len(out)
    out.append('GLRS 1 0')
    origins = []
    gref_target_id = meta.get('global_reference_id')
    gref_surf_idx = None
    first_real_surf_idx = None

    def next_surf(origin_surface=None):
        idx = len(origins)
        origins.append(origin_surface)
        out.append(f'SURF {idx}')
        return idx

    cur_p = np.array(rows[1]['position_mm'], float) if (has_3d and len(rows) > 1 and rows[1].get('position_mm') is not None) else np.zeros(3)
    cur_R = _matrix_from_ope_euler(r0['rotation_deg']) if (has_3d and r0.get('rotation_deg') is not None) else np.eye(3)

    # Surface 0 (OBJECT)
    next_surf(r0.get('native_surface'))
    out.extend([
        f'  COMM {r0["id"]}',
        '  TYPE STANDARD',
        '  CURV 0.0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0',
        '  DISZ INFINITY' if r0['thickness_mm'] is None else f'  DISZ {float(r0["thickness_mm"]):.16g}',
        '  DIAM 0 0 0 0 1 ""',
    ])
    gl0 = _emit_glas('object', r0.get('material'), r0.get('indices_after', [1.0]))
    if gl0:
        out.append(gl0)
    ct0 = _emit_coat(r0)
    if ct0:
        out.append(ct0)

    anchored = {}
    for ig in meta.get('ignored_row_anchors', []):
        if 'before_id' in ig:
            anchored.setdefault(ig['before_id'], []).append(ig)

    for idx in range(1, len(rows)):
        r = rows[idx]
        for ig in anchored.get(r['id'], []):
            next_surf(ig.get('native_surface'))
            out.extend(_emit_ignored_surface_body(ig))

        if has_3d and idx >= 1:
            target_p = np.array(r['position_mm'], float) if r.get('position_mm') is not None else cur_p.copy()
            target_R = _matrix_from_ope_euler(r.get('rotation_deg') or [0., 0., 0.])
            if idx == 1:
                p0_ref = np.array(r0.get('position_mm') or [0., 0., 0.], float)
                dp_s1 = cur_R.T @ (target_p - p0_ref)
                dp_local = np.array([dp_s1[0], dp_s1[1], 0.0], float)
            else:
                dp_local = cur_R.T @ (target_p - cur_p)
            R_rel = cur_R.T @ target_R
            if np.max(np.abs(dp_local[:2])) > 1e-10 or np.max(np.abs(R_rel - np.eye(3))) > 1e-10:
                neg_eul = _ope_euler_from_matrix(R_rel.T)
                next_surf()
                out.extend([
                    f'  COMM CB_{r["id"]}',
                    '  TYPE COORDBRK',
                    '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0',
                    f'  PARM 1 {float(dp_local[0]):.16g}',
                    f'  PARM 2 {float(dp_local[1]):.16g}',
                    f'  PARM 3 {-neg_eul[0]:.16g}',
                    f'  PARM 4 {-neg_eul[1]:.16g}',
                    f'  PARM 5 {-neg_eul[2]:.16g}',
                    '  PARM 6 0',
                    '  DISZ 0',
                ])
            cur_p, cur_R = target_p, target_R

        s_created = next_surf(r.get('native_surface'))
        if first_real_surf_idx is None:
            first_real_surf_idx = s_created
        if gref_target_id and r['id'] == gref_target_id:
            gref_surf_idx = s_created
        elif (
            gref_target_id is None
            and gref_surf_idx is None
            and has_3d
            and r.get('position_mm') is not None
            and np.max(np.abs(np.asarray(r['position_mm'], float))) <= 1e-11
            and np.max(np.abs(_matrix_from_ope_euler(r.get('rotation_deg', [0., 0., 0.])) - np.eye(3))) <= 1e-11
        ):
            gref_surf_idx = s_created
        out.append(f'  COMM {r["id"]}')
        if r['id'] == cfg['stop_id']:
            out.append('  STOP')
        out.extend(_emit_surface_geometry(r))
        if idx == len(rows) - 1:
            disz_val = 0.0
        elif has_3d:
            next_p = np.array(rows[idx + 1]['position_mm'], float)
            disz_val = float(cur_R[:, 2] @ (next_p - cur_p))
            cur_p = cur_p + cur_R[:, 2] * disz_val
        else:
            disz_val = float(r['thickness_mm'])
        out.append(f'  DISZ {disz_val:.16g}')
        gl = _emit_glas(r['role'], r.get('material'), r.get('indices_after', [1.0]))
        if gl:
            out.append(gl)
        sd = float(r['semi_diameter_mm'])
        out.append(f'  DIAM {sd:.14g} {_diam_solve_code(cfg, r)} 0 0 1 ""')
        out.extend(_emit_aperture(r['aperture'], sd, r.get('native_aperture_decenter_mm'), r.get('native_aperture_type')))
        ct = _emit_coat(r)
        if ct:
            out.append(ct)

    resolved_glrs = gref_surf_idx if gref_surf_idx is not None else (first_real_surf_idx if first_real_surf_idx is not None else 1)
    out[glrs_line_idx] = f'GLRS {resolved_glrs} 0'
    return origins


def _apply_mfe_passthrough(out, meta, written_surface_origins):
    written_surface_count = len(written_surface_origins)
    mfe_meta = meta.get('native_merit_function')
    if not (isinstance(mfe_meta, dict) and mfe_meta.get('lines')):
        return [], dict(status='not_applicable', preserved=False, operand_count=0)
    mfe_lines_src = [str(ln) for ln in mfe_meta['lines']]
    src_surf_count = int(mfe_meta.get('source_surface_count', -1))
    src_total_cfg = int(mfe_meta.get('source_total_configs', 1))
    src_cfg = int(mfe_meta.get('source_config', 1))
    max_conf = mfe_meta.get('max_conf_referenced')
    op_count = int(mfe_meta.get('operand_count', len(mfe_lines_src)))
    indices_unchanged = (
        src_surf_count > 0
        and written_surface_count == src_surf_count
        and all(orig == idx for idx, orig in enumerate(written_surface_origins))
    )
    multiconfig_compatible = src_total_cfg <= 1 or (src_cfg == 1 and (max_conf is None or int(max_conf) <= 1))
    if not indices_unchanged:
        return [], dict(
            status='dropped_surface_numbering_changed', preserved=False, operand_count=op_count,
            source_surface_count=src_surf_count, exported_surface_count=written_surface_count,
            reason=(
                f'Surface numbering changed ({src_surf_count} -> {written_surface_count} surfaces, '
                'or surface indices shifted); original raw MFE lines were not auto-remapped.'
            ),
        )
    if not multiconfig_compatible:
        return [], dict(
            status='dropped_multiconfig_baked_to_single', preserved=False, operand_count=op_count,
            source_surface_count=src_surf_count, exported_surface_count=written_surface_count,
            source_config=src_cfg, source_total_configs=src_total_cfg, max_conf_referenced=max_conf,
            reason=(
                f'Multi-configuration source (config {src_cfg}/{src_total_cfg}, max CONF={max_conf}) '
                'was baked to a single-configuration .zmx; raw MFE lines were not emitted to avoid invalid CONF references.'
            ),
        )
    out.extend(mfe_lines_src)
    return list(mfe_lines_src), dict(
        status='preserved', preserved=True, operand_count=op_count,
        source_surface_count=src_surf_count, exported_surface_count=written_surface_count,
        source_config=src_cfg, source_total_configs=src_total_cfg,
    )


def _verify_zmx_readback(ex, readback, emitted_mfe_lines, prov_notes):
    ex_for_check = copy.deepcopy(ex)
    model_glass_active = False
    for r_exp, r_act in zip(ex_for_check['rows'], readback['rows']):
        m_exp = r_exp.get('material') or {}
        m_act = r_act.get('material') or {}
        if m_exp.get('model') == 'model_glass' and float(m_exp.get('vd', 0.0)) > 0.0:
            if (
                m_act.get('model') == 'model_glass'
                and abs(float(m_exp['nd']) - float(m_act['nd'])) <= 1e-11
                and abs(float(m_exp['vd']) - float(m_act['vd'])) <= 1e-11
                and abs(float(m_exp.get('dpgf', 0.0)) - float(m_act.get('dpgf', 0.0))) <= 1e-11
                and all(abs(float(a) - float(b)) < 5e-4 for a, b in zip(r_exp['indices_after'], r_act['indices_after']))
            ):
                r_exp['indices_after'] = list(r_act['indices_after'])
                model_glass_active = True
        elif model_glass_active and r_exp['role'] in ('mirror', 'image', 'reference'):
            if all(abs(float(a) - float(b)) < 5e-4 for a, b in zip(r_exp['indices_after'], r_act['indices_after'])):
                r_exp['indices_after'] = list(r_act['indices_after'])
        else:
            model_glass_active = False

        exp_coat = format_ope_coating_to_zmx(r_exp.get('coating'))
        act_coat = format_ope_coating_to_zmx(r_act.get('coating'))
        if exp_coat != act_coat:
            raise ValueError(f'ZMX readback coating mismatch at {r_exp["id"]}: {exp_coat!r} -> {act_coat!r}')
        ext_exp, ext_act = r_exp.get('ope_surface_extension'), r_act.get('ope_surface_extension')
        if ext_exp is not None:
            if ext_act is None:
                raise ValueError(f'ZMX readback dropped ope_surface_extension at {r_exp["id"]}')
            if ext_exp.get('kind') == 'grating':
                if ext_act.get('kind') != 'grating' or abs(float(ext_exp['grooves_mm']) - float(ext_act['grooves_mm'])) > 1e-9:
                    raise ValueError(f'ZMX readback DGRATING mismatch at {r_exp["id"]}')
                if ext_exp.get('grating_mode', 'reflection') != ext_act.get('grating_mode', 'reflection'):
                    raise ValueError(f'ZMX readback DGRATING mode mismatch at {r_exp["id"]}')
            elif ext_exp.get('profile') == 'zernike':
                if ext_act.get('profile') != 'zernike' or ext_exp.get('zernike_indexing', 'fringe') != ext_act.get('zernike_indexing', 'fringe'):
                    raise ValueError(f'ZMX readback Zernike indexing mismatch at {r_exp["id"]}')
                ce = [float(v) for v in ext_exp.get('zernike_coeff_mm', ())]
                ca = [float(v) for v in ext_act.get('zernike_coeff_mm', ())]
                if len(ce) != len(ca) or any(abs(a - b) > 1e-11 for a, b in zip(ce, ca)):
                    raise ValueError(f'ZMX readback Zernike coefficients mismatch at {r_exp["id"]}')
            elif ext_exp.get('profile') in ('cylinder_u', 'cylinder_v'):
                if ext_act.get('profile') != ext_exp.get('profile'):
                    raise ValueError(f'ZMX readback cylindrical TOROIDAL mismatch at {r_exp["id"]}')

    if emitted_mfe_lines:
        rb_mfe = (readback.get('metadata') or {}).get('native_merit_function') or {}
        if list(rb_mfe.get('lines') or []) != emitted_mfe_lines:
            raise ValueError('ZMX readback merit function passthrough mismatch')
    verify_coating_provenance(prov_notes, readback)

    from .zemax import check_build
    check_build(ex_for_check, readback)


def _write_checked_zmx(prepared, out_path, *, agf_dir=None):
    ex = prepared.prescription
    meta = ex.get('metadata', {})
    user_notes = strip_provenance_notes(meta.get('native_notes') or [])
    prov_notes = encode_coating_provenance(prepared.coating_transfer)
    out = _emit_header(ex, user_notes + prov_notes)

    use_native_layout = bool(meta.get('use_native_layout') and ('coordinate_breaks' in meta or 'ignored_surfaces' in meta))
    written_origins = _emit_native_layout(out, ex) if use_native_layout else _emit_synthetic_layout(out, ex)
    emitted_mfe_lines, mfe_transfer = _apply_mfe_passthrough(out, meta, written_origins)

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(('\ufeff' + '\r\n'.join(out) + '\r\n').encode('utf-16-le'))
    from .zemax_file import extract_zmx_text
    readback = extract_zmx_text(target, agf_dir=agf_dir)
    _verify_zmx_readback(ex, readback, emitted_mfe_lines, prov_notes)
    readback.setdefault('metadata', {})['merit_function_transfer'] = mfe_transfer
    return dict(
        exchange=readback,
        engine='python-zmx-text',
        saved_model_reopen_checked=True,
        merit_function_transfer=mfe_transfer,
    )
