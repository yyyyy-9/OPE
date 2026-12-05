"""License-free pure-Python Zemax (.zmx + .AGF) reader and writer.

Produces and consumes the exact `ope-lens-exchange-v1` interchange format without
requiring OpticStudio or a ZOS-API license. Supports:
- UTF-16 (LE/BE) and UTF-8/ANSI .zmx files
- Standard, Even Asphere (A2..A16), Coordinate Break (Order 0 & 1), inline Surface Tilt/Decenter (SCBD 1/2), Coordinate Return (SCBD 3 / COOR), MIRROR
- Ignored surfaces (HIDE), Global Coordinate Reference Surface (GLRS), Afocal (FTYP), FloatByStopSize (FLOA)
- Multi-pass pickups (PPAR, PZUP, GLAS pickup, CURV/CONI pickup)
- Multi-Configuration operands (--config N: IGNR, IGNM, THIC, CRVT/CURV, CONN/CONI, GLSS, COTN, PRAM/PARM, EDVA, SDIA/APMX/APMN/MCSD, WAVE, WLWT, PRWV, XFIE, YFIE, FWGT, APER, STPS, AFOC, TEMP, PRES) with strict fail-fast on unsupported geometry directives
- .AGF glass catalog formulas (1..13) + built-in laser/optical glass library + [M] Model Glass
"""
import copy
import math
import os
import re
from pathlib import Path
import numpy as np
from .interchange import text, validate

from .exchange_coatings import decode_coating_provenance, format_ope_coating_to_zmx, parse_zmx_coating_to_ope
from .zmx_agf import (
    BUILTIN_GLASSES,
    _NOTE_LINE_RE,
    _ZMX_TOKEN_RE,
    _agf_search_dirs,
    _apply_cb_transform,
    _clean_zero,
    _eval_agf_formula,
    _fmt,
    _load_agf_catalog,
    _matrix_from_ope_euler,
    _model_glass_index,
    _ope_euler_from_matrix,
    _read_zmx_lines,
    _reflect_vec,
    _rx,
    _ry,
    _rz,
    _snell_vec,
    _tokenize_zmx,
)
from .zmx_envelope import (
    _diagnose_return_glass_intersections,
    _envelope_pupil_samples,
    resolve_missing_diam_apertures,
)
from .zmx_writer import _write_checked_zmx, build_zmx_text
from .zmx_nonseq import (
    _attach_ignored_row_anchors,
    _strip_ignored_from_exchange,
    inspect_zmx_configs,
    inspect_zmx_summary,
    merge_zmx_configs_to_nonseq,
    split_zmx_configs,
    strip_ignored_zmx_surfaces,
)
from .zmx_nsc import (
    compile_ope_to_nsc_spec,
    export_ope_to_zmx_nsc,
)

def extract_zmx_text(model_path, *, config=None, agf_dir=None):
    """Parse a .zmx file directly in Python and return a validated ope-lens-exchange-v1 dict."""
    lines = _read_zmx_lines(model_path)
    unit_code = 'MM'
    aperture_type = 'EntrancePupilDiameter'
    aperture_value = 10.0
    floa_pending = False
    afocal = False
    ray_aiming = 'Off'
    robust_aiming = False
    field_type = 'Angle'
    field_norm = 'Radial'
    global_ref = 1
    primary_wave = 1
    temp_c = 20.0
    pressure_atm = 1.0
    adjust_env = False
    ref_opd = 'ExitPupil'
    catalogs = []
    wavs_dict = {}
    xfln, yfln, fwgn = [], [], []
    vdxn, vdyn, vcxn, vcyn, vann = [], [], [], [], []
    ftyp_nfields = None
    ftyp_nwaves = None
    mnum_configs = 1
    mnum_active = 1
    section = 'header'
    mce_rows = []
    mfe_lines = []
    native_notes = []
    surfaces = []
    cur = None

    _NON_MCE_TRAILER_TAGS = {
        'TOL', 'TOFF', 'PFIL', 'LANG', 'GSTD', 'NSCD', 'COFN', 'LUID', 'EERA',
        'IWDP', 'PUSH', 'OMMA', 'HYPR', 'POLS', 'AUTH', 'PUPD', 'MFOL',
    }
    # Well-known Merit Function Editor (MFE) operands that can never appear as MCE operands.
    # If an exotic .zmx places MFE rows after MNUM/MCE, hitting any of these closes the MCE block cleanly.
    _MFE_BREAK_MCE_TAGS = {
        'MFO', 'DMFS', 'MFLL', 'BLNK', 'CONF', 'RAID', 'RAED',
        'REAA', 'REAB', 'REAC', 'REAX', 'REAY', 'REAZ',
        'RAGA', 'RAGB', 'RAGC', 'RAGX', 'RAGY', 'RAGZ', 'RANG',
        'OPDX', 'OPDC', 'OPDM', 'OPTH', 'EFFL', 'TOTR',
        'DIFF', 'SUMM', 'PROD', 'DIVI', 'ABSO', 'OPGT', 'OPLT',
        'TRAC', 'TRAX', 'TRAY', 'TRAE', 'SPHA', 'COMA', 'ASTI', 'FCUR', 'DIST',
        'LONA', 'LACL', 'RWRE', 'RWCE', 'ZERN', 'ZPLM', 'PLEN', 'PMVA',
        'PMAG', 'AMAG', 'ENPP', 'EXPP', 'EPDI', 'EXPD', 'ISNA', 'WFNO',
    }

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        parts = _tokenize_zmx(line)
        if not parts:
            continue
        tag = parts[0].upper()
        if raw_line[:1] not in (' ', '\t') and tag != 'SURF':
            cur = None
        if tag == 'SURF':
            section = 'surf'
            idx = int(parts[1])
            cur = dict(
                number=idx, comment='', surf_type='STANDARD',
                curv=0.0, curv_solve=0, curv_pickup=None,
                coni=0.0, coni_solve=0, coni_pickup=None,
                disz=0.0, disz_inf=False, disz_solve=0, disz_pickup=None,
                glas=None, mirr=False, stop=False, ignored=False, is_global_ref=False,
                diam=0.0, diam_solve=0, mema=0.0, parms={}, xdat={}, parm_pickups={},
                chief_ray_solve_cols=set(),
                scbd_before=None, scbd_after=None, roc_return=None,
                ap_type='None', ap_vals=(0.0, 0.0, 0.0, 0.0), ap_dec=None, coating='',
            )
            surfaces.append(cur)
            continue
        if cur is not None:
            if tag == 'COMM':
                cur['comment'] = raw_line.strip()[4:].strip()
            elif tag == 'TYPE' and len(parts) >= 2:
                cur['surf_type'] = parts[1].strip('"').upper()
            elif tag == 'STOP':
                cur['stop'] = True
            elif tag == 'HIDE':
                if len(parts) > 6 and int(float(parts[6])) != 0:
                    cur['ignored'] = True
            elif tag == 'CURV' and len(parts) >= 2:
                cur['curv'] = float(parts[1])
                if len(parts) >= 3:
                    cur['curv_solve'] = int(float(parts[2]))
                if cur['curv_solve'] == 4 and len(parts) >= 5:
                    cur['curv_pickup'] = (int(float(parts[3])), float(parts[4]))
            elif tag == 'CONI' and len(parts) >= 2:
                cur['coni'] = float(parts[1])
                if len(parts) >= 3:
                    cur['coni_solve'] = int(float(parts[2]))
                if cur['coni_solve'] == 4 and len(parts) >= 4:
                    cur['coni_pickup'] = int(float(parts[3]))
            elif tag == 'DISZ' and len(parts) >= 2:
                if parts[1].upper().startswith('INF'):
                    cur['disz_inf'] = True
                    cur['disz'] = float('inf')
                else:
                    cur['disz_inf'] = False
                    cur['disz'] = float(parts[1])
            elif tag == 'THIC':
                pass
            elif tag == 'GLAS' and len(parts) >= 2:
                gname = parts[1].strip('"')
                gsolve = int(float(parts[2])) if len(parts) > 2 else 0
                gpup = int(float(parts[3])) if len(parts) > 3 else 0
                nd = float(parts[4]) if len(parts) > 4 else 1.5
                vd = float(parts[5]) if len(parts) > 5 else 50.0
                dpgf = float(parts[6]) if len(parts) > 6 else 0.0
                if gname.upper() == '___BLANK' and gsolve == 0:
                    cur['glas'] = None
                else:
                    cur['glas'] = dict(name=gname, solve=gsolve, pickup_surf=gpup, nd=nd, vd=vd, dpgf=dpgf)
            elif tag == 'DIAM' and len(parts) >= 2:
                if parts[1].upper().startswith('INF'):
                    cur['diam'] = float('inf')
                else:
                    cur['diam'] = float(parts[1])
                if len(parts) >= 3:
                    cur['diam_solve'] = int(float(parts[2]))
            elif tag == 'MEMA' and len(parts) >= 2 and not parts[1].upper().startswith('INF'):
                cur['mema'] = float(parts[1])
            elif tag == 'PARM' and len(parts) >= 3:
                cur['parms'][int(parts[1])] = float(parts[2])
            elif tag == 'XDAT' and len(parts) >= 3:
                cur['xdat'][int(parts[1])] = float(parts[2])
            elif tag == 'PPAR' and len(parts) >= 5:
                # Zemax PPAR: PPAR <col> <from_surf> <scale> <offset> [<from_col_code>]
                # Note: from_surf < 0 (e.g. -1) is Chief Ray Solve (solved value is already in PARM <col>).
                # Note: from_col_code == 0 means SAME parameter column <col> (NOT column 0!).
                p_col = int(float(parts[1]))
                from_s = int(float(parts[2]))
                if from_s < 0:
                    cur['chief_ray_solve_cols'].add(p_col)
                else:
                    scale_v = float(parts[3])
                    offset_v = float(parts[4])
                    col_code = int(float(parts[5])) if len(parts) >= 6 else 0
                    cur['parm_pickups'][p_col] = (from_s, scale_v, offset_v, col_code)
            elif tag == 'PZUP' and len(parts) >= 4:
                col_code = int(float(parts[4])) if len(parts) >= 5 else 0
                cur['disz_pickup'] = (int(float(parts[1])), float(parts[2]), float(parts[3]), col_code)
            elif tag == 'SCBD' and len(parts) >= 4:
                which = int(float(parts[1]))
                if which == 1:
                    if len(parts) < 9:
                        raise ValueError(f'Malformed SCBD 1 (before-surface tilt/decenter) at surface {cur["number"]}')
                    cur['scbd_before'] = (int(float(parts[2])), int(float(parts[3])), tuple(float(parts[k]) for k in range(4, 9)))
                elif which == 2:
                    if len(parts) < 9:
                        raise ValueError(f'Malformed SCBD 2 (after-surface tilt/decenter) at surface {cur["number"]}')
                    cur['scbd_after'] = (int(float(parts[2])), int(float(parts[3])), tuple(float(parts[k]) for k in range(4, 9)))
                elif which == 3:
                    mode_r = int(float(parts[2]))
                    if mode_r > 0:
                        cur['roc_return'] = (mode_r, int(float(parts[3])))
                else:
                    raise ValueError(f'Unsupported SCBD directive ({which}) at surface {cur["number"]}')
            elif tag == 'COOR' and len(parts) >= 3:
                mode_r = int(float(parts[1]))
                if mode_r > 0:
                    cur['roc_return'] = (mode_r, int(float(parts[2])))
            elif tag == 'FLAP':
                cur['ap_type'] = 'FloatingAperture'
            elif tag == 'CLAP' and len(parts) >= 3:
                cur['ap_type'] = 'CircularAperture'
                dx = float(parts[3]) if len(parts) > 3 else 0.0
                dy = float(parts[4]) if len(parts) > 4 else 0.0
                cur['ap_vals'] = (float(parts[1]), float(parts[2]), dx, dy)
            elif tag == 'SQAP' and len(parts) >= 3:
                cur['ap_type'] = 'RectangularAperture'
                dx = float(parts[3]) if len(parts) > 3 else 0.0
                dy = float(parts[4]) if len(parts) > 4 else 0.0
                cur['ap_vals'] = (float(parts[1]), float(parts[2]), dx, dy)
            elif tag == 'ELAP' and len(parts) >= 3:
                cur['ap_type'] = 'EllipticalAperture'
                dx = float(parts[3]) if len(parts) > 3 else 0.0
                dy = float(parts[4]) if len(parts) > 4 else 0.0
                cur['ap_vals'] = (float(parts[1]), float(parts[2]), dx, dy)
            elif tag == 'OBDC' and len(parts) >= 3:
                cur['ap_dec'] = (float(parts[1]), float(parts[2]))
            elif tag == 'USAP':
                cur['ap_type'] = 'UserAperture'
            elif tag == 'OBSC' and len(parts) >= 3:
                cur['ap_type'] = 'CircularObscuration'
                dx = float(parts[3]) if len(parts) > 3 else 0.0
                dy = float(parts[4]) if len(parts) > 4 else 0.0
                cur['ap_vals'] = (float(parts[1]), float(parts[2]), dx, dy)
            elif tag == 'COAT' and len(parts) >= 2:
                cur['coating'] = parts[1].strip('"')
            continue

        # Top-level keywords (separate pre-SURF header from post-SURF MFE/TOL/MCE/trailer sections)
        if tag == 'MNUM' and len(parts) >= 2:
            mnum_configs = int(parts[1])
            mnum_active = int(parts[2]) if len(parts) >= 3 else 1
            section = 'mce'
        elif section == 'header':
            if tag == 'MODE' and len(parts) >= 2:
                mode_tok = parts[1].upper()
                if mode_tok != 'SEQ':
                    raise ValueError(
                        f'Zemax {mode_tok} (Non-Sequential / NSC) .zmx files cannot be parsed as sequential Lens Data Editor prescriptions. '
                        'Use OPE native non-sequential models directly, or convert a sequential multi-configuration .zmx via exchange zmx-to-nonseq.'
                    )
            elif tag == 'UNIT' and len(parts) >= 2:
                unit_code = parts[1].upper()
            elif tag == 'NOTE':
                m_note = _NOTE_LINE_RE.match(raw_line.rstrip('\r\n'))
                if m_note and int(m_note.group(1)) == 0:
                    note_txt = (m_note.group(2) or '').rstrip('\r\n')
                    if note_txt:
                        native_notes.append(note_txt)
            elif tag == 'ENPD' and len(parts) >= 2:
                aperture_type = 'EntrancePupilDiameter'
                aperture_value = float(parts[1])
                floa_pending = False
            elif tag == 'OBNA' and len(parts) >= 2:
                aperture_type = 'ObjectSpaceNA'
                aperture_value = float(parts[1])
                floa_pending = False
            elif tag == 'FLOA':
                aperture_type = 'FloatByStopSize'
                if len(parts) >= 2:
                    try:
                        v_floa = float(parts[1])
                    except ValueError:
                        v_floa = 0.0
                else:
                    v_floa = 0.0
                aperture_value = v_floa
                floa_pending = (v_floa <= 0.0)
            elif tag in ('WFNO', 'PFNO', 'FNUM'):
                raise ValueError(
                    f'Zemax system aperture {tag} requires paraxial F/# solve; '
                    'convert Aperture Type to Entrance Pupil Diameter, Object Space NA, or Float By Stop Size in Zemax, or use --engine native.'
                )
            elif tag == 'FTYP' and len(parts) >= 8:
                ft_code = int(parts[1])
                field_type = {0: 'Angle', 1: 'ObjectHeight', 2: 'ParaxialImageHeight', 3: 'RealImageHeight'}.get(ft_code, 'Angle')
                ftyp_nfields = int(parts[3])
                ftyp_nwaves = int(parts[4])
                field_norm = 'Rectangular' if int(parts[5]) == 1 else 'Radial'
                afocal = bool(int(parts[7]) != 0)
            elif tag == 'RAIM' and len(parts) >= 3:
                rmode = int(parts[2])
                ray_aiming = {0: 'Off', 1: 'Paraxial', 2: 'Real'}.get(rmode, 'Off')
                if len(parts) > 5:
                    robust_aiming = bool(int(parts[5]) != 0)
            elif tag == 'GLRS' and len(parts) >= 2:
                global_ref = int(parts[1])
            elif tag == 'PWAV' and len(parts) >= 2:
                primary_wave = int(parts[1])
            elif tag == 'ENVD' and len(parts) >= 4:
                temp_c = float(parts[1])
                pressure_atm = float(parts[2])
                adjust_env = bool(int(parts[3]) != 0)
            elif tag == 'ROPD' and len(parts) >= 2:
                ref_opd = {0: 'Absolute', 1: 'Infinity', 2: 'ExitPupil', 3: 'Absolute2'}.get(int(parts[1]), 'ExitPupil')
            elif tag == 'GCAT':
                catalogs = [x.strip('"').upper() for x in parts[1:]]
            elif tag == 'WAVM' and len(parts) >= 4:
                wavs_dict[int(parts[1])] = (float(parts[2]), float(parts[3]))
            elif tag == 'WAVL':
                for wi, v in enumerate(parts[1:], 1):
                    wavs_dict[wi] = (float(v), wavs_dict.get(wi, (0.55, 1.0))[1])
            elif tag == 'WWGT':
                for wi, v in enumerate(parts[1:], 1):
                    if wi in wavs_dict:
                        wavs_dict[wi] = (wavs_dict[wi][0], float(v))
            elif tag == 'XFLN':
                xfln = [float(x) for x in parts[1:]]
            elif tag == 'YFLN':
                yfln = [float(x) for x in parts[1:]]
            elif tag == 'FWGN':
                fwgn = [float(x) for x in parts[1:]]
            elif tag == 'VDXN':
                vdxn = [float(x) for x in parts[1:]]
            elif tag == 'VDYN':
                vdyn = [float(x) for x in parts[1:]]
            elif tag == 'VCXN':
                vcxn = [float(x) for x in parts[1:]]
            elif tag == 'VCYN':
                vcyn = [float(x) for x in parts[1:]]
            elif tag == 'VANN':
                vann = [float(x) for x in parts[1:]]
        elif tag in ('TOL', 'TOFF'):
            section = 'tol'
        elif tag in _NON_MCE_TRAILER_TAGS:
            section = 'trailer'
        elif section == 'mce':
            if tag in _MFE_BREAK_MCE_TAGS:
                section = 'mfe'
                mfe_lines.append(raw_line.rstrip('\r\n'))
            elif len(parts) >= 4:
                mce_rows.append((tag, parts[1:]))
        elif section in ('surf', 'mfe'):
            section = 'mfe'
            mfe_lines.append(raw_line.rstrip('\r\n'))
        elif tag in _MFE_BREAK_MCE_TAGS:
            section = 'mfe'
            mfe_lines.append(raw_line.rstrip('\r\n'))

    if unit_code != 'MM':
        raise ValueError(f'Convert lens units ({unit_code}) to MM explicitly before interchange')

    surfaces.sort(key=lambda s: s['number'])
    surf_by_num = {s['number']: s for s in surfaces}

    # Apply multi-configuration (MCE) operands deterministically
    sel_cfg = int(config) if config is not None else mnum_active
    if not 1 <= sel_cfg <= max(1, mnum_configs):
        raise ValueError(f'Configuration {sel_cfg} out of range 1..{mnum_configs}')

    _HARMLESS_MCE = {'MOFF', 'MCOM', 'LTTL', 'CWGT', 'CHZN', 'TCED', 'APDF', 'APDT', 'TCE', 'POPS', 'BLNK'}
    _SUPPORTED_MCE = {
        'IGNR', 'IGNM', 'THIC', 'CRVT', 'CURV', 'CONN', 'CONI', 'PRAM', 'PARM',
        'SDIA', 'APMX', 'APMN', 'MCSD', 'GLSS', 'COTN', 'EDVA',
        'WAVE', 'WLWT', 'PRWV', 'XFIE', 'YFIE', 'FWGT', 'APER', 'STPS', 'AFOC', 'TEMP', 'PRES',
    }
    pram_overridden = set()
    mce_changed_geometry = False

    if mce_rows and mnum_configs >= 1:
        # True Zemax .zmx MCE record layout:
        #   <OP> <arg1> <cfg_idx> <val> <solve> <arg2> <arg3> <pickup_cfg> <pickup_row> <scale> <offset> ...
        for op, rest in mce_rows:
            if op in _HARMLESS_MCE:
                continue
            if op not in _SUPPORTED_MCE:
                if mnum_configs > 1 or sel_cfg != mnum_active:
                    raise ValueError(
                        f"Unsupported Zemax Multi-Configuration operand '{op}' (target={rest[0]}) in pure-Python .zmx converter. "
                        'Delete unused configurations in Zemax so the active configuration is baked into the Lens Data Editor, or use --engine native.'
                    )
                continue
            arg1 = int(float(rest[0]))
            cfg_idx = int(float(rest[1]))
            if cfg_idx != sel_cfg:
                continue
            val_tok = rest[2].strip('"')
            arg2 = int(float(rest[4])) if len(rest) > 4 else 0
            if op == 'IGNR' and arg1 in surf_by_num:
                new_ig = (int(round(float(val_tok))) != 0)
                if surf_by_num[arg1]['ignored'] != new_ig:
                    mce_changed_geometry = True
                surf_by_num[arg1]['ignored'] = new_ig
            elif op == 'IGNM':
                new_ig = (int(round(float(val_tok))) != 0)
                end_s = arg2 if arg2 > 0 else arg1
                lo_s, hi_s = (arg1, end_s) if arg1 <= end_s else (end_s, arg1)
                for s_num in range(lo_s, hi_s + 1):
                    if s_num in surf_by_num:
                        if surf_by_num[s_num]['ignored'] != new_ig:
                            mce_changed_geometry = True
                        surf_by_num[s_num]['ignored'] = new_ig
            elif op == 'THIC' and arg1 in surf_by_num:
                if val_tok.upper().startswith('INF'):
                    surf_by_num[arg1]['disz_inf'] = True
                    surf_by_num[arg1]['disz'] = float('inf')
                else:
                    nv = float(val_tok)
                    if abs(surf_by_num[arg1]['disz'] - nv) > 1e-12:
                        mce_changed_geometry = True
                    surf_by_num[arg1]['disz'] = nv
                    surf_by_num[arg1]['disz_inf'] = False
                surf_by_num[arg1]['disz_pickup'] = None
            elif op in ('CRVT', 'CURV') and arg1 in surf_by_num:
                nv = float(val_tok)
                if abs(surf_by_num[arg1]['curv'] - nv) > 1e-15:
                    mce_changed_geometry = True
                surf_by_num[arg1]['curv'] = nv
                surf_by_num[arg1]['curv_pickup'] = None
            elif op in ('CONN', 'CONI') and arg1 in surf_by_num:
                nv = float(val_tok)
                if abs(surf_by_num[arg1]['coni'] - nv) > 1e-12:
                    mce_changed_geometry = True
                surf_by_num[arg1]['coni'] = nv
                surf_by_num[arg1]['coni_pickup'] = None
            elif op in ('PRAM', 'PARM') and arg1 in surf_by_num:
                p_col = arg2 if arg2 > 0 else 1
                nv = float(val_tok)
                if abs(surf_by_num[arg1]['parms'].get(p_col, 0.0) - nv) > 1e-12:
                    mce_changed_geometry = True
                surf_by_num[arg1]['parms'][p_col] = nv
                surf_by_num[arg1]['parm_pickups'].pop(p_col, None)
                pram_overridden.add((arg1, p_col))
            elif op in ('SDIA', 'APMX') and arg1 in surf_by_num:
                nv = float(val_tok)
                surf_by_num[arg1]['diam'] = nv
                if op == 'APMX' and surf_by_num[arg1]['ap_type'] == 'CircularAperture':
                    rmin, _, dx, dy = surf_by_num[arg1]['ap_vals']
                    surf_by_num[arg1]['ap_vals'] = (rmin, nv, dx, dy)
            elif op == 'APMN' and arg1 in surf_by_num:
                nv = float(val_tok)
                if surf_by_num[arg1]['ap_type'] == 'CircularAperture':
                    _, rmax, dx, dy = surf_by_num[arg1]['ap_vals']
                    surf_by_num[arg1]['ap_vals'] = (nv, rmax, dx, dy)
            elif op == 'MCSD' and arg1 in surf_by_num:
                surf_by_num[arg1]['mema'] = float(val_tok)
            elif op == 'GLSS' and arg1 in surf_by_num:
                mce_changed_geometry = True
                if val_tok in ('', '-'):
                    surf_by_num[arg1]['glas'] = None
                else:
                    surf_by_num[arg1]['glas'] = dict(name=val_tok, solve=0, pickup_surf=0, nd=1.5, vd=50.0, dpgf=0.0)
            elif op == 'COTN' and arg1 in surf_by_num:
                surf_by_num[arg1]['coating'] = '' if val_tok in ('', '-') else val_tok
            elif op == 'EDVA' and arg1 in surf_by_num:
                ed_col = arg2 if arg2 > 0 else 1
                nv = float(val_tok)
                if abs(surf_by_num[arg1]['xdat'].get(ed_col, 0.0) - nv) > 1e-12:
                    mce_changed_geometry = True
                surf_by_num[arg1]['xdat'][ed_col] = nv
            elif op == 'WAVE' and arg1 >= 1:
                old_wt = wavs_dict.get(arg1, (0.55, 1.0))[1]
                wavs_dict[arg1] = (float(val_tok), old_wt)
            elif op == 'WLWT' and arg1 in wavs_dict:
                wavs_dict[arg1] = (wavs_dict[arg1][0], float(val_tok))
            elif op == 'PRWV':
                primary_wave = int(round(float(val_tok)))
            elif op == 'XFIE' and arg1 >= 1:
                while len(xfln) < arg1:
                    xfln.append(0.0)
                xfln[arg1 - 1] = float(val_tok)
            elif op == 'YFIE' and arg1 >= 1:
                while len(yfln) < arg1:
                    yfln.append(0.0)
                yfln[arg1 - 1] = float(val_tok)
            elif op == 'FWGT' and arg1 >= 1:
                while len(fwgn) < arg1:
                    fwgn.append(1.0)
                fwgn[arg1 - 1] = float(val_tok)
            elif op == 'APER':
                aperture_value = float(val_tok)
                floa_pending = False
            elif op == 'STPS':
                stop_num = int(round(float(val_tok)))
                for s_it in surfaces:
                    s_it['stop'] = (s_it['number'] == stop_num)
            elif op == 'AFOC':
                afocal = (int(round(float(val_tok))) != 0)
            elif op == 'TEMP':
                temp_c = float(val_tok)
            elif op == 'PRES':
                pressure_atm = float(val_tok)

    if sel_cfg != mnum_active and mce_changed_geometry:
        for s in surfaces:
            if not s['ignored'] and s['chief_ray_solve_cols']:
                unsolved = [c for c in sorted(s['chief_ray_solve_cols']) if (s['number'], c) not in pram_overridden]
                if unsolved:
                    raise ValueError(
                        f'Surface {s["number"]} uses a Zemax Chief Ray Solve (PPAR -1 on column {unsolved[0]}) while switching from active config {mnum_active} to config {sel_cfg}. '
                        f'Save configuration {sel_cfg} as active in Zemax or use --engine native.'
                    )

    # Resolve multi-pass glass, curvature, conic, thickness, and parameter pickups to fixed point
    for _ in range(min(len(surfaces) + 2, 64)):
        for s in surfaces:
            if s['glas'] and s['glas'].get('solve') == 2:
                ps = s['glas'].get('pickup_surf', 0)
                if ps not in surf_by_num:
                    raise ValueError(f'Glass pickup on surface {s["number"]} references missing surface {ps}')
                src_g = surf_by_num[ps]['glas']
                if src_g is None:
                    s['glas'] = None
                elif src_g.get('solve') != 2:
                    s['glas'] = dict(src_g, solve=0)
            if s['curv_pickup'] is not None:
                ps, scale = s['curv_pickup']
                if ps not in surf_by_num:
                    raise ValueError(f'Curvature pickup on surface {s["number"]} references missing surface {ps}')
                src_c = surf_by_num[ps]['curv']
                if scale == 0.0 or src_c == 0.0:
                    s['curv'] = 0.0
                else:
                    s['curv'] = src_c / scale
            if s['coni_pickup'] is not None:
                ps = s['coni_pickup']
                if ps not in surf_by_num:
                    raise ValueError(f'Conic pickup on surface {s["number"]} references missing surface {ps}')
                s['coni'] = surf_by_num[ps]['coni']
            if s['disz_pickup'] is not None:
                ps, scale, offset, col_code = s['disz_pickup']
                if ps not in surf_by_num:
                    raise ValueError(f'Thickness pickup on surface {s["number"]} references missing surface {ps}')
                src = surf_by_num[ps]
                # OpticStudio .zmx pickup col_code table (verified against OpticStudio v25.2):
                # 0=same column, 1=Radius, 2=Thickness, 3=Conic, 4=SemiDiameter, >=5: Par(col_code - 5) (6=Par1..10=Par5)
                if col_code == 0 or col_code == 2:
                    if not src['disz_inf']:
                        s['disz'] = src['disz'] * scale + offset
                        s['disz_inf'] = False
                elif col_code == 1:
                    r_v = 0.0 if src['curv'] == 0.0 else 1.0 / src['curv']
                    s['disz'] = r_v * scale + offset
                    s['disz_inf'] = False
                elif col_code == 3:
                    s['disz'] = src['coni'] * scale + offset
                    s['disz_inf'] = False
                elif col_code == 4:
                    sd_v = 0.0 if math.isinf(src['diam']) else src['diam']
                    s['disz'] = sd_v * scale + offset
                    s['disz_inf'] = False
                elif col_code >= 5:
                    s['disz'] = src['parms'].get(col_code - 5, 0.0) * scale + offset
                    s['disz_inf'] = False
            for col, (ps, scale, offset, col_code) in s['parm_pickups'].items():
                if ps not in surf_by_num:
                    raise ValueError(f'Parameter pickup on surface {s["number"]} references missing surface {ps}')
                if col_code < 0:
                    continue
                src = surf_by_num[ps]
                if col_code == 0:
                    base_v = src['parms'].get(col, 0.0)
                elif col_code == 1:
                    base_v = 0.0 if src['curv'] == 0.0 else 1.0 / src['curv']
                elif col_code == 2:
                    base_v = 0.0 if src['disz_inf'] else src['disz']
                elif col_code == 3:
                    base_v = src['coni']
                elif col_code == 4:
                    base_v = 0.0 if math.isinf(src['diam']) else src['diam']
                else:
                    base_v = src['parms'].get(col_code - 5, 0.0)
                s['parms'][col] = base_v * scale + offset

    # Resolve FloatByStopSize (FLOA) aperture_value from active STOP semi-diameter (matching ZOS-API)
    if floa_pending:
        active_phys = [s for s in surfaces if s['number'] > 0 and not s['ignored'] and s['surf_type'] != 'COORDBRK']
        stop_surf = next((s for s in active_phys if s['stop']), active_phys[0] if active_phys else None)
        if stop_surf is not None:
            sd_stop = 0.0 if math.isinf(stop_surf['diam']) else float(stop_surf['diam'])
            if sd_stop <= 0.0 and stop_surf['ap_type'] in ('CircularAperture', 'RectangularAperture', 'EllipticalAperture'):
                sd_stop = float(stop_surf['ap_vals'][1])
            if sd_stop <= 0.0:
                raise ValueError(f'FloatByStopSize (FLOA) requires a positive STOP semi-diameter at surface {stop_surf["number"]}')
            aperture_value = sd_stop

    nwaves = ftyp_nwaves if ftyp_nwaves is not None else len(wavs_dict)
    waves_um = []
    wave_weights = []
    for wi in range(1, nwaves + 1):
        w_um, wt = wavs_dict.get(wi, (0.55, 1.0))
        waves_um.append(w_um)
        wave_weights.append(_fmt(wt))
    waves_nm = [_fmt(w * 1000.0) for w in waves_um]

    nfields = ftyp_nfields if ftyp_nfields is not None else max(len(xfln), len(yfln), 1)
    fields_out = []
    for fi in range(nfields):
        fx = xfln[fi] if fi < len(xfln) else 0.0
        fy = yfln[fi] if fi < len(yfln) else 0.0
        fw = fwgn[fi] if fi < len(fwgn) else 1.0
        if fw <= 0:
            continue
        fields_out.append(dict(
            x=_fmt(fx), y=_fmt(fy), weight=_fmt(fw),
            vdx=_fmt(vdxn[fi] if fi < len(vdxn) else 0.0),
            vdy=_fmt(vdyn[fi] if fi < len(vdyn) else 0.0),
            vcx=_fmt(vcxn[fi] if fi < len(vcxn) else 0.0),
            vcy=_fmt(vcyn[fi] if fi < len(vcyn) else 0.0),
            van=_fmt(vann[fi] if fi < len(vann) else 0.0),
        ))

    agf_db = _load_agf_catalog(catalogs, agf_dir=agf_dir)

    def eval_material(glas_info):
        if not glas_info:
            return [1.0] * len(waves_um), dict(model='constant', name='')
        gname = glas_info['name'].upper()
        if gname == 'MIRROR':
            return None, dict(model='constant', name='MIRROR')
        if glas_info['solve'] == 1 or gname == '___BLANK':
            idxs = [_model_glass_index(glas_info['nd'], glas_info['vd'], glas_info['dpgf'], w) for w in waves_um]
            return idxs, dict(model='model_glass', nd=glas_info['nd'], vd=glas_info['vd'], dpgf=glas_info['dpgf'])
        if gname in agf_db:
            cat_file, fid, coeffs = agf_db[gname]
            idxs = [_eval_agf_formula(fid, coeffs, w) for w in waves_um]
            return idxs, dict(model='catalog', name=glas_info['name'], catalog=cat_file)
        if gname in BUILTIN_GLASSES:
            cat_file, fid, coeffs = BUILTIN_GLASSES[gname]
            idxs = [_eval_agf_formula(fid, coeffs, w) for w in waves_um]
            return idxs, dict(model='catalog', name=glas_info['name'], catalog=cat_file)
        raise ValueError(f'Glass {glas_info["name"]} not found in local .AGF catalogs or built-in library; provide --agf-dir')

    def read_aperture(s, ignored=False):
        apt = s['ap_type']
        sd = 0.0 if math.isinf(s['diam']) else float(s['diam'])
        w = (2.0 * sd) if sd > 0.0 else 1.0
        h = w
        inner = 0.0
        dx, dy = 0.0, 0.0
        shape = 'unbounded'
        if apt == 'CircularAperture':
            rmin, rmax, dx, dy = s['ap_vals']
            inner = 2.0 * rmin
            w = h = 2.0 * rmax
            shape = 'annular' if inner > 0 else 'circle'
        elif apt == 'RectangularAperture':
            hx, hy, dx, dy = s['ap_vals']
            w, h = 2.0 * hx, 2.0 * hy
            shape = 'rectangle'
        elif apt == 'EllipticalAperture':
            hx, hy, dx, dy = s['ap_vals']
            w, h = 2.0 * hx, 2.0 * hy
            shape = 'ellipse'
        elif apt == 'FloatingAperture':
            if sd > 0.0:
                shape = 'circle'
                w = h = 2.0 * sd
            else:
                # DIAM=0 with FLAP: defer true clear semi-diameter to resolve_missing_diam_apertures()
                shape = 'unbounded'
                w = h = 1.0
        elif apt == 'CircularObscuration':
            _, rmax_obs, dx, dy = s['ap_vals']
            if sd <= rmax_obs:
                if not ignored:
                    raise ValueError(f'CircularObscuration radius {rmax_obs} >= SemiDiameter {sd} at surface {s["number"]}')
                w = h = max(1.0, 2.0 * rmax_obs)
            else:
                inner = 2.0 * rmax_obs
                w = h = 2.0 * sd
                shape = 'annular'
        elif apt == 'UserAperture' and not ignored:
            raise ValueError(f'User-defined aperture (.UDA) at surface {s["number"]} is not supported')
        elif apt != 'None' and not ignored:
            raise ValueError(f'Unsupported aperture type {apt} at surface {s["number"]}')
        if s.get('ap_dec') is not None:
            dx, dy = float(s['ap_dec'][0]), float(s['ap_dec'][1])
        if not ignored and (abs(dx) > 1e-12 or abs(dy) > 1e-12) and (s['curv'] != 0.0 or s['surf_type'] != 'STANDARD'):
            raise ValueError(f'Decentered aperture on curved surface {s["number"]} is not supported')
        return dict(shape=shape, width_mm=_fmt(w), height_mm=_fmt(h), inner_mm=_fmt(inner)), dx, dy

    def read_even_terms(s):
        if s['surf_type'] != 'EVENASPH':
            return []
        out = []
        for k in range(1, 9):
            val = s['parms'].get(k, 0.0)
            if val != 0.0:
                out.append(dict(power=2 * k, value=_fmt(val)))
        return out

    # Step 1: Forward 3D frame propagation from S1 (anchored at origin) across non-ignored surfaces
    active_raw = []
    ignored_info = []
    break_info = []
    pos_map = {}
    rot_map = {}
    cur_p = np.zeros(3, dtype=float)
    cur_R = np.eye(3, dtype=float)
    has_inline_scbd_or_return = False

    for s in surfaces:
        i = s['number']
        cid = s['comment'] if s['comment'] else f'S{i}'
        if i == 0:
            pos_map[0] = np.zeros(3, dtype=float)
            rot_map[0] = np.eye(3, dtype=float)
            active_raw.append(0)
            continue
        if s['ignored']:
            # Record ignored surface metadata matching zemax_bridge.cs:ReadIgnored
            if s['surf_type'] == 'COORDBRK':
                ignored_info.append(dict(
                    native_surface=i, id=cid, type='CoordinateBreak',
                    decenter_x_mm=s['parms'].get(1, 0.0), decenter_y_mm=s['parms'].get(2, 0.0),
                    tilt_x_deg=s['parms'].get(3, 0.0), tilt_y_deg=s['parms'].get(4, 0.0),
                    tilt_z_deg=s['parms'].get(5, 0.0), order=int(round(s['parms'].get(6, 0.0))),
                    thickness_mm=0.0 if s['disz_inf'] else s['disz'],
                ))
            else:
                idxs_ig, mat_ig = eval_material(s['glas'])
                ap_ig, dx_ig, dy_ig = read_aperture(s, ignored=True)
                is_mir_ig = bool(s['glas'] and s['glas']['name'].upper() == 'MIRROR')
                ignored_info.append(dict(
                    native_surface=i, id=cid,
                    type='EvenAspheric' if s['surf_type'] == 'EVENASPH' else 'Standard',
                    material=mat_ig,
                    role='mirror' if is_mir_ig else 'refract',
                    indices_after=[1.0] * len(waves_um) if is_mir_ig else idxs_ig,
                    radius_mm=0.0 if s['curv'] == 0.0 else 1.0 / s['curv'],
                    conic=s['coni'],
                    thickness_mm=0.0 if s['disz_inf'] else s['disz'],
                    semi_diameter_mm=0.0 if math.isinf(s['diam']) else s['diam'],
                    aperture=ap_ig,
                    native_aperture_type=s['ap_type'],
                    native_aperture_decenter_mm=[dx_ig, dy_ig],
                    **({'coating': s['coating']} if s['coating'] else {}),
                    **({'even_coefficients': read_even_terms(s)} if s['surf_type'] == 'EVENASPH' else {}),
                ))
            continue

        if s['surf_type'] == 'COORDBRK':
            dx = s['parms'].get(1, 0.0)
            dy = s['parms'].get(2, 0.0)
            tx = s['parms'].get(3, 0.0)
            ty = s['parms'].get(4, 0.0)
            tz = s['parms'].get(5, 0.0)
            order = int(round(s['parms'].get(6, 0.0)))
            t_cb = 0.0 if s['disz_inf'] else s['disz']
            pos_map[i] = cur_p.copy()

            if s['roc_return'] is not None:
                has_inline_scbd_or_return = True
                mode_r, to_s = s['roc_return']
                if to_s not in pos_map or to_s >= i or surf_by_num[to_s]['ignored']:
                    raise ValueError(f'Coordinate Return on surface {i} references unavailable or ignored surface {to_s}')
                if mode_r not in (1, 2, 3):
                    raise ValueError(f'Unsupported Coordinate Return mode {mode_r} on surface {i}')
                target_R = rot_map[to_s].copy()
                target_p = pos_map[to_s].copy()
                if mode_r == 1:  # Orientation only
                    cur_R = target_R
                    rot_map[i] = cur_R.copy()
                    cur_p = cur_p + cur_R[:, 2] * t_cb
                elif mode_r == 2:  # Orientation + XY
                    cur_R = target_R
                    dp_t = cur_R.T @ (cur_p - target_p)
                    cur_p = target_p + cur_R[:, 2] * dp_t[2]
                    rot_map[i] = cur_R.copy()
                    cur_p = cur_p + cur_R[:, 2] * t_cb
                else:  # mode_r == 3: Orientation + XYZ (Zemax solves DISZ so post-CB lands at target_p)
                    cur_R = target_R
                    rot_map[i] = cur_R.copy()
                    cur_p = target_p
            else:
                cur_p, cur_R = _apply_cb_transform(cur_p, cur_R, dx, dy, tx, ty, tz, order)
                rot_map[i] = cur_R.copy()
                cur_p = cur_p + cur_R[:, 2] * t_cb

            break_info.append(dict(
                native_surface=i, id=cid,
                decenter_x_mm=dx, decenter_y_mm=dy,
                tilt_x_deg=tx, tilt_y_deg=ty, tilt_z_deg=tz,
                order=order, thickness_mm=t_cb,
            ))
            continue

        _SUPPORTED_SURF_TYPES = {'STANDARD', 'EVENASPH', 'DGRATING', 'FZERNIKE', 'SZERNIKE', 'TOROIDAL'}
        if s['surf_type'] not in _SUPPORTED_SURF_TYPES:
            raise ValueError(
                f'Unsupported Zemax surface type {s["surf_type"]} at surface {i} in pure-Python .zmx converter '
                f'(supported: {sorted(_SUPPORTED_SURF_TYPES)}). Convert or approximate this surface in Zemax before interchange.'
            )
        if s['surf_type'] == 'TOROIDAL':
            r_x_val = float(s['parms'].get(2, 0.0))
            c_y_val = float(s['curv'])
            extra_asph = any(abs(float(s['parms'].get(k, 0.0))) > 1e-15 for k in range(3, 12))
            if extra_asph or (abs(r_x_val) > 1e-12 and abs(c_y_val) > 1e-12):
                raise ValueError(
                    f'General biconic/aspheric TOROIDAL surface at surface {i} (curv_y={c_y_val}, R_x={r_x_val}) is not supported; '
                    'pure cylindrical TOROIDAL (single-axis curvature, zero extra terms) is supported.'
                )

        if s['roc_return'] is not None:
            has_inline_scbd_or_return = True
            mode_r, to_s = s['roc_return']
            if to_s not in pos_map or to_s >= i or surf_by_num[to_s]['ignored']:
                raise ValueError(f'Coordinate Return on surface {i} references unavailable or ignored surface {to_s}')
            if mode_r == 1:
                cur_R = rot_map[to_s].copy()
            elif mode_r == 2:
                cur_R = rot_map[to_s].copy()
                dp_t = cur_R.T @ (cur_p - pos_map[to_s])
                cur_p = pos_map[to_s] + cur_R[:, 2] * dp_t[2]
            elif mode_r == 3:
                cur_R = rot_map[to_s].copy()
                cur_p = pos_map[to_s].copy()
            else:
                raise ValueError(f'Unsupported Coordinate Return mode {mode_r} on surface {i}')

        if s['scbd_before'] is not None:
            has_inline_scbd_or_return = True
            order_b, _, vals_b = s['scbd_before']
            cur_p, cur_R = _apply_cb_transform(cur_p, cur_R, *vals_b, order_b)

        pos_map[i] = cur_p.copy()
        rot_map[i] = cur_R.copy()
        active_raw.append(i)

        if s['scbd_after'] is not None:
            has_inline_scbd_or_return = True
            order_a, status_a, vals_a = s['scbd_after']
            if status_a == 1 and s['scbd_before'] is not None:
                vals_a = s['scbd_before'][2]
                order_a = s['scbd_before'][0]
            elif status_a == 2 and s['scbd_before'] is not None:
                vals_a = tuple(-x for x in s['scbd_before'][2])
                order_a = 1 - int(s['scbd_before'][0])
            cur_p, cur_R = _apply_cb_transform(cur_p, cur_R, *vals_a, order_a)

        if not s['disz_inf'] and i != surfaces[-1]['number']:
            cur_p = cur_p + cur_R[:, 2] * s['disz']

    # Re-express all poses relative to Global Coordinate Reference Surface
    ref_num = global_ref if global_ref in pos_map else (active_raw[1] if len(active_raw) > 1 else 0)
    R_ref = rot_map[ref_num].copy()
    p_ref = pos_map[ref_num].copy()
    for k in list(pos_map.keys()):
        if k == 0:
            rot_map[0] = R_ref.T @ rot_map[0]
            continue
        pos_map[k] = R_ref.T @ (pos_map[k] - p_ref)
        rot_map[k] = R_ref.T @ rot_map[k]
    if len(active_raw) >= 2:
        s0 = surf_by_num[active_raw[0]]
        if not s0['disz_inf']:
            pos_map[0] = pos_map[active_raw[1]] - s0['disz'] * rot_map[0][:, 2]
        else:
            pos_map[0] = pos_map[active_raw[1]].copy()

    non_coaxial = bool(ignored_info or break_info)
    for idx, snum in enumerate(active_raw):
        s = surf_by_num[snum]
        if s['glas'] and s['glas']['name'].upper() == 'MIRROR':
            non_coaxial = True
        if idx == 0 and np.max(np.abs(rot_map[0] - np.eye(3))) > 1e-10:
            non_coaxial = True
        if idx > 0 and (np.max(np.abs(pos_map[snum][:2])) > 1e-10 or np.max(np.abs(rot_map[snum] - np.eye(3))) > 1e-10):
            non_coaxial = True

    # Build active rows
    rows_out = []
    used_row_ids = set()
    previous_indices = [1.0] * len(waves_um)
    parity = 1
    stop_id = None
    k_nom = rot_map[active_raw[0]][:, 2].copy() if len(active_raw) >= 2 else np.array([0., 0., 1.])

    for idx, i in enumerate(active_raw):
        s = surf_by_num[i]
        is_image = (idx == len(active_raw) - 1)
        base_cid = s['comment'] if s['comment'] else f'S{i}'
        cid = base_cid if base_cid not in used_row_ids else f'{base_cid}_S{i}'
        while cid in used_row_ids:
            cid = f'{cid}_{idx}'
        used_row_ids.add(cid)
        if s['stop']:
            stop_id = cid
        symbolic_obj = (i == 0 and s['disz_inf'] and (math.isinf(s['diam']) or s['diam'] == 0.0))
        ap_obj, dec_x, dec_y = (dict(shape='unbounded', width_mm='1', height_mm='1', inner_mm='0'), 0.0, 0.0) if symbolic_obj else read_aperture(s)
        p_vec = pos_map[i].copy()
        R_mat = rot_map[i]
        if abs(dec_x) + abs(dec_y) > 1e-12 and idx > 0:
            p_vec = p_vec + R_mat[:, 0] * dec_x + R_mat[:, 1] * dec_y

        idxs_eval, mat_obj = eval_material(s['glas'])
        is_mirror = bool(s['glas'] and s['glas']['name'].upper() == 'MIRROR')
        if is_mirror:
            parity = -parity
            cur_indices = list(previous_indices)
        elif is_image:
            cur_indices = list(previous_indices)
        else:
            cur_indices = idxs_eval

        same_medium = idx > 0 and all(abs(a - b) < 1e-13 for a, b in zip(cur_indices, previous_indices))
        is_extended_surf = s['surf_type'] in ('DGRATING', 'FZERNIKE', 'SZERNIKE', 'TOROIDAL')
        role = 'object' if idx == 0 else 'image' if is_image else 'mirror' if is_mirror else ('reference' if same_medium and s['curv'] == 0.0 and not read_even_terms(s) and not is_extended_surf else 'refract')

        is_virtual = False
        if idx >= 2:
            prev_p = rows_out[-1]['_pos_vec']
            dp = p_vec - prev_p
            proj = float(np.dot(dp, k_nom))
            if role != 'reference' and proj < -1e-6:
                is_virtual = True
        if idx >= 1:
            nb = previous_indices[0]
            na = nb if is_mirror else cur_indices[0]
            if is_mirror:
                k_nom = _reflect_vec(k_nom, R_mat[:, 2])
            elif role == 'refract' and abs(nb - na) > 1e-13:
                k_nom = _snell_vec(k_nom, R_mat[:, 2], nb, na)

        if is_image:
            thick_str = '0'
        elif idx == 0:
            thick_str = None if s['disz_inf'] else _fmt(s['disz'])
        elif not non_coaxial:
            thick_str = _fmt(s['disz'])
        else:
            next_i = active_raw[idx + 1]
            _, ndx, ndy = read_aperture(surf_by_num[next_i])
            next_p = pos_map[next_i] + rot_map[next_i][:, 0] * ndx + rot_map[next_i][:, 1] * ndy
            dp_next = next_p - p_vec
            thick_str = _fmt(float(np.dot(dp_next, R_mat[:, 2])))

        rad_mm = 0.0 if s['curv'] == 0.0 else 1.0 / s['curv']
        ext_spec = None
        if s['surf_type'] == 'DGRATING':
            lines_per_um = float(s['parms'].get(1, 0.0))
            gr_order = int(round(float(s['parms'].get(2, 1.0))))
            ext_spec = dict(
                kind='grating',
                grooves_mm=abs(lines_per_um) * 1000.0,
                order=gr_order if lines_per_um >= 0.0 else -gr_order,
                groove_angle_deg=180.0,
                grating_mode='reflection' if is_mirror else 'transmission',
            )
        elif s['surf_type'] in ('FZERNIKE', 'SZERNIKE'):
            n_terms = int(round(float(s['xdat'].get(1, 0.0))))
            norm_rad = float(s['xdat'].get(2, 0.0))
            max_k = max(n_terms, max((k - 2 for k in s['xdat'] if k >= 3), default=0))
            z_coeffs = [float(s['xdat'].get(2 + k, 0.0)) for k in range(1, max_k + 1)]
            if norm_rad <= 0.0:
                norm_rad = float(s['diam']) if (not math.isinf(s['diam']) and s['diam'] > 0.0) else 1.0
            ext_spec = dict(
                profile='zernike',
                zernike_indexing='fringe' if s['surf_type'] == 'FZERNIKE' else 'noll',
                zernike_radius_mm=norm_rad,
                zernike_coeff_mm=z_coeffs,
            )
        elif s['surf_type'] == 'TOROIDAL':
            r_x_val = float(s['parms'].get(2, 0.0))
            if abs(r_x_val) > 1e-12:
                rad_mm = r_x_val
                ext_spec = dict(profile='cylinder_u')
            elif abs(rad_mm) > 1e-12:
                ext_spec = dict(profile='cylinder_v')

        row_dict = dict(
            number=idx,
            native_surface=i,
            id=cid,
            role=role,
            surface_type='even_asphere' if s['surf_type'] == 'EVENASPH' else 'standard',
            radius_mm=_fmt(rad_mm),
            conic=_fmt(s['coni']),
            even_coefficients=read_even_terms(s),
            thickness_mm=thick_str,
            semi_diameter_mm='0' if symbolic_obj else _fmt(0.0 if math.isinf(s['diam']) else s['diam']),
            aperture=ap_obj,
            indices_after=[_fmt(n) for n in cur_indices],
            material=mat_obj,
            native_aperture_type=s['ap_type'],
            native_aperture_decenter_mm=[dec_x, dec_y],
            native_semi_diameter_solve='Automatic' if int(s.get('diam_solve', 0)) == 0 else 'Fixed',
            _pos_vec=p_vec,
        )
        if s['coating']:
            row_dict['coating'] = s['coating']
        if ext_spec is not None:
            row_dict['ope_surface_extension'] = ext_spec
        if non_coaxial:
            row_dict.update(
                position_mm=[_clean_zero(v) for v in p_vec.tolist()],
                rotation_deg=_ope_euler_from_matrix(R_mat),
                parity=parity,
                virtual_propagation=is_virtual,
                native_thickness_mm=None if s['disz_inf'] else _fmt(s['disz']),
            )
        elif is_virtual:
            row_dict['virtual_propagation'] = True
        rows_out.append(row_dict)
        if not (is_image or is_mirror):
            previous_indices = cur_indices

    for r in rows_out:
        r.pop('_pos_vec', None)

    if stop_id is None:
        stop_id = rows_out[1]['id'] if len(rows_out) > 1 else rows_out[0]['id']

    replay_native = bool(
        non_coaxial
        and not has_inline_scbd_or_return
        and all(abs(r['native_aperture_decenter_mm'][0]) + abs(r['native_aperture_decenter_mm'][1]) <= 1e-12 for r in rows_out)
    )
    gref_row = next((r for r in rows_out if r.get('native_surface') == ref_num), None)
    has_substantive_mfe = any(ln.strip().upper() != 'BLNK' for ln in mfe_lines if ln.strip())
    native_mfe_meta = None
    if has_substantive_mfe:
        conf_values = []
        operand_count = 0
        for ln in mfe_lines:
            toks = _tokenize_zmx(ln.strip())
            if not toks:
                continue
            operand_count += 1
            if toks[0].upper() == 'CONF' and len(toks) >= 2:
                try:
                    conf_values.append(int(round(float(toks[1]))))
                except ValueError:
                    pass
        native_mfe_meta = dict(
            format='zemax-mfe-raw-v1',
            lines=list(mfe_lines),
            operand_count=operand_count,
            source_surface_count=len(surfaces),
            source_config=int(sel_cfg),
            source_total_configs=int(mnum_configs),
            max_conf_referenced=max(conf_values) if conf_values else None,
        )
    prov_decoded = decode_coating_provenance(native_notes) if native_notes else {}
    exchange = dict(
        schema_version='ope-lens-exchange-v1',
        name=Path(model_path).stem,
        units=dict(length='mm', wavelength='nm', asphere='mm powers'),
        wavelengths_nm=waves_nm,
        configuration=dict(
            stop_id=stop_id,
            aperture_type=aperture_type,
            aperture_value=_fmt(aperture_value),
            field_type=field_type,
            fields=fields_out,
            ray_aiming=ray_aiming,
            robust_ray_aiming=robust_aiming,
            field_normalization=field_norm,
        ),
        rows=rows_out,
        source=dict(
            kind='Pure-Python ZMX text parser',
            file_name=Path(model_path).name,
            configuration=sel_cfg,
        ),
        metadata=dict(
            afocal_image_space=afocal,
            native_reference_opd=ref_opd,
            adjust_index_to_environment=adjust_env,
            native_temperature_c=temp_c,
            native_pressure=pressure_atm,
            native_primary_wavelength_index=primary_wave,
            native_wavelength_weights=wave_weights,
            wavelength_weights=[float(w) for w in wave_weights],
            global_reference_surface=ref_num,
            **({'global_reference_id': gref_row['id']} if gref_row is not None else {}),
            ignored_surfaces=ignored_info,
            coordinate_breaks=break_info,
            use_native_layout=replay_native,
            native_glass_catalogs=list(catalogs),
            **({'native_notes': list(native_notes)} if native_notes else {}),
            **({'upstream_coating_provenance': prov_decoded} if prov_decoded else {}),
            **({'native_merit_function': native_mfe_meta} if native_mfe_meta is not None else {}),
        ),
    )
    exchange = validate(exchange)
    resolve_missing_diam_apertures(exchange)
    return validate(exchange)
