"""Multi-configuration Zemax (.zmx) inspection, config splitting, and non-sequential 3D merging."""
import copy
import math
from pathlib import Path
import numpy as np
from .exchange_coatings import parse_zmx_coating_to_ope
from .interchange import validate
from .zmx_agf import _clean_zero, _ope_euler_from_matrix, _read_zmx_lines, _rx, _tokenize_zmx
from .zmx_envelope import _diagnose_return_glass_intersections

def inspect_zmx_configs(path):
    """Quickly inspect available Multi-Configuration (MNUM) count and active index of a .zmx file."""
    lines = _read_zmx_lines(path)
    mnum_configs = 1
    mnum_active = 1
    mode = 'SEQ'
    for raw_line in lines:
        parts = _tokenize_zmx(raw_line.strip())
        if not parts:
            continue
        tag = parts[0].upper()
        if tag == 'MODE' and len(parts) >= 2:
            mode = parts[1].upper()
        elif tag == 'MNUM' and len(parts) >= 2:
            mnum_configs = int(parts[1])
            mnum_active = int(parts[2]) if len(parts) >= 3 else 1
    return dict(mode=mode, total_configs=mnum_configs, active_config=mnum_active)


def inspect_zmx_summary(path, *, agf_dir=None, engine='text'):
    """Read-only structural, MCE, coating, and cross-config contradiction summary for any .zmx file.

    Designed for agents and CLI users to inspect a Zemax file BEFORE converting or tracing without writing any files.
    """
    p = Path(path)
    lines = _read_zmx_lines(p)
    mode = 'SEQ'
    units = 'MM'
    mnum_configs = 1
    mnum_active = 1
    catalogs = []
    in_mce = False
    mce_ops = []
    raw_surf_types = {}
    _HARMLESS_MCE = {'MOFF', 'MCOM', 'LTTL', 'CWGT', 'CHZN', 'TCED', 'APDF', 'APDT', 'TCE', 'POPS', 'BLNK'}
    _SUPPORTED_MCE = {
        'IGNR', 'IGNM', 'THIC', 'CRVT', 'CURV', 'CONN', 'CONI', 'PRAM', 'PARM',
        'SDIA', 'APMX', 'APMN', 'MCSD', 'GLSS', 'COTN', 'EDVA',
        'WAVE', 'WLWT', 'PRWV', 'XFIE', 'YFIE', 'FWGT', 'APER', 'STPS', 'AFOC', 'TEMP', 'PRES',
    }
    _NON_MCE_TRAILERS = {
        'TOL', 'MFO', 'MF', 'BLNK', 'DMFS', 'EFFL', 'ENPD', 'OBNA', 'FLOA',
        'NSCD', 'SCEN', 'END', 'VERS', 'MODE', 'NAME', 'UNIT', 'GCAT',
        'SURF', 'FTYP', 'RAIM', 'GLRS', 'PWAV', 'ENVD', 'ROPD', 'WAVM', 'WAVL',
        'WWGT', 'XFLN', 'YFLN', 'FWGN', 'VDXN', 'VDYN', 'VCXN', 'VCYN', 'VANN',
    }
    cur_s = None
    for raw_line in lines:
        sline = raw_line.strip()
        if not sline:
            continue
        parts = _tokenize_zmx(sline)
        if not parts:
            continue
        tag = parts[0].upper()
        if tag == 'SURF' and len(parts) >= 2:
            cur_s = int(parts[1])
            in_mce = False
            continue
        if cur_s is not None and raw_line[:1] in (' ', '\t'):
            if tag == 'TYPE' and len(parts) >= 2:
                st = parts[1].upper()
                raw_surf_types[st] = raw_surf_types.get(st, 0) + 1
            continue
        cur_s = None
        if tag == 'MODE' and len(parts) >= 2:
            mode = parts[1].upper()
        elif tag == 'UNIT' and len(parts) >= 2:
            units = parts[1].upper()
        elif tag == 'GCAT':
            catalogs = [x.strip('"').upper() for x in parts[1:]]
        elif tag == 'MNUM' and len(parts) >= 2:
            mnum_configs = int(parts[1])
            mnum_active = int(parts[2]) if len(parts) >= 3 else 1
            in_mce = True
        elif in_mce and tag not in _NON_MCE_TRAILERS and len(parts) >= 4:
            if tag not in mce_ops:
                mce_ops.append(tag)

    out = dict(
        schema='ope-zmx-inspect-v1',
        file=str(p.resolve()),
        name=p.stem,
        mode=mode,
        units=units,
        total_configs=int(mnum_configs),
        active_config=int(mnum_active),
        glass_catalogs=catalogs,
        raw_surface_type_counts=raw_surf_types,
        mce_operands=dict(
            supported=[op for op in mce_ops if op in _SUPPORTED_MCE],
            harmless=[op for op in mce_ops if op in _HARMLESS_MCE],
            unsupported=[op for op in mce_ops if op not in _SUPPORTED_MCE and op not in _HARMLESS_MCE],
        ),
    )
    if mode != 'SEQ':
        out['convertible'] = False
        out['note'] = f'Non-sequential Zemax MODE {mode} cannot be imported via sequential exchange.'
        return out

    from .exchange_cli import _run_extract_zemax
    per_config = []
    extracted_ok = {}
    all_coatings = {}
    extended_surfaces = []
    for c in range(1, max(1, mnum_configs) + 1):
        try:
            ex_c = _run_extract_zemax(p, engine=engine, agf_dir=agf_dir, config=c)
            extracted_ok[c] = ex_c
            rows_c = ex_c['rows']
            mirrors_c = [r['id'] for r in rows_c if r['role'] == 'mirror']
            img_pos = rows_c[-1].get('position_mm')
            cfg_coatings = {}
            for idx_r, r in enumerate(rows_c):
                if r.get('coating'):
                    cfg_coatings[r['id']] = r['coating']
                    if r['id'] not in all_coatings:
                        parsed = parse_zmx_coating_to_ope(r['coating'], catalog_only=True) if idx_r > 0 and r['role'] != 'image' else None
                        all_coatings[r['id']] = dict(
                            zmx_name=r['coating'],
                            auto_mapped=parsed is not None,
                            ope_coating=parsed,
                        )
                if idx_r > 0 and c == mnum_active and r.get('ope_surface_extension'):
                    extended_surfaces.append(dict(id=r['id'], extension=r['ope_surface_extension']))
            per_config.append(dict(
                config=c,
                ok=True,
                active_rows=len(rows_c),
                ignored_rows=len(ex_c.get('metadata', {}).get('ignored_surfaces', [])),
                stop_id=ex_c['configuration'].get('stop_id'),
                mirrors=mirrors_c,
                image_id=rows_c[-1]['id'],
                image_position_mm=img_pos,
                coatings=cfg_coatings,
            ))
        except Exception as exc:
            per_config.append(dict(config=c, ok=False, error=str(exc)))

    ref_ex = extracted_ok.get(mnum_active) or (next(iter(extracted_ok.values())) if extracted_ok else None)
    if ref_ex is not None:
        cfg_ref = ref_ex['configuration']
        meta_ref = ref_ex.get('metadata', {})
        out.update(
            convertible=True,
            wavelengths_nm=[round(float(w), 9) for w in ref_ex['wavelengths_nm']],
            primary_wavelength_index=int(meta_ref.get('native_primary_wavelength_index', 1)),
            field_type=cfg_ref.get('field_type'),
            fields=cfg_ref.get('fields', []),
            aperture_type=cfg_ref.get('aperture_type'),
            aperture_value=float(cfg_ref.get('aperture_value', 0.0)),
            stop_id=cfg_ref.get('stop_id'),
            afocal_image_space=bool(meta_ref.get('afocal_image_space', False)),
            extended_surfaces=extended_surfaces,
            coatings=all_coatings,
            surfaces=[
                dict(
                    number=r['number'],
                    native_surface=r.get('native_surface'),
                    id=r['id'],
                    role=r['role'],
                    surface_type=r['surface_type'],
                    radius_mm=float(r['radius_mm']),
                    thickness_mm=None if r['thickness_mm'] is None else float(r['thickness_mm']),
                    semi_diameter_mm=float(r['semi_diameter_mm']),
                    material=(r.get('material') or {}).get('name') or (r.get('material') or {}).get('model'),
                    coating=r.get('coating'),
                    extension=r.get('ope_surface_extension'),
                )
                for r in ref_ex['rows']
            ],
        )
    else:
        out['convertible'] = False

    # Lightweight cross-config diagnostics preview (return glass ray-aperture intersection + co-located tilt mismatches)
    contradictions = []
    if len(extracted_ok) >= 1:
        from .models import rotation_xyz
        for c, ex_c in extracted_ok.items():
            ret_diag = _diagnose_return_glass_intersections(ex_c, c)
            if ret_diag is not None:
                contradictions.append(ret_diag)
        if len(extracted_ok) >= 2:
            prim_c = max(extracted_ok, key=lambda k: (len(extracted_ok[k]['rows']), k))
            prim_phys = [r for r in extracted_ok[prim_c]['rows'][1:] if r['role'] in ('refract', 'mirror') and r.get('position_mm') is not None]
            for c, ex_c in extracted_ok.items():
                if c == prim_c:
                    continue
                for r in ex_c['rows'][1:]:
                    if r['role'] not in ('refract', 'mirror') or r.get('position_mm') is None:
                        continue
                    op = np.asarray(r['position_mm'], float)
                    on = rotation_xyz(r.get('rotation_deg', [0.0, 0.0, 0.0]))[:, 2]
                    for pr in prim_phys:
                        pp = np.asarray(pr['position_mm'], float)
                        pn = rotation_xyz(pr.get('rotation_deg', [0.0, 0.0, 0.0]))[:, 2]
                        p_dist = float(np.linalg.norm(op - pp))
                        ang_deg = math.degrees(math.acos(float(np.clip(abs(float(np.dot(on, pn))), 0.0, 1.0))))
                        if p_dist < 1e-3 and ang_deg >= 0.005:
                            contradictions.append(dict(
                                code='co_located_tilt_mismatch',
                                config=c,
                                surface_id=r['id'],
                                conflicts_with_id=pr['id'],
                                position_diff_mm=round(p_dist, 6),
                                angle_diff_deg=round(ang_deg, 6),
                            ))

    out['per_config'] = per_config
    out['cross_config_contradictions'] = contradictions
    if mnum_configs > 1:
        out['recommended_next_steps'] = [
            'Step 1+2 (Recommended): Use direction="split_configs" (CLI: exchange split-configs --out-dir ...) to save each configuration as an independent single-config .zmx and strip all ignored surfaces (HIDE/IGNR/IGNM).',
            'Then open each clean single-config .zmx in OpticStudio, convert via zmx_to_ope, superimpose via ope_analyze_interferometry(mode="sequential_superposition", input_paths=[...]), or merge into one physical model via zmx_to_nonseq.',
        ]
    return out


def _attach_ignored_row_anchors(exchange_raw):
    """Populate `metadata.ignored_row_anchors` from `metadata.ignored_surfaces` when `use_native_layout=False`."""
    ex = copy.deepcopy(exchange_raw)
    meta = ex.setdefault('metadata', {})
    if not meta.get('use_native_layout') and meta.get('ignored_surfaces') and not meta.get('ignored_row_anchors'):
        rows_with_ns = [(int(r['native_surface']), r['id']) for r in ex['rows'] if 'native_surface' in r]
        anchors = []
        for ig in meta['ignored_surfaces']:
            ig_ns = int(ig.get('native_surface', -1))
            succ_id = next((rid for rns, rid in rows_with_ns if rns > ig_ns), ex['rows'][-1]['id'])
            anc = copy.deepcopy(ig)
            anc['before_id'] = succ_id
            anchors.append(anc)
        meta['ignored_row_anchors'] = anchors
    return ex


def _strip_ignored_from_exchange(exchange_raw):
    """Return a clean copy of an ope-lens-exchange-v1 dict with all ignored surfaces removed and native numbering compacted."""
    ex = validate(copy.deepcopy(exchange_raw))
    meta = ex.setdefault('metadata', {})
    raw_ignored = list(meta.get('ignored_surfaces') or [])
    raw_anchors = list(meta.get('ignored_row_anchors') or [])
    stripped = [
        dict(
            native_surface=ig.get('native_surface'),
            id=ig.get('id'),
            type=ig.get('type', 'Standard'),
        )
        for ig in (raw_ignored or raw_anchors)
    ]
    if meta.get('use_native_layout'):
        breaks = list(meta.get('coordinate_breaks') or [])
        surviving = sorted(
            {int(r['native_surface']) for r in ex['rows'] if 'native_surface' in r}
            | {int(b['native_surface']) for b in breaks if 'native_surface' in b}
        )
        old_to_new = {old_n: new_i for new_i, old_n in enumerate(surviving)}
        for r in ex['rows']:
            if 'native_surface' in r:
                r['native_surface'] = old_to_new[int(r['native_surface'])]
        for b in breaks:
            if 'native_surface' in b:
                b['native_surface'] = old_to_new[int(b['native_surface'])]
        old_gref = int(meta.get('global_reference_surface', 1))
        if old_gref in old_to_new:
            meta['global_reference_surface'] = old_to_new[old_gref]
        elif len(ex['rows']) > 1 and 'native_surface' in ex['rows'][1]:
            meta['global_reference_surface'] = int(ex['rows'][1]['native_surface'])
        else:
            meta['global_reference_surface'] = 0
        meta['coordinate_breaks'] = breaks
    meta['ignored_surfaces'] = []
    if 'ignored_row_anchors' in meta:
        meta['ignored_row_anchors'] = []
    return validate(ex), stripped


def strip_ignored_zmx_surfaces(
    zmx_path,
    out_path,
    *,
    config=None,
    agf_dir=None,
    engine='text',
    force=False,
):
    """Strip all ignored surfaces (HIDE/IGNR) from a single-config (or selected config) .zmx file cleanly.

    Preserves exact 3D geometry, CoordinateBreaks, GLRS global reference, coatings, glass catalogs, and
    extended surface types (DGRATING, FZERNIKE/SZERNIKE, cylindrical TOROIDAL), then verifies the saved file
    via full readback (`check_build`) and confirms zero ignored surfaces remain.
    """
    from .exchange_cli import _run_build_zemax, _run_extract_zemax

    inp = Path(zmx_path)
    out_p = Path(out_path)
    if out_p.exists() and not force:
        raise FileExistsError(f'Output exists; pass force=true or choose a new path: {out_p}')

    ex = _run_extract_zemax(inp, engine=engine, agf_dir=agf_dir, **({'config': int(config)} if config is not None else {}))
    ex_clean, stripped = _strip_ignored_from_exchange(ex)
    ex_clean['name'] = out_p.stem
    surf_before = (
        len(ex['rows'])
        + len(ex.get('metadata', {}).get('coordinate_breaks', []))
        + len(ex.get('metadata', {}).get('ignored_surfaces', []))
    )
    built = _run_build_zemax(out_p, ex_clean, engine=engine, agf_dir=agf_dir)
    rb = built['exchange']
    rb_ignored = rb.get('metadata', {}).get('ignored_surfaces') or []
    if rb_ignored:
        raise RuntimeError(f'Readback verification failed: {len(rb_ignored)} ignored surface(s) still present in {out_p}')
    surf_after = len(rb['rows']) + len(rb.get('metadata', {}).get('coordinate_breaks', []))
    return dict(
        schema='ope-zmx-strip-ignored-v1',
        input_path=str(inp.resolve()),
        output_path=str(out_p.resolve()),
        engine=built.get('engine', 'python-zmx-text'),
        surfaces_before=int(surf_before),
        surfaces_after=int(surf_after),
        active_rows=len(rb['rows']),
        coordinate_breaks=len(rb.get('metadata', {}).get('coordinate_breaks', [])),
        removed_count=len(stripped),
        removed_surfaces=stripped,
        saved_model_reopen_checked=bool(built.get('saved_model_reopen_checked', True)),
    )


def split_zmx_configs(
    zmx_path,
    out_dir,
    *,
    configs=None,
    strip_ignored=True,
    keep_raw=False,
    agf_dir=None,
    engine='text',
    force=False,
):
    """Split a multi-configuration .zmx into independent single-config .zmx files and strip ignored surfaces.

    Two explicit, auditable stages:
      1. Bake each requested configuration `c` into a standalone single-configuration `.zmx` (removing `MNUM`/MCE
         and resolving all MCE operands and pickups for config `c`).
      2. When `strip_ignored=True` (default), strip all ignored surfaces (`HIDE`/`IGNR`) from each single-config
         `.zmx`, cleanly renumbering surfaces and remapping `GLRS`, with full readback verification.
      Pass `keep_raw=True` to retain BOTH the Stage-1 `<stem>_cfg{c}_raw.zmx` and Stage-2 `<stem>_cfg{c}.zmx`
      files side-by-side for inspection in OpticStudio.
    """
    import json as _json
    from .exchange_cli import _run_build_zemax, _run_extract_zemax

    inp = Path(zmx_path)
    od = Path(out_dir)
    info = inspect_zmx_configs(inp)
    if info['mode'] != 'SEQ':
        raise ValueError(f'split_zmx_configs requires a sequential .zmx file (got MODE {info["mode"]})')
    cfg_list = [int(c) for c in configs] if configs else list(range(1, max(1, int(info['total_configs'])) + 1))
    if not cfg_list:
        raise ValueError('At least one configuration index is required')

    stem = inp.stem
    manifest_path = od / f'{stem}_split_manifest.json'
    planned = [manifest_path]
    for c in cfg_list:
        planned.append(od / f'{stem}_cfg{c}.zmx')
        if strip_ignored and keep_raw:
            planned.append(od / f'{stem}_cfg{c}_raw.zmx')
    if not force:
        existing = [fp for fp in planned if fp.exists()]
        if existing:
            raise FileExistsError('Output exists; pass force=true or choose a new directory: ' + ', '.join(str(x) for x in existing))
    od.mkdir(parents=True, exist_ok=True)

    outputs = []
    for c in cfg_list:
        ex_c = _run_extract_zemax(inp, engine=engine, agf_dir=agf_dir, config=c)
        final_p = od / f'{stem}_cfg{c}.zmx'
        raw_p = od / f'{stem}_cfg{c}_raw.zmx'
        if not strip_ignored:
            ex_out = _attach_ignored_row_anchors(ex_c)
            ex_out['name'] = final_p.stem
            built = _run_build_zemax(final_p, ex_out, engine=engine, agf_dir=agf_dir)
            rb = built['exchange']
            outputs.append(dict(
                config=c,
                path=str(final_p.resolve()),
                raw_path=str(final_p.resolve()),
                strip_ignored=False,
                engine=built.get('engine', 'python-zmx-text'),
                surfaces_total=len(rb['rows']) + len(rb.get('metadata', {}).get('coordinate_breaks', [])) + len(rb.get('metadata', {}).get('ignored_surfaces', [])),
                active_rows=len(rb['rows']),
                coordinate_breaks=len(rb.get('metadata', {}).get('coordinate_breaks', [])),
                ignored_remaining=len(rb.get('metadata', {}).get('ignored_surfaces', [])),
                removed_count=0,
                removed_surfaces=[],
                saved_model_reopen_checked=bool(built.get('saved_model_reopen_checked', True)),
            ))
        elif keep_raw:
            # Stage 1: save independent single-config .zmx retaining all ignored surfaces
            ex_raw_c = _attach_ignored_row_anchors(ex_c)
            ex_raw_c['name'] = raw_p.stem
            _run_build_zemax(raw_p, ex_raw_c, engine=engine, agf_dir=agf_dir)
            # Stage 2: strip ignored surfaces from that standalone single-config .zmx!
            stripped_rep = strip_ignored_zmx_surfaces(raw_p, final_p, agf_dir=agf_dir, engine=engine, force=True)
            outputs.append(dict(
                config=c,
                path=stripped_rep['output_path'],
                raw_path=str(raw_p.resolve()),
                strip_ignored=True,
                engine=stripped_rep['engine'],
                surfaces_before=stripped_rep['surfaces_before'],
                surfaces_after=stripped_rep['surfaces_after'],
                active_rows=stripped_rep['active_rows'],
                coordinate_breaks=stripped_rep['coordinate_breaks'],
                ignored_remaining=0,
                removed_count=stripped_rep['removed_count'],
                removed_surfaces=stripped_rep['removed_surfaces'],
                saved_model_reopen_checked=stripped_rep['saved_model_reopen_checked'],
            ))
        else:
            ex_clean, stripped = _strip_ignored_from_exchange(ex_c)
            ex_clean['name'] = final_p.stem
            surf_before = (
                len(ex_c['rows'])
                + len(ex_c.get('metadata', {}).get('coordinate_breaks', []))
                + len(ex_c.get('metadata', {}).get('ignored_surfaces', []))
            )
            built = _run_build_zemax(final_p, ex_clean, engine=engine, agf_dir=agf_dir)
            rb = built['exchange']
            if rb.get('metadata', {}).get('ignored_surfaces'):
                raise RuntimeError(f'Readback verification failed: ignored surfaces still present in {final_p}')
            surf_after = len(rb['rows']) + len(rb.get('metadata', {}).get('coordinate_breaks', []))
            outputs.append(dict(
                config=c,
                path=str(final_p.resolve()),
                strip_ignored=True,
                engine=built.get('engine', 'python-zmx-text'),
                surfaces_before=int(surf_before),
                surfaces_after=int(surf_after),
                active_rows=len(rb['rows']),
                coordinate_breaks=len(rb.get('metadata', {}).get('coordinate_breaks', [])),
                ignored_remaining=0,
                removed_count=len(stripped),
                removed_surfaces=stripped,
                saved_model_reopen_checked=bool(built.get('saved_model_reopen_checked', True)),
            ))

    result = dict(
        schema='ope-zmx-split-configs-v1',
        source_zmx=str(inp.resolve()),
        total_configs_in_source=int(info['total_configs']),
        exported_configs=cfg_list,
        strip_ignored=bool(strip_ignored),
        keep_raw=bool(keep_raw),
        out_dir=str(od.resolve()),
        manifest_path=str(manifest_path.resolve()),
        configs=outputs,
        zmx_paths=[item['path'] for item in outputs],
    )
    manifest_path.write_text(_json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


def merge_zmx_configs_to_nonseq(
    path,
    *,
    configs=None,
    agf_dir=None,
    engine='text',
    detector_placement='behind_source',
    detector_offset_mm=10.0,
    detector_pixels=64,
    max_events=16,
    max_paths=80000,
    fresnel_split=True,
    exclude_surface_ids=None,
    include_conflicting_mirrors=False,
    surface_reflectances=None,
    ar_upstream=False,
    surface_coatings=None,
    apply_zmx_coatings=True,
):
    """Deterministically merge either a multi-configuration .zmx OR a list of independent single-config .zmx files into one physical non-sequential OPE model.

    Designed for interferometers and multi-reflection cavities that Zemax sequential mode splits into multiple
    configurations (or already split via `split_zmx_configs` into cleaned single-config `.zmx` files):
      1. Extracts all requested configurations deterministically and selects the deepest physical path as base.
      2. Strips sequential dummy reference planes & overlapping Coordinate-Return image planes.
      3. Collapses zero-gap identical-material surface pairs (e.g., split doublets with T=0 air gap).
      4. Deduplicates sequential placeholder mirrors coplanar with physical refractive interfaces while explicitly
         flagging inter-config geometric contradictions (e.g., co-located mirrors with mismatched tilt angles or
         missing return glass passes) in `metadata.merge_diagnostics`.
      5. Switches to `mode='nonsequential'` with Fresnel splitting enabled and places a clean one-sided return
         detector (`behind_source`, `cavity_tap`, or lossless `cavity_inline`) with optional `ar_upstream` and coatings.
    """
    from .agent_tools import _audit_normalized_model
    from .exchange_cli import _auto_model_defaults, _run_extract_zemax
    from .exchange_model import to_model
    from .models import rotation_xyz
    from .optical_model import normalize
    from .scene import DEFAULTS

    if isinstance(path, (list, tuple)):
        path_list = [Path(x) for x in path]
        if not path_list:
            raise ValueError('At least one .zmx path is required')
        p = path_list[0]
        cfg_list = list(range(1, len(path_list) + 1))
        extracted = {}
        models = {}
        for idx_p, sub_p in enumerate(path_list, 1):
            sub_info = inspect_zmx_configs(sub_p)
            if sub_info['mode'] != 'SEQ':
                raise ValueError(f'merge_zmx_configs_to_nonseq requires sequential .zmx files (got MODE {sub_info["mode"]} in {sub_p})')
            ex_c = _run_extract_zemax(sub_p, engine=engine, agf_dir=agf_dir)
            defs = _auto_model_defaults(ex_c)
            use_poly = len(ex_c.get('wavelengths_nm', [])) > 1
            m_c = to_model(
                ex_c,
                launch_z_mm=defs['launch_z_mm'],
                cone_half_angle_rad=defs['cone_half_angle_rad'],
                beam_diameter_mm=defs['beam_diameter_mm'],
                polychromatic=use_poly,
                apply_zmx_coatings=False,  # Apply to the merged faces after deduplication.
            )
            extracted[idx_p] = ex_c
            models[idx_p] = m_c
        source_zmx_ref = [str(x) for x in path_list]
    else:
        p = Path(path)
        info = inspect_zmx_configs(p)
        if info['mode'] != 'SEQ':
            raise ValueError(f'merge_zmx_configs_to_nonseq requires a sequential .zmx file (got MODE {info["mode"]})')
        cfg_list = list(configs) if configs else list(range(1, max(1, info['total_configs']) + 1))
        if not cfg_list:
            raise ValueError('At least one configuration index is required')

        extracted = {}
        models = {}
        for c in cfg_list:
            ex_c = _run_extract_zemax(p, engine=engine, agf_dir=agf_dir, config=int(c))
            defs = _auto_model_defaults(ex_c)
            use_poly = len(ex_c.get('wavelengths_nm', [])) > 1
            m_c = to_model(
                ex_c,
                launch_z_mm=defs['launch_z_mm'],
                cone_half_angle_rad=defs['cone_half_angle_rad'],
                beam_diameter_mm=defs['beam_diameter_mm'],
                polychromatic=use_poly,
                apply_zmx_coatings=False,  # Apply to the merged faces after deduplication.
            )
            extracted[int(c)] = ex_c
            models[int(c)] = m_c
        source_zmx_ref = str(p)

    def _phys_elems(m_doc):
        out_e = []
        for el in m_doc.get('elements', []):
            if not el.get('enabled', True):
                continue
            if el.get('type') == 'interface':
                k = (el.get('parameters', {}).get('interaction') or {}).get('kind', '')
                if k in ('reference', 'plane', 'detector'):
                    continue
            elif el.get('type') == 'detector':
                continue
            out_e.append(el)
        return out_e

    # Pick configuration with the most physical optical interfaces as the base geometry
    primary_cfg = max(cfg_list, key=lambda c: (len(_phys_elems(models[int(c)])), int(c)))
    base_model = copy.deepcopy(models[primary_cfg])
    excl = set(exclude_surface_ids or ())
    refl_map = {str(k): float(v) for k, v in (surface_reflectances or {}).items()}

    diagnostics = dict(
        source_zmx=source_zmx_ref,
        merged_configs=[int(c) for c in cfg_list],
        primary_config=int(primary_cfg),
        stripped_dummy_surfaces=[],
        collapsed_zero_gap_pairs=[],
        merged_placeholder_mirrors=[],
        added_from_other_configs=[],
        contradictions=[],
        detector_placement=detector_placement,
    )

    # Map (config, surface_id) -> extracted source row for exact aperture-origin auditing
    rows_by_cfg_id = {int(c): {r['id']: r for r in extracted[int(c)]['rows']} for c in cfg_list}
    elem_source_row = {}

    # 1) Strip dummy sequential reference/detector planes from primary config
    kept_elems = []
    for el in base_model.get('elements', []):
        if not el.get('enabled', True):
            continue
        eid = el['id']
        if eid in excl:
            diagnostics['stripped_dummy_surfaces'].append(dict(id=eid, reason='excluded_by_user'))
            continue
        if el.get('type') == 'interface':
            ik = (el['parameters']['interaction'] or {}).get('kind', '')
            if ik in ('reference', 'plane', 'detector'):
                diagnostics['stripped_dummy_surfaces'].append(dict(id=eid, reason=f'sequential_{ik}'))
                continue
            # Clear sequential-only virtual_propagation flag in physical non-sequential space
            el['parameters']['interaction'].pop('virtual_propagation', None)
        elif el.get('type') == 'detector':
            diagnostics['stripped_dummy_surfaces'].append(dict(id=eid, reason='sequential_detector'))
            continue
        kept_elems.append(el)
        if eid in rows_by_cfg_id[int(primary_cfg)]:
            elem_source_row[eid] = rows_by_cfg_id[int(primary_cfg)][eid]

    # 2) Collapse zero-gap identical-material pairs (e.g., S6 R=260 -> T=0 air -> S7 R=260 back into exact same medium)
    collapsed = []
    collapsed_zero_gap_ids = set()
    idx_e = 0
    while idx_e < len(kept_elems):
        if idx_e + 1 < len(kept_elems):
            a, b = kept_elems[idx_e], kept_elems[idx_e + 1]
            if a.get('type') == 'interface' and b.get('type') == 'interface':
                pa, pb = a['parameters'], b['parameters']
                ia, ib = pa['interaction'], pb['interaction']
                ga, gb = pa['geometry'], pb['geometry']
                pos_diff = float(np.linalg.norm(np.asarray(a['position_mm'], float) - np.asarray(b['position_mm'], float)))
                rot_diff = float(np.max(np.abs(rotation_xyz(a['rotation_deg']) - rotation_xyz(b['rotation_deg']))))
                rad_diff = abs(float(ga.get('radius_mm', 0.0)) - float(gb.get('radius_mm', 0.0)))
                same_glass_bridge = (
                    ia.get('kind') == 'refract' and ib.get('kind') == 'refract'
                    and pos_diff < 1e-6 and rot_diff < 1e-6 and rad_diff < 1e-6
                    and ia.get('medium_after') == ib.get('medium_before')
                    and ia.get('medium_before') == ib.get('medium_after')
                    and ia.get('medium_before') != ia.get('medium_after')
                )
                if same_glass_bridge:
                    diagnostics['collapsed_zero_gap_pairs'].append(dict(
                        first_id=a['id'], second_id=b['id'],
                        medium=ia.get('medium_before'), radius_mm=float(ga.get('radius_mm', 0.0)),
                    ))
                    collapsed_zero_gap_ids.add(a['id'])
                    collapsed_zero_gap_ids.add(b['id'])
                    idx_e += 2
                    continue
        collapsed.append(kept_elems[idx_e])
        idx_e += 1
    kept_elems = collapsed

    # 2b) Deduplicate co-located, co-planar double-pass return copies within primary_cfg
    # (requires at least one intervening reflection, tight <= 1 um vertex match, and matching medium-pair topology
    # so thin optical plates/etalons with consecutive refractive faces are NEVER merged).
    from .optical_model import medium_index as _medium_index
    lam_ref_nm = float(base_model['illumination'].get('lambda_nm', 550.0) or 550.0)

    def _normal_of(el):
        return rotation_xyz(el['rotation_deg'])[:, 2]

    def _is_reflective(el):
        if el.get('type') == 'mirror':
            return True
        if el.get('type') == 'interface':
            inter = el.get('parameters', {}).get('interaction') or {}
            if inter.get('kind') == 'mirror':
                return True
            if inter.get('kind') == 'grating' and inter.get('grating_mode', 'reflection') == 'reflection':
                return True
        return False

    def _elem_media_n(m_doc, el):
        inter = (el.get('parameters', {}).get('interaction') or {}) if el.get('type') == 'interface' else {}
        mb = inter.get('medium_before', m_doc['environment']['medium_id'])
        ma = inter.get('medium_after', m_doc['environment']['medium_id'])
        return float(_medium_index(m_doc, mb, lam_ref_nm)), float(_medium_index(m_doc, ma, lam_ref_nm))

    deduped_primary = []
    deduped_return_ids = set()
    for el in kept_elems:
        if el.get('type') == 'interface':
            ep = np.asarray(el['position_mm'], float)
            en = _normal_of(el)
            erad = float((el.get('parameters', {}).get('geometry') or {}).get('radius_mm', 0.0))
            ekind = (el.get('parameters', {}).get('interaction') or {}).get('kind', '')
            neb, nea = _elem_media_n(base_model, el)
            matched_prev = None
            for prev_i, prev_el in enumerate(deduped_primary):
                if prev_el.get('type') != 'interface':
                    continue
                # Require at least one reflection strictly between prev_el and el
                n_mir_between = sum(1 for mid_el in deduped_primary[prev_i + 1:] if _is_reflective(mid_el))
                if n_mir_between < 1:
                    continue
                pkind = (prev_el.get('parameters', {}).get('interaction') or {}).get('kind', '')
                if ekind != pkind:
                    continue
                pp = np.asarray(prev_el['position_mm'], float)
                pn = _normal_of(prev_el)
                prad = float((prev_el.get('parameters', {}).get('geometry') or {}).get('radius_mm', 0.0))
                p_dist = float(np.linalg.norm(ep - pp))
                dot_n = float(np.dot(en, pn))
                cos_ang = float(np.clip(abs(dot_n), 0.0, 1.0))
                ang_deg = math.degrees(math.acos(cos_ang))
                rad_diff = abs(erad - prad) if dot_n >= 0.0 else abs(erad + prad)
                if p_dist < 1e-3 and ang_deg < 0.005 and rad_diff < 1e-3:
                    if ekind == 'refract':
                        npb, npa = _elem_media_n(base_model, prev_el)
                        if n_mir_between % 2 == 1:
                            # Odd reflections -> reversed traversal across the same physical interface
                            if not (abs(neb - npa) < 1e-5 and abs(nea - npb) < 1e-5):
                                continue
                        else:
                            # Even reflections (ring cavity) -> same-direction traversal
                            if not (abs(neb - npb) < 1e-5 and abs(nea - npa) < 1e-5):
                                continue
                    matched_prev = (prev_el, p_dist, ang_deg)
                    break
            if matched_prev is not None:
                prev_el, p_dist, ang_deg = matched_prev
                diagnostics.setdefault('deduplicated_return_surfaces', []).append(dict(
                    config=primary_cfg, return_id=el['id'], merged_into_id=prev_el['id'],
                    position_diff_mm=round(p_dist, 6), angle_diff_deg=round(ang_deg, 6),
                ))
                deduped_return_ids.add(el['id'])
                continue
        deduped_primary.append(el)
    kept_elems = deduped_primary

    # 3) Inspect other configs for placeholder mirrors, distinct physical surfaces, and contradictions
    first_cavity_idx = None
    for c in cfg_list:
        c = int(c)
        if c == primary_cfg:
            continue
        other_m = models[c]
        # Import any media present only in other config
        for mk, mv in (other_m.get('media') or {}).items():
            if mk not in base_model['media']:
                base_model['media'][mk] = copy.deepcopy(mv)
        for oel in _phys_elems(other_m):
            oid = oel['id']
            if oid in excl or oid in collapsed_zero_gap_ids or oid in deduped_return_ids:
                continue
            op = np.asarray(oel['position_mm'], float)
            on = _normal_of(oel)
            okind = (oel.get('parameters', {}).get('interaction') or {}).get('kind', oel.get('type'))
            orad = float((oel.get('parameters', {}).get('geometry') or {}).get('radius_mm', 0.0))

            matched_exact = None
            matched_coloc_diff_tilt = None
            for k_i, kel in enumerate(kept_elems):
                kp = np.asarray(kel['position_mm'], float)
                kn = _normal_of(kel)
                krad = float((kel.get('parameters', {}).get('geometry') or {}).get('radius_mm', 0.0))
                p_dist = float(np.linalg.norm(op - kp))
                dot_n = float(np.dot(on, kn))
                cos_ang = float(np.clip(abs(dot_n), 0.0, 1.0))
                ang_deg = math.degrees(math.acos(cos_ang))
                rad_diff = abs(orad - krad) if dot_n >= 0.0 else abs(orad + krad)
                if p_dist < 1e-3 and ang_deg < 0.005 and rad_diff < 1e-3:
                    matched_exact = (k_i, kel, p_dist, ang_deg)
                    break
                if p_dist < 1e-3 and ang_deg >= 0.005:
                    matched_coloc_diff_tilt = (k_i, kel, p_dist, ang_deg)

            if matched_exact is not None:
                k_i, kel, p_dist, ang_deg = matched_exact
                if okind == 'mirror' and (kel.get('parameters', {}).get('interaction') or {}).get('kind') == 'refract':
                    diagnostics['merged_placeholder_mirrors'].append(dict(
                        config=c, placeholder_id=oid, merged_into_id=kel['id'],
                        position_diff_mm=round(p_dist, 6), angle_diff_deg=round(ang_deg, 6),
                    ))
                    if first_cavity_idx is None or k_i < first_cavity_idx:
                        first_cavity_idx = k_i
            elif matched_coloc_diff_tilt is not None:
                k_i, kel, p_dist, ang_deg = matched_coloc_diff_tilt
                diagnostics['contradictions'].append(dict(
                    code='co_located_tilt_mismatch',
                    config=c,
                    surface_id=oid,
                    conflicts_with_id=kel['id'],
                    position_diff_mm=round(p_dist, 6),
                    angle_diff_deg=round(ang_deg, 6),
                    message=(
                        f"Config {c} surface '{oid}' ({okind}) sits at the same 3D vertex as primary surface '{kel['id']}' "
                        f"(Δpos={p_dist:.4f} mm) but is tilted by {ang_deg:.4f} deg relative to it; "
                        f"{'kept as extra element' if include_conflicting_mirrors else 'omitted from merged physical entity to avoid overlapping surfaces (pass include_conflicting_mirrors=True to keep)'}."
                    ),
                ))
                if first_cavity_idx is None or k_i < first_cavity_idx:
                    first_cavity_idx = k_i
                if include_conflicting_mirrors:
                    dup = copy.deepcopy(oel)
                    dup['id'] = f'{oid}_cfg{c}' if any(e['id'] == oid for e in kept_elems) else oid
                    if dup.get('type') == 'interface':
                        dup['parameters']['interaction'].pop('virtual_propagation', None)
                    kept_elems.append(dup)
                    if oid in rows_by_cfg_id[c]:
                        elem_source_row[dup['id']] = rows_by_cfg_id[c][oid]
            else:
                # Distinct physical surface from another configuration
                dup = copy.deepcopy(oel)
                dup['id'] = f'{oid}_cfg{c}' if any(e['id'] == oid for e in kept_elems) else oid
                if dup.get('type') == 'interface':
                    dup['parameters']['interaction'].pop('virtual_propagation', None)
                kept_elems.append(dup)
                if oid in rows_by_cfg_id[c]:
                    elem_source_row[dup['id']] = rows_by_cfg_id[c][oid]
                diagnostics['added_from_other_configs'].append(dict(config=c, id=dup['id'], kind=okind))

    # Diagnose whether traced sequential return rays intersect upstream glass interfaces within their finite apertures
    for c in cfg_list:
        ret_diag = _diagnose_return_glass_intersections(extracted[int(c)], int(c))
        if ret_diag is not None:
            diagnostics['contradictions'].append(ret_diag)

    # 4a) Surface DIAM=0 healing in non-sequential merge:
    #     Prefer exact sequential ray-envelope solutions already computed by resolve_missing_diam_apertures()
    #     during extract_zmx_text(), falling back to neighbor-diameter heuristic ONLY if envelope tracing
    #     did not produce a positive diameter. NEVER modify explicit apertures (CLAP/SQAP/ELAP/FLAP) or DIAM>0.
    envelope_healed_by_sid = {}
    for c in cfg_list:
        ah = (extracted[int(c)].get('metadata') or {}).get('aperture_healing') or {}
        for item in ah.get('surfaces') or ():
            sid_h = item.get('id')
            if sid_h and sid_h not in envelope_healed_by_sid:
                envelope_healed_by_sid[sid_h] = item

    healed_apertures = []
    illum_w = float(base_model['illumination'].get('width_mm', 0.0) or 0.0)
    last_good_diam = illum_w if illum_w > 0.0 else 10.0
    for el in kept_elems:
        if el.get('type') == 'interface':
            ap = el['parameters']['aperture']
            w_cur = float(ap.get('width_mm', 0.0) or 0.0)
            h_cur = float(ap.get('height_mm', 0.0) or 0.0)
            src_row = elem_source_row.get(el['id'])
            src_ap_type = (src_row or {}).get('native_aperture_type')
            src_sd = float((src_row or {}).get('semi_diameter_mm', 0.0) or 0.0) if src_row is not None else max(w_cur, h_cur) * 0.5
            src_id = (src_row or {}).get('id', el['id'])
            env_info = envelope_healed_by_sid.get(src_id) or envelope_healed_by_sid.get(el['id'])
            is_missing_diam = (
                ap.get('shape') == 'unbounded'
                and src_ap_type == 'None'
                and src_sd <= 1e-9
            )
            if env_info is not None and max(w_cur, h_cur) > 1e-9:
                if ap.get('shape') == 'unbounded':
                    ap['shape'] = 'circle'
                solved_d = round(max(w_cur, h_cur), 6)
                healed_apertures.append(dict(
                    id=el['id'],
                    old_diameter_mm=0.0,
                    solved_diameter_mm=solved_d,
                    inherited_diameter_mm=solved_d,
                    method=env_info.get('method', 'sequential_envelope'),
                    reason=env_info.get('reason', 'missing_source_diam_zero'),
                ))
                last_good_diam = max(solved_d, last_good_diam * 0.5)
            elif is_missing_diam:
                new_d = round(last_good_diam * 1.08, 4)
                ap['shape'] = 'circle'
                ap['width_mm'] = new_d
                ap['height_mm'] = new_d
                healed_apertures.append(dict(
                    id=el['id'],
                    old_diameter_mm=max(w_cur, h_cur),
                    solved_diameter_mm=new_d,
                    inherited_diameter_mm=new_d,
                    method='heuristic_fallback',
                    reason='missing_source_diam_zero',
                ))
            else:
                if ap.get('shape') == 'unbounded':
                    ap['shape'] = 'circle'
                last_good_diam = max(w_cur, h_cur, last_good_diam * 0.5)
    if healed_apertures:
        diagnostics['healed_inactive_apertures'] = healed_apertures

    # Determine cavity entry anchor index cleanly (used by ar_upstream, cavity_tap, cavity_inline)
    anchor_i = first_cavity_idx
    if anchor_i is None:
        # Fallback: first mirror or last refractive element before a mirror
        mir_pos_i = next(
            (i for i, el in enumerate(kept_elems)
             if el.get('type') == 'mirror' or (el.get('type') == 'interface' and (el['parameters']['interaction'] or {}).get('kind') == 'mirror')),
            None,
        )
        if mir_pos_i is not None:
            anchor_i = mir_pos_i
        else:
            anchor_i = max(0, len(kept_elems) - 1)

    # 4b) Apply optional explicit reflectances on planar mirrors/splitters
    if refl_map:
        for idx_r, el in enumerate(kept_elems):
            eid = el['id']
            if eid not in refl_map:
                continue
            r_val = float(refl_map[eid])
            if not (0.0 <= r_val <= 1.0):
                raise ValueError(f'surface_reflectances[{eid!r}] must be in [0, 1], got {r_val}')
            if el.get('type') == 'interface':
                g_p = el['parameters']['geometry']
                i_p = el['parameters']['interaction']
                if i_p.get('kind') == 'mirror' and abs(float(g_p.get('radius_mm', 0.0))) < 1e-12 and r_val < 1.0:
                    ap = el['parameters']['aperture']
                    sp_p = copy.deepcopy(DEFAULTS['splitter'])
                    sp_p.update(
                        shape='circle' if ap.get('shape') in ('circle', 'unbounded') else 'rectangle',
                        width_mm=float(ap.get('width_mm', 25.0)),
                        height_mm=float(ap.get('height_mm', 25.0)),
                        reflectance=r_val,
                        transmittance=max(0.0, 1.0 - r_val),
                    )
                    kept_elems[idx_r] = dict(
                        id=eid, name=el.get('name', eid), type='splitter', enabled=True,
                        position_mm=list(el['position_mm']), rotation_deg=list(el['rotation_deg']),
                        parameters=sp_p,
                    )

    # 4c) Apply per-surface coatings in clean priority order:
    #     (1) ZMX COAT auto-mapping -> (2) ar_upstream ideal_ar -> (3) explicit surface_coatings overrides
    from .anisotropic_grin import validate_coating_spec

    def _set_elem_coating(el, spec):
        valid_spec = validate_coating_spec(spec, f'coating({el["id"]})')
        if el.get('type') == 'interface':
            el['parameters']['interaction']['coating'] = valid_spec
            return True
        if el.get('type') == 'splitter':
            el['parameters']['coating'] = valid_spec
            return True
        return False

    applied_coatings = {}
    unmapped_coatings = {}
    ar_upstream_surfaces = []

    zmx_coat_map = {}
    for c in cfg_list:
        zmx_coat_map.update(models[int(c)].get('metadata', {}).get('surface_coatings') or {})
    zmx_coat_map.update(base_model.get('metadata', {}).get('surface_coatings') or {})
    if apply_zmx_coatings:
        for el in kept_elems:
            eid = el['id']
            cname = zmx_coat_map.get(eid)
            if not cname:
                continue
            parsed = parse_zmx_coating_to_ope(cname, catalog_only=True)
            if parsed is not None:
                if _set_elem_coating(el, parsed):
                    applied_coatings[eid] = dict(source='zmx_coat', zmx_name=cname, coating=parsed)
            else:
                unmapped_coatings[eid] = str(cname)

    if ar_upstream and anchor_i > 0:
        for i_up in range(anchor_i):
            el = kept_elems[i_up]
            if el.get('type') == 'interface' and (el['parameters']['interaction'] or {}).get('kind') == 'refract':
                spec = dict(type='ideal_ar')
                if _set_elem_coating(el, spec):
                    ar_upstream_surfaces.append(el['id'])
                    applied_coatings[el['id']] = dict(source='ar_upstream', coating=spec)

    if surface_coatings:
        by_id = {el['id']: el for el in kept_elems}
        for sid, raw_c in surface_coatings.items():
            sid_s = str(sid)
            if sid_s not in by_id:
                raise ValueError(f'surface_coatings references unknown merged surface {sid_s!r}; available: {sorted(by_id)}')
            if isinstance(raw_c, str):
                spec = parse_zmx_coating_to_ope(raw_c)
                if spec is None:
                    raise ValueError(f'Unrecognized coating shorthand {raw_c!r} for surface {sid_s!r}; pass an OPE coating dict or standard COAT token (AR, I.50, I.95, ideal_ar)')
            else:
                spec = copy.deepcopy(raw_c)
            if _set_elem_coating(by_id[sid_s], spec):
                applied_coatings[sid_s] = dict(source='explicit', coating=validate_coating_spec(spec))
                unmapped_coatings.pop(sid_s, None)

    if applied_coatings:
        diagnostics['applied_coatings'] = applied_coatings
    if unmapped_coatings:
        diagnostics['unmapped_coatings'] = unmapped_coatings
    if ar_upstream_surfaces:
        diagnostics['ar_upstream_surfaces'] = ar_upstream_surfaces

    # 5) Place one-sided return detector cleanly in air
    src = base_model['illumination']
    p_src_raw = src.get('position') if src.get('position') is not None else src.get('position_mm', [0.0, 0.0, 0.0])
    rot_src_raw = src.get('rotation') if src.get('rotation') is not None else src.get('rotation_deg', [0.0, 0.0, 0.0])
    p_src = np.asarray(p_src_raw, dtype=np.float64)
    R_src = rotation_xyz(rot_src_raw)
    k_src = R_src[:, 2]
    beam_w = max(float(src.get('width_mm', 10.0) or 10.0), float(src.get('height_mm', 10.0) or 10.0))

    if detector_placement == 'behind_source':
        det_pos = (p_src - k_src * abs(float(detector_offset_mm))).tolist()
        det_rot = list(rot_src_raw)
        det_size = max(beam_w * 1.5, 20.0)
        det_p = copy.deepcopy(DEFAULTS['detector'])
        det_p.update(
            width_mm=det_size,
            height_mm=det_size,
            pixels_x=int(detector_pixels),
            pixels_y=int(detector_pixels),
            absorb=True,
        )
        det_elem = dict(
            id='DET_RETURN', name='Return Interferometer Detector', type='detector', enabled=True,
            position_mm=[_clean_zero(v) for v in det_pos], rotation_deg=det_rot, parameters=det_p,
        )
        kept_elems.insert(0, det_elem)
    elif detector_placement == 'cavity_inline':
        anchor = kept_elems[anchor_i]
        p_anc = np.asarray(anchor['position_mm'], float)
        R_anc = rotation_xyz(anchor['rotation_deg'])
        n_anc = R_anc[:, 2]
        # Ensure monitor local +n aligns with forward beam approaching anchor so direction_filter='backward' captures return rays!
        p_prev = np.asarray(kept_elems[anchor_i - 1]['position_mm'], float) if anchor_i > 0 else p_src
        k_app = p_anc - p_prev
        if float(np.linalg.norm(k_app)) > 1e-6 and float(np.dot(k_app, n_anc)) < 0.0:
            R_det = R_anc @ _rx(180.0)
            n_fwd = -n_anc
        else:
            R_det = R_anc
            n_fwd = n_anc
        req_off = abs(float(detector_offset_mm))
        eff_off = req_off
        # Check clearance against ALL upstream elements along n_fwd so DET_RETURN never coincides with any surface!
        upstream_gaps = []
        for other_i, other_el in enumerate(kept_elems):
            if other_i == anchor_i:
                continue
            d_along = float(np.dot(p_anc - np.asarray(other_el['position_mm'], float), n_fwd))
            if d_along > 1e-4:
                upstream_gaps.append(d_along)
        if upstream_gaps:
            min_gap = min(upstream_gaps)
            if req_off >= min_gap - 1e-3 or any(abs(req_off - g) < 1e-2 for g in upstream_gaps):
                eff_off = round(0.5 * min_gap, 6)
        det_pos = p_anc - n_fwd * eff_off
        ap_anc = (anchor.get('parameters') or {}).get('aperture') or {}
        cav_diam = max(float(ap_anc.get('width_mm', beam_w) or beam_w), float(ap_anc.get('height_mm', beam_w) or beam_w))
        det_size = max(cav_diam * 1.15, beam_w * 1.25, 20.0)
        det_p = copy.deepcopy(DEFAULTS['detector'])
        det_p.update(
            width_mm=det_size,
            height_mm=det_size,
            pixels_x=int(detector_pixels),
            pixels_y=int(detector_pixels),
            absorb=False,
            direction_filter='backward',
        )
        det_elem = dict(
            id='DET_RETURN', name='Cavity Inline Return Monitor', type='detector', enabled=True,
            position_mm=[_clean_zero(v) for v in det_pos.tolist()],
            rotation_deg=_ope_euler_from_matrix(R_det),
            parameters=det_p,
        )
        kept_elems.insert(anchor_i, det_elem)
        diagnostics['cavity_inline_monitor'] = dict(
            anchor_id=anchor['id'],
            requested_offset_mm=req_off,
            actual_offset_mm=eff_off,
            position_mm=det_elem['position_mm'],
            direction_filter='backward',
            absorb=False,
        )
    elif detector_placement == 'cavity_tap':
        anchor = kept_elems[anchor_i]
        p_anc = np.asarray(anchor['position_mm'], float)
        R_anc = rotation_xyz(anchor['rotation_deg'])
        n_anc = R_anc[:, 2]
        ap_anc = (anchor.get('parameters') or {}).get('aperture') or {}
        cav_diam = max(float(ap_anc.get('width_mm', beam_w) or beam_w), float(ap_anc.get('height_mm', beam_w) or beam_w))
        tap_pos = p_anc - n_anc * abs(float(detector_offset_mm))
        # Tilt tap splitter 45 deg around local u_anc so returning rays (-n_anc) reflect sideways along +v_anc
        R_tap = R_anc @ _rx(45.0)
        sp_p = copy.deepcopy(DEFAULTS['splitter'])
        sp_p.update(
            shape='circle',
            width_mm=cav_diam * 1.5,
            height_mm=cav_diam * 1.5,
            reflectance=0.5,
            transmittance=0.5,
        )
        tap_elem = dict(
            id='BS_CAVITY_TAP', name='Cavity Return Tap Splitter', type='splitter', enabled=True,
            position_mm=[_clean_zero(v) for v in tap_pos.tolist()],
            rotation_deg=_ope_euler_from_matrix(R_tap),
            parameters=sp_p,
        )
        det_pos = tap_pos + R_anc[:, 1] * (cav_diam * 0.8 + 20.0)
        R_det = R_anc @ _rx(-90.0)
        det_p = copy.deepcopy(DEFAULTS['detector'])
        det_p.update(
            width_mm=cav_diam * 1.25,
            height_mm=cav_diam * 1.25,
            pixels_x=int(detector_pixels),
            pixels_y=int(detector_pixels),
            absorb=True,
        )
        det_elem = dict(
            id='DET_RETURN', name='Cavity Return Tap Detector', type='detector', enabled=True,
            position_mm=[_clean_zero(v) for v in det_pos.tolist()],
            rotation_deg=_ope_euler_from_matrix(R_det),
            parameters=det_p,
        )
        kept_elems.insert(anchor_i, tap_elem)
        kept_elems.append(det_elem)
    else:
        raise ValueError(f"Unsupported detector_placement {detector_placement!r}; use 'behind_source', 'cavity_tap', or 'cavity_inline'")

    # Scale max_distance_mm to cover full double-pass + multi-bounce optical path span cleanly
    pts_chain = [p_src] + [np.asarray(el['position_mm'], float) for el in kept_elems]
    unfolded_span = sum(float(np.linalg.norm(pts_chain[k + 1] - pts_chain[k])) for k in range(len(pts_chain) - 1))
    auto_max_dist = min(9.5e5, max(float(base_model['tracing'].get('max_distance_mm', 2000.0)), round(max(unfolded_span, 500.0) * 6.0, 1)))
    min_double_pass_events = max(int(max_events), 2 * len(kept_elems) + 6)

    base_model['mode'] = 'nonsequential'
    base_model['id'] = f"{base_model.get('id', p.stem)}_nonseq"
    base_model['name'] = f"{base_model.get('name', p.stem)} (Merged Non-Sequential)"
    base_model['elements'] = kept_elems
    base_model['tracing']['sequence'] = []
    base_model['tracing']['fresnel_split'] = bool(fresnel_split)
    base_model['tracing']['max_events'] = int(min(200, min_double_pass_events))
    base_model['tracing']['max_distance_mm'] = float(auto_max_dist)
    base_model['tracing']['max_paths'] = int(max_paths)
    base_model['tracing']['min_relative_weight'] = min(float(base_model['tracing'].get('min_relative_weight', 1e-6)), 1e-7)
    base_model['analysis']['detector_id'] = 'DET_RETURN'
    base_model['analysis'].setdefault('trace_options', {}).setdefault('jones_uv', [[1.0, 0.0], [0.0, 0.0]])
    kept_ids = {el['id'] for el in kept_elems}
    if base_model['analysis'].get('stop_id') and base_model['analysis']['stop_id'] not in kept_ids:
        base_model['analysis'].pop('stop_id', None)
        for f_it in base_model['illumination'].get('fields', []):
            if f_it.get('pupil_aiming') == 'stop':
                f_it['pupil_aiming'] = 'manual'
    from .exchange_coatings import PROVENANCE_TRUNCATED_ID, _same_zmx_token, apply_upstream_provenance, import_face, summarize
    upstream_prov = {}
    for c in cfg_list:
        upstream_prov.update(models[int(c)].get('metadata', {}).get('upstream_coating_provenance') or {})
    upstream_prov.update(base_model.get('metadata', {}).get('upstream_coating_provenance') or {})
    transfers = []
    seen_transfer_ids = set()
    for sid, token in zmx_coat_map.items():
        if sid not in kept_ids:
            continue
        seen_transfer_ids.add(sid)
        applied = applied_coatings.get(sid, {})
        previous, row = import_face(sid, token, bool(applied))
        if applied and previous != applied.get('coating'):
            row.update(status='preserved', active=True, override_source=applied['source'], losses=[])
        elif sid in upstream_prov and _same_zmx_token(token, upstream_prov[sid].get('zmx_token')):
            row = apply_upstream_provenance(row, upstream_prov[sid])
        transfers.append(row)
    for sid, prov in upstream_prov.items():
        if isinstance(prov, dict) and (sid == PROVENANCE_TRUNCATED_ID or prov.get('provenance_corrupted')):
            transfers.append(copy.deepcopy(prov))
            seen_transfer_ids.add(sid)
        elif sid in kept_ids and sid not in seen_transfer_ids and prov.get('zmx_token') is None and sid not in applied_coatings:
            base_row = dict(surface_id=sid, zmx_token=None, status='preserved', active=False, losses=[])
            transfers.append(apply_upstream_provenance(base_row, prov))
    base_model['metadata']['coating_transfer'] = summarize(transfers, 'zmx_to_nonseq')
    if upstream_prov:
        base_model['metadata']['upstream_coating_provenance'] = {
            k: copy.deepcopy(v) for k, v in upstream_prov.items()
            if k in kept_ids or k == PROVENANCE_TRUNCATED_ID or (isinstance(v, dict) and v.get('provenance_corrupted'))
        }
    base_model.setdefault('metadata', {})['merge_diagnostics'] = diagnostics
    if refl_map:
        base_model['metadata']['surface_reflectances'] = refl_map

    merged = normalize(base_model)
    merged['metadata']['geometry_audit'] = _audit_normalized_model(merged)
    return merged
