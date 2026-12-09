"""Physical-model prescription transport. Reuses the native surface compiler.

Zemax sequential files describe a prescription/field/pupil, not OPE's exact
finite source sampling or nonsequential branch tree. Those distinctions are
recorded explicitly. This module contains coordinate/data adapters, no tracing.
"""
import copy
import math
import numpy as np
from .interchange import validate, text, to_ope, _from_sequential
from .optical_model import normalize, project_model, native_document, import_model
from .illumination import fields, spectral_samples
from .models import rotation_xyz
from .coated_interface import coating_spec
from .exchange_coatings import (
    PROVENANCE_TRUNCATED_ID,
    _same_zmx_token,
    apply_upstream_provenance,
    decode_coating_provenance,
    export_face,
    import_face,
    is_surface_unrepaired,
    spec_matches_projected_token,
    strip_provenance_notes,
    summarize,
)
from .execution import digest
from .scene import CATALOG
from .prescription_transfer import export_materials, import_materials, retain_native_settings, chief_offsets


def _face_coating(parameters, kind):
    spec = coating_spec(parameters)
    if spec is not None or kind != 'mirror':
        return spec
    reflectance = float(parameters.get('reflectance', 1.))
    phase = float(parameters.get('reflection_phase_rad', math.pi))
    if reflectance == 1. and abs(math.remainder(phase - math.pi, 2*math.pi)) < 1e-14:
        return None
    return dict(type='scalar', reflectance=reflectance, transmittance=0., reflection_phase_rad=phase)


def _collect_model_profiles_and_coatings(model):
    """Extract per-surface extended profiles and active OPE coatings from an OPE model."""
    geom_by_sid = {}
    coat_by_sid = {}
    for el in model.get('elements', []):
        if not el.get('enabled', True):
            continue
        et = el.get('type')
        ep = el.get('parameters') or {}
        if et == 'interface':
            geom_by_sid[el['id']] = ep.get('geometry') or {}
            action = ep.get('interaction') or {}
            c_spec = _face_coating(action, action.get('kind'))
            if c_spec is not None:
                coat_by_sid[el['id']] = c_spec
        elif et == 'mirror':
            coat_by_sid[el['id']] = _face_coating(ep, et)
        elif et in ('lens', 'plate'):
            prof = ep.get('profile')
            if prof in ('cylinder_u', 'cylinder_v'):
                geom_by_sid[f"{el['id']}_front"] = dict(profile=prof)
                geom_by_sid[f"{el['id']}_back"] = dict(profile=prof)
            cf = ep.get('coating_front', coating_spec(ep))
            cb = ep.get('coating_back', coating_spec(ep))
            if cf is not None:
                coat_by_sid[f"{el['id']}_front"] = cf
            if cb is not None:
                coat_by_sid[f"{el['id']}_back"] = cb
    return geom_by_sid, coat_by_sid


def _export_exchange_extensions_and_coatings(ex, model):
    """Attach extended surface descriptors, canonical COAT tokens, and coating provenance to an exchange doc."""
    geom_by_sid, coat_by_sid = _collect_model_profiles_and_coatings(model)
    meta = model.get('metadata', {})
    meta_coatings = meta.get('surface_coatings') or {}
    upstream_prov = meta.get('upstream_coating_provenance') or {}
    applied = {r['surface_id'] for r in meta.get('coating_transfer', {}).get('surfaces', []) if r.get('active')}
    transfers = []
    kept_upstream = {}
    r0 = ex['rows'][0]
    obj_id = r0['id']
    obj_orig_tok = meta_coatings.get(obj_id)
    obj_tok, obj_transfer = export_face(obj_id, None, obj_orig_tok)
    obj_prov = upstream_prov.get(obj_id)
    if obj_prov is not None and is_surface_unrepaired(
        None,
        zmx_token=obj_prov.get('zmx_token'),
        active=False,
        upstream_export_loss=True,
        original_token=obj_orig_tok,
    ):
        if obj_transfer is None:
            obj_transfer = dict(surface_id=obj_id, zmx_token=obj_tok, status='preserved', losses=[])
        obj_transfer = apply_upstream_provenance(obj_transfer, obj_prov)
        kept_upstream[obj_id] = copy.deepcopy(obj_prov)
    r0.pop('coating', None)
    if obj_tok:
        r0['coating'] = obj_tok
    if obj_transfer:
        transfers.append(obj_transfer)
    for row in ex['rows'][1:]:
        sid = row['id']
        gp = geom_by_sid.get(sid) or {}
        prof = gp.get('profile')
        if prof == 'zernike' and 'ope_surface_extension' not in row:
            row['ope_surface_extension'] = dict(
                profile='zernike',
                zernike_indexing=str(gp.get('zernike_indexing', 'fringe')),
                zernike_radius_mm=float(gp.get('zernike_radius_mm', 1.0)),
                zernike_coeff_mm=[float(v) for v in (gp.get('zernike_coeff_mm') or ())],
            )
            if row['role'] == 'reference':
                row['role'] = 'refract'
        elif prof in ('cylinder_u', 'cylinder_v') and abs(float(row['radius_mm'])) > 1e-12 and 'ope_surface_extension' not in row:
            row['ope_surface_extension'] = dict(profile=str(prof))
        current = coat_by_sid.get(sid)
        original_token = meta_coatings.get(sid) if current is not None or sid not in applied else None
        token, transfer = export_face(sid, current, original_token)
        prov = upstream_prov.get(sid)
        if prov is not None and is_surface_unrepaired(
            current,
            zmx_token=prov.get('zmx_token'),
            active=(sid in applied),
            upstream_export_loss=True,
            original_token=original_token,
        ):
            if transfer is None:
                transfer = dict(surface_id=sid, zmx_token=token, status='preserved', losses=[])
            transfer = apply_upstream_provenance(transfer, prov)
            kept_upstream[sid] = copy.deepcopy(prov)
        row.pop('coating', None)
        if token:
            row['coating'] = token
        if transfer:
            transfers.append(transfer)
    for sid, rec in upstream_prov.items():
        if isinstance(rec, dict) and (sid == PROVENANCE_TRUNCATED_ID or rec.get('provenance_corrupted')) and sid not in kept_upstream:
            transfers.append(copy.deepcopy(rec))
            kept_upstream[sid] = copy.deepcopy(rec)
    ex['metadata']['coating_transfer'] = summarize(transfers, 'ope_to_zmx')
    if kept_upstream:
        ex['metadata']['upstream_coating_provenance'] = kept_upstream
    user_notes = strip_provenance_notes(meta.get('native_notes') or [])
    if user_notes:
        ex['metadata']['native_notes'] = user_notes


def _eval_imported_row_coating(sid, raw_coat, prov, *, supported, apply_zmx_coatings, unsupported_kind_label):
    """Evaluate a single exchange row's coating (dict or ZMX token) during model import."""
    if isinstance(raw_coat, dict):
        from .anisotropic_grin import validate_coating_spec
        spec = validate_coating_spec(raw_coat, f'rows[{sid}].coating')
        tok, exp_row = export_face(sid, spec)
        is_active = bool(apply_zmx_coatings and supported)
        transfer = dict(
            surface_id=sid, zmx_token=tok,
            status='preserved' if is_active else 'unresolved', active=is_active,
            losses=[] if is_active else [dict(property='active_coating', source=tok or 'coating_spec', destination=None)],
        )
        for loss_it in ((exp_row or {}).get('losses') or []):
            if isinstance(loss_it, dict) and loss_it.get('property') == 'coating_name_conflict':
                transfer['losses'].append(copy.deepcopy(loss_it))
                if transfer['status'] == 'preserved':
                    transfer['status'] = 'unresolved'
        if apply_zmx_coatings and not supported:
            transfer.update(status='unresolved', note=f'No coating operator on {unsupported_kind_label}')
        matched_prov = prov is not None and spec_matches_projected_token(spec, prov.get('zmx_token'))
    else:
        tok = str(raw_coat)
        spec, transfer = import_face(sid, tok, apply_zmx_coatings and supported)
        if apply_zmx_coatings and not supported and spec is not None:
            transfer.update(status='unresolved', note=f'No coating operator on {unsupported_kind_label}')
        matched_prov = prov is not None and _same_zmx_token(tok, prov.get('zmx_token'))
    if matched_prov:
        transfer = apply_upstream_provenance(transfer, prov)
    return spec, tok, transfer, matched_prov


def _import_exchange_coatings_and_extensions(model, ex, *, apply_zmx_coatings):
    """Apply ZMX/exchange coatings, upstream loss provenance, and extended surface descriptors to a model."""
    row_by_id = {r['id']: r for r in ex['rows'][1:]}
    ex_meta = ex.get('metadata') or {}
    upstream_prov = ex_meta.get('upstream_coating_provenance') or {}
    if not upstream_prov and ex_meta.get('native_notes'):
        upstream_prov = decode_coating_provenance(ex_meta.get('native_notes'))
    active_upstream_prov = {}
    coatings_map = {}
    transfers = []

    r0 = ex['rows'][0]
    prov0 = upstream_prov.get(r0['id'])
    if r0.get('coating'):
        _, tok0, tr0, matched0 = _eval_imported_row_coating(
            r0['id'], r0['coating'], prov0,
            supported=False, apply_zmx_coatings=apply_zmx_coatings, unsupported_kind_label='object',
        )
        if tok0:
            coatings_map[r0['id']] = tok0
        if matched0:
            active_upstream_prov[r0['id']] = copy.deepcopy(prov0)
        transfers.append(tr0)
    elif prov0 is not None and prov0.get('zmx_token') is None:
        base0 = dict(surface_id=r0['id'], zmx_token=None, status='preserved', active=False, losses=[])
        transfers.append(apply_upstream_provenance(base0, prov0))
        active_upstream_prov[r0['id']] = copy.deepcopy(prov0)

    for elem in model.get('elements', []):
        r = row_by_id.get(elem['id'])
        if not r:
            continue
        prov = upstream_prov.get(elem['id'])
        if r.get('coating'):
            action = elem['parameters'].get('interaction', {})
            supported = elem['type'] == 'interface' and action.get('kind') in ('mirror', 'refract', 'reference', 'plane', 'stop') and not r.get('virtual_propagation')
            spec, tok, transfer, matched_prov = _eval_imported_row_coating(
                elem['id'], r['coating'], prov,
                supported=supported, apply_zmx_coatings=apply_zmx_coatings,
                unsupported_kind_label=action.get('kind', elem['type']),
            )
            if tok:
                coatings_map[elem['id']] = tok
            if matched_prov:
                active_upstream_prov[elem['id']] = copy.deepcopy(prov)
            transfers.append(transfer)
            if transfer['active']:
                interaction = elem['parameters']['interaction']
                interaction['coating'] = spec
                if interaction['kind'] in ('reference', 'plane', 'stop'):
                    interaction['kind'] = 'refract'
        elif prov is not None and prov.get('zmx_token') is None:
            base = dict(surface_id=elem['id'], zmx_token=None, status='preserved', active=False, losses=[])
            transfers.append(apply_upstream_provenance(base, prov))
            active_upstream_prov[elem['id']] = copy.deepcopy(prov)

        ext = r.get('ope_surface_extension')
        if isinstance(ext, dict) and elem.get('type') == 'interface':
            g_p = elem['parameters']['geometry']
            i_p = elem['parameters']['interaction']
            if 'profile' in ext:
                g_p['profile'] = ext['profile']
            if ext.get('profile') == 'zernike':
                g_p['zernike_indexing'] = ext.get('zernike_indexing', 'fringe')
                g_p['zernike_radius_mm'] = float(ext.get('zernike_radius_mm', 1.0))
                g_p['zernike_coeff_mm'] = [float(v) for v in ext.get('zernike_coeff_mm', ())]
            if ext.get('kind') == 'grating':
                i_p['kind'] = 'grating'
                i_p['grooves_mm'] = float(ext.get('grooves_mm', 600.0))
                i_p['order'] = int(ext.get('order', 1))
                i_p['groove_angle_deg'] = float(ext.get('groove_angle_deg', 180.0))
                i_p['grating_mode'] = str(ext.get('grating_mode', 'reflection'))

    for sid, rec in upstream_prov.items():
        if isinstance(rec, dict) and (sid == PROVENANCE_TRUNCATED_ID or rec.get('provenance_corrupted')) and sid not in active_upstream_prov:
            transfers.append(copy.deepcopy(rec))
            active_upstream_prov[sid] = copy.deepcopy(rec)

    model['metadata']['coating_transfer'] = summarize(transfers, 'zmx_to_ope')
    if active_upstream_prov:
        model['metadata']['upstream_coating_provenance'] = active_upstream_prov
    user_notes = strip_provenance_notes(ex_meta.get('native_notes') or [])
    if user_notes:
        model['metadata']['native_notes'] = user_notes
    if coatings_map:
        model['metadata']['surface_coatings'] = coatings_map


def _selected_waves(values, selected):
    if selected is None:return values
    matches=[(w,p) for w,p in values if abs(w-selected)<1e-8]
    if not matches:raise ValueError('Select a declared wavelength sample with --wavelength-nm; no inferred dispersion')
    return matches


def from_model(raw, *, wavelength_nm=None, stop_id=None, allow_extended=False):
    model=normalize(project_model(raw))
    if model['mode']!='sequential':
        raise ValueError('Zemax sequential export requires mode=sequential and an explicit single path; nonsequential branches are not converted to one lens')
    stop=stop_id or model['analysis'].get('stop_id')
    if not stop:raise ValueError('Set analysis.stop_id or pass --stop-id with an interior surface ID from geometry')
    source=model['illumination'];fs=fields(source)
    if 'extended' in source:
        raise ValueError('Sequential ZMX cannot preserve illumination.extended. Keep the original and explicitly choose a conventional source on a copy for geometry exchange.')
    if source.get('wavelengths_nm'):
        declared=source['wavelengths_nm']
        samples=list(zip(declared, source.get('wavelength_weights',[1.]*len(declared)),strict=True))
    else:
        samples=spectral_samples(source)
    waves=_selected_waves(samples,wavelength_nm)
    documents=[]
    for wave,_ in waves:
        sampled=copy.deepcopy(model);sampled['illumination']['lambda_nm']=wave
        doc=native_document(sampled)
        doc.pop('exchange',None)  # Current physical fields win over historic source metadata.
        doc['analysis']['stop_id']=stop
        documents.append(doc)
    doc=documents[0];surfaces=doc['system']['surfaces']
    finite=source['kind']=='point'
    base=np.asarray(source['position'],float)
    r_s1=rotation_xyz(surfaces[0]['rotation_deg'])
    p_s1=np.asarray(surfaces[0]['origin_mm'],float)
    field_rows=[]
    if finite:
        origins=[base+f['offset_mm'] for f in fs]
        is_3d=any(any(abs(v)>1e-12 for v in s['rotation_deg']) or abs(s['origin_mm'][0])>1e-12 or abs(s['origin_mm'][1])>1e-12 or s['kind'] in ('mirror','grating') for s in surfaces)
        object_z=float(origins[0][2])
        if not is_3d and any(abs(p[2]-object_z)>1e-12 for p in origins):
            raise ValueError('Finite-object export requires all fields in one object plane')
        doc['fields']=[dict(id=f['id'],origin_mm=p.tolist(),weight=f['weight']) for f,p in zip(fs,origins)]
        field_rows=[dict(x=text(p[0]),y=text(p[1]),weight=text(f['weight'])) for f,p in zip(fs,origins)]
        field_type='ObjectHeight'
        if float(np.dot(p_s1-origins[0],r_s1[:,2]))<=0:
            raise ValueError('Finite object must be before the first prescription vertex along optical axis')
    else:
        if source['divergence_x_mrad'] or source['divergence_y_mrad']:
            raise ValueError('Angle-field export requires collimated source fields; finite divergence is not a Zemax field angle')
        object_z=0.
        doc['fields']=[dict(id='object',origin_mm=[0.,0.,0.])]
        rotation=rotation_xyz(source['rotation'])
        world_dirs=[rotation@rotation_xyz([*f['tilt_deg'],f.get('roll_deg',0.)])[:,2] for f in fs]
        # Fold source tilt into Zemax Angle fields in world +Z frame whenever forward (preserves coaxial test compatibility),
        # and only keep an explicit non-identity OBJECT rotation when a beam is aimed >= ~84 deg sideways from +Z.
        base_rot=rotation if any(float(d[2])<=0.1 for d in world_dirs) else np.eye(3)
        if np.max(abs(base_rot-np.eye(3)))>1e-12:
            doc['source']={'rotation':list(source['rotation'])}
        for f,direction in zip(fs,world_dirs):
            local_dir=base_rot.T@direction
            if local_dir[2]<=0:raise ValueError('Angle fields must propagate toward +z of the object frame')
            field_rows.append(dict(x=text(math.degrees(math.atan2(local_dir[0],local_dir[2]))),
                                   y=text(math.degrees(math.atan2(local_dir[1],local_dir[2]))),weight=text(f['weight'])))
        field_type='Angle'
    doc['analysis']['object_z_mm']=object_z
    ex=_from_sequential(doc, allow_extended=allow_extended)  # Checks IDs, centered geometry, supported actions and media.
    if not finite and ex['rows'][0].get('rotation_deg') is not None:
        ex['rows'][0]['rotation_deg']=[float(v) for v in (source['rotation'] if np.max(abs(base_rot-np.eye(3)))>1e-12 else [0.,0.,0.])]
    original=model['metadata'].get('exchange',{}).get('template')
    if original:
        config=original['configuration']
        # Retain declared native pupil/aiming policy, never stale geometry or fields.
        for key in ('aperture_type','aperture_value','field_normalization','ray_aiming','robust_ray_aiming'):
            if key in config:ex['configuration'][key]=copy.deepcopy(config[key])
    ex['configuration'].update(field_type=field_type,fields=field_rows)
    if not finite:ex['rows'][0]['thickness_mm']=None
    ex['wavelengths_nm']=[text(w) for w,_ in waves]
    ex['rows'][0]['indices_after']=[text(d['system']['input_index']) for d in documents]
    for i,row in enumerate(ex['rows'][1:]):
        row['indices_after']=[text(d['system']['surfaces'][i]['n_after']) for d in documents]
    offset=object_z if finite else surfaces[0]['origin_mm'][2]
    ex['source']=dict(kind='OPE physical model',model_id=model['id'],input_schema=raw.get('schema'),
                      input_sha256=digest(raw))
    if original and original.get('source'):ex['source']['upstream']=copy.deepcopy(original['source'])
    export_materials(model, ex)
    if original:
        retain_native_settings(ex, validate(original), waves)
    _export_exchange_extensions_and_coatings(ex, model)
    primary=next((i for i,(w,_) in enumerate(waves,1) if abs(w-source['lambda_nm'])<1e-8),None)
    if primary is not None:ex['metadata']['native_primary_wavelength_index']=primary
    ex['metadata'].update(ope_global_z_offset_mm=offset,
        ope_surface_kinds={s['id']:s['kind'] for s in surfaces},
        ope_field_ids=[f['id'] for f in fs],ope_field_names=[f.get('name',f['id']) for f in fs],
        wavelength_weights=[weight for _,weight in waves],
        ope_illumination_snapshot=copy.deepcopy(source),
        transfer_scope='Centered sequential prescription, field directions/heights and STOP. Native aiming resamples rays; source shape, launch cone, Fresnel branch power and detector pixels are not native prescription equivalences.',
        coordinate_convention='Zemax origin is finite object plane or first vertex at infinity; add ope_global_z_offset_mm to return to OPE global Z.')
    return validate(ex)


def _sanitize_model_row_ids(ex):
    import re
    rows = ex['rows']
    if all(re.fullmatch(r'[A-Za-z0-9_-]{1,64}', str(r['id'])) for r in rows):
        return ex, {}
    ex = copy.deepcopy(ex)
    used = set()
    id_map = {}
    display_names = {}
    for idx, r in enumerate(ex['rows']):
        old_id = str(r['id'])
        if re.fullmatch(r'[A-Za-z0-9_-]{1,64}', old_id) and old_id not in used:
            new_id = old_id
        else:
            cleaned = re.sub(r'[^A-Za-z0-9_-]+', '_', old_id).strip('_')[:52]
            base = cleaned or f"S{r.get('native_surface', idx)}"
            new_id = base
            k = 2
            while new_id in used:
                new_id = f"{base}_{k}"
                k += 1
        used.add(new_id)
        id_map[old_id] = new_id
        display_names[new_id] = old_id
        r['id'] = new_id
    stop_old = ex['configuration'].get('stop_id')
    if stop_old in id_map:
        ex['configuration']['stop_id'] = id_map[stop_old]
    prov_old = ex.get('metadata', {}).get('upstream_coating_provenance')
    if isinstance(prov_old, dict) and prov_old:
        remapped = {}
        for old_sid, rec in prov_old.items():
            new_sid = id_map.get(old_sid, old_sid)
            rec_copy = copy.deepcopy(rec)
            rec_copy['surface_id'] = new_sid
            remapped[new_sid] = rec_copy
        ex['metadata']['upstream_coating_provenance'] = remapped
    return ex, display_names


def to_model(raw, *, wavelength_nm=None, launch_z_mm=None,
             cone_half_angle_rad=None, beam_diameter_mm=None, all_wavelengths=False, polychromatic=False, apply_zmx_coatings=True):
    """Import one wavelength, one dispersive model, or a project of snapshots."""
    ex, display_names = _sanitize_model_row_ids(validate(raw))
    weights=ex['metadata'].get('native_wavelength_weights',ex['metadata'].get('wavelength_weights',[1.]*len(ex['wavelengths_nm'])))
    if polychromatic and len(weights)!=len(ex['wavelengths_nm']):
        raise ValueError('A combined spectrum requires one weight per wavelength')
    values=[(float(w),float(weights[i]) if polychromatic else 1.) for i,w in enumerate(ex['wavelengths_nm'])]
    if wavelength_nm is not None and (all_wavelengths or polychromatic):
        raise ValueError('Select --wavelength-nm or --all-wavelengths, not both')
    if all_wavelengths and len(values)>1:
        models=[to_model(ex,wavelength_nm=w,launch_z_mm=launch_z_mm,cone_half_angle_rad=cone_half_angle_rad,beam_diameter_mm=beam_diameter_mm,all_wavelengths=False,apply_zmx_coatings=apply_zmx_coatings) for w,_ in values]
        for idx_m,m in enumerate(models):
            w=values[idx_m][0]
            m['id']=f"{m['id']}_w{idx_m+1}"
            m['name']=f"{m['name']} · {w:g} nm"
        return dict(schema='ope-optical-project-v1',name=ex.get('name','Zemax import'),active_model_id=models[0]['id'],models=models)
    if wavelength_nm is None and len(values)>1 and not polychromatic:
        raise ValueError('Multiwavelength import requires --wavelength-nm or --all-wavelengths with --format model or project')
    wave=values[int(ex['metadata'].get('native_primary_wavelength_index',1))-1][0] if polychromatic else _selected_waves(values,wavelength_nm)[0][0]
    wavelengths=[w for w,_ in values] if polychromatic else [wave]
    finite=ex['rows'][0]['thickness_mm'] is not None
    if finite:
        if cone_half_angle_rad is None or not math.isfinite(cone_half_angle_rad) or not 0<cone_half_angle_rad<math.pi/2:
            raise ValueError('Finite-object import requires --cone-half-angle-rad in (0, pi/2) for OPE launch sampling')
    else:
        if ex['configuration']['field_type']!='Angle':raise ValueError('Infinite-object import requires Angle fields')
        if launch_z_mm is None or not math.isfinite(launch_z_mm) or launch_z_mm>=0:
            raise ValueError('Infinite-object import requires --launch-z-mm < 0 before the first vertex; check curved-surface clearance')
        if beam_diameter_mm is None or not math.isfinite(beam_diameter_mm) or beam_diameter_mm<=0:
            raise ValueError('Infinite-object import requires positive --beam-diameter-mm for finite OPE illumination')
    legacy=to_ope(ex,wave,launch_z_mm)
    has_3d=any(r.get('position_mm') is not None for r in ex['rows'][1:])
    offset=0. if has_3d else float(ex.get('metadata',{}).get('ope_global_z_offset_mm',0.))
    original_kinds=ex.get('metadata',{}).get('ope_surface_kinds',{})
    for face in legacy['system']['surfaces']:
        face['origin_mm'][2]+=offset
        if face['kind']=='reference' and original_kinds.get(face['id']) in ('stop','plane'):
            face['kind']=original_kinds[face['id']]
    s1=legacy['system']['surfaces'][0]
    r0_rot=list(ex['rows'][0].get('rotation_deg',s1['rotation_deg'])) if has_3d else [0.,0.,0.]
    s1_pos=np.asarray(s1['origin_mm'],float)
    r0=rotation_xyz(r0_rot)
    if finite:
        src_pos = list(ex['rows'][0].get('position_mm') or [0., 0., offset])
    else:
        src_pos = (s1_pos + r0[:, 2] * float(launch_z_mm)).tolist()
    source=copy.deepcopy(CATALOG['source_defaults'])
    source.update(lambda_nm=wave,span_pm=0,wavelength_count=1,wavelengths_nm=wavelengths,wavelength_weights=[v for _,v in values] if polychromatic else [1.],
                  position=src_pos,rotation=r0_rot,
                  divergence_x_mrad=0.,divergence_y_mrad=0.,fields=[],
                  kind='point' if finite else 'finite',field_type='object_height' if finite else 'angle')
    if finite:source.update(sampling='hexapolar',rings=6,cone_half_angle_rad=cone_half_angle_rad)
    else:source.update(sampling='grid',shape='circle',width_mm=beam_diameter_mm,height_mm=beam_diameter_mm,samples_x=17,samples_y=17)
    ids=ex.get('metadata',{}).get('ope_field_ids',[]);names=ex.get('metadata',{}).get('ope_field_names',[])
    aim_policy='point object'
    aim_cache={}
    for i,f in enumerate(ex['configuration']['fields']):
        if float(f['weight'])<=0:raise ValueError('OPE active fields require positive weight; remove disabled Zemax fields explicitly')
        x,y=float(f['x']),float(f['y'])
        if finite:shift=[x,y,0.];tilt=[0.,0.]
        else:
            direction=np.array([math.tan(math.radians(x)),math.tan(math.radians(y)),1.]);direction/=np.linalg.norm(direction)
            tilt=[math.degrees(-math.asin(direction[1])),math.degrees(math.atan2(direction[0],direction[2]))]
            offsets,aim_policy=chief_offsets(ex,i,wavelengths,launch_z_mm,r0,direction,np.asarray(src_pos),aim_cache)
            shift=offsets[wavelengths.index(wave)].tolist()
        source['fields'].append(dict(id=ids[i] if len(ids)==len(ex['configuration']['fields']) else 'field_'+str(i),
            name=names[i] if len(names)==len(ex['configuration']['fields']) else (f'物高 ({x:g}, {y:g}) mm' if finite else f'方向角 ({x:g}, {y:g}) deg'),
            offset_mm=shift,tilt_deg=tilt,weight=float(f['weight'])))
        if not finite:
            if aim_policy == 'declared OPE launch center':
                original = ex['metadata']['ope_illumination_snapshot']['fields'][i]
                source['fields'][-1]['pupil_aiming'] = original.get('pupil_aiming', 'manual')
            else:
                source['fields'][-1]['pupil_aiming'] = 'stop'
            deltas=[dict(wavelength_nm=w,offset_mm=(v-shift).tolist()) for w,v in zip(wavelengths,offsets) if np.max(abs(v-shift))>1e-12]
            if deltas:source['fields'][-1]['wavelength_offsets']=deltas
    legacy['source']=source
    legacy['analysis']['wavelengths_nm']=wavelengths
    legacy['analysis'].update(object_z_mm=source['position'][2],detector_id=legacy['system']['surfaces'][-1]['id'])
    if finite:legacy['analysis']['object_cone_rad']=cone_half_angle_rad
    model=import_model(legacy)
    if display_names:
        for elem in model.get('elements', []):
            if elem['id'] in display_names:
                elem['name'] = display_names[elem['id']]
    import_materials(model,ex,wave)
    _import_exchange_coatings_and_extensions(model, ex, apply_zmx_coatings=apply_zmx_coatings)
    model['metadata']['import_scope']={'wavelengths_nm':wavelengths,'launch_center':aim_policy,'sampling':source['sampling']}
    if ex['metadata'].get('aperture_healing'):model['metadata']['aperture_healing']=copy.deepcopy(ex['metadata']['aperture_healing'])
    if ex['metadata'].get('ignored_surfaces'):model['metadata']['ignored_zemax_rows']=copy.deepcopy(ex['metadata']['ignored_surfaces'])
    if ex['metadata'].get('coordinate_breaks'):model['metadata']['coordinate_breaks']=copy.deepcopy(ex['metadata']['coordinate_breaks'])
    return normalize(model)
