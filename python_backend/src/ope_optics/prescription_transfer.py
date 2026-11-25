"""Transfer measured material spectra, native layout metadata and pupil launch frames."""
import copy

import numpy as np

from .dispersion import sampled_law
from .models import rotation_xyz
from .optical_model import _intern_medium


def export_materials(model, exchange):
    media_by_face = {}
    for elem in model['elements']:
        params = elem['parameters']
        if elem['type'] == 'interface':
            media_by_face[elem['id']] = params['interaction']['medium_after']
        elif elem['type'] in ('lens','plate'):
            media_by_face[elem['id']+'_front'] = params['medium_id']
    for row in exchange['rows'][1:]:
        medium = model['media'].get(media_by_face.get(row['id']), {})
        if 'zemax_material' in medium and row['role'] not in ('mirror','image'):
            row['material'] = copy.deepcopy(medium['zemax_material'])


def retain_native_settings(exchange, original, waves):
    meta, old = exchange['metadata'], original.get('metadata', {})
    for key in (
        'afocal_image_space',
        'native_reference_opd',
        'adjust_index_to_environment',
        'native_temperature_c',
        'native_pressure',
        'native_glass_catalogs',
        'native_merit_function',
    ):
        if key in old:
            meta[key] = copy.deepcopy(old[key])
    original_waves = list(map(float, original['wavelengths_nm']))
    prior_primary = original_waves[int(old.get('native_primary_wavelength_index', 1))-1]
    meta['native_primary_wavelength_index'] = next((i for i,(w,_) in enumerate(waves,1) if abs(w-prior_primary)<1e-8),1)
    rows, prior = exchange['rows'], original['rows']
    active_ids = {r['id'] for r in rows[1:]}
    anchors = []
    for ignored in old.get('ignored_surfaces', []):
        if 'native_surface' not in ignored:
            raise ValueError('Reimport the source ZMX to locate the ignored row '+str(ignored.get('id', '')))
        successor = next((r['id'] for r in prior if r.get('native_surface',-1)>ignored['native_surface'] and r['id'] in active_ids), rows[-1]['id'])
        anchors.append(dict(ignored,before_id=successor))
    if anchors:
        meta['ignored_row_anchors'] = anchors
    reference = next((r['id'] for r in prior if 'native_surface' in r and r['native_surface']==old.get('global_reference_surface')),None)
    if reference in active_ids:
        meta['global_reference_id'] = reference
    # Recover row identities and local coordinate breaks only if the physical placement still matches.
    # Editing a pose, adding a face or changing the object conjugate uses the general placement writer.
    if (len(rows)!=len(prior) or [r['id'] for r in rows[1:]]!=[r['id'] for r in prior[1:]]
            or (rows[0]['thickness_mm'] is None)!=(prior[0]['thickness_mm'] is None)):
        return
    rows[0]['id'] = prior[0]['id']
    for r, ref in zip(rows, prior):
        if 'native_surface' in ref and 'native_surface' not in r:
            r['native_surface'] = ref['native_surface']
        if r['aperture']==ref['aperture'] or (r['aperture']['shape']==ref['aperture']['shape'] and
                all(abs(float(r['aperture'][k])-float(ref['aperture'][k]))<1e-10 for k in ('width_mm','height_mm','inner_mm'))):
            r['semi_diameter_mm'] = ref['semi_diameter_mm']
            if 'native_aperture_type' in ref:
                r['native_aperture_type'] = ref['native_aperture_type']
    if any(any(abs(v)>1e-12 for v in ref.get('native_aperture_decenter_mm',[])) for ref in prior):
        return
    if ('global_reference_surface' not in old or any('native_thickness_mm' not in r or 'native_surface' not in r for r in prior)
            or any('order' not in r for r in old.get('coordinate_breaks', []))):
        return
    for r, ref in zip(rows[1:], prior[1:]):
        if 'position_mm' not in ref or 'position_mm' not in r or not np.allclose(r['position_mm'], ref['position_mm'], rtol=0,atol=1e-10):
            return
        if not np.allclose(rotation_xyz(r['rotation_deg']), rotation_xyz(ref['rotation_deg']), rtol=0,atol=1e-12):
            return
    object_frame = rotation_xyz(rows[0].get('rotation_deg', [0,0,0]))
    prior_frame = rotation_xyz(prior[0].get('rotation_deg', [0,0,0]))
    if not np.allclose(object_frame, prior_frame, rtol=0, atol=1e-12):
        return
    if rows[0]['thickness_mm'] is not None and abs(float(rows[0]['thickness_mm'])-float(prior[0]['thickness_mm']))>1e-10:
        return
    for r, ref in zip(rows, prior):
        r.update(native_surface=ref['native_surface'],native_thickness_mm=ref['native_thickness_mm'])
    meta['global_reference_surface'] = old['global_reference_surface']
    for key in ('coordinate_breaks', 'ignored_surfaces'):
        meta[key] = copy.deepcopy(old.get(key, []))
    meta['use_native_layout'] = True


def import_materials(model, exchange, nominal):
    """Intern physical regions by their full spectrum and native glass identity."""
    waves = list(map(float, exchange['wavelengths_nm']))
    wave_index = waves.index(nominal)
    media = {'ambient': model['media']['ambient']}
    if len(set(map(float,exchange['rows'][0]['indices_after'])))>1:
        raise ValueError('The environment requires a constant refractive index across wavelengths')
    active = 'ambient'
    for elem,row in zip(model['elements'],exchange['rows'][1:]):
        action = elem['parameters']['interaction']
        action['medium_before'] = active
        if row['role'] == 'refract':
            indices = list(map(float, row['indices_after']))
            law = row.get('material', {})
            definition = {'model':'constant','index':indices[wave_index]}
            if len(set(indices))>1:
                definition.update(sampled_law([dict(wavelength_nm=w,index=n) for w,n in sorted(zip(waves,indices))]))
            if law.get('model') in ('catalog','model_glass'):
                definition['zemax_material'] = copy.deepcopy(law)
            active = _intern_medium(media, definition)
            if law.get('model')=='catalog':
                media[active]['name'] = law['name']
            elif law.get('model')=='model_glass':
                media[active]['name'] = f"Nd {law['nd']:g} / Vd {law['vd']:g}"
        action['medium_after'] = active
    model['media'] = media


def _aim_at_stop(exchange, wave, launch_z, frame, direction, _aim_cache=None):
    """Solve the two entrance-plane coordinates that hit the declared STOP center."""
    from .interchange import to_ope
    from .io import system_from_dict
    from .pupil_aiming import aim_at_stop
    cache_key = (float(wave), float(launch_z))
    cached = _aim_cache.get(cache_key) if _aim_cache is not None else None
    if cached is None:
        doc = to_ope(exchange, wave, launch_z)
        system = system_from_dict(doc)
        virtual = doc.get('virtual_surfaces', ())
        if _aim_cache is not None:
            _aim_cache[cache_key] = (system, virtual)
    else:
        system, virtual = cached
    plane = np.asarray(system.surfaces[0].origin_mm) + frame[:, 2] * launch_z
    stop_id = exchange['configuration']['stop_id']
    return aim_at_stop(system, stop_id, frame, direction, plane, virtual)


def chief_offsets(exchange, field_index, waves, launch_z, frame, direction, source_position, _aim_cache=None):
    meta = exchange['metadata']
    launches = [p for p in meta.get('native_chief_launch',[]) if p['field']==field_index]
    if not launches:
        original=meta.get('ope_illumination_snapshot',{})
        orig_fields=original.get('fields',[])
        if field_index<len(orig_fields) and 'position' in original:
            field=orig_fields[field_index]
            center=np.asarray(original['position'])+field.get('offset_mm',[0,0,0])
            shifts={p['wavelength_nm']:p['offset_mm'] for p in field.get('wavelength_offsets',[])}
            relative=[(center+shifts.get(w,0.)-source_position)@frame for w in waves]
            return [frame@(p-direction*(p[2]/direction[2])) for p in relative], 'declared OPE launch center'
        distance = meta.get('native_entrance_pupil_position_from_surface1_mm')
        if distance is None:
            return [_aim_at_stop(exchange,w,launch_z,frame,direction,_aim_cache) for w in waves], 'real ray to stop center'
        shift = direction * ((launch_z-float(distance))/direction[2])
        return [frame @ np.array([shift[0], shift[1], 0.]) for _ in waves], 'paraxial entrance pupil'
    offsets = []
    for wave in waves:
        center = next((p for p in launches if abs(float(p['wavelength_nm'])-wave)<1e-8),None)
        if center is None:
            raise ValueError(f'Missing native entrance-pupil center for field {field_index} at {wave:g} nm')
        k = np.asarray(center['direction'])
        p = np.asarray(center['position_mm'])
        if k[2]<=0 or not np.all(np.isfinite([p,k])):
            raise ValueError('Invalid native entrance-pupil center ray')
        xy = p+k*((launch_z-p[2])/k[2])
        offsets.append(frame @ np.array([xy[0],xy[1],0.]))
    return offsets, 'native normalized pupil center'
