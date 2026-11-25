"""Chief-ray launch positions for angular fields on a physical entrance plane."""
from dataclasses import replace

import numpy as np

from .analysis import wavelength_system
from .illumination import spectral_samples
from .models import Rays, rotation_xyz
from .native_compile import compile_model
from .sequential_trace import trace_sequential_system


def aim_at_stop(system, stop_id, frame, direction, plane, virtual=()):
    stop_index = next((i for i,s in enumerate(system.surfaces) if s.id == stop_id), None)
    if stop_index is None:
        raise ValueError(f'Angular field needs a reachable STOP: {stop_id}')
    prefix = replace(system, surfaces=system.surfaces[:stop_index + 1])
    stop = prefix.surfaces[-1]
    stop_frame = rotation_xyz(stop.rotation_deg)
    transverse = frame[:, :2]
    virtual = set(virtual).intersection(s.id for s in prefix.surfaces)
    stop_local = (np.asarray(stop.origin_mm) - plane) @ frame
    seed = stop_local[:2] - direction[:2] * (stop_local[2] / direction[2])

    def residual(xy):
        ray = Rays([plane + transverse @ xy], [frame @ direction])
        result = trace_sequential_system(prefix, ray, virtual_ids=virtual, check_apertures=False, strict=True)
        return ((result.history[-1]['position_mm'][0] - stop.origin_mm) @ stop_frame)[:2]

    if np.linalg.norm(residual(seed)) <= 1e-9:
        return transverse @ seed
    from scipy.optimize import root
    solution = root(residual, seed)
    if not np.all(np.isfinite(solution.x)) or np.linalg.norm(residual(solution.x)) > 1e-8:
        raise ValueError(f'Cannot aim chief ray at STOP {stop_id} at {system.wavelength_nm:g} nm')
    return transverse @ solution.x


def _native_launch(template, wave, frame, direction, plane, prefix, virtual):
    """Use native pupil samples only for the same wavelength, direction and upstream optics."""
    from .interchange import to_ope
    from .io import system_from_dict
    meta = template.get('metadata', {})
    native_frame = rotation_xyz(template['rows'][0].get('rotation_deg', [0., 0., 0.]))
    native_k = native_frame.T @ frame @ direction
    ray = next((r for r in meta.get('native_chief_launch', ())
                if abs(r['wavelength_nm'] - wave) < 1e-8 and np.allclose(r['direction'], native_k, atol=1e-10, rtol=0)), None)
    if template['configuration'].get('stop_id') != prefix.surfaces[-1].id:
        return None
    if ray is not None:
        point_local = ray['position_mm']
    elif 'native_entrance_pupil_position_from_surface1_mm' in meta and not meta.get('native_chief_launch'):
        angles = np.degrees(np.arctan2(native_k[:2], native_k[2]))
        if not any(np.allclose([float(f['x']),float(f['y'])],angles,atol=1e-10,rtol=0)
                   for f in template['configuration']['fields']):
            return None
        if not any(abs(wave-float(w))<1e-8 for w in template['wavelengths_nm']):
            return None
        point_local = [0.,0.,float(meta['native_entrance_pupil_position_from_surface1_mm'])]
    else:
        return None
    doc = to_ope(template, wave, -1.)
    original = system_from_dict(doc).surfaces
    if len(original) < len(prefix.surfaces):
        return None
    zshift = 0. if any(r.get('position_mm') is not None for r in template['rows'][1:]) else meta.get('ope_global_z_offset_mm', 0.)
    old_virtual = set(doc.get('virtual_surfaces', ()))
    for current, old in zip(prefix.surfaces, original):
        old = replace(old, origin_mm=tuple(np.asarray(old.origin_mm) + [0., 0., zshift]),
                      kind=meta.get('ope_surface_kinds', {}).get(old.id,old.kind) if old.kind == 'reference' else old.kind)
        if current != old or (current.id in virtual) != (old.id in old_virtual):
            return None
    point = np.asarray(prefix.surfaces[0].origin_mm) + native_frame @ point_local
    world_k = frame @ direction
    return point + world_k * (np.dot(plane - point, frame[:, 2]) / direction[2]) - plane


def resolve_field_aiming(model):
    source = model['illumination']
    if source.get('field_type') != 'angle':
        return
    meta = model['metadata']
    imported = meta.get('import_scope', {}).get('launch_center')
    default = 'stop' if imported in ('native normalized pupil center','real ray to stop center','paraxial entrance pupil') else 'manual'
    active = [field for field in source['fields'] if field.get('pupil_aiming', default) == 'stop']
    if not active:
        return
    stop_id = model['analysis'].get('stop_id')
    elements = []
    for element in model['elements']:
        if not element['enabled']:
            continue
        elements.append(element)
        if stop_id == element['id'] or (element['type'] in ('lens','plate') and stop_id in (element['id']+'_front',element['id']+'_back')):
            break
    else:
        raise ValueError(f'Angular field needs an enabled STOP: {stop_id}')
    system, laws = compile_model({**model, 'elements':elements, 'tracing':{}})
    end = next(i for i,s in enumerate(system.surfaces) if s.id == stop_id)
    system = replace(system, surfaces=system.surfaces[:end+1])
    laws = {s.id:laws[s.id] for s in system.surfaces if s.id in laws}
    virtual = {e['id'] for e in elements if e['parameters'].get('interaction',{}).get('virtual_propagation')}
    nominal = source['lambda_nm']
    waves = dict.fromkeys([nominal, *(w for w,_ in spectral_samples(source))])
    systems = {wave:wavelength_system(system,wave,laws) for wave in waves}
    plane, frame = np.asarray(source['position']), rotation_xyz(source['rotation'])
    template = meta.get('exchange',{}).get('template')
    for field in active:
        field['pupil_aiming'] = 'stop'
        direction = rotation_xyz([*field['tilt_deg'],field.get('roll_deg',0.)])[:,2]
        offsets = {}
        for wave, prefix in systems.items():
            calibrated = _native_launch(template,wave,frame,direction,plane,prefix,virtual) if template else None
            offsets[wave] = calibrated if calibrated is not None else aim_at_stop(prefix,stop_id,frame,direction,plane,virtual)
        field['offset_mm'] = offsets[nominal].tolist()
        deltas = [dict(wavelength_nm=w,offset_mm=(xy-offsets[nominal]).tolist()) for w,xy in offsets.items()
                  if np.max(np.abs(xy-offsets[nominal])) > 1e-12]
        if deltas:
            field['wavelength_offsets'] = deltas
        else:
            field.pop('wavelength_offsets',None)
