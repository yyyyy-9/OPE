"""Authoritative physical model, independent of propagation scheduling and UI.

The adapters compile views for the existing verified operators. They never
mutate the model, resample imported coefficients or infer a new optical layout.
All editable positions are global mm; local surface offsets belong to elements.
"""
import copy
import json
import re
from dataclasses import asdict
import numpy as np
from .scene import CATALOG, DEFAULTS, normalize as normalize_scene
from .models import Surface, System, Aperture, rotation_xyz
from .illumination import sequential_source
from .conventions import CONTRACT, UNITS
from .dispersion import material_law, medium_from_law, refractive_index, scene_law

SCHEMA = 'ope-optical-model-v1'
MODES = ('sequential', 'nonsequential')


def is_model(value):
    return isinstance(value, dict) and value.get('schema') == SCHEMA


def project_model(raw):
    """Select the active canonical model without rewriting the project input."""
    if not isinstance(raw,dict)or raw.get('schema')!='ope-optical-project-v1':return raw
    from .execution import validate
    validate(raw,'OpticalProject')
    ids=[m['id']for m in raw['models']]
    if len(set(ids))!=len(ids)or raw['active_model_id']not in ids:raise ValueError('Invalid project model identity')
    return next(m for m in raw['models']if m['id']==raw['active_model_id'])


def _finite_tree(value, path='$'):
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(path + ': nonfinite value')
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ('__proto__', 'constructor', 'prototype'):
                raise ValueError('Unsafe property name')
            _finite_tree(item, path + '.' + key)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _finite_tree(item, path + '[' + str(i) + ']')


def _triple(value, name):
    if not isinstance(value, list) or len(value) != 3 or any(type(x) not in (int, float) or not np.isfinite(x) for x in value):
        raise ValueError(name + ': three finite numbers required')


def normalize(raw):
    """Validate structure and each physical element, not an arbitrary ray route."""
    if not is_model(raw):
        return import_model(raw)
    out = copy.deepcopy(raw)
    from .execution import validate
    validate(out,'OpticalModel')
    _finite_tree(out)
    if out.get('units') != UNITS:
        raise ValueError('Optical model units must be explicit mm/nm/pm/deg/nm')
    if out.get('mode') not in MODES:
        raise ValueError('Unknown propagation mode')
    if not isinstance(out.get('name'), str) or not isinstance(out.get('id'), str):
        raise ValueError('Model ID and name must be strings')
    for key in ('environment', 'media', 'illumination', 'tracing', 'analysis', 'metadata'):
        if not isinstance(out.get(key), dict):
            raise ValueError(key + ' must be an object')
    for ident,medium in out['media'].items():
        validate(medium,'Medium')
        material_law(medium)
    ambient=medium_index(out,out['environment']['medium_id'])
    if not 1 <= ambient <= 4:raise ValueError('Environment index must be in [1,4]')
    if out['media'][out['environment']['medium_id']]['model']!='constant':raise ValueError('Background dispersion is not yet supported by the common scene scheduler; declare a constant background')
    # Reuse the single source definition and validation, including field frames.
    common=normalize_scene(dict(source=out['illumination'],settings={**out['tracing'],'ambient_index':ambient},analysis=out['analysis'],components=[]))
    normalized_source=common['source']
    out['tracing']={k:v for k,v in common['settings'].items()if k not in('ambient_index','propagation')}
    out['analysis']=common['analysis']
    out['illumination'] = normalized_source
    from .illumination import fields
    out['illumination']['fields']=fields(normalized_source)
    elements = out.get('elements')
    if not isinstance(elements,list)or len(elements)>CONTRACT['limits']['elements']or(not elements and not out.get('wave')):
        raise ValueError('A model needs optical elements or an explicit field propagation configuration')
    ids = set()
    for element in elements:
        ident = element.get('id')
        if not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', ident) or ident in ids:
            raise ValueError('Invalid or duplicate element ID')
        ids.add(ident)
        if type(element.get('enabled')) is not bool:
            raise ValueError(ident + ': enabled must be boolean')
        if not isinstance(element.get('name'), str):
            raise ValueError(ident + ': element name must be a string')
        _triple(element.get('position_mm'), ident + '.position_mm')
        _triple(element.get('rotation_deg'), ident + '.rotation_deg')
        if not isinstance(element.get('parameters'), dict):
            raise ValueError(ident + ': parameters must be an object')
        if element['type'] == 'interface':
            _surface(element,out)
        elif element['type'] in DEFAULTS:
            normalize_scene(dict(source=normalized_source, components=[_component(element,out)]))
        else:
            raise ValueError(ident + ': unknown physical element type')
    # A route is a calculation setting referencing stable physical surfaces.
    route = out['tracing'].get('sequence', [])
    if not isinstance(route, list) or len(route) > 200:
        raise ValueError('Invalid surface sequence')
    for step in route:
        if not isinstance(step, dict) or not isinstance(step.get('surface_id'), str) or not isinstance(step.get('interaction'), str):
            raise ValueError('Each route step needs surface_id and interaction')
    routes = out['tracing'].get('routes')
    if routes is not None:
        if not isinstance(routes, list) or not 1 <= len(routes) <= 64:
            raise ValueError('Invalid multi-route list')
        for r_item in routes:
            if not isinstance(r_item, dict) or not isinstance(r_item.get('sequence'), list) or not 1 <= len(r_item['sequence']) <= 200:
                raise ValueError('Each declared route needs a non-empty sequence')
            for step in r_item['sequence']:
                if not isinstance(step, dict) or not isinstance(step.get('surface_id'), str) or not isinstance(step.get('interaction'), str):
                    raise ValueError('Each route step needs surface_id and interaction')
    from .pupil_aiming import resolve_field_aiming
    from .dispersion import validate_spectral_coverage
    validate_spectral_coverage(out)
    resolve_field_aiming(out)
    return out


def medium_index(model,ident,wavelength_nm=None):
    if ident not in model['media']:raise ValueError('Unknown medium reference: '+str(ident))
    value=model['media'][ident]
    return refractive_index(material_law(value), wavelength_nm if wavelength_nm is not None else model['illumination']['lambda_nm'], value['index'])


def _intern_medium(media,definition):
    """Legacy glass regions reference shared material definitions, not copies."""
    for ident,value in media.items():
        if {k:v for k,v in value.items() if k!='name'} == definition:
            return ident
    i=1
    while 'glass_'+str(i)in media:i+=1
    ident='glass_'+str(i)
    label=CONTRACT.get('materials',{}).get(definition['model'],definition['model'])
    media[ident]=dict(name=f'n={definition["index"]:g}'if definition['model']=='constant'else label,**definition)
    return ident


def _surface(element,model):
    p = element['parameters']
    g, a, medium = p['geometry'], p['aperture'], p['interaction']
    from .scene import boolean, number
    for phase_key in ('reflection_phase_rad', 'te_phase_rad', 'tm_phase_rad'):
        if phase_key in medium:
            number(medium[phase_key], element['id'] + '.' + phase_key, -1e6, 1e6)
    if 'coherent_grating' in medium:
        boolean(medium['coherent_grating'], element['id'] + '.coherent_grating')
    if 'virtual_propagation' in medium:
        boolean(medium['virtual_propagation'], element['id'] + '.virtual_propagation')
    for eff_key in ('te_efficiency', 'tm_efficiency'):
        if eff_key in medium:
            number(medium[eff_key], element['id'] + '.' + eff_key, 0., 1.)
    if medium.get('coating') is not None:
        from .anisotropic_grin import validate_coating_spec
        validate_coating_spec(medium['coating'], element['id'] + '.coating')
    detector=p.get('detector',CONTRACT['defaults']['interface']['detector'])
    for key,value in detector.items():
        if key=='direction_filter':
            if value not in ('both','forward','backward'):raise ValueError(element['id']+': invalid detector direction_filter')
        elif key not in('pixels_x','pixels_y')or type(value)is not int or not 1<=value<=8192:raise ValueError(element['id']+': invalid detector pixel count')
    prof = g.get('profile', 'conic')
    if prof not in ('conic', 'sphere', 'cylinder_u', 'cylinder_v', 'zernike', 'grid_sag'):
        raise ValueError('Native interfaces require conic/asphere, cylindrical, Zernike, or GridSag geometry')
    from .surface_primitives import validate_grid_sag
    z_coeff = tuple(float(v) for v in g.get('zernike_coeff_mm', ()))
    z_rad = float(g.get('zernike_radius_mm', 0.))
    z_idx = g.get('zernike_indexing', 'fringe')
    g_sag = validate_grid_sag(g['grid_sag']) if g.get('grid_sag') is not None else None
    return Surface(element['id'], kind=medium['kind'], origin_mm=tuple(element['position_mm']),
                   rotation_deg=tuple(element['rotation_deg']), radius_mm=g.get('radius_mm', 0.),
                   conic=g.get('conic', 0.), asphere=tuple(g.get('asphere', [])),
                   n_before=medium_index(model,medium['medium_before']), n_after=medium_index(model,medium['medium_after']), aperture=Aperture(**a),
                   phase_radius_mm=medium.get('phase_radius_mm', 1.),
                   phase_coeff_nm=tuple(medium.get('phase_coeff_nm', [])),grooves_mm=medium.get('grooves_mm',600.),
                   order=medium.get('order',1),groove_angle_deg=medium.get('groove_angle_deg',90.),
                   grating_mode=medium.get('grating_mode','reflection'),diffraction_efficiency=medium.get('diffraction_efficiency',1.),
                   profile=prof, zernike_coeff_mm=z_coeff, zernike_radius_mm=z_rad, zernike_indexing=z_idx, grid_sag=g_sag)


def _component(element,model):
    params=copy.deepcopy(element['parameters'])
    if element['type']in('lens','plate','prism'):
        medium=model['media'].get(params.get('medium_id'))
        if medium is None:raise ValueError(element['id']+': unknown glass medium')
        params['material']=scene_law(material_law(medium))
        params['index']=medium['index']
    if element['type']=='grating':
        for side in('before','after'):
            ident=params.pop('medium_'+side+'_id',model['environment']['medium_id'])
            medium=model['media'].get(ident)
            if medium is None:raise ValueError(element['id']+': unknown grating medium')
            params['material_'+side]=scene_law(material_law(medium))
            params['index_'+side]=medium['index']
    return dict(id=element['id'], name=element['name'], enabled=element['enabled'],
                type=element['type'], position=copy.deepcopy(element['position_mm']),
                rotation=copy.deepcopy(element['rotation_deg']), params=params)


def import_model(raw, mode=None):
    """Migrate legacy files once. There is no shadow sequential/nonseq copy."""
    raw=project_model(raw)
    if is_model(raw):
        result = normalize(raw)
        if mode is not None:
            result['mode'] = mode
        return result
    if not isinstance(raw, dict):
        raise ValueError('Optical input must be an object')
    if raw.get('schema') == 'ope-v03':
        raw = raw['scene']
    if raw.get('schema_version') == 'ope-sequential-result-v1':
        raw = raw['document']
    d = copy.deepcopy(raw)
    out = dict(schema=SCHEMA, id=str(d.get('id', 'optical-model')), name=str(d.get('name', '光学模型')),
               units=copy.deepcopy(UNITS), mode=mode or 'nonsequential',
               environment=dict(medium_id='ambient'),media=dict(ambient=dict(name='环境介质',model='constant',index=1.)), illumination={}, elements=[], tracing=copy.deepcopy(CATALOG['trace_defaults']),
               analysis=copy.deepcopy(d.get('analysis', {})), metadata={})
    if 'system' in d or d.get('schema_version') == 'ope-sequential-v1':
        from .io import system_from_dict
        if 'system' not in d:
            d = dict(system=d, analysis={})
        system = system_from_dict(d)
        out['mode'] = mode or 'sequential'
        out['media']['ambient']['index'] = system.input_index
        out['illumination'] = sequential_source(d)
        active_medium='ambient'
        virtual_surfaces=set(d.get('virtual_surfaces',()))
        for surface in system.surfaces:
            s = asdict(surface)
            dispersion=d.get('dispersion',{}).get(s['id'],{})
            before_model=dispersion.get('before','constant');after_model=dispersion.get('after','constant')
            if material_law(out['media'][active_medium])!=before_model:
                raise ValueError(s['id']+': inconsistent material definitions on the two sides of a shared region')
            next_medium=active_medium
            if s['kind']in('refract','grating')and (s['n_after']!=s['n_before']or after_model!=before_model):
                if s['n_after']==system.input_index and after_model=='constant':next_medium='ambient'
                else:
                    next_medium=_intern_medium(out['media'],medium_from_law(after_model,s['n_after']))
            params = dict(geometry=dict(profile='conic', radius_mm=s['radius_mm'], conic=s['conic'], asphere=list(s['asphere'])),
                          aperture=s['aperture'], interaction={**{k:s[k] for k in ('kind','phase_radius_mm','phase_coeff_nm','grooves_mm','order','groove_angle_deg','grating_mode','diffraction_efficiency')},'medium_before':active_medium,'medium_after':next_medium})
            if s['id'] in virtual_surfaces:
                params['interaction']['virtual_propagation']=True
            params['interaction']['phase_coeff_nm']=list(params['interaction']['phase_coeff_nm'])
            params['detector']=copy.deepcopy(CONTRACT['defaults']['interface']['detector'])
            out['elements'].append(dict(id=s['id'], name=s['id'], type='interface', enabled=True,
                                        position_mm=list(s['origin_mm']), rotation_deg=list(s['rotation_deg']), parameters=params))
            active_medium=next_medium
        # Exchange definitions and explicit reference conventions survive migration.
        out['metadata'] = {k:copy.deepcopy(v) for k,v in d.items() if k not in ('system','source','fields','analysis','dispersion','name')}
        out['analysis'] = copy.deepcopy(d.get('analysis', {}))
    else:
        scene = normalize_scene(d)
        out['mode'] = mode or ('sequential' if scene['settings'].get('propagation') == 'sequence' else 'nonsequential')
        out['media']['ambient']['index'] = scene['settings']['ambient_index']
        out['illumination'] = scene['source']
        for c in scene['components']:
            params=copy.deepcopy(c['params'])
            if c['type']in('lens','plate','prism'):
                material=params.pop('material');value=params.pop('index')
                medium_id=_intern_medium(out['media'],medium_from_law(material,value))
                params['medium_id']=medium_id
            if c['type']=='grating':
                for side in('before','after'):
                    material=params.pop('material_'+side);value=params.pop('index_'+side)
                    params['medium_'+side+'_id']=_intern_medium(out['media'],medium_from_law(material,value))
            out['elements'].append(dict(id=c['id'], name=c['name'], type=c['type'], enabled=c['enabled'],
                                       position_mm=c['position'], rotation_deg=c['rotation'], parameters=params))
        out['tracing'] = {k:v for k,v in scene['settings'].items() if k not in ('ambient_index','propagation')}
        out['analysis'] = scene['analysis']
        out['metadata'] = scene['metadata']
        if 'wave' in scene:
            out['wave'] = scene['wave']
    return normalize(out)


def native_document(raw):
    """Compile supported explicit interfaces or complete refractive elements."""
    model = normalize(raw)
    from .native_compile import compile_model
    system,dispersion=compile_model(model)
    from .io import system_to_dict
    virtual=[e['id']for e in model['elements']if e['enabled']and e['type']=='interface'and e['parameters']['interaction'].get('virtual_propagation')]
    out={**copy.deepcopy(model['metadata']), 'name':model['name'], 'system':json.loads(json.dumps(system_to_dict(system))),
         'source':copy.deepcopy(model['illumination']), 'analysis':copy.deepcopy(model['analysis']), 'dispersion':dispersion}
    if virtual:out['virtual_surfaces']=virtual
    return out


def physical_scene(raw, nearest=False):
    from .coated_interface import coating_spec
    model = normalize(raw)
    enabled = [e for e in model['elements'] if e['enabled']]
    if any(e['type']=='interface'for e in enabled):
        from .model_bridge import scene_from_sequential
        interface_model=copy.deepcopy(model);interface_model['elements']=[e for e in enabled if e['type']=='interface'];interface_model['tracing'].pop('sequence',None)
        actions = {e['id']: e['parameters']['interaction'] for e in interface_model['elements']}
        scene=scene_from_sequential(native_document(interface_model), actions=actions)
        scene['source']=copy.deepcopy(model['illumination']);scene['analysis']=copy.deepcopy(model['analysis'])
        surf_id_map = (scene.get('metadata') or {}).get('component_surface_ids') or {}
        by_elem_id = {e['id']: e for e in enabled}
        for component in scene['components']:
            original=next(e for e in enabled if e['id']==component['id'])
            if component['type']=='detector':component['params'].update(original['parameters'].get('detector',CONTRACT['defaults']['interface']['detector']))
            if component['type']=='lens':
                mapped_ids = surf_id_map.get(component['id'], [])
                if len(mapped_ids) >= 1 and mapped_ids[0] in by_elem_id:
                    cf = coating_spec(by_elem_id[mapped_ids[0]]['parameters']['interaction'])
                    if cf is not None: component['params']['coating_front'] = copy.deepcopy(cf)
                if len(mapped_ids) >= 2 and mapped_ids[1] in by_elem_id:
                    cb = coating_spec(by_elem_id[mapped_ids[1]]['parameters']['interaction'])
                    if cb is not None: component['params']['coating_back'] = copy.deepcopy(cb)
            if component['type']=='mirror':
                action=original['parameters']['interaction']
                if coating_spec(action) is not None:
                    component['params']['coating'] = copy.deepcopy(coating_spec(action))
                if 'reflection_phase_rad' in action:component['params']['reflection_phase_rad']=action['reflection_phase_rad']
                if 'reflectance' in action:component['params']['reflectance']=action['reflectance']
            if component['type']=='grating':
                action=original['parameters']['interaction']
                if action.get('coherent_grating'):
                    default_eff=action.get('diffraction_efficiency',1.)
                    default_phase=DEFAULTS['grating']['te_phase_rad'] if action.get('grating_mode','reflection')=='reflection' else 0.
                    component['params'].update(
                        coherent_grating=True,
                        te_efficiency=action.get('te_efficiency',default_eff),
                        tm_efficiency=action.get('tm_efficiency',default_eff),
                        te_phase_rad=action.get('te_phase_rad',default_phase),
                        tm_phase_rad=action.get('tm_phase_rad',default_phase),
                    )
        scene['components'] += [_component(e,model)for e in enabled if e['type']!='interface']
        order={e['id']:i for i,e in enumerate(enabled)};scene['components'].sort(key=lambda c:order[c['id']])
    else:
        scene=dict(schema='ope-scene-v03',id=model['id'],name=model['name'],source=copy.deepcopy(model['illumination']),
                   components=[_component(e,model)for e in enabled],analysis=copy.deepcopy(model['analysis']),metadata=copy.deepcopy(model['metadata']))
    scene['settings'] = {**copy.deepcopy(model['tracing']), 'ambient_index':medium_index(model,model['environment']['medium_id'])}
    if not nearest and model['mode'] == 'sequential':
        route = scene['settings'].get('sequence', [])
        if not route:
            raise ValueError('顺序路径尚未指定：请从实际到达探测器的路径选择面序；器件与坐标保持不变')
        scene['settings']['propagation'] = 'sequence'
    else:
        scene['settings']['propagation'] = 'nearest'
    return normalize_scene(scene)


def native_document_interfaces(model):
    # A separate helper avoids the solid -> native -> solid adapter recursion.
    if any(e['type'] != 'interface' for e in model['elements'] if e['enabled']):
        raise ValueError('This physical model contains mixed explicit interfaces and solid elements')
    return native_document(model)


def describe(raw, meshes=True):
    """A mode-independent geometry and stable surface selection catalogue."""
    model = normalize(raw)
    from .workflow import surface_meshes
    from .scene_geometry import geometry as scene_geometry
    stages, components, rows, bodies = [], [], [], []
    for e in model['elements']:
        if not e['enabled']:
            continue
        if e['type'] == 'interface':
            s = _surface(e,model)
            g = surface_meshes(System((s,), model['illumination']['lambda_nm'], s.n_before))[0] if meshes else None
            r = rotation_xyz(s.rotation_deg)
            stages.append(dict(id=s.id, componentId=e['id'], name=e['name'], face='surface', type=s.kind,
                               f=dict(p=list(s.origin_mm),u=r[:,0].tolist(),v=r[:,1].tolist(),n=r[:,2].tolist()),
                               w=s.aperture.width_mm,h=s.aperture.height_mm,mesh=g))
            components.append(dict(id=e['id'], name=e['name'], type=e['type'], position=e['position_mm'], rotation=e['rotation_deg'], stageIds=[s.id]))
            rows.append(dict(id=s.id,element_id=e['id'],name=e['name'],face='surface',interaction=s.kind,
                             position_mm=e['position_mm'],rotation_deg=e['rotation_deg'],normal=r[:,2].tolist(),geometry=e['parameters']['geometry'],aperture=e['parameters']['aperture']))
        else:
            scene = dict(source=model['illumination'],components=[_component(e,model)],settings=dict(ambient_index=medium_index(model,model['environment']['medium_id'])))
            geometry = scene_geometry(scene)
            stages.extend(geometry['stages'])
            components.extend(geometry['components'])
            for stage in geometry['stages']:
                if stage.get('face')=='edge':continue
                rows.append(dict(id=stage['id'],element_id=e['id'],name=stage['name'],face=stage.get('face','surface'),
                                 interaction=stage['type'],position_mm=stage['f']['p'],rotation_deg=stage.get('rotation_deg',e['rotation_deg']),normal=stage['f']['n']))
    from .display_geometry import native_medium_envelopes
    bodies = native_medium_envelopes(model, stages)
    from .illumination import spectral_samples
    source = model['illumination']
    waves = list(dict.fromkeys([source['lambda_nm'], *(w for w, _ in spectral_samples(source))]))
    spectra = {}
    for ident, medium in model['media'].items():
        samples = {}
        for wave in waves:
            if medium['model']=='tabulated':
                table = medium['samples']
                if wave < table[0]['wavelength_nm']-1e-10 or wave > table[-1]['wavelength_nm']+1e-10:
                    continue
            samples[wave] = medium_index(model,ident,wave)
        spectra[ident] = samples
    return dict(schema='ope-optical-description-v1',model=model,frame=dict(model=dict(source=model['illumination']['position'],stages=stages,components=components,bodies=bodies),rays=[],field_ids=[f['id'] for f in model['illumination'].get('fields',[])],wavelength_range_nm=[model['illumination']['lambda_nm']]*2),surfaces=rows,
                spectrum=[dict(wavelength_nm=lam,weight=weight)for lam,weight in spectral_samples(model['illumination'])],
                medium_indices={ident:samples.get(source['lambda_nm']) for ident,samples in spectra.items()},
                medium_spectra={ident:[dict(wavelength_nm=w,index=n) for w,n in samples.items()] for ident,samples in spectra.items()})


def solve_littrow(raw, ident):
    """Solve 3D Littrow retroreflection pose for an element or explicit grating interface."""
    model = normalize(project_model(raw))
    element = next((e for e in model['elements'] if e['id'] == ident), None)
    if element is None:
        raise ValueError('Select a reflection grating')
    lam = float(model['illumination']['lambda_nm'])
    waves_decl = model['illumination'].get('wavelengths_nm') or []
    if waves_decl and not any(abs(float(w) - lam) < 1e-8 for w in waves_decl):
        lam = float(waves_decl[0])
    if element['type'] == 'grating':
        p = element['parameters']
        if p.get('grating_mode', 'reflection') != 'reflection':
            raise ValueError('Littrow applies to a reflection grating')
        order = int(p['order'])
        grooves_mm = float(p['grooves_mm'])
        phi_deg = float(p.get('groove_angle_deg', 90.))
        n_in = float(medium_index(model, p.get('medium_before_id', model['environment']['medium_id']), lam))
    elif element['type'] == 'interface':
        act = element['parameters']['interaction']
        if act.get('kind') != 'grating' or act.get('grating_mode', 'reflection') != 'reflection':
            raise ValueError('Littrow applies to a reflection grating')
        order = int(act.get('order', 1))
        grooves_mm = float(act.get('grooves_mm', 600.))
        phi_deg = float(act.get('groove_angle_deg', 90.))
        n_in = float(medium_index(model, act['medium_before'], lam))
    else:
        raise ValueError('Select a reflection grating')
    if order == 0:
        raise ValueError('No Littrow solution for zero diffraction order')
    f0 = model['illumination']['fields'][0]
    base_rot = rotation_xyz(model['illumination']['rotation'])
    k = base_rot @ rotation_xyz([*f0['tilt_deg'], f0.get('roll_deg', 0.)]) @ np.array([0., 0., 1.])
    k = k / np.linalg.norm(k)
    idx = model['elements'].index(element)
    preceding = [copy.deepcopy(e) for e in model['elements'][:idx] if e['enabled']]
    if preceding:
        try:
            probe_model = copy.deepcopy(model)
            probe_id = '__littrow_probe__'
            if all(e['type'] == 'interface' for e in preceding) and model['mode'] == 'sequential' and not model['tracing'].get('sequence'):
                probe_model['elements'] = preceding
                from .models import Rays
                from .io import system_from_dict
                from .sequential_trace import trace_sequential_system
                sys_obj = system_from_dict(native_document(probe_model))
                origin = np.asarray(model['illumination']['position'], float) + f0['offset_mm']
                res = trace_sequential_system(sys_obj, Rays(origin[None, :], k[None, :]), strict=False, check_apertures=False)
                if bool(res.valid[0]):
                    k = np.asarray(res.direction[0], float)
                    k /= np.linalg.norm(k)
            else:
                from .scene import compile_scene
                from .nonsequential import trace as ns_trace
                probe_rot = list(element['rotation_deg'])
                dp_seg = np.asarray(element['position_mm'], float) - np.asarray(preceding[-1]['position_mm'], float)
                if np.linalg.norm(dp_seg) > 1e-6:
                    n_seg = dp_seg / np.linalg.norm(dp_seg)
                    ref_up = np.array([0., 1., 0.]) if abs(n_seg[1]) < 0.9 else np.array([1., 0., 0.])
                    e1_s = np.cross(ref_up, n_seg); e1_s /= np.linalg.norm(e1_s)
                    e2_s = np.cross(n_seg, e1_s)
                    rm_s = np.column_stack((e1_s, e2_s, n_seg))
                    ry_s = float(np.arcsin(np.clip(-rm_s[2, 0], -1., 1.)))
                    rx_s = float(np.arctan2(rm_s[2, 1], rm_s[2, 2])) if abs(np.cos(ry_s)) > 1e-8 else 0.
                    rz_s = float(np.arctan2(rm_s[1, 0], rm_s[0, 0])) if abs(np.cos(ry_s)) > 1e-8 else float(np.arctan2(-rm_s[0, 1], rm_s[1, 1]))
                    probe_rot = np.rad2deg([rx_s, ry_s, rz_s]).tolist()
                probe_model['mode'] = 'nonsequential'
                probe_model['tracing'].pop('sequence', None)
                probe_model['elements'] = preceding + [dict(
                    id=probe_id, name=probe_id, type='detector', enabled=True,
                    position_mm=list(element['position_mm']), rotation_deg=probe_rot,
                    parameters=dict(width_mm=2000., height_mm=2000., pixels_x=1, pixels_y=1, absorb=True, shape='rectangle'),
                )]
                compiled = compile_scene(physical_scene(probe_model, nearest=True))
                origin = np.asarray(model['illumination']['position'], float) + f0['offset_mm']
                ray_in = [dict(id='s1', source_id=1, spatial_id=1, p=origin, k=k, lambda_nm=lam, delta_pm=0., weight=1.)]
                traced = ns_trace(compiled, ray_in, capture=False)
                if traced['detectorHits']:
                    best = max(traced['detectorHits'], key=lambda h: h['weight'])
                    k = np.asarray(best['k'], float)
                    k /= np.linalg.norm(k)
        except Exception:
            pass
    phi = np.deg2rad(phi_deg)
    curr_rot = rotation_xyz(element['rotation_deg'])
    g_raw = curr_rot @ np.array([np.cos(phi), np.sin(phi), 0.])
    g_proj = g_raw - float(k @ g_raw) * k
    if np.linalg.norm(g_proj) <= 1e-9:
        fallback = np.array([0., 1., 0.]) if abs(k[1]) < 0.9 else np.array([1., 0., 0.])
        g_proj = fallback - float(k @ fallback) * k
    g = g_proj / np.linalg.norm(g_proj)
    s = -order * lam * 1e-6 * grooves_mm / (2. * n_in)
    if abs(s) >= 1.:
        raise ValueError('No Littrow solution')
    w = np.cross(g, k)
    w /= np.linalg.norm(w)
    u_g = s * k + np.sqrt(1. - s * s) * w
    n = np.cross(u_g, g)
    n /= np.linalg.norm(n)
    e1 = np.sin(phi) * u_g + np.cos(phi) * g
    e2 = np.sin(phi) * g - np.cos(phi) * u_g
    rot_mat = np.column_stack((e1, e2, n))
    ry = float(np.arcsin(np.clip(-rot_mat[2, 0], -1., 1.)))
    if abs(np.cos(ry)) > 1e-8:
        rx = float(np.arctan2(rot_mat[2, 1], rot_mat[2, 2]))
        rz = float(np.arctan2(rot_mat[1, 0], rot_mat[0, 0]))
    else:
        rx = 0.
        rz = float(np.arctan2(-rot_mat[0, 1], rot_mat[1, 1]))
    return dict(
        component_id=ident,
        element_id=ident,
        rotation=np.rad2deg([rx, ry, rz]).tolist(),
        littrow_angle_deg=float(np.rad2deg(np.arcsin(abs(s)))),
        incident_direction=k.tolist(),
        medium_index=n_in,
    )
