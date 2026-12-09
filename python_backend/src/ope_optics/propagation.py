"""Common physical ray-state output for the two existing propagation engines."""
import copy
import numpy as np
from .sequential_trace import trace_sequential_system
from .optical_model import normalize, native_document, physical_scene
from .conventions import LIMITS, INTERFACE_DEFAULTS,CONTRACT
from .scene import DEFAULTS
from . import coherent
from .coated_interface import coated_response, coating_spec, reverse_stack

STATE_SCOPE = dict(position='global mm', direction='unit global vector', wavelength='vacuum nm',
                   weight='relative launched power', opl='mm, sum(n*distance) where available',
                   phase='no coherent field assigned to ordinary power rays', polarization='not modeled')


def display_paths(paths,limit):
    """Stratify by physical route and termination, never by array position alone.

    This is visualization sampling only. A minority detected route must not
    disappear behind a numerous scattering population. Full hits and weights
    remain untouched; displayed path density is not an irradiance estimator.
    """
    if len(paths)<=limit:return paths
    groups={}
    for path in paths:
        route=tuple((e['surface_id'],e['interaction'])for e in path['events'])
        received=any(e['interaction']==CONTRACT['receipt']['interaction']and e['accepted']for e in path['events'])or path['termination']in CONTRACT['receipt']['terminal_states']
        key=(not received,route,path['termination'])
        groups.setdefault(key,[]).append(path)
    ordered=sorted(groups,key=lambda key:(key[0],str(key[1]),key[2]))
    quota=max(1,int(np.ceil(limit/len(ordered))))
    samples=[]
    for key in ordered:
        population=groups[key]
        indices=np.linspace(0,len(population)-1,min(quota,len(population))).astype(int)
        samples.append([population[i]for i in indices])
    out=[]
    # Repeated rounds keep sparse routes visible without consuming the budget.
    for i in range(max(map(len,samples))):
        for group in samples:
            if i<len(group):out.append(group[i])
            if len(out)==limit:return out
    return out


def _hit(ident, ray_id, source_id, lam, p, k, weight, uv, pixel, field_id):
    return dict(detector_id=ident,ray_id=ray_id,source_id=source_id,wavelength_nm=lam,
                position_mm=np.asarray(p).tolist(),direction=np.asarray(k).tolist(),weight=float(weight),
                u_mm=float(uv[0]),v_mm=float(uv[1]),pixel=list(pixel),field_id=field_id)


def _enabled_special_media(model):
    """Return sorted (medium_id, kind) pairs for enabled elements using birefringent or GRIN media."""
    media = model.get('media', {})
    found = {}
    for elem in model.get('elements', []):
        if not elem.get('enabled', True):
            continue
        params = elem.get('parameters', {})
        mids = [params.get(k) for k in ('medium_id', 'medium_before_id', 'medium_after_id') if params.get(k)]
        inter = params.get('interaction')
        if isinstance(inter, dict):
            mids.extend(inter.get(k) for k in ('medium_before', 'medium_after') if inter.get(k))
        for mid in mids:
            mdef = media.get(mid)
            if isinstance(mdef, dict) and mdef.get('model') in ('birefringent', 'grin'):
                found[mid] = mdef['model']
    return sorted(found.items())


def _enabled_soa_requirements(model):
    """Return list of feature descriptions that require the vectorized SoA engine (no silent scalar fallback)."""
    from .scattering_ops import has_generalized_phase
    reqs = [f'{mid} ({kind})' for mid, kind in _enabled_special_media(model)]
    for elem in model.get('elements', []):
        if not elem.get('enabled', True):
            continue
        typ = elem.get('type')
        params = elem.get('parameters', {})
        if typ == 'jones':
            reqs.append(f"{elem['id']} (jones surface)")
        elif typ == 'grating':
            tags = []
            if params.get('orders') is not None:
                tags.append('multi-order')
            if params.get('zones') is not None:
                tags.append('zoned')
            if has_generalized_phase(params):
                tags.append('generalized-phase')
            if params.get('scattering_table') is not None:
                tags.append('rcwa-table')
            if tags:
                reqs.append(f"{elem['id']} ({'/'.join(tags)} grating)")
    return reqs


def _detector_frames(model):
    from .models import rotation_xyz
    frames = {}
    for elem in model.get('elements', []):
        if not elem.get('enabled', True):
            continue
        is_det = elem['type'] == 'detector' or (
            elem['type'] == 'interface' and elem.get('parameters', {}).get('interaction', {}).get('kind') == 'detector'
        )
        if is_det:
            frames[elem['id']] = rotation_xyz(elem['rotation_deg'])
    return frames


def _trace_paths(model,progress,jones_uv,spatial,detail):
    special_media = _enabled_special_media(model)
    interfaces = all(e['type']=='interface' for e in model['elements'] if e['enabled'])
    if model['mode']=='sequential' and interfaces and model['tracing'].get('routes'):
        if special_media:
            desc = ', '.join(f'{mid} ({kind})' for mid, kind in special_media)
            raise ValueError(
                f'Special media [{desc}] require non-sequential SoA tracing (plate/lens/prism with mode="nonsequential"); '
                'sequential multi-route interface tracing cannot model anisotropic o/e splitting or GRIN RK4 paths'
            )
        result = _native_routes(model,progress,jones_uv,spatial)
    elif model['mode']=='sequential' and interfaces and not model['tracing'].get('sequence'):
        if special_media:
            desc = ', '.join(f'{mid} ({kind})' for mid, kind in special_media)
            raise ValueError(
                f'Special media [{desc}] require non-sequential SoA tracing (plate/lens/prism with mode="nonsequential"); '
                'sequential interface tracing cannot model anisotropic o/e splitting or GRIN RK4 paths'
            )
        result = _native(model,progress,jones_uv,spatial)
    else:
        result = _scene(model,progress,jones_uv,spatial,detail=detail)
    return result


def trace_model(raw, progress=None, detail='display', detector_id=None, jones_uv=None, spatial_coherence='independent', _archive_out=None):
    model = normalize(raw)
    if spatial_coherence not in ('independent', 'coherent', 'field_trace', 'auto'):
        raise ValueError('Unknown spatial_coherence; choose independent, coherent, field_trace, or auto')
    spatial = spatial_coherence in ('coherent', 'field_trace', 'auto')
    source = model['illumination']
    ext = source.get('extended')
    if spatial and ext is not None:
        if ext.get('angular') == 'rays' or ext.get('sampler', 'grid') != 'grid':
            raise ValueError('Coherent angular-mode propagation needs a regular grid of a finite emitter. Measured ray tables do not specify coherence; stochastic samples have no regular mesh for field reconstruction.')
        from .spatial_coherence import validate_source
        validate_source(source)
    auto_polarized = False
    if spatial_coherence == 'coherent':
        from .spatial_coherence import reconstruct, validate_source
        if jones_uv is None:
            raise ValueError('Full-aperture coherence requires jones_uv')
        validate_source(model['illumination'])
    elif spatial_coherence in ('field_trace', 'auto') and jones_uv is None:
        jones_uv = [[1.0, 0.0], [0.0, 0.0]]
        auto_polarized = True
    result = _trace_paths(model,progress,jones_uv,spatial,detail)
    wave_trace = result
    reference_source = None
    if spatial and ext is not None and ext.get('spatial','uniform') != 'uniform':
        from .extended_source import spatial_quadrature, spatial_intensity
        from .launch_grid import uniform_reference_source
        reference_source = uniform_reference_source(source)
        xy, _ = spatial_quadrature(reference_source)
        if np.min(spatial_intensity(source,xy)) < np.finfo(float).tiny**.5:
            # A hard super-Gaussian may underflow at the pupil boundary. Trace
            # reference carriers at *all* vertices, then apply the physical
            # amplitude at reconstruction. Geometric powers remain untouched.
            wave_trace = _trace_paths(dict(model,illumination=reference_source),progress,jones_uv,True,'hits')
            wave_trace['budget'] = result['budget']
            wave_trace['warnings'] = result['warnings']
            result['warnings'].append('Wave reconstruction used a uniform reference grid for dark or underflowing source samples; physical irradiance is applied at every mesh vertex.')
        else:
            reference_source = None
    scope = dict(STATE_SCOPE)
    if jones_uv is not None:
        if spatial_coherence == 'coherent':
            result['interference'] = reconstruct(model, wave_trace, detector_id, archive_out=_archive_out, jones_uv=jones_uv, reference_source=reference_source)
        elif spatial_coherence in ('field_trace', 'auto'):
            from .field_tracing import reconstruct_field_trace
            result['interference'] = reconstruct_field_trace(model, wave_trace, detector_id, mode=spatial_coherence, archive_out=_archive_out, jones_uv=jones_uv, reference_source=reference_source)
        else:
            result['interference'] = coherent.detector_contrasts(result['hits'], detector_frames=_detector_frames(model))
        scope.update(phase=coherent.PHASE_SCOPE,polarization=coherent.POLARIZATION_SCOPE)
        if spatial_coherence == 'coherent':
            scope['spatial_coherence'] = 'single incident plane wave per field and wavelength; detector reconstruction includes launch eikonal'
        elif spatial_coherence in ('field_trace', 'auto'):
            scope['spatial_coherence'] = 'unified multi-channel field tracing with automatic Maslov/ASR/semi-analytical caustic and edge-diffraction switching'
            if auto_polarized:
                scope['polarization_note'] = 'defaulted jones_uv=[[1,0],[0,0]] (linear u-polarization) for field tracing'
        if spatial:
            for row in result.get('interference', []):
                warn = (row.get('truncation_audit') or {}).get('warning')
                if warn and warn not in result['warnings']:
                    result['warnings'].append(warn)
            for hit in result['hits']:
                hit.pop('_spatial_history', None)
    result.update(schema='ope-optical-trace-v1',model=model,mode=model['mode'],state_scope=scope)
    if detector_id is not None and not any(d['id']==detector_id for d in result['detectors']):
        raise ValueError('Unknown detector')
    result['selected_detector_id']=detector_id or model['analysis'].get('detector_id') or next((d['id'] for d in result['detectors']),'')
    # Display thinning changes only display paths, never hits or statistics.
    result['path_count']=len(result['paths'])
    if detail=='display' and len(result['paths'])>LIMITS['display_paths']:
        result['paths']=display_paths(result['paths'],LIMITS['display_paths'])
    elif detail in('summary','hits'):
        result['paths']=[]
    if detail=='summary':result['hits']=[]
    if ext is not None:
        from .extended_source import source_diagnostics
        result['source_diagnostics'] = source_diagnostics(source)
        if spatial:
            result['state_scope']['spatial_coherence'] = 'Angular-mode mixture. Path amplitudes sum within a mode; independent angular modes sum in power.'
        if 'power_w' in ext:
            watts = ext['power_w']
            for row in result['detectors']:
                row['geometric_received_power_w'] = watts*row['weight']
            for row in result.get('interference', []):
                if 'coherent_total_power' in row:
                    row['interference_received_power_w'] = watts*row['coherent_total_power']
    result['detail']=detail
    return result


def _detectors(model,hits):
    from .analysis import spot_statistics
    result=[]
    for e in model['elements']:
        if not e['enabled']:
            continue
        detector=e['type']=='detector' or e['type']=='interface' and e['parameters']['interaction']['kind']=='detector'
        if not detector:
            continue
        hs=[h for h in hits if h['detector_id']==e['id']]
        xy=np.asarray([[h['u_mm'],h['v_mm']] for h in hs]).reshape((-1,2))
        weights=np.asarray([h['weight'] for h in hs])
        stats=spot_statistics(xy,weights)
        bins={}
        for h in hs:
            key=tuple(h['pixel']);bins[key]=bins.get(key,0.)+h['weight']
        result.append(dict(id=e['id'],name=e['name'],**stats,pixels=[dict(pixel=list(key),weight=value) for key,value in bins.items()]))
    return result


def _surface_normals(surface, points, ops):
    from .models import rotation_xyz
    from .surface_primitives import eval_surface_sag_grad
    rotation = rotation_xyz(surface.rotation_deg)
    local = (points - surface.origin_mm) @ rotation
    radius = surface.zernike_radius_mm or max(surface.aperture.width_mm, surface.aperture.height_mm) * 0.5
    _, gx, gy, _ = eval_surface_sag_grad(
        local[:, 0], local[:, 1], 1 / surface.radius_mm if surface.radius_mm else 0.,
        surface.conic, surface.asphere, profile=surface.profile,
        zernike_coeff_mm=surface.zernike_coeff_mm, zernike_radius_mm=radius,
        zernike_indexing=surface.zernike_indexing, grid_sag=surface.grid_sag, ops=ops,
    )
    normals = np.column_stack((-gx, -gy, np.ones_like(gx))) @ rotation.T
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def _tir_absorbed(coating, surface, record, mask, power, incoming, field, n1, n2, wave, reverse, ops):
    from .interactions import reflect
    normals = _surface_normals(surface, np.asarray(record['position_mm'])[mask], ops)
    inc = incoming[mask]
    reflected = reflect(inc, normals, ops)
    response = coated_response(coating, inc, normals, reflected, reflected, n1, n2, wave,
                               field[mask] if field is not None else None, reverse_layers=reverse)
    return float(np.sum(power[mask] * response.absorptance))


def _native(model,progress,jones_uv,spatial=False):
    from .nonsequential import source_rays
    from .io import system_from_dict
    from .models import Rays,rotation_xyz
    from .analysis import wavelength_system
    from .interactions import fresnel,reflect
    from .arrays import Arrays
    doc=native_document(model)
    base=system_from_dict(doc)
    virtual_ids=tuple(doc.get('virtual_surfaces',()))
    all_inputs=source_rays(dict(scene=dict(source=model['illumination'])))
    launch=coherent.LaunchField(model['illumination'],jones_uv) if jones_uv is not None else None
    actions = {e['id']: e['parameters']['interaction'] for e in model['elements'] if e['enabled']}
    ambient = model['environment']['medium_id']
    limit=int(model['tracing']['max_paths']);inputs=all_inputs[:limit]
    paths,hits,warnings=[],[],[]
    released=sum(r['weight'] for r in all_inputs)
    received=0.
    budget=dict(launched=released,detected=0.,absorbed=0.,escaped=0.,truncated=0.,error=0.,untraced_reflection=0.,functional_rejection=0.)
    budget['truncated']=sum(r['weight']for r in all_inputs[limit:])
    wavelengths=sorted(set(r['lambda_nm'] for r in inputs))
    for wi,lam in enumerate(wavelengths):
        batch=[r for r in inputs if r['lambda_nm']==lam]
        system=wavelength_system(base,lam,doc.get('dispersion'))
        rays=Rays(np.array([r['p'] for r in batch]),np.array([r['k'] for r in batch]),np.array([r['weight'] for r in batch]))
        traced=trace_sequential_system(system,rays,virtual_ids=virtual_ids,history=True,strict=False)
        # Transport power or the declared field through the verified primary-path
        # intersections, using the same interface operators as the scene scheduler.
        power=np.array([r['weight']for r in batch]);active=power>0;incoming=np.array([r['k']for r in batch]);power_history=[]
        field_history=[];field=np.stack([launch.sample(r) for r in batch]) if launch else None
        phase_reason=None;previous_opl=np.zeros(len(batch)) if launch else None
        ops=Arrays('numpy')
        for s,h in zip(system.surfaces,traced.history):
            valid=np.asarray(h['valid'],bool);failed=active&~valid
            for status_code,category in ((1,'absorbed'),(2,'error'),(3,'untraced_reflection'),(4,'functional_rejection'),(5,'functional_rejection')):
                budget[category]+=float(power[failed&(traced.status==status_code)].sum())
            action = actions[s.id]
            coating = coating_spec(action)
            tir = failed & (traced.status == 3)
            if coating is not None and tir.any():
                absorbed = _tir_absorbed(coating, s, h, tir, power, incoming, field, s.n_before, s.n_after,
                                         lam, reverse_stack(action, action['medium_before'], ambient), ops)
                budget['absorbed'] += absorbed
                budget['untraced_reflection'] -= absorbed
            power[failed]=0.
            outgoing=np.asarray(h['direction'])
            if field is not None:
                opl=np.asarray(h['opl_mm']);field[valid]=coherent.propagate(field[valid],opl[valid]-previous_opl[valid],lam)
                previous_opl=opl
            mirror = s.kind == 'mirror'
            refracts = s.kind == 'refract' and (coating is not None or s.n_before != s.n_after)
            if (refracts or mirror) and valid.any():
                normal = _surface_normals(s, np.asarray(h['position_mm'])[valid], ops)
                inc = incoming[valid]
                arriving = field[valid] if field is not None else None
                reflected = reflect(inc, normal, ops)
                if coating is not None:
                    response = coated_response(
                        coating, inc, normal, reflected, inc if mirror else outgoing[valid],
                        s.n_before, s.n_after, lam, arriving,
                        reverse_layers=(np.sum(inc * normal, axis=1) < 0 if refracts and action['medium_before'] == action['medium_after']
                                        else reverse_stack(action, action['medium_before'], ambient)),
                    )
                    budget['absorbed'] += float(np.sum(power[valid] * response.absorptance))
                    if mirror:
                        budget['functional_rejection'] += float(np.sum(power[valid] * response.transmittance))
                        power[valid] *= response.reflectance
                        if field is not None:
                            field[valid] = response.reflected_field
                    else:
                        budget['untraced_reflection'] += float(np.sum(power[valid] * response.reflectance))
                        power[valid] *= response.transmittance
                        if field is not None:
                            field[valid] = response.transmitted_field
                elif mirror:
                    fraction = float(action.get('reflectance', 1.0))
                    budget['absorbed'] += float(np.sum(power[valid] * (1.0 - fraction)))
                    power[valid] *= fraction
                    if field is not None:
                        phase = action.get('reflection_phase_rad', DEFAULTS['mirror']['reflection_phase_rad'])
                        field[valid] = coherent.specular(arriving, normal, coherent.coefficient(fraction, phase))
                elif field is not None:
                    er, et = coherent.dielectric(arriving, inc, reflected, outgoing[valid], normal, s.n_before, s.n_after)
                    budget['untraced_reflection'] += float(coherent.power(er).sum())
                    field[valid] = et
                    power[valid] = coherent.power(et)
                else:
                    r_frac, t_frac, _, _ = fresnel(inc, normal, s.n_before, s.n_after)
                    budget['untraced_reflection'] += float((power[valid] * r_frac).sum())
                    power[valid] *= t_frac
            if s.kind=='grating':
                g_act=action
                if field is not None and valid.any() and g_act.get('coherent_grating',False):
                    rot=rotation_xyz(s.rotation_deg);phi=np.deg2rad(s.groove_angle_deg)
                    groove=rot@np.array([np.cos(phi),np.sin(phi),0.])
                    normal=np.broadcast_to(rot[:,2],(int(valid.sum()),3))
                    disp=np.asarray(h['position_mm'])[valid]-np.asarray(s.origin_mm)
                    default_phase=DEFAULTS['grating']['te_phase_rad'] if s.grating_mode=='reflection' else 0.
                    before_p=coherent.power(field[valid])
                    field[valid]=coherent.grating(
                        field[valid],incoming[valid],outgoing[valid],normal,groove,disp,
                        order=s.order,grooves_mm=s.grooves_mm,
                        te_efficiency=g_act.get('te_efficiency',s.diffraction_efficiency),
                        tm_efficiency=g_act.get('tm_efficiency',s.diffraction_efficiency),
                        te_phase_rad=g_act.get('te_phase_rad',default_phase),
                        tm_phase_rad=g_act.get('tm_phase_rad',default_phase),
                        mode=s.grating_mode,
                    )
                    after_p=coherent.power(field[valid])
                    budget['functional_rejection']+=float((before_p-after_p).sum())
                    power[valid]=after_p
                else:
                    budget['functional_rejection']+=float((power[valid]*(1-s.diffraction_efficiency)).sum());power[valid]*=s.diffraction_efficiency
                    if field is not None and valid.any():
                        field=None;phase_reason=s.id+': no polarized field transport for grating'
                        if phase_reason not in warnings:warnings.append(phase_reason)
            if field is not None and valid.any() and s.kind=='phase':
                field[valid]=coherent.transport(field[valid],incoming[valid],outgoing[valid])
            if launch:field_history.append((field.copy() if field is not None else None,phase_reason))
            power_history.append(power.copy());incoming=outgoing;active=valid
        category='detected'if system.surfaces[-1].kind=='detector'else'escaped'
        budget[category]+=float(power[active].sum())
        for i,r in enumerate(batch):
            events=[];segments=[];previous=np.array(r['p']);kin=np.array(r['k'])
            for si,(s,h,at_power) in enumerate(zip(system.surfaces,traced.history,power_history)):
                if not np.isfinite(h['position_mm'][i]).all():
                    break
                p=np.asarray(h['position_mm'][i]);k=np.asarray(h['direction'][i])
                valid=bool(h['valid'][i])
                if not h.get('virtual',False):
                    segments.append(dict(a_mm=previous.tolist(),b_mm=p.tolist(),kind='free'))
                events.append(dict(surface_id=s.id,element_id=s.id,position_mm=p.tolist(),direction_in=kin.tolist(),
                                   direction_out=k.tolist(),index_before=s.n_before,index_after=s.n_after,
                                   opl_mm=float(h['opl_mm'][i]),weight=float(at_power[i]),accepted=valid,interaction=s.kind))
                phase_state={}
                if launch and valid:
                    at_field,reason=field_history[si]
                    phase_state=coherent.snapshot(at_field[i] if at_field is not None else None,reason)
                    events[-1].update(phase_state)
                if valid and s.kind=='detector':
                    uv=(p-np.array(s.origin_mm))@rotation_xyz(s.rotation_deg)
                    e=next(e for e in model['elements'] if e['id']==s.id)
                    pixels=e['parameters'].get('detector',INTERFACE_DEFAULTS['detector'])
                    pixel=[min(pixels['pixels_x']-1,max(0,int((uv[0]/s.aperture.width_mm+.5)*pixels['pixels_x']))),min(pixels['pixels_y']-1,max(0,int((uv[1]/s.aperture.height_mm+.5)*pixels['pixels_y'])))]
                    hits.append(_hit(s.id,r['id'],r['source_id'],lam,p,k,float(at_power[i]),uv,pixel,r.get('field_id','field_0')))
                    hits[-1].update(pupil_center=r.get('pupil_center',False),opl_mm=events[-1]['opl_mm'])
                    if launch:hits[-1].update(phase_state)
                    if spatial:hits[-1]['_spatial_history'] = events.copy()
                    received+=float(at_power[i])
                if not valid:
                    break
                if not h.get('virtual',False):
                    previous=p;kin=k
            paths.append(dict(id=r['id'],source_id=r['source_id'],field_id=r.get('field_id','field_0'),
                              wavelength_nm=lam,input_weight=r['weight'],weight=float(power[i]),
                              position_mm=np.asarray(traced.position_mm[i]).tolist(),direction=np.asarray(traced.direction[i]).tolist(),
                              valid=bool(traced.valid[i]),termination='received' if traced.valid[i] and system.surfaces[-1].kind=='detector' else 'clipped_or_failed' if not traced.valid[i] else 'end_of_sequence',
                              opl_mm=float(traced.opl_mm[i]) if traced.valid[i] else None,opl_available=bool(traced.valid[i]),
                              segments=segments,events=events))
            if launch and traced.valid[i]:
                paths[-1].update(coherent.snapshot(field[i] if field is not None else None,phase_reason))
        if progress:
            progress(dict(phase='trace',completed=wi+1,total=len(wavelengths)))
    return dict(paths=paths,hits=hits,detectors=_detectors(model,hits),routes=[],warnings=warnings,
                counts=dict(released=len(all_inputs),paths=len(paths),processed=len(paths),source_truncated=len(all_inputs)-len(inputs),received=len(hits),spawned=0),
                budget=budget,
                weight_convention='Prescribed primary path uses the active coating response or the bare-interface Fresnel coefficients. Reflected power is budgeted without following additional branches; invalid paths have zero output power.')


def _scene(model,progress,jones_uv,spatial=False,detail='display'):
    from .ns_batch import can_use_soa, trace_scene_soa
    soa_reqs = _enabled_soa_requirements(model)
    if soa_reqs and not can_use_soa(model):
        desc = ', '.join(soa_reqs)
        blockers = []
        if model.get('tracing', {}).get('sequence'):
            blockers.append('tracing.sequence')
        unsupported_types = sorted({
            e['type'] for e in model.get('elements', [])
            if e.get('enabled', True) and e['type'] in ('diffuser', 'fp', 'ideal_group')
        })
        if unsupported_types:
            blockers.append('unsupported elements: ' + ', '.join(unsupported_types))
        reason = '; '.join(blockers) or 'incompatible scene configuration'
        raise ValueError(
            f'Scene features [{desc}] require the vectorized SoA engine and cannot silently fall back '
            f'to isotropic scalar tracing ({reason})'
        )
    if can_use_soa(model) and (soa_reqs or detail in ('summary', 'hits', 'display')):
        disp_lim = 0 if detail in ('summary', 'hits') else (int(model['tracing']['max_paths']) if detail == 'full' else LIMITS['display_paths'])
        return trace_scene_soa(
            model,
            jones_uv=jones_uv,
            spatial=spatial,
            capture_hits=(detail != 'summary' or spatial or jones_uv is not None),
            display_limit=disp_lim,
            progress=progress,
        )
    from .nonsequential import evaluate,route_catalog
    scene=physical_scene(model)
    native=evaluate(scene,capture=True,jones_uv=jones_uv,progress=(lambda done,total: progress(dict(phase='trace',completed=done,total=total))) if progress else None)
    # Adapter-produced solid IDs map back to the authoritative native face IDs.
    mapping=scene.get('metadata',{}).get('component_surface_ids',{})
    def identity(event):
        ids=mapping.get(event['componentId'])
        if not ids:
            return event['id'],event['componentId']
        suffix=event['id'].rsplit('_',1)[-1]
        ident=ids[1] if suffix=='back' and len(ids)>1 else ids[0]
        return ident,ident
    def phase_state(state):
        return {key:state[key] for key in ('opl_mm','field','field_unavailable_reason') if key in state}
    paths=[]
    detector_histories = {}
    for r in native['rays']:
        events=[]
        for event in r['events']:
            sid,eid=identity(event)
            events.append(dict(surface_id=sid,element_id=eid,position_mm=event['p'],direction_in=event['k_in'],
                               direction_out=event['k_out'],index_before=event['medium_in'],index_after=event['medium_out'],
                               accepted=event['accepted'],interaction=event['interaction'],weight=event['weight'],**phase_state(event)))
            if spatial and event['interaction'] == 'detector' and event['event_id'] not in detector_histories:
                detector_histories[event['event_id']] = events.copy()
        paths.append(dict(id=r['id'],source_id=r['source_id'],field_id=r.get('field_id','field_0'),
                          wavelength_nm=r['lambda_nm'],input_weight=r['initialWeight'],weight=r['weight'],
                          position_mm=r['p'],direction=r['k'],valid=r['status']not in('error','no_order'),
                          termination=r['status'],opl_mm=r['optical_path_mm'],opl_available=r['optical_path_available'],
                          segments=[dict(a_mm=s['a'],b_mm=s['b'],kind=s['kind']) for s in r['segments']],events=events))
        paths[-1].update(phase_state(r))
    hits=[]
    for h in native['detectorHits']:
        row=_hit(h['detector_id'],h['ray_id'],h['source_id'],h['lambda_nm'],h['p'],h['k'],h['weight'],[h['u'],h['v']],h['pixel'],h.get('field_id','field_0'))
        row.update(pupil_center=h.get('pupil_center',False),**phase_state(h));hits.append(row)
        if spatial:row['_spatial_history'] = detector_histories[h['event_id']]
    return dict(paths=paths,hits=hits,detectors=_detectors(model,hits),routes=route_catalog(native['rays']),warnings=native['warnings'],
                counts=native['counts'],budget=native['budget'],weight_convention='Physical scene Fresnel/functional relative-power weights; branches and rejected power explicitly budgeted.')


def _native_routes(model, progress, jones_uv, spatial=False):
    """Multi-branch sequential interface tracing with exact 3D Fresnel reflections and transmissions."""
    from .nonsequential import source_rays
    from .models import Aperture, Rays, Surface, System, rotation_xyz
    from .optical_model import _surface, medium_index
    from .interactions import fresnel, reflect, snell
    from .arrays import Arrays

    enabled_map = {e['id']: e for e in model['elements'] if e['enabled']}
    declared_routes = model['tracing']['routes']
    all_inputs = source_rays(dict(scene=dict(source=model['illumination'])))
    launch = coherent.LaunchField(model['illumination'], jones_uv) if jones_uv is not None else None
    limit = int(model['tracing']['max_paths'])
    per_route_limit = max(1, limit // max(1, len(declared_routes)))
    inputs = all_inputs[:per_route_limit]
    released = sum(r['weight'] for r in all_inputs)
    truncated_w = sum(r['weight'] for r in all_inputs[per_route_limit:])
    paths, hits, warnings, route_summaries = [], [], [], []
    absorbed = 0.0
    accounted_hits = {}
    ambient = model['environment']['medium_id']
    ops = Arrays('numpy')
    wavelengths = sorted(set(r['lambda_nm'] for r in inputs))
    total_steps = len(declared_routes) * max(1, len(wavelengths))
    step_done = 0

    for ri, r_spec in enumerate(declared_routes):
        rid = str(r_spec.get('id') or f'route_{ri+1}')
        rlabel = str(r_spec.get('label') or rid)
        seq = r_spec['sequence']
        route_weight = 0.
        route_count = 0
        det_target = ''
        for lam in wavelengths:
            batch = [r for r in inputs if r['lambda_nm'] == lam]
            curr_med = model['environment']['medium_id']
            n_start = medium_index(model, curr_med, lam)
            faces = []
            step_meta = []
            prefix = ()
            virtual_ids = []
            for si, step in enumerate(seq):
                sid = step['surface_id']
                if sid not in enabled_map:
                    raise ValueError(f'Route {rid} references unknown or disabled surface {sid}')
                elem = enabled_map[sid]
                act = elem['parameters']['interaction']
                g = elem['parameters']['geometry']
                ap = elem['parameters']['aperture']
                prof = g.get('profile', 'conic')
                step_uid = f'{sid}__r{ri}_s{si}'
                mode_act = step['interaction']
                is_virt = bool(step.get('virtual_propagation', act.get('virtual_propagation', False)))
                if is_virt and act['kind'] != 'reference':
                    virtual_ids.append(step_uid)
                mb = act['medium_before']
                ma = act['medium_after']
                if curr_med == mb:
                    med_in, med_other = mb, ma
                elif curr_med == ma:
                    med_in, med_other = ma, mb
                else:
                    med_in, med_other = curr_med, ma
                n_in = medium_index(model, med_in, lam)
                n_other = medium_index(model, med_other, lam)
                base_s = _surface(elem, model)
                if mode_act in ('reflect', 'Fresnel reflection') and act['kind'] == 'refract':
                    face = Surface(step_uid, kind='mirror', origin_mm=base_s.origin_mm,
                                   rotation_deg=base_s.rotation_deg, radius_mm=base_s.radius_mm,
                                   conic=base_s.conic, asphere=base_s.asphere,
                                   n_before=n_in, n_after=n_in, aperture=base_s.aperture, profile=base_s.profile,
                                   zernike_coeff_mm=base_s.zernike_coeff_mm, zernike_radius_mm=base_s.zernike_radius_mm,
                                   zernike_indexing=base_s.zernike_indexing, grid_sag=base_s.grid_sag)
                    step_meta.append(dict(sid=sid, elem=elem, kind='fresnel_reflect', n1=n_in, n2=n_other, interaction_label='Fresnel reflection'))
                elif mode_act in ('mirror', 'reflect') and act['kind'] == 'mirror':
                    face = Surface(step_uid, kind='mirror', origin_mm=base_s.origin_mm,
                                   rotation_deg=base_s.rotation_deg, radius_mm=base_s.radius_mm,
                                   conic=base_s.conic, asphere=base_s.asphere,
                                   n_before=n_in, n_after=n_in, aperture=base_s.aperture, profile=base_s.profile,
                                   zernike_coeff_mm=base_s.zernike_coeff_mm, zernike_radius_mm=base_s.zernike_radius_mm,
                                   zernike_indexing=base_s.zernike_indexing, grid_sag=base_s.grid_sag)
                    phase_m = act.get('reflection_phase_rad', DEFAULTS['mirror']['reflection_phase_rad'])
                    refl_m = float(step.get('reflectance', act.get('reflectance', 1.0)))
                    step_meta.append(dict(sid=sid, elem=elem, kind='mirror', n1=n_in, n2=n_in, phase_rad=phase_m, reflectance=refl_m, interaction_label='mirror'))
                elif act['kind'] == 'refract' and mode_act in ('refract', 'Snell', 'transmit'):
                    face = Surface(step_uid, kind='refract', origin_mm=base_s.origin_mm,
                                   rotation_deg=base_s.rotation_deg, radius_mm=base_s.radius_mm,
                                   conic=base_s.conic, asphere=base_s.asphere,
                                   n_before=n_in, n_after=n_other, aperture=base_s.aperture, profile=base_s.profile,
                                   zernike_coeff_mm=base_s.zernike_coeff_mm, zernike_radius_mm=base_s.zernike_radius_mm,
                                   zernike_indexing=base_s.zernike_indexing, grid_sag=base_s.grid_sag)
                    curr_med = med_other
                    step_meta.append(dict(sid=sid, elem=elem, kind='refract', n1=n_in, n2=n_other, interaction_label='refract'))
                else:
                    fk = 'detector' if (act['kind'] == 'detector' and si == len(seq) - 1) else ('plane' if act['kind'] == 'detector' else base_s.kind)
                    face = Surface(step_uid, kind=fk, origin_mm=base_s.origin_mm, rotation_deg=base_s.rotation_deg,
                                   radius_mm=base_s.radius_mm, conic=base_s.conic, asphere=base_s.asphere,
                                   n_before=n_in, n_after=n_in, aperture=base_s.aperture,
                                   phase_radius_mm=base_s.phase_radius_mm, phase_coeff_nm=base_s.phase_coeff_nm,
                                   grooves_mm=base_s.grooves_mm, order=base_s.order, groove_angle_deg=base_s.groove_angle_deg,
                                   grating_mode=base_s.grating_mode, diffraction_efficiency=base_s.diffraction_efficiency,
                                   profile=base_s.profile, zernike_coeff_mm=base_s.zernike_coeff_mm,
                                   zernike_radius_mm=base_s.zernike_radius_mm, zernike_indexing=base_s.zernike_indexing,
                                   grid_sag=base_s.grid_sag)
                    step_meta.append(dict(sid=sid, elem=elem, kind=act['kind'], n1=n_in, n2=n_in, interaction_label=act['kind']))
                meta = step_meta[-1]
                meta['reverse_layers'] = reverse_stack(act, med_in, ambient)
                meta['energy_node'] = (lam, prefix, sid, is_virt)
                prefix += ((sid, meta['kind'], meta.get('reflectance'), is_virt),)
                faces.append(face)
            sys_obj = System(tuple(faces), float(lam), float(n_start))
            rays = Rays(np.array([r['p'] for r in batch]), np.array([r['k'] for r in batch]), np.array([r['weight'] for r in batch]))
            traced = trace_sequential_system(sys_obj, rays, virtual_ids=tuple(virtual_ids), history=True, strict=False)
            power = np.array([r['weight'] for r in batch], float)
            incoming = np.array([r['k'] for r in batch], float)
            field = np.stack([launch.sample(r) for r in batch]) if launch else None
            previous_opl = np.zeros(len(batch)) if launch else None
            power_history, field_history = [], []
            for s, h, meta in zip(sys_obj.surfaces, traced.history, step_meta):
                valid = np.asarray(h['valid'], bool)
                action = meta['elem']['parameters']['interaction']
                coating = coating_spec(action)
                tir = (~valid) & (power > 0.) & (traced.status == 3)
                if coating is not None and tir.any():
                    seen = accounted_hits.setdefault(meta['energy_node'], np.zeros_like(valid))
                    fresh = tir & ~seen
                    if fresh.any():
                        absorbed += _tir_absorbed(coating, s, h, fresh, power, incoming, field, meta['n1'],
                                                 meta['n2'], lam, meta['reverse_layers'], ops)
                        seen |= fresh
                power[~valid] = 0.
                outgoing = np.asarray(h['direction'], float)
                if field is not None:
                    opl = np.asarray(h['opl_mm'], float)
                    field[valid] = coherent.propagate(field[valid], opl[valid] - previous_opl[valid], lam)
                    previous_opl = opl
                m_kind = meta['kind']
                if m_kind in ('refract', 'fresnel_reflect', 'mirror') and valid.any():
                    normal = _surface_normals(s, np.asarray(h['position_mm']), ops)
                    if coating is not None:
                        inc = incoming[valid]
                        reflects = m_kind in ('mirror', 'fresnel_reflect')
                        if m_kind == 'fresnel_reflect':
                            trans_k, _ = snell(inc, normal[valid], meta['n1'], meta['n2'], ops)
                        else:
                            trans_k = inc if reflects else outgoing[valid]
                        response = coated_response(
                            coating, inc, normal[valid], reflect(inc, normal[valid], ops), trans_k,
                            meta['n1'], meta['n2'], lam, field[valid] if field is not None else None,
                            reverse_layers=(np.sum(inc * normal[valid], axis=1) < 0 if m_kind != 'mirror' and action['medium_before'] == action['medium_after']
                                            else meta['reverse_layers']),
                        )
                        # R and T routes can share an incident ray. Charge its lost power once at this node.
                        seen = accounted_hits.setdefault(meta['energy_node'], np.zeros_like(valid))
                        absorbed += float(np.sum(power[valid] * response.absorptance * ~seen[valid]))
                        seen |= valid
                        power[valid] *= response.reflectance if reflects else response.transmittance
                        if field is not None:
                            field[valid] = response.reflected_field if reflects else response.transmitted_field
                    elif m_kind == 'mirror':
                        refl_c = float(meta.get('reflectance', 1.0))
                        if field is not None:
                            field[valid] = coherent.specular(field[valid], normal[valid], coherent.coefficient(refl_c, meta['phase_rad']))
                            power[valid] = coherent.power(field[valid])
                        else:
                            power[valid] *= refl_c
                    elif m_kind == 'fresnel_reflect':
                        trans_k, tir = snell(incoming[valid], normal[valid], meta['n1'], meta['n2'], ops, tir_epsilon=1e-14)
                        if field is not None:
                            refl_f, _ = coherent.dielectric(field[valid], incoming[valid], outgoing[valid], trans_k, normal[valid], meta['n1'], meta['n2'])
                            field[valid] = refl_f
                            power[valid] = coherent.power(refl_f)
                        else:
                            R_val, _, _, _ = fresnel(incoming[valid], normal[valid], meta['n1'], meta['n2'])
                            power[valid] *= R_val
                    elif m_kind == 'refract' and abs(meta['n1'] - meta['n2']) > 1e-14:
                        if field is not None:
                            refl_dir = reflect(incoming[valid], normal[valid], ops)
                            _, trans_f = coherent.dielectric(field[valid], incoming[valid], refl_dir, outgoing[valid], normal[valid], meta['n1'], meta['n2'])
                            field[valid] = trans_f
                            power[valid] = coherent.power(trans_f)
                        else:
                            _, T_val, _, _ = fresnel(incoming[valid], normal[valid], meta['n1'], meta['n2'])
                            power[valid] *= T_val
                if launch:
                    field_history.append((field.copy() if field is not None else None, None))
                power_history.append(power.copy())
                incoming = outgoing
            for i, r in enumerate(batch):
                events, segments = [], []
                previous = np.array(r['p'], float)
                kin = np.array(r['k'], float)
                ray_uid = f"{r['id']}_{rid}"
                for si, (s, h, at_power, meta) in enumerate(zip(sys_obj.surfaces, traced.history, power_history, step_meta)):
                    if not np.isfinite(h['position_mm'][i]).all():
                        break
                    p = np.asarray(h['position_mm'][i]); k = np.asarray(h['direction'][i])
                    valid = bool(h['valid'][i])
                    if not h.get('virtual', False):
                        segments.append(dict(a_mm=previous.tolist(), b_mm=p.tolist(), kind='free'))
                    events.append(dict(surface_id=meta['sid'], element_id=meta['sid'], position_mm=p.tolist(),
                                       direction_in=kin.tolist(), direction_out=k.tolist(),
                                       index_before=meta['n1'], index_after=meta['n2'] if meta['kind'] == 'refract' else meta['n1'],
                                       opl_mm=float(h['opl_mm'][i]), weight=float(at_power[i]), accepted=valid,
                                       interaction=meta['interaction_label'], route_id=rid))
                    phase_state = {}
                    if launch and valid:
                        at_field, reason = field_history[si]
                        phase_state = coherent.snapshot(at_field[i] if at_field is not None else None, reason)
                        events[-1].update(phase_state)
                    if valid and meta['kind'] == 'detector':
                        det_target = meta['sid']
                        uv = (p - np.array(s.origin_mm)) @ rotation_xyz(s.rotation_deg)
                        pixels = meta['elem']['parameters'].get('detector', INTERFACE_DEFAULTS['detector'])
                        pixel = [min(pixels['pixels_x'] - 1, max(0, int((uv[0] / s.aperture.width_mm + .5) * pixels['pixels_x']))),
                                 min(pixels['pixels_y'] - 1, max(0, int((uv[1] / s.aperture.height_mm + .5) * pixels['pixels_y'])))]
                        hits.append(_hit(meta['sid'], ray_uid, r['source_id'], lam, p, k, float(at_power[i]), uv, pixel, r.get('field_id', 'field_0')))
                        hits[-1].update(pupil_center=r.get('pupil_center', False), opl_mm=events[-1]['opl_mm'], route_id=rid)
                        if launch:
                            hits[-1].update(phase_state)
                        if spatial:
                            hits[-1]['_spatial_history'] = events.copy()
                        route_weight += float(at_power[i])
                        route_count += 1
                    if not valid:
                        break
                    if not h.get('virtual', False):
                        previous = p; kin = k
                paths.append(dict(id=ray_uid, source_id=r['source_id'], field_id=r.get('field_id', 'field_0'),
                                  wavelength_nm=lam, input_weight=r['weight'], weight=float(power[i]),
                                  position_mm=np.asarray(traced.position_mm[i]).tolist(), direction=np.asarray(traced.direction[i]).tolist(),
                                  valid=bool(traced.valid[i]),
                                  termination='received' if traced.valid[i] and step_meta[-1]['kind'] == 'detector' else 'clipped_or_failed' if not traced.valid[i] else 'end_of_sequence',
                                  opl_mm=float(traced.opl_mm[i]) if traced.valid[i] else None, opl_available=bool(traced.valid[i]),
                                  segments=segments, events=events, route_id=rid))
                if launch and traced.valid[i]:
                    paths[-1].update(coherent.snapshot(field[i] if field is not None else None, None))
            step_done += 1
            if progress:
                progress(dict(phase='trace', completed=step_done, total=total_steps))
        route_summaries.append(dict(id=rid, label=rlabel, detector_id=det_target, count=route_count, weight=route_weight, sequence=seq))

    detected_total = float(sum(h['weight'] for h in hits))
    unaccounted = max(0., released - truncated_w - detected_total - absorbed)
    budget = dict(launched=released, detected=detected_total, absorbed=absorbed, escaped=0.,
                  truncated=truncated_w, error=0., untraced_reflection=unaccounted, functional_rejection=0.)
    if detected_total > released * (1. + 1e-9):
        warnings.append('Declared sequential routes overlap non-exclusively (e.g. multiple ideal mirrors); sum of branch powers exceeds single passive launch.')
    return dict(paths=paths, hits=hits, detectors=_detectors(model, hits), routes=route_summaries, warnings=warnings,
                counts=dict(released=len(all_inputs), paths=len(paths), processed=len(paths),
                            source_truncated=len(all_inputs) - len(inputs), received=len(hits),
                            spawned=max(0, len(paths) - len(inputs))),
                budget=budget,
                weight_convention='Explicit multi-route sequential trace with exact 3D Fresnel reflection/transmission amplitudes per interface.')
