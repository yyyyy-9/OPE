"""Compile physical elements to ordered native surfaces, without new optics math.

Solid surfaces are taken from the scene compiler used by nearest-hit tracing.
Independent interfaces retain their exact native definitions and full polynomial.
Functional power/angular elements do not silently become coherent phase optics.
"""
from .models import Surface,System,Aperture
from .dispersion import material_law


def compile_model(model):
    from .optical_model import _surface,_component,medium_index
    from .scene import compile_scene
    ambient=medium_index(model,model['environment']['medium_id']);faces=[];dispersion={}
    enabled=[e for e in model['elements']if e['enabled']]
    for idx_e, e in enumerate(enabled):
        if e['type']=='interface':
            faces.append(_surface(e,model));action=e['parameters']['interaction']
            dispersion[e['id']]={side:material_law(model['media'][action[key]]) for side,key in [('before','medium_before'),('after','medium_after')]}
            continue
        scene=compile_scene(dict(source=model['illumination'],components=[_component(e,model)],settings=dict(ambient_index=ambient)))
        obj=scene['objects'][0];p=obj.params;typ=obj.type
        if typ in('lens','plate'):
            prof=p.get('profile','sphere');prof='conic' if prof=='sphere' else prof
            glass=medium_index(model,e['parameters']['medium_id']);material=material_law(model['media'][e['parameters']['medium_id']])
            for side,s in enumerate(obj.stages[:2]):
                nb,na=(ambient,glass)if side==0 else(glass,ambient)
                faces.append(Surface(s['id'],origin_mm=tuple(s['f']['p']),rotation_deg=tuple(s.get('rotation_deg',e['rotation_deg'])),
                                     radius_mm=s['radius'],conic=s['conic'],asphere=tuple(s['asphere']),n_before=nb,n_after=na,
                                     aperture=Aperture('circle',p['diameter_mm'],p['diameter_mm']),profile=prof,
                                     zernike_coeff_mm=tuple(s.get('zernike_coeff_mm',())),zernike_radius_mm=float(s.get('zernike_radius_mm',0.)),
                                     zernike_indexing=s.get('zernike_indexing','fringe'),grid_sag=s.get('grid_sag')))
                dispersion[s['id']]={'after'if side==0 else'before':material}
        elif typ=='stop':
            shape=p['shape'];w=p['opening_mm']if shape in('circle','annular')else p['opening_width_mm'];h=w if shape in('circle','annular')else p['opening_height_mm']
            faces.append(Surface(e['id'],'stop',tuple(e['position_mm']),tuple(e['rotation_deg']),n_before=ambient,n_after=ambient,aperture=Aperture(shape,w,h,p['inner_mm']if shape=='annular'else 0)))
        elif typ in('detector','block'):
            is_final = (idx_e == len(enabled) - 1)
            face_kind = ('plane' if (typ=='detector' and not p['absorb'] and not is_final) else typ)
            faces.append(Surface(e['id'],face_kind,tuple(e['position_mm']),tuple(e['rotation_deg']),n_before=ambient,n_after=ambient,aperture=Aperture(p.get('shape','rectangle'),p['width_mm'],p['height_mm'])))
        elif typ in('mirror','grating'):
            if typ=='grating'and p['surface_mode']!='flat':raise ValueError('Native ordered grating requires a planar interface; the scene tracer retains the actual curved grating')
            prof=p.get('profile','sphere');prof='conic' if prof=='sphere' else prof
            diameter=p.get('diameter_mm');w=diameter if p.get('shape')=='circle'else p['width_mm'];h=diameter if p.get('shape')=='circle'else p['height_mm']
            transmission=typ=='grating'and p['grating_mode']=='transmission'
            nb,na=(medium_index(model,e['parameters'].get('medium_before_id',model['environment']['medium_id'])),medium_index(model,e['parameters'].get('medium_after_id',model['environment']['medium_id'])))if transmission else(ambient,ambient)
            st0=obj.stages[0]
            faces.append(Surface(e['id'],typ,tuple(e['position_mm']),tuple(e['rotation_deg']),radius_mm=p.get('radius_mm',0.),conic=p.get('conic',0.),asphere=tuple(p.get('a'+str(n),0.)for n in(4,6,8,10)),n_before=nb,n_after=na,aperture=Aperture(p.get('shape','rectangle'),w,h),grooves_mm=p.get('grooves_mm',600.),order=p.get('order',1),groove_angle_deg=p.get('groove_angle_deg',90.),grating_mode=p.get('grating_mode','reflection'),diffraction_efficiency=p.get('transmittance',1.)if transmission else p.get('reflectance',1.),profile=prof if typ=='mirror' else 'conic',zernike_coeff_mm=tuple(st0.get('zernike_coeff_mm',())),zernike_radius_mm=float(st0.get('zernike_radius_mm',0.)),zernike_indexing=st0.get('zernike_indexing','fringe'),grid_sag=st0.get('grid_sag')))
            if transmission:dispersion[e['id']]={side:material_law(model['media'][e['parameters'].get('medium_'+side+'_id',model['environment']['medium_id'])])for side in('before','after')}
        else:raise ValueError(e['id']+': functional '+typ+' supports geometric selected-path tracing, not native coherent image-quality analysis')
    route=model['tracing'].get('sequence')
    if route:
        by_id={s.id:s for s in faces};ids=[step['surface_id']for step in route]
        if len(ids)!=len(set(ids))or any(ident not in by_id for ident in ids):raise ValueError('所选路线不是单次通过的原生像质表面序列')
        for step in route:
            if by_id[step['surface_id']].kind=='refract'and step['interaction'] not in('Snell','refract'):
                raise ValueError('所选路线包含折射边界的反射分支；自动折射像质不能以透射路径代替它')
        faces=[by_id[ident]for ident in ids]
    return System(tuple(faces),model['illumination']['lambda_nm'],ambient),dispersion
