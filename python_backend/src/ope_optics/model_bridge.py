"""Lossless geometry adapters for the supported common physical subset.

An authoritative prescription is never rewritten when changing the scheduler.
Virtual/negative intervals, cemented groups and unsupported surface orders are
reported explicitly instead of silently replacing the physical model.
"""
import copy,re
import numpy as np
from .scene import CATALOG,DEFAULTS,normalize
from .illumination import sequential_source
from .models import rotation_xyz

def scene_from_sequential(document, *, actions=None):
    from .coated_interface import coating_spec
    actions = actions or {}
    d=copy.deepcopy(document);system=d['system'];ambient=system.get('input_index',1.);components=[];faces=system['surfaces'];i=0;mapping={}
    from .scene import euler_xyz
    def add(typ,face,params,ids):
        ident=re.sub(r'[^A-Za-z0-9_-]','_',face['id'])
        if not ident or any(c['id']==ident for c in components):raise ValueError('Surface IDs cannot be mapped uniquely to physical components')
        components.append(dict(id=ident,name=face['id'],type=typ,enabled=True,position=face['origin_mm'],rotation=face.get('rotation_deg',[0.,0.,0.]),params={**copy.deepcopy(DEFAULTS[typ]),**params}))
        mapping[ident]=ids
    def aperture(s, allow_stop=False, allow_unbounded=False):
        a=copy.deepcopy(s['aperture'])
        if a['shape']=='unbounded':
            if allow_unbounded:
                a['shape']='rectangle' if abs(a['width_mm']-a['height_mm'])>1e-9 else 'circle'
                return a
            raise ValueError(s['id']+': unbounded physical element aperture cannot be mapped to a finite 3D solid')
        allowed=('circle','rectangle','annular','ellipse')if allow_stop else('circle','rectangle')
        if a['shape']not in allowed:raise ValueError(s['id']+': this aperture cannot yet be mapped to a physical scene')
        return a
    while i<len(faces):
        s=faces[i];kind=s['kind']
        if kind=='reference':
            i+=1;continue
        action = actions.get(s['id'], {})
        medium_boundary = action.get('medium_before') != action.get('medium_after') or abs(s['n_before'] - s['n_after']) > 1e-12
        if kind == 'refract' and not medium_boundary and coating_spec(action) is not None:
            kind = 'coated_sheet'
        if kind=='plane' or (kind=='refract' and not medium_boundary):
            if s['aperture']['shape']=='unbounded':
                i+=1;continue
            a=aperture(s,allow_stop=True)
            add('stop',s,dict(shape=a['shape'],opening_mm=a['width_mm'],opening_width_mm=a['width_mm'],opening_height_mm=a['height_mm'],inner_mm=a.get('inner_mm',0.),diameter_mm=max(a['width_mm'],a['height_mm'])*1.05,width_mm=max(a['width_mm'],a['height_mm'])*1.05,height_mm=max(a['width_mm'],a['height_mm'])*1.05),[s['id']])
            i+=1;continue
        if kind=='refract' and medium_boundary:
            if i+1>=len(faces):raise ValueError(s['id']+': no exit face for this glass region')
            b=faces[i+1];a=aperture(s,allow_unbounded=True);ba=aperture(b,allow_unbounded=True)
            if b['kind']!='refract'or abs(s['n_before']-ambient)>1e-9 or abs(b['n_after']-ambient)>1e-9 or abs(b['n_before']-s['n_after'])>1e-9:
                raise ValueError(s['id']+': only a complete isolated glass element can currently switch to nearest-hit tracing; the original prescription is retained')
            r=s.get('rotation_deg',[0.,0.,0.]);rb=b.get('rotation_deg',[0.,0.,0.]);rf=rotation_xyz(r);rback=rotation_xyz(rb)
            local_vec=rf.T@(np.array(b['origin_mm'])-s['origin_mm'])
            if max(abs(v)for v in local_vec[:2])>1e-6 or local_vec[2]<=0:
                raise ValueError(s['id']+': virtual/negative spacing or laterally decentered rear vertex is not a coaxial/wedged cylindrical glass element')
            rel_eul=euler_xyz(rf.T@rback)
            if abs(rel_eul[2])>1e-6 and (b.get('radius_mm',0.)!=0. or any(b.get('asphere',[])) or b.get('profile','conic') not in ('conic','sphere')):
                raise ValueError(s['id']+': non-zero in-plane roll on curved rear face cannot be represented as a 2-axis wedge')
            if a['shape']!='circle'or ba['shape']!='circle':
                raise ValueError(s['id']+': non-circular glass barrel requires an explicit physical boundary')
            diam=max(float(a['width_mm']),float(ba['width_mm']))
            params=dict(diameter_mm=diam,thickness_mm=float(local_vec[2]),radius1_mm=s.get('radius_mm',0.),radius2_mm=b.get('radius_mm',0.),conic1=s.get('conic',0.),conic2=b.get('conic',0.),index=s['n_after'],material='constant',wedge_x_deg=float(rel_eul[0]),wedge_y_deg=float(rel_eul[1]))
            if s['aperture']['shape']!='unbounded' and float(a['width_mm'])<diam-1e-8:params['clear_diameter1_mm']=float(a['width_mm'])
            if b['aperture']['shape']!='unbounded' and float(ba['width_mm'])<diam-1e-8:params['clear_diameter2_mm']=float(ba['width_mm'])
            prof_s=s.get('profile','conic');prof_b=b.get('profile','conic')
            if prof_s in('cylinder_u','cylinder_v') or prof_b in('cylinder_u','cylinder_v'):
                curved_s=bool(s.get('radius_mm',0.) or any(s.get('asphere',[])))
                curved_b=bool(b.get('radius_mm',0.) or any(b.get('asphere',[])))
                if curved_s and curved_b and prof_s!=prof_b:raise ValueError(s['id']+': crossed cylindrical faces require two separate cylindrical elements')
                params['profile']=prof_s if prof_s in('cylinder_u','cylinder_v') else prof_b
            for j,f in enumerate([s,b],1):
                coefficients=f.get('asphere',[])
                if any(coefficients[4:]):raise ValueError(f['id']+': physical lens adapter supports A4 through A10; no higher terms have been dropped')
                for power,value in zip([4,6,8,10],coefficients):params[f'a{power}_{j}']=value
                if f.get('zernike_coeff_mm'):
                    params[f'zernike_coeff{j}_mm']=list(f['zernike_coeff_mm'])
                    if f.get('zernike_radius_mm'):params['zernike_radius_mm']=float(f['zernike_radius_mm'])
                    if f.get('zernike_indexing'):params['zernike_indexing']=f['zernike_indexing']
                if f.get('grid_sag') is not None:
                    params[f'grid_sag{j}']=copy.deepcopy(f['grid_sag'])
            disp=d.get('dispersion',{});mat=disp.get(s['id'],{}).get('after','constant');other=disp.get(b['id'],{}).get('before','constant')
            if mat!=other:raise ValueError(s['id']+': glass dispersion definitions differ across the element')
            params['material']='custom'if mat=='constant'else mat
            add('lens',s,params,[s['id'],b['id']]);i+=2;continue
        if kind=='detector':
            a=aperture(s,allow_unbounded=True)
            add('detector',s,dict(shape=a['shape'],width_mm=a['width_mm'],height_mm=a['height_mm'],pixels_x=1024,pixels_y=1,absorb=True),[s['id']])
        elif kind=='stop':
            a=aperture(s,allow_stop=True,allow_unbounded=True)
            add('stop',s,dict(shape=a['shape'],opening_mm=a['width_mm'],opening_width_mm=a['width_mm'],opening_height_mm=a['height_mm'],inner_mm=a.get('inner_mm',0.),diameter_mm=max(a['width_mm'],a['height_mm'])*1.05,width_mm=max(a['width_mm'],a['height_mm'])*1.05,height_mm=max(a['width_mm'],a['height_mm'])*1.05),[s['id']])
        elif kind in ('mirror','coated_sheet'):
            a=aperture(s,allow_unbounded=True)
            coeff=s.get('asphere',[])
            if any(coeff[4:]):raise ValueError(s['id']+': unsupported mirror polynomial order')
            prof=s.get('profile','conic');prof='sphere'if prof=='conic'else prof
            mparams=dict(shape=a['shape'],diameter_mm=a['width_mm'],width_mm=a['width_mm'],height_mm=a['height_mm'],radius_mm=s.get('radius_mm',0.),conic=s.get('conic',0.),profile=prof,**{'a'+str(4+2*j):v for j,v in enumerate(coeff)})
            if s.get('zernike_coeff_mm'):
                mparams['zernike_coeff_mm']=list(s['zernike_coeff_mm'])
                if s.get('zernike_radius_mm'):mparams['zernike_radius_mm']=float(s['zernike_radius_mm'])
                if s.get('zernike_indexing'):mparams['zernike_indexing']=s['zernike_indexing']
            if s.get('grid_sag') is not None:
                mparams['grid_sag']=copy.deepcopy(s['grid_sag'])
            if kind == 'coated_sheet':
                mparams['coating'] = coating_spec(action)
            add('splitter' if kind == 'coated_sheet' else 'mirror', s, mparams, [s['id']])
        elif kind=='grating':
            a=aperture(s,allow_unbounded=True)
            models={side:d.get('dispersion',{}).get(s['id'],{}).get(side,'constant')for side in('before','after')}
            gparams=dict(width_mm=a['width_mm'],height_mm=a['height_mm'],grooves_mm=s.get('grooves_mm',600.),order=s.get('order',1),groove_angle_deg=s.get('groove_angle_deg',90.),grating_mode=s.get('grating_mode','reflection'),transmittance=s.get('diffraction_efficiency',1.),reflectance=s.get('diffraction_efficiency',1.),index_before=s['n_before'],index_after=s['n_after'],material_before='custom'if models['before']=='constant'else models['before'],material_after='custom'if models['after']=='constant'else models['after'])
            if abs(float(s.get('radius_mm',0.)))>1e-12:
                gparams['radius_mm']=float(s['radius_mm']);gparams['conic']=float(s.get('conic',0.))
                gp=s.get('profile','conic');gparams['profile']='sphere'if gp=='conic'else gp
            add('grating',s,gparams,[s['id']])
        else:raise ValueError(s['id']+': this surface interaction is not yet supported by the nearest-hit adapter')
        i+=1
    source=sequential_source(d)
    scene=dict(schema='ope-scene-v03',id='prescription-physical-scene',name=d.get('name','Optical model'),source=source,settings={**CATALOG['trace_defaults'],'ambient_index':ambient,'max_events':max(32,len(faces)+4),'fresnel_split':False},components=components,analysis=dict(detector_id=next((c['id']for c in components if c['type']=='detector'),'')),metadata=dict(adapter='shared-physical-geometry-v1',authoritative_schema='ope-sequential-v1',component_surface_ids=mapping))
    return normalize(scene)
