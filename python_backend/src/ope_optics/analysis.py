"""Spot, pupil, fixed-grid wavefront and finite-object aiming conventions."""
from dataclasses import replace
import numpy as np
from .models import Rays,System
from .core import trace
from .arrays import Arrays
from .dispersion import refractive_index as index


def spot_statistics(position_mm,weight=None,valid=None,reference_xy_mm=None):
    p=np.asarray(position_mm,dtype=float)
    w=np.ones(len(p)) if weight is None else np.asarray(weight,dtype=float)
    keep=np.isfinite(p).all(1)&np.isfinite(w)&(w>0)
    if valid is not None:keep&=np.asarray(valid,dtype=bool)
    p=p[keep,:2];w=w[keep]
    if not len(p):return {'count':0,'weight':0.,'centroid_mm':None,'rms_radius_mm':None,'max_radius_mm':None}
    c=np.sum(p*w[:,None],axis=0)/w.sum()
    ref=c if reference_xy_mm is None else np.asarray(reference_xy_mm,dtype=float)
    r2=np.sum((p-ref)**2,axis=1)
    return {'count':len(p),'weight':float(w.sum()),'centroid_mm':c.tolist(),'rms_radius_mm':float(np.sqrt(np.dot(w,r2)/w.sum())),
        'max_radius_mm':float(np.sqrt(r2.max())),'reference':'centroid' if reference_xy_mm is None else 'specified point'}


def wavelength_system(system,wavelength_nm,dispersion=None):
    """Explicit per-interface material map. Unspecified indices remain constant."""
    dispersion=dispersion or {};faces=[]
    if set(dispersion)-{s.id for s in system.surfaces}:raise ValueError('unknown dispersive surface')
    for s in system.surfaces:
        models=dispersion.get(s.id,{})
        if set(models)-{'before','after'}:raise ValueError('unknown material side')
        nb=s.n_before if models.get('before','constant')=='constant' else index(models['before'],wavelength_nm)
        na=s.n_after if models.get('after','constant')=='constant' else index(models['after'],wavelength_nm)
        faces.append(replace(s,n_before=nb,n_after=na))
    return System(tuple(faces),float(wavelength_nm),faces[0].n_before)


def paraxial_pupils(system,stop_id):
    """Image of a declared planar stop aperture in the object/image paraxial spaces.

    State is [height, n*angle], spherical power is (n2-n1)/R. The stop plane is
    the vertex plane of the declared surface, before that surface's refraction.
    Its identity and this convention are returned with every wavefront result.
    """
    faces=[s for s in system.surfaces if s.kind!='detector']
    at=next((i for i,s in enumerate(faces) if s.id==stop_id),None)
    if at is None:raise ValueError('declared stop surface not found')
    if any(any(s.rotation_deg) or s.origin_mm[0] or s.origin_mm[1] for s in faces):
        raise ValueError('paraxial pupil locator currently requires centered aligned surfaces')
    def refraction(s):
        c=0 if s.radius_mm==0 else 1/s.radius_mm
        if s.kind=='mirror':raise ValueError('reflective pupil locator not implemented')
        return np.array([[1.,0.],[-(s.n_after-s.n_before)*c,1.]])
    front=np.eye(2);z0=faces[0].origin_mm[2];last=z0;n=system.input_index
    for s in faces[:at]:
        z=s.origin_mm[2];front=refraction(s)@np.array([[1.,(z-last)/n],[0.,1.]])@front;last=z;n=s.n_after
    zs=faces[at].origin_mm[2];front=np.array([[1.,(zs-last)/n],[0.,1.]])@front
    entrance=None if abs(front[0,0])<1e-14 else z0+system.input_index*front[0,1]/front[0,0]
    back=np.eye(2);last=zs;n=faces[at].n_before
    for s in faces[at:]:
        z=s.origin_mm[2];back=refraction(s)@np.array([[1.,(z-last)/n],[0.,1.]])@back;last=z;n=s.n_after
    distance=None if abs(back[1,1])<1e-14 else -n*back[0,1]/back[1,1]
    exit_z=None if distance is None else last+distance
    mag=None if distance is None else float((np.array([[1.,distance/n],[0.,1.]])@back)[0,0])
    return {'stop_id':stop_id,'stop_vertex_z_mm':zs,'entrance_z_mm':entrance,'exit_z_mm':exit_z,'exit_magnification':mag,
        'exit_radius_mm':None if mag is None else abs(mag)*faces[at].aperture.width_mm/2,
        'definition':'paraxial conjugate of declared stop vertex plane in refractive prescription; ideal phase power is excluded; full ray intersections used in wavefront mapping'}


def limiting_surface(system,object_z_mm=0.):
    """Paraxial axial aperture limit used as a reported default, never a hidden stop."""
    tiny=Rays([[0.,0.,object_z_mm]],[[0.,1e-6,1.]])
    r=trace(system,tiny,history=True,check_apertures=False)
    candidates=[]
    for s,h in zip(system.surfaces,r.history):
        if s.kind in ('refract','stop'):
            height=abs(h['position_mm'][0,1]);candidates.append((s.aperture.width_mm/(2*max(height,1e-15)),s.id))
    return min(candidates)[1]


def projected_pupil(result,z_mm):
    ops=Arrays(result.backend)
    t=(z_mm-result.position_mm[:,2])/result.direction[:,2]
    p=result.position_mm+t[:,None]*result.direction
    return p,result.opl_mm+result.output_index*t


def _rays(origin,slopes,backend='numpy'):
    ops=Arrays(backend);s=ops.array(slopes);o=ops.array(origin)
    k=ops.unit(ops.stack([s[:,0],s[:,1],s[:,0]*0+1]))
    return Rays(o[None,:]+s[:,0,None]*0,k,pupil_xy_mm=s,opl_mm=s[:,0]*0)


def aim_fixed_pupil(system,origin_mm,target_xy_mm,pupil_z_mm,*,overrides=None,initial=None,tolerance_mm=2e-9,max_iterations=12):
    """2D shooting to a fixed physical/virtual exit-pupil plane, vectorized over rays.

    Ignore hard apertures only while finding the geometric root; the returned
    validity is from a final trace with every aperture enforced.
    """
    targets=np.asarray(target_xy_mm,dtype=float);origin=np.asarray(origin_mm,dtype=float)
    if targets.ndim!=2 or targets.shape[1]!=2 or not np.isfinite(targets).all():raise ValueError('finite Nx2 pupil targets required')
    def mapping(s):
        r=trace(system,_rays(origin,s),overrides=overrides,strict=False,check_apertures=False)
        p,_=projected_pupil(r,pupil_z_mm)
        return p[:,:2],r.valid
    if initial is None:
        center=np.zeros((1,2));base,_=mapping(center);eps=1e-5
        j=np.column_stack([(mapping(center+np.eye(2)[d]*eps)[0][0]-base[0])/eps for d in range(2)])
        if abs(np.linalg.det(j))<1e-10:raise ValueError('singular pupil aiming map')
        slopes=(targets-base[0])@np.linalg.inv(j).T
    else:slopes=np.asarray(initial,dtype=float).copy()
    for iteration in range(max_iterations):
        xy,good=mapping(slopes);res=xy-targets
        if np.max(np.linalg.norm(res,axis=1))<tolerance_mm:break
        eps=2e-6
        jac=np.stack([(mapping(slopes+np.eye(2)[d]*eps)[0]-mapping(slopes-np.eye(2)[d]*eps)[0])/(2*eps) for d in range(2)],axis=2)
        det=np.linalg.det(jac)
        if np.any(abs(det)<1e-9):raise ValueError('singular pupil aiming Jacobian')
        step=np.linalg.solve(jac,res[...,None])[...,0]
        step=step/np.maximum(1,np.linalg.norm(step,axis=1)/.1)[:,None]
        slopes-=step
    xy,good=mapping(slopes);err=np.linalg.norm(xy-targets,axis=1)
    if np.any(err>tolerance_mm) or not good.all():raise ValueError('pupil aiming did not converge')
    final=trace(system,_rays(origin,slopes),overrides=overrides,strict=False)
    return {'slopes':slopes,'valid':final.valid,'error_mm':err,'iterations':iteration+1,'result':final}


def fixed_grid_wavefront(system,origin_mm,target_xy_mm,pupil_z_mm,reference_center_mm,*,overrides=None,backend='numpy',initial=None,remove=('piston',),reference_mode='sphere_intersection',reference_radius_mm=None):
    """Re-aim every evaluation to the same exit-plane targets and fixed sphere.

    Torch carries the implicit first derivative of the 2D aiming root. Numerical
    aiming/Jacobian are detached; final rays include their parameter dependence.
    """
    if set(remove)-{'piston','tilt','defocus'}:raise ValueError('unknown removed wavefront term')
    if reference_radius_mm is not None:
        if isinstance(reference_radius_mm,bool) or not isinstance(reference_radius_mm,(int,float,np.integer,np.floating)) or not np.isfinite(reference_radius_mm) or reference_radius_mm<=0:
            raise ValueError('explicit reference sphere radius must be a positive finite mm scalar')
        if reference_mode!='sphere_intersection':raise ValueError('explicit sphere radius requires sphere_intersection mode')
    numeric={k:{p:(v.detach().numpy() if hasattr(v,'detach') else v) for p,v in d.items()} for k,d in (overrides or {}).items()}
    aim=aim_fixed_pupil(system,origin_mm,target_xy_mm,pupil_z_mm,overrides=numeric,initial=initial)
    ops=Arrays(backend);slopes=ops.array(aim['slopes'])
    if backend=='torch':
        eps=2e-6;columns=[]
        for d in range(2):
            states=[]
            for sign in [1,-1]:
                r=trace(system,_rays(origin_mm,aim['slopes']+np.eye(2)[d]*eps*sign),overrides=numeric,strict=False,check_apertures=False)
                states.append(projected_pupil(r,pupil_z_mm)[0][:,:2])
            columns.append((states[0]-states[1])/(2*eps))
        jac=ops.array(np.stack(columns,axis=2))
        r=trace(system,_rays(origin_mm,slopes,backend),backend=backend,overrides=overrides,strict=False,check_apertures=False)
        residual=projected_pupil(r,pupil_z_mm)[0][:,:2]-ops.array(target_xy_mm)
        slopes=slopes-ops.xp.linalg.solve(jac,residual[:,:,None])[:,:,0]
    r=trace(system,_rays(origin_mm,slopes,backend),backend=backend,overrides=overrides,strict=False)
    p,length=projected_pupil(r,pupil_z_mm);c=ops.array(reference_center_mm)
    chief_index=int(np.argmin(np.linalg.norm(np.asarray(target_xy_mm),axis=1)))
    if reference_mode=='sphere_intersection':
        # Exact signed ray intersection with a fixed reference sphere. Select
        # the near exit-pupil root with a cancellation-resistant quadratic.
        pc=ops.array([*np.asarray(target_xy_mm)[chief_index],pupil_z_mm])
        radius2=ops.sum((pc-c)**2) if reference_radius_mm is None else ops.array(float(reference_radius_mm)**2)
        delta=p-c;b=ops.sum(delta*r.direction);q=ops.sum(delta*delta)-radius2
        if bool(ops.xp.any(b>=0)):raise ValueError('sphere_intersection requires a converging reference sphere ahead of pupil rays')
        disc=b*b-q
        if bool(ops.xp.any(disc<=0)):raise ValueError('ray misses reference sphere')
        t=q/(-b+ops.xp.sqrt(disc))
        phase=length+r.output_index*t
    elif reference_mode=='exit_plane_eikonal':
        phase=length+r.output_index*ops.xp.sqrt(ops.sum((p-c)**2))
    else:raise ValueError('unknown reference wavefront mode')
    wave=(phase-phase[chief_index])*1e6
    valid=aim['valid'];w=ops.array(valid.astype(float))
    if not valid.any():raise ValueError('no valid pupil samples')
    xy=ops.array(target_xy_mm);columns=[]
    if 'piston' in remove:columns.append(xy[:,0]*0+1)
    if 'tilt' in remove:columns.extend([xy[:,0],xy[:,1]])
    if 'defocus' in remove:columns.append(xy[:,0]**2+xy[:,1]**2)
    removed=[]
    if columns:
        matrix=ops.stack(columns)
        if backend=='numpy':coeff=np.linalg.lstsq(matrix[valid],wave[valid],rcond=None)[0]
        else:coeff=ops.xp.linalg.lstsq(matrix[valid],wave[valid,None]).solution[:,0]
        wave=wave-matrix@coeff;removed=ops.numpy(coeff).tolist()
    arr=ops.numpy(wave);values=arr[valid]
    return {'opd_nm':wave,'valid':r.valid,'weight':r.weight,'pupil_xy_mm':ops.array(target_xy_mm),'result':r,
        'rms_nm':float(np.sqrt(np.mean(values**2))),'pv_nm':float(np.ptp(values)),
        'reference':{'pupil_z_mm':float(pupil_z_mm),'sphere_center_mm':list(reference_center_mm),'sign':'converging',
        'mode':reference_mode,
        'opd_definition':'ray OPL minus reference chief OPL on the declared reference sphere',
        'sphere_radius_mm':None if reference_mode!='sphere_intersection' else float(np.sqrt(ops.numpy(radius2))),
        'sphere_radius_source':None if reference_mode!='sphere_intersection' else ('through declared chief pupil point' if reference_radius_mm is None else 'explicit fixed radius'),
        'chief_pupil_index':chief_index,'chief_reference_opl_mm':float(ops.numpy(phase[chief_index])),
        'removed_terms':list(remove),'removed_coefficients':removed,'units':'nm','pupil_coordinates':'fixed actual exit-plane coordinates'},
        'aiming_slopes':aim['slopes'],'aiming_max_error_mm':float(aim['error_mm'].max())}
