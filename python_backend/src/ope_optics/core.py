"""Vectorized finite-surface sequential tracing with first-order implicit gradients.

Only the ordered surface loop is in Python. Rays are processed in array batches.
Hard clipping/TIR are discrete events; gradients apply to fixed surviving paths.
"""
from dataclasses import dataclass
import numpy as np
from .arrays import Arrays
from .models import rotation_xyz
from .phase import evaluate_phase


@dataclass
class TraceResult:
    position_mm: object
    direction: object
    opl_mm: object
    weight: object
    valid: object
    status: object  # 0 live, 1 clipped, 2 invalid intersection, 3 TIR, 4 evanescent phase
    pupil_xy_mm: object
    output_index: float
    history: tuple
    backend: str


from .surface_ops import sag_gradient,inside,_intersection
from .interactions import snell,reflect,advance_opl


def trace(system,rays,*,backend='numpy',overrides=None,history=False,strict=True,check_apertures=True,intersection=None):
    """Trace an explicit ordered prescription; no paraxial or unsupported fallback.

    overrides: surface id -> origin_mm / curvature_mm_inv / conic / asphere /
    phase_coeff_nm. Torch CPU float64 tensors retain autograd links.
    strict raises on failed intersections, TIR and evanescence of live paths.
    Clipped rays keep a zero weight and their original pupil label.
    """
    ops=Arrays(backend);xp=ops.xp;overrides=overrides or {}
    ids={s.id for s in system.surfaces}
    if set(overrides)-ids:raise ValueError('override refers to unknown surface')
    o=ops.array(rays.position_mm);k=ops.array(rays.direction)
    if o.ndim!=2 or o.shape[1]!=3 or k.shape!=o.shape or len(o)==0:raise ValueError('nonempty matching Nx3 rays required')
    if not bool(xp.all(xp.isfinite(o))) or not bool(xp.all(xp.isfinite(k))) or not bool(xp.all(ops.sum(k*k)>0)):
        raise ValueError('invalid input rays')
    k=ops.unit(k);count=len(o)
    w=ops.array(np.ones(count) if rays.weight is None else rays.weight)
    opl=ops.array(np.zeros(count) if rays.opl_mm is None else rays.opl_mm)
    pupil=ops.array(ops.detach(o[:,:2]) if rays.pupil_xy_mm is None else rays.pupil_xy_mm)
    if w.shape!=(count,) or opl.shape!=(count,) or pupil.shape!=(count,2) or not bool(xp.all(xp.isfinite(w))) or not bool(xp.all(w>=0)) or not bool(xp.all(xp.isfinite(opl))) or not bool(xp.all(xp.isfinite(pupil))):
        raise ValueError('invalid weights, path lengths or pupil labels')
    live=w>0;status=w*0;records=[]
    for s in system.surfaces:
        opts=overrides.get(s.id,{})
        if set(opts)-{'origin_mm','curvature_mm_inv','conic','asphere','phase_coeff_nm'}:
            raise ValueError('unsupported differentiable parameter')
        if s.kind not in ('refract','mirror') and set(opts)&{'curvature_mm_inv','conic','asphere'}:
            raise ValueError('planar functional surfaces do not accept shape overrides')
        if s.kind!='phase' and 'phase_coeff_nm' in opts:
            raise ValueError('phase coefficients require a phase surface')
        origin=ops.array(opts.get('origin_mm',s.origin_mm));rot=ops.array(rotation_xyz(s.rotation_deg))
        c=ops.array(opts.get('curvature_mm_inv',0. if s.radius_mm==0 else 1/s.radius_mm))
        conic=ops.array(opts.get('conic',s.conic));a=ops.array(opts.get('asphere',s.asphere))
        if origin.shape!=(3,) or c.ndim or conic.ndim or a.ndim!=1:raise ValueError('invalid parameter shape')
        for v in (origin,c,conic,a):
            if not bool(xp.all(xp.isfinite(v))):raise ValueError('nonfinite surface override')
        lo=(o-origin)@rot;lk=k@rot
        if s.kind=='reference':
            # A signed extrapolation/constraint plane, not a physical propagation step.
            # Keep the ray's physical position and OPL for the next real interface.
            good=abs(lk[:,2])>1e-12
            safe=xp.where(good,lk[:,2],lk[:,2]*0+1)
            t=-lo[:,2]/safe
            p=lo+t[:,None]*lk
            failed=live&~good
            if strict and bool(xp.any(failed)):raise ValueError('grazing reference plane at '+s.id)
            status=xp.where(failed,status*0+2,status);live=live&good
            hit=inside(p[:,0],p[:,1],s.aperture) if check_apertures else good
            status=xp.where(live&~hit,status*0+1,status);live=live&hit
            if history:records.append({'id':s.id,'position_mm':p@rot.T+origin,'direction':k,
                'opl_mm':opl+s.n_before*t,'valid':live,'virtual':True})
            continue
        if intersection is None:
            p,t,n,good=_intersection(lo,lk,c,conic,a,ops)
        else:
            p,t,n,good=intersection(s,lo,lk,c,conic,a,ops)
        failed=live&~good
        if strict and bool(xp.any(failed)): raise ValueError('invalid or grazing intersection at '+s.id)
        status=xp.where(failed,status*0+2,status);live=live&good
        hit=inside(p[:,0],p[:,1],s.aperture) if check_apertures else good
        if s.kind=='block' and check_apertures:hit=~hit
        status=xp.where(live&~hit,status*0+1,status);live=live&hit
        opl=advance_opl(opl,s.n_before,t)
        if s.kind=='refract':
            transmitted,tir=snell(lk,n,s.n_before,s.n_after,ops,tir_epsilon=1e-14)
            if strict and bool(xp.any(live&tir)):raise ValueError('total internal reflection at '+s.id)
            status=xp.where(live&tir,status*0+3,status);live=live&~tir
            lk=transmitted
        elif s.kind=='mirror':
            lk=reflect(lk,n,ops)
        elif s.kind=='grating':
            from .interactions import grating_batch
            phi=np.deg2rad(s.groove_angle_deg)
            lk,propagating=grating_batch(lk,n,[np.cos(phi),np.sin(phi),0.],system.wavelength_nm,s.grooves_mm,s.order,s.n_before,ops,index_out=s.n_after,transmitted=s.grating_mode=='transmission')
            if strict and bool(xp.any(live&~propagating)):raise ValueError('nonpropagating grating order at '+s.id)
            status=xp.where(live&~propagating,status*0+5,status);live=live&propagating
        elif s.kind=='phase':
            coeff=ops.array(opts.get('phase_coeff_nm',s.phase_coeff_nm or (0.,)*8))
            if coeff.shape!=(8,) or not bool(xp.all(xp.isfinite(coeff))):raise ValueError('eight finite phase coefficients required')
            phase,gx,gy=evaluate_phase(p[:,0],p[:,1],coeff,s.phase_radius_mm,ops)
            opl=opl+phase
            px=s.n_before*lk[:,0]+gx;py=s.n_before*lk[:,1]+gy
            disc=s.n_before**2-px*px-py*py;ev=disc<=1e-14
            if strict and bool(xp.any(live&ev)):raise ValueError('evanescent phase gradient at '+s.id)
            status=xp.where(live&ev,status*0+4,status);live=live&~ev
            sign=xp.where(lk[:,2]>=0,lk[:,2]*0+1,lk[:,2]*0-1)
            lk=ops.stack([px,py,sign*xp.sqrt(ops.clip(disc,1e-30,float('inf')))]) / s.n_before
        o=p@rot.T+origin;k=lk@rot.T
        if history:records.append({'id':s.id,'position_mm':o,'direction':k,'opl_mm':opl,'valid':live})
    w=xp.where(live,w,w*0)
    return TraceResult(o,k,opl,w,live,status,pupil,system.surfaces[-1].n_after,tuple(records),backend)
