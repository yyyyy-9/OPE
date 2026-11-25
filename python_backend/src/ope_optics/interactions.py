"""Shared direction, power and path operators; branch scheduling lives elsewhere."""
import numpy as np
from .arrays import Arrays

def advance_opl(opl,index,distance):return opl+index*distance

def reflect(direction,normal,ops):return direction-2*ops.sum(direction*normal,keep=True)*normal

def snell(direction,normal,n1,n2,ops,*,tir_epsilon=0.):
    xp=ops.xp;normal=xp.where(ops.sum(direction*normal,keep=True)>0,-normal,normal)
    ci=-ops.sum(direction*normal,keep=True);eta=n1/n2
    if hasattr(eta,'ndim')and eta.ndim==1:eta=eta[:,None]
    disc=1-eta*eta*(1-ci*ci);tir=disc[:,0]<=tir_epsilon
    transmitted=ops.unit(eta*direction+(eta*ci-xp.sqrt(ops.clip(disc,1e-30,float('inf'))))*normal)
    return transmitted,tir

def fresnel(direction,normal,n1,n2,ops=None):
    ops=ops or Arrays('numpy');xp=ops.xp;ci=abs(ops.sum(direction*normal,keep=True));ci=ops.clip(ci,0,1)
    eta=n1/n2
    if hasattr(eta,'ndim')and eta.ndim==1:eta=eta[:,None]
    s2=eta*eta*(1-ci*ci);tir=s2[:,0]>1;ct=xp.sqrt(ops.clip(1-s2,0,float('inf')))
    a=n1;b=n2
    if hasattr(a,'ndim')and a.ndim==1:a=a[:,None]
    if hasattr(b,'ndim')and b.ndim==1:b=b[:,None]
    ds=a*ci+b*ct;dp=b*ci+a*ct;safe=lambda x:xp.where(abs(x)>1e-30,x,x*0+1)
    rs=(a*ci-b*ct)/safe(ds);rp=(b*ci-a*ct)/safe(dp);R=ops.clip((rs*rs+rp*rp)[:,0]/2,0,1);R=xp.where(tir,R*0+1,R)
    transmitted,_=snell(direction,normal,n1,n2,ops)
    equal=abs(a-b)<1e-14
    R=xp.where(equal[:,0] if hasattr(equal,'ndim') and equal.ndim else equal,R*0,R)
    transmitted=xp.where(equal,direction,transmitted)
    return R,1-R,tir,transmitted

def grating(direction,normal,groove,lambda_nm,density,order):
    n=np.asarray(normal);v=np.asarray(groove);u=np.cross(v,n);u/=np.linalg.norm(u);k=np.asarray(direction)
    ku=float(k@u)+order*lambda_nm*1e-6*density;kv=float(k@v);disc=1-ku*ku-kv*kv
    if disc< -1e-12:return None
    out=ku*u+kv*v+(-1 if k@n>0 else 1)*np.sqrt(max(0,disc))*n
    return out/np.linalg.norm(out)

def grating_batch(direction,normal,groove,lambda_nm,density,order,index,ops,*,index_out=None,transmitted=False):
    """Grating tangential wavevector shift, reflected or transmitted order.

    Groove vectors are projected into the local tangent plane. Direction only:
    no efficiency or coherent-field assignment is implied by this operation.
    """
    xp=ops.xp;groove=ops.array(groove)+direction*0
    v=ops.unit(groove-ops.sum(groove*normal,keep=True)*normal)
    cross=xp.linalg.cross if ops.torch else np.cross
    u=ops.unit(cross(v,normal))
    ku=ops.sum(direction*u,keep=True)+order*lambda_nm*1e-6*density/index
    kv=ops.sum(direction*v,keep=True);disc=1-ku*ku-kv*kv
    sign=xp.where(ops.sum(direction*normal,keep=True)>0,direction[:,:1]*0-1,direction[:,:1]*0+1)
    if transmitted:
        if index_out is None:raise ValueError('Transmission grating needs the output index')
        ku=ku*index/index_out;kv=kv*index/index_out;disc=1-ku*ku-kv*kv
        sign=-sign
    out=ops.unit(ku*u+kv*v+sign*xp.sqrt(ops.clip(disc,0.,float('inf')))*normal)
    return out,disc[:,0]>=-1e-12


def transmitted_grating(direction,normal,groove,lambda_nm,density,order,n1,n2):
    out,valid=grating_batch(np.asarray(direction)[None,:],np.asarray(normal)[None,:],groove,lambda_nm,density,order,n1,Arrays('numpy'),index_out=n2,transmitted=True)
    return out[0]if valid[0]else None

def airy(lambda_nm,direction,normal,p,index=1.):
    ci=min(1.,abs(float(np.asarray(direction)@normal)));s2=(index/p['gap_index'])**2*max(0.,1-ci*ci);theta=np.arccos(ci)
    if s2>1:return dict(T=0.,airy=0.,reflected=1.,loss=0.,theta_external_deg=float(np.rad2deg(theta)),theta_gap_deg=None,cycles=None,no_gap_mode=True)
    cg=np.sqrt(max(0.,1-s2));cycles=2*p['gap_index']*p['gap_mm']*cg/(lambda_nm*1e-6)
    phase=np.pi*(cycles-np.floor(cycles+.5))+p['phase_rad']/2;coefficient=4*p['reflectivity']/(1-p['reflectivity'])**2
    value=1/(1+coefficient*np.sin(phase)**2);T=value*p['transmission_factor']
    return dict(T=float(T),airy=float(value),reflected=float(1-value),loss=float(value*(1-p['transmission_factor'])),theta_external_deg=float(np.rad2deg(theta)),theta_gap_deg=float(np.rad2deg(np.arccos(cg))),cycles=float(cycles),no_gap_mode=False)
