"""Finite bounds/root policy around the common sag and normal operators.

Ordered tracing may intersect a virtual extension. Nearest-hit tracing must
instead find the first positive root on the finite physical graph.
"""
import math
import numpy as np
from numpy.polynomial import Polynomial as Poly
from .arrays import Arrays
from .surface_ops import sag_gradient,conic_candidates

OPS=Arrays('numpy')

def finite_hit(p,k,f,R,K,profile,diameter,a=(),rectangle=None):
    from .scene import EPS,Hit,bounds,quadratic
    o=(p-f['p'])@f['r'];d=k@f['r'];half=diameter/2
    ix=[0] if profile=='cylinder_u' else [1] if profile=='cylinder_v' else [0,1]
    c=0. if R==0 else 1/R
    def evaluate(t):
        q=o+t*d;x=q[0] if 0 in ix else 0.;y=q[1] if 1 in ix else 0.
        z,gx,gy,real=sag_gradient(x,y,c,K,a,OPS)
        if not real or abs(q[2]-z)>2e-8:return None
        inside=(abs(q[0])<=rectangle[0]/2+EPS and abs(q[1])<=rectangle[1]/2+EPS) if rectangle else q[0]**2+q[1]**2<=half*half+EPS
        if not inside:return None
        n=np.array([-gx if 0 in ix else 0.,-gy if 1 in ix else 0.,1.]);n=f['r']@(n/np.linalg.norm(n))
        return Hit(float(t),p+t*k,n)
    if not any(a):
        origin=o.copy();direction=d.copy()
        for j in (0,1):
            if j not in ix:origin[j]=0.;direction[j]=0.
        candidates,disc=conic_candidates(origin[None,:],direction[None,:],c,K,OPS)
        if disc[0]<0:return None
        for t in sorted(float(v[0])for v in candidates):
            if t>EPS:
                hit=evaluate(t)
                if hit:return hit
        return None
    # Bound the line by the finite transverse aperture and the sag interval.
    widths=rectangle or [diameter,diameter];qmax=sum((widths[j]/2)**2 for j in ix) if rectangle else half*half
    lo,hi=bounds(qmax,R,K,a);lower=EPS;upper=math.inf
    for j,(v0,v1) in enumerate([(-widths[0]/2,widths[0]/2),(-widths[1]/2,widths[1]/2),(lo,hi)]):
        if abs(d[j])<1e-20:
            if not v0-EPS<=o[j]<=v1+EPS:return None
        else:
            x,y=sorted(((v0-o[j])/d[j],(v1-o[j])/d[j]));lower=max(lower,x-EPS);upper=min(upper,y+EPS)
    if upper<lower or not math.isfinite(upper):return None
    mid=(upper+lower)/2;span=max((upper-lower)/2,1e-12)
    xyz=[Poly([o[j]+d[j]*mid,d[j]*span])for j in range(3)]
    q=sum((xyz[j]*xyz[j]for j in ix),Poly([0.]));correction=Poly([0.])
    for j,v in enumerate(a):
        if v:correction+=v*q**(j+2)
    w=xyz[2]-correction
    implicit=q+(1+K)*w*w-2*R*w if R else w
    coef=implicit.coef;scale=max(abs(coef))
    if not scale:return None
    roots=Poly(coef/scale).trim(tol=1e-16).roots()
    for root in sorted(float(z.real)for z in roots if abs(z.imag)<1e-7 and -1-1e-7<=z.real<=1+1e-7):
        t=mid+span*root
        # Refine the graph, retaining the polynomial's isolated finite root.
        for _ in range(8):
            q0=o+t*d;x=q0[0] if 0 in ix else 0.;y=q0[1] if 1 in ix else 0.
            z,gx,gy,real=sag_gradient(x,y,c,K,a,OPS);den=d[2]-gx*(d[0] if 0 in ix else 0)-gy*(d[1] if 1 in ix else 0)
            if not real or abs(den)<1e-13:break
            dt=(q0[2]-z)/den;t-=dt
            if abs(dt)<1e-12:break
        if t>=lower-EPS and t<=upper+EPS and t>EPS:
            hit=evaluate(t)
            if hit:return hit
    return None
