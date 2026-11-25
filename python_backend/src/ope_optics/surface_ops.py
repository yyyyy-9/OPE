"""Shared surface mathematics for ordered and nearest-intersection scheduling.
Default rotational profile and implicit derivative are the frozen sequential implementation.
"""
def sag_gradient(x,y,curvature,conic,coeff,ops):
    q=x*x+y*y;disc=1-(1+conic)*curvature*curvature*q
    sq=ops.xp.sqrt(ops.clip(disc,1e-30,float('inf')))
    z=curvature*q/(1+sq);slope=curvature/sq
    for j,a in enumerate(coeff):
        power=j+2
        z=z+a*q**power
        slope=slope+2*power*a*q**(power-1)
    return z,x*slope,y*slope,disc>1e-14


def inside(x,y,ap):
    if ap.shape=='unbounded': return (x*x+y*y)>=0
    if ap.shape=='rectangle': return (abs(x)<=ap.width_mm/2)&(abs(y)<=ap.height_mm/2)
    q=(2*x/ap.width_mm)**2+(2*y/ap.height_mm)**2
    out=q<=1
    if ap.shape=='annular':out=out&((x*x+y*y)>=(ap.inner_mm/2)**2)
    return out


def conic_candidates(o,k,c,conic,ops):
    """Exact implicit conic roots shared by ordered and finite hit policies."""
    aa=c*(k[:,0]**2+k[:,1]**2+(1+conic)*k[:,2]**2)
    bb=2*(c*(o[:,0]*k[:,0]+o[:,1]*k[:,1]+(1+conic)*o[:,2]*k[:,2])-k[:,2])
    cc=c*(o[:,0]**2+o[:,1]**2+(1+conic)*o[:,2]**2)-2*o[:,2]
    disc=bb*bb-4*aa*cc
    root=ops.xp.sqrt(ops.clip(disc,0.,float('inf')))
    q=-.5*(bb+ops.xp.where(bb>=0,root,-root))
    safe_a=ops.xp.where(abs(aa)>1e-30,aa,aa*0+1)
    safe_b=ops.xp.where(abs(bb)>1e-30,bb,bb*0+1)
    safe_q=ops.xp.where(abs(q)>1e-30,q,q*0+1)
    return [ops.xp.where(abs(aa)>1e-30,q/safe_a,-cc/safe_b),cc/safe_q],disc


def _intersection(o,k,c,conic,a,ops):
    def residual(t):
        p=o+t[:,None]*k
        z,gx,gy,real=sag_gradient(p[:,0],p[:,1],c,conic,a,ops)
        ft=k[:,2]-gx*k[:,0]-gy*k[:,1]
        return p[:,2]-z,ft,real
    # Solve only the local graph z=sag(x,y), never a hidden rear spherical branch.
    with ops.no_grad():
        kz=ops.xp.where(abs(k[:,2])>1e-12,k[:,2],k[:,2]*0+1)
        plane=-o[:,2]/kz
        # At high NA a vertex-plane intercept can lie outside the conic's real
        # sag domain although the ray hits the curved face. Seed from the exact
        # implicit conic, then refine the full asphere. Select its front sag
        # branch explicitly; the opposite quadratic root is not this surface.
        candidates,disc=conic_candidates(o,k,c,conic,ops)
        t=plane;best=plane*0+float('inf')
        for candidate in candidates:
            point=o+candidate[:,None]*k
            base,_,_,real=sag_gradient(point[:,0],point[:,1],c,conic,(),ops)
            front=abs(point[:,2]-base)<1e-8
            usable=(disc>=0)&(candidate>1e-9)&front&real&ops.xp.isfinite(candidate)
            use=usable&(candidate<best)
            t=ops.xp.where(use,candidate,t);best=ops.xp.where(use,candidate,best)
        for _ in range(64):
            f,ft,real=residual(t)
            safe=ops.xp.where(abs(ft)>1e-12,ft,ft*0+1)
            step=ops.clip(f/safe,-1000.,1000.)
            t=t-step
            if bool(ops.xp.all(abs(step)<2e-12)):break
        f,ft,real=residual(t)
        good=(t>1e-9)&(abs(f)<1e-9)&(abs(ft)>1e-10)&real&ops.xp.isfinite(t)
    # On-shell correction: dt/dtheta=-F_theta/F_t. No Newton history in graph.
    t=ops.detach(t)
    f,ft,_=residual(t)
    safe=ops.xp.where(good,ft,ft*0+1)
    t=t-ops.xp.where(good,f/safe,f*0)
    t=ops.xp.where(good,t,t*0)
    p=o+t[:,None]*k
    _,gx,gy,_=sag_gradient(p[:,0],p[:,1],c,conic,a,ops)
    normal=ops.unit(ops.stack([-gx,-gy,gx*0+1]))
    return p,t,normal,good
