"""Intersection policies for forward, coincident and signed sequential steps."""
import numpy as np


def _signed_curved_intersection(lo,lk,c,conic,a,ops):
    from .surface_ops import _intersection,sag_gradient
    xp=ops.xp
    pf,tf,nf,gf=_intersection(lo,lk,c,conic,a,ops)
    pb,tb_pos,nb,gb=_intersection(lo,-lk,c,conic,a,ops)
    tb=-tb_pos
    # Check small |t| <= 1e-6 where vertex/sag separation starts near zero.
    z0,_,_,real0=sag_gradient(lo[:,0],lo[:,1],c,conic,a,ops)
    kz=xp.where(abs(lk[:,2])>1e-12,lk[:,2],lk[:,2]*0+1)
    t0=xp.where(abs(lk[:,2])>1e-12,(z0-lo[:,2])/kz,lo[:,2]*0)
    for _ in range(8):
        pz=lo+t0[:,None]*lk
        zz,gx,gy,rz=sag_gradient(pz[:,0],pz[:,1],c,conic,a,ops)
        ft=lk[:,2]-gx*lk[:,0]-gy*lk[:,1]
        safe=xp.where(abs(ft)>1e-12,ft,ft*0+1)
        t0=t0-(pz[:,2]-zz)/safe
    p0=lo+t0[:,None]*lk
    zz,gx0,gy0,r0=sag_gradient(p0[:,0],p0[:,1],c,conic,a,ops)
    ft0=lk[:,2]-gx0*lk[:,0]-gy0*lk[:,1]
    gz=(abs(t0)<=1e-4)&r0&(abs(p0[:,2]-zz)<1e-9)&(abs(ft0)>1e-10)&xp.isfinite(t0)
    n0=ops.unit(ops.stack([-gx0,-gy0,gx0*0+1]))
    pick_b=gb&(~gf|(abs(tb)<abs(tf)))
    best_t=xp.where(pick_b,tb,tf)
    best_p=xp.where(pick_b[:,None],pb,pf)
    best_n=xp.where(pick_b[:,None],nb,nf)
    best_g=gf|gb
    pick_z=gz&(~best_g|(abs(t0)<abs(best_t)))
    return xp.where(pick_z[:,None],p0,best_p),xp.where(pick_z,t0,best_t),xp.where(pick_z[:,None],n0,best_n),best_g|gz


def _project_profile(lo, lk, profile, ops):
    if profile == 'cylinder_u':
        z0 = lo[:, 0] * 0
        return ops.stack([lo[:, 0], z0, lo[:, 2]]), ops.stack([lk[:, 0], lk[:, 0] * 0, lk[:, 2]])
    if profile == 'cylinder_v':
        z0 = lo[:, 1] * 0
        return ops.stack([z0, lo[:, 1], lo[:, 2]]), ops.stack([lk[:, 1] * 0, lk[:, 1], lk[:, 2]])
    return lo, lk


def trace_sequential_system(system, rays, *, virtual_ids=(), backend='numpy', history=True,
                            strict=False, check_apertures=True, overrides=None):
    """Select allowed distances. All rays share core.trace's validation, physics and OPL."""
    from .core import trace
    from .surface_ops import _intersection, sag_gradient
    from .surface_primitives import has_freeform_terms, intersect_general_surface
    virtual = set(virtual_ids)
    if virtual.difference(face.id for face in system.surfaces if face.kind != 'reference'):
        raise ValueError('Virtual propagation must name an active physical surface')
    touching = set()
    cylindrical = {face.id for face in system.surfaces if getattr(face, 'profile', 'conic') in ('cylinder_u', 'cylinder_v')}
    freeform = {face.id for face in system.surfaces if has_freeform_terms(face)}
    previous = None
    for face in system.surfaces:
        if face.kind == 'reference':
            continue
        origin = (overrides or {}).get(face.id, {}).get('origin_mm', face.origin_mm)
        if hasattr(origin, 'detach'):
            origin = origin.detach().cpu().numpy()
        origin = np.asarray(origin)
        if previous is not None and np.linalg.norm(origin - previous) < 1e-6:
            touching.add(face.id)
        previous = origin

    def intersect(face, lo, lk, c, conic, a, ops):
        signed = face.id in virtual
        prof = getattr(face, 'profile', 'conic')
        if face.id in freeform:
            z_rad = float(getattr(face, 'zernike_radius_mm', 0.0) or max(face.aperture.width_mm, face.aperture.height_mm) * 0.5)
            return intersect_general_surface(
                lo, lk, c, conic, a,
                profile=prof,
                zernike_coeff_mm=getattr(face, 'zernike_coeff_mm', ()),
                zernike_radius_mm=z_rad,
                zernike_indexing=getattr(face, 'zernike_indexing', 'fringe'),
                grid_sag=getattr(face, 'grid_sag', None),
                signed=signed,
                touching=(face.id in touching),
                ops=ops,
            )
        lo_p, lk_p = _project_profile(lo, lk, prof, ops)
        if not signed and face.id not in touching:
            _, t, normal, good = _intersection(lo_p, lk_p, c, conic, a, ops)
            return lo + t[:, None] * lk, t, normal, good
        xp = ops.xp
        if float(ops.detach(c)) == 0 and not len(a) and not getattr(c, 'requires_grad', False):
            good = abs(lk[:, 2]) > 1e-12
            t = -lo[:, 2] / xp.where(good, lk[:, 2], lk[:, 2]*0+1)
            normal = ops.stack([t*0, t*0, t*0+1])
            return lo+t[:, None]*lk, t, normal, good & xp.isfinite(t) & (signed | (t >= -1e-9))
        if signed:
            _, t, normal, good = _signed_curved_intersection(lo_p, lk_p, c, conic, a, ops)
            return lo + t[:, None] * lk, t, normal, good
        _, t, normal, good = _intersection(lo_p, lk_p, c, conic, a, ops)
        p = lo + t[:, None] * lk
        z, gx, gy, real = sag_gradient(lo_p[:, 0], lo_p[:, 1], c, conic, a, ops)
        at_surface = ~good & real & (abs(lo[:, 2]-z) <= 1e-7) & (abs(lk_p[:, 2]-gx*lk_p[:, 0]-gy*lk_p[:, 1]) > 1e-10)
        local_normal = ops.unit(ops.stack([-gx, -gy, gx*0+1]))
        return (xp.where(at_surface[:, None], lo, p), xp.where(at_surface, t*0, t),
                xp.where(at_surface[:, None], local_normal, normal), good | at_surface)

    if any(face.kind == 'phase' and len(face.phase_coeff_nm) not in (0, 8) for face in system.surfaces) and not overrides:
        from .wavefront_compensation import trace_general_phase_system
        return trace_general_phase_system(
            system, rays, virtual_ids=virtual_ids, backend=backend,
            history=history, strict=strict, check_apertures=check_apertures,
        )

    result = trace(system, rays, backend=backend, overrides=overrides, history=history,
                   strict=strict, check_apertures=check_apertures,
                   intersection=intersect if (virtual or touching or cylindrical or freeform) else None)
    for record in result.history:
        if record['id'] in virtual:
            record['virtual_step'] = True
    return result
