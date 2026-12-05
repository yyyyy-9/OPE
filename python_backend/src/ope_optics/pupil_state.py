"""Physical pupil sampling shared by sequential performance observables.

One aimed state carries positions, directions, media, OPL and the valid mask.
Observables consume this state instead of recreating independent optical models.
No changes to the verified surface/Snell/OPL operators are made here.
"""
from dataclasses import dataclass
import numpy as np
from .arrays import Arrays
from .models import Rays,System,rotation_xyz
from .core import trace
from .analysis import aim_fixed_pupil,paraxial_pupils,projected_pupil
from .workflow import sample_grid
from .conventions import NUMERICS,SCALE


class PupilAimingError(ValueError):
    """A numerical aiming failure, kept separate from physical vignetting."""
    def __init__(self,message,targets,failed,errors=None):
        indices=np.flatnonzero(failed)
        self.diagnostics=dict(kind='pupil_aim_failure',requested_targets=len(targets),failed_targets=len(indices),
                              failed_target_indices=indices.tolist(),
                              interpretation='Unsolved numerical pupil targets; not counted as physical vignetting or zero received power')
        if errors is not None:
            finite=np.asarray(errors)[np.isfinite(errors)]
            self.diagnostics['max_finite_aim_error_mm']=float(finite.max())if len(finite)else None
        super().__init__(f'{message}: {len(indices)}/{len(targets)} numerical targets failed; not physical vignetting')


def resolve_stop(system, source, declared=None, virtual_ids=()):
    stop = declared or limiting_aperture(system, source, virtual_ids=virtual_ids)
    if not any(s.id == stop for s in system.surfaces[:-1]):
        raise ValueError(f'Unknown or terminal aperture stop {stop!r}')
    return stop


def pupil_mask(geometric, illuminated, scope):
    if scope not in ('illuminated', 'full'):
        raise ValueError(f'Unknown pupil scope {scope!r}')
    clear = np.asarray(geometric, bool)
    return clear & illuminated if scope == 'illuminated' else clear.copy()


@dataclass
class PupilLaunch:
    rays: Rays
    chief: Rays
    geometric: np.ndarray
    illuminated: np.ndarray

    def select(self, mask):
        r = self.rays
        return Rays(r.position_mm[mask], r.direction[mask], opl_mm=r.opl_mm[mask],
                    pupil_xy_mm=r.pupil_xy_mm[mask])


def reference_distance(dp, dk, stop_radius, na_over_n, ops):
    """Distance upstream to the auxiliary plane in the receiver frame (mm)."""
    dk2 = ops.sum(ops.sum(dk*dk), axis=0)
    focus = -ops.sum(ops.sum(dp*dk), axis=0)/dk2 if dk2 > 1e-20 else float('inf')
    if abs(focus) > 5. and abs(focus) < float('inf'):
        distance = abs(focus)
    else:
        distance = max(50., stop_radius/max(na_over_n, 1e-4))
    return max(10., min(1e5, distance)), focus


def referenced_path(position, direction, opl, index, center, chief_direction, afocal, ops):
    """Eikonal at the same reference for performance, NumPy and differentiable solves."""
    delta = center - position
    if afocal:
        denom = ops.sum(direction * chief_direction)
        safe = ops.xp.where(abs(denom)>1e-12, denom, denom*0+1.)
        distance = ops.sum(delta * chief_direction)/safe
    else:
        distance = ops.xp.sqrt(ops.sum(delta*delta))
    return opl + index*distance


@dataclass
class PupilState:
    field_id:str
    field_weight:float
    wavelength_nm:float
    wavelength_weight:float
    xy_mm:np.ndarray
    grid_indices:np.ndarray
    grid_axis_mm:np.ndarray
    valid:np.ndarray
    image_position_mm:np.ndarray
    image_direction:np.ndarray
    pupil_position_mm:np.ndarray
    opl_at_pupil_mm:np.ndarray
    chief_image_mm:np.ndarray
    chief_direction:np.ndarray
    image_index:float
    reference:dict
    pupil:dict
    source_type:str
    image_normal:tuple=(0.,0.,1.)
    afocal:bool=False
    launch:PupilLaunch | None=None

    def defocus_center(self,defocus_mm=0.):
        if not defocus_mm:
            return self.chief_image_mm
        normal=np.asarray(self.image_normal,float)
        denom=float(np.dot(self.chief_direction,normal))
        if abs(denom)<=1e-12:
            raise ValueError('Grazing chief ray on image plane during defocus projection')
        # Maintain sign convention: +defocus moves downstream along optical axis when image plane is +Z or folded.
        step=defocus_mm/abs(denom)
        return self.chief_image_mm+step*self.chief_direction

    def wavefront_nm(self,defocus_mm=0.):
        """Exit-plane eikonal relative to a declared spherical or afocal planar reference."""
        center=self.defocus_center(defocus_mm)
        value=referenced_path(self.pupil_position_mm,self.image_direction,self.opl_at_pupil_mm,
                              self.image_index,center,self.chief_direction,self.afocal,Arrays('numpy'))
        if self.valid.any():value-=value[self.valid].mean()
        return value*SCALE['mm_to_nm']

    def angular_na(self):
        if not self.valid.any():return 0.
        k=self.image_direction[self.valid]
        return float(self.image_index*np.max(np.linalg.norm(np.cross(k,self.chief_direction),axis=1)))


def limiting_aperture(system,source,virtual_ids=()):
    from .sequential_trace import trace_sequential_system
    from .surface_primitives import has_freeform_terms
    needs_general=bool(virtual_ids or any(
        s.kind in('mirror','grating') or getattr(s,'profile','conic')in('cylinder_u','cylinder_v')
        or (s.kind=='phase' and len(s.phase_coeff_nm) not in (0, 8))
        or has_freeform_terms(s) or any(s.rotation_deg) or s.origin_mm[0] or s.origin_mm[1]
        for s in system.surfaces
    ))
    if source['kind']=='point' and not needs_general:
        from .analysis import limiting_surface
        return limiting_surface(system,source['position'][2])
    base=rotation_xyz(source.get('rotation',[0.,0.,0.]))
    if source['kind']=='point':
        origin=np.asarray(source['position'],float)
        k_trial=base@np.array([0.,1e-5,1.]);k_trial/=np.linalg.norm(k_trial)
    else:
        origin=np.asarray(source['position'],float)+base[:,1]*1e-4
        k_trial=base[:,2]
    trial=trace_sequential_system(system,Rays([origin],[k_trial]),virtual_ids=virtual_ids,history=True,strict=False,check_apertures=False)
    candidates=[]
    for s,h in zip(system.surfaces,trial.history):
        if s.kind in('refract','stop','mirror') and s.aperture.shape!='unbounded':
            local=(np.asarray(h['position_mm'])-np.asarray(s.origin_mm,float))@rotation_xyz(s.rotation_deg)
            candidates.append((s.aperture.width_mm/(2*max(float(np.hypot(local[0,0],local[0,1])),1e-15)),s.id))
    if not candidates:
        fallback=[s.id for s in system.surfaces if s.kind!='detector']
        if fallback:return fallback[0]
        raise ValueError('Declare an aperture stop for pupil analysis')
    return min(candidates)[1]


def _source_frame(source,field):
    base=rotation_xyz(source.get('rotation',[0.,0.,0.]))
    direction_frame=base@rotation_xyz([*field['tilt_deg'],field.get('roll_deg',0.)])
    origin=np.asarray(source['position'],float)+field['offset_mm']
    return origin,base,direction_frame


def field_axes(source,field):
    """Meridional/sagittal axes for the centered +Z image-quality model.

    Finite-object fields use the global object height vector. Collimated
    fields use the incident direction's transverse projection. On axis the
    declared convention is T=+Y and S=+X. For +Y fields the old convention is
    therefore unchanged; X and oblique fields rotate the physical basis.
    """
    origin,_,launch=_source_frame(source,field)
    radial=origin[:2]if source['kind']=='point'else launch[:2,2]
    norm=np.linalg.norm(radial)
    t=radial/norm if norm>0 else np.array([0.,1.])
    return {'tangential':t,'sagittal':np.array([t[1],-t[0]])}


def _point_illumination(source, local):
    if source.get('sampling')=='hexapolar':
        return local[:,2]>=np.cos(source['cone_half_angle_rad'])-1e-14
    return ((abs(np.arctan2(local[:,0],local[:,2]))<=source['divergence_x_mrad']*.0005)
            & (abs(np.arctan2(local[:,1],local[:,2]))<=source['divergence_y_mrad']*.0005))


def _footprint_illumination(source, xy):
    u,v=2*xy[:,0]/source['width_mm'],2*xy[:,1]/source['height_mm']
    return (abs(u)<=1)&(abs(v)<=1) if source['shape']=='rectangle' else u*u+v*v<=1


def _collimated_aim(system,source,field,targets,z,*,entrance_z_mm=None):
    origin,plane_rotation,launch_rotation=_source_frame(source,field)
    direction=launch_rotation[:,2]
    if direction[2]<=0:raise ValueError('Pupil analysis requires forward propagation; use general ray tracing for folded source frames')
    def rays(xy):
        positions=np.column_stack((xy,np.zeros(len(xy))))@plane_rotation.T+origin
        # A tilted plane wave is not isophasic on the fixed source plane.
        # Carry its incident eikonal into the same OPL state as propagation;
        # otherwise off-axis image OPD contains a spurious pupil-wide tilt.
        incident_index=system.input_index
        incident_opl=incident_index*((positions-origin)@direction)
        return Rays(positions,np.broadcast_to(direction,positions.shape).copy(),opl_mm=incident_opl)
    def mapping(xy):
        result=trace(system,rays(xy),strict=False,check_apertures=False)
        return projected_pupil(result,z)[0][:,:2],result.valid
    # Shoot toward the entrance-pupil conjugate before linearizing. At a
    # large field the source-axis ray can lie on a different/nonmonotonic
    # part of the pupil map; linearizing there can seed rays hundreds of mm
    # away even though the physical chief bundle is only ~10 mm off axis.
    seed_plane=z if entrance_z_mm is None else entrance_z_mm
    seed_frame=np.column_stack((plane_rotation[:,:2],direction))
    if abs(np.linalg.det(seed_frame))<1e-12:raise ValueError('Source plane is grazing the collimated beam')
    seed=np.linalg.solve(seed_frame,np.array([0.,0.,seed_plane])-origin)[:2][None,:]
    eps=NUMERICS['pupil_jacobian_step_mm'];center,_=mapping(seed)
    jac=np.column_stack([(mapping(seed+np.eye(2)[d]*eps)[0][0]-center[0])/eps for d in range(2)])
    if abs(np.linalg.det(jac))<1e-12:raise ValueError('Singular collimated pupil map')
    xy=seed+(targets-center[0])@np.linalg.inv(jac).T
    for _ in range(NUMERICS['pupil_aim_iterations']):
        mapped,good=mapping(xy);residual=mapped-targets
        if good.all()and np.max(np.linalg.norm(residual,axis=1))<=NUMERICS['pupil_aim_tolerance_mm']:break
        jac=np.stack([(mapping(xy+np.eye(2)[d]*eps)[0]-mapping(xy-np.eye(2)[d]*eps)[0])/(2*eps) for d in range(2)],axis=2)
        if np.any(abs(np.linalg.det(jac))<1e-12):raise ValueError('Singular collimated pupil Jacobian')
        step=np.linalg.solve(jac,residual[...,None])[...,0]
        xy-=step/np.maximum(1.,np.linalg.norm(step,axis=1)/100)[:,None]
    mapped,good=mapping(xy);error=np.linalg.norm(mapped-targets,axis=1)
    failed=~good|~np.isfinite(error)|(error>NUMERICS['pupil_aim_tolerance_mm'])
    if failed.any():raise PupilAimingError('Collimated pupil aiming did not converge',targets,failed,error)
    illuminated=_footprint_illumination(source,xy)
    return trace(system,rays(xy),strict=False),illuminated,error


def aimed_state(system,source,field,pupil,targets):
    """Aim geometrically, then enforce every surface and illumination aperture."""
    if source['kind']=='point':
        origin,_,launch=_source_frame(source,field)
        result=aim_fixed_pupil(system,origin,targets,pupil['exit_z_mm'])
        directions=np.column_stack((result['slopes'],np.ones(len(targets))))
        directions/=np.linalg.norm(directions,axis=1)[:,None]
        illuminated=_point_illumination(source,directions@launch)
        return result['result'],illuminated,result['error_mm']
    return _collimated_aim(system,source,field,np.asarray(targets),pupil['exit_z_mm'],entrance_z_mm=pupil.get('entrance_z_mm'))


def _stop_systems(system,pupil):
    at=next(i for i,s in enumerate(system.surfaces)if s.id==pupil['stop_id'])
    stop=system.surfaces[at]
    if stop.radius_mm or stop.asphere or stop.n_before!=stop.n_after or stop.aperture.shape not in('circle','annular'):
        raise ValueError('Normalized STOP sampling currently requires a planar circular/annular stop with unchanged medium')
    if at==len(system.surfaces)-1:raise ValueError('STOP must precede the image surface')
    return System(system.surfaces[:at+1],system.wavelength_nm,system.input_index),System(system.surfaces[at+1:],system.wavelength_nm,stop.n_after),stop


def aim_stop_state(system,source,field,pupil,targets,*,apertures=True):
    """Carry the actual outgoing STOP ray state into the remaining surfaces."""
    before,after,_=_stop_systems(system,pupil)
    stop_pupil={**pupil,'exit_z_mm':pupil['stop_vertex_z_mm']}
    head,illuminated,error=aimed_state(before,source,field,stop_pupil,np.asarray(targets))
    weights=head.weight if apertures else np.ones(len(targets))
    tail=trace(after,Rays(head.position_mm,head.direction,weight=weights,opl_mm=head.opl_mm,pupil_xy_mm=targets),strict=False,check_apertures=apertures)
    return tail,illuminated,error


def _aim_3d_stop(system,source,field,stop_id,targets_uv,*,virtual_ids=(),apertures=True):
    from .sequential_trace import trace_sequential_system
    at=next((i for i,s in enumerate(system.surfaces)if s.id==stop_id),None)
    if at is None:raise ValueError('declared stop surface not found')
    stop=system.surfaces[at]
    rot_stop=rotation_xyz(stop.rotation_deg);pos_stop=np.asarray(stop.origin_mm,float)
    before=System(system.surfaces[:at+1],system.wavelength_nm,system.input_index)
    v_before=tuple(v for v in virtual_ids if v in {s.id for s in before.surfaces})
    origin,plane_rotation,launch_rotation=_source_frame(source,field)
    targets=np.asarray(targets_uv,dtype=float)
    n_pts=len(targets)
    is_point=(source['kind']=='point')
    direction0=launch_rotation[:,2]

    def build_rays(param):
        if is_point:
            k_loc=np.column_stack((param,np.ones(len(param))))
            k_loc/=np.linalg.norm(k_loc,axis=1)[:,None]
            dirs=k_loc@launch_rotation.T
            pos=np.broadcast_to(origin,dirs.shape).copy()
            opl0=np.zeros(len(param))
        else:
            pos=np.column_stack((param,np.zeros(len(param))))@plane_rotation.T+origin
            dirs=np.broadcast_to(direction0,pos.shape).copy()
            opl0=system.input_index*((pos-origin)@direction0)
        return Rays(pos,dirs,opl_mm=opl0,pupil_xy_mm=targets if len(param)==n_pts else None)

    def mapping(param):
        res=trace_sequential_system(before,build_rays(param),virtual_ids=v_before,strict=False,check_apertures=False)
        uv=((np.asarray(res.position_mm)-pos_stop)@rot_stop)[:,:2]
        return uv,np.asarray(res.valid,bool)

    seed=np.zeros((1,2))
    eps=1e-4 if is_point else NUMERICS['pupil_jacobian_step_mm']
    c0,g0=mapping(seed)
    if not g0[0]:raise ValueError('Cannot trace seed ray to STOP '+stop_id)
    jac0=np.column_stack([(mapping(seed+np.eye(2)[d]*eps)[0][0]-c0[0])/eps for d in range(2)])
    if abs(np.linalg.det(jac0))<1e-12:raise ValueError('Singular 3D STOP pupil map')
    param=seed+(targets-c0[0])@np.linalg.inv(jac0).T
    for _ in range(NUMERICS['pupil_aim_iterations']+4):
        mapped,good=mapping(param);residual=mapped-targets
        if good.all() and np.max(np.linalg.norm(residual,axis=1))<=max(NUMERICS['pupil_aim_tolerance_mm'],1e-8):break
        jac=np.stack([(mapping(param+np.eye(2)[d]*eps)[0]-mapping(param-np.eye(2)[d]*eps)[0])/(2*eps) for d in range(2)],axis=2)
        det=np.linalg.det(jac)
        if np.any(abs(det)<1e-12):raise ValueError('Singular 3D STOP pupil Jacobian')
        step=np.linalg.solve(jac,residual[...,None])[...,0]
        scale_lim=0.2 if is_point else 100.
        param-=step/np.maximum(1.,np.linalg.norm(step,axis=1)/scale_lim)[:,None]
    mapped,good=mapping(param);error=np.linalg.norm(mapped-targets,axis=1)
    failed=~good|~np.isfinite(error)|(error>1e-5)
    if failed.any():raise PupilAimingError('3D STOP pupil aiming did not converge',targets,failed,error)
    launch=build_rays(param)
    illuminated=(_point_illumination(source,launch.direction@launch_rotation) if is_point
                 else _footprint_illumination(source,param))
    head=trace_sequential_system(before,launch,virtual_ids=v_before,strict=False,check_apertures=apertures)
    if at==len(system.surfaces)-1:
        return head,illuminated,error,launch
    after=System(system.surfaces[at+1:],system.wavelength_nm,stop.n_after)
    v_after=tuple(v for v in virtual_ids if v in {s.id for s in after.surfaces})
    weights=head.weight if apertures else np.ones(n_pts)
    tail=trace_sequential_system(after,Rays(head.position_mm,head.direction,weight=weights,opl_mm=head.opl_mm,pupil_xy_mm=targets),virtual_ids=v_after,strict=False,check_apertures=apertures)
    return tail,illuminated,error,launch


def _image_local_frame(surface,chief_dir_global):
    rot=rotation_xyz(surface.rotation_deg)
    u_ax=rot[:,0];v_ax=rot[:,1];n_ax=rot[:,2]
    if float(np.dot(chief_dir_global,n_ax))<0.:
        # Right-handed frame aligned with propagation: flip u or v? Keep (u, v) exact as detector u,v, and flip w only for scalar projection?
        # Wait: keep (u, v) identical to detector local (u, v), and w = -n_ax so chief_dir_local[2] > 0!
        n_ax=-n_ax
    return np.asarray(surface.origin_mm,float),np.column_stack((u_ax,v_ax,n_ax))


def sample_general_pupil_state(system,source,field,*,stop_id,grid_size,pupil_fraction,wavelength_weight=1.,pupil_sampling='normalized_stop',virtual_ids=(),afocal_hint=False,pupil_scope='illuminated'):
    at=next((i for i,s in enumerate(system.surfaces)if s.id==stop_id),None)
    if at is None:raise ValueError('declared stop surface not found')
    stop=system.surfaces[at]
    r_stop_u=stop.aperture.width_mm/2.;r_stop_v=stop.aperture.height_mm/2.;r_stop=max(r_stop_u,r_stop_v)
    targets_norm,indices,axis_norm=sample_grid(grid_size,1.0,pupil_fraction)
    targets=np.column_stack((targets_norm[:,0]*r_stop_u,targets_norm[:,1]*r_stop_v))
    result,illuminated,error,launch=_aim_3d_stop(system,source,field,stop_id,targets,virtual_ids=virtual_ids,apertures=True)
    chief,_,err_c,chief_launch=_aim_3d_stop(system,source,field,stop_id,np.zeros((1,2)),virtual_ids=virtual_ids,apertures=False)
    if not chief.valid[0]:raise ValueError('Chief ray is blocked or fails to reach image surface')
    s_img=system.surfaces[-1]
    pos_img,basis_img=_image_local_frame(s_img,np.asarray(chief.direction[0],float))
    img_pos=(np.asarray(result.position_mm,float)-pos_img)@basis_img
    img_dir=np.asarray(result.direction,float)@basis_img
    chief_pos=(np.asarray(chief.position_mm[0],float)-pos_img)@basis_img
    chief_dir=np.asarray(chief.direction[0],float)@basis_img
    chief_dir/=np.linalg.norm(chief_dir)
    valid=pupil_mask(result.valid,illuminated,pupil_scope)
    na=float(result.output_index*np.max(np.linalg.norm(np.cross(img_dir[valid],chief_dir),axis=1)))if valid.any()else 0.
    dp=img_pos[valid]-chief_pos if valid.any() else np.zeros((1,3))
    dk=img_dir[valid]-chief_dir if valid.any() else np.zeros((1,3))
    r_ref,l_focus=reference_distance(dp,dk,r_stop,na/result.output_index,Arrays('numpy'))
    spot_span=float(np.max(np.linalg.norm(dp[:,:2],axis=1)))if len(dp)else 0.
    is_afocal=bool(afocal_hint or na<2e-4 or (na<5e-3 and abs(l_focus)>5000. and spot_span>0.25*min(r_stop_u,r_stop_v)))
    if is_afocal:
        pupil_pos=img_pos.copy()
        opl_pupil=np.asarray(result.opl_mm,float).copy()
        exit_r=max(spot_span,1e-3)
        pupil_z=0.
        mode_name='afocal_exit_plane_eikonal'
    else:
        pupil_z=-r_ref
        t_back=(pupil_z-img_pos[:,2])/np.where(abs(img_dir[:,2])>1e-12,img_dir[:,2],1.)
        pupil_pos=img_pos+t_back[:,None]*img_dir
        opl_pupil=np.asarray(result.opl_mm,float)+result.output_index*t_back
        exit_r=float(np.max(np.linalg.norm((pupil_pos[valid]-chief_pos-chief_dir*(pupil_z/chief_dir[2]))[:,:2],axis=1)))if valid.any()else r_stop
        exit_r=max(exit_r,1e-6)
        mode_name='general_3d_spherical_eikonal'
    axis=axis_norm*exit_r
    xy=targets_norm*exit_r
    pupil_info=dict(stop_id=stop_id,stop_vertex_z_mm=float(stop.origin_mm[2]),entrance_z_mm=None,exit_z_mm=None if is_afocal else pupil_z,
                    exit_magnification=exit_r/max(r_stop,1e-12),exit_radius_mm=exit_r,sampling_mode=pupil_sampling,
                    general_3d=True,pupil_scope=pupil_scope,virtual_ids=list(virtual_ids),afocal=is_afocal,
                    definition='3D normalized STOP ray-aimed pupil state in local receiver frame')
    if not is_afocal and na>0:
        pupil_info['working_fnumber']=1./(2.*na)
        pupil_info['fft_orientation']=1.
    reference=dict(mode=mode_name,pupil_z_mm=pupil_info['exit_z_mm'],sphere_center_mm=chief_pos.tolist(),
                   sign='afocal planar wavefront normal to chief ray'if is_afocal else'ray OPL plus distance to converging reference center in local image frame',
                   removed_terms=['piston'],units='nm',sampling='uniform normalized 3D STOP grid',pupil_sampling=pupil_sampling,
                   chief_reference='unclipped geometric 3D STOP-center reference',
                   amplitude_assumption='uniform scalar amplitude on declared STOP quadrature',
                   aiming_method='2D damped Newton shooting to 3D STOP local frame',
                   field_axes_xy={name:ax.tolist()for name,ax in field_axes(source,field).items()},
                   aiming_max_error_mm=float(max(error.max(),err_c.max())))
    return PupilState(field['id'],field['weight'],system.wavelength_nm,wavelength_weight,xy,indices,axis,valid,
                      img_pos,img_dir,pupil_pos,opl_pupil,chief_pos,chief_dir,result.output_index,reference,pupil_info,
                      source['kind'],(0.,0.,1.),afocal=is_afocal,
                      launch=PupilLaunch(launch,chief_launch,np.asarray(result.valid,bool),illuminated))


def aim_normalized_pupil(system,source,field,pupil,coordinates):
    """Share the declared pupil convention across all sequential observables."""
    if pupil.get('general_3d'):
        at=next(i for i,s in enumerate(system.surfaces)if s.id==pupil['stop_id'])
        stop=system.surfaces[at]
        coords=np.asarray(coordinates,dtype=float)
        targets=np.column_stack((coords[:,0]*stop.aperture.width_mm/2.,coords[:,1]*stop.aperture.height_mm/2.))
        v_ids=tuple(pupil.get('virtual_ids',()))
        tail,lit,err,_=_aim_3d_stop(system,source,field,pupil['stop_id'],targets,virtual_ids=v_ids,apertures=True)
        chief,_,_,_=_aim_3d_stop(system,source,field,pupil['stop_id'],np.zeros((1,2)),virtual_ids=v_ids,apertures=False)
        pos_img,basis_img=_image_local_frame(system.surfaces[-1],np.asarray(chief.direction[0],float))
        from dataclasses import replace
        local_tail=replace(tail,position_mm=(np.asarray(tail.position_mm,float)-pos_img)@basis_img,
                           direction=np.asarray(tail.direction,float)@basis_img)
        return local_tail,lit,err
    if pupil.get('sampling_mode')=='normalized_stop':
        _,_,stop=_stop_systems(system,pupil)
        return aim_stop_state(system,source,field,pupil,np.asarray(coordinates)*stop.aperture.width_mm/2)
    return aimed_state(system,source,field,pupil,np.asarray(coordinates)*pupil['exit_radius_mm'])


def _working_fnumber(system,source,pupil):
    """On-axis geometric marginal NA of the declared STOP, not a curve fit.

    Hard apertures are not used for this ideal diffraction scale; physical
    clipping remains enforced for every integrated image-quality ray.
    """
    _,_,stop=_stop_systems(system,pupil);radius=stop.aperture.width_mm/2
    import copy
    axial=copy.deepcopy(source);axial['position']=[0.,0.,source['position'][2]];axial['rotation']=[0.,0.,0.]
    field=dict(id='diffraction_scale',offset_mm=[0.,0.,0.],tilt_deg=[0.,0.],weight=1.)
    targets=np.array([[0.,0.],[radius,0.],[-radius,0.],[0.,radius],[0.,-radius]])
    rays,_,_=aim_stop_state(system,axial,field,pupil,targets,apertures=False)
    if not rays.valid.all():raise ValueError('The declared STOP marginal rays do not geometrically propagate')
    chief=rays.direction[0];na=float(rays.output_index*np.max(np.linalg.norm(np.cross(rays.direction[1:],chief),axis=1)))
    if na<=0:raise ValueError('No finite working numerical aperture')
    return 1/(2*na)


def sample_pupil_state(system,source,field,*,stop_id,grid_size,pupil_fraction,wavelength_weight=1.,pupil_sampling='exit_plane',virtual_ids=(),afocal_hint=False,pupil_scope='illuminated'):
    from .surface_primitives import has_freeform_terms
    needs_3d=bool(pupil_sampling=='aimed_stop' or virtual_ids or afocal_hint or any(
        s.kind in('mirror','grating') or getattr(s,'profile','conic')in('cylinder_u','cylinder_v')
        or (s.kind=='phase' and len(s.phase_coeff_nm) not in (0, 8))
        or has_freeform_terms(s) or any(s.rotation_deg) or s.origin_mm[0] or s.origin_mm[1]
        for s in system.surfaces
    ))
    if not needs_3d:
        try:
            pupil=paraxial_pupils(system,stop_id)
            if pupil['exit_z_mm'] is None or not pupil['exit_radius_mm']:
                needs_3d=True
        except ValueError:
            needs_3d=True
    if needs_3d:
        return sample_general_pupil_state(system,source,field,stop_id=stop_id,grid_size=grid_size,
                                          pupil_fraction=pupil_fraction,wavelength_weight=wavelength_weight,
                                          pupil_sampling='aimed_stop',virtual_ids=virtual_ids,afocal_hint=afocal_hint,pupil_scope=pupil_scope)
    pupil['pupil_scope']=pupil_scope
    pupil['sampling_mode']=pupil_sampling
    if pupil_sampling=='normalized_stop':
        _,_,stop=_stop_systems(system,pupil)
        targets,indices,stop_axis=sample_grid(grid_size,stop.aperture.width_mm/2,pupil_fraction)
        result,illuminated,error=aim_stop_state(system,source,field,pupil,targets)
        # A reference can cross an obscured center; integrated rays above
        # continue to enforce every physical aperture and illumination mask.
        chief,chief_lit,_=aim_stop_state(system,source,field,pupil,np.zeros((1,2)),apertures=False)
        chief_lit[:]=True
        axis=stop_axis*abs(pupil['exit_magnification'])
        xy=projected_pupil(result,pupil['exit_z_mm'])[0][:,:2]
        pupil['working_fnumber']=_working_fnumber(system,source,pupil)
        pupil['fft_orientation']=float(np.sign(pupil['exit_magnification']))
        sampling='uniform normalized physical STOP area; actual traced pupil coordinates retained'
    elif pupil_sampling=='exit_plane':
        xy,indices,axis=sample_grid(grid_size,pupil['exit_radius_mm'],pupil_fraction)
        result,illuminated,error=aimed_state(system,source,field,pupil,xy)
        chief,chief_lit,_=aimed_state(system,source,field,pupil,np.zeros((1,2)))
        sampling='uniform Cartesian samples in actual exit plane, clipped by physical and source apertures'
    else:raise ValueError('Unknown pupil sampling measure')
    if not chief.valid[0]or (pupil_scope=='illuminated' and not chief_lit[0]):raise ValueError('Chief ray is blocked or outside the declared illumination')
    position,length=projected_pupil(result,pupil['exit_z_mm'])
    valid=pupil_mask(result.valid,illuminated,pupil_scope)
    reference=dict(mode='exit_plane_eikonal',pupil_z_mm=pupil['exit_z_mm'],sphere_center_mm=chief.position_mm[0].tolist(),
                   sign='ray OPL plus distance to converging reference center',removed_terms=['piston'],units='nm',
                   sampling=sampling,pupil_sampling=pupil_sampling,
                   chief_reference='unclipped geometric STOP-center reference'if pupil_sampling=='normalized_stop'else'illuminated actual exit-center reference',
                   amplitude_assumption='uniform scalar amplitude on the declared pupil quadrature; image-quality convention, not absolute radiometry',
                   aiming_method='2D Newton shooting; collimated sources seeded through entrance-pupil conjugate',
                   field_axes_xy={name:axis.tolist()for name,axis in field_axes(source,field).items()},
                   aiming_max_error_mm=float(error.max()))
    return PupilState(field['id'],field['weight'],system.wavelength_nm,wavelength_weight,xy,indices,axis,valid,
                      np.asarray(result.position_mm),np.asarray(result.direction),np.asarray(position),np.asarray(length),
                      np.asarray(chief.position_mm[0]),np.asarray(chief.direction[0]),result.output_index,reference,pupil,source['kind'],
                      tuple(rotation_xyz(system.surfaces[-1].rotation_deg)[:,2].tolist()))
