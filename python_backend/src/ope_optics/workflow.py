"""Sequential analysis and nonlinear common-phase compensation workflows."""
from dataclasses import replace
import copy,hashlib,json
import numpy as np
from .models import Rays,Surface,System,Aperture
from .io import system_from_dict,system_to_dict
from .core import trace,sag_gradient
from .arrays import Arrays
from .execution import recorded,validate,SCHEMA
from .analysis import (spot_statistics,wavelength_system,limiting_surface,paraxial_pupils,
    aim_fixed_pupil,fixed_grid_wavefront)


def hex_directions(rings,angle):
    if type(rings) is not int or not 1<=rings<=25:raise ValueError('hexapolar rings must be an integer from 1 to 25')
    values=[[0.,0.,1.]]
    for ring in range(1,rings+1):
        theta=angle*ring/rings
        for phi in np.arange(6*ring)*2*np.pi/(6*ring):
            values.append([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)])
    return np.asarray(values)


def sample_grid(size,radius,fraction=.95):
    maximum=SCHEMA['$defs']['performanceOptions']['properties']['grid_size']['maximum']
    if type(size) is not int or not 5<=size<=maximum or size%2!=1:raise ValueError(f'odd grid size in 5..{maximum} required')
    if not 0<fraction<=1:raise ValueError('pupil fraction must be in (0,1]')
    axis=np.linspace(-radius*fraction,radius*fraction,size);x,y=np.meshgrid(axis,axis)
    xy=np.column_stack((x.ravel(),y.ravel()));mask=np.sum(xy**2,axis=1)<=(radius*fraction)**2*(1+1e-12)
    return xy[mask],np.where(mask)[0],axis


def prepare_document(document):
    validate(document,'sequentialDocument')
    doc=json.loads(json.dumps(document,allow_nan=False));system=system_from_dict(doc)
    if isinstance(doc.get('source'),dict)and doc['source'].get('kind')in('point','finite'):
        from .illumination import sequential_fields
        from .scene import normalize
        source=normalize(dict(source=doc['source'],components=[]))['source']
        doc['source']=source;doc['fields']=sequential_fields(source)
        doc.setdefault('analysis',{}).update(wavelengths_nm=source.get('wavelengths_nm',[source['lambda_nm']]),rings=source.get('rings',doc.get('analysis',{}).get('rings',6)),object_cone_rad=source.get('cone_half_angle_rad',doc.get('analysis',{}).get('object_cone_rad',.06)))
    if len(system.surfaces)>100:raise ValueError('at most 100 sequential surfaces supported by this workflow')
    analysis=doc.get('analysis',{})
    if doc.get('exchange'):
        if not doc['exchange'].get('finite_object',True):
            raise ValueError('Imported infinite-object models use explicit ray tracing / exchange compare or recheck; finite-object GUI analysis is not applicable')
        if 'object_cone_rad' not in analysis:
            raise ValueError('Imported prescription has no declared finite-object launch cone: set analysis.object_cone_rad, or use exchange compare/recheck with shared native rays')
    fields=doc.get('fields')
    if fields is None:fields=[{'id':f'field_{i}','origin_mm':[0.,y,float(analysis.get('object_z_mm',0.))]} for i,y in enumerate(analysis.get('field_y_mm',[0.]))]
    if not isinstance(fields,list) or not 1<=len(fields)<=9:raise ValueError('one to nine fields required')
    for i,f in enumerate(fields):
        f.setdefault('id',f'field_{i}')
        if len(f.get('origin_mm',[]))!=3 or not np.isfinite(f['origin_mm']).all():raise ValueError('field origin must contain three finite mm coordinates')
    wavelengths=analysis.get('wavelengths_nm',[system.wavelength_nm])
    if not isinstance(wavelengths,list) or not 1<=len(wavelengths)<=7 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not np.isfinite(x) or x<=0 for x in wavelengths):raise ValueError('one to seven positive wavelengths required')
    grid=analysis.get('grid_size',17);rings=analysis.get('rings',6)
    if type(grid) is not int or grid%2!=1 or not 5<=grid<=65:raise ValueError('odd wavefront grid size in 5..65 required')
    if type(rings) is not int or not 1<=rings<=25:raise ValueError('hexapolar rings in 1..25 required')
    fraction=analysis.get('pupil_fraction',.95)
    if isinstance(fraction,bool) or not isinstance(fraction,(int,float)) or not 0<fraction<=1:raise ValueError('invalid pupil fraction')
    angle=analysis.get('object_cone_rad',.12762208047919396)
    if isinstance(angle,bool) or not isinstance(angle,(int,float)) or not np.isfinite(angle) or not 0<angle<np.pi/2:raise ValueError('object cone half-angle must be in (0, pi/2) radians')
    if len({f['id'] for f in fields})!=len(fields):raise ValueError('field IDs must be unique')
    doc['fields']=fields;doc['analysis']={**analysis,'wavelengths_nm':wavelengths,'grid_size':grid,'rings':rings,'pupil_fraction':fraction}
    return doc,system


def field_rays(field,rings,angle):
    directions=hex_directions(rings,angle)
    if 'launch_rotation'in field:directions=directions@np.array(field['launch_rotation']).T
    return Rays(np.broadcast_to(field['origin_mm'],directions.shape).copy(),directions,
        pupil_xy_mm=directions[:,:2].copy())


def refractive_part(system):
    return replace(system,surfaces=tuple(s for s in system.surfaces if s.kind!='detector'))


def field_reference(system,field,pupil):
    aimed=aim_fixed_pupil(system,field['origin_mm'],np.array([[0.,0.]]),pupil['exit_z_mm'])
    if not aimed['valid'][0]:raise ValueError('chief ray is obstructed')
    return aimed['result'].position_mm[0].tolist()


def surface_meshes(system):
    meshes=[];ops=Arrays('numpy')
    from .models import rotation_xyz
    for s in system.surfaces:
        radius=s.aperture.width_mm/2;positions=[]
        inner=s.aperture.inner_mm/s.aperture.width_mm if s.aperture.shape=='annular' else 0.
        for r in np.linspace(inner,1.,8):
            phi=np.arange(33)*2*np.pi/32;u=np.cos(phi);v=np.sin(phi)
            if s.aperture.shape=='rectangle':
                scale=np.maximum(abs(u),abs(v));u=u/scale;v=v/scale
            x=r*u*radius;y=r*v*s.aperture.height_mm/2
            prof=getattr(s,'profile','conic')
            from .surface_primitives import eval_surface_sag_grad, has_freeform_terms
            if has_freeform_terms(s):
                z_rad=float(getattr(s,'zernike_radius_mm',0.0) or max(s.aperture.width_mm,s.aperture.height_mm)*0.5)
                z=eval_surface_sag_grad(x.ravel(),y.ravel(),0 if s.radius_mm==0 else 1/s.radius_mm,s.conic,s.asphere,
                    profile=prof,zernike_coeff_mm=getattr(s,'zernike_coeff_mm',()),zernike_radius_mm=z_rad,
                    zernike_indexing=getattr(s,'zernike_indexing','fringe'),grid_sag=getattr(s,'grid_sag',None),ops=ops)[0].reshape(x.shape)
            else:
                xe=x*0 if prof=='cylinder_v' else x;ye=y*0 if prof=='cylinder_u' else y
                z=sag_gradient(xe,ye,0 if s.radius_mm==0 else 1/s.radius_mm,s.conic,s.asphere,ops)[0]
            p=np.column_stack((x,y,z))@rotation_xyz(s.rotation_deg).T+np.asarray(s.origin_mm)
            positions.extend(p.tolist())
        meshes.append({'id':s.id,'kind':s.kind,'rings':8,'segments':32,'positions_mm':positions})
    return meshes


@recorded('analyze')
def analyze(document,progress=None):
    doc,base=prepare_document(document);config=doc['analysis'];stop=config.get('stop_id') or limiting_surface(base,doc['fields'][0]['origin_mm'][2])
    outputs=[];paths=[];done=0;total=len(doc['fields'])*len(config['wavelengths_nm'])
    for lam in config['wavelengths_nm']:
        system=wavelength_system(base,lam,doc.get('dispersion'));pupil=paraxial_pupils(system,stop)
        if pupil['exit_z_mm'] is None:raise ValueError('exit pupil at infinity requires an angular pupil analysis')
        xy,indices,axis=sample_grid(config['grid_size'],pupil['exit_radius_mm'],config['pupil_fraction'])
        for field in doc['fields']:
            rays=field_rays(field,config['rings'],config.get('object_cone_rad',.12762208047919396))
            traced=trace(system,rays,history=True,strict=False)
            center=field_reference(system,field,pupil)
            wave=fixed_grid_wavefront(system,field['origin_mm'],xy,pupil['exit_z_mm'],center,remove=tuple(config.get('remove_terms',['piston'])))
            valid=traced.valid
            outputs.append({'field_id':field['id'],'origin_mm':field['origin_mm'],'wavelength_nm':lam,
                'spot':spot_statistics(traced.position_mm,traced.weight,valid),
                'spot_xy_mm':traced.position_mm[valid,:2].tolist(),'spot_ray_weights':traced.weight[valid].tolist(),
                'wavefront':{'opd_nm':np.asarray(wave['opd_nm']).tolist(),'valid':wave['valid'].tolist(),'pupil_xy_mm':xy.tolist(),
                    'grid_indices':indices.tolist(),'grid_axis_mm':axis.tolist(),'grid_size':config['grid_size'],
                    'rms_nm':wave['rms_nm'],'pv_nm':wave['pv_nm'],'reference':wave['reference'],
                    'aiming_max_error_mm':wave['aiming_max_error_mm'],'sample_measure':'uniform Cartesian area samples in declared exit plane'},
                'pupil':pupil,'released_rays':len(rays.position_mm),'received_rays':int(valid.sum()),'spot_measure':'equal weights per conical hexapolar launch direction'})
            if lam==config['wavelengths_nm'][0]:
                accepted=np.flatnonzero(valid);display=accepted[np.linspace(0,len(accepted)-1,min(40,len(accepted))).astype(int)] if len(accepted) else []
                for i in display:paths.append({'field_id':field['id'],'wavelength_nm':lam,'points_mm':[rays.position_mm[i].tolist()]+[h['position_mm'][i].tolist() for h in traced.history]})
            done+=1
            if progress:progress({'completed':done,'total':total,'phase':'analysis'})
    return {'schema_version':'ope-sequential-result-v1','version':'1.2-research','document':doc,'analyses':outputs,
        'geometry':surface_meshes(base),'paths':paths,'stop_id':stop,'backend':'numpy-cpu-float64',
        'scene_hash':hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest()}


def safe_phase_plane(system,stop_id):
    """Select an internal homogeneous interval whose whole aperture is separated."""
    faces=list(system.surfaces);stop=next(s for s in faces if s.id==stop_id);candidates=[];ops=Arrays('numpy')
    for slot,(a,b) in enumerate(zip(faces,faces[1:])):
        if a.kind!='refract' or b.kind!='refract' or a.n_after!=b.n_before:continue
        def bounds(s):
            r=np.linspace(0,s.aperture.width_mm/2,257)
            sag=sag_gradient(r,r*0,0 if s.radius_mm==0 else 1/s.radius_mm,s.conic,s.asphere,ops)[0]
            return s.origin_mm[2]+sag.min(),s.origin_mm[2]+sag.max()
        hi=bounds(a)[1];lo=bounds(b)[0]
        if lo-hi>.05:
            z=(hi+lo)/2;candidates.append((abs(z-stop.origin_mm[2]),z,a.n_after,max(a.aperture.width_mm,b.aperture.width_mm)/2,slot+1))
    if not candidates:raise ValueError('no safe internal full-aperture phase plane available')
    _,z,n,radius,slot=min(candidates)
    phase=Surface('compensation_phase',kind='phase',origin_mm=(0,0,float(z)),n_before=n,n_after=n,
        aperture=Aperture(width_mm=radius*2,height_mm=radius*2),phase_radius_mm=radius)
    faces.insert(slot,phase)
    return replace(system,surfaces=tuple(faces)),phase


def compensate(document,options=None,progress=None):
    # Preserve the historical fixed-exit-pupil experiment as an explicit, replayable basis.
    return _legacy_compensate(document,dict(options or {},basis='legacy8'),progress)


@recorded('compensate')
def _legacy_compensate(document,options=None,progress=None):
    """Common internal phase compensation: direct Fermat pupil-mapping, direct-Newton re-trace, or CPU AD L-BFGS."""
    options=options or {}
    # Fail fast if caller explicitly requested generalized wavefront-compensation options unsupported by legacy 8-term path
    if options.get('actuator') not in (None, 'phase'):
        raise ValueError("workflow.compensate only supports legacy 8-term ideal phase; use api.execute('compensate', ...) or wavefront_compensation.compensate_wavefront for actuator=" + repr(options.get('actuator')))
    if options.get('surface_id') is not None:
        raise ValueError("workflow.compensate auto-inserts 'compensation_phase' and does not accept surface_id; use api.execute('compensate', ...) or wavefront_compensation.compensate_wavefront")
    if options.get('zernike_terms') not in (None, 8):
        raise ValueError("workflow.compensate only supports 8 polynomial modes; use api.execute('compensate', ...) or wavefront_compensation.compensate_wavefront for arbitrary zernike_terms")
    if options.get('zernike_indexing') not in (None, 'fringe'):
        raise ValueError("workflow.compensate only supports legacy 8-term Fringe-ordered modes; use api.execute('compensate', ...) or wavefront_compensation.compensate_wavefront")
    if options.get('method') == 'bidirectional':
        raise ValueError("method='bidirectional' requires api.execute('compensate', ...) or wavefront_compensation.bidirectional_backtrace_phase")
    for gen_key in ('norm_radius_mm', 'freeze_piston_tilt', 'pupil_fraction', 'field_index', 'pupil_scope'):
        if options.get(gen_key) is not None:
            raise ValueError(f"workflow.compensate does not support {gen_key!r}; use api.execute('compensate', ...) or wavefront_compensation.compensate_wavefront")
    doc,base=prepare_document(document);cfg=doc['analysis']
    if len(cfg['wavelengths_nm'])!=1:raise ValueError('compensation currently requires a single declared wavelength')
    base=wavelength_system(base,cfg['wavelengths_nm'][0],doc.get('dispersion'))
    if any(s.id=='compensation_phase' for s in base.surfaces):raise ValueError('remove or rename the applied compensation_phase before fitting another one')
    stop=cfg.get('stop_id') or limiting_surface(base,doc['fields'][0]['origin_mm'][2]);pupil=paraxial_pupils(base,stop)
    system,phase=safe_phase_plane(base,stop)
    size=options.get('grid_size',9);xy,indices,axis=sample_grid(size,pupil['exit_radius_mm'],cfg['pupil_fraction'])
    fields=[];nominal=[]
    for f in doc['fields']:
        center=field_reference(base,f,pupil)
        wf=fixed_grid_wavefront(system,f['origin_mm'],xy,pupil['exit_z_mm'],center)
        valid=np.asarray(wf['valid']);target=np.zeros(len(xy))
        if not valid.all():
            xy_field=xy[valid];wf=fixed_grid_wavefront(system,f['origin_mm'],xy_field,pupil['exit_z_mm'],center);target=np.zeros(len(xy_field))
        else:xy_field=xy
        fields.append((f,center,xy_field,wf['aiming_slopes'],target))
        nominal.append(wf)
    # First-order fixed nominal-ray Fermat pupil-mapping phase response, independently solved by
    # NumPy least squares and then re-traced through the actual phase surface.
    from .analysis import _rays
    from .phase import evaluate_phase
    ph_slot=next(i for i,s in enumerate(system.surfaces) if s.id==phase.id)
    design=[];rhs=[]
    for (f,center,p,initial,_),w0 in zip(fields,nominal):
        nominal_trace=trace(system,_rays(f['origin_mm'],initial),history=True,strict=False)
        hit=nominal_trace.history[ph_slot]['position_mm']
        basis=evaluate_phase(hit[:,0],hit[:,1],np.eye(8),phase.phase_radius_mm,Arrays('numpy'))[0]*1e6
        basis-=basis.mean(axis=0);design.append(basis/np.sqrt(len(p)*len(fields)));rhs.append(np.asarray(w0['opd_nm'])/np.sqrt(len(p)*len(fields)))
    A_lin=np.vstack(design);b_lin=-np.concatenate(rhs)
    method=options['method'];iterations=options.get('max_iterations',35)
    if type(iterations) is not int or not 1<=iterations<=120:raise ValueError('iterations in 1..120 required')
    regularization=float(options.get('regularization',1e-8));evaluations=0
    if regularization<0 or not np.isfinite(regularization):raise ValueError('invalid regularization')
    warm_start=bool(options.get('warm_start',False))
    if regularization>0:
        linear_coeff=np.linalg.solve(A_lin.T@A_lin+regularization*np.eye(8),A_lin.T@b_lin)
    else:
        linear_coeff=np.linalg.lstsq(A_lin,b_lin,rcond=None)[0]

    before=float(np.mean([w0['rms_nm']**2 for w0 in nominal]))

    def _eval_numpy_loss(c_vec):
        loss_val=float(np.sum(c_vec**2))*regularization
        wfs=[]
        for (f,center,p,initial,_),_ in zip(fields,nominal):
            wf_c=fixed_grid_wavefront(system,f['origin_mm'],p,pupil['exit_z_mm'],center,overrides={phase.id:{'phase_coeff_nm':c_vec}},initial=initial)
            if not bool(np.asarray(wf_c['valid']).all()):raise ValueError('compensation changed pupil clipping')
            loss_val+=float(np.mean(np.asarray(wf_c['opd_nm'],float)**2))/len(fields)
            wfs.append(wf_c)
        return loss_val,wfs

    if method in ('direct-fermat','direct-newton'):
        backend_name='numpy-cpu-float64'
        tol_step=1e-6
        if method=='direct-fermat':
            coeff=linear_coeff.copy()
            after,cur_wfs=_eval_numpy_loss(coeff)
            evaluations=1
            n_iters=1
            step_norm=0.0
            converged=True
            termination='direct_closed_form'
            # Evaluate true residual gradient at linear_coeff (b_cur = -opd(coeff))
            d_f=[];r_f=[]
            for (f,center,p,initial,_),wf_cur in zip(fields,cur_wfs):
                tr_cur=trace(system,_rays(f['origin_mm'],wf_cur['aiming_slopes']),history=True,strict=False,overrides={phase.id:{'phase_coeff_nm':coeff}})
                hit=tr_cur.history[ph_slot]['position_mm']
                basis=evaluate_phase(hit[:,0],hit[:,1],np.eye(8),phase.phase_radius_mm,Arrays('numpy'))[0]*1e6
                basis-=basis.mean(axis=0)
                d_f.append(basis/np.sqrt(len(p)*len(fields)))
                r_f.append(np.asarray(wf_cur['opd_nm'],float)/np.sqrt(len(p)*len(fields)))
            A_final=np.vstack(d_f);b_final=-np.concatenate(r_f)
            g_final=A_final.T@b_final-regularization*coeff
        else:
            # Start from linear Fermat guess if it decreases objective; otherwise backtrack monotonically from zero
            coeff=np.zeros(8,dtype=float);after=before;cur_wfs=nominal;evaluations=0;n_iters=0
            alpha0=1.0;accepted0=False
            for _ in range(7):
                cand0=alpha0*linear_coeff
                try:
                    cand_loss0,cand_wfs0=_eval_numpy_loss(cand0);evaluations+=1
                except ValueError:
                    alpha0*=0.5;continue
                if cand_loss0<=before:
                    coeff=cand0;after=cand_loss0;cur_wfs=cand_wfs0;n_iters=1;accepted0=True;break
                alpha0*=0.5
            converged=False
            termination='iteration_budget' if accepted0 else 'line_search_stopped'
            step_norm=float(np.max(np.abs(linear_coeff))) if not accepted0 else float('inf')
            A_final,b_final=A_lin,b_lin
            g_final=A_lin.T@b_lin
            while accepted0:
                d_it=[];r_it=[]
                for (f,center,p,initial,_),wf_cur in zip(fields,cur_wfs):
                    tr_cur=trace(system,_rays(f['origin_mm'],wf_cur['aiming_slopes']),history=True,strict=False,overrides={phase.id:{'phase_coeff_nm':coeff}})
                    hit=tr_cur.history[ph_slot]['position_mm']
                    basis=evaluate_phase(hit[:,0],hit[:,1],np.eye(8),phase.phase_radius_mm,Arrays('numpy'))[0]*1e6
                    basis-=basis.mean(axis=0)
                    d_it.append(basis/np.sqrt(len(p)*len(fields)))
                    r_it.append(np.asarray(wf_cur['opd_nm'],float)/np.sqrt(len(p)*len(fields)))
                A_k=np.vstack(d_it);b_k=-np.concatenate(r_it)
                A_final,b_final=A_k,b_k
                # Gauss-Newton normal equation including Tikhonov regularization gradient
                H_k=A_k.T@A_k+regularization*np.eye(8)
                g_k=A_k.T@b_k-regularization*coeff
                g_final=g_k
                dc=np.linalg.solve(H_k,g_k)
                step_norm=float(np.max(np.abs(dc)))
                if step_norm<=tol_step:
                    converged=True;termination='fixed_point_tolerance';break
                if n_iters>=iterations:
                    converged=False;termination='iteration_budget';break
                alpha=1.0;accepted=False
                for _ in range(6):
                    cand=coeff+alpha*dc
                    try:
                        cand_loss,cand_wfs=_eval_numpy_loss(cand)
                        evaluations+=1
                    except ValueError:
                        alpha*=0.5;continue
                    if cand_loss<=after+1e-15:
                        coeff=cand;after=cand_loss;cur_wfs=cand_wfs;n_iters+=1;accepted=True;break
                    alpha*=0.5
                if not accepted:
                    converged=False;termination='line_search_stopped';break
                if progress:progress({'phase':'inverse','evaluations':evaluations,'loss_nm2':after})
        # True gradient magnitude of ||e(c)||^2 + lambda||c||^2 at the final coeff: grad = -2*(A^T (-e) - lambda*c) = -2*g_final
        gradient_max=float(2.0*np.max(np.abs(g_final)))
        optimizer_info={'iterations':n_iters,'iteration_limit':iterations if method=='direct-newton' else 1,
            'termination':termination,'gradient_converged':converged,'warm_start':warm_start,'last_step_nm':step_norm}
        convergence={'converged':converged,'criterion':'direct_fermat_closed_form' if method=='direct-fermat' else 'max_abs_coeff_step_nm',
            'tolerance':tol_step,'gradient_max':gradient_max,'reason':termination,'last_step_nm':step_norm}
    else:
        import torch
        torch.set_num_threads(1)
        backend_name='torch-cpu-float64'
        init_vec=linear_coeff.copy() if warm_start else np.zeros(8,dtype=np.float64)
        theta=torch.tensor(init_vec,dtype=torch.float64,requires_grad=True)
        def objective(c_t):
            loss=c_t.square().sum()*regularization
            for f,center,p,initial,target in fields:
                wf=fixed_grid_wavefront(system,f['origin_mm'],p,pupil['exit_z_mm'],center,backend='torch',initial=initial,
                    overrides={phase.id:{'phase_coeff_nm':c_t}})
                if not bool(wf['valid'].all()):raise ValueError('compensation changed pupil clipping')
                loss=loss+wf['opd_nm'].square().mean()/len(fields)
            return loss
        trace_values=[]
        if method=='torch-lbfgs':
            optimizer=torch.optim.LBFGS([theta],max_iter=iterations,history_size=10,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-11)
            def closure():
                nonlocal evaluations
                optimizer.zero_grad(set_to_none=True);loss=objective(theta);loss.backward();evaluations+=1;trace_values.append(float(loss.detach()))
                if progress:progress({'phase':'inverse','evaluations':evaluations,'loss_nm2':trace_values[-1]})
                return loss
            optimizer.step(closure)
        elif method=='scipy-lbfgs':
            from scipy.optimize import minimize
            def fn(x):
                nonlocal evaluations
                c=torch.tensor(x,dtype=torch.float64,requires_grad=True);loss=objective(c);g=torch.autograd.grad(loss,c)[0];evaluations+=1
                if progress:progress({'phase':'inverse','evaluations':evaluations,'loss_nm2':float(loss.detach())})
                return float(loss.detach()),g.detach().numpy()
            solved=minimize(fn,init_vec,jac=True,method='L-BFGS-B',options={'maxiter':iterations,'gtol':1e-7,'ftol':1e-12})
            theta=torch.tensor(solved.x,dtype=torch.float64,requires_grad=True)
        else:raise ValueError('unknown inverse method')
        after=float(objective(theta).detach());gradient=torch.autograd.grad(objective(theta),theta)[0]
        coeff=theta.detach().numpy()
        state=optimizer.state[theta] if method=='torch-lbfgs' else None
        optimizer_info=({'iterations':int(state.get('n_iter',0)),'iteration_limit':iterations,
            'termination':'iteration_budget' if state.get('n_iter',0)>=iterations else 'optimizer_stopped',
            'gradient_converged':bool(gradient.abs().max()<=1e-7),'warm_start':warm_start} if state is not None else
            {'iterations':int(solved.nit),'iteration_limit':iterations,'termination':str(solved.message),'success':bool(solved.success),'warm_start':warm_start})
        gradient_max=float(gradient.abs().max());converged=bool(np.isfinite(gradient_max)and gradient_max<=1e-7)
        optimizer_info['gradient_converged']=converged
        convergence={'converged':converged,'criterion':'max_abs_gradient','tolerance':1e-7,'gradient_max':gradient_max,
            'reason':'gradient_tolerance'if converged else 'iteration_limit'if optimizer_info['iterations']>=iterations else 'optimizer_stopped'}

    rows=[];linear_retraced=[]
    for (f,center,p,initial,_),w0 in zip(fields,nominal):
        w1=fixed_grid_wavefront(system,f['origin_mm'],p,pupil['exit_z_mm'],center,overrides={phase.id:{'phase_coeff_nm':coeff}},initial=initial)
        wl=w1 if method=='direct-fermat' else fixed_grid_wavefront(system,f['origin_mm'],p,pupil['exit_z_mm'],center,overrides={phase.id:{'phase_coeff_nm':linear_coeff}},initial=initial)
        linear_retraced.append(wl['rms_nm']**2)
        rows.append({'field_id':f['id'],'origin_mm':f['origin_mm'],'before_rms_nm':w0['rms_nm'],'after_rms_nm':w1['rms_nm'],'before_pv_nm':w0['pv_nm'],'after_pv_nm':w1['pv_nm'],
            'pupil_xy_mm':p.tolist(),'before_opd_nm':np.asarray(w0['opd_nm']).tolist(),'after_opd_nm':np.asarray(w1['opd_nm']).tolist(),'reference':w1['reference']})
    # Independent object heights and denser pupil samples, excluded from fitting.
    lo=np.asarray(doc['fields'][0]['origin_mm']);hi=np.asarray(doc['fields'][-1]['origin_mm']);held=[]
    denser,_,_=sample_grid(min(65,size+4),pupil['exit_radius_mm'],cfg['pupil_fraction'])
    for fraction in [.25,.75]:
        f={'id':f'held_{fraction}','origin_mm':(lo+(hi-lo)*fraction).tolist()};center=field_reference(base,f,pupil)
        b=fixed_grid_wavefront(system,f['origin_mm'],denser,pupil['exit_z_mm'],center)
        use=b['valid'];p=denser[use]
        b=fixed_grid_wavefront(system,f['origin_mm'],p,pupil['exit_z_mm'],center)
        a=fixed_grid_wavefront(system,f['origin_mm'],p,pupil['exit_z_mm'],center,overrides={phase.id:{'phase_coeff_nm':coeff}},initial=b['aiming_slopes'])
        if not np.array_equal(b['valid'],a['valid']):raise ValueError('compensation changed held-out pupil clipping')
        held.append({'field_id':f['id'],'origin_mm':f['origin_mm'],'samples':len(p),'before_rms_nm':b['rms_nm'],'after_rms_nm':a['rms_nm']})
    phase_with_coeff=Surface(phase.id,kind='phase',origin_mm=phase.origin_mm,rotation_deg=phase.rotation_deg,
        n_before=phase.n_before,n_after=phase.n_after,aperture=phase.aperture,
        phase_radius_mm=phase.phase_radius_mm,phase_coeff_nm=tuple(float(v) for v in coeff))
    phase_dict=system_to_dict(System((phase_with_coeff,),base.wavelength_nm,phase.n_before))['surfaces'][0]
    from .optical_model import import_model, normalize as model_normalize
    comp_faces=list(system.surfaces);comp_faces[ph_slot]=phase_with_coeff
    comp_seq_doc=copy.deepcopy(doc);comp_seq_doc['system']=system_to_dict(System(tuple(comp_faces),base.wavelength_nm,base.input_index))
    comp_seq_json=json.loads(json.dumps(comp_seq_doc,allow_nan=False))
    comp_model=model_normalize(import_model(comp_seq_json,mode='sequential'))
    rms_before_nm=float(np.sqrt(max(0.0,before)))
    rms_after_nm=float(np.sqrt(max(0.0,after-regularization*float(np.sum(coeff**2)))))
    return {'schema_version':'ope-compensation-v1','method':method,'backend':backend_name,'warm_start':warm_start,
        'actuator':{'mode':'phase','surface_id':phase.id,'insert_index':ph_slot,'auto_inserted':True,'zernike_indexing':'legacy8','zernike_terms':8,'norm_radius_mm':float(phase.phase_radius_mm),'freeze_piston_tilt':False},
        'phase_insert_index':ph_slot,'phase_surface':phase_dict,
        'document':doc,'configuration':{'grid_size':size,'max_iterations':iterations,'regularization':regularization,'method':method,'warm_start':warm_start},
        'scene_hash':hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest(),
        'coeff_nm':coeff.tolist(),'objective_before_nm2':before,'objective_after_nm2':after,
        'rms_before_nm':rms_before_nm,'rms_after_nm':rms_after_nm,'regularization':regularization,
        'gradient_max':gradient_max,'closure_evaluations':evaluations,'converged':converged,'fields':rows,'held_out':held,
        'target':'zero OPD on fixed reference spheres; all training fields share one internal phase surface',
        'pupil':pupil,'pupil_fraction':cfg['pupil_fraction'],'status':'completed','execution_status':'completed','convergence':convergence,'optimizer':optimizer_info,
        'linear_comparison':{'coeff_nm':linear_coeff.tolist(),'linear_predicted_rms_nm':float(np.linalg.norm(np.concatenate(rhs)+A_lin@linear_coeff)),
            'linear_coeff_retraced_rms_nm':float(np.sqrt(np.mean(linear_retraced))),'nonlinear_retraced_rms_nm':rms_after_nm},
        'compensated_model':comp_model,
        'scope':'nonlinear full sequential re-trace with direct Fermat pupil-mapping / Gauss-Newton / implicit AD; ideal phase actuator; no fabrication or experimental claim'}
