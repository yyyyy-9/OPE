"""Fixed physical pupil / fixed reference differential wavefront validation.

The native solver supplies rays and OPL, not a moving-reference OPD. Both data
sets are reduced on the same frozen sphere. Native shooting is independent of
the Python shooting map; only nominal initial guesses are shared.
"""
from pathlib import Path
from dataclasses import replace
import copy,hashlib,json
import numpy as np
from .interchange import to_ope,validate,vertices
from .io import system_from_dict
from .analysis import fixed_grid_wavefront


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def perturb_exchange(exchange,surface_id,q,steps):
    """A4 (mm^-3), radius (mm), vertex z (mm); other vertices are unchanged."""
    d=copy.deepcopy(exchange);rows=d['rows'];at=next(i for i,r in enumerate(rows) if r['id']==surface_id)
    if at<=1 or at>=len(rows)-1:raise ValueError('An interior physical surface after the first is required')
    r=rows[at]
    if r['role']!='refract' or r['surface_type']!='even_asphere':raise ValueError('Select a refracting even-asphere surface')
    if not float(r['radius_mm']):raise ValueError('A finite nonzero base radius is required')
    term=next((t for t in r['even_coefficients'] if t['power']==4),None)
    if term is None:r['even_coefficients'].append(dict(power=4,value='0'));term=r['even_coefficients'][-1]
    term['value']=str(float(term['value'])+float(q[0])*steps[0])
    r['radius_mm']=str(float(r['radius_mm'])+float(q[1])*steps[1])
    shift=float(q[2])*steps[2]
    rows[at-1]['thickness_mm']=str(float(rows[at-1]['thickness_mm'])+shift)
    r['thickness_mm']=str(float(r['thickness_mm'])-shift)
    return validate(d)


def acquire(manifest,out_dir,progress=print):
    """Rebuild and independently re-aim native +/- perturbations; needs ZOS-API."""
    from .zemax import run_native,normalized_samples
    manifest=Path(manifest);m=json.loads(manifest.read_text(encoding='utf-8'))
    ex=validate(json.loads((manifest.parent/m['exchange']).read_text(encoding='utf-8')))
    if ex['rows'][0]['thickness_mm'] is None:raise ValueError('This response benchmark uses finite object points')
    folder=Path(out_dir);folder.mkdir(parents=True,exist_ok=True)
    samples=normalized_samples(ex,m['grid'],m['pupil_fraction'],0)
    model=folder/'nominal.zmx'
    nominal=run_native('build',model,exchange=ex,samples=samples)
    ex=nominal['exchange'];image=nominal['native'][-1];z_image=float(vertices(ex)[-1])
    pupil_z=z_image+ex['metadata']['native_exit_pupil_position_from_image_mm']
    t=(pupil_z-z_image-image['z_local_mm'])/image['N']
    targets=np.column_stack((image['x_mm']+t*image['L'],image['y_mm']+t*image['M']))
    fs=np.array([r['field'] for r in samples]);centers=[];radii=[]
    for f in range(len(ex['configuration']['fields'])):
        chief=next(r['id'] for r in samples if r['field']==f and r['group']=='chief')
        center=[float(image[chief]['x_mm']),float(image[chief]['y_mm']),z_image+float(image[chief]['z_local_mm'])]
        centers.append(center);radii.append(float(np.linalg.norm(np.r_[targets[chief],pupil_z]-center)))
    for i,r in enumerate(samples):
        source=nominal['sources'][i]
        r.update(target_x_mm=float(targets[i,0]),target_y_mm=float(targets[i,1]),
                 seed_slope_x=float(source['L']/source['N']),seed_slope_y=float(source['M']/source['N']))
    states=[dict(name='nominal',q=[0.,0.,0.])]
    for j,name in enumerate(['A4','R','z']):
        for scale in [1.,.5]:
            for sign in [1,-1]:
                q=[0.,0.,0.];q[j]=scale*sign
                states.append(dict(name=name+('_half' if scale==.5 else '')+('_plus' if sign>0 else '_minus'),q=q))
    final=[];sources=[];aiming=[];native_q=[]
    for state in states:
        if state['name']=='nominal':data=nominal;aim=dict(max_error_mm=0.,iterations=0)
        else:
            changed=perturb_exchange(ex,m['surface_id'],state['q'],m['steps'])
            data=run_native('build',folder/'working.zmx',exchange=changed,samples=samples,
                            fixed_pupil=dict(z_mm=pupil_z,tolerance_mm=2e-7))
            aim=data['aiming']
        last=data['native'][-1];tt=(pupil_z-z_image-last['z_local_mm'])/last['N']
        recovered=np.column_stack((last['x_mm']+tt*last['L'],last['y_mm']+tt*last['M']))
        if np.max(np.linalg.norm(recovered-targets,axis=1))>2.1e-7:
            raise ValueError('Final native observations do not hit the declared fixed pupil; check coordinate frame, not just solver completion')
        final.append(data['native'][-1]);sources.append(data['sources'])
        aiming.append({k:aim[k] for k in ['max_error_mm','iterations']});native_q.append(state['q'])
        np.savez_compressed(folder/('checkpoint_'+state['name']+'.npz'),image=data['native'][-1],sources=data['sources'])
        progress('NATIVE_RESPONSE '+state['name']+' '+str(len(final))+'/'+str(len(states)))
    np.savez_compressed(folder/'native.npz',image=np.stack(final),sources=np.stack(sources),
        field=fs,target_xy_mm=targets,pupil_z_mm=pupil_z,reference_centers_mm=np.array(centers),
        reference_radii_mm=np.array(radii),q=np.array(native_q),
        sample_hxy=np.array([[r['hx'],r['hy']] for r in samples]),sample_pxy=np.array([[r['px'],r['py']] for r in samples]))
    write(folder/'exchange.json',ex)
    report=dict(schema_version='ope-response-evidence-v1',manifest=m,states=states,aiming=aiming,
        native_version=nominal['connection']['version'],adapter_sha256=nominal['adapter_sha256'],
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        input_sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ['native.npz','exchange.json']},
        reference='Frozen nominal physical exit-plane targets and nominal spheres; equal fixed sample weights; piston removed, tilt/defocus retained',
        native_opd='Native IMAGE OPL and outgoing rays reduced on the fixed reference sphere; NOT each perturbed model\'s moving default OPD',
        coordinate_policy='Change one vertex only: add dz to previous thickness and subtract dz from selected thickness; all other vertices fixed')
    write(folder/'evidence.json',report)
    # All intermediate native models are reproducible from the manifest; only
    # nominal model and compact observations are needed as permanent evidence.
    return evaluate(folder,progress=progress)


def native_wave(image,targets,z,center,radius,index):
    p=np.column_stack((image['x_mm'],image['y_mm'],image['z_local_mm']+z))
    k=np.column_stack((image['L'],image['M'],image['N']))
    delta=p-center;b=np.sum(delta*k,axis=1);disc=b*b-np.sum(delta*delta,axis=1)+radius*radius
    if np.any(disc<=0):raise ValueError('Native ray misses fixed reference sphere')
    t=-b-np.sqrt(disc);phase=image['opl_mm']+index*t
    w=(phase-phase[0])*1e6
    return w-w.mean()


def evaluate(folder,*,out=None,progress=lambda s:None,gradients=True):
    """Offline check of current NumPy / Torch against pinned native observations."""
    folder=Path(folder);e=json.loads((folder/'evidence.json').read_text(encoding='utf-8'))
    for name,digest in e['input_sha256'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:raise ValueError('Response evidence hash mismatch: '+name)
    ex=validate(json.loads((folder/'exchange.json').read_text(encoding='utf-8')));m=e['manifest']
    doc=to_ope(ex);system=system_from_dict(doc)
    s=next(s for s in system.surfaces if s.id==m['surface_id']);steps=np.array(m['steps'])
    with np.load(folder/'native.npz',allow_pickle=False) as data:z={k:data[k].copy() for k in data.files}
    fields=np.unique(z['field']);image_z=float(vertices(ex)[-1]);waves=[];ours=[];masks=[];aim_errors=[]
    nominal_sources=z['sources'][0]
    initial=np.column_stack((nominal_sources['L']/nominal_sources['N'],nominal_sources['M']/nominal_sources['N']))
    def wave(q,backend='numpy'):
        from .arrays import Arrays
        ops=Arrays(backend);q=ops.array(q)
        basis=ops.array(np.eye(3));coeff=ops.array(s.asphere)+q[0]*steps[0]*ops.array([1.]+[0.]*(len(s.asphere)-1))
        overrides={s.id:dict(asphere=coeff,curvature_mm_inv=1/(s.radius_mm+q[1]*steps[1]),
                             origin_mm=ops.array(s.origin_mm)+q[2]*steps[2]*basis[2])}
        values=[];valid=[];errors=[]
        for f in fields:
            ids=np.flatnonzero(z['field']==f);field=ex['configuration']['fields'][int(f)]
            w=fixed_grid_wavefront(system,[float(field['x']),float(field['y']),0.],z['target_xy_mm'][ids],float(z['pupil_z_mm']),
                z['reference_centers_mm'][f].tolist(),overrides=overrides,backend=backend,initial=initial[ids],
                remove=('piston',),reference_radius_mm=float(z['reference_radii_mm'][f]))
            values.append(w['opd_nm']);valid.append(np.asarray(ops.numpy(w['valid']),dtype=bool));errors.append(w['aiming_max_error_mm'])
        return (np.concatenate(values) if backend=='numpy' else ops.xp.cat(values)),np.concatenate(valid),max(errors)
    for j,state in enumerate(e['states']):
        raw=z['image'][j];native_valid=(raw['error']==0)&(raw['vignette']==0)
        w=[]
        for f in fields:
            ids=np.flatnonzero(z['field']==f)
            w.append(native_wave(raw[ids],z['target_xy_mm'][ids],image_z,z['reference_centers_mm'][f],z['reference_radii_mm'][f],system.surfaces[-1].n_after))
        ours_j,valid,err=wave(state['q']);waves.append(np.concatenate(w));ours.append(ours_j)
        if not np.array_equal(valid,native_valid):raise ValueError('Native / OPE response acceptance mismatch')
        if not valid.all():raise ValueError('Response test requires a fixed fully surviving pupil; reduce declared fraction explicitly')
        masks.append(valid);aim_errors.append(err);progress('OPE_RESPONSE '+state['name'])
    native=np.array(waves);ours=np.array(ours);nd=native-native[0];od=ours-ours[0]
    delta_errors=np.max(abs(nd-od),axis=1)
    state_report=[]
    for j,state in enumerate(e['states']):
        state_report.append(dict(**state,max_delta_difference_nm=float(delta_errors[j]),delta_rms_nm=float(np.std(nd[j])),
            fields=[dict(field=int(f),max_difference_nm=float(np.max(abs(nd[j,z['field']==f]-od[j,z['field']==f]))),
                         native_delta_rms_nm=float(np.std(nd[j,z['field']==f]))) for f in fields]))
    derivative=[];jacobian=None
    if gradients:
        import torch
        theta=torch.zeros(3,dtype=torch.float64,requires_grad=True)
        jacobian=torch.autograd.functional.jacobian(lambda q:wave(q,'torch')[0],theta,vectorize=True).detach().numpy()
        for j,name in enumerate(['A4','R','z']):
            plus,minus=1+j*4,2+j*4;hp,hm=plus+2,minus+2
            fd=(native[plus]-native[minus])/2;fd_half=native[hp]-native[hm]
            denominator=max(float(np.linalg.norm(fd_half)),1e-10)
            discrepancy=jacobian[:,j]-fd_half
            derivative.append(dict(parameter=name,physical_step=float(steps[j]),
                unit=['mm^-3','mm','mm'][j],max_difference_nm_per_step=float(np.max(abs(discrepancy))),
                relative_l2=float(np.linalg.norm(discrepancy)/denominator),
                native_step_change_relative_l2=float(np.linalg.norm(fd-fd_half)/denominator),
                prediction_full_step_max_error_nm=float(np.max(abs(jacobian[:,j]-nd[plus])))))
    summary=dict(schema_version='ope-response-comparison-v1',status='PASS',surface_id=m['surface_id'],
        fields=len(fields),pupil_samples_per_field=[int(sum(z['field']==f)) for f in fields],states=state_report,
        max_delta_difference_nm=float(delta_errors.max()),max_ope_aiming_error_mm=max(aim_errors),
        max_native_aiming_error_mm=max(a['max_error_mm'] for a in e['aiming']),derivatives=derivative,
        reference=e['reference'],native_opd=e['native_opd'],reruns_zemax=False,rereads_pdf=False,gradients_checked=bool(gradients),
        validation_action='Offline recheck of stored native observations with current OPE core',
        gradient_definition='dW/dq for dimensionless q = physical parameter change / declared step; fixed-pupil shooting derivative included',
        limits=dict(delta_nm=.002,gradient_relative_l2=.005,gradient_absolute_nm_per_step=.002),
        provenance=dict(input_sha256=e['input_sha256'],native_version=e['native_version'],adapter_sha256=e['adapter_sha256']))
    if summary['max_delta_difference_nm']>.002 or any(d['relative_l2']>.005 and d['max_difference_nm_per_step']>.002 for d in derivative):summary['status']='MISMATCH'
    target=Path(out or folder/'comparison.json');target.parent.mkdir(parents=True,exist_ok=True);write(target,summary)
    np.savez_compressed(target.with_suffix('.npz'),native_opd_nm=native,ope_opd_nm=ours,native_delta_nm=nd,ope_delta_nm=od,
        target_xy_mm=z['target_xy_mm'],field=z['field'],jacobian_nm_per_step=np.array([]) if jacobian is None else jacobian)
    return summary


def main(argv=None):
    import argparse
    p=argparse.ArgumentParser(prog='ope-optics response');sub=p.add_subparsers(dest='operation',required=True)
    a=sub.add_parser('acquire');a.add_argument('manifest');a.add_argument('--out-dir',required=True)
    a=sub.add_parser('recheck');a.add_argument('folder');a.add_argument('--out',required=True);a.add_argument('--without-gradients',action='store_true')
    args=p.parse_args(argv)
    progress=lambda s:print(s,file=__import__('sys').stderr,flush=True)
    if args.operation=='acquire':r=acquire(args.manifest,args.out_dir,progress=progress)
    else:r=evaluate(args.folder,out=args.out,progress=progress,gradients=not args.without_gradients)
    print(json.dumps({k:r[k] for k in ['status','fields','pupil_samples_per_field','max_delta_difference_nm','derivatives']}))
    return 0 if r['status']=='PASS' else 3
