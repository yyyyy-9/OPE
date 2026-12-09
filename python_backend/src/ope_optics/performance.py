"""Sequential image-quality observables from a shared aimed physical pupil.

FFT pupil analysis is an explicitly scalar/paraxial image-quality model, with
uniform amplitude on the actual valid exit pupil. Geometric MTF is separately
the characteristic function of the traced spot distribution. The two models
are never multiplied and called a rigorous diffraction MTF.
"""
import copy
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from .conventions import NUMERICS,SCALE
from .optical_model import native_document,normalize
from .io import system_from_dict
from .analysis import wavelength_system,spot_statistics
from .illumination import fields,spectral_samples
from .pupil_state import sample_pupil_state,aim_normalized_pupil,resolve_stop,pupil_mask,field_axes


class PupilPhaseSamplingError(ValueError):
    def __init__(self,size,step,limit):
        # A power-of-two interval count keeps pupil and padded FFT grids usable.
        required=int(2**np.ceil(np.log2((size-1)*step/limit)))+1
        self.required_grid_size=required
        self.phase_step_cycles=float(step)
        super().__init__(f'瞳相位相邻样本差 {step:.3g} 周期，超过 {limit} 周期；请保持孔径并将瞳网格至少加密到 {required}，不返回混叠 PSF/MTF')


def scalar_transfer(state,fft_size,defocus_mm=0.):
    if getattr(state,'afocal',False):
        raise ValueError('无焦准直光束：已给出波前 OPD、光扇与接收面落点分布；焦面空间频率 PSF/MTF 需经聚焦镜成像后计算')
    size=len(state.grid_axis_mm)
    if fft_size<2*(size-1):raise ValueError('FFT size must cover at least twice the sampled pupil diameter')
    if state.angular_na()>NUMERICS['scalar_image_na_limit']:
        raise ValueError('该场像方 NA 超出当前标量近轴 PSF/MTF 覆盖；几何追迹和几何 MTF 仍可使用，高 NA 矢量成像需独立模型')
    phase=state.wavefront_nm(defocus_mm)
    sampled=np.full((size,size),np.nan);sampled.ravel()[state.grid_indices[state.valid]]=phase[state.valid]/state.wavelength_nm
    steps=np.concatenate([np.diff(sampled,axis=0).ravel(),np.diff(sampled,axis=1).ravel()]);steps=steps[np.isfinite(steps)]
    if not len(steps):raise ValueError('有效瞳缺少相邻样本，无法验证相位采样；请加密瞳网格')
    max_step=float(np.max(abs(steps)))
    if max_step>NUMERICS['pupil_phase_step_cycles']:
        raise PupilPhaseSamplingError(size,max_step,NUMERICS['pupil_phase_step_cycles'])
    pupil=np.zeros((size,size),dtype=np.complex128)
    pupil.ravel()[state.grid_indices[state.valid]]=np.exp(2j*np.pi*phase[state.valid]/state.wavelength_nm)
    padded=np.zeros((fft_size,fft_size),dtype=np.complex128)
    start=(fft_size-size)//2;padded[start:start+size,start:start+size]=pupil
    amplitude=np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(padded)))
    psf=abs(amplitude)**2
    if psf.sum()<=0:raise ValueError('No valid pupil power')
    psf/=psf.sum()
    dx_pupil=abs(state.grid_axis_mm[1]-state.grid_axis_mm[0])
    distance=abs(state.chief_image_mm[2]-state.pupil['exit_z_mm']+defocus_mm)
    dx=state.wavelength_nm*SCALE['nm_to_mm']*distance/(state.image_index*fft_size*dx_pupil)
    if 'working_fnumber'in state.pupil:
        dx=state.wavelength_nm*SCALE['nm_to_mm']*state.pupil['working_fnumber']*2*state.pupil['exit_radius_mm']/(fft_size*dx_pupil)
    if not dx>0:raise ValueError('Reference pupil and image plane coincide')
    x=(np.arange(fft_size)-fft_size//2)*dx
    frequency=np.fft.fftshift(np.fft.fftfreq(fft_size,dx))
    otf=np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psf)))
    otf/=otf[fft_size//2,fft_size//2]
    # Linearize the spherical reference on the fixed global-Z image plane.
    # Its transverse Hessian is (I - s_xy s_xy^T)/R. Relative to 1/Z this
    # gives cos(gamma)^3 in T and cos(gamma) in S. Using the on-axis scale
    # for both axes incorrectly changes off-axis physical MTF frequencies.
    chief=np.asarray(state.chief_direction);chief=chief/np.linalg.norm(chief)
    mapping=abs(chief[2])*(np.eye(2)-np.outer(chief[:2],chief[:2]))
    if np.linalg.det(mapping)<=1e-12:raise ValueError('Grazing chief ray is outside the fixed-Z scalar image mapping')
    basis=np.linalg.inv(mapping)*state.pupil.get('fft_orientation',1.)
    return dict(psf=psf,x_mm=x,frequency_lp_mm=frequency,otf=otf,dx_mm=dx,image_basis=basis)


def _axis_xy(axis):
    if np.isscalar(axis):return np.eye(2)[int(axis)]
    vector=np.asarray(axis,dtype=float)
    if vector.shape!=(2,)or not np.isfinite(vector).all()or np.linalg.norm(vector)==0:raise ValueError('A finite transverse axis is required')
    return vector/np.linalg.norm(vector)


def _otf_curve(transfer,frequencies,axis):
    f=transfer['frequency_lp_mm'];basis=_axis_xy(axis)
    # RegularGridInterpolator is indexed [fy, fx], while physical bases are [x,y].
    physical=np.asarray(frequencies)[:,None]*basis
    points=(physical@transfer.get('image_basis',np.eye(2)))[:,::-1]
    return RegularGridInterpolator((f,f),transfer['otf'],bounds_error=False,fill_value=0.)(points)


def geometric_otf(state,frequencies,axis,defocus_mm=0.,reference_xy=None):
    good=state.valid&np.isfinite(state.image_position_mm).all(axis=1)
    if not good.any():return np.zeros(len(frequencies),complex)
    basis=_axis_xy(axis)
    p=(state.image_position_mm[good,:2]+defocus_mm*state.image_direction[good,:2]/state.image_direction[good,2,None])@basis
    origin=(state.chief_image_mm[:2]if reference_xy is None else np.asarray(reference_xy))@basis
    return np.exp(-2j*np.pi*frequencies[:,None]*(p[None,:]-origin)).mean(axis=1)


def _display_psf(transfer):
    # Bin sums preserve display power. The FFT calculation is not downsampled.
    psf=transfer['psf'];n=len(psf);stride=max(1,n//128)
    values=psf.reshape(n//stride,stride,n//stride,stride).sum(axis=(1,3))
    x=transfer['x_mm'].reshape(-1,stride).mean(axis=1)
    xx,yy=np.meshgrid(transfer['x_mm'],transfer['x_mm']);basis=transfer.get('image_basis',np.eye(2))
    positions=np.column_stack((xx.ravel(),yy.ravel()))@basis.T
    r=np.linalg.norm(positions,axis=1);order=np.argsort(r);energy=np.cumsum(psf.ravel()[order])
    r95=float(np.interp(.95,energy,r[order]));radii=np.linspace(0,max(r95*1.4,transfer['dx_mm']),65)
    enclosed=np.interp(radii,r[order],energy,left=0,right=1)
    return dict(values=values.tolist(),x_mm=x.tolist(),image_basis=basis.tolist(),coordinate_system='Physical global image XY = image_basis @ FFT grid uv; scalar fixed-Z mapping',pixel_weight_sum=float(values.sum()),normalization='sum of PSF pixel weights = 1',
                source_fft_size=n,display_bin=stride,encircled_energy=dict(radius_mm=radii.tolist(),fraction=enclosed.tolist()))


def _fan(system,source,field,state,samples,reference_xy):
    rho=np.linspace(-1.,1.,samples)
    result={}
    for name,basis in field_axes(source,field).items():
        targets=rho[:,None]*basis
        traced,lit,_=aim_normalized_pupil(system,source,field,state.pupil,targets)
        valid=pupil_mask(traced.valid,lit,state.pupil.get('pupil_scope','illuminated'))
        values=((traced.position_mm[:,:2]-reference_xy)@basis)*SCALE['mm_to_um']
        result[name]=dict(pupil=rho.tolist(),aberration_um=[float(v)if keep else None for v,keep in zip(values,valid)],valid=valid.tolist(),axis_xy=basis.tolist())
    result['reference_xy_mm']=np.asarray(reference_xy).tolist()
    result['reference']='common primary-wavelength chief image for this field; lateral color retained'
    return result


def _field_curvature(system,source,field,state):
    offset=.02;out={}
    for name,basis in field_axes(source,field).items():
        targets=np.array([-offset,0,offset])[:,None]*basis
        traced,lit,_=aim_normalized_pupil(system,source,field,state.pupil,targets)
        if not (pupil_mask(traced.valid,lit,state.pupil.get('pupil_scope','illuminated'))).all():out[name]=None;continue
        p=traced.position_mm[:,:2]@basis;slope=(traced.direction[:,:2]@basis)/traced.direction[:,2]
        d=slope-slope.mean();den=float(d@d)
        out[name]=None if den<1e-25 else float(-np.dot(p-p.mean(),d)/den)
    return dict(**out,units='mm',reference='declared image plane, +Z defocus',sample_fraction=.02,
                method='three parabasal rays, least-squares transverse focus; not through-focus MTF')


def seidel_basis_fit(states):
    """Diagnostic fit to third-order wave-aberration basis, not surface sums.

    Independent per-field pistons and global defocus are nuisance terms.
    Distortion is taken from chief-ray geometry, not an unobservable pupil tilt.
    Full-aperture higher orders can contaminate these diagnostic coefficients;
    the residual and basis rank are therefore always reported.
    """
    if not states:return dict(available=False,reason='No pupil states')
    max_field=max(np.linalg.norm(s.chief_image_mm[:2])for s in states)
    if max_field<=1e-12:return dict(available=False,reason='At least one nonzero field is required')
    design=[];values=[]
    for i,s in enumerate(states):
        radius=s.pupil['exit_radius_mm'];axes=s.reference.get('field_axes_xy',{'tangential':[0.,1.],'sagittal':[1.,0.]})
        x=s.xy_mm@np.asarray(axes['sagittal'])/radius;y=s.xy_mm@np.asarray(axes['tangential'])/radius;q=x*x+y*y
        h=np.linalg.norm(s.chief_image_mm[:2])/max_field
        pistons=np.zeros((len(x),len(states)));pistons[:,i]=1.
        matrix=np.column_stack((pistons,q,q*q,h*y*q,h*h*y*y,h*h*q))
        design.append(matrix[s.valid]);values.append(s.wavefront_nm()[s.valid])
    matrix=np.vstack(design);target=np.concatenate(values)
    coefficients,residuals,rank,_=np.linalg.lstsq(matrix,target,rcond=None)
    names=['spherical','coma','astigmatism','field_curvature']
    return dict(available=True,coefficients_nm=dict(zip(names,coefficients[-4:].tolist())),
                basis=['rho^4','H*y*rho^2','H^2*y^2','H^2*rho^2'],rank=int(rank),columns=matrix.shape[1],
                residual_rms_nm=float(np.sqrt(np.mean((matrix@coefficients-target)**2))),
                definition='Seidel-like wavefront basis diagnostic; uniform exit-pupil samples; H normalized by maximum chief image height',
                limitations='Not classical per-surface Seidel sums; higher orders and reference choices affect this full-pupil fit; distortion is measured separately from chief-ray geometry')


def _distortion(system,source,field_list,pupil,states):
    from .models import rotation_xyz
    reference_source=copy.deepcopy(source);reference_source['rotation']=[0.,0.,0.]
    axis=dict(id='paraxial',offset_mm=[-source['position'][0],-source['position'][1],0.],tilt_deg=[0.,0.],weight=1.)
    origin,_,_=aim_normalized_pupil(system,reference_source,axis,pupil,np.zeros((1,2)))
    perturbed=copy.deepcopy(axis)
    if source['kind']=='point':perturbed['offset_mm'][1]+=1e-4;parameter=1e-4
    else:perturbed['tilt_deg'][0]=-1e-4;parameter=np.tan(np.deg2rad(1e-4))
    tiny,_,_=aim_normalized_pupil(system,reference_source,perturbed,pupil,np.zeros((1,2)))
    magnification=(tiny.position_mm[0,1]-origin.position_mm[0,1])/parameter
    results=[]
    for field,state in zip(field_list,states):
        if source['kind']=='point':coordinate=np.array(source['position'][:2])+field['offset_mm'][:2]
        else:
            rotation=rotation_xyz(source['rotation'])@rotation_xyz([*field['tilt_deg'],field.get('roll_deg',0.)]);k=rotation[:,2];coordinate=k[:2]/k[2]
        paraxial=origin.position_mm[0,:2]+magnification*coordinate
        delta=state.chief_image_mm[:2]-paraxial
        ideal_radius=np.linalg.norm(paraxial-origin.position_mm[0,:2])
        fraction=None if ideal_radius<=1e-12 else float(100*np.dot(delta,paraxial-origin.position_mm[0,:2])/ideal_radius**2)
        results.append(dict(field_id=field['id'],chief_xy_mm=state.chief_image_mm[:2].tolist(),reference_xy_mm=paraxial.tolist(),distortion_percent=fraction))
    return dict(points=results,reference='first-order on-axis chief-ray derivative; finite-object magnification or f*tan(theta)',paraxial_scale=float(magnification))


def analyze_performance(raw,options,progress=None):
    model=normalize(raw);doc=native_document(model);base=system_from_dict(doc);source=model['illumination'];field_list=fields(source)
    virtual_ids=tuple(doc.get('virtual_surfaces',()))
    afocal_hint=bool(model.get('metadata',{}).get('afocal_image_space',False))
    samples=spectral_samples(source);wavelengths=[s[0]for s in samples];weights=[s[1]for s in samples]
    stop=resolve_stop(base,source,model['analysis'].get('stop_id'),virtual_ids)
    outputs=[];failures=[];all_states=[];systems={};done=0;total=len(field_list)*len(wavelengths)
    frequencies=np.linspace(0,options['max_frequency_lp_mm'],129)
    defocus=np.linspace(-options['defocus_span_mm'],options['defocus_span_mm'],options['defocus_samples'])
    extra_pupil_kw=dict(virtual_ids=virtual_ids,afocal_hint=afocal_hint) if (virtual_ids or afocal_hint) else {}
    scope=options.get('pupil_scope','illuminated')
    if scope!='illuminated':extra_pupil_kw['pupil_scope']=scope
    for lam,weight in zip(wavelengths,weights):
        if weight<=0:continue
        system=wavelength_system(base,lam,doc.get('dispersion'));systems[lam]=system
        for field in field_list:
            try:
                state=sample_pupil_state(system,source,field,stop_id=stop,grid_size=options['grid_size'],pupil_fraction=options['pupil_fraction'],wavelength_weight=float(weight),pupil_sampling=options['pupil_sampling'],**extra_pupil_kw)
                if not state.valid.any():raise ValueError('No illuminated, unvignetted pupil samples')
                wave=state.wavefront_nm();values=wave[state.valid]
                item=dict(field_id=field['id'],field_weight=field['weight'],wavelength_nm=lam,wavelength_weight=float(weight),
                          spot=spot_statistics(state.image_position_mm,valid=state.valid),spot_xy_mm=state.image_position_mm[state.valid,:2].tolist(),
                          chief_image_mm=state.chief_image_mm.tolist(),chief_direction=state.chief_direction.tolist(),
                          wavefront=dict(opd_nm=wave.tolist(),valid=state.valid.tolist(),pupil_xy_mm=state.xy_mm.tolist(),grid_indices=state.grid_indices.tolist(),grid_axis_mm=state.grid_axis_mm.tolist(),grid_size=options['grid_size'],rms_nm=float(np.sqrt(np.mean(values**2))),pv_nm=float(np.ptp(values)),reference=state.reference),
                          pupil_coverage=float(state.valid.mean()),received_spectral_weight=float(weight*state.valid.mean()),image_na=state.angular_na(),pupil=state.pupil)
                try:item['field_curvature']=_field_curvature(system,source,field,state)
                except ValueError as exc:item['field_curvature']=dict(available=False,reason=str(exc))
                try:
                    transfer=scalar_transfer(state,options['fft_size']);item['psf']=_display_psf(transfer)
                    item['psf']['model']='scalar uniform amplitude on declared pupil quadrature; local spherical-reference Fourier mapping to fixed global-Z image plane'
                    item['_transfer']=transfer
                except ValueError as exc:item['psf']=dict(available=False,reason=str(exc));item['_transfer']=None
                all_states.append(state);outputs.append(item)
            except (ValueError,np.linalg.LinAlgError)as exc:
                failure=dict(field_id=field['id'],wavelength_nm=lam,reason=str(exc))
                if hasattr(exc,'diagnostics'):failure['diagnostics']=exc.diagnostics
                failures.append(failure)
            done+=1
            if progress:progress(dict(phase='pupil',completed=done,total=total))
    if not outputs:raise ValueError('; '.join(f['reason'] for f in failures))
    # All colors of a field share one chief reference in the ray fan. Removing
    # each color's own chief would suppress the lateral chromatic aberration.
    for field in field_list:
        entries=[(s,o)for s,o in zip(all_states,outputs)if s.field_id==field['id']]
        if not entries:continue
        primary=min(entries,key=lambda pair:abs(pair[0].wavelength_nm-source['lambda_nm']))[0]
        for state,item in entries:
            try:
                item['ray_fan']=_fan(systems[state.wavelength_nm],source,field,state,options['fan_samples'],primary.chief_image_mm[:2])
                item['ray_fan']['reference_wavelength_nm']=primary.wavelength_nm
            except ValueError as exc:item['ray_fan']=dict(available=False,reason=str(exc))
    field_results=[]
    for field in field_list:
        entries=[(s,o)for s,o in zip(all_states,outputs)if s.field_id==field['id']]
        if not entries:continue
        reference=entries[0][0].chief_image_mm[:2];mtf=dict(frequency_lp_mm=frequencies.tolist());through=dict(defocus_mm=defocus.tolist(),frequency_lp_mm=options['mtf_frequency_lp_mm'],failures=[])
        total_weight=sum(o['received_spectral_weight']for _,o in entries)
        def band_weight(output):return output['received_spectral_weight']
        has_scalar=all(o['_transfer']is not None for _,o in entries)
        axes=field_axes(source,field)
        for name,axis in axes.items():
            geometric=sum(band_weight(o)*geometric_otf(s,frequencies,axis,reference_xy=reference)for s,o in entries)/total_weight
            mtf['geometric_'+name]=abs(geometric).tolist()
            if has_scalar:
                combined=sum(band_weight(o)*_otf_curve(o['_transfer'],frequencies,axis)*np.exp(-2j*np.pi*frequencies*((s.chief_image_mm[:2]-reference)@axis))for s,o in entries)/total_weight
                mtf['diffraction_'+name]=np.clip(abs(combined),0,1).tolist()
            through['geometric_'+name]=[]
            through['diffraction_'+name]=[]if has_scalar else None
        for dz in defocus:
            # Both directions consume the same complex 2D transfer, computed once.
            try:transfers=[o['_transfer']if dz==0 else scalar_transfer(s,options['fft_size'],float(dz))for s,o in entries]if has_scalar else[]
            except ValueError as exc:
                transfers=[]
                failure=dict(defocus_mm=float(dz),reason=str(exc))
                if hasattr(exc,'required_grid_size'):failure['required_grid_size']=exc.required_grid_size
                through['failures'].append(failure)
            f=np.array([options['mtf_frequency_lp_mm']])
            for name,axis in axes.items():
                through['geometric_'+name].append(float(abs(sum(band_weight(o)*geometric_otf(s,f,axis,dz,reference)for s,o in entries)[0]/total_weight)))
                if has_scalar:
                    if not transfers:
                        through['diffraction_'+name].append(None);continue
                    value=0j
                    for (s,o),tr in zip(entries,transfers):
                        shift=(s.defocus_center(dz)[:2]-reference)@axis
                        value+=band_weight(o)*_otf_curve(tr,f,axis)[0]*np.exp(-2j*np.pi*f[0]*shift)
                    through['diffraction_'+name].append(float(min(1,abs(value/total_weight))))
        through['sampling_complete']=has_scalar and not through['failures']
        field_results.append(dict(field_id=field['id'],mtf=mtf,through_focus=through,field_axes_xy={k:v.tolist()for k,v in axes.items()},
                                 spectral_weights=[dict(wavelength_nm=s.wavelength_nm,input_weight=s.wavelength_weight,pupil_coverage=o['pupil_coverage'],received_weight=o['received_spectral_weight'],normalized_weight=o['received_spectral_weight']/total_weight)for s,o in entries]))
    first_wavelength=all_states[0].wavelength_nm;states=[s for s in all_states if s.wavelength_nm==first_wavelength]
    try:distortion=_distortion(systems[first_wavelength],source,[f for f in field_list if any(s.field_id==f['id']for s in states)],states[0].pupil,states)
    except (ValueError,np.linalg.LinAlgError)as exc:distortion=dict(available=False,reason=str(exc))
    distortion['wavelength_nm']=first_wavelength
    for output in outputs:output.pop('_transfer')
    return dict(schema='ope-performance-v1',model=model,analyses=outputs,fields=field_results,distortion=distortion,seidel_basis=seidel_basis_fit(states),failures=failures,
                stop_id=stop,sampling=dict(pupil_scope=scope,grid_size=options['grid_size'],fan_samples=options['fan_samples'],pupil_fraction=options['pupil_fraction'],fft_size=options['fft_size'],pupil_sampling=options['pupil_sampling'],measure='uniform physical STOP area'if options['pupil_sampling'] in ('normalized_stop','aimed_stop')else'uniform Cartesian exit-pupil area'),
                conventions=dict(spot_reference='centroid, image global X/Y mm',ray_fan_reference='common primary-wavelength chief per field; T radial / S orthogonal in global XY; um',
                                 wavefront='fixed actual exit-plane eikonal relative to declared chief-image reference sphere; piston only',
                                 mtf='incoherent spectral sum of complex OTFs on one physical frequency grid; geometric and scalar diffraction models reported separately',
                                 spectral_measure='incident spectrum weights times valid fraction of each declared uniform pupil quadrature; normalized over received weights, not absolute radiometry or Fresnel/apodization throughput',
                                 through_focus='fixed spatial frequency; image-plane +Z displacement in mm; reference center follows chief-ray intersection; same optics and pupil',
                                 scalar_na_limit=NUMERICS['scalar_image_na_limit']),
                warnings=(['Point-field performance uses uniform pupil quadrature and excludes the extended source distribution. Use trace for illuminated detector results.'] if 'extended' in source else []) + ['Scalar pupil FFT uses uniform amplitude on the declared pupil quadrature and a local Fourier image mapping; it is not a high-NA vector PSF or absolute detector irradiance.',
                          'Seidel basis is an OPD fit with reported residual/rank, not classical per-surface Seidel sums.'])
