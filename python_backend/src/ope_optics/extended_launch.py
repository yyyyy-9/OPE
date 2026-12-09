"""Vectorized launch adapter shared by all ray schedulers using extended sources."""
import numpy as np
from .extended_source import angular_modes, spatial_quadrature, validate_extended
from .illumination import fields, spectral_samples
from .models import rotation_xyz

# Prevent accidentally materializing a tensor product as millions of Python
# dictionaries in a list-based scheduler. The SoA adapter needs only admitted rays.
MAX_LIST_RAYS = 500_000


def launch_arrays(source, max_rays=None, *, list_limit=False):
    validate_extended(source)
    samples,sw = spatial_quadrature(source)
    keep=sw>0
    if not keep.all():
        samples,sw=samples[keep],sw[keep]
    modes = angular_modes(source)
    measured = source['extended'].get('angular')=='rays'
    npos=len(sw)
    field_list=fields(source)
    waves=spectral_samples(source,source.get('fixed_lambda_nm'))
    nlocal=npos if measured else npos*len(modes)
    count=nlocal*len(field_list)*len(waves)
    if list_limit and count>MAX_LIST_RAYS:
        raise ValueError(f'Extended source requested {count} rays; the scalar/list scheduler supports '
                         f'{MAX_LIST_RAYS} at a time. Reduce spatial or angular sampling.')
    n=count if max_rays is None else min(max_rays,count)
    index=np.arange(n,dtype=np.int64)
    group,loc=np.divmod(index,nlocal)
    if measured:mode=pos=loc
    else:mode,pos=np.divmod(loc,npos)
    field,wave=np.divmod(group,len(waves))
    frame=rotation_xyz(source['rotation'])
    k_local=np.column_stack([np.tan(modes[mode,:2]*.001),np.ones(n)])
    k_local/=np.linalg.norm(k_local,axis=1)[:,None]
    # Aperture placement transforms positions. A field tilt rotates the angular
    # spectrum about that aperture without rotating the aperture itself.
    P=samples[pos]@frame[:,:2].T
    K=np.empty((n,3))
    lam=np.asarray(waves)[wave,0]
    fw=np.array([f['weight'] for f in field_list],float)
    fw/=fw.sum()
    for i,f in enumerate(field_list):
        rows=field==i
        if rows.any():
            P[rows]+=np.asarray(source['position'])+np.asarray(f['offset_mm'])
            R=frame@rotation_xyz([*f['tilt_deg'],f.get('roll_deg',0.)])
            K[rows]=k_local[rows]@R.T
            for offset in f.get('wavelength_offsets',[]):
                P[rows & (lam==offset['wavelength_nm'])]+=np.asarray(offset['offset_mm'])
    w=sw[pos]*fw[field]*np.asarray(waves)[wave,1]
    if not measured:w*=modes[mode,2]
    if np.any(w==0):
        raise ValueError('Joint spatial, angular or spectral sample power underflowed; reduce sampling dynamic range')
    return dict(P=P,K=K,W=w,W0=w.copy(),lam=lam,field_idx=field.astype(np.int32),
                field_ids=[f['id'] for f in field_list],pupil_center=(samples[pos]==0).all(axis=1),
                spatial_id=loc+1,source_id=index+1,angle_mode_index=mode,
                total_released=count,launched_power=1.,source_rejected_count=count-n,
                source_truncated_power=max(0.,1.-float(w.sum())) if n<count else 0.)


def launch_records(source):
    a=launch_arrays(source,list_limit=True)
    ids=a['field_ids']
    return [dict(id=f's{i+1}',source_id=i+1,field_id=ids[fi],field_index=int(fi),
                 field_count=len(ids),spatial_id=int(a['spatial_id'][i]),
                 angle_mode_index=int(a['angle_mode_index'][i]),pupil_center=bool(a['pupil_center'][i]),
                 p=a['P'][i], k=a['K'][i],lambda_nm=float(a['lam'][i]),
                 delta_pm=float((a['lam'][i]-source['lambda_nm'])*1000),weight=float(a['W'][i]))
            for i,fi in enumerate(a['field_idx'])]

