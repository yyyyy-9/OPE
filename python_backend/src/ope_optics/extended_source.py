"""Extended finite sources. Angular coordinates are local projected angles in mrad.

All quadratures return unit total power on the retained domain. Position and
angle quadrature are independent except for a joint measured ray list.
"""
import math
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

_ALLOWED = {'spatial','waist_mm','order','separable','intensity_map','angular','width','angle_samples','cutoff_sigma',
            'table','rays','sampler','seed','power_w'}
MAX_ROWS = 100_000
MAX_AXIS_SAMPLES = 512
# A tangent pair parameterizes only the forward hemisphere.
_FORWARD = math.pi * 500
_FWHM_SIGMA = math.sqrt(8 * math.log(2))


def _scalar(x):
    return type(x) in (float, int) and math.isfinite(x)


def _rows(value, n, label):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_ROWS:
        raise ValueError(f'{label} must contain 1..{MAX_ROWS} rows')
    if any(not isinstance(r,list) or len(r)!=n or not all(map(_scalar,r)) for r in value):
        raise ValueError(f'{label} requires rows of {n} finite numbers')
    a = np.asarray(value, dtype=float)
    if np.any(abs(a[:, -3:-1]) >= _FORWARD) or a[:, -1].min() < 0 or a[:, -1].max() <= 0:
        raise ValueError(f'{label} requires forward projected angles and nonnegative powers with positive total')
    return a[a[:, -1] > 0]


def _width(ext):
    return ext.get('width', 'fwhm' if ext.get('angular') == 'gaussian' else 'full')


def _angles(s):
    return np.array([s['divergence_x_mrad'], s['divergence_y_mrad']], float)


def validate_extended(s):
    e = s['extended']
    if not isinstance(e,dict) or set(e)-_ALLOWED:
        raise ValueError('illumination.extended must be an object with supported source keys')
    if s.get('kind') != 'finite' or s.get('sampling','grid') != 'grid':
        raise ValueError('Extended illumination needs a finite source and grid launch convention')
    angular=e.get('angular','uniform')
    if angular not in ('uniform','gaussian','cone','lambertian','table','rays'):
        raise ValueError('Unknown extended angular distribution')
    spatial=e.get('spatial','uniform')
    if spatial not in ('uniform','gaussian','super_gaussian','map'):
        raise ValueError('Unknown extended spatial distribution')
    if spatial in ('gaussian','super_gaussian'):
        waist=e.get('waist_mm')
        if not isinstance(waist,list) or len(waist)!=2 or not all(_scalar(x) and x>0 for x in waist):
            raise ValueError('waist_mm must specify two positive intensity 1/e² radii')
    if type(e.get('separable',False)) is not bool:
        raise ValueError('separable must be a boolean')
    if spatial=='map':
        _validate_map(e.get('intensity_map'))
    if type(e.get('order',2)) is not int or not 1<=e.get('order',2)<=32:
        raise ValueError('Super-Gaussian order must be an integer in 1..32')
    counts=e.get('angle_samples',[9,9])
    if not isinstance(counts,list) or len(counts)!=2 or not all(type(n) is int and 1<=n<=MAX_AXIS_SAMPLES for n in counts):
        raise ValueError(f'angle_samples must be two integers in 1..{MAX_AXIS_SAMPLES}')
    seed=e.get('seed',0)
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError('seed must be a nonnegative 32-bit integer')
    if e.get('sampler','grid') not in ('grid','random','sobol'):
        raise ValueError('Unknown extended sampler')
    if 'power_w' in e and not (_scalar(e['power_w']) and e['power_w']>0):
        raise ValueError('power_w must be finite and positive')
    d = _angles(s)
    width = _width(e)
    if angular == 'gaussian':
        if width not in ('sigma','fwhm','full_1e2'):
            raise ValueError('Gaussian width must be sigma, fwhm or full_1e2')
        cut=e.get('cutoff_sigma',4.)
        if not _scalar(cut) or not 0 < cut <= 10 or (d / _sigma_divisor(width) * cut >= _FORWARD).any():
            raise ValueError('Gaussian cutoff_sigma must be in (0,10] and keep both projected angles forward')
    elif angular not in ('table','rays'):
        if width not in ('full','half'):
            raise ValueError('Uniform interval or cone width must be full or half')
        if angular in ('cone','lambertian') and d[0]!=d[1]:
            raise ValueError('Circular cone needs equal x and y divergence')
    if angular == 'table':
        _rows(e.get('table'),3,'table')
    if angular == 'rays':
        if spatial != 'uniform' or e.get('sampler','grid')!='grid':
            raise ValueError('Measured joint rays specify their own position, direction and power. Select uniform/grid.')
        a=_rows(e.get('rays'),5,'rays')
        pos=a[:,:2]/np.array([s['width_mm'],s['width_mm'] if s['shape']=='circle' else s['height_mm']])*2
        outside=(abs(pos).max(axis=1)>1+1e-12 if s['shape']=='rectangle' else (pos*pos).sum(axis=1)>1+1e-12)
        if outside.any():
            raise ValueError('A measured ray is outside the declared emitting aperture')


def _sigma_divisor(width):
    return {'sigma':1.,'fwhm':_FWHM_SIGMA,'full_1e2':4.}[width]


def _validate_map(m):
    if not isinstance(m,dict) or set(m)!={'x_mm','y_mm','values'}:
        raise ValueError('intensity_map needs x_mm, y_mm and values[y][x]')
    for axis in ('x_mm','y_mm'):
        v=m[axis]
        if (not isinstance(v,list) or len(v)<2 or not all(map(_scalar,v))
                or any(a>=b for a,b in zip(v,v[1:]))):
            raise ValueError(f'intensity_map.{axis} must be a strictly increasing finite axis of at least 2 nodes')
    a=m['values']
    if (not isinstance(a,list) or len(a)!=len(m['y_mm'])
            or any(not isinstance(row,list) or len(row)!=len(m['x_mm'])
                   or any(not _scalar(x) or x<0 for x in row) for row in a)
            or not any(any(row) for row in a)):
        raise ValueError('intensity_map.values must be nonnegative finite linear irradiance, '
                         'with one row per Y, one column per X, and a positive maximum')


def _map_intensity(m, xy):
    # The measured relative irradiance may use any linear scale. Dividing
    # by its maximum before interpolation also handles very large inputs.
    x,y=np.asarray(m['x_mm']),np.asarray(m['y_mm'])
    v=np.asarray(m['values'],dtype=float)
    u,w=xy[...,0],xy[...,1]
    i=np.clip(np.searchsorted(x,u,side='right')-1,0,len(x)-2)
    j=np.clip(np.searchsorted(y,w,side='right')-1,0,len(y)-2)
    a=np.clip((u-x[i])/(x[i+1]-x[i]),0,1)
    b=np.clip((w-y[j])/(y[j+1]-y[j]),0,1)
    peak=v.max()
    z=(1-b)*((1-a)*(v[j,i]/peak)+a*(v[j,i+1]/peak))+b*((1-a)*(v[j+1,i]/peak)+a*(v[j+1,i+1]/peak))
    return np.where((u>=x[0])&(u<=x[-1])&(w>=y[0])&(w<=y[-1]),z,0.)


def _normalise(w):
    w = np.asarray(w,dtype=float)
    v = w / w.max()
    return v / v.sum()


def _points(n, sampler, seed, stream):
    # Distinct streams prevent numerical correlation of angle and position.
    seed=np.random.SeedSequence([seed,stream])
    if sampler=='sobol':
        eng=qmc.Sobol(2,scramble=True,seed=np.random.default_rng(seed))
        return eng.random_base2((n-1).bit_length())[:n]
    return np.random.default_rng(seed).random((n,2))


def _unit_grid(nx,ny):
    x,y=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny)
    return np.column_stack([x.ravel(),y.ravel()])


def angular_modes(s):
    """Rows [projected local ax, ay in mrad, relative incoherent power]."""
    e=s['extended']; kind=e.get('angular','uniform')
    if kind in ('table','rays'):
        a=_rows(e[kind],3 if kind=='table' else 5,kind)[:,-3:].copy()
        a[:,2]=_normalise(a[:,2])
        return a
    width=_width(e); d=_angles(s); sampler=e.get('sampler','grid')
    nx,ny=e.get('angle_samples',[9,9])
    nx=nx if d[0] else 1
    ny=ny if d[1] else 1
    uv=_unit_grid(nx,ny) if sampler=='grid' else _points(nx*ny,sampler,e.get('seed',0),1)
    w=np.ones(len(uv))
    if kind=='gaussian':
        sig=d/_sigma_divisor(width); cut=e.get('cutoff_sigma',4.)
        if sampler=='grid':
            # Integrate smooth functions over the truncated *power* density.
            axes=[]; weights=[]
            for n,sigma in zip((nx,ny),sig):
                v,q=np.polynomial.legendre.leggauss(n) if n>1 else (np.zeros(1),np.ones(1))
                axes.append(v*cut*sigma);weights.append(q*np.exp(-.5*(cut*v)**2))
            a,b=np.meshgrid(*axes);xy=np.column_stack([a.ravel(),b.ravel()])
            w=np.outer(weights[1],weights[0]).ravel()
        else:
            q=ndtr(-cut)+uv*(ndtr(cut)-ndtr(-cut))
            q=np.clip(q,np.nextafter(0.,1.),np.nextafter(1.,0.))
            xy=np.clip(ndtri(q),-cut,cut)*sig
    elif kind in ('cone','lambertian'):
        h=d[0]*.001/(2 if width=='full' else 1)
        if kind=='cone':
            # Stable even for sub-microradian cones.
            theta=2*np.arcsin(np.sqrt(uv[:,0])*math.sin(h/2))
        else:
            theta=np.arcsin(np.sqrt(uv[:,0])*math.sin(h))
        phi=2*math.pi*uv[:,1]
        xy=np.arctan(np.column_stack([np.cos(phi),np.sin(phi)])*np.tan(theta)[:,None])*1000
    else:
        xy=(2*uv-1)*d/(2 if width=='full' else 1)
    return np.column_stack([xy,_normalise(w)])


def spatial_intensity(s, xy_mm):
    """Relative irradiance in the source aperture, scaled to the profile peak."""
    e=s['extended'];xy=np.asarray(xy_mm,float)
    if e.get('spatial','uniform')=='uniform':
        return np.ones(xy.shape[:-1])
    if e['spatial']=='map':
        return _map_intensity(e['intensity_map'],xy)
    order=e.get('order',2) if e['spatial']=='super_gaussian' else 1
    with np.errstate(over='ignore',under='ignore'):
        r2=(xy/np.asarray(e['waist_mm']))**2
        exponent=(r2**order).sum(axis=-1) if e.get('separable',False) else r2.sum(axis=-1)**order
        return np.exp(-2*exponent)


def spatial_quadrature(s):
    """Local spatial nodes in mm and normalized powers over the source aperture."""
    e=s['extended']
    if e.get('angular')=='rays':
        a=_rows(e['rays'],5,'rays')
        return a[:,:2], _normalise(a[:,-1])
    nx,ny=int(s['samples_x']),int(s['samples_y']);rect=s['shape']=='rectangle'
    sampler=e.get('sampler','grid')
    if sampler=='grid':
        def axis(n):
            if n==1:return np.zeros(1)
            if not rect and n%2==0:return 2*(np.arange(n)+.5)/n-1
            return np.linspace(-1,1,n)
        x,y=np.meshgrid(axis(nx),axis(ny))
        uv=np.column_stack([x.ravel(),y.ravel()])
        if not rect:uv=uv[(uv*uv).sum(axis=1)<=1+1e-12]
        w=np.prod(np.where(abs(uv)==1,.5,1.),axis=1) if rect else np.ones(len(uv))
    else:
        u=_points(nx*ny,sampler,e.get('seed',0),0)
        if rect:uv=2*u-1
        else:
            t=2*math.pi*u[:,1]
            uv=np.sqrt(u[:,0,None])*np.column_stack([np.cos(t),np.sin(t)])
        w=np.ones(len(uv))
    if not len(w):raise ValueError('No spatial samples inside the aperture')
    xy=uv*np.array([s['width_mm'],s['height_mm']])/2
    w*=spatial_intensity(s,xy)
    if not np.any(w>0):
        raise ValueError('No sample has representable source irradiance; refine spatial sampling or check the illuminated aperture')
    return xy,_normalise(w)


def source_diagnostics(s):
    """Numerical angular moments and physical distribution conventions before ray-budget clipping."""
    validate_extended(s)
    e=s['extended'];a=angular_modes(s);ang=a[:,:2];w=a[:,2]
    mean=w@ang
    cov=(ang-mean).T @ ((ang-mean)*w[:,None])
    xy,wp=spatial_quadrature(s)
    center=wp@xy
    dp=xy-center
    pos_cov=dp.T @ (dp*wp[:,None])
    measured=e.get('angular')=='rays'
    cross=(dp.T @ ((ang-mean)*w[:,None]) if measured else np.zeros((2,2)))
    from .illumination import fields, spectral_samples
    npos=int(np.count_nonzero(wp)); nlocal=npos if measured else npos*len(w)
    nlaunch=nlocal*len(fields(s))*len(spectral_samples(s,s.get('fixed_lambda_nm')))
    kind=e.get('angular','uniform')
    cut_fraction=(1-math.erf(e.get('cutoff_sigma',4.)/math.sqrt(2))**int(np.count_nonzero(_angles(s)))
                  if kind=='gaussian' else 0.)
    return dict(angular=kind,spatial=e.get('spatial','uniform'),width=(_width(e) if kind not in ('rays','table') else None),
                sampler=e.get('sampler','grid'),angle_sample_count=len(w),angular_mean_mrad=mean.tolist(),
                spatial_sample_count=npos,expected_ray_count=nlaunch,moment_frame='source-local before field offsets and tilts',
                position_mean_mm=center.tolist(),position_covariance_mm2=pos_cov.tolist(),position_angle_covariance_mm_mrad=cross.tolist(),
                angular_sigma_mrad=np.sqrt(np.diag(cov)).tolist(),angular_covariance_mrad2=cov.tolist(),
                angular_truncated_fraction=cut_fraction,normalized_power=1.,power_w=e.get('power_w'))

