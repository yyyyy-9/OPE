"""Deterministic controlled prescriptions; not commercial/high-NA lens designs."""
from dataclasses import replace
import numpy as np
from .models import Surface,System,Aperture,Rays
from .core import trace
from .wavefront import ReferenceSphere,opd


def pupil(count,radius_mm=1.,seed=42):
    """Uniform area disk, deterministic seed, includes chief ray as sample zero."""
    if type(count) is not int or count<1:raise ValueError('positive integer count required')
    rng=np.random.default_rng(seed);r=radius_mm*np.sqrt(rng.random(count));a=2*np.pi*rng.random(count)
    xy=np.column_stack((r*np.cos(a),r*np.sin(a)));xy[0]=0
    return xy


def bench_system(surface_count=20):
    if surface_count not in (20,50):raise ValueError('benchmark systems have 20 or 50 total surfaces')
    out=[];pairs=(surface_count-2)//2;ap=Aperture(width_mm=30,height_mm=30)
    for i in range(pairs):
        z=10+6*i
        out.extend((Surface(f'front_{i}',origin_mm=(0,0,z),radius_mm=5000.,conic=-.2,asphere=(1e-10,),n_after=1.5,aperture=ap),
            Surface(f'back_{i}',origin_mm=(0,0,z+2),radius_mm=-5000.,n_before=1.5,aperture=ap)))
    out.append(Surface('phase',kind='phase',origin_mm=(0,0,25.),aperture=ap,phase_radius_mm=3.))
    out.append(Surface('readout',kind='detector',origin_mm=(0,0,10+6*pairs+30),aperture=ap))
    out.sort(key=lambda s:s.origin_mm[2])
    return System(tuple(out))


def inverse_demo(method='torch-lbfgs',count=129,max_iterations=60):
    from .optimize import fit_phase
    ap=Aperture(width_mm=25,height_mm=25)
    # Internal phase is before a finite thick singlet; every fit re-traces both faces.
    system=System((Surface('phase',kind='phase',origin_mm=(0,0,10),aperture=ap,phase_radius_mm=2.),
        Surface('front',origin_mm=(0,0,40),radius_mm=75.,n_after=1.5,aperture=ap),
        Surface('back',origin_mm=(0,0,45),radius_mm=-75.,n_before=1.5,aperture=ap),
        Surface('pupil_readout',kind='plane',origin_mm=(0,0,50),aperture=ap)))
    xy=pupil(count,1.5);truth=np.array([4.,-3.,25.,-8.,4.,3.,-2.,1.])
    fields=[];held=[]
    for angle in [(0.,0.),(8.,-5.),(-7.,6.),(4.,9.)]:
        rays=Rays.collimated(xy,angle)
        # Oblique collimated plane-wave launch phase at z=0 (constant phase offset irrelevant).
        rays.opl_mm=(rays.position_mm*rays.direction).sum(axis=1)
        nominal=trace(system,rays)
        ref=ReferenceSphere(tuple(nominal.position_mm[0]+75*nominal.direction[0]),
            tuple(nominal.position_mm[0]),float(nominal.opl_mm[0]))
        target=trace(system,rays,overrides={'phase':{'phase_coeff_nm':truth}})
        datum={'rays':rays,'reference':ref,'target_opd_nm':opd(target,ref)['opd_nm']}
        (held if len(fields)==3 else fields).append(datum)
    result=fit_phase(system,fields,'phase',method=method,max_iterations=max_iterations)
    held_xy=pupil(count+38,1.5,seed=73)
    # Independent field and independent fixed pupil sampling.
    angle=(4.,9.);rays=Rays.collimated(held_xy,angle);rays.opl_mm=(rays.position_mm*rays.direction).sum(1)
    nom=trace(system,rays);ref=ReferenceSphere(tuple(nom.position_mm[0]+75*nom.direction[0]),tuple(nom.position_mm[0]),float(nom.opl_mm[0]))
    observed=opd(trace(system,rays,overrides={'phase':{'phase_coeff_nm':truth}}),ref)['opd_nm']
    fitted=opd(trace(system,rays,overrides={'phase':{'phase_coeff_nm':result['coeff_nm']}}),ref)['opd_nm']
    result.update({'held_out_rms_nm':float(np.sqrt(np.mean((observed-fitted)**2))),
        'held_out_samples':len(held_xy),'training_samples_per_field':count,
        'synthetic_reference_coeff_nm':truth.tolist(),'pupil_labels':'fixed entrance-pupil coordinates',
        'scope':'synthetic identifiability and nonlinear re-tracing check; no measured wavefront or apparatus accuracy claim'})
    return result
