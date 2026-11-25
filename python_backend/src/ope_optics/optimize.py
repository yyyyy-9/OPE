"""CPU nonlinear phase fit. Re-traces downstream intersections in every closure."""
import numpy as np
from .arrays import Arrays
from .core import trace
from .wavefront import opd


def fit_phase(system,fields,surface_id,*,initial_nm=None,max_iterations=60,method='torch-lbfgs',regularization=0.):
    """fields: list of {rays, reference, target_opd_nm, field_weight(optional)}.

    Targets are fixed-pupil OPD samples, never truth actuator coefficients.
    Fixed weights/masks are frozen at initialization. Clipping path changes are
    rejected so the optimizer cannot improve its loss by dropping hard rays.
    """
    import torch
    if method not in ('torch-lbfgs','scipy-lbfgs'):raise ValueError('unsupported optimization method')
    if max_iterations<1 or regularization<0 or not fields:raise ValueError('invalid optimizer settings')
    if surface_id not in {s.id for s in system.surfaces if s.kind=='phase'}:raise ValueError('phase surface required')
    start=np.zeros(8) if initial_nm is None else np.asarray(initial_nm,dtype=np.float64)
    if start.shape!=(8,) or not np.all(np.isfinite(start)):raise ValueError('eight finite initial coefficients required')
    theta=torch.tensor(start,dtype=torch.float64,device='cpu',requires_grad=True)
    fixed=[]
    for field in fields:
        base=trace(system,field['rays'],backend='numpy',overrides={surface_id:{'phase_coeff_nm':start}})
        target=np.asarray(field['target_opd_nm'],dtype=np.float64)
        if target.shape!=base.weight.shape or not np.all(np.isfinite(target)):raise ValueError('target must match fixed pupil samples')
        weights=base.weight.copy()
        if weights.sum()<=0:raise ValueError('empty training pupil')
        weight=weights/weights.sum()
        fw=float(field.get('field_weight',1.))
        if not np.isfinite(fw) or fw<=0:raise ValueError('positive field weights required')
        target=target-np.dot(weight,target)
        fixed.append((field,torch.tensor(target,dtype=torch.float64),torch.tensor(weight,dtype=torch.float64),base.valid,fw))
    weight_sum=sum(x[4] for x in fixed);evaluations=0

    def objective(coeff):
        total=coeff.square().sum()*regularization
        for field,target,weight,mask,fw in fixed:
            result=trace(system,field['rays'],backend='torch',overrides={surface_id:{'phase_coeff_nm':coeff}})
            if not np.array_equal(result.valid.numpy(),mask):raise ValueError('pupil clipping changed during optimization; constrain parameters or redefine the fixed pupil')
            wave=opd(result,field['reference'])['opd_nm']
            total=total+((wave-target).square()*weight).sum()*fw/weight_sum
        return total

    before=float(objective(theta).detach())
    converged=False;message=''
    if method=='torch-lbfgs':
        optimizer=torch.optim.LBFGS([theta],lr=1,max_iter=max_iterations,history_size=12,
            line_search_fn='strong_wolfe',tolerance_grad=1e-8,tolerance_change=1e-18)
        def closure():
            nonlocal evaluations
            optimizer.zero_grad(set_to_none=True)
            loss=objective(theta)
            if not bool(torch.isfinite(loss)):raise ValueError('nonfinite optimization loss')
            loss.backward();evaluations+=1
            return loss
        optimizer.step(closure)
        gradient=torch.autograd.grad(objective(theta),theta)[0]
        converged=float(gradient.abs().max())<1e-8
        message='gradient tolerance reached' if converged else 'optimizer stopped; inspect residual and gradient'
    else:
        from scipy.optimize import minimize
        def function(x):
            nonlocal evaluations
            t=torch.tensor(x,dtype=torch.float64,requires_grad=True)
            loss=objective(t);g=torch.autograd.grad(loss,t)[0];evaluations+=1
            return float(loss.detach()),g.detach().numpy()
        result=minimize(function,start,method='L-BFGS-B',jac=True,
            options={'maxiter':max_iterations,'gtol':1e-8,'ftol':1e-15,'maxls':30})
        theta=torch.tensor(result.x,dtype=torch.float64,requires_grad=True)
        gradient=torch.autograd.grad(objective(theta),theta)[0]
        converged=bool(float(gradient.abs().max())<=1e-8);message=str(result.message)
    after=float(objective(theta).detach())
    before_data=max(0.,before-regularization*float(np.square(start).sum()))
    after_data=max(0.,after-regularization*float(theta.detach().square().sum()))
    return {'schema_version':'ope-inverse-v1','backend':'torch-cpu-float64','method':method,
        'coeff_nm':theta.detach().tolist(),'rms_before_nm':before_data**.5,'rms_after_nm':after_data**.5,
        'objective_before':before,'objective_after':after,'regularization':regularization,
        'converged':converged,'execution_status':'completed','gradient_tolerance':1e-8,'message':message,'closure_evaluations':evaluations,
        'gradient_max':float(gradient.abs().max()),'field_count':len(fields),
        'scope':'fixed-pupil nonlinear sequential phase fit; no hardware or high-NA validation'}
