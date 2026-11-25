"""Explicit spherical reference and fixed pupil labels; OPL is never called OPD."""
from dataclasses import dataclass
import numpy as np
from .arrays import Arrays


@dataclass(frozen=True)
class ReferenceSphere:
    center_mm: tuple
    chief_point_mm: tuple
    chief_opl_mm: float
    orientation: str = 'converging'

    def __post_init__(self):
        if self.orientation not in ('converging','diverging'):raise ValueError('reference orientation required')
        if len(self.center_mm)!=3 or len(self.chief_point_mm)!=3 or not np.all(np.isfinite([*self.center_mm,*self.chief_point_mm,self.chief_opl_mm])):
            raise ValueError('invalid reference sphere')
        if np.linalg.norm(np.asarray(self.center_mm)-self.chief_point_mm)<=1e-9:
            raise ValueError('reference center and chief point must differ')


def opd(result,reference,*,remove_piston=True):
    """OPD_nm = 1e6*(OPL(P) + sign*n*|C-P| - chief_reference).

    sign=+1 for converging and -1 for diverging reference. Pupil coordinates
    remain immutable ray labels. No moving-pupil fit, tilt or defocus removal.
    The user fixes the reference per field and the evaluation plane before fitting.
    """
    ops=Arrays(result.backend);xp=ops.xp
    c=ops.array(reference.center_mm);chief=ops.array(reference.chief_point_mm)
    sign=1 if reference.orientation=='converging' else -1
    d=result.position_mm-c
    dist=xp.sqrt(ops.sum(d*d))
    ref=reference.chief_opl_mm+sign*result.output_index*xp.sqrt(ops.sum((chief-c)**2))
    w=(result.opl_mm+sign*result.output_index*dist-ref)*1e6
    if remove_piston:
        if float(result.weight.sum())<=0:raise ValueError('no surviving weighted pupil samples')
        w=w-(w*result.weight).sum()/result.weight.sum()
    return {'opd_nm':w,'pupil_xy_mm':result.pupil_xy_mm,'valid':result.valid,'weight':result.weight}


def resample_opd(wavefront,target_xy_mm):
    """NumPy/SciPy linear fixed-pupil interpolation. Outside hull => NaN.

    Not used inside autograd. No smoothing across a supplied obscuration mask;
    caller must reapply its pupil/obscuration mask to target samples.
    """
    from scipy.interpolate import LinearNDInterpolator
    if hasattr(wavefront['opd_nm'],'requires_grad'):raise TypeError('detach explicitly before SciPy analysis')
    valid=np.asarray(wavefront['valid'],dtype=bool)
    xy=np.asarray(wavefront['pupil_xy_mm'])[valid];w=np.asarray(wavefront['opd_nm'])[valid]
    if len(xy)<3:raise ValueError('at least three noncollinear samples required')
    return LinearNDInterpolator(xy,w,fill_value=np.nan)(np.asarray(target_xy_mm,dtype=np.float64))
