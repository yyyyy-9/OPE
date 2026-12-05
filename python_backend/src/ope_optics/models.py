"""Units: lengths/OPL mm; phase OPD nm; directions unit vectors; rotations degrees."""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class Aperture:
    shape: str = 'circle'
    width_mm: float = 25.
    height_mm: float = 25.
    inner_mm: float = 0.

    def __post_init__(self):
        if self.shape not in ('circle', 'ellipse', 'rectangle', 'annular', 'unbounded'):
            raise ValueError('unsupported aperture shape')
        if not all(np.isfinite([self.width_mm, self.height_mm, self.inner_mm])):
            raise ValueError('nonfinite aperture')
        if min(self.width_mm, self.height_mm) <= 0 or not 0 <= self.inner_mm < self.width_mm:
            raise ValueError('invalid aperture size')
        if self.shape in ('circle','annular') and self.width_mm != self.height_mm:
            raise ValueError('circle/annular apertures require equal width and height')


@dataclass(frozen=True)
class Surface:
    id: str
    kind: str = 'refract'
    origin_mm: tuple = (0., 0., 10.)
    rotation_deg: tuple = (0., 0., 0.)
    radius_mm: float = 0.
    conic: float = 0.
    asphere: tuple = ()  # a4,a6,... in mm^(1-even_power)
    n_before: float = 1.
    n_after: float = 1.
    aperture: Aperture = field(default_factory=Aperture)
    phase_radius_mm: float = 1.
    phase_coeff_nm: tuple = ()  # ordered eight polynomial modes; see phase.py
    grooves_mm: float = 600.
    order: int = 1
    groove_angle_deg: float = 90.
    grating_mode: str = 'reflection'
    diffraction_efficiency: float = 1.
    profile: str = 'conic'
    zernike_coeff_mm: tuple = ()
    zernike_radius_mm: float = 0.
    zernike_indexing: str = 'fringe'
    grid_sag: object = None

    def __post_init__(self):
        if not self.id or self.kind not in ('refract','mirror','stop','block','phase','grating','detector','plane','reference'):
            raise ValueError('unsupported surface kind or empty id')
        if self.profile not in ('conic', 'sphere', 'cylinder_u', 'cylinder_v', 'zernike', 'grid_sag'):
            raise ValueError('unsupported surface profile')
        if self.zernike_indexing not in ('fringe', 'noll', 'osa'):
            raise ValueError('unsupported Zernike indexing')
        values=(*self.origin_mm,*self.rotation_deg,self.radius_mm,self.conic,
                *self.asphere,*self.zernike_coeff_mm,self.zernike_radius_mm,self.n_before,self.n_after,self.phase_radius_mm,*self.phase_coeff_nm,self.grooves_mm,self.order,self.groove_angle_deg)
        if len(self.origin_mm)!=3 or len(self.rotation_deg)!=3 or not np.all(np.isfinite(values)) or self.zernike_radius_mm<0:
            raise ValueError('invalid surface geometry')
        if min(self.n_before,self.n_after,self.phase_radius_mm)<=0:
            raise ValueError('indices and phase normalization radius must be positive')
        if len(self.phase_coeff_nm) > 64:
            raise ValueError('phase coefficients support 0..64 values (8 for legacy polynomial; other lengths for Zernike)')
        if self.kind not in ('refract','mirror') and (self.radius_mm or self.asphere or self.zernike_coeff_mm or self.grid_sag is not None):
            raise ValueError('this kind requires a plane')
        if self.grating_mode not in('reflection','transmission')or type(self.diffraction_efficiency)not in(int,float)or not np.isfinite(self.diffraction_efficiency)or not 0<=self.diffraction_efficiency<=1:
            raise ValueError('Invalid grating mode or selected-order power fraction')
        if self.kind!='refract' and not(self.kind=='grating'and self.grating_mode=='transmission') and self.n_before!=self.n_after:
            raise ValueError('only refractive surfaces may change medium')
        if self.grooves_mm <= 0 or type(self.order) is not int:
            raise ValueError('Grating density must be positive and order must be an integer')
        if self.radius_mm and self.conic>-1 and self.aperture.shape!='unbounded':
            a=self.aperture
            if self.profile=='cylinder_u':rr=(a.width_mm/2)**2
            elif self.profile=='cylinder_v':rr=(a.height_mm/2)**2
            else:rr=(a.width_mm/2)**2 if a.shape in ('circle','annular') else ((a.width_mm/2)**2+(a.height_mm/2)**2 if a.shape=='rectangle' else max(a.width_mm,a.height_mm)**2/4)
            if 1-(1+self.conic)*rr/self.radius_mm**2<=0:
                raise ValueError('aperture leaves the real conic domain')


@dataclass(frozen=True)
class System:
    surfaces: tuple
    wavelength_nm: float = 550.
    input_index: float = 1.
    schema_version: str = 'ope-sequential-v1'

    def __post_init__(self):
        if self.schema_version!='ope-sequential-v1' or not self.surfaces:
            raise ValueError('unsupported/empty sequential system')
        if not np.isfinite(self.wavelength_nm) or self.wavelength_nm<=0 or not np.isfinite(self.input_index) or self.input_index<=0:
            raise ValueError('invalid wavelength or input index')
        medium=self.input_index
        ids=set()
        for i,s in enumerate(self.surfaces):
            if s.id in ids: raise ValueError('surface ids must be unique')
            ids.add(s.id)
            if abs(medium-s.n_before)>1e-12: raise ValueError('discontinuous medium sequence')
            medium=s.n_after
            if s.kind=='detector' and i!=len(self.surfaces)-1:
                raise ValueError('absorbing detector must be the final surface')


@dataclass
class Rays:
    position_mm: object
    direction: object
    weight: object = None
    pupil_xy_mm: object = None  # immutable launch/pupil labels, not moving hit coordinates
    opl_mm: object = None

    @classmethod
    def collimated(cls, xy_mm, field_mrad=(0.,0.), z_mm=0., weight=None):
        xy=np.asarray(xy_mm,dtype=np.float64)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)==0: raise ValueError('nonempty Nx2 pupil samples required')
        d=np.array([*np.tan(np.asarray(field_mrad)*1e-3),1.])
        d/=np.linalg.norm(d)
        return cls(np.column_stack((xy,np.full(len(xy),z_mm))),np.broadcast_to(d,(len(xy),3)).copy(),weight,xy.copy())


def rotation_xyz(degrees):
    """OPE convention: active global Rx, then Ry, then Rz; columns are local axes."""
    x,y,z=np.deg2rad(degrees);cx,cy,cz=np.cos([x,y,z]);sx,sy,sz=np.sin([x,y,z])
    rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return rz@ry@rx
