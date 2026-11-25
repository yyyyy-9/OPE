"""Versioned sequential prescriptions with explicit units and strict field names."""
from dataclasses import asdict,fields
import math
from .models import System,Surface,Aperture


def system_from_dict(raw,wavelength_nm=None):
    if not isinstance(raw,dict):raise ValueError('sequential input must be an object')
    data=raw.get('system',raw)
    if not isinstance(data,dict):raise ValueError('system must be an object')
    allowed={'schema_version','surfaces','wavelength_nm','input_index'}
    if set(data)-allowed:raise ValueError('unknown sequential system fields')
    def number(x):
        if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):raise ValueError('numeric fields must contain finite JSON numbers, not strings or booleans')
    for key in ['wavelength_nm','input_index']:
        if key in data:number(data[key])
    if not isinstance(data.get('surfaces'),list) or not data['surfaces']:raise ValueError('nonempty surface array required')
    faces=[]
    for row in data['surfaces']:
        if not isinstance(row,dict) or set(row)-{f.name for f in fields(Surface)}:raise ValueError('unknown or invalid surface fields')
        d=dict(row);ap=d.pop('aperture',{})
        if not isinstance(d.get('id'),str) or not d['id']:raise ValueError('surface ID must be a nonempty string')
        if not isinstance(ap,dict):raise ValueError('aperture must be an object')
        if set(ap)-{'shape','width_mm','height_mm','inner_mm'}:raise ValueError('unknown aperture fields')
        for key,value in ap.items():
            if key!='shape':number(value)
        d['aperture']=Aperture(**ap)
        for key in ['origin_mm','rotation_deg','asphere','phase_coeff_nm','zernike_coeff_mm']:
            if key in d:
                if not isinstance(d[key],(list,tuple)):raise ValueError(key+' must be an array')
                for value in d[key]:number(value)
                d[key]=tuple(d[key])
        for key in ['radius_mm','conic','n_before','n_after','phase_radius_mm','grooves_mm','order','groove_angle_deg','diffraction_efficiency','zernike_radius_mm']:
            if key in d:number(d[key])
        if d.get('grid_sag') is not None:
            from .surface_primitives import validate_grid_sag
            d['grid_sag']=validate_grid_sag(d['grid_sag'])
        faces.append(Surface(**d))
    return System(tuple(faces),float(data.get('wavelength_nm',550.) if wavelength_nm is None else wavelength_nm),
                  float(data.get('input_index',1.)),data.get('schema_version','ope-sequential-v1'))


def system_to_dict(system):
    return asdict(system)
