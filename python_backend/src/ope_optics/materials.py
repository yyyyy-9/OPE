"""Same restricted Sellmeier definitions and wavelength limits as OPE v0.9.1."""
import math

CATALOGUE={
    'bk7': (300,2500,[1.03961212,.231792344,1.01046945],[.00600069867,.0200179144,103.560653]),
    'silica': (210,3710,[.6961663,.4079426,.8974794],[.0684043**2,.1162414**2,9.896161**2]),
    'caf2': (230,9700,[.5675888,.4710914,3.8484723],[.050263605**2,.1003909**2,34.649040**2]),
}


def index(material,wavelength_nm,custom=None):
    if not math.isfinite(wavelength_nm) or wavelength_nm<=0: raise ValueError('invalid wavelength')
    if material=='custom':
        if custom is None or not math.isfinite(custom) or custom<=0:raise ValueError('invalid custom index')
        return float(custom)
    if material not in CATALOGUE:raise ValueError('unsupported material: '+material)
    low,high,b,c=CATALOGUE[material]
    if not low<=wavelength_nm<=high:raise ValueError('wavelength outside supported material range; no extrapolation')
    l2=(wavelength_nm/1000)**2
    return math.sqrt(1+sum(bi*l2/(l2-ci) for bi,ci in zip(b,c)))
