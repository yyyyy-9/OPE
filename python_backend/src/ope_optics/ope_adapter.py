"""Strict adapter for the aligned, forward sequential OPE subset.

Explicit System prescriptions additionally support arbitrary rigid local frames.
No ray-splitting, diffuser, FP weighting, grating or paraxial substitutions here.
"""
import numpy as np
from .models import System,Surface,Aperture,rotation_xyz
from .materials import index


def from_ope(document):
    scene=document['scene'] if document.get('schema')=='ope-v03' else document
    if scene.get('schema')!='ope-scene-v03':raise ValueError('expected normalized OPE scene/document')
    source=scene['source'];settings=scene['settings']
    if settings.get('fresnel_split',False):raise ValueError('sequential adapter requires fresnel_split=false')
    if source.get('wavelength_count',1)!=1:raise ValueError('one wavelength per sequential prescription')
    lam=source['lambda_nm'];ambient=settings['ambient_index'];out=[]
    for c in scene['components']:
        if type(c['enabled']) is not bool:raise ValueError('enabled must be boolean')
        if not c['enabled']:continue
        p=c['params'];typ=c['type'];origin=tuple(c['position']);rotation=tuple(c['rotation'])
        if any(rotation):raise ValueError('automatic OPE adapter only supports aligned elements; use explicit surface order for tilted systems')
        if typ in ('lens','plate'):
            if typ=='lens' and p['profile']!='sphere':raise ValueError('cylindrical lens adapter not implemented')
            ng=index(p['material'],lam,p.get('index'))
            for face,zshift,nb,na in [('1',0,ambient,ng),('2',p['thickness_mm'],ng,ambient)]:
                o=(origin[0],origin[1],origin[2]+zshift)
                out.append(Surface(c['id']+'_'+face,origin_mm=o,
                    radius_mm=p['radius'+face+'_mm'] if typ=='lens' else 0.,
                    conic=p['conic'+face] if typ=='lens' else 0.,
                    asphere=tuple(p['a'+str(n)+'_'+face] for n in (4,6,8,10)) if typ=='lens' else (),
                    n_before=nb,n_after=na,aperture=Aperture(width_mm=p['diameter_mm'],height_mm=p['diameter_mm'])))
        elif typ=='stop':
            shape=p['shape'];w=p['opening_mm'] if shape in ('circle','annular') else p['opening_width_mm']
            h=w if shape in ('circle','annular') else p['opening_height_mm']
            out.append(Surface(c['id'],kind='stop',origin_mm=origin,n_before=ambient,n_after=ambient,
                aperture=Aperture(shape,w,h,p['inner_mm'] if shape=='annular' else 0)))
        elif typ=='detector':
            if p['absorb'] is not True:raise ValueError('only absorbing final detector supported')
            out.append(Surface(c['id'],kind='detector',origin_mm=origin,n_before=ambient,n_after=ambient,
                aperture=Aperture('rectangle',p['width_mm'],p['height_mm'])))
        else:raise ValueError('unsupported OPE component: '+typ)
    out.sort(key=lambda s:s.origin_mm[2])
    if not out or out[-1].kind!='detector' or sum(s.kind=='detector' for s in out)!=1:
        raise ValueError('exactly one final detector is required')
    # Conservative envelopes prevent interpenetrating aspheric elements and ambiguous media.
    from .core import sag_gradient
    from .arrays import Arrays
    envelopes=[];ops=Arrays('numpy')
    for s in out:
        r=s.aperture.width_mm/2
        xy=np.linspace(0,r,513)
        sag=sag_gradient(xy,xy*0,0 if s.radius_mm==0 else 1/s.radius_mm,s.conic,s.asphere,ops)[0]
        envelopes.append((s.origin_mm[2]+min(sag),s.origin_mm[2]+max(sag)))
    if any(a[1]>=b[0]-1e-7 for a,b in zip(envelopes,envelopes[1:])):
        raise ValueError('overlapping surface envelopes; specify an unambiguous prescription')
    return System(tuple(out),lam,ambient)
