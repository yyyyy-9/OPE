"""Common illumination definition for both schedulers. Angles are in degrees.

Field offsets are global millimetres. Tilts rotate the launch frame locally.
Absent fields/wavelength lists retain the legacy single-source behaviour.
"""
import copy,math
import numpy as np
from .models import rotation_xyz
from .conventions import LIMITS

def spectral_samples(source,fixed_lambda_nm=None):
    """One source of wavelength/weight quadrature for tracing and inspection."""
    if fixed_lambda_nm is not None:return [(fixed_lambda_nm,1.)]
    values=source.get('wavelengths_nm')
    if values:
        weights=source.get('wavelength_weights',[1.]*len(values))
        norm=sum(weights)
        return [(lam,w/norm)for lam,w in zip(values,weights)if w>0]
    count=source['wavelength_count']if source['span_pm']and source['spectrum_fwhm_pm']else 1
    values=[]
    for i in range(count):
        delta=0 if count==1 else(2*i/(count-1)-1)*source['span_pm']
        weight=math.exp(-4*math.log(2)*(delta/source['spectrum_fwhm_pm'])**2)if source['spectrum_fwhm_pm']>0 else 1.
        values.append((source['lambda_nm']+delta/1000,weight))
    norm=sum(w for _,w in values)
    if not norm:raise ValueError('All wavelength samples have underflowed input weights')
    return [(lam,w/norm)for lam,w in values if w>0]

def fields(source):
    values=source.get('fields',[dict(id='field_0',offset_mm=[0.,0.,0.],tilt_deg=[0.,0.],weight=1.)])
    if not isinstance(values,list)or not 1<=len(values)<=LIMITS['fields']:raise ValueError('Invalid number of source fields')
    out=[];ids=set()
    for i,item in enumerate(values):
        if not isinstance(item,dict):raise ValueError('Field must be an object')
        row=dict(id=item.get('id','field_'+str(i)),offset_mm=item.get('offset_mm',[0.,0.,0.]),tilt_deg=item.get('tilt_deg',[0.,0.]),weight=item.get('weight',1.))
        if 'pupil_aiming' in item:
            if item['pupil_aiming'] not in ('manual','stop'):
                raise ValueError('Field pupil_aiming must be manual or stop')
            row['pupil_aiming'] = item['pupil_aiming']
        if 'name'in item:
            if not isinstance(item['name'],str):raise ValueError('Field name must be text')
            row['name']=item['name'][:100]
        if 'wavelength_offsets' in item:
            shifts=item['wavelength_offsets']
            if not isinstance(shifts,list) or len(shifts)>LIMITS['wavelengths']:
                raise ValueError('Invalid number of field wavelength offsets')
            seen=set()
            for sample in shifts:
                wave=sample.get('wavelength_nm') if isinstance(sample,dict) else None
                xyz=sample.get('offset_mm') if isinstance(sample,dict) else None
                if (type(wave) not in (int,float) or not math.isfinite(wave) or wave<=0 or wave in seen
                        or not isinstance(xyz,list) or len(xyz)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in xyz)):
                    raise ValueError('Field wavelength offsets need unique wavelengths and finite global XYZ offsets')
                seen.add(wave)
            row['wavelength_offsets']=shifts
        if 'roll_deg'in item:
            angle=item['roll_deg']
            if type(angle)not in(int,float)or not math.isfinite(angle)or abs(angle)>180:raise ValueError('Invalid field roll angle')
            row['roll_deg']=angle
        if not isinstance(row['id'],str)or not row['id']or row['id']in ids:raise ValueError('Field IDs must be unique nonempty strings')
        ids.add(row['id'])
        for key,n,bound in [('offset_mm',3,1e6),('tilt_deg',2,89.)]:
            if not isinstance(row[key],list)or len(row[key])!=n or any(type(v)not in(int,float)or not math.isfinite(v)or abs(v)>bound for v in row[key]):raise ValueError('Invalid field '+key)
        if type(row['weight'])not in(int,float)or not math.isfinite(row['weight'])or row['weight']<=0:raise ValueError('Field weight must be positive')
        out.append(row)
    return out

def validate_extensions(source):
    if 'extended' in source:
        from .extended_source import validate_extended
        validate_extended(source)
    fields(source)
    if 'field_type'in source:
        if source['field_type']not in('object_height','angle'):raise ValueError('Unknown field coordinate type')
        if source['field_type']=='angle'and source['kind']!='finite':raise ValueError('Angular imaging fields require a collimated finite beam')
    if 'wavelengths_nm'in source:
        values=source['wavelengths_nm']
        if not isinstance(values,list)or not 1<=len(values)<=LIMITS['wavelengths']or any(type(v)not in(int,float)or not math.isfinite(v)or not 100<=v<=10000 for v in values):raise ValueError('Invalid wavelength list, use nm in 100..10000')
        if len(set(values))!=len(values):raise ValueError('Wavelength samples must have unique values')
    if 'wavelength_weights'in source:
        weights=source['wavelength_weights']
        if not isinstance(weights,list)or len(weights)!=len(source.get('wavelengths_nm',[]))or any(type(w)not in(int,float)or not math.isfinite(w)or w<0 for w in weights)or sum(weights)<=0:raise ValueError('Wavelength weights must be nonnegative, matched to the wavelength list, with a positive sum')
    if source.get('sampling','grid')not in('grid','hexapolar'):raise ValueError('Unknown source sampling')
    if source.get('sampling')=='hexapolar':
        n=source.get('rings',6);a=source.get('cone_half_angle_rad',.06)
        if type(n)is not int or not 1<=n<=25:raise ValueError('Source rings must be in 1..25')
        if type(a)not in(int,float)or not 0<a<math.pi/2:raise ValueError('Invalid launch cone half-angle')
        if source['kind']!='point':raise ValueError('Hexapolar sampling currently requires a finite point source')

def sequential_source(document):
    from .scene import CATALOG
    if isinstance(document.get('source'),dict)and document['source'].get('kind')in('point','finite'):
        return {**copy.deepcopy(CATALOG['source_defaults']),**copy.deepcopy(document['source'])}
    a=document.get('analysis',{});origins=document.get('fields')or[dict(id='field_'+str(i),origin_mm=[0.,y,a.get('object_z_mm',0.)])for i,y in enumerate(a.get('field_y_mm',[0.]))]
    z=origins[0]['origin_mm'][2]
    from scipy.spatial.transform import Rotation
    source_fields=[]
    for f in origins:
        angles=Rotation.from_matrix(np.array(f.get('launch_rotation',np.eye(3)),float)).as_euler('xyz',degrees=True)
        source_fields.append(dict(id=f['id'],offset_mm=[f['origin_mm'][0],f['origin_mm'][1],f['origin_mm'][2]-z],tilt_deg=angles[:2].tolist(),roll_deg=float(angles[2]),weight=1.))
    return {**copy.deepcopy(CATALOG['source_defaults']),**dict(kind='point',position=[0.,0.,z],sampling='hexapolar',rings=a.get('rings',6),cone_half_angle_rad=a.get('object_cone_rad',.12762208047919396),
        lambda_nm=document['system']['wavelength_nm'],wavelengths_nm=a.get('wavelengths_nm',[document['system']['wavelength_nm']]),
        fields=source_fields)}

def sequential_fields(source):
    validate_extensions(source)
    if source['kind']!='point':raise ValueError('Spot/OPD analysis requires a finite point source; use geometric trace for a finite beam')
    base=np.array(source['position'],float);r=rotation_xyz(source.get('rotation',[0.,0.,0.]))
    return [dict(id=f['id'],origin_mm=(base+f['offset_mm']).tolist(),launch_rotation=(r@rotation_xyz([*f['tilt_deg'],f.get('roll_deg',0.)])).tolist())for f in fields(source)]
