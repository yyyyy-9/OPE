"""Reviewed prescription <-> lossless sequential exchange <-> OPE.

Decimal source strings and signed axial gaps belong to the exchange document;
only the execution adapter converts them to float64. No PDF/OCR guesses here.
"""
from pathlib import Path
from decimal import Decimal, InvalidOperation
import copy
import csv
import json
import math

SCHEMA = 'ope-lens-exchange-v1'
ROLES = {'object','reference','refract','mirror','image'}
SHAPES = {'circle','rectangle','ellipse','annular','unbounded'}


def decimal(value, name='value'):
    if isinstance(value,bool) or value is None:
        raise ValueError(name+' must be a finite decimal, not a boolean/null')
    try:
        d=Decimal(str(value))
    except (InvalidOperation,ValueError):
        raise ValueError(name+' must be a decimal') from None
    if not d.is_finite():raise ValueError(name+' must be finite')
    return d


def text(value):
    return str(decimal(value))


def aperture(shape='unbounded',width='1',height=None,inner='0'):
    return dict(shape=shape,width_mm=text(width),height_mm=text(width if height is None else height),inner_mm=text(inner))


def validate(raw):
    d=copy.deepcopy(raw)
    if not isinstance(d,dict) or d.get('schema_version')!=SCHEMA:
        raise ValueError('Expected '+SCHEMA)
    if d.get('units')!={'length':'mm','wavelength':'nm','asphere':'mm powers'}:
        raise ValueError('Exchange units must explicitly be mm, nm and unnormalized mm powers')
    waves=d.get('wavelengths_nm',[])
    if not isinstance(waves,list) or not waves or len(waves)>24 or any(decimal(x)<=0 for x in waves):
        raise ValueError('One to 24 positive wavelengths required')
    if len(set(map(decimal,waves)))!=len(waves):raise ValueError('Duplicate wavelengths')
    config=d.get('configuration',{})
    if config.get('field_type') not in ('ObjectHeight','Angle'):raise ValueError('Field type must be ObjectHeight or Angle')
    if config.get('field_normalization','Radial') not in ('Radial','Rectangular'):raise ValueError('Unsupported field normalization')
    if config.get('ray_aiming','Off') not in ('Off','Paraxial','Real'):raise ValueError('Unsupported ray aiming mode')
    if type(config.get('robust_ray_aiming',False)) is not bool:raise ValueError('robust_ray_aiming must be boolean')
    if config.get('aperture_type') not in ('FloatByStopSize','ObjectSpaceNA','EntrancePupilDiameter'):
        raise ValueError('Unsupported system aperture; select FloatByStopSize, ObjectSpaceNA or EntrancePupilDiameter explicitly')
    if decimal(config.get('aperture_value'))<=0:raise ValueError('Positive system aperture value required')
    fields=config.get('fields',[])
    if not isinstance(fields,list) or not fields:raise ValueError('At least one field required')
    for f in fields:
        for k in ('x','y','weight'):decimal(f[k],k)
        if decimal(f['weight'])<0:raise ValueError('Field weight must be nonnegative')
        # A vignetted field changes launch coordinates. Preserve it or reject, never erase it.
        for k in ('vdx','vdy','vcx','vcy','van'):
            if decimal(f.get(k,0))!=0:raise ValueError('Nonzero field vignetting factors are not supported by this adapter')
    rows=d.get('rows',[])
    if not isinstance(rows,list) or len(rows)<2 or rows[0].get('role')!='object' or rows[-1].get('role')!='image':
        raise ValueError('Rows must begin with object and end with image')
    ids=set()
    for i,r in enumerate(rows):
        if r.get('number')!=i or r.get('role') not in ROLES or not isinstance(r.get('id'),str) or not r['id'] or r['id'] in ids:
            raise ValueError('Rows need contiguous numbers, supported roles and unique IDs')
        ids.add(r['id'])
        if i not in (0,len(rows)-1) and r['role'] in ('object','image'):raise ValueError('Interior object/image row')
        if r.get('surface_type') not in ('standard','even_asphere'):raise ValueError('Unsupported surface type: '+str(r.get('surface_type')))
        for k in ('radius_mm','conic','semi_diameter_mm'):decimal(r[k],k)
        if 'position_mm' in r and r['position_mm'] is not None:
            if not isinstance(r['position_mm'],list) or len(r['position_mm'])!=3:raise ValueError('position_mm must be 3 numbers')
            for idx_c,coord in enumerate(r['position_mm']):decimal(coord,f'position_mm[{idx_c}]')
        if 'rotation_deg' in r and r['rotation_deg'] is not None:
            if not isinstance(r['rotation_deg'],list) or len(r['rotation_deg'])!=3:raise ValueError('rotation_deg must be 3 numbers')
            for idx_c,ang in enumerate(r['rotation_deg']):decimal(ang,f'rotation_deg[{idx_c}]')
        if 'virtual_propagation' in r and type(r['virtual_propagation']) is not bool:
            raise ValueError('virtual_propagation must be boolean')
        if decimal(r['semi_diameter_mm'])<0:raise ValueError('Semi diameter cannot be negative')
        if r['thickness_mm'] is None:
            if i!=0:raise ValueError('Only an infinite object can have null thickness')
        else:decimal(r['thickness_mm'],'thickness_mm')
        powers=set()
        for term in r.get('even_coefficients',[]):
            power=term['power']
            if type(power) is not int or power<2 or power%2 or power in powers:raise ValueError('Unique even powers >=2 required')
            decimal(term['value'],'asphere coefficient');powers.add(power)
        if r['surface_type']=='standard' and any(decimal(t['value'])!=0 for t in r.get('even_coefficients',[])):
            raise ValueError('Nonzero coefficients on a standard surface')
        if len(r.get('indices_after',[]))!=len(waves) or any(decimal(n)<=0 for n in r['indices_after']):
            raise ValueError('One positive index per declared wavelength and surface required')
        ap=r.get('aperture',{})
        if ap.get('shape') not in SHAPES:raise ValueError('Unsupported aperture shape')
        if min(decimal(ap['width_mm']),decimal(ap['height_mm']))<=0 or decimal(ap['inner_mm'])<0:
            raise ValueError('Positive aperture dimensions required; unbounded dimensions only control display')
        if ap['shape'] in ('circle','annular') and decimal(ap['width_mm'])!=decimal(ap['height_mm']):
            raise ValueError('Circular apertures must have equal axes')
        if decimal(ap['inner_mm'])>=decimal(ap['width_mm']):raise ValueError('Invalid inner aperture')
        if r['role']=='reference':
            if decimal(r['radius_mm'])!=0 or any(decimal(t['value']) for t in r.get('even_coefficients',[])):
                raise ValueError('A virtual reference must be a plane')
            if i and list(map(decimal,r['indices_after']))!=list(map(decimal,rows[i-1]['indices_after'])):
                raise ValueError('A reference plane cannot change medium')
        if r['role']=='mirror':
            if i and list(map(decimal,r['indices_after']))!=list(map(decimal,rows[i-1]['indices_after'])):
                raise ValueError('A mirror cannot change medium index')
        if r['role']=='image':
            if list(map(decimal,r['indices_after']))!=list(map(decimal,rows[i-1]['indices_after'])):
                raise ValueError('The terminal image must retain the incident image medium')
        if 'coating' in r and r['coating'] is not None:
            coat_val = r['coating']
            if isinstance(coat_val, str):
                if any(ch.isspace() for ch in coat_val.strip()):
                    raise ValueError(f'Surface coating token at {r["id"]} cannot contain whitespace: {coat_val!r}')
            elif isinstance(coat_val, dict):
                from .anisotropic_grin import validate_coating_spec
                validate_coating_spec(coat_val, f'rows[{i}].coating')
            else:
                raise ValueError(f'Surface coating at {r["id"]} must be a string COAT token or OPE coating object')
    if config.get('stop_id') not in ids or config.get('stop_id') in (rows[0]['id'],rows[-1]['id']):
        raise ValueError('Stop must name an interior row')
    return d


def vertices(exchange):
    """Vertex coordinates: object=0 for finite object; first surface=0 for infinite object."""
    rows=exchange['rows'];z=Decimal(0);values=[]
    for i,r in enumerate(rows):
        values.append(z)
        if r['thickness_mm'] is not None:z+=decimal(r['thickness_mm'])
    return values


def from_reviewed_table(manifest_path):
    """One reviewed table + an explicit column map; no patent-specific adapter code."""
    path=Path(manifest_path);m=json.loads(path.read_text(encoding='utf-8-sig'))
    if m.get('schema_version')!='ope-reviewed-table-v1':raise ValueError('Expected ope-reviewed-table-v1 manifest')
    if m.get('units')!={'length':'mm','wavelength':'nm','asphere':'mm powers'}:
        raise ValueError('Normalize reviewed table to mm/nm first; do not infer units')
    table_path=(path.parent/m['table_file']).resolve()
    if m.get('table_format')=='json':
        data=json.loads(table_path.read_text(encoding='utf-8-sig'))
        raw_rows=data[m['rows_key']]
    elif m.get('table_format')=='csv':
        with table_path.open(encoding='utf-8-sig',newline='') as f:raw_rows=list(csv.DictReader(f))
    else:raise ValueError('Table format must be json or csv')
    c=m['columns'];role_map=m['role_map'];rows=[]
    if type(m.get('object_at_infinity',False)) is not bool:raise ValueError('object_at_infinity must be boolean')
    for i,r in enumerate(raw_rows):
        role=role_map[r[c['role']]]
        number=int(r[c['number']])
        if number!=i:raise ValueError('Reviewed table must retain ordered contiguous row numbers')
        terms=[]
        if m.get('coefficient_array'):
            a=m['coefficient_array']
            terms=[dict(power=a['first_power']+a['step']*j,value=text(v)) for j,v in enumerate(r.get(a['column'],[]))]
        for power,column in m.get('coefficient_columns',{}).items():
            if column in r and str(r[column]).strip():terms.append(dict(power=int(power),value=text(r[column])))
        if len({t['power'] for t in terms})!=len(terms):raise ValueError('Coefficient mappings overlap')
        semi=text(r[c['semi_diameter_mm']]);width=text(decimal(semi)*2) if decimal(semi)>0 else '1'
        unbounded=number in m.get('unbounded_aperture_rows',[])
        if role=='object':unbounded=True
        medium=text(r[c['n_after']])
        # Endpoint treatment is a reviewed policy, not a guessed extra refraction.
        if role=='image' and m.get('image_medium_policy')=='inherit_previous':medium=rows[-1]['indices_after'][0]
        ap=aperture('unbounded' if unbounded else 'circle',width)
        if m.get('aperture_shape_column'):
            shape=r[m['aperture_shape_column']]
            ap=aperture(shape,width)
        row=dict(number=i,id=str(r[c['id']]) if 'id' in c else 'P'+str(i),role=role,
                 surface_type='even_asphere' if terms else 'standard',radius_mm=text(r[c['radius_mm']]),
                 thickness_mm=None if i==0 and m.get('object_at_infinity',False) else text(r[c['thickness_mm']]),conic=text(r.get(c.get('conic',''),0) or 0),
                 semi_diameter_mm=semi,even_coefficients=terms,aperture=ap,indices_after=[medium],
                 material=dict(name=str(r.get(c.get('material',''),'')),model='constant'))
        rows.append(row)
    result=dict(schema_version=SCHEMA,name=m.get('name',path.stem),units=m['units'],
                wavelengths_nm=[text(m['wavelength_nm'])],configuration=m['configuration'],rows=rows,
                source={**m.get('source',{}),'reviewed_manifest':path.name,'reviewed_table':table_path.name},
                metadata=dict(image_medium_policy=m.get('image_medium_policy'),
                    unbounded_aperture_rows=m.get('unbounded_aperture_rows',[])))
    return validate(result)


def to_ope(raw,wavelength_nm=None,launch_z_mm=None):
    from .io import system_from_dict
    ex=validate(raw)
    waves=list(map(float,ex['wavelengths_nm']));wave=waves[0] if wavelength_nm is None else float(wavelength_nm)
    selected=next((i for i,w in enumerate(waves) if abs(w-wave)<1e-8),None)
    if selected is None:raise ValueError('Select a declared wavelength; no inferred material dispersion')
    rows=ex['rows'];zz=vertices(ex);faces=[];virtual_surfaces=[];has_3d=any(r.get('position_mm') is not None for r in rows[1:])
    for i,r in enumerate(rows[1:],1):
        coeff={t['power']:float(t['value']) for t in r['even_coefficients'] if decimal(t['value'])!=0}
        if coeff.get(2,0):raise ValueError('OPE has no r^2 even-asphere term; native data retained but conversion refused')
        highest=max(coeff,default=2)
        kind='detector' if r['role']=='image' else ('mirror' if r['role']=='mirror' else ('reference' if r['role']=='reference' else 'refract'))
        origin=[float(x) for x in r['position_mm']] if r.get('position_mm') is not None else [0.,0.,float(zz[i])]
        rotation=[float(x) for x in r.get('rotation_deg',[0.,0.,0.])] if has_3d else [0.,0.,0.]
        if r.get('virtual_propagation'):virtual_surfaces.append(r['id'])
        faces.append(dict(id=r['id'],kind=kind,origin_mm=origin,rotation_deg=rotation,
             radius_mm=float(r['radius_mm']),conic=float(r['conic']),asphere=[coeff.get(p,0.) for p in range(4,highest+1,2)],
             n_before=float(rows[i-1]['indices_after'][selected]),n_after=float(r['indices_after'][selected]),
             aperture={k:(v if k=='shape' else float(v)) for k,v in r['aperture'].items()}))
    system=dict(schema_version='ope-sequential-v1',surfaces=faces,wavelength_nm=wave,input_index=float(rows[0]['indices_after'][selected]))
    system_from_dict(system)
    finite=rows[0]['thickness_mm'] is not None
    if not finite and launch_z_mm is None:
        raise ValueError('Infinite-object conversion requires an explicit finite computational --launch-z-mm, before the first physical face')
    if finite and ex['configuration']['field_type']!='ObjectHeight':
        raise ValueError('Finite-object field angles need an explicit object-height conversion')
    from .models import rotation_xyz
    import numpy as np
    if finite:
        p0=np.asarray(rows[0]['position_mm'],float) if rows[0].get('position_mm') is not None else np.array([0.,0.,0.])
        r0=rotation_xyz(rows[0].get('rotation_deg',[0.,0.,0.]))
        fields=[dict(id='field_'+str(i),origin_mm=(p0+r0@np.array([float(f['x']),float(f['y']),0.])).tolist(),weight=float(f['weight'])) for i,f in enumerate(ex['configuration']['fields'])]
        obj_z=float(p0[2])
    else:
        fields=[]
        obj_z=float(launch_z_mm)
    doc=dict(schema='ope-sequential-document-v1',name=ex.get('name','Imported optical system'),system=system,fields=fields,
             analysis=dict(stop_id=ex['configuration']['stop_id'],detector_id=rows[-1]['id'],object_z_mm=obj_z,
                 wavelengths_nm=[wave],grid_size=17,rings=6,pupil_fraction=.95),
             exchange=dict(template=ex,selected_wavelength_nm=wave,finite_object=finite,
                 launch_z_mm=launch_z_mm,qualification='Converted prescription; qualified comparisons require explicit shared rays and reference conventions'))
    if not finite:
        r0=rotation_xyz(rows[0].get('rotation_deg',faces[0]['rotation_deg']));p1=np.asarray(faces[0]['origin_mm'],float)
        launch_pos=(p1+r0@np.array([0.,0.,float(launch_z_mm)])).tolist()
        doc['source']=dict(kind='finite',position=launch_pos,rotation=list(rows[0].get('rotation_deg',faces[0]['rotation_deg'])),lambda_nm=wave,
            fields=[dict(id='field_'+str(i),origin_mm=launch_pos,
                         tilt_deg=[math.degrees(-math.asin(math.tan(math.radians(float(f['y'])))/math.sqrt(1+math.tan(math.radians(float(f['x'])))**2+math.tan(math.radians(float(f['y'])))**2))),
                                   math.degrees(math.atan2(math.tan(math.radians(float(f['x']))),1.0))],
                         weight=float(f['weight'])) for i,f in enumerate(ex['configuration']['fields'])])
    if virtual_surfaces:doc['virtual_surfaces']=virtual_surfaces
    return doc


def from_ope(document, *, wavelength_nm=None, stop_id=None, allow_extended=False):
    """Export current models/projects or an existing sequential prescription."""
    if document.get('schema') in ('ope-optical-model-v1','ope-optical-project-v1'):
        from .exchange_model import from_model
        return from_model(document, wavelength_nm=wavelength_nm, stop_id=stop_id, allow_extended=allow_extended)
    document=copy.deepcopy(document)
    if stop_id is not None:document.setdefault('analysis',{})['stop_id']=stop_id
    if wavelength_nm is not None:
        system=document.get('system',document)
        if abs(float(system.get('wavelength_nm',550.))-wavelength_nm)>1e-8:
            raise ValueError('Legacy prescription contains fixed indices at its wavelength; select/rebuild that wavelength before export')
    return _from_sequential(document, allow_extended=allow_extended)


def _from_sequential(document, *, allow_extended=False):
    from .io import system_from_dict
    from .models import rotation_xyz
    import numpy as np
    system=system_from_dict(document);surfaces=system.surfaces
    if surfaces[-1].kind!='detector':raise ValueError('A final lens detector is required for Zemax image export')
    allowed_kinds=('refract','mirror','reference','plane','stop','detector') + (('grating',) if allow_extended else ())
    if any(s.kind not in allowed_kinds for s in surfaces):
        raise ValueError('Zemax adapter refuses diffractive/block/phase surfaces; no silent ideal-surface substitution')
    is_3d=any(any(abs(v)>1e-12 for v in s.rotation_deg) or abs(s.origin_mm[0])>1e-12 or abs(s.origin_mm[1])>1e-12 or s.kind in ('mirror','grating') for s in surfaces)
    attached=document.get('exchange',{})
    template=attached.get('template')
    if template:
        ex=validate(template)
        if [s.id for s in surfaces]!=[r['id'] for r in ex['rows'][1:]]:
            raise ValueError('Surface identities/order changed; supply a new reviewed exchange template')
        if len(ex['wavelengths_nm'])>1:
            ex.setdefault('metadata',{})['exported_wavelength_selection_nm']=system.wavelength_nm
        ex['wavelengths_nm']=[text(system.wavelength_nm)]
        object_z=0.
        if document.get('analysis',{}).get('stop_id'):ex['configuration']['stop_id']=document['analysis']['stop_id']
        if attached.get('finite_object',True) and document.get('fields'):
            if not is_3d and any(abs(f['origin_mm'][2])>1e-12 for f in document['fields']):raise ValueError('Imported finite-object coordinates must retain object Z=0')
            r0=rotation_xyz(surfaces[0].rotation_deg) if is_3d else np.eye(3)
            p0=np.asarray(ex['rows'][0].get('position_mm',[0.,0.,0.]),float) if is_3d else np.zeros(3)
            ex['configuration']['fields']=[dict(x=text(((np.asarray(f['origin_mm'])-p0)@r0)[0] if is_3d else f['origin_mm'][0]),
                                                 y=text(((np.asarray(f['origin_mm'])-p0)@r0)[1] if is_3d else f['origin_mm'][1]),weight=text(f.get('weight',1))) for f in document['fields']]
    else:
        object_z=float(document.get('analysis',{}).get('object_z_mm',0.))
        supplied=document.get('fields',[dict(origin_mm=[0.,0.,object_z])])
        if not is_3d and any(abs(f['origin_mm'][2]-object_z)>1e-12 for f in supplied):raise ValueError('All fields must share the object plane')
        stop=document.get('analysis',{}).get('stop_id')
        if not stop:raise ValueError('Explicit analysis.stop_id is required for OPE-to-Zemax export')
        if stop not in {s.id for s in surfaces[:-1]}:raise ValueError('Stop must be an interior surface')
        stop_s=next(s for s in surfaces if s.id==stop)
        ex=dict(schema_version=SCHEMA,name=document.get('name','OPE optical system'),units={'length':'mm','wavelength':'nm','asphere':'mm powers'},
                wavelengths_nm=[text(system.wavelength_nm)],configuration=dict(stop_id=stop,aperture_type='FloatByStopSize',
                aperture_value=text(stop_s.aperture.width_mm/2),field_type='ObjectHeight',
                fields=[dict(x=text(f['origin_mm'][0]),y=text(f['origin_mm'][1]),weight=text(f.get('weight',1))) for f in supplied],
                ray_aiming='Real',robust_ray_aiming=True),rows=[],source=dict(kind='OPE document'),metadata={})
        obj_row=dict(number=0,id='OBJECT',role='object',surface_type='standard',radius_mm='0',conic='0',
            even_coefficients=[],thickness_mm='0',semi_diameter_mm='0',aperture=aperture(),indices_after=[text(system.input_index)],material={'model':'constant','name':''})
        if is_3d:obj_row.update(position_mm=[0.,0.,object_z],rotation_deg=[0.,0.,0.])
        ex['rows'].append(obj_row)
        ex['rows'] += [{} for _ in surfaces]
    ex['rows'][0]['indices_after']=[text(system.input_index)]
    if ex['rows'][0]['thickness_mm'] is not None:
        r1_axis=rotation_xyz(surfaces[0].rotation_deg)[:,2] if is_3d else np.array([0.,0.,1.])
        ex['rows'][0]['thickness_mm']=text(float(np.dot(np.asarray(surfaces[0].origin_mm,float)-np.array([0.,0.,object_z]),r1_axis)) if is_3d else surfaces[0].origin_mm[2]-object_z)
    virtual_set=set(document.get('virtual_surfaces',()))
    parity=1
    k_nom=rotation_xyz(document.get('source',{}).get('rotation',surfaces[0].rotation_deg))[:,2]
    for i,s in enumerate(surfaces,1):
        r=ex['rows'][i]
        rot=rotation_xyz(s.rotation_deg);axis=rot[:,2]
        is_refl_grating=(s.kind=='grating' and getattr(s,'grating_mode','reflection')=='reflection')
        role='image' if s.kind=='detector' else ('mirror' if (s.kind=='mirror' or is_refl_grating) else ('reference' if s.kind in('reference','plane','stop') else 'refract'))
        if s.kind=='mirror' or is_refl_grating:parity*=-1
        if i<len(surfaces):
            dp=np.asarray(surfaces[i].origin_mm,float)-np.asarray(s.origin_mm,float)
            thick=float(np.dot(dp,axis)) if is_3d else surfaces[i].origin_mm[2]-s.origin_mm[2]
        else:
            thick=0.
        r.update(number=i,id=s.id,role=role,
            surface_type='even_asphere' if any(s.asphere) or s.conic else 'standard',radius_mm=text(s.radius_mm),conic=text(s.conic),
            even_coefficients=[dict(power=4+2*j,value=text(v)) for j,v in enumerate(s.asphere)],
            thickness_mm=text(thick),
            semi_diameter_mm=text(s.aperture.width_mm/2),aperture={k:(v if k=='shape' else text(v)) for k,v in vars(s.aperture).items()},
            indices_after=[text(s.n_after)],material=dict(model='constant',name='MIRROR' if (s.kind=='mirror' or is_refl_grating) else ''))
        if s.kind=='grating':
            r['ope_surface_extension']=dict(
                kind='grating',
                grooves_mm=float(getattr(s,'grooves_mm',600.0)),
                order=int(getattr(s,'order',1)),
                groove_angle_deg=float(getattr(s,'groove_angle_deg',180.0)),
                grating_mode=str(getattr(s,'grating_mode','reflection')),
            )
        if is_3d:
            is_virt=s.id in virtual_set or (i>1 and role!='reference' and float(np.dot(np.asarray(s.origin_mm,float)-np.asarray(surfaces[i-2].origin_mm,float),k_nom))<-1e-6)
            r.update(position_mm=[float(v) for v in s.origin_mm],rotation_deg=[float(v) for v in s.rotation_deg],parity=parity,virtual_propagation=bool(is_virt))
        if s.kind=='mirror' or is_refl_grating:k_nom=k_nom-2*np.dot(k_nom,axis)*axis
        elif s.kind=='refract' and abs(s.n_before-s.n_after)>1e-12:
            kn=np.dot(k_nom,axis);na=(-axis if kn>0 else axis);eta=s.n_before/s.n_after;ci=-np.dot(k_nom,na);q=1-eta*eta*(1-ci*ci)
            if q>=0:k_nom=eta*k_nom+(eta*ci-math.sqrt(q))*na
        if abs(s.n_before-float(ex['rows'][i-1]['indices_after'][0]))>1e-12:raise ValueError('Medium discontinuity')
    return validate(ex)
