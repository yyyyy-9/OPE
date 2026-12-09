"""Nearest physical hit / branch scheduling using the shared optical operators.

Branches retain their source identity, medium, weight, actual segments and event
history. Declared Jones states also follow each physical field interaction.
"""
import copy,math,re
import numpy as np
from .scene import EPS,compile_scene,frame,local,world,unit,direction
from .dispersion import refractive_index as index
from .interactions import advance_opl,reflect,fresnel,grating,airy,transmitted_grating
from .arrays import Arrays
from . import coherent
from .coated_interface import coated_response, coating_spec

OPS=Arrays('numpy')

def radical(i,base):
    r=0.;t=1.
    while i:t/=base;r+=t*(i%base);i//=base
    return r

def _source_rays_base(model,**override):
    s={**model['scene']['source'],**override};f=frame(s['position'],s['rotation']);positions=[]
    def coordinate(i,n):return 0 if n==1 else 2*(i+.5)/n-1 if s['shape']!='rectangle'and n%2==0 else 2*i/(n-1)-1
    for iy in range(s['samples_y']):
        for ix in range(s['samples_x']):
            x=coordinate(ix,s['samples_x']);y=coordinate(iy,s['samples_y'])
            if s['shape']!='rectangle'and x*x+y*y>1+1e-10:continue
            i=iy*s['samples_x']+ix+1
            ax=x*s['divergence_x_mrad']*.0005 if s['kind']=='point'else(radical(i,2)-.5)*s['divergence_x_mrad']*.001
            ay=y*s['divergence_y_mrad']*.0005 if s['kind']=='point'else(radical(i,3)-.5)*s['divergence_y_mrad']*.001
            positions.append(dict(pupil_center=x==0 and y==0,spatial_id=len(positions)+1,p=np.array(s['position'],float)if s['kind']=='point'else world([x*s['width_mm']/2,y*s['height_mm']/2,0],f),k=unit(direction([math.tan(ax),math.tan(ay),1],f))))
    if not positions:raise ValueError('Source has no finite spatial samples')
    from .illumination import spectral_samples
    waves=spectral_samples(s,override.get('fixed_lambda_nm'))
    rays=[]
    for lam,w in waves:
        for p in positions:
            n=len(rays)+1;rays.append(dict(p,id='s'+str(n),source_id=n,lambda_nm=lam,delta_pm=(lam-s['lambda_nm'])*1000,weight=w/len(positions)))
    return rays


def source_rays(model,**override):
    source={**model['scene']['source'],**override}
    if 'extended' in source:
        from .extended_launch import launch_records
        return launch_records(source)
    if not any(k in source for k in ('fields','wavelengths_nm'))and source.get('sampling')!='hexapolar':return _source_rays_base(model,**override)
    from .illumination import fields,spectral_samples
    from .models import rotation_xyz
    field_list=fields(source);total_weight=sum(f['weight']for f in field_list);out=[]
    spectrum=spectral_samples(source,override.get('fixed_lambda_nm'))
    if source.get('sampling')=='hexapolar':
        from .workflow import hex_directions
        directions=hex_directions(source.get('rings',6),source.get('cone_half_angle_rad',.06))
    for fi,field in enumerate(field_list):
        local_source={**source,'position':(np.array(source['position'])+field['offset_mm']).tolist()}
        local_model={**model,'scene':{**model['scene'],'source':local_source}}
        tilt=rotation_xyz([*field['tilt_deg'],field.get('roll_deg',0.)]);base_rotation=rotation_xyz(source['rotation'])
        if source.get('sampling')=='hexapolar':
            values=[]
            for lam,weight in spectrum:
                for j,k in enumerate(directions):values.append(dict(pupil_center=j==0,p=np.array(local_source['position'],float),k=base_rotation@tilt@k,lambda_nm=lam,delta_pm=(lam-source['lambda_nm'])*1000,spatial_id=j+1,weight=weight/len(directions)))
        else:
            values=_source_rays_base(local_model,**override)
            if any(field['tilt_deg'])or field.get('roll_deg',0.):
                rotate=base_rotation@tilt@base_rotation.T
                for ray in values:ray['k']=unit(rotate@ray['k'])
        shifts={entry['wavelength_nm']:entry['offset_mm'] for entry in field.get('wavelength_offsets',[])}
        for ray in values:
            if ray['lambda_nm'] in shifts:
                ray['p']=ray['p']+shifts[ray['lambda_nm']]
            if ray['weight']<=0:continue
            ray.update(id='s'+str(len(out)+1),source_id=len(out)+1,field_id=field['id'],field_index=fi,field_count=len(field_list),weight=ray['weight']*field['weight']/total_weight)
            out.append(ray)
    return out

def hash32(s):
    h=2166136261
    b=str(s).encode('utf-16-le')
    for j in range(0,len(b),2):h=((h^(b[j]+256*b[j+1]))*16777619)&0xffffffff
    return h

def scatter(k,axis,p,key):
    basis=min(np.eye(3),key=lambda a:abs(a@k))if abs(k@unit(axis))>.99 else axis
    f=frame([0,0,0],normal=k,basis=basis);h=hash32(str(p['seed'])+'|'+key);sx=(h+.5)/2**32;sy=(hash32(str(h))+.5)/2**32;dirs=[]
    for i in range(p['samples']):
        u=max(1e-12,(radical(i+1,2)+sx)%1);v=(radical(i+1,3)+sy)%1;phi=2*math.pi*v
        if p['distribution']=='uniform_cone':z=1-u*(1-math.cos(math.radians(p['cone_half_angle_deg'])));r=math.sqrt(max(0,1-z*z));d=[r*math.cos(phi),r*math.sin(phi),z]
        else:r=math.sqrt(-2*math.log(u));d=[math.tan(math.radians(p['sigma_x_deg'])*r*math.cos(phi)),math.tan(math.radians(p['sigma_y_deg'])*r*math.sin(phi)),1]
        dirs.append(unit(direction(d,f)))
    return dirs

def _scalar_fresnel(k,normal,n1,n2):
    kx,ky,kz=float(k[0]),float(k[1]),float(k[2])
    nx,ny,nz=float(normal[0]),float(normal[1]),float(normal[2])
    dot_kn=kx*nx+ky*ny+kz*nz
    reflected=np.array([kx-2.*dot_kn*nx,ky-2.*dot_kn*ny,kz-2.*dot_kn*nz])
    if abs(n1-n2)<1e-14:
        return 0.,1.,False,k.copy(),reflected
    ci=min(1.,max(0.,abs(dot_kn)));eta=n1/n2;s2=eta*eta*(1.-ci*ci)
    if s2>1.:
        return 1.,0.,True,k.copy(),reflected
    ct=math.sqrt(max(0.,1.-s2));ds=n1*ci+n2*ct;dp=n2*ci+n1*ct
    rs=(n1*ci-n2*ct)/(ds if abs(ds)>1e-30 else 1.)
    rp=(n2*ci-n1*ct)/(dp if abs(dp)>1e-30 else 1.)
    R=min(1.,max(0.,.5*(rs*rs+rp*rp)))
    sgn=-1. if dot_kn>0. else 1.;nnx=sgn*nx;nny=sgn*ny;nnz=sgn*nz
    cis=-(kx*nnx+ky*nny+kz*nnz);discs=1.-eta*eta*(1.-cis*cis)
    fac=eta*cis-math.sqrt(max(1e-30,discs))
    tx=eta*kx+fac*nnx;ty=eta*ky+fac*nny;tz=eta*kz+fac*nnz
    inv=1./math.sqrt(tx*tx+ty*ty+tz*tz)
    return R,1.-R,False,np.array([tx*inv,ty*inv,tz*inv]),reflected

def open_stop(uv,p):
    x,y=uv[:2]
    if p['shape']=='rectangle':return abs(x)<=p['opening_width_mm']/2+EPS and abs(y)<=p['opening_height_mm']/2+EPS
    if p['shape']=='ellipse':return(2*x/p['opening_width_mm'])**2+(2*y/p['opening_height_mm'])**2<=1+EPS
    r=math.hypot(x,y);return r<=p['opening_mm']/2+EPS and(p['shape']!='annular'or r>=p['inner_mm']/2-EPS)

def trace(model,inputs=None,*,capture=True,cancelled=lambda:False,progress=None,jones_uv=None):
    inputs=source_rays(model)if inputs is None else inputs;settings=model['scene']['settings'];objects=model['objects'];by_id=model['by_id']
    launch=coherent.LaunchField(model['scene']['source'],jones_uv) if jones_uv is not None else None
    splitters={o.id:coherent.splitter_coefficients(o.params,o.id) for o in objects if o.type=='splitter' and coating_spec(o.params) is None} if launch else {}
    sequence=settings.get('sequence')if settings.get('propagation')=='sequence'else None
    if sequence and any(not any(s['id']==entry['surface_id'] for s in model['stages']) for entry in sequence):raise ValueError('Sequential route contains an unknown surface')
    queue=[];finished=[];hits=[];warnings=[]
    budget=dict(launched=0.,detected=0.,absorbed=0.,escaped=0.,truncated=0.,untraced_reflection=0.,functional_rejection=0.,error=0.)
    count=dict(events=0,branches=0,processed=0,source_admitted=0,source_rejected=0,spawned=0,path_limit_rejected=0)
    def warn(s):
        if s not in warnings:warnings.append(s)
    def enqueue(r,source=False):
        if not source:count['spawned']+=1
        if count['branches']>=settings['max_paths']:
            budget['truncated']+=r['weight'];count['path_limit_rejected']+=1
            if source:count['source_rejected']+=1
            return
        count['branches']+=1
        if source:count['source_admitted']+=1
        queue.append(r)
    medium_cache={}
    def medium(ident,lam,override=None):
        if override:return index(override['material'],lam,override['index'])
        key=(ident,lam);val=medium_cache.get(key)
        if val is None:
            val=index(by_id[ident].params['material'],lam,by_id[ident].params['index'])if ident else settings['ambient_index']
            medium_cache[key]=val
        return val
    def travel(r,refractive_index,distance):
        r['opl']=advance_opl(r['opl'],refractive_index,distance)
        r['travelled']+=distance
        if r.get('_field') is not None:
            r['_field']=coherent.propagate(r['_field'],refractive_index*distance,r['lambda_nm'])
    def phase_record(r,field):
        return dict(opl_mm=r['opl'] if r['oplValid'] else None,**coherent.snapshot(field,r.get('_field_reason')))
    for i in inputs:
        containing=[o for o in objects if o.solid and o.contains(i['p'])]
        if len(containing)>1:raise ValueError('Source inside overlapping/nested solids')
        r=dict(i,p=np.array(i['p'],float),k=unit(i['k']),mediumId=containing[0].id if containing else None,initialWeight=i['weight'],geometric_weight=i['weight'],fp_transmission_product=1.,fp_history=[],events=[],segments=[],depth=0,travelled=0.,opl=0.,oplValid=True,hit=False)
        if launch:r['_field']=launch.sample(r)
        budget['launched']+=r['weight'];enqueue(r,True)
    def finish(r,status,reason):
        r.update(status=status,reason=reason,optical_path_mm=r['opl']if r['oplValid']else None,optical_path_available=r['oplValid'])
        if capture:
            if launch:
                r.update(phase_record(r,r.pop('_field')))
                r.pop('_field_reason',None)
            finished.append(r)
    def allowed(r):return r['weight']/r['initialWeight']>=settings['min_relative_weight']
    def append(r,e,k,w,suffix,ident,field=None):
        g=r['geometric_weight']*w/r['weight'];ev=dict(e,k_out=k.copy(),weight=w,geometric_weight=g,fp_transmission_product=r['fp_transmission_product'],medium_out=medium(ident,r['lambda_nm'],r.get('medium_override')),accepted=True)
        child=dict(r,id=r['id']+suffix,p=e['p'].copy(),k=k.copy(),weight=w,mediumId=ident,geometric_weight=g,events=r['events']+[ev]if capture else[],segments=r['segments'].copy()if capture else[])
        if launch:
            child['_field']=field
            if capture:ev.update(phase_record(child,field))
        return child
    stage_to_obj={s['id']:by_id[s['componentId']]for s in model['stages']}
    cursor=0
    while cursor<len(queue):
        if cursor%64==0:
            if cancelled():raise InterruptedError('Calculation cancelled')
            if progress:progress(cursor,max(len(queue),1))
        r=queue[cursor];queue[cursor]=None;cursor+=1;count['processed']+=1
        if not allowed(r):budget['truncated']+=r['weight'];finish(r,'limit','relative weight');continue
        ended=False
        for step in range(r['depth'],settings['max_events']):
            if not allowed(r)or r['weight']<=0:budget['truncated']+=r['weight'];finish(r,'limit','relative weight');ended=True;break
            nearest=None;obj=None;ambiguous=False
            if sequence and step>=len(sequence):
                budget['escaped']+=r['weight'];finish(r,'sequence_complete','end of declared surface sequence');ended=True;break
            expected=sequence[step]if sequence else None
            candidates=[stage_to_obj[expected['surface_id']]]if expected else objects
            rp=r['p'];rk=r['k']
            px=float(rp[0]);py=float(rp[1]);pz=float(rp[2])
            kx=float(rk[0]);ky=float(rk[1]);kz=float(rk[2])
            limit_d=settings['max_distance_mm']-r['travelled']+2.*EPS
            for o in candidates:
                bs=o._bs
                if bs is not None and expected is None:
                    dx=bs[0]-px;dy=bs[1]-py;dz=bs[2]-pz
                    proj=dx*kx+dy*ky+dz*kz;rad=bs[3]
                    if proj+rad<=EPS or proj-rad>limit_d:continue
                    if dx*dx+dy*dy+dz*dz-proj*proj>bs[4]:continue
                q=o.hit(rp,rk)
                if q is not None and expected and q.surface['id']!=expected['surface_id']:continue
                if q is None:continue
                if nearest is None or q.distance<nearest.distance-EPS:
                    nearest=q;obj=o;ambiguous=False
                    if q.distance+2.*EPS<limit_d:limit_d=q.distance+2.*EPS
                elif abs(q.distance-nearest.distance)<=EPS and o.id!=obj.id:ambiguous=True
            remaining=settings['max_distance_mm']-r['travelled'];n1=medium(r['mediumId'],r['lambda_nm'],r.get('medium_override'))
            if nearest is None or nearest.distance>remaining:
                dist=max(0,remaining);end=r['p']+r['k']*dist
                if capture:r['segments'].append(dict(a=r['p'].copy(),b=end.copy(),kind='free'))
                travel(r,n1,dist);r['p']=end;budget['escaped']+=r['weight'];finish(r,'escaped','no next hit / distance limit');ended=True;break
            if ambiguous or nearest.edge:
                budget['error']+=r['weight'];finish(r,'error','coincident surfaces / ambiguous solid edge');warn('Coincident surfaces or ambiguous edges stopped affected rays.');ended=True;break
            hit=nearest;s=hit.surface;p=obj.params;uv=local(hit.p,s['f']);typ=obj.type
            if capture:r['segments'].append(dict(a=r['p'].copy(),b=hit.p.copy(),kind='free'))
            travel(r,n1,hit.distance);r['p']=hit.p.copy();r['depth']=step+1;count['events']+=1
            field=r.get('_field')
            coherent_grating=typ=='grating'and p.get('coherent_grating',False)and p.get('surface_mode','flat')=='flat'
            if field is not None and not obj.solid and typ not in ('stop','block','detector','mirror','splitter')and not coherent_grating:
                r['_field']=field=None
                r['_field_reason']=obj.id+(': curved functional grating has no declared coherent phase'if typ=='grating'and p.get('coherent_grating',False)else': no complex optical response for '+typ)
                warn(r['_field_reason'])
            e=dict(event_id=count['events'],id=s['id'],componentId=obj.id,name=obj.c['name'],p=hit.p.copy(),p_out=hit.p.copy(),u=uv[0],v=uv[1],out_u=uv[0],out_v=uv[1],k_in=r['k'].copy(),k_out=r['k'].copy(),medium_in=n1,medium_out=n1,weight=r['weight'],power_in=r['weight'],accepted=True,interaction=typ)
            def log():
                e.update(geometric_weight=r['geometric_weight'],fp_transmission_product=r['fp_transmission_product'])
                if capture:
                    if launch and e['accepted']:e.update(phase_record(r,r['_field']))
                    r['events'].append(e)
            if typ=='block'or(typ=='stop'and not open_stop(uv,p))or(obj.solid and s['face']=='edge'and p.get('absorb_edge',False))or(obj.solid and s.get('clear_r')is not None and uv[0]*uv[0]+uv[1]*uv[1]>s['clear_r']**2+EPS):
                e.update(accepted=False,interaction='absorption');log();budget['absorbed']+=r['weight'];finish(r,'absorbed','blocked / absorbed');ended=True;break
            if typ=='detector':
                df_mode=p.get('direction_filter','both')
                if df_mode!='both':
                    kn=float(r['k']@hit.normal)
                    if (df_mode=='forward' and kn<=0.0) or (df_mode=='backward' and kn>=0.0):
                        continue
                pixel=[min(p['pixels_x']-1,max(0,math.floor((uv[0]/p['width_mm']+.5)*p['pixels_x']))),min(p['pixels_y']-1,max(0,math.floor((uv[1]/p['height_mm']+.5)*p['pixels_y'])))]
                hits.append(dict(detector_id=obj.id,ray_id=r['id'],source_id=r['source_id'],lambda_nm=r['lambda_nm'],delta_pm=r['delta_pm'],u=uv[0],v=uv[1],p=hit.p.copy(),k=r['k'].copy(),weight=r['weight'],pixel=pixel,cell=r.get('lastCell'),mla_id=r.get('lastMla'),geometric_weight=r['geometric_weight'],fp_transmission_product=r['fp_transmission_product'],fp_history=r['fp_history'],path='/'.join(v['componentId']+':'+v['interaction']for v in r['events'])if capture else''))
                r['hit']=True;log()
                for key in ('field_id','field_index','field_count','pupil_center'):
                    if key in r:hits[-1][key]=r[key]
                if launch:hits[-1].update(event_id=e['event_id'],**phase_record(r,field))
                if p['absorb']:budget['detected']+=r['weight'];finish(r,'detected','detector');ended=True;break
                continue
            if obj.solid:
                if r['mediumId']and r['mediumId']!=obj.id:log();budget['error']+=r['weight'];finish(r,'error','overlapping/nested solid');warn('Overlapping/nested media unsupported.');ended=True;break
                exiting=r['mediumId']==obj.id;target=None if exiting else obj.id;n2=medium(target,r['lambda_nm'],r.get('medium_override'))
                if bool(r['k']@hit.normal>0)!=exiting:log();budget['error']+=r['weight'];finish(r,'error','medium/normal mismatch');ended=True;break
                R,T,tir_flag,trans_k,reflected=_scalar_fresnel(r['k'],hit.normal,n1,n2)
                reflected_field=transmitted_field=None
                coating = s.get('coating')
                if coating is not None:
                    response = coated_response(coating, r['k'], hit.normal, reflected, trans_k, n1, n2,
                                               r['lambda_nm'], field, reverse_layers=exiting)
                    R, T, reflected_field, transmitted_field = response
                    budget['absorbed'] += r['weight'] * float(response.absorptance)
                elif field is not None:
                    reflected_field,transmitted_field=coherent.dielectric(field,r['k'],reflected,trans_k,hit.normal,n1,n2)
                    incident_power=coherent.power(field)
                    R=float(coherent.power(reflected_field)/incident_power)
                    T=float(coherent.power(transmitted_field)/incident_power)
                if tir_flag:
                    if launch:r['_field']=reflected_field
                    r['weight'] *= R
                    r['geometric_weight'] *= R
                    r['k'] = reflected
                    e.update(k_out=reflected.copy(), interaction='TIR', weight=r['weight'])
                    log()
                    continue
                if expected and expected['interaction']=='Fresnel reflection':
                    if launch:r['_field']=reflected_field
                    budget['functional_rejection']+=r['weight']*T;r['weight']*=R;r['geometric_weight']*=R;r['k']=reflected;r['id']+='R';e.update(k_out=reflected.copy(),weight=r['weight'],interaction='Fresnel reflection');log();continue
                if R>0:
                    child=append(r,dict(e,interaction='Fresnel reflection'),reflected,r['weight']*R,'R',r['mediumId'],reflected_field)
                    if settings['fresnel_split']and not sequence:enqueue(child)
                    else:budget['untraced_reflection']+=child['weight']
                if launch:r['_field']=transmitted_field
                r['weight']*=T;r['geometric_weight']*=T;r['k']=trans_k;r['mediumId']=target;r['id']+='T';e.update(k_out=r['k'].copy(),medium_out=n2,weight=r['weight'],interaction='Snell');log()
                if not allowed(r):budget['truncated']+=r['weight'];finish(r,'limit','relative weight');ended=True;break
                continue
            if typ=='splitter':
                reflected=reflect(r['k'][None,:],hit.normal[None,:],OPS)[0]
                reflected_field=None
                R, T = p['reflectance'], p['transmittance']
                coating = coating_spec(p)
                if coating is not None:
                    response = coated_response(coating, r['k'], hit.normal, reflected, r['k'],
                                               n1, n1, r['lambda_nm'], field, reverse_layers=float(r['k'] @ hit.normal) < 0)
                    R, T, reflected_field, r['_field'] = response
                elif field is not None:
                    reflection,transmission=splitters[obj.id]
                    reflected_field=coherent.specular(field,hit.normal,reflection)
                    r['_field']=field*transmission
                if expected and expected['interaction']=='split R':
                    if launch:r['_field']=reflected_field
                    budget['functional_rejection']+=r['weight']*T;budget['absorbed']+=r['weight']*max(0,1-R-T);r['weight']*=R;r['geometric_weight']*=R;r['k']=reflected;r['id']+='R';e.update(k_out=reflected.copy(),weight=r['weight'],interaction='split R');log();continue
                if R>0:
                    if sequence:budget['functional_rejection']+=r['weight']*R
                    else:enqueue(append(r,dict(e,interaction='split R'),reflected,r['weight']*R,'R',r['mediumId'],reflected_field))
                budget['absorbed']+=r['weight']*max(0,1-R-T)
                if T<=0:finish(r,'split','reflection branch');ended=True;break
                r['weight']*=T;r['geometric_weight']*=T;r['id']+='T';e.update(weight=r['weight'],interaction='split T');log();continue
            if typ=='diffuser':
                r['oplValid']=False;key=str(r.get('spatial_id',r['source_id']))+'|'+obj.id+'|'+re.sub(r'^s\d+','',r['id'])+'|'+str(r['depth']);dirs=scatter(r['k'],s['f']['u'],p,key);w=r['weight']*p['transmittance']/len(dirs);budget['absorbed']+=r['weight']*(1-p['transmittance'])
                for i,k in enumerate(dirs):
                    if w>0:enqueue(append(r,dict(e,interaction='diffuser',scatter_sample=i,scatter_samples=len(dirs)),k,w,'D'+str(i)+'_',r['mediumId']))
                e.update(interaction='diffuser launch',scatter_samples=len(dirs),weight=r['weight']*p['transmittance'],accepted=p['transmittance']>0);log();e['geometric_weight']=r['geometric_weight']*p['transmittance'];finish(r,'scattered','angular samples');ended=True;break
            if typ=='fp':
                r['oplValid']=False;response=airy(r['lambda_nm'],r['k'],s['f']['n'],p,n1);info=dict(componentId=obj.id,lambda_nm=r['lambda_nm'],**response);e.update(fp=info,interaction='FP transmission');budget['absorbed']+=r['weight']*response['loss']
                if expected and expected['interaction']=='FP reflection':
                    budget['functional_rejection']+=r['weight']*response['T'];r['weight']*=response['reflected'];r['geometric_weight']*=response['reflected'];r['k']=reflect(r['k'][None,:],hit.normal[None,:],OPS)[0];r['id']+='ER';r['fp_history']=r['fp_history']+[dict(info,branch='R')];e.update(k_out=r['k'].copy(),weight=r['weight'],interaction='FP reflection');log();continue
                if response['reflected']>0:
                    if p['trace_reflection']and not sequence:
                        child=append(r,dict(e,interaction='FP reflection'),reflect(r['k'][None,:],hit.normal[None,:],OPS)[0],r['weight']*response['reflected'],'ER',r['mediumId']);child['fp_history']=r['fp_history']+[dict(info,branch='R')];enqueue(child)
                    else:budget['functional_rejection']+=r['weight']*response['reflected']
                r['weight']*=response['T'];r['geometric_weight']*=p['transmission_factor'];r['fp_transmission_product']*=response['airy'];r['fp_history']=r['fp_history']+[dict(info,branch='T')];r['id']+='ET';e['weight']=r['weight'];log()
                if not r['weight']:finish(r,'filtered','zero FP transmission');ended=True;break
                continue
            if typ in('mirror','grating'):
                hf=hit.hit_frame or s['f'];phi=math.radians(p.get('groove_angle_deg',90.));groove=hf['v']if phi==math.pi/2 else math.cos(phi)*hf['u']+math.sin(phi)*hf['v']
                transmission=typ=='grating'and p['grating_mode']=='transmission'
                if transmission:
                    before,after=('before','after')if r['k']@hf['n']>0 else('after','before')
                    expected_index=index(p['material_'+before],r['lambda_nm'],p['index_'+before]);n2=index(p['material_'+after],r['lambda_nm'],p['index_'+after])
                    if abs(expected_index-n1)>1e-9 or(r['mediumId']and abs(n2-n1)>1e-9):
                        log();budget['error']+=r['weight'];finish(r,'error','transmission grating medium boundary mismatch');warn('Transmission grating input medium must match the current ray region; a new medium boundary inside a closed solid needs an explicit region model.');ended=True;break
                    k=transmitted_grating(r['k'],hf['n'],groove,r['lambda_nm'],p['grooves_mm'],p['order'],n1,n2)
                else:k=reflect(r['k'][None,:],hit.normal[None,:],OPS)[0]if typ=='mirror'else grating(r['k'],hf['n'],groove,r['lambda_nm']/n1,p['grooves_mm'],p['order'])
                if k is None:e['accepted']=False;log();budget['error']+=r['weight'];finish(r,'no_order','no propagating diffraction order');ended=True;break
                factor=p['transmittance']if transmission else p['reflectance']
                mirror_coat = coating_spec(p) if typ == 'mirror' else None
                if mirror_coat is not None:
                    response = coated_response(mirror_coat, r['k'], hit.normal, k, r['k'],
                                               n1, n1, r['lambda_nm'], field)
                    factor = float(response.reflectance)
                    r['_field'] = response.reflected_field
                    budget['functional_rejection'] += r['weight'] * float(response.transmittance)
                elif field is not None:
                    if typ=='mirror':
                        r['_field']=coherent.specular(field,hit.normal,coherent.coefficient(factor,p['reflection_phase_rad']))
                    else:
                        before_p=float(coherent.power(field))
                        r['_field']=coherent.grating(
                            field,r['k'],k,hf['n'],groove,hit.p-s['f']['p'],
                            order=p['order'],grooves_mm=p['grooves_mm'],
                            te_efficiency=p['te_efficiency'],tm_efficiency=p['tm_efficiency'],
                            te_phase_rad=p['te_phase_rad'],tm_phase_rad=p['tm_phase_rad'],
                            mode=p['grating_mode'],
                        )
                        after_p=float(coherent.power(r['_field']))
                        factor=after_p/before_p if before_p>0. else 0.
                loss = float(response.absorptance) if mirror_coat is not None else 1.0 - factor
                budget['functional_rejection' if transmission else 'absorbed'] += r['weight'] * loss
                r['weight'] *= factor
                r['geometric_weight'] *= factor
                r['k'] = k
                if transmission:
                    if not r['mediumId']:r['medium_override']=dict(material=p['material_'+after],index=p['index_'+after])
                    e.update(interaction='grating transmission',medium_out=n2)
                e.update(k_out=k.copy(),weight=r['weight']);log();continue
            if typ in('thin_lens','mla'):
                sign=1 if r['k']@s['f']['n']>0 else-1;n=s['f']['n']*sign;u=s['f']['u'];v=s['f']['v']*sign;lensuv=np.array([uv[0],uv[1]*sign])
                if typ=='mla':
                    cell=[min(p['count_x']-1,max(0,math.floor(uv[0]/p['pitch_mm']+p['count_x']/2))),min(p['count_y']-1,max(0,math.floor(uv[1]/p['pitch_mm']+p['count_y']/2)))];center=(np.array(cell)+.5-np.array([p['count_x'],p['count_y']])/2)*p['pitch_mm'];lensuv=(uv[:2]-center)*[1,sign];e['cell']=cell;r['lastCell']=cell;r['lastMla']=obj.id
                kn=r['k']@n;r['k']=unit(n+u*(r['k']@u/kn-lensuv[0]/p['focal_x_mm'])+v*(r['k']@v/kn-lensuv[1]/p['focal_y_mm']));r['oplValid']=False;e['k_out']=r['k'].copy();log();continue
            if typ=='ideal_group':
                if r['mediumId']:budget['error']+=r['weight'];finish(r,'error','ideal group requires external medium');ended=True;break
                forward=s['id'].endswith('_A');sign=1 if forward else-1
                if r['k']@obj.f['n']*sign<=0:budget['error']+=r['weight'];finish(r,'error','undefined port direction');ended=True;break
                target=next(t for t in obj.stages if t is not s);entry=dict(s['f'],n=obj.f['n']*sign,v=obj.f['v']*sign);exit=dict(target['f'],n=obj.f['n']*sign,v=obj.f['v']*sign);mx=p['mx']if forward else 1/p['mx'];my=p['my']if forward else 1/p['my'];q=local(hit.p,entry);out=exit['p']+exit['u']*q[0]*mx+exit['v']*q[1]*my;kn=r['k']@entry['n'];k=unit(exit['n']+exit['u']*(r['k']@entry['u']/kn/mx)+exit['v']*(r['k']@entry['v']/kn/my))
                if capture:r['segments'].append(dict(a=r['p'].copy(),b=out.copy(),kind='transfer'))
                r.update(p=out,k=k,oplValid=False);q=local(out,target['f']);e.update(p_out=out.copy(),out_u=q[0],out_v=q[1],k_out=k.copy())
                if abs(q[0])>target['w']/2+EPS or abs(q[1])>target['h']/2+EPS:e['accepted']=False;log();budget['absorbed']+=r['weight'];finish(r,'absorbed','ideal exit aperture');ended=True;break
                log();continue
            log()
        if not ended:budget['truncated']+=r['weight'];finish(r,'limit','event limit')
    budget['closure_error']=budget['launched']-sum(v for k,v in budget.items()if k!='launched')
    if count['path_limit_rejected']:warn('Branch limit rejected '+str(count['path_limit_rejected'])+' paths; weights counted as truncated.')
    return dict(rays=finished,detectorHits=hits,budget=budget,counter=count,warnings=warnings)


def route_catalog(rays):
    routes={};seen=set()
    for ray in rays:
        if not ray['hit']:continue
        for i,event in enumerate(ray['events']):
            if event['interaction']!='detector'or event['event_id']in seen:continue
            seen.add(event['event_id']);prefix=ray['events'][:i+1]
            entries=[dict(surface_id=e['id'],interaction=e['interaction'])for e in prefix]
            key=tuple((v['surface_id'],v['interaction'])for v in entries)
            if key not in routes:
                if len(routes)>=32:continue
                branch='FP支路'if any('FP'in e['interaction']for e in prefix)else'光栅支路'if any(e['interaction']=='grating'for e in prefix)else'路径'+str(len(routes)+1)
                routes[key]=dict(id='route_'+str(len(routes)+1),label=branch,detector_id=event['componentId'],sequence=entries,count=0,weight=0.)
            routes[key]['count']+=1;routes[key]['weight']+=event['weight']
    return sorted(routes.values(),key=lambda r:-r['weight'])

def detector_stats(native,ident):
    hits=[h for h in native['detectorHits']if h['detector_id']==ident];w=sum(h['weight']for h in hits);centroid=None;radius=None;pixels={}
    if w:
        centroid=[sum(h[k]*h['weight']for h in hits)/w for k in('u','v')];radius=math.sqrt(sum(h['weight']*((h['u']-centroid[0])**2+(h['v']-centroid[1])**2)for h in hits)/w)
    for h in hits:key=tuple(h['pixel']);pixels[key]=pixels.get(key,0.)+h['weight']
    return dict(hits=len(hits),weight=w,centroid=centroid,rms_mm=radius,pixels=[dict(pixel=list(k),weight=v)for k,v in pixels.items()])

def surface_summary(model,rays):
    records={s['id']:{}for s in model['stages']}
    for r in rays:
        for e in r['events']:records[e['id']][e['event_id']]=e
    out=[]
    for s in model['stages']:
        es=list(records[s['id']].values());out.append(dict(id=s['id'],name=s['name'],componentId=s['componentId'],reached=len(es),passed=sum(e['accepted']for e in es),in_u_mm=max(e['u']for e in es)-min(e['u']for e in es)if es else None,in_v_mm=max(e['v']for e in es)-min(e['v']for e in es)if es else None,frame={k:v for k,v in s['f'].items()if k!='r'},width_mm=s['w'],height_mm=s['h']))
    return out

def evaluate(raw,*,capture=True,**hooks):
    model=compile_scene(raw);inputs=source_rays(model);native=trace(model,inputs,capture=capture,**hooks);native['model']=model
    c=native['counter'];native['counts']=dict(released=len(inputs),paths=c['branches'],processed=c['processed'],source_admitted=c['source_admitted'],spawned=c['spawned'],path_limit_rejected=c['path_limit_rejected'],source_rejected=c['source_rejected'],received=len(native['detectorHits']))
    native['summary']=surface_summary(model,native['rays']);native['wavelength_range_nm']=[min(r['lambda_nm']for r in inputs),max(r['lambda_nm']for r in inputs)]
    for o in model['objects']:
        if o.type=='ideal_group':native['warnings'].append(o.c['name']+': ideal port mapping; internal path/OPL unavailable.')
        elif o.type=='diffuser':native['warnings'].append(o.c['name']+': angular/power samples; no coherent speckle or surface scattering phase.')
        elif o.type=='fp':native['warnings'].append(o.c['name']+': zero-thickness Airy power response; no intracavity paths or general coherent diffraction.')
    s=model['scene']['source']
    if s['wavelength_count']>1 and 2*s['span_pm']/max(1,s['wavelength_count']-1)>s['spectrum_fwhm_pm']/3:native['warnings'].append('Display wavelength samples are sparse; use the independent wavelength scan and check its spacing.')
    return native

def compact(rays):
    events=[];segments=[];ei={};si={};out=[]
    for r in rays:
        row={k:v for k,v in r.items()if k not in('events','segments')}
        for key,table,mapping in [('events',events,ei),('segments',segments,si)]:
            row[key]=[]
            for item in r[key]:
                ident=id(item)
                if ident not in mapping:mapping[ident]=len(table);table.append(item)
                row[key].append(mapping[ident])
        out.append(row)
    return dict(rays=out,event_table=events,segment_table=segments)

def trace_document(raw,detail='summary',detector_id=None,jones_uv=None,**hooks):
    native=evaluate(raw,capture=detail!='summary',jones_uv=jones_uv,**hooks);scene=native['model']['scene'];detectors=[dict(id=c['id'],name=c['name'],**detector_stats(native,c['id']))for c in scene['components']if c['type']=='detector'and c['enabled']]
    chosen=detector_id if detector_id is not None else scene['analysis']['detector_id']
    if detector_id is not None and not any(d['id']==chosen for d in detectors):raise ValueError('Unknown detector')
    detector=next((d for d in detectors if d['id']==chosen),detectors[0]if detectors else None);scene['analysis']['detector_id']=detector['id']if detector else''
    results=dict(detail=detail,counts=native['counts'],budget=native['budget'],detectors=detectors,wavelength_range_nm=native['wavelength_range_nm'],detector=detector,warnings=native['warnings'],state_scope=dict(position='global mm',direction='unit vector',wavelength='vacuum nm',weight='relative launched power',opl='sum(n*distance) when optical_path_available; not a coherent field',coherent_phase='not assigned to general power rays',polarization='not modeled'))
    if jones_uv is not None:results['state_scope'].update(coherent_phase=coherent.PHASE_SCOPE,polarization=coherent.POLARIZATION_SCOPE)
    if detail!='summary':results['routes']=route_catalog(native['rays'])
    results['propagation']=scene['settings'].get('propagation','nearest')
    if scene['settings'].get('propagation')=='sequence':results['warnings'].append('Only the declared ordered surface route is traced. Other physical branches are excluded; this does not qualify OPD after functional incoherent elements.')
    if detail in('full','display'):results['surfaces']=native['summary']
    if detail=='full':results.update(compact(native['rays']))
    if detail!='summary':results['detector_hits']=native['detectorHits']
    doc=dict(schema='ope-v03',protocol='ope-api-v1',version='0.9.1',scene=scene,result_status='current',results=results,model='Nearest physical intersections; shared Python operators; functional optics explicitly identified.')
    if detail=='display':
        rays=native['rays'];n=min(260,len(rays));sample=[rays[math.floor((i+.5)*len(rays)/n)]for i in range(n)]
        doc['display']={**compact(sample),'sampling':dict(scope='display paths only; detector hits/counts/budget use every processed ray',displayed=n,completed_paths=len(rays))}
    return doc
