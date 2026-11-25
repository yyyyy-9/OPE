"""CPU float64/complex128 scalar fields and FFT propagation, in mm/nm/rad.

The field is explicit, or supplied by the restricted coherent pupil handoff.
An arbitrary intensity ray cloud is never assigned a coherent phase.
"""
import copy,math,re
import numpy as np

METHODS={
    'asm':'角谱 ASM',
    'blas':'带限角谱 BLAS',
    'fresnel':'Fresnel 传递函数',
    'fraunhofer':'Fraunhofer 远场',
    'asr':'任意平面角谱重排 ASR',
    'sa_asm':'半解析相位剥离 SA-ASM',
}
TAU=2*math.pi

def num(x,name,lo,hi):
    if type(x)not in(int,float)or not math.isfinite(x)or not lo<=x<=hi:raise ValueError(name+': expected finite number in range')
    return x

def grid(raw):
    if not isinstance(raw,dict):raise ValueError('Missing field grid')
    g={k:num(raw.get(k),k,8,2048)for k in('nx','ny')}
    for k,v in g.items():
        if int(v)!=v:raise ValueError(k+': expected integer grid count')
        g[k]=int(v)
    g.update({k:num(raw.get(k),k,1e-7,100)for k in('dx_mm','dy_mm')});return g

def values(raw,g,name):
    a=np.asarray(raw)
    if a.dtype.kind not in('f','i','u')or a.shape not in((g['ny'],g['nx']),(g['nx']*g['ny'],)):raise ValueError(name+': numeric array dimensions do not match grid')
    if not np.all(np.isfinite(a))or np.max(abs(a))>1e12:raise ValueError(name+': invalid numeric values')
    return a.ravel().tolist()

def phase_map(raw,lam=None):
    g=grid(raw)
    if raw.get('unit')not in('rad','opd_nm'):raise ValueError('Phase unit must be rad or opd_nm')
    out=dict(schema='ope-phase-v1',**g,unit=raw['unit'],values=values(raw.get('values'),g,'phase'))
    if out['unit']=='rad':
        out['reference_lambda_nm']=num(raw.get('reference_lambda_nm'),'phase wavelength',100,10000)
        if lam is not None and abs(out['reference_lambda_nm']-lam)>1e-9:raise ValueError('Rad phase wavelength mismatch; supply explicit OPD')
    if 'amplitude'in raw:
        out['amplitude']=values(raw['amplitude'],g,'amplitude')
        if min(out['amplitude'])<0 or max(out['amplitude'])>1:raise ValueError('Amplitude must be in [0,1]')
    return out

def normalize(raw):
    if not isinstance(raw,dict):raise ValueError('Wave configuration must be object')
    if raw.get('schema')=='ope-wave-result-v1':raw=raw['config']
    if raw.get('schema')=='ope-v03':raw=raw['scene']
    if raw.get('schema')=='ope-scene-v03'or'components'in raw:raw=raw.get('wave')
    if not isinstance(raw,dict)or raw.get('schema')not in(None,'ope-wave-v1'):raise ValueError('Expected ope-wave-v1 or scene with wave')
    g=grid(raw.get('grid'));lam=num(raw.get('lambda_nm'),'lambda_nm',100,10000);n=num(raw.get('index',1),'index',1,4);src=raw.get('source')or{}
    s=dict(kind=src.get('kind','gaussian'),waist_x_mm=src.get('waist_x_mm',.1),waist_y_mm=src.get('waist_y_mm',.1),tilt_x_mrad=src.get('tilt_x_mrad',0),tilt_y_mrad=src.get('tilt_y_mrad',0),power=src.get('power',1),normalization=src.get('normalization','unit_power'))
    if s['kind']not in('plane','gaussian','complex_grid')or s['normalization']not in('unit_power','as_provided'):raise ValueError('Invalid source/normalization')
    for k in('waist_x_mm','waist_y_mm'):num(s[k],k,1e-7,10000)
    for k in('tilt_x_mrad','tilt_y_mrad'):num(s[k],k,-100,100)
    num(s['power'],'power',1e-12,1e12)
    if s['kind']=='complex_grid':s.update({k:values(src.get(k),g,k)for k in('re','im')})
    ps=raw.get('stages')
    if not isinstance(ps,list)or len(ps)>12:raise ValueError('At most 12 wave stages')
    stages=[];ids=set();imported=2*len(s.get('re',[]))
    for i,p in enumerate(ps):
        if not isinstance(p,dict):raise ValueError('Invalid wave stage')
        ident=p.get('id')or'w'+str(i+1);enabled=p.get('enabled',True)
        if not isinstance(ident,str)or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',ident)or ident in ids:raise ValueError('Invalid/duplicate stage id')
        if type(enabled)is not bool:raise ValueError('Stage enabled must be boolean')
        ids.add(ident);typ=p.get('type');v=dict(id=ident,type=typ,enabled=enabled)
        if typ=='phase':
            v['map']=phase_map(p.get('map'),lam);imported+=len(v['map']['values'])+len(v['map'].get('amplitude',[]))
        elif typ=='grating':
            v.update(period_mm=num(p.get('period_mm'),'period',1e-7,10000),depth_rad=num(p.get('depth_rad'),'phase depth',-1e6,1e6),axis=p.get('axis','x'))
            if v['axis']not in('x','y'):raise ValueError('Invalid grating axis')
        elif typ=='aperture':
            shape=p.get('shape','circle')
            if shape not in('circle','rectangle'):raise ValueError('Invalid wave aperture')
            w=num(p.get('width_mm'),'aperture width',1e-7,10000);v.update(shape=shape,width_mm=w,height_mm=w if shape=='circle'else num(p.get('height_mm',w),'aperture height',1e-7,10000))
        elif typ=='lens':
            v.update(focal_x_mm=num(p.get('focal_x_mm'),'fx',-1e6,1e6),focal_y_mm=num(p.get('focal_y_mm',p.get('focal_x_mm')),'fy',-1e6,1e6))
            if min(abs(v['focal_x_mm']),abs(v['focal_y_mm']))<1e-5:raise ValueError('Focal length too small')
        elif typ=='propagate':
            v.update(method=p.get('method','blas'),z_mm=num(p.get('z_mm'),'distance',0,1e6),padding=p.get('padding',2),evanescent=p.get('evanescent','decay'))
            if v['method']not in METHODS or type(v['padding'])is not int or v['padding']not in(1,2)or v['evanescent']not in('decay','discard'):raise ValueError('Invalid propagation options')
            if 0<v['z_mm']<1e-7 or(v['method']=='fraunhofer'and not v['z_mm']):raise ValueError('Invalid propagation distance')
            if 'tilt_deg'in p and p['tilt_deg']is not None:
                td=p['tilt_deg']
                if not isinstance(td,(list,tuple))or len(td)!=3:raise ValueError('tilt_deg must be [Rx, Ry, Rz]')
                v['tilt_deg']=[float(num(a,'tilt_deg',-180,180))for a in td]
                if any(abs(a)>1e-12 for a in v['tilt_deg'])and v['method']not in('asr',):
                    raise ValueError('Non-zero tilt_deg requires method="asr"')
            if 'offset_mm'in p and p['offset_mm']is not None:
                off=p['offset_mm']
                if not isinstance(off,(list,tuple))or len(off)!=2:raise ValueError('offset_mm must be [dx_mm, dy_mm]')
                v['offset_mm']=[float(num(a,'offset_mm',-1e5,1e5))for a in off]
            for gk,lo_v,hi_v in(('out_nx',8,2048),('out_ny',8,2048)):
                if p.get(gk)is not None:
                    iv=num(p[gk],gk,lo_v,hi_v)
                    if int(iv)!=iv:raise ValueError(gk+': expected integer')
                    v[gk]=int(iv)
            for dk in('out_dx_mm','out_dy_mm'):
                if p.get(dk)is not None:v[dk]=float(num(p[dk],dk,1e-7,100))
            for bk in('bins_u','bins_v'):
                if p.get(bk)is not None:
                    bv=num(p[bk],bk,16,4096)
                    if int(bv)!=bv:raise ValueError(bk+': expected integer')
                    v[bk]=int(bv)
        else:raise ValueError('Unknown wave stage')
        stages.append(v)
    if imported>4194304:raise ValueError('Imported numeric arrays too large')
    out=dict(schema='ope-wave-v1',name=str(raw.get('name')or'复场传播')[:100],lambda_nm=lam,index=n,grid=g,source=s,stages=stages)
    if 'handoff'in raw:
        h=raw['handoff']
        h_mode=h.get('mode')if isinstance(h,dict)else None
        if h_mode not in('geometric_pupil','asr','auto')or not isinstance(h.get('target_id'),str)or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',h['target_id']):raise ValueError('Invalid handoff configuration')
        seed=h.get('seed_samples',17)
        if seed not in(9,17,33,65)or type(seed)is not int:raise ValueError('Invalid mapping seed count')
        out['handoff']=dict(mode=h_mode,target_id=h['target_id'],seed_samples=seed)
        if h_mode=='geometric_pupil'and(s['kind']=='complex_grid'or s['tilt_x_mrad']or s['tilt_y_mrad']or max(g['nx'],g['ny'])>256):raise ValueError('Handoff requires declared collimated amplitude, no extra tilt, <=256 grid')
    if raw.get('reference'):
        r=raw['reference'];out['reference']={k:copy.deepcopy(r[k])for k in('surface_id','position_mm','normal','u','v')};out['reference']['scope']='coherent pupil handoff'if out.get('handoff')else'geometry reference only; source complex field is explicitly specified'
        axes=np.array([r['u'],r['v'],r['normal']],float)
        if axes.shape!=(3,3)or not np.all(np.isfinite(axes))or np.max(abs(axes@axes.T-np.eye(3)))>1e-6 or np.asarray(r['position_mm']).shape!=(3,)or not np.all(np.isfinite(r['position_mm'])):raise ValueError('Reference frame must be finite/orthonormal')
    current=dict(g)
    for p in stages:
        if not p['enabled']:continue
        if p['type']=='phase'and any(abs(p['map'][k]/current[k]-1)>1e-10 for k in('nx','ny','dx_mm','dy_mm')):raise ValueError('Phase map grid mismatch; no implicit resampling')
        if p['type']=='propagate':
            if p['method']=='fraunhofer':
                current.update(dx_mm=lam*1e-6/n*p['z_mm']/(current['nx']*current['dx_mm']),dy_mm=lam*1e-6/n*p['z_mm']/(current['ny']*current['dy_mm']))
            elif p['method']in('asr','sa_asm'):
                current.update(
                    nx=p.get('out_nx',current['nx']),
                    ny=p.get('out_ny',current['ny']),
                    dx_mm=p.get('out_dx_mm',current['dx_mm']),
                    dy_mm=p.get('out_dy_mm',current['dy_mm']),
                )
    return out

def coordinates(g):return np.meshgrid((np.arange(g['nx'])-g['nx']/2)*g['dx_mm'],(np.arange(g['ny'])-g['ny']/2)*g['dy_mm'])
def power(U,g):return float(np.sum(abs(U)**2)*g['dx_mm']*g['dy_mm'])

def metrics(U,g):
    I=abs(U)**2;s=float(I.sum());x,y=coordinates(g);cx=float(np.sum(I*x)/s)if s else 0;cy=float(np.sum(I*y)/s)if s else 0
    strip=max(1,math.floor(min(g['nx'],g['ny'])*.02));mask=np.ones(I.shape,bool);mask[strip:-strip,strip:-strip]=False
    return dict(power=power(U,g),centroid_mm=[cx,cy]if s else None,rms_x_mm=float(np.sqrt(np.sum(I*(x-cx)**2)/s))if s else None,rms_y_mm=float(np.sqrt(np.sum(I*(y-cy)**2)/s))if s else None,peak_intensity=float(np.max(I)),edge_fraction=float(I[mask].sum()/s)if s else 0.)

def source(c):
    g=c['grid'];s=c['source'];x,y=coordinates(g);k=TAU*c['index']/(c['lambda_nm']*1e-6)
    if s['kind']=='complex_grid':U=np.array(s['re']).reshape(y.shape)+1j*np.array(s['im']).reshape(y.shape)
    else:
        a=np.exp(-((x/s['waist_x_mm'])**2+(y/s['waist_y_mm'])**2))if s['kind']=='gaussian'else np.ones(x.shape)
        U=a*np.exp(1j*k*(math.sin(s['tilt_x_mrad']*.001)*x+math.sin(s['tilt_y_mrad']*.001)*y))
    p=power(U,g)
    if not p>0:raise ValueError('Zero input field power')
    if s['normalization']=='unit_power':U*=math.sqrt(s['power']/p)
    return U

def apply(U,g,p,c):
    x,y=coordinates(g);k=TAU*c['index']/(c['lambda_nm']*1e-6);typ=p['type']
    if typ=='phase':m=p['map'];phase=np.array(m['values']).reshape(U.shape)*(1 if m['unit']=='rad'else TAU/c['lambda_nm']);U*=np.exp(1j*phase)*np.array(m.get('amplitude',np.ones(U.size))).reshape(U.shape)
    elif typ=='grating':U*=np.exp(1j*p['depth_rad']*np.sin(TAU*(x if p['axis']=='x'else y)/p['period_mm']))
    elif typ=='lens':U*=np.exp(-.5j*k*(x*x/p['focal_x_mm']+y*y/p['focal_y_mm']))
    elif typ=='aperture':U*=((2*x/p['width_mm'])**2+(2*y/p['height_mm'])**2<=1)if p['shape']=='circle'else((abs(x)<=p['width_mm']/2)&(abs(y)<=p['height_mm']/2))
    return U

def propagate(U,g,p,c):
    lam=c['lambda_nm']*1e-6/c['index'];z=p['z_mm'];k=TAU/lam;warnings=[];p0=power(U,g);method=p['method']
    has_tilt=bool(p.get('tilt_deg')and any(abs(a)>1e-12 for a in p['tilt_deg']))
    has_off=bool(p.get('offset_mm')and any(abs(a)>1e-12 for a in p['offset_mm']))
    has_resample=any(p.get(rk)is not None for rk in('out_nx','out_ny','out_dx_mm','out_dy_mm'))
    if not z and not has_tilt and not has_off and not has_resample:
        return U.copy(),dict(g),dict(method=method,padding=p['padding'],input_power=p0,full_output_power=p0,spectral_removed_fraction=0.,identity=True,warnings=[])
    if method=='asr':
        from .asr_diffraction import make_frame,propagate_scalar_asr
        from .models import rotation_xyz
        cur_f=g.get('_frame')
        if cur_f is None:
            ref=c.get('reference',dict(position_mm=[0.,0.,0.],normal=[0.,0.,1.],u=[1.,0.,0.],v=[0.,1.,0.]))
            cur_f=make_frame(np.asarray(ref['position_mm'],float)+g['z_mm']*np.asarray(ref['normal'],float),u=ref['u'],v=ref['v'],normal=ref['normal'])
        off=p.get('offset_mm',[0.,0.])
        t_pos=cur_f['p']+z*cur_f['n']+off[0]*cur_f['u']+off[1]*cur_f['v']
        R_t=cur_f['R']@rotation_xyz(p.get('tilt_deg',[0.,0.,0.]))
        tf=make_frame(t_pos,u=R_t[:,0],v=R_t[:,1],normal=R_t[:,2])
        res=propagate_scalar_asr(
            U,g['dx_mm'],g['dy_mm'],c['lambda_nm'],index=c['index'],
            source_frame=cur_f,target_frame=tf,
            out_nx=p.get('out_nx',g['nx']),out_ny=p.get('out_ny',g['ny']),
            out_dx_mm=p.get('out_dx_mm',g['dx_mm']),out_dy_mm=p.get('out_dy_mm',g['dy_mm']),
            bins_u=p.get('bins_u',600),bins_v=p.get('bins_v',600),
        )
        h=dict(nx=res['field'].shape[1],ny=res['field'].shape[0],dx_mm=res['dx_mm'],dy_mm=res['dy_mm'],z_mm=g['z_mm']+z,_frame=tf)
        return res['field'],h,dict(method=method,padding=1,input_power=p0,full_output_power=res['output_power'],spectral_removed_fraction=res['evanescent_removed_fraction'],spectral_grid=list(res['spectral_grid']),merged_bins=list(res['merged_bins']),warnings=res['warnings'])
    if method=='sa_asm':
        from .asr_diffraction import propagate_semi_analytical
        res=propagate_semi_analytical(
            U,g['dx_mm'],g['dy_mm'],z,c['lambda_nm'],index=c['index'],
            out_nx=p.get('out_nx',g['nx']),out_ny=p.get('out_ny',g['ny']),
            out_dx_mm=p.get('out_dx_mm',g['dx_mm']),out_dy_mm=p.get('out_dy_mm',g['dy_mm']),
        )
        h=dict(g,nx=res['field'].shape[1],ny=res['field'].shape[0],dx_mm=res['dx_mm'],dy_mm=res['dy_mm'],z_mm=g['z_mm']+z)
        return res['field'],h,dict(method=method,padding=1,regime=res['regime'],pilot=res['pilot'],input_power=p0,full_output_power=res['output_power'],spectral_removed_fraction=0.,warnings=res['warnings'])
    global_phase=TAU*((z/lam)%1)
    if method=='fraunhofer':
        V=np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(U)));h=dict(g,dx_mm=lam*z/(g['nx']*g['dx_mm']),dy_mm=lam*z/(g['ny']*g['dy_mm']),z_mm=g['z_mm']+z);x,y=coordinates(h)
        V*=g['dx_mm']*g['dy_mm']/(lam*z)*np.exp(1j*(global_phase+k*(x*x+y*y)/(2*z)-math.pi/2));m=metrics(U,g);radius=2*max(m['rms_x_mm']or 0,m['rms_y_mm']or 0);fn=radius**2/(lam*z)
        if fn>.1:warnings.append('Fraunhofer source Fresnel number exceeds 0.1; compare ASM/Fresnel.')
        return V,h,dict(method=method,padding=1,fresnel_number=fn,input_power=p0,full_output_power=power(V,h),spectral_removed_fraction=0.,warnings=warnings)
    factor=p['padding'];ny,nx=U.shape;ox=nx*(factor-1)//2;oy=ny*(factor-1)//2;V=np.pad(U,((oy,oy),(ox,ox)));h=dict(g,nx=V.shape[1],ny=V.shape[0]);F=np.fft.fft2(V);E=abs(F)**2;total=float(E.sum());fx,fy=np.meshgrid(np.fft.fftfreq(h['nx'],g['dx_mm']),np.fft.fftfreq(h['ny'],g['dy_mm']));Lx=h['nx']*g['dx_mm'];Ly=h['ny']*g['dy_mm'];ax=lam*fx;ay=lam*fy;q=ax*ax+ay*ay
    aliased=(q<1)&((q+ax*ax*(2*z/Lx)**2>1)|(q+ay*ay*(2*z/Ly)**2>1));atten=np.ones(F.shape);removed=0.;alias=0.;paraxial=0.
    if method=='fresnel':
        alias=float(E[(abs(2*z*lam*fx)>Lx)|(abs(2*z*lam*fy)>Ly)].sum());phase=global_phase-math.pi*lam*z*(fx*fx+fy*fy)
        error=np.where(q<=1,abs(k*z*(-q/(1+np.sqrt(np.maximum(0,1-q)))+q/2)),np.inf);active=E>float(E.max())*1e-10;paraxial=float(error[active].max())if active.any()else 0.
    else:
        phase=global_phase-k*z*q/(1+np.sqrt(np.maximum(0,1-q)))
        if method=='blas':mask=(q>=1)|aliased;atten[mask]=0;phase[mask]=0;removed=float(E[mask].sum())
        else:
            ev=q>1;atten[ev]=0 if p['evanescent']=='discard'else np.exp(-k*z*np.sqrt(q[ev]-1));phase[ev]=0;removed=float(np.sum(E[ev]*(1-atten[ev]**2)));alias=float(E[aliased].sum())
    V=np.fft.ifft2(F*atten*np.exp(1j*phase));full=power(V,h);out=V[oy:oy+ny,ox:ox+nx].copy()
    if alias>1e-6*total:warnings.append('Propagation transfer function undersampled; increase padding or reduce distance.')
    if paraxial>.1:warnings.append('Estimated Fresnel paraxial phase error exceeds 0.1 rad; compare ASM.')
    if removed>1e-6*total:warnings.append('Band/evanescent filter removes significant discrete spectral energy.')
    return out,dict(g,z_mm=g['z_mm']+z),dict(method=method,padding=factor,input_power=p0,full_output_power=full,spectral_removed_fraction=removed/total if total else 0.,paraxial_phase_error_rad=paraxial if math.isfinite(paraxial)else None,warnings=warnings)

def compute(raw,stop_after=None,detail='field',initial=None,*,cancelled=lambda:False,progress=None):
    c=normalize(raw);stop=len(c['stages'])if stop_after is None else stop_after
    if type(stop)is not int or not 0<=stop<=len(c['stages']):raise ValueError('stop_after out of range')
    if c.get('handoff')and initial is None:raise ValueError('Handoff requires full geometric scene')
    U=source(c)if initial is None else np.asarray(initial,dtype=np.complex128).copy();g=dict(c['grid'],z_mm=0.)
    if U.shape!=(g['ny'],g['nx']):raise ValueError('Initial field shape mismatch')
    first=metrics(U,g);history=[];warnings=[];used_advanced=False
    for i,p in enumerate(c['stages'][:stop]):
        if cancelled():raise InterruptedError('Cancelled')
        before=power(U,g);diag={}
        if p['enabled']:
            if p['type']=='propagate':
                if p['method']in('asr','sa_asm'):used_advanced=True
                U,g,diag=propagate(U,g,p,c)
            else:U=apply(U,g,p,c)
        g_clean={k:v for k,v in g.items()if not k.startswith('_')}
        m=metrics(U,g_clean);history.append(dict(id=p['id'],type=p['type'],enabled=p['enabled'],z_mm=g['z_mm'],power_before=before,**diag,metrics=m));warnings.extend(p['id']+': '+s for s in diag.get('warnings',[]))
        if progress:progress(i+1,stop)
    g_clean={k:v for k,v in g.items()if not k.startswith('_')}
    m=metrics(U,g_clean)
    if not math.isfinite(m['power']+m['peak_intensity']):raise ValueError('Field overflow')
    if m['edge_fraction']>.001:warnings.append('Output window contains power at edges; check clipping and periodic wrap.')
    if '_frame'in g:
        tf=g['_frame']
        gridout=dict(g_clean,position_mm=tf['p'].tolist(),u=tf['u'].tolist(),v=tf['v'].tolist(),normal=tf['n'].tolist())
    else:
        r=c.get('reference',dict(position_mm=[0,0,0],normal=[0,0,1],u=[1,0,0],v=[0,1,0]))
        gridout=dict(g_clean,position_mm=(np.array(r['position_mm'])+g['z_mm']*np.array(r['normal'])).tolist(),u=r['u'],v=r['v'],normal=r['normal'])
    scope=('Scalar monochromatic complex field; arbitrary 3D ASR / semi-analytical through-caustic propagation; homogeneous medium.'
           if used_advanced else
           'Scalar monochromatic complex field; parallel reference planes; homogeneous medium; no arbitrary ray-density phase reconstruction.')
    out=dict(schema='ope-wave-result-v1',protocol='ope-api-v1',version='0.9.1',config=c,output_plane=stop,grid=gridout,input_metrics=first,metrics=m,history=history,warnings=warnings,quality='sampling_review_required'if warnings else'no_sampling_warning',scope=scope)
    if detail=='field':out['field']=dict(re=U.real.ravel().tolist(),im=U.imag.ravel().tolist())
    return out

def parse_phase(text,format,settings):
    import json
    text=text.lstrip('\ufeff')
    if format=='json':return phase_map(json.loads(text),settings.get('lambda_nm'))
    if format!='csv':raise ValueError('Expected CSV or JSON phase map')
    rows=[]
    for line in text.splitlines():
        if line.strip()and not line.lstrip().startswith('#'):
            if any(not t.strip()for t in line.split(',')):raise ValueError('Empty phase CSV cell')
            rows.append([float(v)for v in line.split(',')])
    if not rows or any(len(r)!=len(rows[0])for r in rows):raise ValueError('Ragged/empty phase CSV')
    return phase_map(dict(nx=len(rows[0]),ny=len(rows),dx_mm=settings['dx_mm'],dy_mm=settings['dy_mm'],unit=settings.get('unit','rad'),reference_lambda_nm=settings.get('lambda_nm'),values=rows),settings.get('lambda_nm'))
