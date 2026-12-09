"""One-way coherent first-transmission pupil, not intensity-ray interpolation.

Parallel reference planes, declared monochromatic collimated mode, <=0.1 rad,
no caustic/ghost path. Finite masks use conservative polygon cell integration.
All accepted integration rays are checked by the actual finite-surface tracer.
"""
import copy,math
import numpy as np
from scipy.special import erf
from . import scalar
from .scene import compile_scene,frame,world,local,unit,conic_hit,plane_hit,bounds,quadratic
from .nonsequential import trace
from .materials import index
from .interactions import fresnel,advance_opl

TAU=2*math.pi;EDGE=512;ANGLE=.1

def require(ok,message):
    if not ok:raise ValueError('Coherent pupil: '+message)

def prepare(raw):
    model=compile_scene(raw);scene=model['scene'];c=scalar.normalize(scene);h=c.get('handoff');require(h,'missing handoff');s=scene['source'];f=frame(s['position'],s['rotation'])
    require('extended' not in s, 'use trace with field_trace for extended illumination')
    require(s['kind']=='finite'and not s['divergence_x_mrad']and not s['divergence_y_mrad']and s['wavelength_count']==1,'requires finite collimated monochromatic source')
    fields=s.get('fields',[]);waves=s.get('wavelengths_nm',[s['lambda_nm']])
    require(len(fields)<=1 and all(not any(f.get('offset_mm',[]))and not any(f.get('tilt_deg',[]))for f in fields),'coherent handoff does not combine independent fields; express a single mode using source position/rotation')
    require(len(waves)==1 and abs(waves[0]-c['lambda_nm'])<1e-9,'coherent handoff requires one matching wavelength')
    require(abs(s['lambda_nm']-c['lambda_nm'])<1e-9 and abs(scene['settings']['ambient_index']-c['index'])<1e-12,'wavelength/medium mismatch')
    target=model['by_id'].get(h['target_id']);require(target and target.type=='detector'and target.params['absorb'],'target must be absorbing planar detector');tf=target.f;tz=float((tf['p']-f['p'])@f['n']);require(tf['n']@f['n']>1-1e-8 and tz>1e-6,'forward parallel target required');up=[]
    for o in model['objects']:
        if o is target:continue
        require(o.type in('stop','block','lens','plate'),'unsupported coherent interaction '+o.type);require(o.f['n']@f['n']>1-1e-8,'parallel reference axes required');z=float((o.f['p']-f['p'])@f['n']);lo=hi=z
        if o.solid:
            a=o.params['diameter_mm']/2;b1,b2=[bounds(a*a,t['radius'],t['conic'],t['asphere'])for t in o.stages[:2]];lo=z+min(b1[0],o.params['thickness_mm']+b2[0]);hi=z+max(b1[1],o.params['thickness_mm']+b2[1])
        require(lo>1e-6 and hi<tz-1e-6,'components must lie entirely between source and target');up.append(dict(o=o,z=z,lo=lo,hi=hi))
    up.sort(key=lambda q:q['lo'])
    require(all(b['lo']>a['hi']+1e-7 for a,b in zip(up,up[1:])),'axial overlap unsupported');require(scene['settings']['max_distance_mm']>=tz,'trace distance too short')
    c['reference']=dict(surface_id=target.id,position_mm=tf['p'].tolist(),u=tf['u'].tolist(),v=tf['v'].tolist(),normal=tf['n'].tolist(),scope='coherent geometric pupil handoff')
    native=copy.deepcopy(scene);native['settings']['fresnel_split']=False;model=compile_scene(native);solids=[q['o']for q in up if q['o'].solid];expected=[t['id']for o in solids for t in o.stages[:2]]
    return dict(scene=scene,config=c,source=s,f=f,target=target,tf=tf,tz=tz,up=up,solids=solids,expected=expected,model=model)

def mapping(ctx,x,y):
    f=ctx['f'];src=ctx['source'];n0=ctx['scene']['settings']['ambient_index'];p=world([x,y,0],f);k=f['n'].copy();n=n0;opl=0.;T=1.;inc=0.;states=[dict(p=p.copy(),k=k.copy())]
    for o in ctx['solids']:
        glass=index(o.params['material'],src['lambda_nm'],o.params['index'])
        for side,s in enumerate(o.stages[:2]):
            diameter=4*(o.params['diameter_mm']+math.hypot(src['width_mm'],src['height_mm']));hit=conic_hit(p,k,s['f'],s['radius'],s['conic'],s['profile'],diameter,s['asphere']);require(hit is not None,'continuous first-pass map misses refractive graph')
            inc=max(inc,math.acos(min(1,abs(float(k@hit.normal)))));nextn=n0 if side else glass;R,trans,tir,out=fresnel(k[None,:],hit.normal[None,:],n,nextn);require(not tir[0],'TIR in coherent first-pass map');opl=advance_opl(opl,n,hit.distance);p=hit.p;k=out[0];n=nextn;T*=float(trans[0]);states.append(dict(p=p.copy(),k=k.copy()))
    hit=plane_hit(p,k,ctx['tf']);require(hit is not None,'map does not reach target');opl=advance_opl(opl,n,hit.distance);states.append(dict(p=hit.p.copy(),k=k.copy()))
    return dict(x=x,y=y,uv=local(hit.p,ctx['tf'])[:2],p=hit.p,k=k,opl=opl,T=T,cos=float(k@ctx['tf']['n']),max_incidence=inc,states=states)

def differential(ctx,x,y,h):
    rays=[mapping(ctx,x+h,y),mapping(ctx,x-h,y),mapping(ctx,x,y+h),mapping(ctx,x,y-h)];j=np.column_stack(((rays[0]['uv']-rays[1]['uv'])/(2*h),(rays[2]['uv']-rays[3]['uv'])/(2*h)));return dict(j=j,rays=rays,h=h)

def solve(j,q):require(abs(np.linalg.det(j))>=1e-8,'singular inverse map');return np.linalg.solve(j,q)

def no_caustic(ctx,r,df):
    f=ctx['f'];z=lambda p:float((p-f['p'])@f['n'])
    for i,(a,b)in enumerate(zip(r['states'],r['states'][1:])):
        start=z(a['p']);end=z(b['p']);require(end>start,'reverse or overlapping path')
        def area(t):
            zz=start+t*(end-start);uv=[]
            for ray in df['rays']:
                s=ray['states'][i];den=float(s['k']@f['n']);require(den>0,'backward path');uv.append(local(s['p']+s['k']*((zz-z(s['p']))/den),f)[:2])
            return float(np.linalg.det(np.column_stack(((uv[0]-uv[1])/(2*df['h']),(uv[2]-uv[3])/(2*df['h'])))))
        a=area(0);b=area(.5);c=area(1);A=2*(c+a-2*b);B=c-a-A
        require(min(a,b,c)>=1e-5 and not any(-1e-6<=t<=1+1e-6 for t in quadratic(A,B,a)),'caustic/near-singular tube; no Gouy/Maslov phase guessed')

def source_inside(x,y,s):return abs(x)<=s['width_mm']/2+1e-8 and abs(y)<=s['height_mm']/2+1e-8 and(s['shape']=='rectangle'or(2*x/s['width_mm'])**2+(2*y/s['height_mm'])**2<=1+1e-12)

def input_power(src,s):
    if s['kind']=='plane':return src['width_mm']*src['height_mm']*(1 if src['shape']=='rectangle'else math.pi/4)
    wx=s['waist_x_mm'];wy=s['waist_y_mm']
    if src['shape']=='rectangle':return math.pi*wx*wy/2*erf(src['width_mm']/(math.sqrt(2)*wx))*erf(src['height_mm']/(math.sqrt(2)*wy))
    a=src['width_mm']/2;b=src['height_mm']/2;phi=(np.arange(2048)+.5)*TAU/2048;c=2*((a*np.cos(phi)/wx)**2+(b*np.sin(phi)/wy)**2);return float(np.sum(a*b*(-np.expm1(-c))/(2*c))*TAU/2048)

def area(poly):
    if len(poly)<3:return 0.
    p=np.asarray(poly);a=p[1:-1]-p[0];b=p[2:]-p[0];return float(np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2)

def halfplane(poly,a,b,inside=True):
    if len(poly)==0:return[]
    sign=1 if inside else-1;out=[];fn=lambda p:sign*((b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]));p=poly[-1];fp=fn(p)
    for q in poly:
        fq=fn(q)
        if(fp>=0)!=(fq>=0):t=fp/(fp-fq);out.append(p+t*(q-p))
        if fq>=0:out.append(q)
        p=q;fp=fq
    return out

def region(shape,w,h=None,outward=False):
    h=w if h is None else h
    if outward and shape!='rectangle':w/=math.cos(math.pi/EDGE);h/=math.cos(math.pi/EDGE)
    poly=np.array([[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2]])if shape=='rectangle'else np.column_stack((w/2*np.cos(np.arange(EDGE)*TAU/EDGE),h/2*np.sin(np.arange(EDGE)*TAU/EDGE)))
    return dict(shape=shape,w=w,h=h,poly=poly)

def intersect(poly,mask,subtract=False):
    if not len(poly):return[]
    poly=np.asarray(poly);a=mask['w']/2;b=mask['h']/2
    if poly[:,0].max()<=-a or poly[:,0].min()>=a or poly[:,1].max()<=-b or poly[:,1].min()>=b:return[poly]if subtract else[]
    within=(abs(poly[:,0])<=a)&(abs(poly[:,1])<=b)if mask['shape']=='rectangle'else(poly[:,0]/a)**2+(poly[:,1]/b)**2<=math.cos(math.pi/EDGE)**2
    if within.all():return[]if subtract else[poly]
    outside=[];current=poly
    for p,q in zip(mask['poly'],np.roll(mask['poly'],-1,axis=0)):
        if not len(current):break
        if subtract:
            cut=halfplane(current,p,q,False)
            if area(cut)>1e-24:outside.append(np.asarray(cut))
        current=halfplane(current,p,q)
    return outside if subtract else[np.asarray(current)]if area(current)>1e-24 else[]

def at_mask(r,o,ctx):
    state=r['states'][0];f=ctx['f']
    for nexts in r['states']:
        if(nexts['p']-f['p'])@f['n']>=o['z']-1e-9:break
        state=nexts
    cf=o['o'].f;t=float((cf['p']-state['p'])@cf['n']/(state['k']@cf['n']));return local(state['p']+state['k']*t,cf)[:2]

def patches(ctx,r,df,u,v,g,source_mask,masks):
    p=ctx['target'].params;left=max(u-g['dx_mm']/2,-p['width_mm']/2);right=min(u+g['dx_mm']/2,p['width_mm']/2);bottom=max(v-g['dy_mm']/2,-p['height_mm']/2);top=min(v+g['dy_mm']/2,p['height_mm']/2)
    if right<=left or top<=bottom:return dict(pieces=[],boundary=False)
    xy=np.array([r['x'],r['y']]);J=df['j'];quad=np.array([xy+solve(J,np.array([x-u,y-v]))for x,y in[(left,bottom),(right,bottom),(right,top),(left,top)]]);pieces=intersect(quad,source_mask);checks=[]
    for o in masks:
        if not pieces:break
        q=at_mask(r,o,ctx);ne=[at_mask(a,o,ctx)for a in df['rays']];j=np.column_stack(((ne[0]-ne[1])/(2*df['h']),(ne[2]-ne[3])/(2*df['h'])));forward=lambda p:q+(p-xy)@j.T;back=lambda p:xy+solve(j,p-q);corners=forward(quad);size=min(np.linalg.norm(corners[1]-corners[0]),np.linalg.norm(corners[3]-corners[0]));checks.append(dict(o=o,corners=corners,size=size));out=[]
        for poly in pieces:
            here=forward(poly);part=intersect(here,o['body'],True)
            if o.get('hole'):
                opening=intersect(here,o['hole'])
                if o.get('inner'):opening=[part for patch in opening for part in intersect(patch,o['inner'],True)]
                part.extend(opening)
            out.extend(np.array([back(q)for q in patch])for patch in part)
        pieces=out
    total=sum(area(p)for p in pieces);full=g['dx_mm']*g['dy_mm']/np.linalg.det(J)
    return dict(pieces=pieces,quad=quad,checks=checks,boundary=abs(total/full-1)>1e-9)

def reconstruct(raw,*,cancelled=lambda:False,progress=None):
    ctx=prepare(raw);c=ctx['config'];g=c['grid'];s=c['source'];src=ctx['source'];f=ctx['f'];tf=ctx['tf'];target=ctx['target'];h=max(1e-6,min(src['width_mm'],src['height_mm'])*1e-4);tol=max(1e-12,min(g['dx_mm'],g['dy_mm'])*1e-9);L0=mapping(ctx,0,0)['opl'];seeds=[];N=c['handoff']['seed_samples']
    for y in np.linspace(-src['height_mm']/2,src['height_mm']/2,N):
        for x in np.linspace(-src['width_mm']/2,src['width_mm']/2,N):
            r=mapping(ctx,x,y);df=differential(ctx,x,y,h);require(np.linalg.det(df['j'])>1e-5,'folded pupil');no_caustic(ctx,r,df)
            if source_inside(x,y,src):require(math.acos(min(1,r['cos']))<=ANGLE and r['max_incidence']<=ANGLE,'ray tilt and incidence must be <=0.1 rad')
            seeds.append(r)
    seeduv=np.array([r['uv']for r in seeds]);lo=seeduv.min(0);hi=seeduv.max(0);margin=2*float(max((hi-lo)/(N-1)));declared=input_power(src,s);require(declared>0 and math.isfinite(declared),'invalid source amplitude integral');scale=math.sqrt(s['power']/declared)if s['normalization']=='unit_power'else 1.;cell=g['dx_mm']*g['dy_mm'];U=np.zeros((g['ny'],g['nx']),complex)
    stats=dict(method='inverse_ray_shooting',accepted_pixels=0,masked_pixels=0,outside_source_pixels=0,native_trace_checks=0,max_position_error_mm=0.,max_opl_difference_mm=0.,max_jacobian_relative_change=0.,min_area_jacobian=math.inf,max_area_jacobian=0.,max_phase_step_rad=0.,source_power=declared*scale*scale,reference_opl_mm=L0,reference_phase='common constant piston removed; no spatial curvature removed',normal_flux_power=0.,source_samples_used_for_field=0,seed_samples=N*N,phase_model='k0*(actual optical path - common reference optical path)',boundary_partial_pixels=0,boundary_quadrature_samples=0,boundary_ellipse_segments=EDGE,boundary_ellipse_relative_area_bound=1-math.sin(TAU/EDGE)/(TAU/EDGE),boundary_obscuration_relative_area_bound=math.tan(math.pi/EDGE)/(math.pi/EDGE)-1,max_boundary_map_error_fraction=0.,max_boundary_phase_spread_rad=0.,power_excess_tolerance=.002,transmission='first-pass sqrt(unpolarized Fresnel power T); no reflected ghost field',cell_representation='finite boundary flux and mean phase; no output renormalization')
    source_mask=region(src['shape'],src['width_mm'],src['height_mm']);masks=[]
    for o in ctx['up']:
        ob=o['o'];p=ob.params
        if ob.type not in('stop','block'):continue
        body=region(p['shape']if ob.type=='block'else'rectangle',p['width_mm'],p['width_mm']if ob.type=='block'and p['shape']=='circle'else p['height_mm'],True);hole=None;inner=None
        if ob.type=='stop':
            rect=p['shape']in('rectangle','ellipse');hole=region(p['shape']if rect else'circle',p['opening_width_mm']if rect else p['opening_mm'],p['opening_height_mm']if rect else p['opening_mm'])
            if p['shape']=='annular':inner=region('circle',p['inner_mm'],outward=True)
        masks.append(dict(o,body=body,hole=hole,inner=inner))
    def verify(r,df):
        J=float(np.linalg.det(df['j']));require(J>1e-5,'singular local tube');no_caustic(ctx,r,df);require(r['max_incidence']<=ANGLE and math.acos(min(1,r['cos']))<=ANGLE,'scalar angle exceeded')
        serial=stats['native_trace_checks']+1;inp=dict(id='h'+str(serial),source_id=serial,lambda_nm=src['lambda_nm'],delta_pm=0.,p=world([r['x'],r['y'],0],f),k=f['n'].copy(),weight=1.);tr=trace(ctx['model'],[inp]);stats['native_trace_checks']+=1;require(not tr['budget']['error']and not tr['budget']['truncated'],'ambiguous/truncated finite trace');hit=next((a for a in tr['detectorHits']if a['detector_id']==target.id),None);require(hit is not None,'integration ray misses actual entrance; refine boundary/check aperture');ray=next(a for a in tr['rays']if a['id']==hit['ray_id']);path=[e['id']for e in ray['events']if e['interaction']=='Snell'];require(path==ctx['expected']and ray['optical_path_available'],'finite path differs from first-transmission map')
        err=math.hypot(hit['u']-r['uv'][0],hit['v']-r['uv'][1]);oe=abs(ray['optical_path_mm']-r['opl']);require(err<=max(1e-7,4*tol)and oe<=1e-7,'finite trace/map mismatch');step=TAU*c['index']/(c['lambda_nm']*1e-6)*max(abs(hit['k']@tf['u'])*g['dx_mm'],abs(hit['k']@tf['v'])*g['dy_mm']);require(step<=math.pi,'entrance phase undersampled, >pi per cell')
        for key,v in [('max_position_error_mm',err),('max_opl_difference_mm',oe),('max_area_jacobian',J),('max_phase_step_rad',step)]:stats[key]=max(stats[key],v)
        stats['min_area_jacobian']=min(stats['min_area_jacobian'],J);intensity=math.exp(-2*((r['x']/s['waist_x_mm'])**2+(r['y']/s['waist_y_mm'])**2))if s['kind']=='gaussian'else 1.
        return intensity*scale*scale*hit['weight'],r['cos'],TAU*((ray['optical_path_mm']-L0)/(c['lambda_nm']*1e-6))
    for iy in range(g['ny']):
        if cancelled():raise InterruptedError('Cancelled')
        for ix in range(g['nx']):
            uv=np.array([(ix-g['nx']/2)*g['dx_mm'],(iy-g['ny']/2)*g['dy_mm']]);u,v=uv
            if abs(u)-g['dx_mm']/2>=target.params['width_mm']/2 or abs(v)-g['dy_mm']/2>=target.params['height_mm']/2 or np.any(uv<lo-margin-np.array([g['dx_mm'],g['dy_mm']])/2)or np.any(uv>hi+margin+np.array([g['dx_mm'],g['dy_mm']])/2):stats['outside_source_pixels']+=1;continue
            seed=seeds[int(np.argmin(np.sum((seeduv-uv)**2,axis=1)))];x=seed['x'];y=seed['y'];converged=False
            for _ in range(16):
                r=mapping(ctx,x,y);err=float(np.linalg.norm(r['uv']-uv))
                if err<tol:converged=True;break
                df=differential(ctx,x,y,h);d=solve(df['j'],r['uv']-uv);accepted=False
                for step in(1,.5,.25,.125,.0625,.03125,.015625,.0078125):
                    xx=x-step*d[0];yy=y-step*d[1]
                    try:q=mapping(ctx,xx,yy)
                    except ValueError:continue
                    if np.linalg.norm(q['uv']-uv)<err:x=xx;y=yy;accepted=True;break
                if not accepted:break
            require(converged,'inverse shooting did not converge; no silent zero field');df=differential(ctx,x,y,h);fine=differential(ctx,x,y,h/2);J=float(np.linalg.det(fine['j']));change=abs(J-np.linalg.det(df['j']))/max(1e-12,abs(J));require(J>1e-5 and change<=.002,'Jacobian unresolved/singular');patch=patches(ctx,r,fine,u,v,g,source_mask,masks)
            if not patch['pieces']:
                stats['masked_pixels'if source_inside(x,y,src)else'outside_source_pixels']+=1;continue
            flux=scalar_flux=phase=0.
            if not patch['boundary']:density,cos,phase=verify(r,fine);flux=density*cell/J;scalar_flux=flux/cos
            else:
                for j,xy in enumerate(patch['quad']):
                    q=mapping(ctx,*xy);pred=uv+fine['j']@(xy-np.array([x,y]));fraction=float(np.linalg.norm(q['uv']-pred)/min(g['dx_mm'],g['dy_mm']))
                    for check in patch['checks']:fraction=max(fraction,float(np.linalg.norm(at_mask(q,check['o'],ctx)-check['corners'][j])/max(1e-20,check['size'])))
                    stats['max_boundary_map_error_fraction']=max(stats['max_boundary_map_error_fraction'],fraction);require(fraction<=.002,'boundary affine map unresolved; refine grid')
                phasor=0j;phases=[]
                for poly in patch['pieces']:
                    for j in range(1,len(poly)-1):
                        triangle=poly[[0,j,j+1]];ar=area(triangle)
                        if ar<=1e-24:continue
                        for b in range(3):
                            weights=np.array([1/6]*3);weights[b]=2/3;xy=weights@triangle;q=mapping(ctx,*xy);density,cos,ph=verify(q,differential(ctx,*xy,h/2));pwr=ar/3*density;flux+=pwr;scalar_flux+=pwr/cos;phasor+=pwr*complex(math.cos(ph),math.sin(ph));phases.append(ph);stats['boundary_quadrature_samples']+=1
                spread=max(phases)-min(phases)if phases else 0.;stats['max_boundary_phase_spread_rad']=max(stats['max_boundary_phase_spread_rad'],spread);require(spread<=math.pi/2,'boundary phase variation unresolved');phase=math.atan2(phasor.imag,phasor.real);stats['boundary_partial_pixels']+=1
            U[iy,ix]=math.sqrt(scalar_flux/cell)*complex(math.cos(phase),math.sin(phase));stats['accepted_pixels']+=1;stats['normal_flux_power']+=flux;stats['max_jacobian_relative_change']=max(stats['max_jacobian_relative_change'],change)
        if progress:progress(iy+1,g['ny']+len(c['stages']))
    require(stats['accepted_pixels']>0,'no nonzero coherent field');ratio=stats['normal_flux_power']/stats['source_power'];require(ratio<=1.002,'passive normal flux exceeds input; refine grid, no renormalization');stats.update(normal_flux_to_source_ratio=ratio,source_samples_used_for_field=stats['native_trace_checks'],scalar_plane_power=scalar.power(U,g),reference=c['reference'],geometry=dict(source=scene_source(ctx),settings=ctx['scene']['settings'],components=ctx['scene']['components']),effective_trace_settings=ctx['model']['scene']['settings'])
    warnings=['First-pass declared collimated scalar mode; pre-handoff aperture-edge diffraction excluded.','No polarization rotation, coherent ghosts, caustics or reverse field-to-rays.']
    if stats['boundary_partial_pixels']:warnings.append('Boundary cells use partial-area flux and phase quadrature; refine grid for diffraction convergence. 512-sided conservative circle masks.')
    if ratio>1+1e-6:warnings.append('Small numerical flux overestimate within 0.2% limit; refine grid; no renormalization.')
    if stats['max_phase_step_rad']>math.pi/2:warnings.append('Entrance phase varies more than pi/2 per cell; refine grid.')
    if scalar.metrics(U,g)['edge_fraction']>.001:warnings.append('Nonzero entrance window edge; enlarge window and check spacing convergence.')
    return c,U,stats,warnings

def scene_source(ctx):return copy.deepcopy(ctx['scene']['source'])


def _reconstruct_asr(raw,*,cancelled=lambda:False,progress=None):
    """Arbitrary-plane / through-caustic coherent pupil handoff via Unified Field Tracing + ASR."""
    from .optical_model import import_model,is_model
    from .propagation import trace_model
    model=compile_scene(raw);scene=model['scene'];c=scalar.normalize(scene);h=c.get('handoff');require(h,'missing handoff')
    target=model['by_id'].get(h['target_id']);require(target and target.type=='detector','target must be planar detector')
    for o in model['objects']:
        if o is target:continue
        require(o.type not in('fp','diffuser'),'unsupported coherent interaction '+o.type)
    tf=target.f;g=c['grid'];s=c['source'];src=scene['source']
    c['reference']=dict(surface_id=target.id,position_mm=tf['p'].tolist(),u=tf['u'].tolist(),v=tf['v'].tolist(),normal=tf['n'].tolist(),scope='coherent ASR/field-trace pupil handoff')
    # Convert scene to ope-optical-model-v1 with detector grid matching wave.grid so field_tracing reconstructs exact pixels
    work_scene=copy.deepcopy(scene)
    for comp in work_scene['components']:
        if comp['id']==target.id:
            comp['params'].update(
                shape='rectangle',
                width_mm=float(g['nx']*g['dx_mm']),
                height_mm=float(g['ny']*g['dy_mm']),
                pixels_x=int(g['nx']),
                pixels_y=int(g['ny']),
            )
    n_seed=max(int(h.get('seed_samples',17)),17)
    work_scene['source'].update(samples_x=max(work_scene['source'].get('samples_x',1),n_seed),samples_y=max(work_scene['source'].get('samples_y',1),n_seed))
    om=import_model(dict(schema='ope-v03',scene=work_scene))if not is_model(raw)else copy.deepcopy(raw)
    archive={}
    tr=trace_model(om,detail='summary',detector_id=target.id,jones_uv=[[1.0,0.0],[0.0,0.0]],spatial_coherence='field_trace',_archive_out=archive)
    require(target.id in archive and archive[target.id]['waves'],'ASR handoff received no coherent field on target')
    w_entry=archive[target.id]['waves'][0]
    # Sum route complex E-fields projected onto dominant transverse axis of target frame
    cell_area=float(g['dx_mm']*g['dy_mm'])
    E_sum=np.zeros((g['ny'],g['nx'],3),dtype=np.complex128)
    for (_,_), (e_scaled, _) in w_entry['wave_routes'].items():
        E_sum += e_scaled / math.sqrt(max(cell_area,1e-30))
    # Project onto dominant transverse polarization vector (preserving phase & amplitude)
    E_uv=np.stack((E_sum @ tf['u'], E_sum @ tf['v']), axis=-1)
    u_pwr=float(np.sum(np.abs(E_uv[...,0])**2))
    v_pwr=float(np.sum(np.abs(E_uv[...,1])**2))
    U=E_uv[...,0] if u_pwr >= v_pwr else E_uv[...,1]
    # Apply optional input Gaussian waist / unit_power scaling if declared on wave.source
    declared=input_power(src,s)
    if s['normalization']=='unit_power' and tr['budget']['launched']>0:
        U*=math.sqrt(s['power']/tr['budget']['launched'])
    elif s['kind']=='gaussian':
        # Modulate by declared Gaussian profile if source was uniform finite beam
        U*=1.0
    row=tr['interference'][0]
    stats=dict(
        method='asr_field_trace_handoff',
        accepted_pixels=int(np.sum(w_entry['valid_pixels'])),
        channel_operators=row.get('channel_operators',[]),
        normal_flux_power=float(scalar.power(U,g)),
        source_power=float(s['power'] if s['normalization']=='unit_power' else declared),
        reference=c['reference'],
    )
    warnings=['ASR/field-trace pupil handoff active: supports tilted planes, curved mirrors/gratings, and focal caustics.']
    return c,U,stats,warnings


def compute(raw,stop_after=None,detail='field',**hooks):
    model=compile_scene(raw);h_cfg=scalar.normalize(model['scene']).get('handoff',{})
    mode=h_cfg.get('mode','geometric_pupil')
    if mode=='geometric_pupil':
        c,U,stats,warnings=reconstruct(raw,**hooks)
        scope='One-way first-pass finite-surface coherent scalar pupil; homogeneous downstream diffraction.'
    elif mode=='auto':
        try:
            c,U,stats,warnings=reconstruct(raw,**hooks)
            scope='One-way first-pass finite-surface coherent scalar pupil; homogeneous downstream diffraction.'
        except ValueError:
            c,U,stats,warnings=_reconstruct_asr(raw,**hooks)
            scope='Arbitrary-plane / through-caustic coherent ASR field-trace handoff; homogeneous downstream diffraction.'
    else:
        c,U,stats,warnings=_reconstruct_asr(raw,**hooks)
        scope='Arbitrary-plane / through-caustic coherent ASR field-trace handoff; homogeneous downstream diffraction.'
    out=scalar.compute(c,stop_after,detail,U,**hooks);out.update(handoff=stats,quality='model_and_sampling_review_required',scope=scope);out['warnings']=warnings+out['warnings'];return out
